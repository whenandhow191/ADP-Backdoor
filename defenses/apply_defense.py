from __future__ import annotations

# Evaluation protocol for the eight defenses reported in the paper. Defense
# execution is downstream of ADP trigger/model training and is not part of the
# four-module optimization in Figure 2.
import argparse
import contextlib
import csv
import io
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import adp.model_interface as adp_model_interface
import adp.poisoning as adp_poisoning
import adp.run_aci_ftt as adp_runner
import adp.trigger as adp_trigger
import adp.utils as adp_utils
from defenses.ABS import (
    save_abs_candidates,
    save_abs_trigger_artifacts,
    save_abs_trigger_results,
    scan_neuron_stimulation,
    verify_abs_candidates,
)
from defenses.ANP import (
    mask_values_to_sorted_indices,
    optimize_adversarial_neuron_masks,
    save_anp_history,
    save_anp_mask_values,
    save_anp_network_mask_values,
    summarize_mask_values,
)
from defenses.RNP import (
    reconstructive_neuron_pruning_scores,
    save_rnp_history,
    save_rnp_mask_values,
    save_rnp_network_mask_values,
)
from defenses.nc_files import mad_outlier_detection
from defenses.nc_files.visualizer import Visualizer
from defenses.strip import (
    calibrate_entropy_threshold,
    compute_strip_scores,
    rejection_rate,
    save_strip_scores_csv,
    select_low_entropy_indices,
)


DEFENSES = ("ss", "pruning", "nc", "beatrix", "strip", "anp", "rnp", "abs")
DEFENSE_ALIASES: dict[str, str] = {}
DEFAULT_LAYER = "penultimate"
NC_FILE_TEMPLATE = "tabular_visualize_%s_label_%d.csv"
LARGE_DATASET_NAME_HINTS = {"covtype", "credit_card", "poker"}


@contextlib.contextmanager
def suppress_stdout(enabled: bool = True):
    if not enabled:
        yield
        return
    with contextlib.redirect_stdout(io.StringIO()):
        yield


@dataclass(frozen=True)
class AttackBackend:
    name: str
    runner: Any
    poisoning: Any
    model_interface: Any
    trigger: Any
    utils: Any
    get_core_name: str
    train_model_name: str
    get_datasets_name: str

    def get_core(self, *args, **kwargs):
        return getattr(self.poisoning, self.get_core_name)(*args, **kwargs)

    def train_model(self, *args, **kwargs):
        return getattr(self.poisoning, self.train_model_name)(*args, **kwargs)

    def get_datasets(self, *args, **kwargs):
        return getattr(self.runner, self.get_datasets_name)(*args, **kwargs)


BACKENDS = {
    "adp": AttackBackend(
        name="adp",
        runner=adp_runner,
        poisoning=adp_poisoning,
        model_interface=adp_model_interface,
        trigger=adp_trigger,
        utils=adp_utils,
        get_core_name="get_adp_core",
        train_model_name="train_adp_model",
        get_datasets_name="get_adp_datasets",
    ),
}


@dataclass
class RunContext:
    backend: AttackBackend
    run_dir: Path
    summary_path: Path
    summary: dict[str, Any]
    trigger_payload: dict[str, Any] | None
    payload: dict[str, Any]
    attack_args: argparse.Namespace
    src_args: argparse.Namespace
    data_obj: Any
    clean_trainset: TensorDataset
    clean_testset: TensorDataset
    poisoned_trainset: TensorDataset
    triggered_testset: TensorDataset
    source_indices: torch.Tensor
    source_labels: torch.Tensor
    evaluation_labels: list[int]
    final_model_path: Path
    defenses_root: Path
    device: torch.device
    batch_size: int
    target_label: int
    dataset_name: str
    model_name: str
    model_space: str


def torch_load(path: Path, map_location: str | torch.device = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def resolve_project_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def resolve_recorded_path(value: str | Path | None, run_dir: Path) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    candidates = []
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.extend([run_dir / path, PROJECT_ROOT / path, path])
    candidates.extend(run_dir.rglob(path.name))
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


def resolve_defenses_root(value: str | Path | None, run_dir: Path) -> Path:
    if value is None:
        return (run_dir / "defenses").resolve()
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    return (run_dir / path).resolve()


def find_summary_file(run_dir: Path) -> Path:
    direct = [p for p in run_dir.glob("*summary.json") if p.name != "defense_summary.json"]
    recursive = [
        p
        for p in run_dir.rglob("*summary.json")
        if p.name != "defense_summary.json" and not any(part.startswith("defense_") for part in p.parts)
    ]
    candidates = direct or recursive
    if not candidates:
        raise FileNotFoundError(f"No summary JSON found under {run_dir}")
    candidates = sorted(candidates, key=lambda p: (len(p.relative_to(run_dir).parts), p.name))
    return candidates[0].resolve()


def find_final_model_path(summary: dict[str, Any], run_dir: Path, model_name: str) -> Path:
    recorded = resolve_recorded_path(summary.get("final_model_path"), run_dir)
    if recorded is not None:
        return recorded

    patterns = [
        "*final_poisoned_converted_model.pth*",
        "*final_poisoned_converted_ftt.pth*",
        "*poisoned*model*.pth*",
    ]
    for pattern in patterns:
        matches = [p for p in run_dir.rglob(pattern) if "defense_" not in str(p)]
        if matches:
            return sorted(matches, key=lambda p: p.stat().st_mtime, reverse=True)[0].resolve()
    raise FileNotFoundError(
        "Could not find the final poisoned model. Expected summary.final_model_path "
        f"or a final model artifact under {run_dir}."
    )


def find_payload_path(summary: dict[str, Any], run_dir: Path) -> Path:
    recorded = resolve_recorded_path(summary.get("poisoned_payload_path"), run_dir)
    if recorded is not None:
        return recorded
    matches = [p for p in run_dir.rglob("*poisoned_payload.pt") if "defense_" not in str(p)]
    if matches:
        return sorted(matches, key=lambda p: (len(p.relative_to(run_dir).parts), p.name))[0].resolve()
    raise FileNotFoundError(f"Could not find poisoned_payload.pt under {run_dir}")


def find_trigger_path(summary: dict[str, Any], run_dir: Path) -> Path | None:
    recorded = resolve_recorded_path(summary.get("trigger_path"), run_dir)
    if recorded is not None:
        return recorded
    matches = [
        p
        for pattern in ("*adp_trigger.pt",)
        for p in run_dir.rglob(pattern)
        if "defense_" not in str(p)
    ]
    if matches:
        return sorted(matches, key=lambda p: (len(p.relative_to(run_dir).parts), p.name))[0].resolve()
    return None


def infer_attack_backend(summary: dict[str, Any], trigger_path: Path | None, run_dir: Path) -> AttackBackend:
    path_text = " ".join(
        str(value).lower()
        for value in (
            trigger_path,
            summary.get("trigger_path"),
            summary.get("history_path"),
            summary.get("poisoned_payload_path"),
            run_dir,
        )
        if value is not None
    )
    if "adp_trigger.pt" in path_text or path_text.endswith("_adp") or "_adp\\" in path_text or "_adp/" in path_text:
        return BACKENDS["adp"]
    return BACKENDS["adp"]


def infer_run_names(summary: dict[str, Any], trigger_payload: dict[str, Any] | None, payload: dict[str, Any], run_dir: Path) -> tuple[str, str, int]:
    config = {}
    if trigger_payload is not None:
        config = trigger_payload.get("extra", {}).get("config", {}) or {}

    dataset_name = summary.get("dataset") or config.get("dataset_name") or payload.get("dataset")
    model_name = summary.get("model") or config.get("model_name") or payload.get("model")
    target_label = summary.get("target_label") or config.get("target_label")

    if dataset_name is None or model_name is None:
        parts = run_dir.name.lower().split("_")
        model_candidates = {"ftt", "tabnet", "saint"}
        for idx, part in enumerate(parts):
            if part in model_candidates and idx > 0:
                model_name = model_name or part
                dataset_name = dataset_name or parts[idx - 1]
                break

    if dataset_name is None or model_name is None:
        raise ValueError("Could not infer dataset/model. Please make sure the run folder has summary, trigger, or payload metadata.")
    if target_label is None:
        target_label = 1
    return str(dataset_name), str(model_name), int(target_label)


def parse_override_value(current: Any, raw: str) -> Any:
    if current is None:
        lowered = raw.lower()
        if lowered in {"true", "false"}:
            return lowered == "true"
        try:
            return int(raw)
        except ValueError:
            try:
                return float(raw)
            except ValueError:
                return raw
    if isinstance(current, bool):
        return raw.lower() in {"1", "true", "yes", "y", "on"}
    if isinstance(current, int) and not isinstance(current, bool):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    return raw


def apply_arg_overrides(attack_args: argparse.Namespace, overrides: list[str]) -> None:
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"--set expects key=value, got: {override}")
        key, raw = override.split("=", 1)
        key = key.strip()
        if not hasattr(attack_args, key):
            raise ValueError(f"Unknown attack/run arg in --set: {key}")
        setattr(attack_args, key, parse_override_value(getattr(attack_args, key), raw.strip()))


def dataset_labels(dataset: TensorDataset) -> torch.Tensor:
    if not isinstance(dataset, TensorDataset):
        raise TypeError("Expected a torch.utils.data.TensorDataset.")
    return dataset.tensors[-1].detach().cpu().long()


def sample_tensor_indices(dataset: TensorDataset, max_samples: int | None, seed: int) -> torch.Tensor:
    if max_samples is None or max_samples <= 0 or max_samples >= len(dataset):
        return torch.arange(len(dataset), dtype=torch.long)
    y = dataset_labels(dataset)
    generator = torch.Generator().manual_seed(seed)
    unique_labels = torch.unique(y)
    if max_samples >= unique_labels.numel():
        selected = []
        for label in unique_labels:
            label_idx = torch.where(y == label)[0]
            selected.append(label_idx[torch.randint(label_idx.numel(), (1,), generator=generator)])
        selected_idx = torch.cat(selected)
        selected_mask = torch.zeros(len(dataset), dtype=torch.bool)
        selected_mask[selected_idx] = True
        remaining_idx = torch.where(~selected_mask)[0]
        remaining_take = max_samples - selected_idx.numel()
        if remaining_take > 0:
            perm = torch.randperm(remaining_idx.numel(), generator=generator)[:remaining_take]
            idx = torch.cat([selected_idx, remaining_idx[perm]])
        else:
            idx = selected_idx
        idx = idx[torch.randperm(idx.numel(), generator=generator)]
    else:
        idx = torch.randperm(len(dataset), generator=generator)[:max_samples]
    return idx.long()


def subset_tensor_dataset(dataset: TensorDataset, indices: torch.Tensor) -> TensorDataset:
    return TensorDataset(*(tensor.detach().cpu()[indices] for tensor in dataset.tensors))


def limit_tensor_dataset(dataset: TensorDataset, max_samples: int | None, seed: int) -> TensorDataset:
    idx = sample_tensor_indices(dataset, max_samples, seed)
    if idx.numel() == len(dataset):
        return dataset
    return subset_tensor_dataset(dataset, idx)


def sample_dataset_with_indices(dataset: TensorDataset, max_samples: int | None, seed: int) -> tuple[TensorDataset, torch.Tensor]:
    idx = sample_tensor_indices(dataset, max_samples, seed)
    if idx.numel() == len(dataset):
        return dataset, idx
    return subset_tensor_dataset(dataset, idx), idx


def sample_dataset_by_label_caps(
    dataset: TensorDataset,
    max_samples: int | None,
    max_per_label: int | None,
    seed: int,
) -> tuple[TensorDataset, torch.Tensor]:
    y = dataset_labels(dataset)
    generator = torch.Generator().manual_seed(seed)
    if not max_per_label or max_per_label <= 0:
        return sample_dataset_with_indices(dataset, max_samples, seed)

    selected: list[torch.Tensor] = []
    for label in torch.unique(y):
        label_idx = torch.where(y == label)[0]
        take = min(int(max_per_label), int(label_idx.numel()))
        perm = torch.randperm(label_idx.numel(), generator=generator)[:take]
        selected.append(label_idx[perm])

    if not selected:
        return subset_tensor_dataset(dataset, torch.empty(0, dtype=torch.long)), torch.empty(0, dtype=torch.long)

    idx = torch.cat(selected)
    idx = idx[torch.randperm(idx.numel(), generator=generator)]
    if max_samples and max_samples > 0 and idx.numel() > max_samples:
        subset = subset_tensor_dataset(dataset, idx)
        subset_idx = sample_tensor_indices(subset, max_samples, seed + 1)
        idx = idx[subset_idx]
    return subset_tensor_dataset(dataset, idx), idx.long()


def full_to_original_ftt_dataset(ctx: RunContext, dataset: TensorDataset) -> TensorDataset:
    if len(dataset.tensors) == 3:
        x_cat, x_num, y = dataset.tensors
        return TensorDataset(x_cat.detach().cpu().long(), x_num.detach().cpu().float(), y.detach().cpu().long())
    x, y = ctx.backend.utils.dataset_to_tensors(dataset)
    cat_idx = torch.as_tensor(ctx.data_obj.cat_cols_idx, dtype=torch.long)
    num_idx = torch.as_tensor(ctx.data_obj.num_cols_idx, dtype=torch.long)
    x_cat = x.index_select(1, cat_idx).round().long()
    for col_idx, size in enumerate(getattr(ctx.data_obj, "FTT_n_categories", ())):
        x_cat[:, col_idx].clamp_(0, int(size) - 1)
    x_num = x.index_select(1, num_idx).float()
    return TensorDataset(x_cat, x_num, y.long())


def get_core(ctx: RunContext, model_wrapper):
    return ctx.backend.get_core(model_wrapper, ctx.model_name, ctx.device, model_space=ctx.model_space)


def build_model_wrapper_for_context(ctx: RunContext):
    if ctx.model_name == "saint" and ctx.model_space == "original":
        return ctx.backend.runner.SAINTModel(data_obj=ctx.data_obj, is_numerical=False, args=ctx.src_args)
    return ctx.backend.runner.build_model_wrapper(ctx.data_obj, ctx.model_name, ctx.src_args)


def model_to_ctx_device(ctx: RunContext, model_wrapper) -> None:
    if ctx.model_name == "ftt" and ctx.model_space == "original":
        model_wrapper.to(ctx.device, model_type="original")
    else:
        ctx.backend.runner.model_to_device(model_wrapper, ctx.model_name, ctx.device)


def load_model_for_context(ctx: RunContext, model_wrapper, path: Path) -> None:
    if ctx.model_name == "ftt" and ctx.model_space == "original":
        model_wrapper.load_model(path, model_type="original")
    else:
        ctx.backend.runner.load_model_wrapper(model_wrapper, path, ctx.model_name)


def save_model_for_context(ctx: RunContext, model_wrapper, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if ctx.model_name == "ftt" and ctx.model_space == "original":
        model_wrapper.save_model(path, model_type="original")
        return path
    return ctx.backend.runner.save_model_wrapper(model_wrapper, path, ctx.model_name)


def load_context(cli_args: argparse.Namespace) -> RunContext:
    run_dir = resolve_project_path(cli_args.run_dir).resolve()
    summary_path = find_summary_file(run_dir)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    trigger_path = find_trigger_path(summary, run_dir)
    backend = infer_attack_backend(summary, trigger_path, run_dir)
    trigger_payload = torch_load(trigger_path) if trigger_path is not None else None
    payload_path = find_payload_path(summary, run_dir)
    payload = torch_load(payload_path)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected payload dict at {payload_path}")

    dataset_name, model_name, target_label = infer_run_names(summary, trigger_payload, payload, run_dir)
    model_space = str(summary.get("model_space") or payload.get("model_space") or "converted").lower()
    if model_space not in {"converted", "original"}:
        raise ValueError(f"Unsupported model_space={model_space!r}; expected 'converted' or 'original'.")
    run_args = summary.get("run_args", {}) or {}
    config = trigger_payload.get("extra", {}).get("config", {}) if trigger_payload is not None else {}
    config = config or {}

    attack_parser = backend.runner.build_parser()
    attack_args = attack_parser.parse_args([])
    for values in (run_args, config):
        for key, value in values.items():
            if hasattr(attack_args, key):
                setattr(attack_args, key, value)
    attack_args.dataset_name = dataset_name
    attack_args.model_name = model_name
    attack_args.target_label = target_label
    if cli_args.batch_size is not None:
        attack_args.train_batch_size = cli_args.batch_size
    if cli_args.num_workers is not None:
        attack_args.num_workers = cli_args.num_workers
    apply_arg_overrides(attack_args, cli_args.set)
    # A completed run may have been copied from another machine while retaining
    # the absolute resume path used to create it (for example /root/autodl-tmp).
    # Defenses/re-evaluation already load the trigger artifact discovered inside
    # run_dir, so validating that historical resume path is both unnecessary and
    # incorrect after relocation.
    if hasattr(attack_args, "resume_trigger_path"):
        attack_args.resume_trigger_path = None
    backend.runner.validate_args(attack_args)
    backend.runner.apply_runtime_overrides(attack_args)
    backend.utils.set_seed(attack_args.random_state)

    device = torch.device(cli_args.device if cli_args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    src_args = backend.runner.make_original_style_args(attack_args)
    dataset_representation = str(
        summary.get("dataset_representation")
        or run_args.get("dataset_representation")
        or payload.get("dataset_representation")
        or ""
    ).strip().lower()

    with suppress_stdout(not cli_args.show_dataset_output):
        data_obj = backend.runner.build_dataset(attack_args, src_args)
        if dataset_representation in {"normal", "ordinal", "standard"}:
            clean_trainset, clean_testset = data_obj.get_normal_datasets(
                dataloader=False,
                test_size=attack_args.test_size,
                random_state=attack_args.random_state,
                batch_size=attack_args.train_batch_size,
            )
        elif model_space == "original":
            clean_trainset, clean_testset = data_obj.get_normal_datasets(
                dataloader=False,
                test_size=attack_args.test_size,
                random_state=attack_args.random_state,
                batch_size=attack_args.train_batch_size,
            )
        else:
            clean_trainset, clean_testset = backend.get_datasets(data_obj, attack_args)
    clean_trainset = limit_tensor_dataset(clean_trainset, attack_args.max_train_samples, attack_args.random_state)
    clean_testset = limit_tensor_dataset(clean_testset, attack_args.max_test_samples, attack_args.random_state + 1)

    poisoned_trainset = payload.get("poisoned_trainset")
    triggered_testset = payload.get("triggered_testset")
    if not isinstance(poisoned_trainset, TensorDataset):
        raise TypeError("poisoned_payload.pt is missing TensorDataset field 'poisoned_trainset'.")
    if not isinstance(triggered_testset, TensorDataset):
        raise TypeError("poisoned_payload.pt is missing TensorDataset field 'triggered_testset'.")

    y_train = dataset_labels(clean_trainset)
    y_test = dataset_labels(clean_testset)
    source_indices = payload.get("triggered_source_indices")
    source_labels = payload.get("triggered_source_original_labels")
    if source_indices is None or source_labels is None:
        source_indices = torch.where(y_test != attack_args.target_label)[0]
        source_labels = y_test[source_indices]
    source_indices = source_indices.detach().cpu().long()
    source_labels = source_labels.detach().cpu().long()
    evaluation_labels = backend.runner.collect_label_values(
        y_train,
        y_test,
        target_label=attack_args.target_label,
        num_classes=getattr(data_obj, "num_classes", None),
    )
    if getattr(cli_args, "model_path", None):
        final_model_path = resolve_project_path(cli_args.model_path).resolve()
        if not final_model_path.exists():
            raise FileNotFoundError(f"--model_path does not exist: {final_model_path}")
    else:
        final_model_path = find_final_model_path(summary, run_dir, attack_args.model_name)
    defenses_root = resolve_defenses_root(getattr(cli_args, "defenses_root", None), run_dir)
    defenses_root.mkdir(parents=True, exist_ok=True)

    return RunContext(
        backend=backend,
        run_dir=run_dir,
        summary_path=summary_path,
        summary=summary,
        trigger_payload=trigger_payload,
        payload=payload,
        attack_args=attack_args,
        src_args=src_args,
        data_obj=data_obj,
        clean_trainset=clean_trainset,
        clean_testset=clean_testset,
        poisoned_trainset=poisoned_trainset,
        triggered_testset=triggered_testset,
        source_indices=source_indices,
        source_labels=source_labels,
        evaluation_labels=evaluation_labels,
        final_model_path=final_model_path,
        defenses_root=defenses_root,
        device=device,
        batch_size=int(attack_args.train_batch_size),
        target_label=int(attack_args.target_label),
        dataset_name=attack_args.dataset_name,
        model_name=attack_args.model_name,
        model_space=model_space,
    )


def load_poisoned_model(ctx: RunContext):
    model = build_model_wrapper_for_context(ctx)
    model_to_ctx_device(ctx, model)
    load_model_for_context(ctx, model, ctx.final_model_path)
    model_to_ctx_device(ctx, model)
    return model


def defense_dir(ctx: RunContext, name: str) -> Path:
    return ctx.backend.utils.ensure_dir(ctx.defenses_root / f"defense_{name}")


def canonical_defense_name(name: str) -> str:
    return DEFENSE_ALIASES.get(name, name)


def write_metrics_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def progress_enabled(cli_args: argparse.Namespace) -> bool:
    return not bool(getattr(cli_args, "quiet_defense_progress", False))


def progress_log(cli_args: argparse.Namespace, message: str) -> None:
    if progress_enabled(cli_args):
        print(message, flush=True)


def save_indices(path: Path, indices: np.ndarray | list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index"])
        for idx in indices:
            writer.writerow([int(idx)])


def evaluate_model(ctx: RunContext, model_wrapper, out_dir: Path, prefix: str) -> dict[str, Any]:
    core = get_core(ctx, model_wrapper)
    cda = ctx.backend.poisoning.evaluate_core(core, ctx.clean_testset, ctx.batch_size, ctx.device)
    eval_paths = ctx.backend.runner.save_triggered_source_evaluation_outputs(
        core,
        triggered_dataset=ctx.triggered_testset,
        source_indices=ctx.source_indices,
        source_labels=ctx.source_labels,
        labels=ctx.evaluation_labels,
        target_label=ctx.target_label,
        feature_names=ctx.data_obj.feature_names,
        predictions_path=out_dir / f"{prefix}_triggered_source_predictions.csv",
        attack_confusion_path=out_dir / f"{prefix}_triggered_source_confusion_matrix.csv",
        source_confusion_path=out_dir / f"{prefix}_triggered_source_original_label_confusion_matrix.csv",
        batch_size=ctx.batch_size,
        device=ctx.device,
    )
    return {
        "cda": cda,
        "asr": eval_paths["asr"],
        "triggered_source_predictions_path": eval_paths["predictions_path"],
        "triggered_source_confusion_matrix_path": eval_paths["confusion_matrix_path"],
        "triggered_source_original_label_confusion_matrix_path": eval_paths["original_label_confusion_matrix_path"],
    }


def extract_features_and_labels(
    ctx: RunContext,
    core: nn.Module,
    dataset: TensorDataset,
    batch_size: int,
    device: torch.device,
    layer_name: str = DEFAULT_LAYER,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    preds: list[np.ndarray] = []
    core.eval()
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 2:
                x_batch, y_batch = batch
                x_model = x_batch.to(device)
            elif len(batch) == 3:
                x_cat, x_num, y_batch = batch
                x_model = (x_cat.to(device), x_num.to(device))
            else:
                raise ValueError(f"Unsupported TensorDataset batch with {len(batch)} tensors.")
            logits, acts = ctx.backend.model_interface.model_forward_with_activations(core, x_model, [layer_name])
            feat = acts[layer_name].detach().flatten(start_dim=1).cpu().numpy()
            features.append(feat)
            labels.append(y_batch.detach().cpu().long().numpy())
            preds.append(logits.argmax(dim=1).detach().cpu().long().numpy())
    return np.concatenate(features, axis=0), np.concatenate(labels, axis=0), np.concatenate(preds, axis=0)


def filter_dataset(dataset: TensorDataset, remove_indices: np.ndarray | list[int]) -> TensorDataset:
    tensors = tuple(tensor.detach().cpu() for tensor in dataset.tensors)
    keep = torch.ones(len(dataset), dtype=torch.bool)
    if len(remove_indices):
        keep[torch.as_tensor(remove_indices, dtype=torch.long)] = False
    return TensorDataset(*(tensor[keep] for tensor in tensors))


def filter_dataset_preserve_label_coverage(
    dataset: TensorDataset,
    remove_indices: np.ndarray | list[int],
    required_label_dataset: TensorDataset,
) -> tuple[TensorDataset, list[int]]:
    tensors = tuple(tensor.detach().cpu() for tensor in dataset.tensors)
    labels = dataset_labels(dataset)
    required_labels = torch.unique(dataset_labels(required_label_dataset))
    remove = torch.zeros(len(dataset), dtype=torch.bool)
    if len(remove_indices):
        remove[torch.as_tensor(remove_indices, dtype=torch.long)] = True
    keep = ~remove

    restored: list[int] = []
    for label in required_labels:
        if torch.any(labels[keep] == label):
            continue
        removed_label_idx = torch.where(remove & (labels == label))[0]
        if removed_label_idx.numel() == 0:
            continue
        restored_idx = int(removed_label_idx[0].item())
        keep[restored_idx] = True
        restored.append(restored_idx)

    return TensorDataset(*(tensor[keep] for tensor in tensors)), restored


def sample_dataset(dataset: TensorDataset, max_samples: int | None, seed: int) -> TensorDataset:
    return limit_tensor_dataset(dataset, max_samples, seed)


def run_dataset_size(ctx: RunContext) -> int:
    return max(
        len(ctx.clean_trainset),
        len(ctx.clean_testset),
        len(ctx.poisoned_trainset),
        len(ctx.triggered_testset),
    )


def large_dataset_safeguard_active(ctx: RunContext, cli_args: argparse.Namespace) -> bool:
    if bool(getattr(cli_args, "disable_large_dataset_safeguards", False)):
        return False
    threshold = int(getattr(cli_args, "large_dataset_threshold", 0) or 0)
    dataset_hint = str(ctx.dataset_name).lower() in LARGE_DATASET_NAME_HINTS
    return dataset_hint or (threshold > 0 and run_dataset_size(ctx) >= threshold)


def effective_positive_int(configured: int, cap: int, enabled: bool) -> int:
    if enabled and cap > 0:
        return min(int(configured), int(cap))
    return int(configured)


def effective_sample_limit(configured: int | None, cap: int, enabled: bool) -> int | None:
    if not enabled or cap <= 0:
        return configured
    if configured is None or configured <= 0:
        return int(cap)
    return min(int(configured), int(cap))


def effective_retrain_epochs(configured: int | None, cap: int, enabled: bool) -> int | None:
    if not enabled or cap <= 0:
        return configured
    if configured is None:
        return int(cap)
    return min(int(configured), int(cap))


def large_safeguard_details(ctx: RunContext, enabled: bool) -> dict[str, Any]:
    return {
        "enabled": bool(enabled),
        "dataset_name": ctx.dataset_name,
        "dataset_name_hint": str(ctx.dataset_name).lower() in LARGE_DATASET_NAME_HINTS,
        "dataset_size": run_dataset_size(ctx),
        "clean_train_total": len(ctx.clean_trainset),
        "clean_test_total": len(ctx.clean_testset),
        "poisoned_train_total": len(ctx.poisoned_trainset),
        "triggered_test_total": len(ctx.triggered_testset),
    }


def train_fresh_defended_model(
    ctx: RunContext,
    train_dataset: TensorDataset,
    epochs: int | None,
):
    if ctx.model_name == "ftt" and ctx.model_space == "original":
        model = build_model_wrapper_for_context(ctx)
        if epochs is not None:
            model.epochs = epochs
        model.to(ctx.device, model_type="original")
        model.fit(
            full_to_original_ftt_dataset(ctx, train_dataset),
            full_to_original_ftt_dataset(ctx, ctx.clean_testset),
        )
        model.to(ctx.device, model_type="original")
        return model

    if ctx.model_name == "saint" and ctx.model_space == "original":
        model = build_model_wrapper_for_context(ctx)
        if epochs is not None:
            model.opt.epochs = epochs
        model_to_ctx_device(ctx, model)
        x_train, y_train = ctx.data_obj._get_dataset_data(train_dataset)
        x_val, y_val = ctx.data_obj._get_dataset_data(ctx.clean_testset)
        model.fit(x_train, y_train, x_val, y_val)
        model_to_ctx_device(ctx, model)
        return model

    model = ctx.backend.train_model(
        data_obj=ctx.data_obj,
        args=ctx.src_args,
        model_name=ctx.model_name,
        train_dataset=train_dataset,
        val_dataset=ctx.clean_testset,
        epochs=epochs,
        device=ctx.device,
    )
    ctx.backend.runner.model_to_device(model, ctx.model_name, ctx.device)
    return model


def fit_existing_model(
    ctx: RunContext,
    model_wrapper,
    train_dataset: TensorDataset,
    epochs: int | None,
) -> None:
    if epochs is not None:
        if ctx.model_name == "ftt":
            model_wrapper.epochs = epochs
        elif ctx.model_name == "tabnet":
            model_wrapper.max_epochs = epochs
        elif ctx.model_name == "saint":
            model_wrapper.opt.epochs = epochs

    if ctx.model_name == "ftt":
        if ctx.model_space == "original":
            model_wrapper.fit(
                full_to_original_ftt_dataset(ctx, train_dataset),
                full_to_original_ftt_dataset(ctx, ctx.clean_testset),
            )
        else:
            model_wrapper.fit_converted(train_dataset, ctx.clean_testset)
    elif ctx.model_name == "tabnet":
        x_train, y_train = ctx.data_obj._get_dataset_data(train_dataset)
        x_val, y_val = ctx.data_obj._get_dataset_data(ctx.clean_testset)
        model_wrapper.fit(X_train=x_train, y_train=y_train, X_valid=x_val, y_valid=y_val, max_epochs=epochs)
    elif ctx.model_name == "saint":
        x_train, y_train = ctx.data_obj._get_dataset_data(train_dataset)
        x_val, y_val = ctx.data_obj._get_dataset_data(ctx.clean_testset)
        model_wrapper.fit(x_train, y_train, x_val, y_val)
    else:
        raise ValueError(f"Unsupported model for fine-tuning: {ctx.model_name}")
    model_to_ctx_device(ctx, model_wrapper)


def spectral_signature_defense(
    features: np.ndarray,
    labels: np.ndarray,
    class_list: list[int],
    expected_poison_fraction: float | dict[int, float],
    extra_multiplier: float,
) -> tuple[list[int], dict[int, np.ndarray]]:
    if features.shape[0] != labels.shape[0]:
        raise ValueError("features and labels must match in length.")

    suspicious_indices: list[int] = []
    scores_by_class: dict[int, np.ndarray] = {}
    all_indices = np.arange(len(labels))
    for class_id in class_list:
        class_idxs = all_indices[labels == class_id]
        if len(class_idxs) < 2:
            continue
        class_feats = features[class_idxs]
        centered = class_feats - class_feats.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        top_vec = vt[0]
        scores = (centered @ top_vec) ** 2
        scores_by_class[class_id] = scores
        class_fraction = (
            float(expected_poison_fraction.get(class_id, 0.0))
            if isinstance(expected_poison_fraction, dict)
            else float(expected_poison_fraction)
        )
        remove_count = int(len(class_feats) * class_fraction * extra_multiplier)
        remove_count = max(0, min(remove_count, len(class_feats)))
        if remove_count < 1:
            continue
        local = np.argsort(scores)[-remove_count:]
        suspicious_indices.extend(class_idxs[local].tolist())
    return sorted(set(suspicious_indices)), scores_by_class


def infer_spectral_poison_fraction(
    ctx: RunContext,
    labels: np.ndarray,
    override: float | None,
    target_fraction_scale: float,
) -> float | dict[int, float]:
    base_fraction = float(override) if override is not None else float(getattr(ctx.attack_args, "poison_rate", 0.02) or 0.02)
    if target_fraction_scale <= 0.0:
        return base_fraction

    poisoned_samples = ctx.payload.get("poisoned_samples")
    if isinstance(poisoned_samples, TensorDataset):
        poison_count = len(poisoned_samples)
    else:
        poison_count = max(1, int(round(base_fraction * len(ctx.clean_trainset))))

    target_count = int(np.sum(labels == ctx.target_label))
    if target_count <= 0:
        return base_fraction

    target_fraction = min(1.0, max(base_fraction, poison_count / target_count))
    mixed_target_fraction = base_fraction + target_fraction_scale * (target_fraction - base_fraction)
    fractions = {int(class_id): base_fraction for class_id in np.unique(labels)}
    fractions[int(ctx.target_label)] = float(np.clip(mixed_target_fraction, 0.0, 1.0))
    return fractions


def run_spectral_signature(ctx: RunContext, cli_args: argparse.Namespace, baseline: dict[str, Any]) -> dict[str, Any]:
    out_dir = defense_dir(ctx, "ss")
    safeguard_active = large_dataset_safeguard_active(ctx, cli_args)
    effective_epochs = effective_retrain_epochs(cli_args.retrain_epochs, cli_args.ss_large_retrain_epochs, safeguard_active)
    model = load_poisoned_model(ctx)
    core = get_core(ctx, model)
    features, labels, _ = extract_features_and_labels(ctx, core, ctx.poisoned_trainset, ctx.batch_size, ctx.device, cli_args.layer)
    poison_fraction = infer_spectral_poison_fraction(
        ctx,
        labels,
        cli_args.ss_expected_poison_fraction,
        cli_args.ss_target_fraction_scale,
    )
    class_list = list(range(int(getattr(ctx.data_obj, "num_classes", int(labels.max()) + 1))))
    suspicious, scores = spectral_signature_defense(
        features,
        labels=labels,
        class_list=class_list,
        expected_poison_fraction=poison_fraction,
        extra_multiplier=cli_args.ss_extra_multiplier,
    )
    save_indices(out_dir / "suspicious_indices.csv", suspicious)
    np.savez_compressed(out_dir / "scores_by_class.npz", **{f"class_{k}": v for k, v in scores.items()})

    cleaned_trainset = filter_dataset(ctx.poisoned_trainset, suspicious)
    progress_log(cli_args, f"[SS] retrain_epochs={effective_epochs}, safeguard={safeguard_active}")
    defended_model = train_fresh_defended_model(ctx, cleaned_trainset, effective_epochs)
    saved_model_path = save_model_for_context(ctx, defended_model, out_dir / "defended_model.pth")
    defended = evaluate_model(ctx, defended_model, out_dir, "defended")
    return finalize_result(
        ctx,
        "ss",
        out_dir,
        baseline,
        defended,
        {
            "large_dataset_safeguard": large_safeguard_details(ctx, safeguard_active),
            "retrain_epochs": effective_epochs,
            "configured_retrain_epochs": cli_args.retrain_epochs,
            "expected_poison_fraction": poison_fraction,
            "extra_multiplier": cli_args.ss_extra_multiplier,
            "target_fraction_scale": cli_args.ss_target_fraction_scale,
            "removed_count": len(suspicious),
            "kept_count": len(cleaned_trainset),
            "suspicious_indices_path": str(out_dir / "suspicious_indices.csv"),
            "scores_path": str(out_dir / "scores_by_class.npz"),
            "defended_model_path": str(saved_model_path),
        },
    )


def collect_mean_abs_activations(
    ctx: RunContext,
    core: nn.Module,
    dataset: TensorDataset,
    batch_size: int,
    device: torch.device,
    layer_name: str,
) -> torch.Tensor:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    total = None
    count = 0
    core.eval()
    with torch.no_grad():
        for x_batch, _ in loader:
            x_batch = x_batch.to(device)
            _, acts = ctx.backend.model_interface.model_forward_with_activations(core, x_batch, [layer_name])
            feat = acts[layer_name].detach().flatten(start_dim=1).abs()
            batch_sum = feat.sum(dim=0)
            total = batch_sum if total is None else total + batch_sum
            count += feat.shape[0]
    if total is None or count == 0:
        raise ValueError("No activations collected for pruning.")
    return (total / count).detach().cpu()


def get_prunable_classifier_input(ctx: RunContext, model_wrapper) -> tuple[str, nn.Linear]:
    if ctx.model_name == "ftt":
        model_type = "original" if ctx.model_space == "original" else "converted"
        head = model_wrapper.get_model(model_type).to_logits[-1]
        if not isinstance(head, nn.Linear):
            raise ValueError("FT-Transformer pruning expects the final to_logits layer to be Linear.")
        return f"ftt.{model_type}.to_logits[-1]", head

    if ctx.model_name == "tabnet":
        head = model_wrapper.get_model().network.tabnet.final_mapping
        if not isinstance(head, nn.Linear):
            raise ValueError("TabNet pruning expects final_mapping to be Linear.")
        return "tabnet.final_mapping", head

    if ctx.model_name == "saint":
        first_linear = next((m for m in model_wrapper.get_model().mlpfory.modules() if isinstance(m, nn.Linear)), None)
        if first_linear is None:
            raise ValueError("Could not find a Linear layer in SAINT mlpfory for pruning.")
        return "saint.mlpfory.first_linear", first_linear

    raise ValueError(f"Unsupported model for pruning: {ctx.model_name}")


def get_abs_classifier_head_forward(ctx: RunContext, model_wrapper, head: nn.Linear, num_classes: int) -> nn.Module | None:
    if int(head.weight.shape[0]) == int(num_classes):
        return None
    if ctx.model_name == "saint":
        classifier = getattr(model_wrapper.get_model(), "mlpfory", None)
        if isinstance(classifier, nn.Module):
            return classifier
    raise ValueError(
        f"ABS cannot scan {ctx.model_name} with prunable head output_dim={head.weight.shape[0]} "
        f"and num_classes={num_classes}; no compatible classifier forward module was found."
    )


def zero_classifier_inputs(ctx: RunContext, model_wrapper, prune_indices: torch.Tensor) -> str:
    indices = prune_indices.detach().cpu().long().tolist()
    if not indices:
        return "none"

    location, head = get_prunable_classifier_input(ctx, model_wrapper)
    if head.weight.shape[1] <= max(indices):
        raise ValueError(f"Pruning index {max(indices)} exceeds classifier input dimension {head.weight.shape[1]}.")
    with torch.no_grad():
        head.weight[:, indices] = 0.0
    return location


def clean_accuracy_for_model(ctx: RunContext, model_wrapper, dataset: TensorDataset) -> float:
    core = get_core(ctx, model_wrapper)
    return ctx.backend.poisoning.evaluate_core(core, dataset, ctx.batch_size, ctx.device)


def select_prune_indices_by_accuracy(
    ctx: RunContext,
    model_wrapper,
    sorted_indices: torch.Tensor,
    validation_dataset: TensorDataset,
    max_prune_rate: float,
    allowed_accuracy_drop: float,
    step_fraction: float,
) -> tuple[torch.Tensor, list[dict[str, Any]], float, str]:
    location, head = get_prunable_classifier_input(ctx, model_wrapper)
    original_weight = head.weight.detach().clone()
    total_dim = int(sorted_indices.numel())
    max_count = max(0, min(int(math.ceil(total_dim * max_prune_rate)), total_dim))
    if max_count == 0:
        return sorted_indices[:0], [], clean_accuracy_for_model(ctx, model_wrapper, validation_dataset), location

    step_count = max(1, int(math.ceil(total_dim * step_fraction)))
    baseline_acc = clean_accuracy_for_model(ctx, model_wrapper, validation_dataset)
    min_allowed_acc = baseline_acc - allowed_accuracy_drop
    best_count = 0
    history: list[dict[str, Any]] = []

    with torch.no_grad():
        for prune_count in range(step_count, max_count + step_count, step_count):
            prune_count = min(prune_count, max_count)
            head.weight.copy_(original_weight)
            if prune_count:
                idx = sorted_indices[:prune_count].to(head.weight.device).long()
                head.weight[:, idx] = 0.0
            acc = clean_accuracy_for_model(ctx, model_wrapper, validation_dataset)
            history.append({"pruned_count": prune_count, "clean_accuracy": acc})
            if acc < min_allowed_acc:
                break
            best_count = prune_count
            if prune_count == max_count:
                break
        head.weight.copy_(original_weight)

    return sorted_indices[:best_count], history, baseline_acc, location


def run_pruning(ctx: RunContext, cli_args: argparse.Namespace, baseline: dict[str, Any]) -> dict[str, Any]:
    out_dir = defense_dir(ctx, "pruning")
    model = load_poisoned_model(ctx)
    clean_subset = sample_dataset(ctx.clean_trainset, cli_args.pruning_max_clean_samples, ctx.attack_args.random_state)
    core = get_core(ctx, model)
    mean_abs = collect_mean_abs_activations(ctx, core, clean_subset, ctx.batch_size, ctx.device, cli_args.layer)
    sorted_indices = torch.argsort(mean_abs)
    prune_indices, pruning_history, pruning_baseline_acc, pruned_location = select_prune_indices_by_accuracy(
        ctx,
        model,
        sorted_indices,
        clean_subset,
        cli_args.prune_rate,
        cli_args.pruning_accuracy_drop,
        cli_args.pruning_step_fraction,
    )
    prune_count = int(prune_indices.numel())
    pruned_location = zero_classifier_inputs(ctx, model, prune_indices)
    np.savetxt(out_dir / "mean_abs_activations.csv", mean_abs.numpy(), delimiter=",")
    save_indices(out_dir / "pruned_activation_indices.csv", prune_indices.numpy())
    with (out_dir / "pruning_curve.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["pruned_count", "clean_accuracy"])
        writer.writeheader()
        writer.writerows(pruning_history)

    pruned_pre_finetune = evaluate_model(ctx, model, out_dir, "pruned")
    finetune_dataset = sample_dataset(ctx.clean_trainset, cli_args.pruning_finetune_max_samples, ctx.attack_args.random_state + 17)
    if cli_args.pruning_finetune_epochs and cli_args.pruning_finetune_epochs > 0:
        fit_existing_model(ctx, model, finetune_dataset, cli_args.pruning_finetune_epochs)
        zero_classifier_inputs(ctx, model, prune_indices)
    saved_model_path = save_model_for_context(ctx, model, out_dir / "defended_model.pth")
    defended = evaluate_model(ctx, model, out_dir, "defended")
    return finalize_result(
        ctx,
        "pruning",
        out_dir,
        baseline,
        defended,
        {
            "prune_rate": cli_args.prune_rate,
            "pruning_accuracy_drop": cli_args.pruning_accuracy_drop,
            "pruning_step_fraction": cli_args.pruning_step_fraction,
            "clean_validation_accuracy_before_pruning": pruning_baseline_acc,
            "pruned_count": prune_count,
            "activation_dim": int(mean_abs.numel()),
            "pruned_location": pruned_location,
            "pruned_pre_finetune_cda": pruned_pre_finetune["cda"],
            "pruned_pre_finetune_asr": pruned_pre_finetune["asr"],
            "finetune_epochs": cli_args.pruning_finetune_epochs,
            "finetune_samples": len(finetune_dataset),
            "mean_abs_activations_path": str(out_dir / "mean_abs_activations.csv"),
            "pruned_activation_indices_path": str(out_dir / "pruned_activation_indices.csv"),
            "pruning_curve_path": str(out_dir / "pruning_curve.csv"),
            "defended_model_path": str(saved_model_path),
        },
    )


def run_anp(ctx: RunContext, cli_args: argparse.Namespace, baseline: dict[str, Any]) -> dict[str, Any]:
    out_dir = defense_dir(ctx, "anp")
    progress_log(cli_args, f"[ANP] output_dir={out_dir}")
    model = load_poisoned_model(ctx)
    core = get_core(ctx, model)
    pruned_location, head = get_prunable_classifier_input(ctx, model)
    clean_subset = sample_dataset(ctx.clean_trainset, cli_args.anp_max_clean_samples, ctx.attack_args.random_state + 83)
    progress_log(
        cli_args,
        f"[ANP] start: layer={cli_args.layer}, clean_samples={len(clean_subset)}, "
        f"head={pruned_location}, activation_dim={head.weight.shape[1]}, baseline_cda={baseline['cda']:.6f}, baseline_asr={baseline['asr']:.6f}",
    )
    anp_result = optimize_adversarial_neuron_masks(
        model_core=core,
        model_interface=ctx.backend.model_interface,
        head=head,
        clean_dataset=clean_subset,
        layer_name=cli_args.layer,
        batch_size=ctx.batch_size,
        device=ctx.device,
        epochs=cli_args.anp_epochs,
        lr=cli_args.anp_lr,
        momentum=cli_args.anp_momentum,
        anp_eps=cli_args.anp_eps,
        anp_steps=cli_args.anp_steps,
        anp_alpha=cli_args.anp_alpha,
        verbose=progress_enabled(cli_args),
    )
    mask_values = anp_result.mask_values
    sorted_indices = mask_values_to_sorted_indices(mask_values)
    save_anp_mask_values(out_dir / "mask_values.csv", mask_values, layer_name=cli_args.layer)
    save_anp_network_mask_values(out_dir / "network_mask_values.csv", anp_result.network_mask_values)
    save_anp_history(out_dir / "mask_optimization_history.csv", anp_result.history)
    mask_summary = summarize_mask_values(mask_values)
    progress_log(
        cli_args,
        f"[ANP] mask summary: min={mask_summary['min']:.6f}, mean={mask_summary['mean']:.6f}, "
        f"median={mask_summary['median']:.6f}, max={mask_summary['max']:.6f}",
    )

    prune_indices, pruning_history, pruning_baseline_acc, _ = select_prune_indices_by_accuracy(
        ctx,
        model,
        sorted_indices,
        clean_subset,
        cli_args.anp_prune_rate,
        cli_args.anp_accuracy_drop,
        cli_args.anp_step_fraction,
    )
    prune_count = int(prune_indices.numel())
    pruned_location = zero_classifier_inputs(ctx, model, prune_indices)
    progress_log(
        cli_args,
        f"[ANP] pruning selected: baseline_clean_acc={pruning_baseline_acc:.6f}, "
        f"history_steps={len(pruning_history)}, pruned_count={prune_count}, location={pruned_location}",
    )
    if pruning_history:
        last_row = pruning_history[-1]
        progress_log(
            cli_args,
            f"[ANP] last pruning trial: pruned_count={last_row['pruned_count']}, clean_acc={last_row['clean_accuracy']:.6f}",
        )
    if prune_count == 0:
        progress_log(cli_args, "[ANP] warning: no neurons were pruned. Try increasing --anp_prune_rate or --anp_accuracy_drop.")
    save_indices(out_dir / "pruned_neuron_indices.csv", prune_indices.numpy())
    with (out_dir / "anp_pruning_curve.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["pruned_count", "clean_accuracy"])
        writer.writeheader()
        writer.writerows(pruning_history)

    pruned_pre_finetune = evaluate_model(ctx, model, out_dir, "pruned")
    progress_log(
        cli_args,
        f"[ANP] after pruning before finetune: CDA={pruned_pre_finetune['cda']:.6f}, ASR={pruned_pre_finetune['asr']:.6f}",
    )
    finetune_dataset = sample_dataset(ctx.clean_trainset, cli_args.anp_finetune_max_samples, ctx.attack_args.random_state + 89)
    if cli_args.anp_finetune_epochs and cli_args.anp_finetune_epochs > 0:
        progress_log(cli_args, f"[ANP] finetune: epochs={cli_args.anp_finetune_epochs}, samples={len(finetune_dataset)}")
        fit_existing_model(ctx, model, finetune_dataset, cli_args.anp_finetune_epochs)
        zero_classifier_inputs(ctx, model, prune_indices)
    saved_model_path = save_model_for_context(ctx, model, out_dir / "defended_model.pth")
    defended = evaluate_model(ctx, model, out_dir, "defended")
    progress_log(
        cli_args,
        f"[ANP] finished: defended_CDA={defended['cda']:.6f}, defended_ASR={defended['asr']:.6f}, "
        f"ASR_reduction={baseline['asr'] - defended['asr']:.6f}",
    )
    return finalize_result(
        ctx,
        "anp",
        out_dir,
        baseline,
        defended,
        {
            "layer": cli_args.layer,
            "activation_dim": int(anp_result.activation_dim),
            "mask_scope": anp_result.mask_scope,
            "network_mask_count": len(anp_result.network_mask_values),
            "mask_summary": mask_summary,
            "mask_optimization_samples": len(clean_subset),
            "mask_optimization_epochs": cli_args.anp_epochs,
            "anp_lr": cli_args.anp_lr,
            "anp_momentum": cli_args.anp_momentum,
            "anp_eps": cli_args.anp_eps,
            "anp_steps": cli_args.anp_steps,
            "anp_alpha": cli_args.anp_alpha,
            "anp_prune_rate": cli_args.anp_prune_rate,
            "anp_accuracy_drop": cli_args.anp_accuracy_drop,
            "anp_step_fraction": cli_args.anp_step_fraction,
            "clean_validation_accuracy_before_pruning": pruning_baseline_acc,
            "pruned_count": prune_count,
            "pruned_location": pruned_location,
            "pruned_pre_finetune_cda": pruned_pre_finetune["cda"],
            "pruned_pre_finetune_asr": pruned_pre_finetune["asr"],
            "finetune_epochs": cli_args.anp_finetune_epochs,
            "finetune_samples": len(finetune_dataset) if cli_args.anp_finetune_epochs and cli_args.anp_finetune_epochs > 0 else 0,
            "mask_values_path": str(out_dir / "mask_values.csv"),
            "network_mask_values_path": str(out_dir / "network_mask_values.csv"),
            "mask_optimization_history_path": str(out_dir / "mask_optimization_history.csv"),
            "pruned_neuron_indices_path": str(out_dir / "pruned_neuron_indices.csv"),
            "anp_pruning_curve_path": str(out_dir / "anp_pruning_curve.csv"),
            "defended_model_path": str(saved_model_path),
        },
    )


def run_rnp(ctx: RunContext, cli_args: argparse.Namespace, baseline: dict[str, Any]) -> dict[str, Any]:
    out_dir = defense_dir(ctx, "rnp")
    progress_log(cli_args, f"[RNP] output_dir={out_dir}")
    model = load_poisoned_model(ctx)
    core = get_core(ctx, model)
    clean_subset = sample_dataset(ctx.clean_trainset, cli_args.rnp_max_clean_samples, ctx.attack_args.random_state + 97)
    _, rnp_head = get_prunable_classifier_input(ctx, model)
    progress_log(
        cli_args,
        f"[RNP] start: layer={cli_args.layer}, clean_samples={len(clean_subset)}, "
        f"activation_dim={rnp_head.weight.shape[1]}, baseline_cda={baseline['cda']:.6f}, baseline_asr={baseline['asr']:.6f}",
    )
    rnp_result = reconstructive_neuron_pruning_scores(
        model_core=core,
        model_interface=ctx.backend.model_interface,
        clean_dataset=clean_subset,
        layer_name=cli_args.layer,
        batch_size=ctx.batch_size,
        device=ctx.device,
        unlearning_epochs=cli_args.rnp_unlearning_epochs,
        unlearning_lr=cli_args.rnp_unlearning_lr,
        unlearning_momentum=cli_args.rnp_unlearning_momentum,
        unlearning_weight_decay=cli_args.rnp_unlearning_weight_decay,
        clean_threshold=cli_args.rnp_clean_threshold,
        grad_clip=cli_args.rnp_grad_clip,
        recovering_epochs=cli_args.rnp_recovering_epochs,
        recovering_lr=cli_args.rnp_recovering_lr,
        recovering_momentum=cli_args.rnp_recovering_momentum,
        alpha=cli_args.rnp_alpha,
        verbose=progress_enabled(cli_args),
    )
    mask_values = rnp_result.mask_values
    sorted_indices = mask_values_to_sorted_indices(mask_values)
    save_rnp_mask_values(out_dir / "mask_values.csv", mask_values, layer_name=cli_args.layer)
    save_rnp_network_mask_values(out_dir / "network_mask_values.csv", rnp_result.network_mask_values)
    mask_summary = summarize_mask_values(mask_values)
    progress_log(
        cli_args,
        f"[RNP] mask summary: min={mask_summary['min']:.6f}, mean={mask_summary['mean']:.6f}, "
        f"median={mask_summary['median']:.6f}, max={mask_summary['max']:.6f}",
    )
    save_rnp_history(
        out_dir / "unlearning_history.csv",
        rnp_result.unlearn_history,
        ["epoch", "loss", "clean_accuracy", "lr"],
    )
    save_rnp_history(
        out_dir / "recovering_history.csv",
        rnp_result.recover_history,
        [
            "epoch",
            "loss",
            "clean_accuracy",
            "mask_min",
            "mask_mean",
            "mask_max",
            "network_mask_min",
            "network_mask_mean",
            "network_mask_max",
        ],
    )

    prune_indices, pruning_history, pruning_baseline_acc, _ = select_prune_indices_by_accuracy(
        ctx,
        model,
        sorted_indices,
        clean_subset,
        cli_args.rnp_prune_rate,
        cli_args.rnp_accuracy_drop,
        cli_args.rnp_step_fraction,
    )
    prune_count = int(prune_indices.numel())
    pruned_location = zero_classifier_inputs(ctx, model, prune_indices)
    progress_log(
        cli_args,
        f"[RNP] pruning selected: baseline_clean_acc={pruning_baseline_acc:.6f}, "
        f"history_steps={len(pruning_history)}, pruned_count={prune_count}, location={pruned_location}",
    )
    if pruning_history:
        last_row = pruning_history[-1]
        progress_log(
            cli_args,
            f"[RNP] last pruning trial: pruned_count={last_row['pruned_count']}, clean_acc={last_row['clean_accuracy']:.6f}",
        )
    if prune_count == 0:
        progress_log(cli_args, "[RNP] warning: no neurons were pruned. Try increasing --rnp_prune_rate or --rnp_accuracy_drop.")
    save_indices(out_dir / "pruned_neuron_indices.csv", prune_indices.numpy())
    with (out_dir / "rnp_pruning_curve.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["pruned_count", "clean_accuracy"])
        writer.writeheader()
        writer.writerows(pruning_history)

    pruned_pre_finetune = evaluate_model(ctx, model, out_dir, "pruned")
    progress_log(
        cli_args,
        f"[RNP] after pruning before finetune: CDA={pruned_pre_finetune['cda']:.6f}, ASR={pruned_pre_finetune['asr']:.6f}",
    )
    finetune_dataset = sample_dataset(ctx.clean_trainset, cli_args.rnp_finetune_max_samples, ctx.attack_args.random_state + 101)
    if cli_args.rnp_finetune_epochs and cli_args.rnp_finetune_epochs > 0:
        progress_log(cli_args, f"[RNP] finetune: epochs={cli_args.rnp_finetune_epochs}, samples={len(finetune_dataset)}")
        fit_existing_model(ctx, model, finetune_dataset, cli_args.rnp_finetune_epochs)
        zero_classifier_inputs(ctx, model, prune_indices)
    saved_model_path = save_model_for_context(ctx, model, out_dir / "defended_model.pth")
    defended = evaluate_model(ctx, model, out_dir, "defended")
    progress_log(
        cli_args,
        f"[RNP] finished: defended_CDA={defended['cda']:.6f}, defended_ASR={defended['asr']:.6f}, "
        f"ASR_reduction={baseline['asr'] - defended['asr']:.6f}",
    )
    return finalize_result(
        ctx,
        "rnp",
        out_dir,
        baseline,
        defended,
        {
            "layer": cli_args.layer,
            "activation_dim": int(rnp_result.activation_dim),
            "mask_scope": rnp_result.mask_scope,
            "network_mask_count": len(rnp_result.network_mask_values),
            "mask_summary": mask_summary,
            "defense_samples": len(clean_subset),
            "unlearning_epochs": cli_args.rnp_unlearning_epochs,
            "stopped_unlearning_epoch": rnp_result.stopped_unlearning_epoch,
            "unlearning_lr": cli_args.rnp_unlearning_lr,
            "unlearning_momentum": cli_args.rnp_unlearning_momentum,
            "unlearning_weight_decay": cli_args.rnp_unlearning_weight_decay,
            "clean_threshold": cli_args.rnp_clean_threshold,
            "grad_clip": cli_args.rnp_grad_clip,
            "recovering_epochs": cli_args.rnp_recovering_epochs,
            "recovering_lr": cli_args.rnp_recovering_lr,
            "recovering_momentum": cli_args.rnp_recovering_momentum,
            "alpha": cli_args.rnp_alpha,
            "rnp_prune_rate": cli_args.rnp_prune_rate,
            "rnp_accuracy_drop": cli_args.rnp_accuracy_drop,
            "rnp_step_fraction": cli_args.rnp_step_fraction,
            "clean_validation_accuracy_before_pruning": pruning_baseline_acc,
            "pruned_count": prune_count,
            "pruned_location": pruned_location,
            "pruned_pre_finetune_cda": pruned_pre_finetune["cda"],
            "pruned_pre_finetune_asr": pruned_pre_finetune["asr"],
            "finetune_epochs": cli_args.rnp_finetune_epochs,
            "finetune_samples": len(finetune_dataset) if cli_args.rnp_finetune_epochs and cli_args.rnp_finetune_epochs > 0 else 0,
            "mask_values_path": str(out_dir / "mask_values.csv"),
            "network_mask_values_path": str(out_dir / "network_mask_values.csv"),
            "unlearning_history_path": str(out_dir / "unlearning_history.csv"),
            "recovering_history_path": str(out_dir / "recovering_history.csv"),
            "pruned_neuron_indices_path": str(out_dir / "pruned_neuron_indices.csv"),
            "rnp_pruning_curve_path": str(out_dir / "rnp_pruning_curve.csv"),
            "defended_model_path": str(saved_model_path),
        },
    )


def run_abs(ctx: RunContext, cli_args: argparse.Namespace, baseline: dict[str, Any]) -> dict[str, Any]:
    out_dir = defense_dir(ctx, "abs")
    triggers_dir = ctx.backend.utils.ensure_dir(out_dir / "recovered_triggers")
    progress_log(cli_args, f"[ABS] output_dir={out_dir}")
    model = load_poisoned_model(ctx)
    core = get_core(ctx, model)
    pruned_location, head = get_prunable_classifier_input(ctx, model)
    clean_subset = sample_dataset(ctx.clean_trainset, cli_args.abs_max_clean_samples, ctx.attack_args.random_state + 113)
    scan_subset = sample_dataset(clean_subset, cli_args.abs_scan_samples, ctx.attack_args.random_state + 117)
    progress_log(
        cli_args,
        f"[ABS] start: layer={cli_args.layer}, clean_samples={len(clean_subset)}, scan_samples={len(scan_subset)}, "
        f"head={pruned_location}, activation_dim={head.weight.shape[1]}, baseline_cda={baseline['cda']:.6f}, baseline_asr={baseline['asr']:.6f}",
    )
    x_clean, y_clean = ctx.backend.utils.dataset_to_tensors(clean_subset)
    feature_min = x_clean.min(dim=0).values.float()
    feature_max = x_clean.max(dim=0).values.float()
    feature_span = torch.clamp(feature_max - feature_min, min=1e-6)
    feature_max = feature_min + feature_span
    num_classes = int(getattr(ctx.data_obj, "num_classes", int(y_clean.max()) + 1))
    abs_head_forward = get_abs_classifier_head_forward(ctx, model, head, num_classes)

    candidates, scan_metadata = scan_neuron_stimulation(
        model_core=core,
        model_interface=ctx.backend.model_interface,
        head=head,
        head_forward=abs_head_forward,
        clean_dataset=scan_subset,
        layer_name=cli_args.layer,
        batch_size=ctx.batch_size,
        device=ctx.device,
        num_classes=num_classes,
        scan_steps=cli_args.abs_scan_steps,
        std_multiplier=cli_args.abs_stimulus_std_multiplier,
        min_span=cli_args.abs_stimulus_min_span,
        top_candidates=cli_args.abs_top_candidates,
        max_scan_neurons=cli_args.abs_max_scan_neurons,
        verbose=progress_enabled(cli_args),
    )
    save_abs_candidates(out_dir / "stimulation_candidates.csv", candidates)

    candidate_pool = candidates
    target_candidate_count = sum(1 for candidate in candidates if int(candidate.target_label) == int(ctx.target_label))
    if cli_args.abs_target_aware:
        candidate_pool = [candidate for candidate in candidates if int(candidate.target_label) == int(ctx.target_label)]
        progress_log(
            cli_args,
            f"[ABS] target-aware candidate filter: target_label={ctx.target_label}, "
            f"kept={len(candidate_pool)}/{len(candidates)}",
        )
    verification_candidates = candidate_pool[: min(len(candidate_pool), cli_args.abs_verify_top_candidates)]
    progress_log(
        cli_args,
        f"[ABS] reverse verification: candidates={len(verification_candidates)}, "
        f"steps={cli_args.abs_reverse_steps}, batch_size={cli_args.abs_reverse_batch_size or ctx.batch_size}",
    )
    trigger_results = verify_abs_candidates(
        model_core=core,
        model_interface=ctx.backend.model_interface,
        candidates=verification_candidates,
        clean_dataset=clean_subset,
        layer_name=cli_args.layer,
        batch_size=cli_args.abs_reverse_batch_size or ctx.batch_size,
        device=ctx.device,
        steps=cli_args.abs_reverse_steps,
        lr=cli_args.abs_reverse_lr,
        train_fraction=cli_args.abs_trigger_train_fraction,
        feature_min=feature_min,
        feature_max=feature_max,
        max_mask_fraction=cli_args.abs_max_mask_fraction,
        target_ce_weight=cli_args.abs_target_ce_weight,
        activation_weight=cli_args.abs_activation_weight,
        other_neuron_weight=cli_args.abs_other_neuron_weight,
        mask_l1_weight=cli_args.abs_mask_l1_weight,
        mask_size_weight=cli_args.abs_mask_size_weight,
        similarity_weight=cli_args.abs_similarity_weight,
        seed=ctx.attack_args.random_state + 121,
        verbose=progress_enabled(cli_args),
    )
    save_abs_trigger_results(out_dir / "trigger_verification.csv", trigger_results)
    trigger_artifacts = [
        save_abs_trigger_artifacts(triggers_dir, result)
        for result in trigger_results
    ]

    verified_for_mitigation = [result for result in trigger_results if result.reverse_asr >= cli_args.abs_min_reverse_asr]
    progress_log(
        cli_args,
        f"[ABS] verified candidates above min_reverse_asr={cli_args.abs_min_reverse_asr}: "
        f"{len(verified_for_mitigation)}/{len(trigger_results)}",
    )
    sorted_neurons: list[int] = []
    for result in verified_for_mitigation:
        if int(result.neuron_index) not in sorted_neurons:
            sorted_neurons.append(int(result.neuron_index))
    sorted_indices = torch.tensor(sorted_neurons, dtype=torch.long)
    prune_indices, pruning_history, pruning_baseline_acc, _ = select_prune_indices_by_accuracy(
        ctx,
        model,
        sorted_indices,
        clean_subset,
        cli_args.abs_prune_rate,
        cli_args.abs_accuracy_drop,
        cli_args.abs_step_fraction,
    )
    prune_count = int(prune_indices.numel())
    pruned_location = zero_classifier_inputs(ctx, model, prune_indices)
    progress_log(
        cli_args,
        f"[ABS] pruning selected: baseline_clean_acc={pruning_baseline_acc:.6f}, "
        f"history_steps={len(pruning_history)}, pruned_count={prune_count}, location={pruned_location}",
    )
    if pruning_history:
        last_row = pruning_history[-1]
        progress_log(
            cli_args,
            f"[ABS] last pruning trial: pruned_count={last_row['pruned_count']}, clean_acc={last_row['clean_accuracy']:.6f}",
        )
    if prune_count == 0:
        progress_log(
            cli_args,
            "[ABS] warning: no neurons were pruned. Try lowering --abs_min_reverse_asr or increasing --abs_prune_rate/--abs_accuracy_drop.",
        )
    save_indices(out_dir / "pruned_neuron_indices.csv", prune_indices.numpy())
    with (out_dir / "abs_pruning_curve.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["pruned_count", "clean_accuracy"])
        writer.writeheader()
        writer.writerows(pruning_history)

    pruned_pre_finetune = evaluate_model(ctx, model, out_dir, "pruned")
    progress_log(
        cli_args,
        f"[ABS] after pruning before finetune: CDA={pruned_pre_finetune['cda']:.6f}, ASR={pruned_pre_finetune['asr']:.6f}",
    )
    finetune_dataset = sample_dataset(ctx.clean_trainset, cli_args.abs_finetune_max_samples, ctx.attack_args.random_state + 127)
    if cli_args.abs_finetune_epochs and cli_args.abs_finetune_epochs > 0:
        progress_log(cli_args, f"[ABS] finetune: epochs={cli_args.abs_finetune_epochs}, samples={len(finetune_dataset)}")
        fit_existing_model(ctx, model, finetune_dataset, cli_args.abs_finetune_epochs)
        zero_classifier_inputs(ctx, model, prune_indices)
    saved_model_path = save_model_for_context(ctx, model, out_dir / "defended_model.pth")
    defended = evaluate_model(ctx, model, out_dir, "defended")
    progress_log(
        cli_args,
        f"[ABS] finished: defended_CDA={defended['cda']:.6f}, defended_ASR={defended['asr']:.6f}, "
        f"ASR_reduction={baseline['asr'] - defended['asr']:.6f}",
    )

    best_result = trigger_results[0] if trigger_results else None
    return finalize_result(
        ctx,
        "abs",
        out_dir,
        baseline,
        defended,
        {
            "layer": cli_args.layer,
            "activation_dim": int(scan_metadata.get("activation_dim", 0)),
            "scan_metadata": scan_metadata,
            "reverse_selection": "best_validation_reverse_asr_then_smaller_mask",
            "scan_samples": len(scan_subset),
            "verification_samples": len(clean_subset),
            "candidate_count": len(candidates),
            "target_candidate_count": target_candidate_count,
            "verified_candidate_count": len(trigger_results),
            "target_aware": bool(cli_args.abs_target_aware),
            "detected_label": None if best_result is None else int(best_result.target_label),
            "detected_neuron": None if best_result is None else int(best_result.neuron_index),
            "best_reverse_asr": None if best_result is None else float(best_result.reverse_asr),
            "best_abs_score": None if best_result is None else float(best_result.abs_score),
            "best_mask_l1": None if best_result is None else float(best_result.mask_l1),
            "min_reverse_asr": cli_args.abs_min_reverse_asr,
            "mitigated_candidate_count": len(verified_for_mitigation),
            "abs_prune_rate": cli_args.abs_prune_rate,
            "abs_accuracy_drop": cli_args.abs_accuracy_drop,
            "abs_step_fraction": cli_args.abs_step_fraction,
            "clean_validation_accuracy_before_pruning": pruning_baseline_acc,
            "pruned_count": prune_count,
            "pruned_location": pruned_location,
            "pruned_pre_finetune_cda": pruned_pre_finetune["cda"],
            "pruned_pre_finetune_asr": pruned_pre_finetune["asr"],
            "finetune_epochs": cli_args.abs_finetune_epochs,
            "finetune_samples": len(finetune_dataset) if cli_args.abs_finetune_epochs and cli_args.abs_finetune_epochs > 0 else 0,
            "stimulation_candidates_path": str(out_dir / "stimulation_candidates.csv"),
            "trigger_verification_path": str(out_dir / "trigger_verification.csv"),
            "trigger_artifacts": trigger_artifacts,
            "pruned_neuron_indices_path": str(out_dir / "pruned_neuron_indices.csv"),
            "abs_pruning_curve_path": str(out_dir / "abs_pruning_curve.csv"),
            "defended_model_path": str(saved_model_path),
        },
    )


class FeatureCorrelations:
    def __init__(self, powers: np.ndarray):
        self.powers = list(powers)
        self.medians: list[torch.Tensor] = []
        self.mads: list[torch.Tensor] = []
        self.num_feature = 1

    def g_p(self, features: torch.Tensor, power: float) -> torch.Tensor:
        temp = features.detach().reshape(features.shape[0], -1) ** power
        gram = torch.matmul(temp.unsqueeze(2), temp.unsqueeze(1))
        gram = gram.sign() * torch.abs(gram) ** (1 / power)
        tri = torch.triu_indices(gram.shape[1], gram.shape[2], device=gram.device)
        triangular = gram[:, tri[0], tri[1]]
        self.num_feature = max(1, triangular.shape[-1])
        return triangular

    def train(self, features: torch.Tensor) -> None:
        self.medians = []
        self.mads = []
        for power in self.powers:
            gram = self.g_p(features, power)
            median = gram.median(dim=0, keepdim=True)[0]
            mad = torch.abs(gram - median).median(dim=0, keepdim=True)[0]
            self.medians.append(median)
            self.mads.append(mad)

    def deviations(self, features: torch.Tensor) -> np.ndarray:
        dev = 0
        for power, median, mad in zip(self.powers, self.medians, self.mads):
            gram = self.g_p(features, power)
            mins = median - mad * 10
            maxs = median + mad * 10
            dev += (F.relu(mins - gram) / torch.abs(mins + 1e-6)).sum(dim=1, keepdim=True)
            dev += (F.relu(gram - maxs) / torch.abs(maxs + 1e-6)).sum(dim=1, keepdim=True)
        return (dev.cpu().numpy().reshape(-1) / self.num_feature / max(1, len(self.powers))).astype(np.float64)


def beatrix_deviations(detector: FeatureCorrelations, features: torch.Tensor, batch_size: int) -> np.ndarray:
    n = int(features.shape[0])
    if n == 0:
        return np.asarray([], dtype=np.float64)
    if batch_size <= 0 or n <= batch_size:
        return detector.deviations(features)
    chunks = []
    for start in range(0, n, batch_size):
        chunks.append(detector.deviations(features[start : start + batch_size]))
    return np.concatenate(chunks).astype(np.float64)


def determine_beatrix_threshold(
    clean_features: torch.Tensor,
    powers: np.ndarray,
    quantile: float,
    bootstrap_splits: int,
    seed: int,
) -> float:
    n = int(clean_features.shape[0])
    if n < 2:
        return float("inf")

    splits = max(2, min(int(bootstrap_splits), n))
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=generator)
    folds = torch.tensor_split(perm, splits)
    scores: list[np.ndarray] = []
    all_idx = torch.arange(n)
    for fold in folds:
        if fold.numel() == 0 or fold.numel() == n:
            continue
        test_mask = torch.zeros(n, dtype=torch.bool)
        test_mask[fold] = True
        train_idx = all_idx[~test_mask]
        if train_idx.numel() == 0:
            continue
        detector = FeatureCorrelations(powers)
        detector.train(clean_features[train_idx])
        scores.append(detector.deviations(clean_features[fold]))

    if not scores:
        detector = FeatureCorrelations(powers)
        detector.train(clean_features)
        scores.append(detector.deviations(clean_features))
    return float(np.quantile(np.concatenate(scores), quantile))


def sample_beatrix_group(features: torch.Tensor, max_samples: int, seed: int) -> torch.Tensor:
    if max_samples <= 0 or features.shape[0] <= max_samples:
        return features
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(features.shape[0], generator=generator)[:max_samples]
    return features[indices]


def beatrix_gaussian_kernel(
    features: torch.Tensor,
    *,
    kernel_mul: float = 2.0,
    kernel_num: int = 2,
) -> torch.Tensor:
    features = features.detach().float().flatten(start_dim=1)
    distances = torch.cdist(features, features, p=2).pow(2)
    positive = distances[distances > 0]
    if positive.numel() == 0:
        bandwidth = torch.tensor(1.0, dtype=features.dtype, device=features.device)
    else:
        bandwidth = positive.median()
    bandwidth = torch.clamp(bandwidth / (kernel_mul ** (kernel_num // 2)), min=1e-6)
    kernels = [torch.exp(-distances / (bandwidth * (kernel_mul ** idx))) for idx in range(kernel_num)]
    return sum(kernels)


def beatrix_mmd_statistics(
    clean_group: torch.Tensor,
    suspicious_group: torch.Tensor,
    *,
    rmmd_lambda_p: float,
    rmmd_lambda_q: float,
) -> dict[str, float]:
    if clean_group.shape[0] == 0 or suspicious_group.shape[0] == 0:
        return {"kmmd": 0.0, "rmmd": 0.0}

    x = clean_group.detach().float().flatten(start_dim=1)
    y = suspicious_group.detach().float().flatten(start_dim=1)
    n = int(x.shape[0])
    m = int(y.shape[0])
    kernel = beatrix_gaussian_kernel(torch.cat([x, y], dim=0))
    k_xx = kernel[:n, :n].mean()
    k_yy = kernel[n:, n:].mean()
    k_xy = kernel[:n, n:].mean()
    mmd2 = k_xx + k_yy - 2.0 * k_xy
    scale = float(m * n) / float(m + n)
    kmmd = scale * mmd2
    rmmd = scale * (mmd2 - float(rmmd_lambda_p) * k_xx - float(rmmd_lambda_q) * k_yy)
    return {
        "kmmd": float(kmmd.detach().cpu().item()),
        "rmmd": float(rmmd.detach().cpu().item()),
    }


def beatrix_mad_anomaly_scores(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    if values.size == 0:
        return np.asarray([], dtype=np.float64), 0.0, 0.0
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    scores = np.abs(values - median) / (1.4826 * (mad + 1e-6))
    return scores.astype(np.float64), median, mad


def calibrate_beatrix_clean_null_statistic(
    *,
    clean_features: torch.Tensor,
    powers: np.ndarray,
    deviation_quantile: float,
    bootstrap_splits: int,
    clean_data_per_class: int,
    deviation_batch_size: int,
    statistic_name: str,
    rmmd_lambda_p: float,
    rmmd_lambda_q: float,
    mmd_max_samples: int,
    statistic_quantile: float,
    seed: int,
) -> dict[str, float]:
    n = int(clean_features.shape[0])
    if n < 2:
        return {
            "threshold": float("inf"),
            "median": 0.0,
            "mad": 0.0,
            "sample_count": 0.0,
        }

    splits = max(2, min(int(bootstrap_splits), n))
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=generator)
    folds = torch.tensor_split(perm, splits)
    all_idx = torch.arange(n)
    clean_stats: list[float] = []

    for split_id, fold in enumerate(folds):
        if fold.numel() == 0 or fold.numel() == n:
            continue
        test_mask = torch.zeros(n, dtype=torch.bool)
        test_mask[fold] = True
        train_idx = all_idx[~test_mask]
        if train_idx.numel() < 2:
            continue

        defend_count = min(int(clean_data_per_class), int(train_idx.numel()))
        defend_perm = torch.randperm(train_idx.numel(), generator=generator)[:defend_count]
        defend = clean_features[train_idx[defend_perm]]
        if defend.shape[0] < 2:
            continue

        threshold = determine_beatrix_threshold(
            defend,
            powers,
            deviation_quantile,
            bootstrap_splits,
            seed + split_id * 31 + 7,
        )
        detector = FeatureCorrelations(powers)
        detector.train(defend)
        heldout = clean_features[fold]
        heldout_scores = beatrix_deviations(detector, heldout, deviation_batch_size)
        clean_group = heldout[heldout_scores <= threshold]
        suspicious_group = heldout[heldout_scores > threshold]
        if clean_group.shape[0] == 0 or suspicious_group.shape[0] == 0:
            clean_stats.append(0.0)
            continue

        clean_group = sample_beatrix_group(clean_group, mmd_max_samples, seed + split_id * 31 + 11)
        suspicious_group = sample_beatrix_group(suspicious_group, mmd_max_samples, seed + split_id * 31 + 13)
        mmd_stats = beatrix_mmd_statistics(
            clean_group,
            suspicious_group,
            rmmd_lambda_p=rmmd_lambda_p,
            rmmd_lambda_q=rmmd_lambda_q,
        )
        clean_stats.append(float(mmd_stats[statistic_name]))

    if not clean_stats:
        return {
            "threshold": float("inf"),
            "median": 0.0,
            "mad": 0.0,
            "sample_count": 0.0,
        }

    values = np.asarray(clean_stats, dtype=np.float64)
    return {
        "threshold": float(np.quantile(values, statistic_quantile)),
        "median": float(np.median(values)),
        "mad": float(np.median(np.abs(values - np.median(values)))),
        "sample_count": float(values.size),
    }


def write_defense_progress(ctx: RunContext, out_dir: Path, defense_name: str, stage: str, **values: Any) -> None:
    progress = {
        "defense": defense_name,
        "stage": stage,
        "run_dir": str(ctx.run_dir),
        **values,
    }
    ctx.backend.utils.save_json(out_dir / "progress.json", progress)


def run_beatrix(ctx: RunContext, cli_args: argparse.Namespace, baseline: dict[str, Any]) -> dict[str, Any]:
    out_dir = defense_dir(ctx, "beatrix")
    safeguard_active = large_dataset_safeguard_active(ctx, cli_args)
    effective_max_clean_samples = effective_sample_limit(
        cli_args.beatrix_max_clean_samples,
        cli_args.beatrix_large_max_clean_samples,
        safeguard_active,
    )
    effective_max_poison_samples = effective_sample_limit(
        cli_args.beatrix_max_poison_samples,
        cli_args.beatrix_large_max_poison_samples,
        safeguard_active,
    )
    effective_max_poison_samples_per_class = effective_sample_limit(
        cli_args.beatrix_max_poison_samples_per_class,
        cli_args.beatrix_large_max_poison_samples_per_class,
        safeguard_active,
    )
    effective_deviation_batch_size = effective_positive_int(
        cli_args.beatrix_deviation_batch_size,
        cli_args.beatrix_large_deviation_batch_size,
        safeguard_active,
    )
    effective_max_power = effective_positive_int(
        cli_args.beatrix_max_power,
        cli_args.beatrix_large_max_power,
        safeguard_active,
    )
    effective_bootstrap_splits = effective_positive_int(
        cli_args.beatrix_bootstrap_splits,
        cli_args.beatrix_large_bootstrap_splits,
        safeguard_active,
    )
    effective_mmd_max_samples = effective_positive_int(
        cli_args.beatrix_mmd_max_samples,
        cli_args.beatrix_large_mmd_max_samples,
        safeguard_active,
    )
    effective_retrain_epochs_value = effective_retrain_epochs(
        cli_args.retrain_epochs,
        cli_args.beatrix_large_retrain_epochs,
        safeguard_active,
    )
    write_defense_progress(
        ctx,
        out_dir,
        "beatrix",
        "started",
        large_dataset_safeguard=large_safeguard_details(ctx, safeguard_active),
        max_clean_samples=effective_max_clean_samples,
        max_poison_samples=effective_max_poison_samples,
        max_poison_samples_per_class=effective_max_poison_samples_per_class,
        deviation_batch_size=effective_deviation_batch_size,
        max_power=effective_max_power,
        bootstrap_splits=effective_bootstrap_splits,
        mmd_max_samples=effective_mmd_max_samples,
        retrain_epochs=effective_retrain_epochs_value,
    )
    model = load_poisoned_model(ctx)
    core = get_core(ctx, model)
    write_defense_progress(
        ctx,
        out_dir,
        "beatrix",
        "model_loaded",
        large_dataset_safeguard=large_safeguard_details(ctx, safeguard_active),
        device=str(ctx.device),
        batch_size=ctx.batch_size,
    )
    clean_dataset = sample_dataset(ctx.clean_trainset, effective_max_clean_samples, ctx.attack_args.random_state)
    poison_dataset, poison_original_indices = sample_dataset_by_label_caps(
        ctx.poisoned_trainset,
        effective_max_poison_samples,
        effective_max_poison_samples_per_class,
        ctx.attack_args.random_state + 103,
    )
    progress_log(
        cli_args,
        "[Beatrix] scoring sampled data: "
        f"clean={len(clean_dataset)}/{len(ctx.clean_trainset)}, "
        f"poison={len(poison_dataset)}/{len(ctx.poisoned_trainset)}, "
        f"per_class_cap={effective_max_poison_samples_per_class}, "
        f"deviation_batch={effective_deviation_batch_size}, "
        f"max_power={effective_max_power}, safeguard={safeguard_active}",
    )
    write_defense_progress(
        ctx,
        out_dir,
        "beatrix",
        "extracting_features",
        clean_samples=len(clean_dataset),
        clean_total=len(ctx.clean_trainset),
        poison_samples=len(poison_dataset),
        poison_total=len(ctx.poisoned_trainset),
    )
    clean_features, clean_labels, clean_preds = extract_features_and_labels(
        ctx,
        core,
        clean_dataset,
        ctx.batch_size,
        ctx.device,
        cli_args.layer,
    )
    poison_features, poison_labels, poison_preds = extract_features_and_labels(
        ctx,
        core,
        poison_dataset,
        ctx.batch_size,
        ctx.device,
        cli_args.layer,
    )
    write_defense_progress(
        ctx,
        out_dir,
        "beatrix",
        "class_scoring",
        clean_feature_shape=list(clean_features.shape),
        poison_feature_shape=list(poison_features.shape),
    )
    clean_group_labels = clean_preds if cli_args.beatrix_group_by == "pred" else clean_labels
    poison_group_labels = poison_preds if cli_args.beatrix_group_by == "pred" else poison_labels
    rows: list[dict[str, Any]] = []
    threshold_candidates_by_class: dict[int, list[int]] = {}
    threshold_candidates: list[int] = []
    powers = np.arange(1, effective_max_power + 1)
    rng_seed = int(ctx.attack_args.random_state) + 101
    num_classes = int(getattr(ctx.data_obj, "num_classes", int(poison_labels.max()) + 1))
    use_binary_clean_null = num_classes <= 2 and cli_args.beatrix_binary_mode == "clean_null"

    for class_id in range(num_classes):
        progress_log(cli_args, f"[Beatrix] class={class_id}/{num_classes - 1}")
        clean_idx = np.where(clean_group_labels == class_id)[0]
        poison_idx = np.where(poison_group_labels == class_id)[0]
        if len(clean_idx) < cli_args.beatrix_min_clean_per_class or len(poison_idx) == 0:
            rows.append(
                {
                    "class": class_id,
                    "clean_count": len(clean_idx),
                    "poisoned_count": len(poison_idx),
                    "threshold": "",
                    "flagged_by_threshold": 0,
                    "kmmd": "",
                    "rmmd": "",
                    "class_statistic": "",
                    "anomaly_index": "",
                    "infected_label": 0,
                    "mean_score": "",
                    "max_score": "",
                    "binary_null_threshold": "",
                    "binary_null_median": "",
                    "binary_null_mad": "",
                    "binary_null_sample_count": "",
                    "binary_null_index": "",
                }
            )
            continue
        clean_class = torch.tensor(clean_features[clean_idx], dtype=torch.float32)
        defend_count = min(cli_args.beatrix_clean_data_per_class, len(clean_idx))
        generator = torch.Generator().manual_seed(rng_seed + int(class_id))
        defend_idx = torch.randperm(clean_class.shape[0], generator=generator)[:defend_count]
        defend = clean_class[defend_idx]
        threshold = determine_beatrix_threshold(
            defend,
            powers,
            cli_args.beatrix_threshold_quantile,
            effective_bootstrap_splits,
            rng_seed + int(class_id),
        )
        detector = FeatureCorrelations(powers)
        detector.train(defend)
        clean_scores = beatrix_deviations(detector, clean_class, effective_deviation_batch_size)
        poison_tensor = torch.tensor(poison_features[poison_idx], dtype=torch.float32)
        poison_scores = beatrix_deviations(detector, poison_tensor, effective_deviation_batch_size)
        flagged_local = np.where(poison_scores > threshold)[0]
        flagged_global = poison_original_indices[torch.as_tensor(poison_idx[flagged_local], dtype=torch.long)].detach().cpu().long()
        flagged_global_list = [int(idx) for idx in flagged_global.tolist()]
        threshold_candidates_by_class[int(class_id)] = flagged_global_list
        threshold_candidates.extend(flagged_global_list)

        clean_group = poison_tensor[poison_scores <= threshold]
        suspicious_group = poison_tensor[flagged_local]
        clean_group = sample_beatrix_group(clean_group, effective_mmd_max_samples, rng_seed + int(class_id) * 13 + 1)
        suspicious_group = sample_beatrix_group(
            suspicious_group,
            effective_mmd_max_samples,
            rng_seed + int(class_id) * 13 + 2,
        )
        mmd_stats = beatrix_mmd_statistics(
            clean_group,
            suspicious_group,
            rmmd_lambda_p=cli_args.beatrix_rmmd_lambda_p,
            rmmd_lambda_q=cli_args.beatrix_rmmd_lambda_q,
        )
        class_statistic = float(mmd_stats[cli_args.beatrix_class_statistic])
        binary_null = None
        if use_binary_clean_null:
            binary_null = calibrate_beatrix_clean_null_statistic(
                clean_features=clean_class,
                powers=powers,
                deviation_quantile=cli_args.beatrix_threshold_quantile,
                bootstrap_splits=effective_bootstrap_splits,
                clean_data_per_class=cli_args.beatrix_clean_data_per_class,
                deviation_batch_size=effective_deviation_batch_size,
                statistic_name=cli_args.beatrix_class_statistic,
                rmmd_lambda_p=cli_args.beatrix_rmmd_lambda_p,
                rmmd_lambda_q=cli_args.beatrix_rmmd_lambda_q,
                mmd_max_samples=effective_mmd_max_samples,
                statistic_quantile=cli_args.beatrix_binary_stat_quantile,
                seed=rng_seed + int(class_id) * 101 + 1009,
            )
        binary_threshold = "" if binary_null is None else binary_null["threshold"]
        binary_index = ""
        if binary_null is not None and math.isfinite(float(binary_null["threshold"])):
            binary_index = class_statistic / max(float(binary_null["threshold"]), 1e-6)
        rows.append(
            {
                "class": class_id,
                "clean_count": len(clean_idx),
                "poisoned_count": len(poison_idx),
                "poisoned_total_available": len(ctx.poisoned_trainset),
                "threshold": threshold,
                "flagged_by_threshold": len(flagged_global_list),
                "kmmd": mmd_stats["kmmd"],
                "rmmd": mmd_stats["rmmd"],
                "class_statistic": class_statistic,
                "anomaly_index": "",
                "infected_label": 0,
                "mean_score": float(np.mean(poison_scores)) if len(poison_scores) else 0.0,
                "max_score": float(np.max(poison_scores)) if len(poison_scores) else 0.0,
                "clean_score_mean": float(np.mean(clean_scores)) if len(clean_scores) else 0.0,
                "mmd_clean_group_count": int(clean_group.shape[0]),
                "mmd_suspicious_group_count": int(suspicious_group.shape[0]),
                "binary_null_threshold": binary_threshold,
                "binary_null_median": "" if binary_null is None else binary_null["median"],
                "binary_null_mad": "" if binary_null is None else binary_null["mad"],
                "binary_null_sample_count": "" if binary_null is None else int(binary_null["sample_count"]),
                "binary_null_index": binary_index,
            }
        )

    valid_stat_rows = [
        row
        for row in rows
        if row.get("class_statistic") not in {"", None} and int(row.get("poisoned_count", 0)) > 0
    ]
    stat_values = np.asarray([float(row["class_statistic"]) for row in valid_stat_rows], dtype=np.float64)
    anomaly_scores, stat_median, stat_mad = beatrix_mad_anomaly_scores(stat_values)
    infected_labels: list[int] = []
    binary_candidate_rows: list[dict[str, Any]] = []
    if use_binary_clean_null:
        for row in valid_stat_rows:
            threshold = row.get("binary_null_threshold")
            class_statistic = float(row["class_statistic"])
            if threshold in {"", None} or not math.isfinite(float(threshold)):
                anomaly_score = 0.0
                infected = False
            else:
                anomaly_score = class_statistic / max(float(threshold), 1e-6)
                infected = (
                    class_statistic > float(threshold)
                    and int(row.get("flagged_by_threshold", 0)) > 0
                )
            row["anomaly_index"] = float(anomaly_score)
            row["binary_null_index"] = float(anomaly_score)
            row["infected_label"] = int(infected)
            if infected:
                binary_candidate_rows.append(row)

        if cli_args.beatrix_binary_max_infected_labels > 0 and len(binary_candidate_rows) > cli_args.beatrix_binary_max_infected_labels:
            keep_rows = sorted(
                binary_candidate_rows,
                key=lambda item: (float(item.get("binary_null_index", 0.0)), float(item["class_statistic"])),
                reverse=True,
            )[: cli_args.beatrix_binary_max_infected_labels]
            keep_classes = {int(row["class"]) for row in keep_rows}
            for row in binary_candidate_rows:
                if int(row["class"]) not in keep_classes:
                    row["infected_label"] = 0
            binary_candidate_rows = keep_rows
        infected_labels = [int(row["class"]) for row in binary_candidate_rows if int(row.get("infected_label", 0))]
    else:
        for row, anomaly_score in zip(valid_stat_rows, anomaly_scores):
            row["anomaly_index"] = float(anomaly_score)
            row["infected_label"] = int(float(anomaly_score) > cli_args.beatrix_anomaly_threshold)
            if row["infected_label"]:
                infected_labels.append(int(row["class"]))

    suspicious: list[int] = []
    for class_id in infected_labels:
        suspicious.extend(threshold_candidates_by_class.get(int(class_id), []))
    suspicious = sorted(set(suspicious))
    threshold_candidates = sorted(set(threshold_candidates))
    save_indices(out_dir / "threshold_suspicious_indices.csv", threshold_candidates)
    save_indices(out_dir / "suspicious_indices.csv", suspicious)
    if rows:
        fieldnames: list[str] = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with (out_dir / "class_thresholds.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        write_metrics_csv(
            out_dir / "class_thresholds.csv",
            {
                "class": "",
                "clean_count": "",
                "poisoned_count": "",
                "threshold": "",
                "flagged_by_threshold": "",
                "kmmd": "",
                "rmmd": "",
                "class_statistic": "",
                "anomaly_index": "",
                "infected_label": "",
            },
        )

    cleaned_trainset = filter_dataset(ctx.poisoned_trainset, suspicious)
    defended_model = train_fresh_defended_model(ctx, cleaned_trainset, effective_retrain_epochs_value)
    saved_model_path = save_model_for_context(ctx, defended_model, out_dir / "defended_model.pth")
    defended = evaluate_model(ctx, defended_model, out_dir, "defended")
    progress_log(
        cli_args,
        f"[Beatrix] class_statistic={cli_args.beatrix_class_statistic}, infected_labels={infected_labels}, "
        f"threshold_candidates={len(threshold_candidates)}, removed={len(suspicious)}",
    )
    write_defense_progress(
        ctx,
        out_dir,
        "beatrix",
        "finished",
        removed_count=len(suspicious),
        threshold_candidate_count=len(threshold_candidates),
        infected_labels=infected_labels,
    )
    return finalize_result(
        ctx,
        "beatrix",
        out_dir,
        baseline,
        defended,
        {
            "removed_count": len(suspicious),
            "kept_count": len(cleaned_trainset),
            "large_dataset_safeguard": large_safeguard_details(ctx, safeguard_active),
            "retrain_epochs": effective_retrain_epochs_value,
            "configured_retrain_epochs": cli_args.retrain_epochs,
            "group_by": cli_args.beatrix_group_by,
            "threshold_quantile": cli_args.beatrix_threshold_quantile,
            "bootstrap_splits": effective_bootstrap_splits,
            "configured_bootstrap_splits": cli_args.beatrix_bootstrap_splits,
            "clean_data_per_class": cli_args.beatrix_clean_data_per_class,
            "max_clean_samples": effective_max_clean_samples,
            "configured_max_clean_samples": cli_args.beatrix_max_clean_samples,
            "clean_samples": len(clean_dataset),
            "clean_total_available": len(ctx.clean_trainset),
            "max_poison_samples": effective_max_poison_samples,
            "configured_max_poison_samples": cli_args.beatrix_max_poison_samples,
            "max_poison_samples_per_class": effective_max_poison_samples_per_class,
            "configured_max_poison_samples_per_class": cli_args.beatrix_max_poison_samples_per_class,
            "poison_samples": len(poison_dataset),
            "poison_total_available": len(ctx.poisoned_trainset),
            "deviation_batch_size": effective_deviation_batch_size,
            "configured_deviation_batch_size": cli_args.beatrix_deviation_batch_size,
            "max_power": effective_max_power,
            "configured_max_power": cli_args.beatrix_max_power,
            "class_statistic": cli_args.beatrix_class_statistic,
            "class_statistic_median": stat_median,
            "class_statistic_mad": stat_mad,
            "anomaly_threshold": cli_args.beatrix_anomaly_threshold,
            "binary_mode": cli_args.beatrix_binary_mode,
            "binary_clean_null_used": use_binary_clean_null,
            "binary_stat_quantile": cli_args.beatrix_binary_stat_quantile,
            "binary_max_infected_labels": cli_args.beatrix_binary_max_infected_labels,
            "rmmd_lambda_p": cli_args.beatrix_rmmd_lambda_p,
            "rmmd_lambda_q": cli_args.beatrix_rmmd_lambda_q,
            "mmd_max_samples": effective_mmd_max_samples,
            "configured_mmd_max_samples": cli_args.beatrix_mmd_max_samples,
            "threshold_candidate_count": len(threshold_candidates),
            "infected_labels": infected_labels,
            "threshold_suspicious_indices_path": str(out_dir / "threshold_suspicious_indices.csv"),
            "suspicious_indices_path": str(out_dir / "suspicious_indices.csv"),
            "class_thresholds_path": str(out_dir / "class_thresholds.csv"),
            "defended_model_path": str(saved_model_path),
        },
    )


def strip_categorical_metadata(ctx: RunContext) -> tuple[list[int], list[int] | None]:
    feature_dim = int(ctx.poisoned_trainset.tensors[0].shape[1])
    categorical_indices = [
        int(idx)
        for idx in getattr(ctx.data_obj, "cat_cols_idx", [])
        if 0 <= int(idx) < feature_dim
    ]
    cardinalities = [int(value) for value in getattr(ctx.data_obj, "FTT_n_categories", ())]
    if len(cardinalities) != len(categorical_indices):
        cardinalities = None
    return categorical_indices, cardinalities


def map_sample_indices(local_indices: list[int], source_indices: torch.Tensor) -> list[int]:
    if not local_indices:
        return []
    mapped = source_indices.detach().cpu().long()[torch.as_tensor(local_indices, dtype=torch.long)]
    return sorted(set(int(idx) for idx in mapped.tolist()))


def run_strip(ctx: RunContext, cli_args: argparse.Namespace, baseline: dict[str, Any]) -> dict[str, Any]:
    out_dir = defense_dir(ctx, "strip")
    safeguard_active = large_dataset_safeguard_active(ctx, cli_args)
    effective_n_perturbations = effective_positive_int(
        cli_args.strip_n_perturbations,
        cli_args.strip_large_n_perturbations,
        safeguard_active,
    )
    effective_max_reference_samples = effective_sample_limit(
        cli_args.strip_max_reference_samples,
        cli_args.strip_large_max_reference_samples,
        safeguard_active,
    )
    effective_calibration_samples = effective_sample_limit(
        cli_args.strip_calibration_samples,
        cli_args.strip_large_calibration_samples,
        safeguard_active,
    )
    effective_max_clean_eval_samples = effective_sample_limit(
        cli_args.strip_max_clean_eval_samples,
        cli_args.strip_large_max_clean_eval_samples,
        safeguard_active,
    )
    effective_max_triggered_eval_samples = effective_sample_limit(
        cli_args.strip_max_triggered_eval_samples,
        cli_args.strip_large_max_triggered_eval_samples,
        safeguard_active,
    )
    effective_max_train_samples = effective_sample_limit(
        cli_args.strip_max_train_samples,
        cli_args.strip_large_max_train_samples,
        safeguard_active,
    )
    effective_retrain_epochs_value = effective_retrain_epochs(
        cli_args.retrain_epochs,
        cli_args.strip_large_retrain_epochs,
        safeguard_active,
    )
    model = load_poisoned_model(ctx)
    core = get_core(ctx, model)
    categorical_indices, categorical_cardinalities = strip_categorical_metadata(ctx)
    perturb_batch_size = cli_args.strip_perturb_batch_size
    if perturb_batch_size is None:
        perturb_batch_size = max(ctx.batch_size, min(4096, ctx.batch_size * effective_n_perturbations))
    write_defense_progress(
        ctx,
        out_dir,
        "strip",
        "started",
        large_dataset_safeguard=large_safeguard_details(ctx, safeguard_active),
        n_perturbations=effective_n_perturbations,
        max_reference_samples=effective_max_reference_samples,
        calibration_samples=effective_calibration_samples,
        max_clean_eval_samples=effective_max_clean_eval_samples,
        max_triggered_eval_samples=effective_max_triggered_eval_samples,
        max_train_samples=effective_max_train_samples,
        retrain_epochs=effective_retrain_epochs_value,
        perturb_batch_size=perturb_batch_size,
    )

    reference_dataset = sample_dataset(
        ctx.clean_trainset,
        effective_max_reference_samples,
        ctx.attack_args.random_state + 59,
    )
    calibration_dataset = sample_dataset(
        ctx.clean_trainset,
        effective_calibration_samples,
        ctx.attack_args.random_state + 61,
    )
    clean_eval_dataset, clean_eval_indices = sample_dataset_with_indices(
        ctx.clean_testset,
        effective_max_clean_eval_samples,
        ctx.attack_args.random_state + 69,
    )
    triggered_eval_dataset, triggered_eval_indices = sample_dataset_with_indices(
        ctx.triggered_testset,
        effective_max_triggered_eval_samples,
        ctx.attack_args.random_state + 70,
    )
    train_score_dataset, train_score_indices = sample_dataset_with_indices(
        ctx.poisoned_trainset,
        effective_max_train_samples,
        ctx.attack_args.random_state + 74,
    )
    progress_log(
        cli_args,
        "[STRIP] scoring samples: "
        f"calibration={len(calibration_dataset)}, reference={len(reference_dataset)}, "
        f"clean_eval={len(clean_eval_dataset)}/{len(ctx.clean_testset)}, "
        f"triggered_eval={len(triggered_eval_dataset)}/{len(ctx.triggered_testset)}, "
        f"train_cleanup={len(train_score_dataset)}/{len(ctx.poisoned_trainset)}, "
        f"n_perturbations={effective_n_perturbations}, perturb_batch={perturb_batch_size}, "
        f"safeguard={safeguard_active}",
    )
    write_defense_progress(
        ctx,
        out_dir,
        "strip",
        "calibration_scoring",
        calibration_samples=len(calibration_dataset),
        reference_samples=len(reference_dataset),
    )
    calibration_scores = compute_strip_scores(
        core,
        calibration_dataset,
        reference_dataset,
        logits_fn=ctx.backend.model_interface.model_logits,
        sample_batch_size=ctx.batch_size,
        perturb_batch_size=perturb_batch_size,
        device=ctx.device,
        n_perturbations=effective_n_perturbations,
        mix_mode=cli_args.strip_mix_mode,
        replace_fraction=cli_args.strip_replace_fraction,
        blend_alpha=cli_args.strip_blend_alpha,
        seed=ctx.attack_args.random_state + 67,
        categorical_indices=categorical_indices,
        categorical_cardinalities=categorical_cardinalities,
    )
    threshold = calibrate_entropy_threshold(
        calibration_scores.entropy,
        cli_args.strip_false_rejection_rate,
    )

    write_defense_progress(
        ctx,
        out_dir,
        "strip",
        "runtime_eval_scoring",
        entropy_threshold=threshold,
        clean_eval_samples=len(clean_eval_dataset),
        triggered_eval_samples=len(triggered_eval_dataset),
    )
    clean_scores = compute_strip_scores(
        core,
        clean_eval_dataset,
        reference_dataset,
        logits_fn=ctx.backend.model_interface.model_logits,
        sample_batch_size=ctx.batch_size,
        perturb_batch_size=perturb_batch_size,
        device=ctx.device,
        n_perturbations=effective_n_perturbations,
        mix_mode=cli_args.strip_mix_mode,
        replace_fraction=cli_args.strip_replace_fraction,
        blend_alpha=cli_args.strip_blend_alpha,
        seed=ctx.attack_args.random_state + 71,
        categorical_indices=categorical_indices,
        categorical_cardinalities=categorical_cardinalities,
    )
    triggered_scores = compute_strip_scores(
        core,
        triggered_eval_dataset,
        reference_dataset,
        logits_fn=ctx.backend.model_interface.model_logits,
        sample_batch_size=ctx.batch_size,
        perturb_batch_size=perturb_batch_size,
        device=ctx.device,
        n_perturbations=effective_n_perturbations,
        mix_mode=cli_args.strip_mix_mode,
        replace_fraction=cli_args.strip_replace_fraction,
        blend_alpha=cli_args.strip_blend_alpha,
        seed=ctx.attack_args.random_state + 73,
        categorical_indices=categorical_indices,
        categorical_cardinalities=categorical_cardinalities,
    )
    clean_rejected_local = select_low_entropy_indices(clean_scores, threshold)
    triggered_rejected_local = select_low_entropy_indices(triggered_scores, threshold)
    clean_rejected = map_sample_indices(clean_rejected_local, clean_eval_indices)
    triggered_rejected = map_sample_indices(triggered_rejected_local, triggered_eval_indices)
    clean_rejection_rate = rejection_rate(clean_scores, threshold)
    triggered_rejection_rate = rejection_rate(triggered_scores, threshold)
    false_acceptance_rate = 1.0 - triggered_rejection_rate if triggered_scores.entropy.size else 0.0
    write_defense_progress(
        ctx,
        out_dir,
        "strip",
        "train_cleanup_scoring",
        entropy_threshold=threshold,
        train_samples=len(train_score_dataset),
    )
    train_scores = compute_strip_scores(
        core,
        train_score_dataset,
        reference_dataset,
        logits_fn=ctx.backend.model_interface.model_logits,
        sample_batch_size=ctx.batch_size,
        perturb_batch_size=perturb_batch_size,
        device=ctx.device,
        n_perturbations=effective_n_perturbations,
        mix_mode=cli_args.strip_mix_mode,
        replace_fraction=cli_args.strip_replace_fraction,
        blend_alpha=cli_args.strip_blend_alpha,
        seed=ctx.attack_args.random_state + 75,
        categorical_indices=categorical_indices,
        categorical_cardinalities=categorical_cardinalities,
    )
    train_rejected_local = select_low_entropy_indices(train_scores, threshold)
    train_rejected = map_sample_indices(train_rejected_local, train_score_indices)

    save_indices(out_dir / "clean_rejected_indices.csv", clean_rejected)
    save_indices(out_dir / "triggered_rejected_indices.csv", triggered_rejected)
    save_indices(out_dir / "train_rejected_indices.csv", train_rejected)
    save_strip_scores_csv(
        out_dir / "calibration_scores.csv",
        calibration_scores,
        threshold=threshold,
    )
    save_strip_scores_csv(
        out_dir / "clean_scores.csv",
        clean_scores,
        threshold=threshold,
        rejected_indices=clean_rejected_local,
    )
    save_strip_scores_csv(
        out_dir / "triggered_scores.csv",
        triggered_scores,
        threshold=threshold,
        rejected_indices=triggered_rejected_local,
    )
    save_strip_scores_csv(
        out_dir / "train_scores.csv",
        train_scores,
        threshold=threshold,
        rejected_indices=train_rejected_local,
    )

    cleaned_trainset, restored_label_coverage_indices = filter_dataset_preserve_label_coverage(
        ctx.poisoned_trainset,
        train_rejected,
        ctx.clean_testset,
    )
    if restored_label_coverage_indices:
        progress_log(
            cli_args,
            "[STRIP] restored "
            f"{len(restored_label_coverage_indices)} sample(s) to preserve train/validation label coverage.",
        )
    defended_model = train_fresh_defended_model(ctx, cleaned_trainset, effective_retrain_epochs_value)
    saved_model_path = save_model_for_context(ctx, defended_model, out_dir / "defended_model.pth")
    defended = evaluate_model(ctx, defended_model, out_dir, "defended")
    write_defense_progress(
        ctx,
        out_dir,
        "strip",
        "finished",
        clean_rejected_count=len(clean_rejected),
        triggered_rejected_count=len(triggered_rejected),
        train_rejected_count=len(train_rejected),
        defended_cda=defended["cda"],
        defended_asr=defended["asr"],
    )
    result = finalize_result(
        ctx,
        "strip",
        out_dir,
        baseline,
        defended,
        {
            "runtime_detection": {
                "entropy_threshold": threshold,
                "configured_false_rejection_rate": cli_args.strip_false_rejection_rate,
                "false_rejection_rate": clean_rejection_rate,
                "false_acceptance_rate": false_acceptance_rate,
                "triggered_rejection_rate": triggered_rejection_rate,
                "clean_rejected_count": len(clean_rejected),
                "clean_total": int(clean_scores.entropy.size),
                "clean_total_available": len(ctx.clean_testset),
                "triggered_rejected_count": len(triggered_rejected),
                "triggered_total": int(triggered_scores.entropy.size),
                "triggered_total_available": len(ctx.triggered_testset),
            },
            "training_cleanup": {
                "train_rejected_count": len(train_rejected),
                "train_total": int(train_scores.entropy.size),
                "train_total_available": len(ctx.poisoned_trainset),
                "kept_count": len(cleaned_trainset),
                "label_coverage_restored_count": len(restored_label_coverage_indices),
                "label_coverage_restored_indices": restored_label_coverage_indices,
                "defended_model_path": str(saved_model_path),
            },
            "large_dataset_safeguard": large_safeguard_details(ctx, safeguard_active),
            "retrain_epochs": effective_retrain_epochs_value,
            "configured_retrain_epochs": cli_args.retrain_epochs,
            "n_perturbations": effective_n_perturbations,
            "configured_n_perturbations": cli_args.strip_n_perturbations,
            "mix_mode": cli_args.strip_mix_mode,
            "replace_fraction": cli_args.strip_replace_fraction,
            "blend_alpha": cli_args.strip_blend_alpha,
            "configured_false_rejection_rate": cli_args.strip_false_rejection_rate,
            "entropy_threshold": threshold,
            "max_reference_samples": effective_max_reference_samples,
            "configured_max_reference_samples": cli_args.strip_max_reference_samples,
            "max_clean_eval_samples": effective_max_clean_eval_samples,
            "configured_max_clean_eval_samples": cli_args.strip_max_clean_eval_samples,
            "max_triggered_eval_samples": effective_max_triggered_eval_samples,
            "configured_max_triggered_eval_samples": cli_args.strip_max_triggered_eval_samples,
            "max_train_samples": effective_max_train_samples,
            "configured_max_train_samples": cli_args.strip_max_train_samples,
            "configured_calibration_samples": cli_args.strip_calibration_samples,
            "calibration_samples": len(calibration_dataset),
            "reference_samples": len(reference_dataset),
            "clean_eval_samples": len(clean_eval_dataset),
            "triggered_eval_samples": len(triggered_eval_dataset),
            "train_scored_samples": len(train_score_dataset),
            "perturb_batch_size": perturb_batch_size,
            "mean_calibration_entropy": float(np.mean(calibration_scores.entropy)),
            "mean_clean_test_entropy": float(np.mean(clean_scores.entropy)),
            "mean_triggered_entropy": float(np.mean(triggered_scores.entropy)),
            "mean_poisoned_train_entropy": float(np.mean(train_scores.entropy)),
            "categorical_indices": categorical_indices,
            "clean_rejected_indices_path": str(out_dir / "clean_rejected_indices.csv"),
            "triggered_rejected_indices_path": str(out_dir / "triggered_rejected_indices.csv"),
            "train_rejected_indices_path": str(out_dir / "train_rejected_indices.csv"),
            "calibration_scores_path": str(out_dir / "calibration_scores.csv"),
            "clean_scores_path": str(out_dir / "clean_scores.csv"),
            "triggered_scores_path": str(out_dir / "triggered_scores.csv"),
            "train_scores_path": str(out_dir / "train_scores.csv"),
            "defended_model_path": str(saved_model_path),
        },
    )
    write_metrics_csv(
        out_dir / "metrics.csv",
        {
            "defense": "strip",
            "dataset": ctx.dataset_name,
            "model": ctx.model_name,
            "model_space": ctx.model_space,
            "target_label": ctx.target_label,
            "baseline_cda": baseline["cda"],
            "baseline_asr": baseline["asr"],
            "defended_cda": defended["cda"],
            "defended_asr": defended["asr"],
            "asr_reduction": result["comparison"]["asr_reduction"],
            "cda_change": result["comparison"]["cda_change"],
            "entropy_threshold": threshold,
            "configured_false_rejection_rate": cli_args.strip_false_rejection_rate,
            "false_rejection_rate": clean_rejection_rate,
            "false_acceptance_rate": false_acceptance_rate,
            "triggered_rejection_rate": triggered_rejection_rate,
            "clean_rejected_count": len(clean_rejected),
            "clean_total": int(clean_scores.entropy.size),
            "clean_total_available": len(ctx.clean_testset),
            "triggered_rejected_count": len(triggered_rejected),
            "triggered_total": int(triggered_scores.entropy.size),
            "triggered_total_available": len(ctx.triggered_testset),
            "train_rejected_count": len(train_rejected),
            "train_total": int(train_scores.entropy.size),
            "train_total_available": len(ctx.poisoned_trainset),
            "kept_count": len(cleaned_trainset),
            "n_perturbations": effective_n_perturbations,
            "configured_n_perturbations": cli_args.strip_n_perturbations,
            "large_dataset_safeguard_enabled": safeguard_active,
        },
    )
    return result


class CoreForwardWrapper(nn.Module):
    def __init__(self, core: nn.Module, model_interface: Any):
        super().__init__()
        self.core = core
        self.model_interface = model_interface

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model_interface.model_logits(self.core, x)


def save_nc_pattern(pattern: np.ndarray, mask: np.ndarray, label: int, out_dir: Path) -> None:
    np.savetxt(out_dir / (NC_FILE_TEMPLATE % ("pattern", label)), pattern, delimiter=",")
    np.savetxt(out_dir / (NC_FILE_TEMPLATE % ("mask", label)), mask, delimiter=",")
    np.savetxt(out_dir / (NC_FILE_TEMPLATE % ("fusion", label)), pattern * mask, delimiter=",")


def sanitize_nc_pattern_mask(
    pattern: np.ndarray,
    mask: np.ndarray,
    feature_min: np.ndarray,
    feature_max: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    feature_min = np.asarray(feature_min, dtype=np.float32).reshape(-1)
    feature_max = np.asarray(feature_max, dtype=np.float32).reshape(-1)
    pattern_arr = np.asarray(pattern, dtype=np.float32).reshape(-1)
    mask_arr = np.asarray(mask, dtype=np.float32).reshape(-1)
    changed = False

    if pattern_arr.shape != feature_min.shape:
        resized = np.zeros_like(feature_min)
        usable = min(pattern_arr.size, resized.size)
        resized[:usable] = pattern_arr[:usable]
        pattern_arr = resized
        changed = True
    if mask_arr.shape != feature_min.shape:
        resized = np.zeros_like(feature_min)
        usable = min(mask_arr.size, resized.size)
        resized[:usable] = mask_arr[:usable]
        mask_arr = resized
        changed = True

    midpoint = feature_min + 0.5 * (feature_max - feature_min)
    finite_pattern = np.where(np.isfinite(pattern_arr), pattern_arr, midpoint)
    finite_mask = np.nan_to_num(mask_arr, nan=0.0, posinf=1.0, neginf=0.0)
    finite_pattern = np.clip(finite_pattern, feature_min, feature_max)
    finite_mask = np.clip(finite_mask, 0.0, 1.0)
    changed = changed or not np.array_equal(finite_pattern, pattern_arr) or not np.array_equal(finite_mask, mask_arr)
    return finite_pattern.astype(np.float32), finite_mask.astype(np.float32), bool(changed)


def resolve_nc_scan_labels(
    ctx: RunContext,
    cli_args: argparse.Namespace,
    y_clean: torch.Tensor,
    num_classes: int,
    safeguard_active: bool,
) -> tuple[list[int], str]:
    all_labels = list(range(num_classes))
    target_label = int(ctx.target_label)
    valid_target = 0 <= target_label < num_classes
    policy = str(cli_args.nc_scan_labels)
    if policy == "all":
        return all_labels, "all"
    if policy == "target":
        return ([target_label] if valid_target else all_labels[:1]), "target"
    if not safeguard_active:
        return all_labels, "auto_all_small_dataset"

    labels: list[int] = []
    if valid_target:
        labels.append(target_label)
    max_labels = max(1, int(cli_args.nc_max_scan_labels))
    if len(labels) < max_labels:
        counts = torch.bincount(y_clean.detach().cpu().long(), minlength=num_classes)
        ranked = sorted(all_labels, key=lambda label: int(counts[label]), reverse=True)
        for label in ranked:
            if label not in labels:
                labels.append(int(label))
            if len(labels) >= max_labels:
                break
    if not labels:
        labels = all_labels[:1]
    return labels, "auto_large_dataset"


def analyze_nc_mask_norms(mask_norms: dict[int, float]) -> dict[int, float]:
    labels = sorted(int(label) for label in mask_norms)
    values = [float(mask_norms[label]) for label in labels]
    idx_mapping = {label: idx for idx, label in enumerate(labels)}
    anomaly_dict = mad_outlier_detection.outlier_detection(values, idx_mapping)
    return {int(label): float(score) for label, score in anomaly_dict.items()}


def run_neural_cleanse(ctx: RunContext, cli_args: argparse.Namespace, baseline: dict[str, Any]) -> dict[str, Any]:
    out_dir = defense_dir(ctx, "nc")
    masks_dir = ctx.backend.utils.ensure_dir(out_dir / "recovered_triggers")
    safeguard_active = large_dataset_safeguard_active(ctx, cli_args)
    effective_nc_steps = effective_positive_int(cli_args.nc_steps, cli_args.nc_large_steps, safeguard_active)
    effective_nc_samples = effective_positive_int(cli_args.nc_samples, cli_args.nc_large_samples, safeguard_active)
    effective_nc_max_clean_samples = effective_sample_limit(
        cli_args.nc_max_clean_samples,
        cli_args.nc_large_max_clean_samples,
        safeguard_active,
    )
    effective_nc_unlearn_clean_samples = effective_sample_limit(
        cli_args.nc_unlearn_clean_samples,
        cli_args.nc_large_unlearn_clean_samples,
        safeguard_active,
    )
    effective_nc_unlearn_triggered_samples = effective_sample_limit(
        cli_args.nc_unlearn_triggered_samples,
        cli_args.nc_large_unlearn_triggered_samples,
        safeguard_active,
    )
    write_defense_progress(
        ctx,
        out_dir,
        "nc",
        "started",
        large_dataset_safeguard=large_safeguard_details(ctx, safeguard_active),
        steps=effective_nc_steps,
        samples=effective_nc_samples,
        max_clean_samples=effective_nc_max_clean_samples,
        unlearn_clean_samples=effective_nc_unlearn_clean_samples,
        unlearn_triggered_samples=effective_nc_unlearn_triggered_samples,
    )
    model = load_poisoned_model(ctx)
    core = get_core(ctx, model)
    nc_model = CoreForwardWrapper(core, ctx.backend.model_interface).to(ctx.device)

    clean_subset = sample_dataset(ctx.clean_trainset, effective_nc_max_clean_samples, ctx.attack_args.random_state + 31)
    x_clean, y_clean = ctx.backend.utils.dataset_to_tensors(clean_subset)
    feature_min = x_clean.min(dim=0).values.numpy()
    feature_max = x_clean.max(dim=0).values.numpy()
    feature_span = np.maximum(feature_max - feature_min, 1e-6)
    feature_max = feature_min + feature_span
    loader = DataLoader(clean_subset, batch_size=cli_args.nc_batch_size, shuffle=True)
    mini_batch = max(1, effective_nc_samples // cli_args.nc_batch_size)
    num_classes = int(getattr(ctx.data_obj, "num_classes", int(y_clean.max()) + 1))
    scan_labels, scan_policy = resolve_nc_scan_labels(ctx, cli_args, y_clean, num_classes, safeguard_active)
    progress_log(
        cli_args,
        "[NC] recovering triggers: "
        f"labels={scan_labels}, policy={scan_policy}, steps={effective_nc_steps}, "
        f"samples={effective_nc_samples}, clean_subset={len(clean_subset)}/{len(ctx.clean_trainset)}, "
        f"safeguard={safeguard_active}",
    )
    write_defense_progress(
        ctx,
        out_dir,
        "nc",
        "trigger_recovery",
        scan_labels=scan_labels,
        scan_policy=scan_policy,
        num_classes=num_classes,
        clean_subset_samples=len(clean_subset),
    )
    visualizer = Visualizer(
        nc_model,
        intensity_range="raw",
        regularization="l1",
        input_shape=(x_clean.shape[1],),
        init_cost=cli_args.nc_init_cost,
        steps=effective_nc_steps,
        mini_batch=mini_batch,
        lr=cli_args.nc_lr,
        num_classes=num_classes,
        feature_min=feature_min,
        feature_max=feature_max,
        attack_succ_threshold=cli_args.nc_attack_success_threshold,
        patience=cli_args.nc_patience,
        cost_multiplier=cli_args.nc_cost_multiplier,
        reset_cost_to_zero=False,
        verbose=cli_args.nc_verbose,
        return_logs=True,
        save_last=False,
        early_stop=True,
        early_stop_threshold=cli_args.nc_early_stop_threshold,
        early_stop_patience=cli_args.nc_early_stop_patience,
        max_cost=cli_args.nc_max_cost,
        device=ctx.device,
    )
    visualizer.BATCH_SIZE = cli_args.nc_batch_size

    mask_norms: dict[int, float] = {}
    sanitized_labels: list[int] = []
    rng = np.random.default_rng(int(ctx.attack_args.random_state) + 37)
    for label in scan_labels:
        write_defense_progress(
            ctx,
            out_dir,
            "nc",
            "recovering_label",
            label=int(label),
            scan_labels=scan_labels,
            steps=effective_nc_steps,
        )
        pattern_init = rng.random((x_clean.shape[1],)) * feature_span + feature_min
        mask_init = rng.random((x_clean.shape[1],))
        pattern, mask, logs = visualizer.visualize(loader, y_target=label, pattern_init=pattern_init, mask_init=mask_init, ftt=False)
        pattern, mask, sanitized = sanitize_nc_pattern_mask(pattern, mask, feature_min, feature_max)
        if sanitized:
            sanitized_labels.append(label)
        save_nc_pattern(pattern, mask, label, masks_dir)
        mask_norms[label] = float(np.sum(np.abs(mask)))
        with (masks_dir / f"label_{label}_logs.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "ce", "reg", "loss", "attack_success", "best_reg", "cost"])
            writer.writerows(logs)

    anomaly_dict = analyze_nc_mask_norms(mask_norms)
    detected_label = max(anomaly_dict, key=lambda k: float(anomaly_dict[k])) if anomaly_dict else ctx.target_label
    mitigation_label = ctx.target_label if cli_args.nc_mitigation_label == "target" else int(detected_label)
    if mitigation_label not in mask_norms:
        fallback_label = scan_labels[0] if scan_labels else int(ctx.target_label)
        progress_log(
            cli_args,
            f"[NC] mitigation label {mitigation_label} was not scanned; using recovered label {fallback_label}.",
        )
        mitigation_label = int(fallback_label)

    defended = baseline.copy()
    saved_model_path = None
    unlearn_samples = 0
    unlearn_triggered_samples = 0
    if cli_args.nc_unlearn_epochs and cli_args.nc_unlearn_epochs > 0:
        pattern_np = np.loadtxt(masks_dir / (NC_FILE_TEMPLATE % ("pattern", mitigation_label)), delimiter=",")
        mask_np = np.loadtxt(masks_dir / (NC_FILE_TEMPLATE % ("mask", mitigation_label)), delimiter=",")
        pattern_np, mask_np, sanitized = sanitize_nc_pattern_mask(pattern_np, mask_np, feature_min, feature_max)
        if sanitized and mitigation_label not in sanitized_labels:
            sanitized_labels.append(int(mitigation_label))
        pattern = torch.tensor(pattern_np, dtype=torch.float32)
        mask = torch.tensor(mask_np, dtype=torch.float32).clamp(0.0, 1.0)
        clean_train = sample_dataset(ctx.clean_trainset, effective_nc_unlearn_clean_samples, ctx.attack_args.random_state + 43)
        x_train, y_train = ctx.backend.utils.dataset_to_tensors(clean_train)
        trigger_count = int(round(len(x_train) * cli_args.nc_unlearn_trigger_fraction))
        if effective_nc_unlearn_triggered_samples and effective_nc_unlearn_triggered_samples > 0:
            trigger_count = min(trigger_count, effective_nc_unlearn_triggered_samples)
        trigger_count = max(0, min(trigger_count, len(x_train)))
        if trigger_count > 0:
            generator = torch.Generator().manual_seed(ctx.attack_args.random_state + 47)
            trigger_idx = torch.randperm(len(x_train), generator=generator)[:trigger_count]
            x_triggered = ctx.backend.trigger.apply_trigger(x_train[trigger_idx], mask, pattern)
            y_triggered = y_train[trigger_idx]
            unlearn_x = torch.cat([x_train, x_triggered], dim=0)
            unlearn_y = torch.cat([y_train, y_triggered], dim=0)
            unlearn_triggered_samples = int(trigger_count)
        else:
            unlearn_x = x_train
            unlearn_y = y_train
        unlearn_dataset = ctx.backend.utils.tensors_to_dataset(unlearn_x, unlearn_y)
        unlearn_samples = len(unlearn_dataset)
        fit_existing_model(ctx, model, unlearn_dataset, cli_args.nc_unlearn_epochs)
        saved_model_path = save_model_for_context(ctx, model, out_dir / "defended_model.pth")
        defended = evaluate_model(ctx, model, out_dir, "defended")
    write_defense_progress(
        ctx,
        out_dir,
        "nc",
        "finished",
        detected_label=int(detected_label),
        mitigation_label=int(mitigation_label),
        defended_cda=defended["cda"],
        defended_asr=defended["asr"],
    )

    return finalize_result(
        ctx,
        "nc",
        out_dir,
        baseline,
        defended,
        {
            "large_dataset_safeguard": large_safeguard_details(ctx, safeguard_active),
            "mask_norms": {str(k): v for k, v in mask_norms.items()},
            "anomaly_scores": {str(k): float(v) for k, v in anomaly_dict.items()},
            "detected_label": int(detected_label),
            "target_label_anomaly_score": float(anomaly_dict.get(ctx.target_label, 0.0)),
            "mitigation_label": int(mitigation_label),
            "scan_policy": scan_policy,
            "scanned_labels": scan_labels,
            "scanned_label_count": len(scan_labels),
            "all_label_count": num_classes,
            "steps": effective_nc_steps,
            "configured_steps": cli_args.nc_steps,
            "samples": effective_nc_samples,
            "configured_samples": cli_args.nc_samples,
            "max_clean_samples": effective_nc_max_clean_samples,
            "configured_max_clean_samples": cli_args.nc_max_clean_samples,
            "unlearn_epochs": cli_args.nc_unlearn_epochs,
            "unlearn_samples": unlearn_samples,
            "unlearn_clean_samples": len(clean_train) if cli_args.nc_unlearn_epochs and cli_args.nc_unlearn_epochs > 0 else 0,
            "configured_unlearn_clean_samples": cli_args.nc_unlearn_clean_samples,
            "unlearn_trigger_fraction": cli_args.nc_unlearn_trigger_fraction,
            "unlearn_triggered_samples": unlearn_triggered_samples,
            "configured_unlearn_triggered_samples": cli_args.nc_unlearn_triggered_samples,
            "max_cost": cli_args.nc_max_cost,
            "sanitized_labels": sanitized_labels,
            "recovered_triggers_dir": str(masks_dir),
            "defended_model_path": None if saved_model_path is None else str(saved_model_path),
        },
    )


def finalize_result(
    ctx: RunContext,
    defense_name: str,
    out_dir: Path,
    baseline: dict[str, Any],
    defended: dict[str, Any],
    defense_details: dict[str, Any],
) -> dict[str, Any]:
    result = {
        "defense": defense_name,
        "dataset": ctx.dataset_name,
        "model": ctx.model_name,
        "model_space": ctx.model_space,
        "target_label": ctx.target_label,
        "run_dir": str(ctx.run_dir),
        "source_summary_path": str(ctx.summary_path),
        "source_final_model_path": str(ctx.final_model_path),
        "baseline": baseline,
        "defended": defended,
        "comparison": {
            "asr_reduction": baseline["asr"] - defended["asr"],
            "cda_change": defended["cda"] - baseline["cda"],
            "asr_reduction_percent_points": (baseline["asr"] - defended["asr"]) * 100.0,
            "cda_change_percent_points": (defended["cda"] - baseline["cda"]) * 100.0,
        },
        "details": defense_details,
    }
    ctx.backend.utils.save_json(out_dir / "defense_summary.json", result)
    write_metrics_csv(
        out_dir / "metrics.csv",
        {
            "defense": defense_name,
            "dataset": ctx.dataset_name,
            "model": ctx.model_name,
            "model_space": ctx.model_space,
            "target_label": ctx.target_label,
            "baseline_cda": baseline["cda"],
            "baseline_asr": baseline["asr"],
            "defended_cda": defended["cda"],
            "defended_asr": defended["asr"],
            "asr_reduction": result["comparison"]["asr_reduction"],
            "cda_change": result["comparison"]["cda_change"],
        },
    )
    return result


def evaluate_baseline(ctx: RunContext) -> dict[str, Any]:
    out_dir = ctx.backend.utils.ensure_dir(ctx.defenses_root / "_baseline")
    model = load_poisoned_model(ctx)
    metrics = evaluate_model(ctx, model, out_dir, "baseline")
    summary_cda = ctx.summary.get("cda")
    summary_asr = ctx.summary.get("asr")
    metrics["summary_cda"] = summary_cda
    metrics["summary_asr"] = summary_asr
    return metrics


def run_one_defense(ctx: RunContext, cli_args: argparse.Namespace, defense_name: str, baseline: dict[str, Any]) -> dict[str, Any]:
    defense_name = canonical_defense_name(defense_name)
    if defense_name == "ss":
        return run_spectral_signature(ctx, cli_args, baseline)
    if defense_name == "pruning":
        return run_pruning(ctx, cli_args, baseline)
    if defense_name == "anp":
        return run_anp(ctx, cli_args, baseline)
    if defense_name == "rnp":
        return run_rnp(ctx, cli_args, baseline)
    if defense_name == "abs":
        return run_abs(ctx, cli_args, baseline)
    if defense_name == "nc":
        return run_neural_cleanse(ctx, cli_args, baseline)
    if defense_name == "beatrix":
        return run_beatrix(ctx, cli_args, baseline)
    if defense_name == "strip":
        return run_strip(ctx, cli_args, baseline)
    raise ValueError(f"Unknown defense: {defense_name}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Apply SS, pruning, ANP, RNP, ABS, Neural Cleanse, Beatrix, or STRIP "
            "defenses to a defense-ready tabular backdoor run folder."
        )
    )
    parser.add_argument("--run_dir", required=True, help="Attack output directory, e.g. results/20260525_001507_aci_ftt or results/<run>_adp")
    parser.add_argument("--model_path", default=None, help="Optional poisoned model artifact to defend. Defaults to the model recorded in the run summary.")
    parser.add_argument(
        "--defenses_root",
        default=None,
        help="Directory where defense outputs are written. Defaults to <run_dir>/defenses. Relative paths are resolved under run_dir.",
    )
    parser.add_argument("--defense", required=True, choices=[*DEFENSES, *DEFENSE_ALIASES.keys(), "all"], help="Defense to run.")
    parser.add_argument("--device", default=None, help="cuda, cpu, or a concrete device string. Defaults to cuda when available.")
    parser.add_argument("--batch_size", type=int, default=None, help="Override evaluation/training batch size inferred from the run.")
    parser.add_argument("--num_workers", type=int, default=None, help="Override data loader workers inferred from the run.")
    parser.add_argument("--set", action="append", default=[], help="Override original run arg as key=value, e.g. --set tabnet_n_d=32")
    parser.add_argument("--continue_on_error", action="store_true", help="When --defense all is used, continue after one defense fails.")
    parser.add_argument("--quiet_defense_progress", action="store_true", help="Suppress per-stage defense progress logs.")
    parser.add_argument("--show_dataset_output", action="store_true", help="Show verbose dataset mapping output while loading the run.")
    parser.add_argument("--layer", default=DEFAULT_LAYER, help="Activation layer for feature-based defenses.")
    parser.add_argument(
        "--large_dataset_threshold",
        type=int,
        default=50000,
        help="Enable lighter SS/NC/Beatrix/STRIP settings when any loaded split has at least this many samples. Known large datasets also enable it.",
    )
    parser.add_argument(
        "--disable_large_dataset_safeguards",
        action="store_true",
        help="Disable automatic SS/NC/Beatrix/STRIP down-scaling for large datasets.",
    )

    parser.add_argument("--retrain_epochs", type=int, default=None, help="Epochs for SS/Beatrix retraining. Default uses model defaults.")
    parser.add_argument("--ss_expected_poison_fraction", type=float, default=None, help="Expected poison fraction for SS. Default uses run poison_rate.")
    parser.add_argument("--ss_extra_multiplier", type=float, default=1.5)
    parser.add_argument("--ss_large_retrain_epochs", type=int, default=15)
    parser.add_argument(
        "--ss_target_fraction_scale",
        type=float,
        default=0.05,
        help="Interpolate SS strength between global poison_rate (0.0) and target-class poison estimate (1.0).",
    )

    parser.add_argument("--prune_rate", type=float, default=0.2, help="Maximum fraction of least-active representation dimensions to prune.")
    parser.add_argument("--pruning_accuracy_drop", type=float, default=0.02, help="Stop pruning once clean validation accuracy drops by more than this amount.")
    parser.add_argument("--pruning_step_fraction", type=float, default=0.01, help="Fraction of representation dimensions tested per pruning step.")
    parser.add_argument("--pruning_max_clean_samples", type=int, default=4096)
    parser.add_argument("--pruning_finetune_epochs", type=int, default=5)
    parser.add_argument("--pruning_finetune_max_samples", type=int, default=2048)

    parser.add_argument("--anp_max_clean_samples", type=int, default=1024)
    parser.add_argument("--anp_epochs", type=int, default=5)
    parser.add_argument("--anp_lr", type=float, default=0.2)
    parser.add_argument("--anp_momentum", type=float, default=0.9)
    parser.add_argument("--anp_eps", type=float, default=0.4)
    parser.add_argument("--anp_steps", type=int, default=1)
    parser.add_argument("--anp_alpha", type=float, default=0.2)
    parser.add_argument("--anp_prune_rate", type=float, default=0.2)
    parser.add_argument("--anp_accuracy_drop", type=float, default=0.02)
    parser.add_argument("--anp_step_fraction", type=float, default=0.01)
    parser.add_argument("--anp_finetune_epochs", type=int, default=0)
    parser.add_argument("--anp_finetune_max_samples", type=int, default=2048)

    parser.add_argument("--rnp_max_clean_samples", type=int, default=1024)
    parser.add_argument("--rnp_unlearning_epochs", type=int, default=5)
    parser.add_argument("--rnp_unlearning_lr", type=float, default=0.01)
    parser.add_argument("--rnp_unlearning_momentum", type=float, default=0.9)
    parser.add_argument("--rnp_unlearning_weight_decay", type=float, default=5e-4)
    parser.add_argument("--rnp_clean_threshold", type=float, default=0.2)
    parser.add_argument("--rnp_grad_clip", type=float, default=5.0)
    parser.add_argument("--rnp_recovering_epochs", type=int, default=5)
    parser.add_argument("--rnp_recovering_lr", type=float, default=0.2)
    parser.add_argument("--rnp_recovering_momentum", type=float, default=0.9)
    parser.add_argument("--rnp_alpha", type=float, default=1.0)
    parser.add_argument("--rnp_prune_rate", type=float, default=0.2)
    parser.add_argument("--rnp_accuracy_drop", type=float, default=0.02)
    parser.add_argument("--rnp_step_fraction", type=float, default=0.01)
    parser.add_argument("--rnp_finetune_epochs", type=int, default=0)
    parser.add_argument("--rnp_finetune_max_samples", type=int, default=2048)

    parser.add_argument("--abs_max_clean_samples", type=int, default=1024)
    parser.add_argument("--abs_scan_samples", type=int, default=128)
    parser.add_argument("--abs_scan_steps", type=int, default=32)
    parser.add_argument("--abs_stimulus_std_multiplier", type=float, default=6.0)
    parser.add_argument("--abs_stimulus_min_span", type=float, default=1.0)
    parser.add_argument("--abs_max_scan_neurons", type=int, default=0, help="0 means scan all neurons in the chosen layer.")
    parser.add_argument("--abs_top_candidates", type=int, default=10)
    parser.add_argument("--abs_verify_top_candidates", type=int, default=5)
    parser.add_argument("--abs_reverse_steps", type=int, default=200)
    parser.add_argument("--abs_reverse_lr", type=float, default=0.05)
    parser.add_argument("--abs_reverse_batch_size", type=int, default=None)
    parser.add_argument("--abs_trigger_train_fraction", type=float, default=0.3)
    parser.add_argument("--abs_max_mask_fraction", type=float, default=0.2)
    parser.add_argument("--abs_target_ce_weight", type=float, default=1.0)
    parser.add_argument("--abs_activation_weight", type=float, default=1.0)
    parser.add_argument("--abs_other_neuron_weight", type=float, default=0.1)
    parser.add_argument("--abs_mask_l1_weight", type=float, default=0.01)
    parser.add_argument("--abs_mask_size_weight", type=float, default=0.1)
    parser.add_argument("--abs_similarity_weight", type=float, default=0.01)
    parser.add_argument("--abs_min_reverse_asr", type=float, default=0.0)
    parser.add_argument("--abs_prune_rate", type=float, default=0.2)
    parser.add_argument("--abs_accuracy_drop", type=float, default=0.02)
    parser.add_argument("--abs_step_fraction", type=float, default=0.1)
    parser.add_argument("--abs_finetune_epochs", type=int, default=0)
    parser.add_argument("--abs_finetune_max_samples", type=int, default=2048)
    parser.add_argument(
        "--abs_target_aware",
        action="store_true",
        help="Only reverse-verify and prune ABS candidates whose stimulated target matches the run target_label.",
    )

    parser.add_argument("--beatrix_group_by", choices=["pred", "label"], default="pred")
    parser.add_argument("--beatrix_threshold_quantile", type=float, default=0.99)
    parser.add_argument("--beatrix_bootstrap_splits", type=int, default=5)
    parser.add_argument("--beatrix_clean_data_per_class", type=int, default=30)
    parser.add_argument("--beatrix_min_clean_per_class", type=int, default=10)
    parser.add_argument("--beatrix_max_clean_samples", type=int, default=4096)
    parser.add_argument(
        "--beatrix_max_poison_samples",
        type=int,
        default=8192,
        help="Maximum poisoned-training samples scored by Beatrix. Use 0 to score the full poisoned train set.",
    )
    parser.add_argument(
        "--beatrix_max_poison_samples_per_class",
        type=int,
        default=2048,
        help="Maximum poisoned-training samples sampled per true class before Beatrix scoring. Use 0 for no per-class cap.",
    )
    parser.add_argument(
        "--beatrix_deviation_batch_size",
        type=int,
        default=256,
        help="Batch size for Beatrix Gram-deviation scoring. Keeps large datasets such as poker from allocating huge tensors.",
    )
    parser.add_argument("--beatrix_max_power", type=int, default=8)
    parser.add_argument("--beatrix_large_max_clean_samples", type=int, default=2048)
    parser.add_argument("--beatrix_large_max_poison_samples", type=int, default=4096)
    parser.add_argument("--beatrix_large_max_poison_samples_per_class", type=int, default=1024)
    parser.add_argument("--beatrix_large_deviation_batch_size", type=int, default=128)
    parser.add_argument("--beatrix_large_max_power", type=int, default=4)
    parser.add_argument("--beatrix_large_bootstrap_splits", type=int, default=3)
    parser.add_argument("--beatrix_large_mmd_max_samples", type=int, default=250)
    parser.add_argument("--beatrix_large_retrain_epochs", type=int, default=15)
    parser.add_argument("--beatrix_class_statistic", choices=["rmmd", "kmmd"], default="rmmd")
    parser.add_argument("--beatrix_anomaly_threshold", type=float, default=math.exp(2.0))
    parser.add_argument("--beatrix_rmmd_lambda_p", type=float, default=0.0)
    parser.add_argument("--beatrix_rmmd_lambda_q", type=float, default=0.0)
    parser.add_argument("--beatrix_mmd_max_samples", type=int, default=500)
    parser.add_argument(
        "--beatrix_binary_mode",
        choices=["clean_null", "mad"],
        default="clean_null",
        help="For binary tasks, use clean-null MMD calibration instead of degenerate two-class MAD; 'mad' keeps the old behavior.",
    )
    parser.add_argument(
        "--beatrix_binary_stat_quantile",
        type=float,
        default=0.95,
        help="Clean-null statistic quantile used by Beatrix binary calibration.",
    )
    parser.add_argument(
        "--beatrix_binary_max_infected_labels",
        type=int,
        default=1,
        help="Maximum infected labels retained by binary Beatrix calibration; 0 keeps all labels above threshold.",
    )

    parser.add_argument("--strip_n_perturbations", type=int, default=64)
    parser.add_argument("--strip_large_n_perturbations", type=int, default=15)
    parser.add_argument("--strip_large_retrain_epochs", type=int, default=15)
    parser.add_argument("--strip_mix_mode", choices=["replace", "blend"], default="blend")
    parser.add_argument("--strip_replace_fraction", type=float, default=0.5)
    parser.add_argument("--strip_blend_alpha", type=float, default=0.5)
    parser.add_argument("--strip_false_rejection_rate", type=float, default=0.01)
    parser.add_argument("--strip_max_reference_samples", type=int, default=4096)
    parser.add_argument("--strip_calibration_samples", type=int, default=1024)
    parser.add_argument("--strip_large_max_reference_samples", type=int, default=2048)
    parser.add_argument("--strip_large_calibration_samples", type=int, default=512)
    parser.add_argument(
        "--strip_max_clean_eval_samples",
        type=int,
        default=4096,
        help="Maximum clean-test samples scored by STRIP. Use 0 to score the full clean test set.",
    )
    parser.add_argument("--strip_large_max_clean_eval_samples", type=int, default=2048)
    parser.add_argument(
        "--strip_max_triggered_eval_samples",
        type=int,
        default=4096,
        help="Maximum triggered-test samples scored by STRIP. Use 0 to score the full triggered set.",
    )
    parser.add_argument("--strip_large_max_triggered_eval_samples", type=int, default=2048)
    parser.add_argument(
        "--strip_max_train_samples",
        type=int,
        default=8192,
        help="Maximum poisoned-training samples scored for STRIP cleanup. Use 0 to score the full poisoned train set.",
    )
    parser.add_argument("--strip_large_max_train_samples", type=int, default=4096)
    parser.add_argument("--strip_perturb_batch_size", type=int, default=None)

    parser.add_argument("--nc_steps", type=int, default=200)
    parser.add_argument("--nc_large_steps", type=int, default=300)
    parser.add_argument("--nc_samples", type=int, default=1000)
    parser.add_argument("--nc_large_samples", type=int, default=512)
    parser.add_argument("--nc_batch_size", type=int, default=32)
    parser.add_argument("--nc_lr", type=float, default=0.01)
    parser.add_argument("--nc_init_cost", type=float, default=1e-3)
    parser.add_argument("--nc_patience", type=int, default=5)
    parser.add_argument("--nc_cost_multiplier", type=float, default=2.0)
    parser.add_argument("--nc_max_cost", type=float, default=1e6)
    parser.add_argument("--nc_attack_success_threshold", type=float, default=0.99)
    parser.add_argument("--nc_early_stop_threshold", type=float, default=1.0)
    parser.add_argument("--nc_early_stop_patience", type=int, default=25)
    parser.add_argument("--nc_verbose", type=int, default=1)
    parser.add_argument("--nc_max_clean_samples", type=int, default=1000)
    parser.add_argument("--nc_large_max_clean_samples", type=int, default=512)
    parser.add_argument("--nc_scan_labels", choices=["auto", "all", "target"], default="auto")
    parser.add_argument(
        "--nc_max_scan_labels",
        type=int,
        default=1,
        help="When --nc_scan_labels auto and large safeguards are active, scan target plus top-frequency labels up to this count.",
    )
    parser.add_argument("--nc_mitigation_label", choices=["detected", "target"], default="detected")
    parser.add_argument("--nc_unlearn_epochs", type=int, default=3)
    parser.add_argument("--nc_unlearn_clean_samples", type=int, default=2048)
    parser.add_argument("--nc_large_unlearn_clean_samples", type=int, default=1024)
    parser.add_argument("--nc_unlearn_trigger_fraction", type=float, default=0.2)
    parser.add_argument("--nc_unlearn_triggered_samples", type=int, default=2048)
    parser.add_argument("--nc_large_unlearn_triggered_samples", type=int, default=512)
    return parser


def validate_cli_args(args: argparse.Namespace) -> None:
    if args.batch_size is not None and args.batch_size <= 0:
        raise ValueError("--batch_size must be positive.")
    if args.retrain_epochs is not None and args.retrain_epochs <= 0:
        raise ValueError("--retrain_epochs must be positive when provided.")
    if args.large_dataset_threshold <= 0:
        raise ValueError("--large_dataset_threshold must be positive.")
    if not (0.0 <= args.prune_rate <= 1.0):
        raise ValueError("--prune_rate must be in [0, 1].")
    if args.pruning_accuracy_drop < 0:
        raise ValueError("--pruning_accuracy_drop must be non-negative.")
    if not (0.0 < args.pruning_step_fraction <= 1.0):
        raise ValueError("--pruning_step_fraction must be in (0, 1].")
    if args.anp_max_clean_samples <= 0:
        raise ValueError("--anp_max_clean_samples must be positive.")
    if args.anp_epochs <= 0:
        raise ValueError("--anp_epochs must be positive.")
    if args.anp_lr <= 0:
        raise ValueError("--anp_lr must be positive.")
    if args.anp_momentum < 0:
        raise ValueError("--anp_momentum must be non-negative.")
    if args.anp_eps < 0:
        raise ValueError("--anp_eps must be non-negative.")
    if args.anp_steps <= 0:
        raise ValueError("--anp_steps must be positive.")
    if not (0.0 <= args.anp_alpha <= 1.0):
        raise ValueError("--anp_alpha must be in [0, 1].")
    if not (0.0 <= args.anp_prune_rate <= 1.0):
        raise ValueError("--anp_prune_rate must be in [0, 1].")
    if args.anp_accuracy_drop < 0:
        raise ValueError("--anp_accuracy_drop must be non-negative.")
    if not (0.0 < args.anp_step_fraction <= 1.0):
        raise ValueError("--anp_step_fraction must be in (0, 1].")
    if args.anp_finetune_epochs < 0:
        raise ValueError("--anp_finetune_epochs must be non-negative.")
    if args.anp_finetune_max_samples <= 0:
        raise ValueError("--anp_finetune_max_samples must be positive.")
    if args.rnp_max_clean_samples <= 0:
        raise ValueError("--rnp_max_clean_samples must be positive.")
    if args.rnp_unlearning_epochs <= 0:
        raise ValueError("--rnp_unlearning_epochs must be positive.")
    if args.rnp_unlearning_lr <= 0:
        raise ValueError("--rnp_unlearning_lr must be positive.")
    if args.rnp_unlearning_momentum < 0:
        raise ValueError("--rnp_unlearning_momentum must be non-negative.")
    if args.rnp_unlearning_weight_decay < 0:
        raise ValueError("--rnp_unlearning_weight_decay must be non-negative.")
    if not (0.0 <= args.rnp_clean_threshold <= 1.0):
        raise ValueError("--rnp_clean_threshold must be in [0, 1].")
    if args.rnp_grad_clip < 0:
        raise ValueError("--rnp_grad_clip must be non-negative.")
    if args.rnp_recovering_epochs <= 0:
        raise ValueError("--rnp_recovering_epochs must be positive.")
    if args.rnp_recovering_lr <= 0:
        raise ValueError("--rnp_recovering_lr must be positive.")
    if args.rnp_recovering_momentum < 0:
        raise ValueError("--rnp_recovering_momentum must be non-negative.")
    if args.rnp_alpha <= 0:
        raise ValueError("--rnp_alpha must be positive.")
    if not (0.0 <= args.rnp_prune_rate <= 1.0):
        raise ValueError("--rnp_prune_rate must be in [0, 1].")
    if args.rnp_accuracy_drop < 0:
        raise ValueError("--rnp_accuracy_drop must be non-negative.")
    if not (0.0 < args.rnp_step_fraction <= 1.0):
        raise ValueError("--rnp_step_fraction must be in (0, 1].")
    if args.rnp_finetune_epochs < 0:
        raise ValueError("--rnp_finetune_epochs must be non-negative.")
    if args.rnp_finetune_max_samples <= 0:
        raise ValueError("--rnp_finetune_max_samples must be positive.")
    if args.abs_max_clean_samples <= 0:
        raise ValueError("--abs_max_clean_samples must be positive.")
    if args.abs_scan_samples <= 0:
        raise ValueError("--abs_scan_samples must be positive.")
    if args.abs_scan_steps < 2:
        raise ValueError("--abs_scan_steps must be at least 2.")
    if args.abs_stimulus_std_multiplier <= 0:
        raise ValueError("--abs_stimulus_std_multiplier must be positive.")
    if args.abs_stimulus_min_span <= 0:
        raise ValueError("--abs_stimulus_min_span must be positive.")
    if args.abs_max_scan_neurons < 0:
        raise ValueError("--abs_max_scan_neurons must be non-negative.")
    if args.abs_top_candidates <= 0:
        raise ValueError("--abs_top_candidates must be positive.")
    if args.abs_verify_top_candidates <= 0:
        raise ValueError("--abs_verify_top_candidates must be positive.")
    if args.abs_reverse_steps <= 0:
        raise ValueError("--abs_reverse_steps must be positive.")
    if args.abs_reverse_lr <= 0:
        raise ValueError("--abs_reverse_lr must be positive.")
    if args.abs_reverse_batch_size is not None and args.abs_reverse_batch_size <= 0:
        raise ValueError("--abs_reverse_batch_size must be positive when provided.")
    if not (0.0 < args.abs_trigger_train_fraction < 1.0):
        raise ValueError("--abs_trigger_train_fraction must be in (0, 1).")
    if not (0.0 <= args.abs_max_mask_fraction <= 1.0):
        raise ValueError("--abs_max_mask_fraction must be in [0, 1].")
    for field in [
        "abs_target_ce_weight",
        "abs_activation_weight",
        "abs_other_neuron_weight",
        "abs_mask_l1_weight",
        "abs_mask_size_weight",
        "abs_similarity_weight",
    ]:
        if getattr(args, field) < 0:
            raise ValueError(f"--{field} must be non-negative.")
    if not (0.0 <= args.abs_min_reverse_asr <= 1.0):
        raise ValueError("--abs_min_reverse_asr must be in [0, 1].")
    if not (0.0 <= args.abs_prune_rate <= 1.0):
        raise ValueError("--abs_prune_rate must be in [0, 1].")
    if args.abs_accuracy_drop < 0:
        raise ValueError("--abs_accuracy_drop must be non-negative.")
    if not (0.0 < args.abs_step_fraction <= 1.0):
        raise ValueError("--abs_step_fraction must be in (0, 1].")
    if args.abs_finetune_epochs < 0:
        raise ValueError("--abs_finetune_epochs must be non-negative.")
    if args.abs_finetune_max_samples <= 0:
        raise ValueError("--abs_finetune_max_samples must be positive.")
    if args.ss_expected_poison_fraction is not None and not (0.0 <= args.ss_expected_poison_fraction <= 1.0):
        raise ValueError("--ss_expected_poison_fraction must be in [0, 1].")
    if not (0.0 <= args.ss_target_fraction_scale <= 1.0):
        raise ValueError("--ss_target_fraction_scale must be in [0, 1].")
    if args.ss_large_retrain_epochs <= 0:
        raise ValueError("--ss_large_retrain_epochs must be positive.")
    if not (0.0 < args.beatrix_threshold_quantile < 1.0):
        raise ValueError("--beatrix_threshold_quantile must be in (0, 1).")
    if args.beatrix_bootstrap_splits < 2:
        raise ValueError("--beatrix_bootstrap_splits must be at least 2.")
    if args.beatrix_clean_data_per_class <= 0:
        raise ValueError("--beatrix_clean_data_per_class must be positive.")
    if args.beatrix_min_clean_per_class <= 0:
        raise ValueError("--beatrix_min_clean_per_class must be positive.")
    if args.beatrix_max_clean_samples <= 0:
        raise ValueError("--beatrix_max_clean_samples must be positive.")
    if args.beatrix_max_poison_samples < 0:
        raise ValueError("--beatrix_max_poison_samples must be non-negative.")
    if args.beatrix_max_poison_samples_per_class < 0:
        raise ValueError("--beatrix_max_poison_samples_per_class must be non-negative.")
    if args.beatrix_deviation_batch_size <= 0:
        raise ValueError("--beatrix_deviation_batch_size must be positive.")
    if args.beatrix_max_power <= 0:
        raise ValueError("--beatrix_max_power must be positive.")
    for field in [
        "beatrix_large_max_clean_samples",
        "beatrix_large_max_poison_samples",
        "beatrix_large_max_poison_samples_per_class",
        "beatrix_large_deviation_batch_size",
        "beatrix_large_max_power",
        "beatrix_large_mmd_max_samples",
        "beatrix_large_retrain_epochs",
    ]:
        if getattr(args, field) <= 0:
            raise ValueError(f"--{field} must be positive.")
    if args.beatrix_large_bootstrap_splits < 2:
        raise ValueError("--beatrix_large_bootstrap_splits must be at least 2.")
    if args.beatrix_anomaly_threshold < 0:
        raise ValueError("--beatrix_anomaly_threshold must be non-negative.")
    if args.beatrix_rmmd_lambda_p < 0 or args.beatrix_rmmd_lambda_q < 0:
        raise ValueError("--beatrix_rmmd_lambda_p and --beatrix_rmmd_lambda_q must be non-negative.")
    if args.beatrix_mmd_max_samples <= 0:
        raise ValueError("--beatrix_mmd_max_samples must be positive.")
    if not (0.0 < args.beatrix_binary_stat_quantile < 1.0):
        raise ValueError("--beatrix_binary_stat_quantile must be in (0, 1).")
    if args.beatrix_binary_max_infected_labels < 0:
        raise ValueError("--beatrix_binary_max_infected_labels must be non-negative.")
    if args.strip_n_perturbations <= 0:
        raise ValueError("--strip_n_perturbations must be positive.")
    if args.strip_large_n_perturbations <= 0:
        raise ValueError("--strip_large_n_perturbations must be positive.")
    if args.strip_large_retrain_epochs <= 0:
        raise ValueError("--strip_large_retrain_epochs must be positive.")
    if not (0.0 <= args.strip_replace_fraction <= 1.0):
        raise ValueError("--strip_replace_fraction must be in [0, 1].")
    if not (0.0 <= args.strip_blend_alpha <= 1.0):
        raise ValueError("--strip_blend_alpha must be in [0, 1].")
    if not (0.0 <= args.strip_false_rejection_rate <= 1.0):
        raise ValueError("--strip_false_rejection_rate must be in [0, 1].")
    if args.strip_max_reference_samples <= 0:
        raise ValueError("--strip_max_reference_samples must be positive.")
    if args.strip_calibration_samples <= 0:
        raise ValueError("--strip_calibration_samples must be positive.")
    for field in [
        "strip_large_max_reference_samples",
        "strip_large_calibration_samples",
        "strip_large_max_clean_eval_samples",
        "strip_large_max_triggered_eval_samples",
        "strip_large_max_train_samples",
    ]:
        if getattr(args, field) <= 0:
            raise ValueError(f"--{field} must be positive.")
    for field in [
        "strip_max_clean_eval_samples",
        "strip_max_triggered_eval_samples",
        "strip_max_train_samples",
    ]:
        if getattr(args, field) < 0:
            raise ValueError(f"--{field} must be non-negative.")
    if args.strip_perturb_batch_size is not None and args.strip_perturb_batch_size <= 0:
        raise ValueError("--strip_perturb_batch_size must be positive when provided.")
    if not (0.0 <= args.nc_unlearn_trigger_fraction <= 1.0):
        raise ValueError("--nc_unlearn_trigger_fraction must be in [0, 1].")
    if args.nc_lr <= 0:
        raise ValueError("--nc_lr must be positive.")
    if args.nc_init_cost < 0:
        raise ValueError("--nc_init_cost must be non-negative.")
    if args.nc_cost_multiplier <= 1.0:
        raise ValueError("--nc_cost_multiplier must be greater than 1.")
    if args.nc_max_cost <= 0:
        raise ValueError("--nc_max_cost must be positive.")
    if args.nc_max_cost < args.nc_init_cost:
        raise ValueError("--nc_max_cost must be greater than or equal to --nc_init_cost.")
    if not (0.0 <= args.nc_attack_success_threshold <= 1.0):
        raise ValueError("--nc_attack_success_threshold must be in [0, 1].")
    if args.nc_early_stop_threshold < 0:
        raise ValueError("--nc_early_stop_threshold must be non-negative.")
    for field in [
        "nc_steps",
        "nc_large_steps",
        "nc_samples",
        "nc_large_samples",
        "nc_batch_size",
        "nc_patience",
        "nc_early_stop_patience",
        "nc_max_clean_samples",
        "nc_large_max_clean_samples",
        "nc_max_scan_labels",
        "nc_unlearn_clean_samples",
        "nc_large_unlearn_clean_samples",
        "nc_large_unlearn_triggered_samples",
    ]:
        if getattr(args, field) <= 0:
            raise ValueError(f"--{field} must be positive.")
    if args.nc_unlearn_epochs < 0:
        raise ValueError("--nc_unlearn_epochs must be non-negative.")
    if args.nc_unlearn_triggered_samples < 0:
        raise ValueError("--nc_unlearn_triggered_samples must be non-negative.")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    validate_cli_args(args)
    ctx = load_context(args)

    print(
        f"Loaded {ctx.backend.name} run: dataset={ctx.dataset_name}, model={ctx.model_name}, "
        f"model_space={ctx.model_space}, target_label={ctx.target_label}"
    )
    print(f"Run dir: {ctx.run_dir}")
    print(f"Final poisoned model: {ctx.final_model_path}")
    baseline = evaluate_baseline(ctx)
    print(f"Baseline CDA={baseline['cda']:.6f}, ASR={baseline['asr']:.6f}")

    defenses = list(DEFENSES) if args.defense == "all" else [canonical_defense_name(args.defense)]
    all_results = []
    for defense_name in defenses:
        print(f"Running defense: {defense_name}")
        try:
            result = run_one_defense(ctx, args, defense_name, baseline)
            all_results.append(result)
            if result.get("status") == "runtime_detection":
                detection = result["runtime_detection"]
                print(
                    f"{defense_name}: STRIP threshold={detection['entropy_threshold']:.6f}, "
                    f"FRR={detection['false_rejection_rate']:.6f}, FAR={detection['false_acceptance_rate']:.6f}"
                )
            else:
                defended = result["defended"]
                comparison = result["comparison"]
                print(
                    f"{defense_name}: defended CDA={defended['cda']:.6f}, ASR={defended['asr']:.6f}, "
                    f"ASR reduction={comparison['asr_reduction']:.6f}"
                )
                detection = result.get("details", {}).get("runtime_detection")
                if detection is not None:
                    print(
                        f"{defense_name}: STRIP threshold={detection['entropy_threshold']:.6f}, "
                        f"FRR={detection['false_rejection_rate']:.6f}, FAR={detection['false_acceptance_rate']:.6f}"
                    )
        except Exception as exc:
            if not args.continue_on_error:
                raise
            out_dir = defense_dir(ctx, defense_name)
            error_result = {
                "defense": defense_name,
                "status": "failed",
                "error": repr(exc),
                "run_dir": str(ctx.run_dir),
            }
            ctx.backend.utils.save_json(out_dir / "defense_summary.json", error_result)
            all_results.append(error_result)
            print(f"{defense_name} failed: {exc}")

    ctx.backend.utils.save_json(ctx.defenses_root / "defense_results_summary.json", {"results": all_results})
    print(f"Defense outputs saved under: {ctx.defenses_root}")


if __name__ == "__main__":
    main()
