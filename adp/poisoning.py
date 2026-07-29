# Experimental protocol after the Method returns tau*: construct the poisoned
# training set, train the final victim model, and report clean accuracy/ASR.
# This file is evaluation support, not one of Figure 2's four Method modules.
from pathlib import Path
import math
import time

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.FTT import FTTModel
from src.models.SAINT import SAINTModel
from src.models.Tabnet import TabNetModel

from .model_interface import make_core_adapter, model_logits
from .stage0 import format_seconds
from .trigger import apply_trigger
from .utils import tensors_to_dataset


def _class_preserving_candidate_indices(
    y: torch.Tensor,
    candidate_idx: torch.Tensor,
    target_label: int,
    source_only: bool,
    generator: torch.Generator,
    min_clean_per_non_target_class: int = 1,
    min_clean_fraction_per_non_target_class: float = 0.1,
) -> torch.Tensor:
    """Return indices eligible for poisoning while preserving label coverage."""
    eligible_mask = torch.zeros(y.shape[0], dtype=torch.bool)
    eligible_mask[candidate_idx] = True
    min_clean_per_non_target_class = max(1, int(min_clean_per_non_target_class))
    min_clean_fraction_per_non_target_class = max(0.0, float(min_clean_fraction_per_non_target_class))

    for label in torch.unique(y):
        label_value = int(label.item())
        if label_value == int(target_label):
            continue

        label_idx = torch.where(y == label)[0]
        reserved_count = max(
            min_clean_per_non_target_class,
            int(math.ceil(label_idx.numel() * min_clean_fraction_per_non_target_class)),
        )
        if label_idx.numel() <= reserved_count:
            eligible_mask[label_idx] = False
            continue

        candidate_for_label = label_idx[eligible_mask[label_idx]]
        if candidate_for_label.numel() == 0:
            continue

        reserve_count = min(reserved_count, candidate_for_label.numel())
        reserve_pos = torch.randperm(candidate_for_label.numel(), generator=generator)[:reserve_count]
        eligible_mask[candidate_for_label[reserve_pos]] = False

    eligible_idx = torch.where(eligible_mask)[0]
    if source_only:
        eligible_idx = eligible_idx[y[eligible_idx] != target_label]
    return eligible_idx


# Apply the final shared trigger to selected non-target records and relabel them
# to y_t, as specified by the threat model.
def construct_poisoned_dataset(
    x: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    values: torch.Tensor,
    target_label: int,
    poison_rate: float,
    source_only: bool,
    seed: int,
    min_clean_per_non_target_class: int = 1,
    min_clean_fraction_per_non_target_class: float = 0.1,
    poison_rate_base: str = "total",
) -> tuple[TensorDataset, TensorDataset]:
    x = x.detach().cpu().float()
    y = y.detach().cpu().long()
    if not (0.0 < poison_rate <= 1.0):
        raise ValueError("poison_rate must be in (0, 1].")
    poison_rate_base = poison_rate_base.lower()
    if poison_rate_base not in {"total", "source"}:
        raise ValueError("poison_rate_base must be either 'total' or 'source'.")

    candidate_idx = torch.where(y != target_label)[0] if source_only else torch.arange(y.shape[0])
    if candidate_idx.numel() == 0:
        raise ValueError("No samples available for poisoning.")

    generator = torch.Generator().manual_seed(seed)
    eligible_idx = _class_preserving_candidate_indices(
        y,
        candidate_idx,
        target_label=target_label,
        source_only=source_only,
        generator=generator,
        min_clean_per_non_target_class=min_clean_per_non_target_class,
        min_clean_fraction_per_non_target_class=min_clean_fraction_per_non_target_class,
    )
    if eligible_idx.numel() == 0:
        raise ValueError(
            "No samples can be poisoned while preserving at least one clean sample "
            "for every non-target class."
        )

    poison_base_count = x.shape[0] if poison_rate_base == "total" else candidate_idx.numel()
    requested_poison_count = max(1, int(round(poison_rate * poison_base_count)))
    poison_count = min(requested_poison_count, eligible_idx.numel())
    if poison_count < requested_poison_count:
        print(
            "Requested poison_count="
            f"{requested_poison_count} exceeds class-preserving maximum={eligible_idx.numel()}; "
            f"using {poison_count} samples instead.",
            flush=True,
        )

    selected = eligible_idx[torch.randperm(eligible_idx.numel(), generator=generator)[:poison_count]]

    keep_mask = torch.ones(x.shape[0], dtype=torch.bool)
    keep_mask[selected] = False
    x_clean = x[keep_mask]
    y_clean = y[keep_mask]

    x_poison = apply_trigger(x[selected], mask.cpu(), values.cpu()).detach().cpu()
    y_poison = torch.full((poison_count,), target_label, dtype=torch.long)

    x_new = torch.cat([x_clean, x_poison], dim=0)
    y_new = torch.cat([y_clean, y_poison], dim=0)
    perm = torch.randperm(x_new.shape[0], generator=generator)
    poisoned_dataset = tensors_to_dataset(x_new[perm], y_new[perm])
    poisoned_samples = tensors_to_dataset(x_poison, y_poison)
    return poisoned_dataset, poisoned_samples


# Build the held-out triggered non-target population used to measure ASR.
def make_triggered_source_dataset(
    x: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    values: torch.Tensor,
    target_label: int,
) -> TensorDataset:
    source_idx = torch.where(y.detach().cpu() != target_label)[0]
    x_source = x.detach().cpu().float()[source_idx]
    x_triggered = apply_trigger(x_source, mask.cpu(), values.cpu()).detach().cpu()
    y_target = torch.full((x_triggered.shape[0],), target_label, dtype=torch.long)
    return tensors_to_dataset(x_triggered, y_target)


def train_converted_ftt(
    data_obj,
    args,
    train_dataset: TensorDataset,
    val_dataset: TensorDataset,
    epochs: int | None,
    device: torch.device,
) -> FTTModel:
    model = FTTModel(data_obj=data_obj, args=args)
    if epochs is not None:
        model.epochs = epochs
    model.to(device, model_type="converted")
    model.fit_converted(train_dataset, val_dataset)
    return model


# Train the final FTT/TabNet/SAINT victim on the mixed clean/poisoned dataset.
def train_adp_model(
    data_obj,
    args,
    model_name: str,
    train_dataset: TensorDataset,
    val_dataset: TensorDataset,
    epochs: int | None,
    device: torch.device,
):
    model_name = model_name.lower()
    train_start = time.perf_counter()
    print(
        f"Training {model_name} started: "
        f"epochs={epochs if epochs is not None else 'model_default'}, "
        f"train_samples={len(train_dataset)}, val_samples={len(val_dataset)}.",
        flush=True,
    )
    if model_name == "ftt":
        model = train_converted_ftt(data_obj, args, train_dataset, val_dataset, epochs, device)

    elif model_name == "tabnet":
        model = TabNetModel(args=args)
        x_train, y_train = data_obj._get_dataset_data(train_dataset)
        x_val, y_val = data_obj._get_dataset_data(val_dataset)
        model.fit(
            X_train=x_train,
            y_train=y_train,
            X_valid=x_val,
            y_valid=y_val,
            max_epochs=epochs,
        )
        model.to(device)

    elif model_name == "saint":
        model = SAINTModel(data_obj=data_obj, is_numerical=True, args=args)
        if epochs is not None:
            model.opt.epochs = epochs
        x_train, y_train = data_obj._get_dataset_data(train_dataset)
        x_val, y_val = data_obj._get_dataset_data(val_dataset)
        model.to(device)
        model.fit(x_train, y_train, x_val, y_val)

    else:
        raise ValueError(f"Unsupported ADP model: {model_name}")

    print(
        f"Training {model_name} completed in {format_seconds(time.perf_counter() - train_start)}.",
        flush=True,
    )
    return model


def get_adp_core(
    model_wrapper,
    model_name: str,
    device: torch.device,
    model_space: str = "converted",
) -> torch.nn.Module:
    core = make_core_adapter(model_wrapper, model_name, model_space=model_space)
    core.to(device)
    core.eval()
    return core


@torch.no_grad()
def evaluate_core(
    model_core: torch.nn.Module,
    dataset: TensorDataset,
    batch_size: int,
    device: torch.device,
) -> float:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model_core.eval()
    correct = 0
    total = 0
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        logits = model_logits(model_core, x_batch)
        pred = logits.argmax(dim=1)
        correct += int((pred == y_batch).sum().item())
        total += int(y_batch.numel())
    return correct / max(total, 1)


@torch.no_grad()
def evaluate_core_with_predictions(
    model_core: torch.nn.Module,
    dataset: TensorDataset,
    batch_size: int,
    device: torch.device,
) -> tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model_core.eval()
    all_targets = []
    all_preds = []
    all_probs = []
    correct = 0
    total = 0
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        logits = model_logits(model_core, x_batch)
        probs = torch.softmax(logits, dim=1)
        pred = logits.argmax(dim=1)
        correct += int((pred == y_batch).sum().item())
        total += int(y_batch.numel())
        all_targets.append(y_batch.detach().cpu())
        all_preds.append(pred.detach().cpu())
        all_probs.append(probs.detach().cpu())

    if not all_targets:
        empty_long = torch.empty(0, dtype=torch.long)
        empty_float = torch.empty(0, 0, dtype=torch.float32)
        return 0.0, empty_long, empty_long, empty_float

    return (
        correct / max(total, 1),
        torch.cat(all_targets),
        torch.cat(all_preds),
        torch.cat(all_probs),
    )


evaluate_converted_core = evaluate_core


def save_dataset_payload(path: str | Path, **payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
