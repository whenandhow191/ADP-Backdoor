from __future__ import annotations

# Cross-run aggregation for the paper's defense tables and plots. This is
# experimental reporting code, outside the ADP bilevel Method.
import argparse
import json
import math
import re
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.chart.text import RichText
from openpyxl.drawing.text import CharacterProperties, Font as DrawingFont, Paragraph, ParagraphProperties, RichTextProperties
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo


ROOT = Path(__file__).resolve().parents[1]
COMPARE_DIR = ROOT / "compare"

DEFAULT_RUN_DIRS: list[Path] = []

DEFENSE_ORDER = ["ss", "pruning", "nc", "beatrix", "strip", "anp", "rnp", "abs"]

DEFENSE_ALIASES = {
    "spectral_signatures": "ss",
    "spectral-signatures": "ss",
    "spectral": "ss",
    "fine_pruning": "pruning",
    "fine-pruning": "pruning",
    "fp": "pruning",
    "neural_cleanse": "nc",
    "neural-cleanse": "nc",
}

MODEL_ALIASES = {
    "ftt": "ftt",
    "fttransformer": "ftt",
    "ft-transformer": "ftt",
    "tabnet": "tabnet",
    "saint": "saint",
    "xgboost": "xgboost",
    "xgb": "xgboost",
}

DEFENSE_META = {
    "ss": {
        "display": "Spectral Signatures",
        "family": "Data filtering / robust statistics",
        "paper": "Spectral Signatures in Backdoor Attacks",
        "url": "https://arxiv.org/abs/1811.00636",
        "focus": "Removed suspicious samples, spectral scores, ASR/CDA after retraining.",
        "idea": "Remove high-score representation outliers before retraining.",
    },
    "pruning": {
        "display": "Fine-pruning",
        "family": "Neuron pruning + fine-tuning",
        "paper": "Fine-Pruning: Defending Against Backdooring Attacks on Deep Neural Networks",
        "url": "https://arxiv.org/abs/1805.12185",
        "focus": "Pruned neurons, clean-accuracy drop threshold, pre/post fine-tuning ASR/CDA.",
        "idea": "Prune low-activation neurons and fine-tune on clean samples.",
    },
    "nc": {
        "display": "Neural Cleanse",
        "family": "Trigger reverse engineering + mitigation",
        "paper": "Neural Cleanse: Identifying and Mitigating Backdoor Attacks in Neural Networks",
        "url": "https://doi.org/10.1109/SP.2019.00031",
        "focus": "Mask L1 norm, anomaly score, detected label, mitigation label, unlearning samples.",
        "idea": "Reverse-engineer small label-specific triggers and flag anomalously small masks.",
    },
    "beatrix": {
        "display": "Beatrix",
        "family": "Gram-matrix activation anomaly detection",
        "paper": 'The "Beatrix" Resurrections: Robust Backdoor Detection via Gram Matrices',
        "url": "https://arxiv.org/abs/2209.11715",
        "focus": "Removed suspicious samples, infected labels, RMMD/MAD statistics, thresholds.",
        "idea": "Use Gram-matrix activation statistics to detect anomalous poisoned samples.",
    },
    "strip": {
        "display": "STRIP",
        "family": "Runtime entropy detection + cleanup",
        "paper": "STRIP: A Defence Against Trojan Attacks on Deep Neural Networks",
        "url": "https://arxiv.org/abs/1902.06531",
        "focus": "Entropy threshold, FRR/FAR, triggered rejection rate, rejected samples.",
        "idea": "Detect trigger-dominated inputs by low prediction entropy under perturbations.",
    },
    "anp": {
        "display": "ANP",
        "family": "Adversarial neuron perturbation + pruning",
        "paper": "Adversarial Neuron Pruning Purifies Backdoored Deep Models",
        "url": "https://arxiv.org/abs/2110.14430",
        "focus": "Mask sensitivity statistics, pruned neurons, pruning curve, clean validation accuracy.",
        "idea": "Find neurons sensitive to adversarial perturbation and prune them.",
    },
    "rnp": {
        "display": "RNP",
        "family": "Unlearning/recovering neuron pruning",
        "paper": "Reconstructive Neuron Pruning for Backdoor Defense",
        "url": "https://arxiv.org/abs/2305.14876",
        "focus": "Mask distribution, stopped unlearning epoch, pruned neurons, recovering settings.",
        "idea": "Expose backdoor neurons through unlearning, recover normal behavior, then prune.",
    },
    "abs": {
        "display": "ABS",
        "family": "Artificial brain stimulation + trigger recovery",
        "paper": "ABS: Scanning Neural Networks for Back-doors by Artificial Brain Stimulation",
        "url": "https://dl.acm.org/doi/10.1145/3319535.3363216",
        "focus": "Detected neuron/label, candidate count, reverse ASR, ABS score, mask L1.",
        "idea": "Stimulate internal neurons to find compromised neurons and recover likely triggers.",
    },
}

METRIC_FIELDS = {
    "ss": [
        ("Removed suspicious samples", ["details", "removed_count"]),
        ("Kept training samples", ["details", "kept_count"]),
        ("Retrain epochs", ["details", "retrain_epochs"]),
        ("Large safeguard", ["details", "large_dataset_safeguard", "enabled"]),
        ("Expected poison fraction label 0", ["details", "expected_poison_fraction", "0"]),
        ("Expected poison fraction label 1", ["details", "expected_poison_fraction", "1"]),
        ("Extra removal multiplier", ["details", "extra_multiplier"]),
        ("Target fraction scale", ["details", "target_fraction_scale"]),
    ],
    "pruning": [
        ("Prune rate", ["details", "prune_rate"]),
        ("Accuracy-drop limit", ["details", "pruning_accuracy_drop"]),
        ("Clean val acc before pruning", ["details", "clean_validation_accuracy_before_pruning"]),
        ("Pruned count", ["details", "pruned_count"]),
        ("Pre-finetune ASR %", ["details", "pruned_pre_finetune_asr"]),
        ("Fine-tune epochs", ["details", "finetune_epochs"]),
    ],
    "nc": [
        ("Detected label", ["details", "detected_label"]),
        ("Mitigation label", ["details", "mitigation_label"]),
        ("Scan policy", ["details", "scan_policy"]),
        ("Scanned labels", ["details", "scanned_labels"]),
        ("NC steps", ["details", "steps"]),
        ("NC samples", ["details", "samples"]),
        ("Large safeguard", ["details", "large_dataset_safeguard", "enabled"]),
        ("Target-label anomaly score", ["details", "target_label_anomaly_score"]),
        ("Mask norm label 0", ["details", "mask_norms", "0"]),
        ("Mask norm label 1", ["details", "mask_norms", "1"]),
        ("Unlearn epochs", ["details", "unlearn_epochs"]),
    ],
    "beatrix": [
        ("Removed suspicious samples", ["details", "removed_count"]),
        ("Infected labels", ["details", "infected_labels"]),
        ("Poison scored samples", ["details", "poison_samples"]),
        ("Poison available samples", ["details", "poison_total_available"]),
        ("Deviation batch size", ["details", "deviation_batch_size"]),
        ("Max power", ["details", "max_power"]),
        ("MMD max samples", ["details", "mmd_max_samples"]),
        ("Retrain epochs", ["details", "retrain_epochs"]),
        ("Large safeguard", ["details", "large_dataset_safeguard", "enabled"]),
        ("Threshold quantile", ["details", "threshold_quantile"]),
        ("Class statistic median", ["details", "class_statistic_median"]),
        ("Class statistic MAD", ["details", "class_statistic_mad"]),
        ("Threshold candidate count", ["details", "threshold_candidate_count"]),
    ],
    "strip": [
        ("Entropy threshold", ["details", "entropy_threshold"]),
        ("Perturbations", ["details", "n_perturbations"]),
        ("Configured perturbations", ["details", "configured_n_perturbations"]),
        ("Retrain epochs", ["details", "retrain_epochs"]),
        ("Large safeguard", ["details", "large_dataset_safeguard", "enabled"]),
        ("Observed FRR", ["details", "runtime_detection", "false_rejection_rate"]),
        ("Observed FAR", ["details", "runtime_detection", "false_acceptance_rate"]),
        ("Triggered rejection rate", ["details", "runtime_detection", "triggered_rejection_rate"]),
        ("Clean rejected count", ["details", "runtime_detection", "clean_rejected_count"]),
        ("Train rejected count", ["details", "training_cleanup", "train_rejected_count"]),
        ("Clean scored samples", ["details", "runtime_detection", "clean_total"]),
        ("Clean available samples", ["details", "runtime_detection", "clean_total_available"]),
        ("Triggered scored samples", ["details", "runtime_detection", "triggered_total"]),
        ("Triggered available samples", ["details", "runtime_detection", "triggered_total_available"]),
        ("Train scored samples", ["details", "training_cleanup", "train_total"]),
        ("Train available samples", ["details", "training_cleanup", "train_total_available"]),
        ("Mean triggered entropy", ["details", "mean_triggered_entropy"]),
    ],
    "anp": [
        ("Layer", ["details", "layer"]),
        ("Network mask count", ["details", "network_mask_count"]),
        ("Mask mean", ["details", "mask_summary", "mean"]),
        ("Mask std", ["details", "mask_summary", "std"]),
        ("Pruned count", ["details", "pruned_count"]),
        ("Pre-finetune ASR %", ["details", "pruned_pre_finetune_asr"]),
    ],
    "rnp": [
        ("Layer", ["details", "layer"]),
        ("Network mask count", ["details", "network_mask_count"]),
        ("Mask mean", ["details", "mask_summary", "mean"]),
        ("Mask std", ["details", "mask_summary", "std"]),
        ("Stopped unlearning epoch", ["details", "stopped_unlearning_epoch"]),
        ("Pruned count", ["details", "pruned_count"]),
        ("Pre-finetune ASR %", ["details", "pruned_pre_finetune_asr"]),
    ],
    "abs": [
        ("Detected label", ["details", "detected_label"]),
        ("Detected neuron", ["details", "detected_neuron"]),
        ("Candidate count", ["details", "candidate_count"]),
        ("Target candidate count", ["details", "target_candidate_count"]),
        ("Best reverse ASR %", ["details", "best_reverse_asr"]),
        ("Best ABS score", ["details", "best_abs_score"]),
        ("Best mask L1", ["details", "best_mask_l1"]),
        ("Pruned count", ["details", "pruned_count"]),
    ],
}

HEADER_FILL = PatternFill("solid", fgColor="1F4E79")
TITLE_FILL = PatternFill("solid", fgColor="1F4E79")
NOTE_FILL = PatternFill("solid", fgColor="FFF2CC")
TEXT = "243B53"
WHITE = "FFFFFF"
THIN = Side(style="thin", color="D9E2EC")
MED = Side(style="medium", color="334E68")
FONT_NAME = "Times New Roman"


def pct(value: Any) -> float | None:
    return value * 100.0 if isinstance(value, (int, float)) else None


def safe_round(value: Any, digits: int = 3) -> Any:
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return round(value, digits)
    return value


def nested(obj: Any, keys: list[str], default: Any = None) -> Any:
    cur = obj
    for key in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(key, default)
    return cur


def compact(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, list):
        return ", ".join(map(str, value[:4])) + (f" ... ({len(value)} total)" if len(value) > 4 else "")
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9._-]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("._-")
    return value or "run"


def poison_rate_slug(value: Any) -> str:
    if isinstance(value, (int, float)):
        percent = value * 100.0 if abs(value) <= 1 else value
        text = f"{percent:.6f}".rstrip("0").rstrip(".")
    else:
        raw = str(value or "").strip()
        if not raw:
            return "unknown"
        match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*%?", raw)
        if match:
            number = float(match.group(1))
            percent = number if raw.endswith("%") or number > 1 else number * 100.0
            text = f"{percent:.6f}".rstrip("0").rstrip(".")
        else:
            text = slug(raw)
            return text or "unknown"
    return f"{text}%"


def target_label_slug(value: Any) -> str | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return f"tl{slug(str(value))}"


def trigger_budget_slug(value: Any, is_ratio: bool = False) -> str | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None

    if isinstance(value, (int, float)):
        number = float(value)
        if is_ratio or abs(number) < 1:
            return f"tb{poison_rate_slug(number)}"
        return f"tb{math.ceil(number)}feat"

    raw = str(value).strip()
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*%?", raw)
    if match:
        number = float(match.group(1))
        ratio = raw.endswith("%") or is_ratio or number < 1
        if ratio:
            percent = number if raw.endswith("%") or number > 1 else number * 100.0
            text = f"{percent:.6f}".rstrip("0").rstrip(".")
            return f"tb{text}%"
        return f"tb{math.ceil(number)}feat"

    return f"tb{slug(raw)}"


def strength_slug(value: Any) -> str:
    return slug(str(value or "strong"))


def canonical_defense(value: str | None) -> str:
    raw = (value or "").strip().lower()
    raw = raw.removeprefix("defense_")
    raw = raw.replace("-", "_")
    return DEFENSE_ALIASES.get(raw, raw)


def display_attack(value: str | None, fallback: str) -> str:
    raw = slug(value or fallback)
    aliases = {
        "adp": "ADP",
        "adp_no_stage0": "ADP w/o Stage 0",
        "adp_no_adp_constraint": "ADP w/o ADP Constraint",
        "adp_no_state_diagnosis": "ADP w/o State Diagnosis",
    }
    return aliases.get(raw, raw.upper() if len(raw) <= 4 else raw)


def resolve_run_dir(raw: str | Path) -> Path:
    path = Path(raw).expanduser()
    candidates = [path]
    if not path.is_absolute():
        candidates.extend([Path.cwd() / path, ROOT / path])
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Result directory does not exist: {raw}")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def is_defense_artifact(path: Path) -> bool:
    return "defenses" in path.parts or any(part.startswith("defense_") for part in path.parts)


def find_summary_file(run_dir: Path) -> Path | None:
    candidates: list[tuple[int, Path]] = []
    for pattern, rank in [("*summary.json", 0), ("metrics/*summary.json", 1)]:
        for path in run_dir.glob(pattern):
            if path.name not in {"defense_summary.json", "defense_results_summary.json"}:
                candidates.append((rank, path))
    if not candidates:
        for path in run_dir.rglob("*summary.json"):
            if path.name in {"defense_summary.json", "defense_results_summary.json"} or is_defense_artifact(path):
                continue
            candidates.append((len(path.relative_to(run_dir).parts) + 10, path))
    if not candidates:
        return None
    return sorted(candidates, key=lambda item: (item[0], len(item[1].relative_to(run_dir).parts), item[1].name))[0][1]


def collect_individual_defense_summaries(strength_dir: Path) -> tuple[list[Path], dict[str, Any]]:
    results = []
    paths = []
    if not strength_dir.exists():
        return paths, {"results": [], "summary_source": "individual_defense_summary"}

    for path in sorted(strength_dir.glob("defense_*/defense_summary.json")):
        row = read_json(path)
        key = canonical_defense(row.get("defense") or path.parent.name)
        if not key:
            continue
        row.setdefault("defense", key)
        results.append(row)
        paths.append(path)

    return paths, {
        "results": results,
        "summary_source": "individual_defense_summary",
        "summary_paths": [str(path) for path in paths],
    }


def find_defense_summary(run_dir: Path, strength: str) -> tuple[Path | None, dict[str, Any]]:
    defenses_dir = run_dir / "defenses"
    strengths = ["strong", "medium", "weak"] if strength == "auto" else [strength]

    # Primary source: each defense folder owns its own defense_summary.json.
    # The aggregate defense_results_summary.json is only a fallback because it
    # can be overwritten by partial reruns.
    individual_candidates = []
    for item in strengths:
        strength_dir = defenses_dir / item
        paths, data = collect_individual_defense_summaries(strength_dir)
        if paths:
            if strength != "auto" and item == strength:
                return strength_dir, data
            individual_candidates.append((len(paths), strength_dir.stat().st_mtime, strength_dir, data))

    if individual_candidates:
        _, _, strength_dir, data = sorted(individual_candidates, key=lambda item: (item[0], item[1]), reverse=True)[0]
        return strength_dir, data

    # Fallback: legacy aggregate summary.
    for item in strengths:
        path = defenses_dir / item / "defense_results_summary.json"
        if path.exists():
            data = read_json(path)
            data.setdefault("summary_source", "aggregate_defense_results_summary")
            return path, data

    if strength != "auto":
        return None, {"results": [], "summary_source": "none"}

    candidates = list(defenses_dir.rglob("defense_results_summary.json"))
    if not candidates:
        return None, {"results": [], "summary_source": "none"}

    scored = []
    for path in candidates:
        data = read_json(path)
        data.setdefault("summary_source", "aggregate_defense_results_summary")
        scored.append((len(data.get("results", [])), path.stat().st_mtime, path, data))
    _, _, path, data = sorted(scored, key=lambda item: (item[0], item[1]), reverse=True)[0]
    return path, data


def infer_defense_strength(path: Path | None, requested: str) -> str:
    if path:
        parts = list(path.parts)
        if "defenses" in parts:
            idx = parts.index("defenses")
            if idx + 1 < len(parts):
                return parts[idx + 1]
    return requested


def infer_from_folder(run_dir: Path) -> dict[str, str | None]:
    name = run_dir.name.lower()
    name = re.sub(r"^\d{8}_\d{6}_", "", name)
    tokens = [t for t in re.split(r"[_\-\s]+", name) if t]
    tokens = [t for t in tokens if not re.fullmatch(r"\d+(\.\d+)?%?", t)]

    dataset = tokens[0] if tokens else None
    model = None
    attack = None
    for idx, token in enumerate(tokens):
        model_key = MODEL_ALIASES.get(token)
        if model_key:
            model = model_key
            dataset = "_".join(tokens[:idx]) or dataset
            tail = [t for t in tokens[idx + 1 :] if t not in {"run", "results"}]
            attack = tail[0] if tail else None
            break
    if model is None and len(tokens) >= 2:
        model = MODEL_ALIASES.get(tokens[1], tokens[1])
        attack = tokens[2] if len(tokens) >= 3 else None
    if attack is None:
        for token in tokens:
            if token == "adp":
                attack = token
                break
    return {"dataset": dataset, "model": model, "attack": attack}


def infer_model_space(summary: dict[str, Any], by_defense: dict[str, dict[str, Any]]) -> str | None:
    if summary.get("model_space"):
        return summary["model_space"]
    for row in by_defense.values():
        if row.get("model_space"):
            return row["model_space"]
    final_model = str(summary.get("final_model_path", "")).lower()
    if "converted" in final_model:
        return "converted"
    if "original" in final_model:
        return "original"
    return None


def load_activation_metrics(run_dir: Path, summary: dict[str, Any]) -> dict[str, Any]:
    nested_metrics = summary.get("activation_metrics")
    metrics = dict(nested_metrics) if isinstance(nested_metrics, dict) else {}
    for key in ("epsilon_act", "d_act", "d_act_norm"):
        if summary.get(key) is not None:
            metrics[key] = summary.get(key)
    if all(metrics.get(key) is not None for key in ("epsilon_act", "d_act", "d_act_norm")):
        return metrics

    candidates = [
        run_dir / "metrics" / "final_model_dact.json",
        run_dir / "final_model_dact.json",
    ]
    for path in candidates:
        if not path.exists():
            continue
        data = read_json(path)
        for key in ("epsilon_act", "d_act", "d_act_norm"):
            if metrics.get(key) is None and data.get(key) is not None:
                metrics[key] = data.get(key)
        metrics.setdefault("sidecar_path", str(path))
        break
    return metrics


def load_run(run_dir: Path, strength: str, label_override: str | None = None) -> dict[str, Any]:
    summary_path = find_summary_file(run_dir)
    summary = read_json(summary_path) if summary_path else {}
    defense_summary_path, defense_summary = find_defense_summary(run_dir, strength)
    by_defense = {}
    for row in defense_summary.get("results", []):
        key = canonical_defense(row.get("defense"))
        if key:
            by_defense[key] = row

    folder_meta = infer_from_folder(run_dir)
    attack_raw = summary.get("attack") or folder_meta["attack"] or label_override or run_dir.name
    label = label_override or display_attack(attack_raw, run_dir.name)
    raw_trigger_budget = nested(summary, ["run_args", "trigger_budget"])
    trigger_budget_ratio = nested(summary, ["run_args", "trigger_budget_ratio"])
    trigger_budget = trigger_budget_ratio if trigger_budget_ratio is not None else raw_trigger_budget
    trigger_budget_is_ratio = trigger_budget_ratio is not None or (
        isinstance(raw_trigger_budget, (int, float)) and raw_trigger_budget < 1
    )
    activation_metrics = load_activation_metrics(run_dir, summary)
    selected_trigger = summary.get("selected_trigger")
    actual_trigger_feature_count = summary.get("actual_trigger_feature_count")
    if actual_trigger_feature_count is None and isinstance(selected_trigger, list):
        actual_trigger_feature_count = len(selected_trigger)
    return {
        "label": label,
        "run_dir": run_dir,
        "folder": str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir),
        "summary_path": summary_path,
        "defense_summary_path": defense_summary_path,
        "defense_summary_source": defense_summary.get("summary_source"),
        "requested_strength": strength,
        "defense_strength": infer_defense_strength(defense_summary_path, strength),
        "summary_data": summary,
        "by_defense": by_defense,
        "dataset": summary.get("dataset") or summary.get("dataset_loader_name") or folder_meta["dataset"],
        "model": summary.get("model") or folder_meta["model"],
        "attack": display_attack(attack_raw, run_dir.name),
        "model_space": infer_model_space(summary, by_defense),
        "target_label": summary.get("target_label") or nested(summary, ["run_args", "target_label"]),
        "poison_rate": nested(summary, ["run_args", "poison_rate"]),
        "trigger_budget": trigger_budget,
        "trigger_budget_is_ratio": trigger_budget_is_ratio,
        "resolved_min_trigger_features": summary.get("resolved_min_trigger_features"),
        "resolved_max_trigger_features": summary.get("resolved_max_trigger_features"),
        "actual_trigger_feature_count": actual_trigger_feature_count,
        "candidate_pool_size": summary.get("candidate_pool_size")
        or nested(summary, ["run_args", "num_candidates"]),
        "top_k": summary.get("top_k") or nested(summary, ["run_args", "top_k"]),
        "experiment_tag": summary.get("experiment_tag")
        or nested(summary, ["run_args", "experiment_tag"]),
        "baseline_asr": summary.get("asr"),
        "baseline_cda": summary.get("cda"),
        "epsilon_act": activation_metrics.get("epsilon_act"),
        "d_act": activation_metrics.get("d_act"),
        "d_act_norm": activation_metrics.get("d_act_norm"),
        "activation_metrics": activation_metrics,
        "available_defenses": sorted(by_defense),
    }


def defense_keys(runs: list[dict[str, Any]], include_missing: bool, selected: list[str] | None) -> list[str]:
    present = {key for run in runs for key in run["by_defense"]}
    if selected:
        keys = [canonical_defense(key) for key in selected]
    elif include_missing:
        keys = [*DEFENSE_ORDER, *sorted(present - set(DEFENSE_ORDER))]
    else:
        keys = [key for key in DEFENSE_ORDER if key in present]
        keys.extend(sorted(present - set(DEFENSE_ORDER)))
    return list(dict.fromkeys(keys))


def meta_for(key: str) -> dict[str, str]:
    return DEFENSE_META.get(
        key,
        {
            "display": key,
            "family": "Custom / unknown",
            "paper": "",
            "url": "",
            "focus": "Metrics extracted directly from defense_summary.json.",
            "idea": "",
        },
    )


def row_baseline(run: dict[str, Any], row: dict[str, Any] | None, metric: str) -> Any:
    return nested(row, ["baseline", metric]) if row else run.get(f"baseline_{metric}")


def defended(row: dict[str, Any] | None, metric: str) -> Any:
    return nested(row, ["defended", metric]) if row else None


def reduction_pp(row: dict[str, Any] | None, baseline: Any, defended_value: Any, metric: str) -> Any:
    if not row:
        return None
    if metric == "asr":
        recorded = nested(row, ["comparison", "asr_reduction_percent_points"])
        if recorded is not None:
            return recorded
        if isinstance(baseline, (int, float)) and isinstance(defended_value, (int, float)):
            return pct(baseline - defended_value)
    if metric == "cda":
        recorded = nested(row, ["comparison", "cda_change_percent_points"])
        if recorded is not None:
            return recorded
        if isinstance(baseline, (int, float)) and isinstance(defended_value, (int, float)):
            return pct(defended_value - baseline)
    return None


def comparison_rows(runs: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    rows = []
    left, right = runs
    for key in keys:
        meta = meta_for(key)
        out = {"Defense": meta["display"], "Key": key, "Family": meta["family"], "Metric focus": meta["focus"]}
        defended_asrs = []
        defended_cdas = []
        missing = []

        for run in runs:
            label = run["label"]
            row = run["by_defense"].get(key)
            b_asr = row_baseline(run, row, "asr")
            b_cda = row_baseline(run, row, "cda")
            d_asr = defended(row, "asr")
            d_cda = defended(row, "cda")
            out[f"{label} status"] = "missing" if row is None else str(row.get("status") or "ok")
            out[f"{label} initial ASR %"] = pct(b_asr)
            out[f"{label} initial CDA %"] = pct(b_cda)
            out[f"{label} defended ASR %"] = pct(d_asr)
            out[f"{label} defended CDA %"] = pct(d_cda)
            out[f"{label} ASR reduction pp"] = reduction_pp(row, b_asr, d_asr, "asr")
            out[f"{label} CDA change pp"] = reduction_pp(row, b_cda, d_cda, "cda")
            out[f"{label} ASR retention %"] = pct(d_asr / b_asr) if isinstance(d_asr, (int, float)) and b_asr else None
            defended_asrs.append(d_asr)
            defended_cdas.append(d_cda)
            if not row:
                missing.append(label)

        l_asr, r_asr = defended_asrs
        l_cda, r_cda = defended_cdas
        out[f"{right['label']} - {left['label']} ASR pp"] = pct(r_asr - l_asr) if isinstance(l_asr, (int, float)) and isinstance(r_asr, (int, float)) else None
        out[f"{right['label']} - {left['label']} CDA pp"] = pct(r_cda - l_cda) if isinstance(l_cda, (int, float)) and isinstance(r_cda, (int, float)) else None
        out["Higher defended ASR"] = (
            right["label"]
            if isinstance(l_asr, (int, float)) and isinstance(r_asr, (int, float)) and r_asr > l_asr
            else left["label"]
            if isinstance(l_asr, (int, float)) and isinstance(r_asr, (int, float)) and l_asr > r_asr
            else "Tie"
            if isinstance(l_asr, (int, float)) and isinstance(r_asr, (int, float))
            else ""
        )
        out["Availability"] = "both" if not missing else "missing: " + ", ".join(missing)
        rows.append(out)
    return rows


def metric_rows(runs: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    rows = []
    left, right = runs
    for key in keys:
        meta = meta_for(key)
        fields = METRIC_FIELDS.get(key, [])
        if not fields:
            continue
        for metric, path in fields:
            out = {"Defense": meta["display"], "Metric": metric, "Why this metric matters": meta["focus"]}
            values = []
            for run in runs:
                value = nested(run["by_defense"].get(key), path)
                if metric.endswith("ASR %"):
                    value = pct(value)
                out[run["label"]] = compact(value)
                values.append(value)
            out[f"Delta ({right['label']} - {left['label']})"] = (
                safe_round(values[1] - values[0])
                if isinstance(values[0], (int, float)) and isinstance(values[1], (int, float))
                else None
            )
            rows.append(out)
    return rows


def raw_rows(runs: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    rows = []
    for run in runs:
        for key in keys:
            row = run["by_defense"].get(key)
            rows.append(
                {
                    "Attack": run["label"],
                    "Defense": meta_for(key)["display"],
                    "Key": key,
                    "Status": "missing" if row is None else str(row.get("status") or "ok"),
                    "Model space": row.get("model_space") if row else run.get("model_space"),
                    "Baseline CDA %": pct(row_baseline(run, row, "cda")),
                    "Baseline ASR %": pct(row_baseline(run, row, "asr")),
                    "Defended CDA %": pct(defended(row, "cda")),
                    "Defended ASR %": pct(defended(row, "asr")),
                    "ASR reduction pp": reduction_pp(row, row_baseline(run, row, "asr"), defended(row, "asr"), "asr"),
                    "CDA change pp": reduction_pp(row, row_baseline(run, row, "cda"), defended(row, "cda"), "cda"),
                    "Details JSON": json.dumps(row.get("details", {}) if row else {}, ensure_ascii=False, sort_keys=True),
                }
            )
    return rows


def paper_rows(keys: list[str]) -> list[dict[str, Any]]:
    rows = []
    for key in keys:
        meta = meta_for(key)
        rows.append(
            {
                "Defense": meta["display"],
                "Family": meta["family"],
                "Reference paper": meta["paper"],
                "Source URL / DOI": meta["url"],
                "Core idea used for table design": meta["idea"],
                "Experiment metrics mapped into workbook": meta["focus"],
            }
        )
    return rows


def source_rows(runs: list[dict[str, Any]], strength: str, include_missing: bool) -> list[dict[str, Any]]:
    rows = []
    for run in runs:
        summary = run["summary_data"]
        rows.extend(
            [
                {"Item": "Run folder", "Attack": run["label"], "Value": run["folder"]},
                {
                    "Item": "Summary JSON",
                    "Attack": run["label"],
                    "Value": str(run["summary_path"].relative_to(ROOT)) if run["summary_path"] and run["summary_path"].is_relative_to(ROOT) else str(run["summary_path"]),
                },
                {
                    "Item": "Defense summaries source",
                    "Attack": run["label"],
                    "Value": str(run["defense_summary_path"].relative_to(ROOT)) if run["defense_summary_path"] and run["defense_summary_path"].is_relative_to(ROOT) else str(run["defense_summary_path"]),
                },
                {
                    "Item": "Defense summary mode",
                    "Attack": run["label"],
                    "Value": run.get("defense_summary_source"),
                },
                {"Item": "Requested strength", "Attack": run["label"], "Value": run.get("requested_strength")},
                {"Item": "Loaded strength", "Attack": run["label"], "Value": run.get("defense_strength")},
                {"Item": "Dataset / model", "Attack": run["label"], "Value": f"{run['dataset']} / {run['model']}"},
                {"Item": "Attack inferred as", "Attack": run["label"], "Value": run["attack"]},
                {"Item": "Model space", "Attack": run["label"], "Value": run["model_space"]},
                {"Item": "Target label", "Attack": run["label"], "Value": run["target_label"]},
                {"Item": "Poison rate", "Attack": run["label"], "Value": run["poison_rate"]},
                {"Item": "Trigger budget", "Attack": run["label"], "Value": run.get("trigger_budget")},
                {"Item": "Available defenses", "Attack": run["label"], "Value": ", ".join(run["available_defenses"]) or "none"},
                {
                    "Item": "Metric note: ASR",
                    "Attack": run["label"],
                    "Value": summary.get("metric_notes", {}).get("asr", summary.get("asr_evaluation_dataset")),
                },
            ]
        )
    rows.extend(
        [
            {
                "Item": "Strength profile requested",
                "Attack": "Both",
                "Value": ", ".join(f"{run['label']}={run.get('requested_strength')}" for run in runs),
            },
            {"Item": "Include missing defenses", "Attack": "Both", "Value": include_missing},
            {"Item": "Workbook generated at", "Attack": "Both", "Value": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
            {
                "Item": "Missing-defense behavior",
                "Attack": "Both",
                "Value": "A missing defense is kept as a blank row with status=missing instead of raising KeyError.",
            },
        ]
    )
    return rows


def default_output_path(runs: list[dict[str, Any]], output_dir: Path) -> Path:
    parts = []
    for run in runs:
        dataset = slug(str(run["dataset"] or "dataset"))
        model = slug(str(run["model"] or "model"))
        attack = slug(str(run["attack"] or run["label"]))
        target = target_label_slug(run.get("target_label"))
        poison = poison_rate_slug(run.get("poison_rate"))
        budget = trigger_budget_slug(run.get("trigger_budget"), bool(run.get("trigger_budget_is_ratio")))
        strength = strength_slug(run.get("defense_strength") or run.get("requested_strength"))
        target_part = f"_{target}" if target else ""
        budget_part = f"_{budget}" if budget else ""
        parts.append((attack, f"{dataset}_{model}{target_part}_{poison}{budget_part}_{strength}_{attack}"))
    run_part = "_vs_".join(dict.fromkeys(part for _, part in parts))
    return output_dir / f"{run_part}_defense_comparison.xlsx"


def save_workbook_with_fallback(wb: Workbook, output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        if output.exists():
            output.unlink()
        wb.save(output)
        return output
    except PermissionError:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback = output.with_name(f"{output.stem}_{timestamp}{output.suffix}")
        wb.save(fallback)
        return fallback


def set_title(ws, title: str, max_col: int) -> None:
    ws.sheet_view.showGridLines = False
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max_col)
    ws["A1"] = title
    ws["A1"].font = Font(name=FONT_NAME, bold=True, size=18, color=WHITE)
    ws["A1"].fill = TITLE_FILL
    ws["A1"].alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 30


def write_table(
    ws,
    start_row: int,
    start_col: int,
    headers: list[str],
    rows: list[dict[str, Any]],
    name: str | None = None,
    style: str = "TableStyleMedium2",
    header_size: int = 14,
    data_size: int = 14,
    header_height: float | None = None,
    data_height: float | None = None,
) -> tuple[int, int]:
    if not hasattr(ws, "_comparison_header_rows"):
        ws._comparison_header_rows = set()
    ws._comparison_header_rows.add(start_row)
    for idx, header in enumerate(headers, start_col):
        cell = ws.cell(start_row, idx, header)
        cell.fill = HEADER_FILL
        cell.font = Font(name=FONT_NAME, size=header_size, bold=True, color=WHITE)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = Border(top=MED, bottom=MED)
    if header_height is not None:
        ws.row_dimensions[start_row].height = header_height
    for i, row in enumerate(rows, start_row + 1):
        for j, header in enumerate(headers, start_col):
            value = row.get(header)
            cell = ws.cell(i, j, safe_round(value) if isinstance(value, float) else value)
            cell.font = Font(name=FONT_NAME, size=data_size, color=TEXT)
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = Border(bottom=THIN)
            if isinstance(cell.value, (int, float)):
                cell.number_format = "0.000"
        if data_height is not None:
            ws.row_dimensions[i].height = data_height
    end_row = start_row + len(rows)
    end_col = start_col + len(headers) - 1
    if name and rows:
        ref = f"{get_column_letter(start_col)}{start_row}:{get_column_letter(end_col)}{end_row}"
        table = Table(displayName=name, ref=ref)
        table.tableStyleInfo = TableStyleInfo(
            name=style,
            showFirstColumn=False,
            showLastColumn=False,
            showRowStripes=True,
            showColumnStripes=False,
        )
        ws.add_table(table)
    return end_row, end_col


def widths(ws, values: dict[str, int]) -> None:
    for col, width in values.items():
        ws.column_dimensions[col].width = width


def text_units(value: Any) -> int:
    if value is None:
        return 0
    text = str(value)
    if not text:
        return 0
    return max(len(part) for part in text.splitlines())


def auto_size_sheet(
    ws,
    min_widths: dict[str, float] | None = None,
    max_widths: dict[str, float] | None = None,
    default_min: float = 12,
    default_max: float = 48,
    header_rows: set[int] | None = None,
    data_min_height: float = 22,
    header_min_height: float = 36,
) -> None:
    min_widths = min_widths or {}
    max_widths = max_widths or {}
    header_rows = header_rows or set()

    for col_idx in range(1, ws.max_column + 1):
        col = get_column_letter(col_idx)
        longest = 0
        for row_idx in range(1, ws.max_row + 1):
            longest = max(longest, text_units(ws.cell(row_idx, col_idx).value))
        target = longest * 1.18 + 3.5
        target = max(min_widths.get(col, default_min), target)
        target = min(max_widths.get(col, default_max), target)
        ws.column_dimensions[col].width = round(target, 2)

    for row_idx in range(1, ws.max_row + 1):
        max_lines = 1
        for col_idx in range(1, ws.max_column + 1):
            value = ws.cell(row_idx, col_idx).value
            if value is None:
                continue
            width = ws.column_dimensions[get_column_letter(col_idx)].width or default_min
            chars = max(1, text_units(value))
            max_lines = max(max_lines, math.ceil(chars / max(8, width * 0.9)))
        base = header_min_height if row_idx in header_rows else data_min_height
        ws.row_dimensions[row_idx].height = max(ws.row_dimensions[row_idx].height or 0, base + (max_lines - 1) * 15)


def chart_text_properties(size: int = 1000, bold: bool = False) -> RichText:
    latin = DrawingFont(typeface=FONT_NAME)
    props = CharacterProperties(latin=latin, sz=size, b=bold)
    para_props = ParagraphProperties(defRPr=props, algn="ctr")
    return RichText(bodyPr=RichTextProperties(), p=[Paragraph(pPr=para_props)])


def apply_chart_font(chart, title_size: int = 1400, body_size: int = 950) -> None:
    if chart.title and chart.title.tx and chart.title.tx.rich:
        for paragraph in chart.title.tx.rich.p:
            paragraph.pPr = ParagraphProperties(
                defRPr=CharacterProperties(latin=DrawingFont(typeface=FONT_NAME), sz=title_size, b=True),
                algn="ctr",
            )
            for run in paragraph.r:
                run.rPr = CharacterProperties(latin=DrawingFont(typeface=FONT_NAME), sz=title_size, b=True)
    for axis in [getattr(chart, "x_axis", None), getattr(chart, "y_axis", None)]:
        if axis is not None:
            axis.txPr = chart_text_properties(body_size)
    if chart.legend is not None:
        chart.legend.txPr = chart_text_properties(body_size)


def polish(ws, freeze: str | None = "A4") -> None:
    ws.freeze_panes = freeze
    ws.sheet_view.showGridLines = False
    for row in ws.iter_rows():
        for cell in row:
            if cell.value is None:
                continue
            bold = bool(cell.font and cell.font.bold)
            italic = bool(cell.font and cell.font.italic)
            size = cell.font.sz or 12
            fill_rgb = str(cell.fill.fgColor.rgb or "") if cell.fill and cell.fill.fill_type == "solid" else ""
            color = WHITE if fill_rgb.upper().endswith("1F4E79") else TEXT
            cell.font = Font(name=FONT_NAME, size=size, color=color, bold=bold, italic=italic)
            cell.alignment = Alignment(
                horizontal="center",
                vertical="center",
                wrap_text=True,
            )
    ws["A1"].font = Font(name=FONT_NAME, bold=True, size=18, color=WHITE)
    ws["A1"].fill = TITLE_FILL
    for row_idx in getattr(ws, "_comparison_header_rows", set()):
        for cell in ws[row_idx]:
            if cell.value is None:
                continue
            cell.fill = HEADER_FILL
            cell.font = Font(name=FONT_NAME, size=cell.font.sz or 14, bold=True, color=WHITE)
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def numeric(values: list[Any]) -> list[float]:
    return [value for value in values if isinstance(value, (int, float))]


def build_workbook(runs: list[dict[str, Any]], keys: list[str], strength: str, include_missing: bool, output: Path) -> dict[str, Any]:
    left, right = runs
    comp = comparison_rows(runs, keys)
    metrics = metric_rows(runs, keys)
    sources = source_rows(runs, strength, include_missing)

    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    set_title(ws, f"{left['dataset']} / {left['model']} Defense Comparison", 6)

    baseline_headers = [
        "Attack",
        "Run folder",
        "Poison rate %",
        "Trigger budget",
        "Initial ASR %",
        "Initial clean accuracy %",
        "Target label",
    ]
    baseline = [
        {
            "Attack": run["label"],
            "Run folder": run["folder"],
            "Poison rate %": pct(run["poison_rate"]),
            "Trigger budget": run.get("trigger_budget"),
            "Initial ASR %": pct(run["baseline_asr"]),
            "Initial clean accuracy %": pct(run["baseline_cda"]),
            "Target label": run["target_label"],
        }
        for run in runs
    ]
    write_table(
        ws,
        3,
        1,
        baseline_headers,
        baseline,
        "BaselineTable",
        "TableStyleMedium9",
        header_size=14,
        data_size=14,
        header_height=36,
        data_height=37,
    )

    kpis = []
    for run in runs:
        label = run["label"]
        asrs = numeric([row.get(f"{label} defended ASR %") for row in comp])
        cdas = numeric([row.get(f"{label} defended CDA %") for row in comp])
        reductions = numeric([row.get(f"{label} ASR reduction pp") for row in comp])
        best = None
        if asrs:
            valid_rows = [row for row in comp if isinstance(row.get(f"{label} defended ASR %"), (int, float))]
            best = min(valid_rows, key=lambda row: row[f"{label} defended ASR %"])
        kpis.append(
            {
                "Attack": label,
                "Available defenses": len(run["available_defenses"]),
                "Avg defended ASR %": mean(asrs) if asrs else None,
                "Avg defended clean acc %": mean(cdas) if cdas else None,
                "Avg ASR reduction pp": mean(reductions) if reductions else None,
                "Best defense by lowest ASR": best["Defense"] if best else None,
                "Best defended ASR %": best[f"{label} defended ASR %"] if best else None,
            }
        )
    kpi_headers = ["Attack", "Avg defended ASR %", "Avg defended clean acc %", "Avg ASR reduction pp", "Best defense by lowest ASR", "Best defended ASR %"]
    write_table(ws, 7, 1, kpi_headers, kpis, "KpiTable", "TableStyleMedium4", header_size=14, data_size=14, header_height=41)
    ws.row_dimensions[8].height = 18.5
    ws.row_dimensions[9].height = 17

    chart_headers = ["Defense", f"{left['label']} defended ASR %", f"{right['label']} defended ASR %", f"{left['label']} defended clean acc %", f"{right['label']} defended clean acc %"]
    chart_rows = [
        {
            "Defense": row["Defense"],
            f"{left['label']} defended ASR %": row.get(f"{left['label']} defended ASR %"),
            f"{right['label']} defended ASR %": row.get(f"{right['label']} defended ASR %"),
            f"{left['label']} defended clean acc %": row.get(f"{left['label']} defended CDA %"),
            f"{right['label']} defended clean acc %": row.get(f"{right['label']} defended CDA %"),
        }
        for row in comp
    ]
    write_table(ws, 11, 1, chart_headers, chart_rows, "SummaryChartData", "TableStyleMedium2", header_size=14, data_size=14, header_height=40.75, data_height=21)
    if chart_rows:
        bar = BarChart()
        bar.title = "Defended ASR by Defense"
        bar.y_axis.title = "ASR (%)"
        bar.y_axis.scaling.min = 0
        bar.y_axis.scaling.max = 100
        bar.add_data(Reference(ws, min_col=2, max_col=3, min_row=11, max_row=11 + len(chart_rows)), titles_from_data=True)
        bar.set_categories(Reference(ws, min_col=1, min_row=12, max_row=11 + len(chart_rows)))
        bar.height = 7.5
        bar.width = 15
        apply_chart_font(bar)
        ws.add_chart(bar, "A21")

        line = LineChart()
        line.title = "Defended Clean Accuracy"
        line.y_axis.title = "Clean accuracy (%)"
        line.y_axis.scaling.min = 75
        line.y_axis.scaling.max = 90
        line.add_data(Reference(ws, min_col=4, max_col=5, min_row=11, max_row=11 + len(chart_rows)), titles_from_data=True)
        line.set_categories(Reference(ws, min_col=1, min_row=12, max_row=11 + len(chart_rows)))
        line.height = 7.5
        line.width = 15
        apply_chart_font(line)
        ws.add_chart(line, "D22")
    widths(ws, {"A": 28, "B": 42, "C": 24, "D": 24, "E": 30, "F": 18})
    auto_size_sheet(
        ws,
        min_widths={"A": 22, "B": 34, "C": 20, "D": 22, "E": 28, "F": 16},
        max_widths={"A": 32, "B": 46, "C": 32, "D": 34, "E": 36, "F": 20},
        header_rows={3, 7, 11},
        data_min_height=24,
        header_min_height=42,
    )
    ws.row_dimensions[1].height = 30
    ws.row_dimensions[2].height = 18
    ws.row_dimensions[6].height = 18
    ws.row_dimensions[10].height = 18
    polish(ws, None)

    ws2 = wb.create_sheet("Defense_Comparison")
    set_title(ws2, "Defense Side-by-Side Table", 17)
    ws2.merge_cells("C2:H2")
    ws2.merge_cells("I2:N2")
    ws2["C2"] = left["label"]
    ws2["I2"] = right["label"]
    for cell_ref in ["C2", "I2"]:
        cell = ws2[cell_ref]
        cell.fill = HEADER_FILL
        cell.font = Font(name=FONT_NAME, size=18, color=WHITE, bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws2.row_dimensions[2].height = 24
    comp_headers = [
        "Defense",
        "Key",
        f"{left['label']} initial ASR %",
        f"{left['label']} initial CDA %",
        f"{left['label']} defended ASR %",
        f"{left['label']} defended CDA %",
        f"{left['label']} ASR reduction pp",
        f"{left['label']} ASR retention %",
        f"{right['label']} initial ASR %",
        f"{right['label']} initial CDA %",
        f"{right['label']} defended ASR %",
        f"{right['label']} defended CDA %",
        f"{right['label']} ASR reduction pp",
        f"{right['label']} ASR retention %",
        f"{right['label']} - {left['label']} ASR pp",
        f"{right['label']} - {left['label']} CDA pp",
        "Metric focus",
    ]
    compact_comp = [{header: row.get(header) for header in comp_headers} for row in comp]
    last, _ = write_table(ws2, 3, 1, comp_headers, compact_comp, "DefenseComparisonTable", "TableStyleMedium2", header_size=14, data_size=14, header_height=37.75, data_height=37)
    for col_idx in [5, 11, 8, 14, 15]:
        col = get_column_letter(col_idx)
        ws2.conditional_formatting.add(
            f"{col}4:{col}{last}",
            ColorScaleRule(
                start_type="num",
                start_value=0,
                start_color="63BE7B",
                mid_type="num",
                mid_value=50,
                mid_color="FFEB84",
                end_type="num",
                end_value=100,
                end_color="F8696B",
            ),
        )
    widths(
        ws2,
        {
            "A": 22,
            "B": 12,
            "C": 18,
            "D": 18,
            "E": 21,
            "F": 21,
            "G": 20,
            "H": 20,
            "I": 18,
            "J": 18,
            "K": 20,
            "L": 20,
            "M": 20,
            "N": 20,
            "O": 22,
            "P": 22,
            "Q": 44,
        },
    )
    auto_size_sheet(
        ws2,
        min_widths={
            "A": 20,
            "B": 10,
            "C": 16,
            "D": 16,
            "E": 20,
            "F": 20,
            "G": 19,
            "H": 19,
            "I": 16,
            "J": 16,
            "K": 20,
            "L": 20,
            "M": 19,
            "N": 19,
            "O": 20,
            "P": 20,
            "Q": 40,
        },
        max_widths={**{get_column_letter(i): 24 for i in range(1, 17)}, "Q": 50},
        header_rows={2, 3},
        data_min_height=36,
        header_min_height=46,
    )
    ws2.row_dimensions[1].height = 30
    ws2.row_dimensions[2].height = 24
    ws2.row_dimensions[3].height = 52
    for row_idx in range(4, last + 1):
        ws2.row_dimensions[row_idx].height = 42
    polish(ws2, "A4")

    ws3 = wb.create_sheet("Defense_Metrics")
    set_title(ws3, "Defense-Specific Indicators", 6)
    metric_headers = ["Defense", "Metric", left["label"], right["label"], f"Delta ({right['label']} - {left['label']})", "Why this metric matters"]
    write_table(ws3, 3, 1, metric_headers, metrics, "DefenseMetricTable", "TableStyleMedium7", header_size=14, data_size=13, header_height=37.75, data_height=31)
    ws3.row_dimensions[2].height = 14.75
    widths(ws3, {"A": 24, "B": 36, "C": 22, "D": 22, "E": 32, "F": 64})
    auto_size_sheet(
        ws3,
        min_widths={"A": 22, "B": 34, "C": 18, "D": 18, "E": 30, "F": 58},
        max_widths={"A": 28, "B": 42, "C": 24, "D": 24, "E": 36, "F": 72},
        header_rows={3},
        data_min_height=34,
        header_min_height=44,
    )
    ws3.row_dimensions[1].height = 30
    ws3.row_dimensions[2].height = 14.75
    ws3.row_dimensions[3].height = 44
    polish(ws3, "A4")

    ws4 = wb.create_sheet("Source_Notes")
    set_title(ws4, "Source Notes and Definitions", 3)
    write_table(ws4, 3, 1, ["Item", "Attack", "Value"], sources, "SourceNotesTable", "TableStyleMedium3", header_size=16, data_size=14, header_height=21.75, data_height=18.5)
    widths(ws4, {"A": 34, "B": 18, "C": 96})
    auto_size_sheet(
        ws4,
        min_widths={"A": 28, "B": 16, "C": 86},
        max_widths={"A": 40, "B": 22, "C": 110},
        header_rows={3},
        data_min_height=22,
        header_min_height=28,
    )
    ws4.row_dimensions[1].height = 30
    ws4.row_dimensions[2].height = 18
    polish(ws4, "A4")

    output = save_workbook_with_fallback(wb, output)

    check = load_workbook(output, data_only=False)
    required = {"Summary", "Defense_Comparison", "Defense_Metrics", "Source_Notes"}
    missing_sheets = required - set(check.sheetnames)
    if missing_sheets:
        raise RuntimeError(f"Missing sheets after save: {missing_sheets}")
    if check["Defense_Comparison"].max_row - 3 != len(keys):
        raise RuntimeError("Defense_Comparison row count does not match selected defenses.")

    return {
        "output": str(output),
        "sheets": check.sheetnames,
        "defense_rows": len(keys),
        "metric_rows": len(metrics),
        "available_defenses": {run["label"]: run["available_defenses"] for run in runs},
        "defense_summary_source": {run["label"]: run.get("defense_summary_source") for run in runs},
        "defense_strength": {run["label"]: run.get("defense_strength") for run in runs},
        "missing_defenses": {
            run["label"]: [key for key in keys if key not in run["by_defense"]]
            for run in runs
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a defense-comparison Excel workbook from two result directories.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "run_dirs",
        nargs="*",
        help="Two result folders. If omitted, the original ACI FTT CatBack and ADP folders are used.",
    )
    parser.add_argument(
        "--labels",
        nargs=2,
        metavar=("LEFT", "RIGHT"),
        help="Optional display labels for the two runs.",
    )
    parser.add_argument(
        "--strength",
        default="strong",
        choices=["strong", "medium", "weak", "auto"],
        help="Defense strength folder used for both runs; use auto to choose the richest summary.",
    )
    parser.add_argument(
        "--strengths",
        nargs=2,
        metavar=("LEFT", "RIGHT"),
        choices=["strong", "medium", "weak", "auto"],
        help="Optional per-run defense strengths. Overrides --strength when provided.",
    )
    parser.add_argument(
        "--left-strength",
        choices=["strong", "medium", "weak", "auto"],
        help="Defense strength for the left/first result folder. Ignored when --strengths is provided.",
    )
    parser.add_argument(
        "--right-strength",
        choices=["strong", "medium", "weak", "auto"],
        help="Defense strength for the right/second result folder. Ignored when --strengths is provided.",
    )
    parser.add_argument(
        "--defenses",
        help="Comma-separated defense keys to include, for example ss,pruning,nc. Defaults to all known defenses plus extras.",
    )
    parser.add_argument(
        "--only-present",
        action="store_true",
        help="Only include defenses present in at least one defense_results_summary.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output .xlsx path. If a bare filename is provided, it is written under compare/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=COMPARE_DIR,
        help="Output directory used when --output is omitted.",
    )
    return parser


def resolve_output_path(raw_output: Path | None, output_dir: Path, runs: list[dict[str, Any]]) -> Path:
    output_dir = output_dir.resolve()
    if raw_output is None:
        return default_output_path(runs, output_dir).resolve()
    if raw_output.is_absolute():
        return raw_output
    if raw_output.parent == Path("."):
        return (output_dir / raw_output.name).resolve()
    return (ROOT / raw_output).resolve()


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    raw_dirs = args.run_dirs or DEFAULT_RUN_DIRS
    if len(raw_dirs) != 2:
        parser.error("Please provide exactly two result folders, or omit both to use the built-in defaults.")

    run_dirs = [resolve_run_dir(raw) for raw in raw_dirs]
    labels = args.labels or [None, None]
    strengths = args.strengths or [args.left_strength or args.strength, args.right_strength or args.strength]
    runs = [load_run(path, strength, label) for path, strength, label in zip(run_dirs, strengths, labels)]
    keys = defense_keys(
        runs,
        include_missing=not args.only_present,
        selected=[item.strip() for item in args.defenses.split(",") if item.strip()] if args.defenses else None,
    )
    output = resolve_output_path(args.output, args.output_dir, runs)
    result = build_workbook(runs, keys, ", ".join(strengths), not args.only_present, output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
