from __future__ import annotations

# Experimental automation for the paper's dataset/model/poisoning/defense grid.
# The ADP Method itself is implemented under adp/; this tool only schedules runs,
# resumes artifacts, invokes defenses, and assembles reports.
import argparse
import hashlib
import itertools
import json
import math
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ATTACK_SCRIPT = PROJECT_ROOT / "adp" / "run_aci_ftt.py"
DEFENSE_SCRIPT = PROJECT_ROOT / "defenses" / "run_defense_by_strength.py"
REPORT_SCRIPT = PROJECT_ROOT / "tools" / "build_defense_folder_report.py"
DEFAULT_REPORT_OUTPUT_DIR = PROJECT_ROOT / "compare"
DEFAULT_LOG_DIR = PROJECT_ROOT / "logs"
EXPECTED_DEFENSES = ("ss", "pruning", "nc", "beatrix", "strip", "anp", "rnp", "abs")
ADP_ABLATION_VARIANTS = (
    "full",
    "no_stage0",
    "no_adp_constraint",
    "no_state_diagnosis",
)
ADP_ATTACK_NAMES = {
    "full": "adp",
    "no_stage0": "adp_no_stage0",
    "no_adp_constraint": "adp_no_adp_constraint",
    "no_state_diagnosis": "adp_no_state_diagnosis",
}

# Edit these four arrays if you prefer running the script without CLI arrays.
DEFAULT_DATASETS = ["aci", "bm"]
DEFAULT_MODELS = ["ftt"]
DEFAULT_POISON_RATES = [0.01]
DEFAULT_TRIGGER_BUDGETS = [0.1, 0.2]
DEFAULT_NUM_CANDIDATES = 128
DEFAULT_TOP_K = 8

# Per-dataset training epochs. CLI --epoch-overrides has priority over this map.
DEFAULT_DATASET_EPOCHS: dict[str, tuple[int | None, int | None]] = {
    "aci": (80, 80),
    "bm": (80, 80),
    "covtype": (80, 80),
    "credit_card": (20, 20),
    "poker": (20, 20),
}

# Per-dataset labels/top-k/batch sizes. CLI overrides have priority over these maps.
DEFAULT_DATASET_TARGET_LABELS: dict[str, list[int]] = {
    "aci": [1],
    "bm": [1],
    "covtype": [1],
    "credit_card": [1],
    "poker": [1],
}
DEFAULT_DATASET_TOP_KS: dict[str, int] = {
    "aci": DEFAULT_TOP_K,
    "bm": DEFAULT_TOP_K,
    "covtype": DEFAULT_TOP_K,
    "credit_card": DEFAULT_TOP_K,
    "poker": DEFAULT_TOP_K,
}
DEFAULT_DATASET_TRAIN_BATCH_SIZES: dict[str, int] = {
    "aci": 128,
    "bm": 128,
    "covtype": 128,
    "credit_card": 128,
    "poker": 128,
}
DEFAULT_DATASET_MODEL_TRAIN_BATCH_SIZES: dict[str, int] = {}
DEFAULT_DATASET_REFERENCE_BATCH_SIZES: dict[str, int] = {
    "aci": 128,
    "bm": 128,
    "covtype": 128,
    "credit_card": 128,
    "poker": 128,
}
DEFAULT_DATASET_DEFENSE_BATCH_SIZES: dict[str, int] = {
    "aci": 128,
    "bm": 128,
    "covtype": 128,
    "credit_card": 128,
    "poker": 128,
}

# Shared ADP attack settings copied from the command in the request. Dataset,
# model, poison rate, trigger budget, epochs, output dir, and target label are
# controlled by this batch script.
ATTACK_BASE_ARGS = [
    "--outer_steps",
    "150",
    "--inner_steps",
    "10",
    "--beta_bd",
    "2.0",
    "--temperature",
    "1.5",
    "--mu_atk",
    "0.7",
    "--beta_act",
    # ADPConfig interprets this as upper-tail mass, so 0.01 means Q_0.99.
    # The paper's implementation details state Q_0.95 (equivalent to 0.05 here).
    "0.01",
    "--no_preserve_attack_in_adp_repair",
]
# The pipeline currently leaves difficulty_weight_mode at its smooth softplus
# default. Exact Eq. (7) weighting requires --difficulty_weight_mode
# paper_log_odds_ratio in extra attack arguments.

DATASET_ALIASES = {
    "adult": "aci",
    "bank": "bm",
    "bank_marketing": "bm",
    "credit-card": "credit_card",
    "creditcard": "credit_card",
    "cover_type": "covtype",
    "covertype": "covtype",
}
DATASET_CHOICES = {"aci", "bm", "covtype", "credit_card", "poker"}
DATASET_NUM_CLASSES = {
    "aci": 2,
    "bm": 2,
    "covtype": 7,
    "credit_card": 2,
    "poker": 10,
}
MODEL_ALIASES = {"fttransformer": "ftt", "ft-transformer": "ftt"}
MODEL_CHOICES = {"ftt", "tabnet", "saint"}
STRENGTH_CHOICES = {"weak", "medium", "strong"}

CONTROLLED_ATTACK_OPTIONS = {
    "--dataset",
    "--dataset_name",
    "--model",
    "--model_name",
    "--target_label",
    "--target-label",
    "--ablation_variant",
    "--ablation-variant",
    "--poison_rate",
    "--poison_rate_base",
    "--poison-rate-base",
    "--trigger_budget",
    "--trigger_budget_ratio",
    "--min_trigger_features",
    "--min-trigger-features",
    "--min_trigger_features_follow_budget",
    "--min-trigger-features-follow-budget",
    "--num_candidates",
    "--num-candidates",
    "--top_k",
    "--top-k",
    "--train_batch_size",
    "--train-batch-size",
    "--model_train_batch_size",
    "--model-train-batch-size",
    "--reference_batch_size",
    "--reference-batch-size",
    "--clean_epochs",
    "--final_epochs",
    "--output_dir",
    "--output_root",
    "--resume_trigger_path",
    "--resume-trigger-path",
    "--experiment_tag",
    "--experiment-tag",
    "--min_clean_source_per_class",
    "--min-clean-source-per-class",
    "--min_clean_source_fraction",
    "--min-clean-source-fraction",
    "--selection_attack_floor",
    "--selection-attack-floor",
}


class TeeStream:
    def __init__(self, stream: TextIO, log_file: TextIO, lock: threading.RLock) -> None:
        self.stream = stream
        self.log_file = log_file
        self.lock = lock
        self.encoding = getattr(stream, "encoding", "utf-8")

    def write(self, data: str) -> int:
        with self.lock:
            written = self.stream.write(data)
            self.log_file.write(data)
        return written

    def flush(self) -> None:
        with self.lock:
            self.stream.flush()
            self.log_file.flush()

    def isatty(self) -> bool:
        return self.stream.isatty()


@contextmanager
def tee_console_output(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    lock = threading.RLock()
    with log_path.open("w", encoding="utf-8", errors="replace", buffering=1) as log_file:
        sys.stdout = TeeStream(original_stdout, log_file, lock)
        sys.stderr = TeeStream(original_stderr, log_file, lock)
        try:
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout = original_stdout
            sys.stderr = original_stderr


def normalize_dataset(value: str) -> str:
    key = value.strip().lower()
    key = DATASET_ALIASES.get(key, key)
    if key not in DATASET_CHOICES:
        allowed = ", ".join(sorted(DATASET_CHOICES | set(DATASET_ALIASES)))
        raise ValueError(f"Unknown dataset {value!r}. Allowed values: {allowed}")
    return key


def normalize_model(value: str) -> str:
    key = MODEL_ALIASES.get(value.strip().lower(), value.strip().lower())
    if key not in MODEL_CHOICES:
        allowed = ", ".join(sorted(MODEL_CHOICES | set(MODEL_ALIASES)))
        raise ValueError(f"Unknown model {value!r}. Allowed values: {allowed}")
    return key


def normalize_strength(value: str) -> str:
    key = value.strip().lower()
    aliases = {"s": "strong", "m": "medium", "w": "weak"}
    key = aliases.get(key, key)
    if key not in STRENGTH_CHOICES:
        raise ValueError(f"Unknown defense strength {value!r}. Use weak, medium, or strong.")
    return key


def parse_optional_int(value: str) -> int | None:
    text = value.strip().lower()
    if text in {"none", "null", "-"}:
        return None
    parsed = int(text)
    if parsed <= 0:
        raise ValueError(f"Epoch value must be positive or none. Got: {value!r}")
    return parsed


def parse_epoch_overrides(values: list[str]) -> dict[str, tuple[int | None, int | None]]:
    overrides = dict(DEFAULT_DATASET_EPOCHS)
    for item in values:
        if "=" not in item:
            raise ValueError(f"Bad epoch override {item!r}. Expected dataset=clean,final, for example aci=80,80.")
        dataset_raw, epochs_raw = item.split("=", 1)
        parts = [part.strip() for part in epochs_raw.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Bad epoch override {item!r}. Expected exactly two values: clean,final.")
        dataset = normalize_dataset(dataset_raw)
        overrides[dataset] = (parse_optional_int(parts[0]), parse_optional_int(parts[1]))
    return overrides


def parse_int_list(value: str, option_name: str, allow_zero: bool = True) -> list[int]:
    labels: list[int] = []
    for part in value.replace("..", "-").split(","):
        item = part.strip()
        if not item:
            continue
        if "-" in item:
            start_raw, end_raw = item.split("-", 1)
            start = int(start_raw.strip())
            end = int(end_raw.strip())
            if end < start:
                raise ValueError(f"Bad {option_name} range {item!r}: end must be >= start.")
            labels.extend(range(start, end + 1))
        else:
            labels.append(int(item))

    if not labels:
        raise ValueError(f"{option_name} must include at least one integer.")
    min_allowed = 0 if allow_zero else 1
    bad = [item for item in labels if item < min_allowed]
    if bad:
        condition = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{option_name} values must be {condition}. Bad values: {bad}")
    return list(dict.fromkeys(labels))


def parse_global_int_list(values: list[str] | None, option_name: str, allow_zero: bool = True) -> list[int] | None:
    if not values:
        return None
    parsed: list[int] = []
    for value in values:
        parsed.extend(parse_int_list(value, option_name, allow_zero=allow_zero))
    return list(dict.fromkeys(parsed))


def parse_dataset_label_overrides(values: list[str]) -> dict[str, list[int]]:
    overrides = {key: list(labels) for key, labels in DEFAULT_DATASET_TARGET_LABELS.items()}
    for item in values:
        if "=" not in item:
            raise ValueError(
                f"Bad target-label override {item!r}. Expected dataset=labels, for example aci=0,1 or covtype=0-7."
            )
        dataset_raw, labels_raw = item.split("=", 1)
        dataset = normalize_dataset(dataset_raw)
        overrides[dataset] = parse_int_list(labels_raw, "target-label", allow_zero=True)
    return overrides


def parse_dataset_int_overrides(
    values: list[str],
    defaults: dict[str, int],
    option_name: str,
    allow_zero: bool = False,
) -> dict[str, int]:
    overrides = dict(defaults)
    for item in values:
        if "=" not in item:
            raise ValueError(f"Bad {option_name} override {item!r}. Expected dataset=value, for example aci=1.")
        dataset_raw, value_raw = item.split("=", 1)
        dataset = normalize_dataset(dataset_raw)
        value = int(value_raw.strip())
        if value < 0 or (value == 0 and not allow_zero):
            condition = "non-negative" if allow_zero else "positive"
            raise ValueError(f"{option_name} for {dataset} must be {condition}. Got: {value}")
        overrides[dataset] = value
    return overrides


def parse_candidate_pool_top_k_pairs(values: list[str]) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for item in values:
        normalized = item.strip().lower().replace("x", ":").replace(",", ":")
        parts = [part.strip() for part in normalized.split(":") if part.strip()]
        if len(parts) != 2:
            raise ValueError(
                f"Bad candidate-pool/top-k pair {item!r}. Use M:K, for example 128:8."
            )
        num_candidates, top_k = (int(part) for part in parts)
        if num_candidates <= 0 or top_k <= 0:
            raise ValueError(f"Candidate pool size and top-k must be positive. Got: {item!r}")
        if top_k > num_candidates:
            raise ValueError(f"Top-k must be <= candidate pool size. Got: {item!r}")
        pairs.append((num_candidates, top_k))
    return list(dict.fromkeys(pairs))


def resolve_project_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def paths_equal(left: Path | None, right: Path | None) -> bool:
    if left is None or right is None:
        return False
    try:
        return left.resolve() == right.resolve()
    except OSError:
        return left.absolute() == right.absolute()


def percent_label(rate: float) -> str:
    percent = float(rate) * 100.0
    return f"{percent:.6f}".rstrip("0").rstrip(".") + "%"


def poison_label(rate: float) -> str:
    return f"pr{percent_label(rate)}"


def target_label_label(target_label: int) -> str:
    return f"tl{target_label}"


def trigger_budget_label(trigger_budget: float) -> str:
    value = float(trigger_budget)
    if value < 1.0:
        return f"tb{percent_label(value)}"
    return f"tb{math.ceil(value)}feat"


def attack_name(ablation_variant: str) -> str:
    return ADP_ATTACK_NAMES[ablation_variant]


def experiment_tag_suffix(experiment_tag: str | None) -> str:
    return "" if not experiment_tag else f"_{report_slug(experiment_tag)}"


def report_slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9._-]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("._-")
    return value or "run"


def log_slug(value: str, max_length: int = 160) -> str:
    raw = value.strip().lower()
    slug = re.sub(r"[^a-z0-9._%+-]+", "-", raw)
    slug = re.sub(r"-+", "-", slug).strip("._-")
    slug = slug or "run"
    if len(slug) <= max_length:
        return slug
    digest = hashlib.sha1(slug.encode("utf-8")).hexdigest()[:10]
    return f"{slug[: max_length - 11].rstrip('._-')}-{digest}"


def log_number(value: Any) -> str:
    try:
        text = f"{float(value):g}"
    except (TypeError, ValueError):
        text = str(value)
    return text.replace(".", "p")


def compact_log_values(values: list[Any] | None, default: str = "default") -> str:
    if not values:
        return default
    return "-".join(str(item) for item in values)


def build_log_content_label(args: argparse.Namespace, extra_attack_args: list[str]) -> str:
    parts = [
        "adp-batch",
        f"variant-{args.ablation_variant}",
        f"ds-{compact_log_values(args.datasets)}",
        f"model-{compact_log_values(args.models)}",
        f"pr-{compact_log_values([log_number(rate) for rate in args.poison_rates])}",
        f"tb-{compact_log_values([log_number(budget) for budget in args.trigger_budgets])}",
    ]
    if args.target_label is not None:
        parts.append(f"tl-{args.target_label}")
    elif args.target_labels:
        parts.append(f"tl-{compact_log_values(args.target_labels)}")
    elif args.target_label_overrides:
        parts.append(f"tl-{compact_log_values(args.target_label_overrides)}")
    if args.top_k is not None:
        parts.append(f"topk-{args.top_k}")
    elif args.top_k_overrides:
        parts.append(f"topk-{compact_log_values(args.top_k_overrides)}")
    if args.candidate_pool_top_k_pairs:
        parts.append(f"pairs-{compact_log_values(args.candidate_pool_top_k_pairs)}")
    else:
        parts.append(f"pool-{args.num_candidates}")
    if args.min_trigger_features_follow_budget:
        parts.append("minfeat-follow-budget")
    if args.epoch_overrides:
        parts.append(f"epochs-{compact_log_values(args.epoch_overrides)}")
    if args.fixed_trigger_path:
        digest = hashlib.sha1(str(args.fixed_trigger_path).encode("utf-8")).hexdigest()[:8]
        parts.append(f"fixedtrig-{digest}")
    if args.defense_strengths:
        parts.append(f"def-{compact_log_values(args.defense_strengths)}")
    if extra_attack_args:
        digest = hashlib.sha1(" ".join(extra_attack_args).encode("utf-8")).hexdigest()[:8]
        parts.append(f"extra-{digest}")
    if not args.log_name_extra:
        return log_slug("_".join(parts))

    extra = log_slug(str(args.log_name_extra), max_length=40)
    base = log_slug("_".join(parts), max_length=max(80, 160 - len(extra) - 1))
    return f"{base}-{extra}"


def unique_log_path(path: Path) -> Path:
    candidate = path
    suffix = 2
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}_run{suffix:02d}{path.suffix}")
        suffix += 1
    return candidate


def resolve_log_path(args: argparse.Namespace, extra_attack_args: list[str]) -> Path:
    if args.log_file:
        return unique_log_path(resolve_project_path(args.log_file))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = resolve_project_path(args.log_dir)
    filename = f"{timestamp}_{build_log_content_label(args, extra_attack_args)}.log"
    return unique_log_path(log_dir / filename)


def expected_report_path(
    report_dir: Path,
    dataset: str,
    model: str,
    ablation_variant: str,
    target_label: int,
    poison_rate: float,
    trigger_budget: float,
    strength: str,
    experiment_tag: str | None = None,
) -> Path:
    filename = (
        f"{report_slug(dataset)}_{report_slug(model)}_"
        f"{report_slug(attack_name(ablation_variant))}_"
        f"{target_label_label(target_label)}_{percent_label(poison_rate)}_"
        f"{trigger_budget_label(trigger_budget)}{experiment_tag_suffix(experiment_tag)}_"
        f"{report_slug(strength)}_defense_report.xlsx"
    )
    return report_dir / filename


def expected_report_paths(
    report_dir: Path,
    dataset: str,
    model: str,
    ablation_variant: str,
    target_label: int,
    poison_rate: float,
    trigger_budget: float,
    strengths: list[str],
    experiment_tag: str | None = None,
) -> list[Path]:
    return [
        expected_report_path(
            report_dir,
            dataset,
            model,
            ablation_variant,
            target_label,
            poison_rate,
            trigger_budget,
            strength,
            experiment_tag,
        )
        for strength in strengths
    ]


def unique_run_dir(
    output_root: Path,
    dataset: str,
    model: str,
    ablation_variant: str,
    target_label: int,
    poison_rate: float,
    trigger_budget: float,
    experiment_tag: str | None = None,
) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = (
        f"{timestamp}_{dataset}_{model}_{attack_name(ablation_variant)}-"
        f"{target_label_label(target_label)}-"
        f"{poison_label(poison_rate)}-{trigger_budget_label(trigger_budget)}"
        f"{experiment_tag_suffix(experiment_tag).replace('_', '-')}"
    )
    candidate = output_root / name
    suffix = 2
    while candidate.exists():
        candidate = output_root / f"{name}_run{suffix:02d}"
        suffix += 1
    return candidate


def command_text(command: list[str]) -> str:
    return subprocess.list2cmdline([str(part) for part in command])


def run_command(label: str, command: list[str], dry_run: bool) -> int:
    print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {label}")
    print(command_text(command), flush=True)
    if dry_run:
        return 0
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    process = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    if process.stdout is not None:
        for line in process.stdout:
            print(line, end="", flush=True)
    return int(process.wait())


def find_attack_summary(run_dir: Path) -> Path | None:
    metrics_dir = run_dir / "metrics"
    candidates = list(metrics_dir.glob("*summary.json")) if metrics_dir.exists() else []
    candidates.extend(run_dir.glob("*summary.json"))
    for path in sorted(dict.fromkeys(candidates)):
        if "defenses" in path.parts or path.name in {"defense_summary.json", "defense_results_summary.json"}:
            continue
        return path
    return None


def resolve_recorded_artifact_path(value: Any, run_dir: Path) -> Path | None:
    if value is None:
        return None
    path = Path(str(value))
    candidates = [path] if path.is_absolute() else [run_dir / path, PROJECT_ROOT / path, path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0] if candidates else None


def attack_summary_complete(summary_path: Path, run_dir: Path) -> bool:
    if not summary_path.exists() or summary_path.parent.name != "metrics":
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return False

    for key in ["trigger_path", "poisoned_payload_path", "final_model_path"]:
        artifact = resolve_recorded_artifact_path(summary.get(key), run_dir)
        if artifact is None or not artifact.exists():
            return False

    for key in ["cda", "asr", "epsilon_act", "d_act", "d_act_norm"]:
        if not isinstance(summary.get(key), (int, float)):
            return False

    for key in [
        "final_triggered_source_predictions_path",
        "final_triggered_source_confusion_matrix_path",
        "final_triggered_source_original_label_confusion_matrix_path",
    ]:
        artifact = resolve_recorded_artifact_path(summary.get(key), run_dir)
        if artifact is None or not artifact.exists():
            return False
    return True


def find_complete_attack_summary(run_dir: Path) -> Path | None:
    summary_path = find_attack_summary(run_dir)
    if summary_path is None:
        return None
    return summary_path if attack_summary_complete(summary_path, run_dir) else None


def attack_summary_config_matches(
    summary_path: Path,
    run_dir: Path,
    ablation_variant: str,
    num_candidates: int,
    top_k: int,
    min_trigger_features_follow_budget: bool,
    experiment_tag: str | None,
    poison_rate_base: str,
    min_clean_source_per_class: int,
    min_clean_source_fraction: float,
    fixed_trigger_path: Path | None = None,
) -> bool:
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    summary_poison_base = str(summary.get("poison_rate_base", "total")).lower()
    summary_variant = str(
        summary.get("adp_variant")
        or (summary.get("run_args") or {}).get("ablation_variant")
        or "full"
    )
    summary_min_per_class = int(summary.get("min_clean_source_per_class", 1))
    summary_min_fraction = float(summary.get("min_clean_source_fraction", 0.1))
    summary_args = summary.get("run_args") or {}
    summary_num_candidates = int(
        summary.get("candidate_pool_size") or summary_args.get("num_candidates") or 32
    )
    summary_top_k = int(summary.get("top_k") or summary_args.get("top_k") or 4)
    summary_follow_budget = bool(
        summary_args.get("min_trigger_features_follow_budget", False)
    )
    summary_experiment_tag = summary.get("experiment_tag") or summary_args.get("experiment_tag")
    base_matches = (
        summary_variant == ablation_variant
        and summary_num_candidates == int(num_candidates)
        and summary_top_k == int(top_k)
        and summary_follow_budget == bool(min_trigger_features_follow_budget)
        and summary_experiment_tag == experiment_tag
        and summary_poison_base == poison_rate_base.lower()
        and summary_min_per_class == int(min_clean_source_per_class)
        and abs(summary_min_fraction - float(min_clean_source_fraction)) <= 1e-12
    )
    if not base_matches:
        return False
    if fixed_trigger_path is None:
        return True

    if not bool(summary.get("trigger_optimization_skipped")):
        return False
    resumed_path = resolve_recorded_artifact_path(summary.get("resumed_from_trigger_path"), run_dir)
    return paths_equal(resumed_path, fixed_trigger_path)


def find_compatible_complete_attack_summary(
    run_dir: Path,
    ablation_variant: str,
    num_candidates: int,
    top_k: int,
    min_trigger_features_follow_budget: bool,
    experiment_tag: str | None,
    poison_rate_base: str,
    min_clean_source_per_class: int,
    min_clean_source_fraction: float,
    fixed_trigger_path: Path | None = None,
) -> Path | None:
    summary_path = find_complete_attack_summary(run_dir)
    if summary_path is None:
        return None
    if not attack_summary_config_matches(
        summary_path,
        run_dir,
        ablation_variant,
        num_candidates,
        top_k,
        min_trigger_features_follow_budget,
        experiment_tag,
        poison_rate_base,
        min_clean_source_per_class,
        min_clean_source_fraction,
        fixed_trigger_path,
    ):
        return None
    return summary_path


def defense_summary_successful(summary_path: Path) -> bool:
    if not summary_path.exists():
        return False
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return str(data.get("status") or "ok").lower() not in {"failed", "error"}


def missing_defenses(run_dir: Path, strength: str) -> list[str]:
    strength_dir = run_dir / "defenses" / strength
    missing = []
    for defense_name in EXPECTED_DEFENSES:
        summary_path = strength_dir / f"defense_{defense_name}" / "defense_summary.json"
        if not defense_summary_successful(summary_path):
            missing.append(defense_name)
    return missing


def defenses_complete(run_dir: Path, strength: str) -> bool:
    return not missing_defenses(run_dir, strength)


def all_strength_defenses_complete(run_dir: Path, strengths: list[str]) -> bool:
    return all(defenses_complete(run_dir, strength) for strength in strengths)


def find_existing_run_dir(
    output_root: Path,
    dataset: str,
    model: str,
    ablation_variant: str,
    num_candidates: int,
    top_k: int,
    min_trigger_features_follow_budget: bool,
    experiment_tag: str | None,
    target_label: int,
    poison_rate: float,
    trigger_budget: float,
    strengths: list[str],
    poison_rate_base: str,
    min_clean_source_per_class: int,
    min_clean_source_fraction: float,
    fixed_trigger_path: Path | None = None,
) -> Path | None:
    suffix = (
        f"_{dataset}_{model}_{attack_name(ablation_variant)}-"
        f"{target_label_label(target_label)}-{poison_label(poison_rate)}-"
        f"{trigger_budget_label(trigger_budget)}"
        f"{experiment_tag_suffix(experiment_tag).replace('_', '-')}"
    )
    candidates = [
        path
        for path in output_root.glob(f"*{suffix}*")
        if path.is_dir()
        and find_compatible_complete_attack_summary(
            path,
            ablation_variant,
            num_candidates,
            top_k,
            min_trigger_features_follow_budget,
            experiment_tag,
            poison_rate_base,
            min_clean_source_per_class,
            min_clean_source_fraction,
            fixed_trigger_path,
        )
        is not None
    ]
    if not candidates:
        return None

    def score(path: Path) -> tuple[int, float]:
        completed = 0
        for strength in strengths:
            completed += len(EXPECTED_DEFENSES) - len(missing_defenses(path, strength))
        return completed, path.stat().st_mtime

    return max(candidates, key=score)


def find_trigger_artifact(run_dir: Path) -> Path | None:
    candidates: list[Path] = []
    trigger_dir = run_dir / "triggers"
    if trigger_dir.exists():
        candidates.extend(path for path in trigger_dir.glob("*trigger*.pt") if path.is_file())
    candidates.extend(path for path in run_dir.glob("*trigger*.pt") if path.is_file())
    if not candidates:
        return None
    return max(dict.fromkeys(candidates), key=lambda path: path.stat().st_mtime)


def find_trigger_resume_run_dir(
    output_root: Path,
    dataset: str,
    model: str,
    ablation_variant: str,
    num_candidates: int,
    top_k: int,
    min_trigger_features_follow_budget: bool,
    experiment_tag: str | None,
    target_label: int,
    poison_rate: float,
    trigger_budget: float,
    poison_rate_base: str,
    min_clean_source_per_class: int,
    min_clean_source_fraction: float,
) -> Path | None:
    suffix = (
        f"_{dataset}_{model}_{attack_name(ablation_variant)}-"
        f"{target_label_label(target_label)}-{poison_label(poison_rate)}-"
        f"{trigger_budget_label(trigger_budget)}"
        f"{experiment_tag_suffix(experiment_tag).replace('_', '-')}"
    )
    candidates = [
        path
        for path in output_root.glob(f"*{suffix}*")
        if path.is_dir()
        and find_trigger_artifact(path) is not None
        and find_compatible_complete_attack_summary(
            path,
            ablation_variant,
            num_candidates,
            top_k,
            min_trigger_features_follow_budget,
            experiment_tag,
            poison_rate_base,
            min_clean_source_per_class,
            min_clean_source_fraction,
        )
        is None
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def has_defense_outputs(run_dir: Path, strength: str) -> bool:
    strength_dir = run_dir / "defenses" / strength
    if not strength_dir.exists():
        return False
    if (strength_dir / "defense_results_summary.json").exists():
        return True
    return any(strength_dir.glob("defense_*/defense_summary.json"))


def validate_rates(poison_rates: list[float], trigger_budgets: list[float]) -> None:
    for rate in poison_rates:
        if not (0.0 < rate <= 1.0):
            raise ValueError(f"Poison rate must be in (0, 1]. Got: {rate}")
    for budget in trigger_budgets:
        if budget <= 0:
            raise ValueError(f"Trigger budget must be positive. Got: {budget}")


def validate_extra_attack_args(extra_attack_args: list[str]) -> None:
    blocked = []
    for item in extra_attack_args:
        option = item.split("=", 1)[0]
        if option in CONTROLLED_ATTACK_OPTIONS:
            blocked.append(option)
    if blocked:
        names = ", ".join(sorted(set(blocked)))
        raise ValueError(f"Use this batch script's own options for controlled attack fields, not extra args: {names}")


def resolve_selection_attack_floor(
    ablation_variant: str,
    requested_floor: float | None,
) -> float | None:
    if requested_floor is not None:
        return float(requested_floor)
    return 0.0


def build_attack_command(
    python_executable: str,
    dataset: str,
    model: str,
    ablation_variant: str,
    poison_rate: float,
    trigger_budget: float,
    run_dir: Path,
    clean_epochs: int | None,
    final_epochs: int | None,
    target_label: int,
    num_candidates: int,
    top_k: int,
    min_trigger_features_follow_budget: bool,
    experiment_tag: str | None,
    train_batch_size: int,
    model_train_batch_size: int | None,
    reference_batch_size: int,
    poison_rate_base: str,
    min_clean_source_per_class: int,
    min_clean_source_fraction: float,
    selection_attack_floor: float | None,
    extra_attack_args: list[str],
    resume_trigger_path: Path | None = None,
) -> list[str]:
    command = [
        python_executable,
        str(ATTACK_SCRIPT),
        "--dataset",
        dataset,
        "--model",
        model,
        "--ablation_variant",
        ablation_variant,
        "--target_label",
        str(target_label),
        "--num_candidates",
        str(num_candidates),
        "--top_k",
        str(top_k),
        "--train_batch_size",
        str(train_batch_size),
        "--reference_batch_size",
        str(reference_batch_size),
        "--poison_rate",
        str(poison_rate),
        "--poison_rate_base",
        poison_rate_base,
        "--trigger_budget",
        str(trigger_budget),
        "--output_dir",
        str(run_dir),
        "--min_clean_source_per_class",
        str(min_clean_source_per_class),
        "--min_clean_source_fraction",
        str(min_clean_source_fraction),
    ]
    if min_trigger_features_follow_budget:
        command.append("--min_trigger_features_follow_budget")
    if experiment_tag:
        command.extend(["--experiment_tag", experiment_tag])
    if model_train_batch_size is not None and int(model_train_batch_size) != int(train_batch_size):
        command.extend(["--model_train_batch_size", str(model_train_batch_size)])
    if clean_epochs is not None:
        command.extend(["--clean_epochs", str(clean_epochs)])
    if final_epochs is not None:
        command.extend(["--final_epochs", str(final_epochs)])
    if selection_attack_floor is not None:
        command.extend(["--selection_attack_floor", str(selection_attack_floor)])
    if resume_trigger_path is not None:
        command.extend(["--resume_trigger_path", str(resume_trigger_path)])
    command.extend(ATTACK_BASE_ARGS)
    command.extend(extra_attack_args)
    return command


def build_defense_command(
    python_executable: str,
    run_dir: Path,
    strength: str,
    defense_batch_size: int | None,
    defense_num_workers: int | None,
    defense_extra_args: list[str],
    skip_existing: bool,
) -> list[str]:
    command = [python_executable, str(DEFENSE_SCRIPT), str(run_dir), strength]
    if defense_batch_size is not None:
        command.extend(["--batch_size", str(defense_batch_size)])
    if defense_num_workers is not None:
        command.extend(["--num_workers", str(defense_num_workers)])
    if skip_existing:
        command.append("--skip_existing")
    command.extend(defense_extra_args)
    return command


def build_report_command(
    python_executable: str,
    run_dir: Path,
    strength: str,
    output_dir: Path | None,
) -> list[str]:
    command = [python_executable, str(REPORT_SCRIPT), str(run_dir), "--strength", strength]
    if output_dir is not None:
        command.extend(["--output-dir", str(output_dir)])
    return command


def resolve_epochs(
    dataset: str,
    epoch_overrides: dict[str, tuple[int | None, int | None]],
    global_clean_epochs: int | None,
    global_final_epochs: int | None,
) -> tuple[int | None, int | None]:
    clean_epochs, final_epochs = epoch_overrides.get(dataset, (None, None))
    if global_clean_epochs is not None:
        clean_epochs = global_clean_epochs
    if global_final_epochs is not None:
        final_epochs = global_final_epochs
    return clean_epochs, final_epochs


def resolve_dataset_int_setting(
    dataset: str,
    overrides: dict[str, int],
    global_value: int | None,
    default_value: int,
) -> int:
    if global_value is not None:
        return global_value
    return overrides.get(dataset, default_value)


def resolve_target_labels(
    dataset: str,
    overrides: dict[str, list[int]],
    global_values: list[int] | None,
) -> list[int]:
    labels = global_values if global_values is not None else overrides.get(dataset, [1])
    num_classes = DATASET_NUM_CLASSES.get(dataset)
    if num_classes is not None:
        invalid = [label for label in labels if label >= num_classes]
        if invalid:
            raise ValueError(
                f"Dataset {dataset} has {num_classes} classes, so target labels must be "
                f"0-{num_classes - 1}. Invalid labels: {invalid}"
            )
    return labels


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def format_timestamp(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S")


def format_duration(seconds: float) -> str:
    total_seconds = max(0, int(round(seconds)))
    days, remainder = divmod(total_seconds, 24 * 60 * 60)
    hours, remainder = divmod(remainder, 60 * 60)
    minutes, seconds_part = divmod(remainder, 60)
    parts = []
    if days:
        parts.append(f"{days}d")
    parts.append(f"{hours:02d}:{minutes:02d}:{seconds_part:02d}")
    return " ".join(parts)


def write_time_report(
    run_dir: Path,
    record: dict[str, Any],
    started_at: datetime,
    finished_at: datetime,
    elapsed_seconds: float,
    dry_run: bool,
) -> None:
    record["started_at"] = format_timestamp(started_at)
    record["finished_at"] = format_timestamp(finished_at)
    record["total_seconds"] = round(elapsed_seconds, 3)
    record["total_time"] = format_duration(elapsed_seconds)
    if dry_run:
        return

    time_dir = run_dir / "time"
    time_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"start_time: {record['started_at']}",
        f"end_time: {record['finished_at']}",
        f"total_time: {record['total_time']}",
        f"total_seconds: {record['total_seconds']}",
        f"status: {record.get('status', 'unknown')}",
        "scope: attack + defense + report",
    ]
    (time_dir / "time.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run ADP attack, selected defenses, and per-folder defense reports over a parameter grid.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS, help="Dataset array, for example aci bm.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Model array, for example ftt tabnet.")
    parser.add_argument(
        "--ablation-variant",
        "--ablation_variant",
        choices=ADP_ABLATION_VARIANTS,
        default="full",
        help=(
            "ADP module variant: full, no_stage0, no_adp_constraint, or "
            "no_state_diagnosis."
        ),
    )
    parser.add_argument(
        "--selection-attack-floor",
        "--selection_attack_floor",
        type=float,
        default=None,
        help=(
            "Minimum Stage-1 attack utility passed to the attack. Defaults to 0, "
            "matching no_stage0 so weak candidate sweeps are recorded instead of censored."
        ),
    )
    parser.add_argument("--poison-rates", nargs="+", type=float, default=DEFAULT_POISON_RATES, help="Poison-rate array, for example 0.01 0.02.")
    parser.add_argument(
        "--trigger-budgets",
        "--feature-budgets",
        nargs="+",
        type=float,
        default=DEFAULT_TRIGGER_BUDGETS,
        help="Feature-budget array. Values below 1 are ratios, for example 0.1 means 10 percent.",
    )
    parser.add_argument(
        "--min-trigger-features-follow-budget",
        "--min_trigger_features_follow_budget",
        action="store_true",
        help=(
            "For every proportional trigger budget, set the minimum modified-feature count to "
            "ceil(feature_count * budget_ratio)."
        ),
    )
    parser.add_argument(
        "--target-labels",
        "--target_labels",
        dest="target_labels",
        nargs="+",
        default=None,
        help="Global target-label list for every dataset. Supports space values or ranges, for example 0 1 or 0-7.",
    )
    parser.add_argument("--target-label", "--target_label", type=int, default=None, help="Shortcut for one global target label.")
    parser.add_argument(
        "--target-label-overrides",
        "--target_label_overrides",
        nargs="*",
        default=[],
        help="Per-dataset target labels, for example aci=0,1 bm=0 covtype=0-7.",
    )
    parser.add_argument(
        "--top-k",
        "--top_k",
        dest="top_k",
        type=int,
        default=None,
        help="Global ADP Stage-0 top_k for every dataset. Omit it to use per-dataset defaults/overrides.",
    )
    parser.add_argument(
        "--num-candidates",
        "--num_candidates",
        type=int,
        default=DEFAULT_NUM_CANDIDATES,
        help="Global ADP Stage-0 candidate pool size when no paired sweep is requested.",
    )
    parser.add_argument(
        "--candidate-pool-top-k-pairs",
        "--candidate_pool_top_k_pairs",
        nargs="*",
        default=[],
        help=(
            "Paired candidate pool size and top-k sweep, for example "
            "128:8 64:4 32:2 16:1. Pairs are run one-to-one, not as a Cartesian product."
        ),
    )
    parser.add_argument(
        "--top-k-overrides",
        "--top_k_overrides",
        nargs="*",
        default=[],
        help="Per-dataset top_k values, for example aci=8 bm=16 covtype=8.",
    )
    parser.add_argument("--train-batch-size", "--train_batch_size", type=int, default=None, help="Global attack training/evaluation batch size.")
    parser.add_argument(
        "--train-batch-size-overrides",
        "--train_batch_size_overrides",
        nargs="*",
        default=[],
        help="Per-dataset ADP optimization train_batch_size, for example aci=128 bm=128 covtype=128.",
    )
    parser.add_argument(
        "--model-train-batch-size",
        "--model_train_batch_size",
        type=int,
        default=None,
        help="Global clean/final model training batch size. Omit it to use --train-batch-size.",
    )
    parser.add_argument(
        "--model-train-batch-size-overrides",
        "--model_train_batch_size_overrides",
        nargs="*",
        default=[],
        help="Per-dataset clean/final model training batch size, for example poker=2048.",
    )
    parser.add_argument("--reference-batch-size", "--reference_batch_size", type=int, default=None, help="Global ADP reference/stage batch size.")
    parser.add_argument(
        "--reference-batch-size-overrides",
        "--reference_batch_size_overrides",
        nargs="*",
        default=[],
        help="Per-dataset reference_batch_size, for example aci=128 bm=128 covtype=128.",
    )
    parser.add_argument("--defense-batch-size", "--defense_batch_size", type=int, default=None, help="Global defense batch size passed to run_defense_by_strength.")
    parser.add_argument(
        "--defense-batch-size-overrides",
        "--defense_batch_size_overrides",
        nargs="*",
        default=[],
        help="Per-dataset defense batch size, for example aci=128 bm=128 covtype=128.",
    )
    parser.add_argument(
        "--defense-num-workers",
        "--defense_num_workers",
        type=int,
        default=None,
        help="num_workers passed to run_defense_by_strength/apply_defense while loading defense datasets.",
    )
    parser.add_argument(
        "--defense-extra-args",
        default="",
        help=(
            "Quoted extra arguments appended to run_defense_by_strength, for example "
            "\"--nc_large_steps 120 --strip_large_n_perturbations 32\"."
        ),
    )
    parser.add_argument("--python", default=sys.executable, help="Python executable used for attack, defense, and report subprocesses.")
    parser.add_argument("--clean-epochs", type=int, default=None, help="Global clean-model epoch override for every dataset.")
    parser.add_argument("--final-epochs", type=int, default=None, help="Global final-poisoned-model epoch override for every dataset.")
    parser.add_argument(
        "--poison-rate-base",
        "--poison_rate_base",
        choices=["total", "source"],
        default="total",
        help=(
            "Denominator for final poisoning count. Use source for imbalanced source-only datasets "
            "such as credit_card target=0."
        ),
    )
    parser.add_argument(
        "--min-clean-source-per-class",
        "--min_clean_source_per_class",
        type=int,
        default=1,
        help="Minimum clean samples preserved for every non-target class during source-only poisoning.",
    )
    parser.add_argument(
        "--min-clean-source-fraction",
        "--min_clean_source_fraction",
        type=float,
        default=0.1,
        help="Minimum clean fraction preserved for every non-target class during poisoning.",
    )
    parser.add_argument(
        "--epoch-overrides",
        nargs="*",
        default=[],
        help="Per-dataset epochs as dataset=clean,final, for example aci=80,80 bm=60,80. Use none to omit one value.",
    )
    parser.add_argument("--defense-strengths", nargs="+", default=["strong"], help="Defense strengths to run.")
    parser.add_argument("--output-root", default="results", help="Base folder for attack result directories.")
    parser.add_argument(
        "--fixed-trigger-path",
        "--fixed_trigger_path",
        default=None,
        help=(
            "Existing ADP trigger .pt file to reuse for every combination. "
            "The attack skips trigger optimization and still builds poisoned data, trains the final model, and evaluates it."
        ),
    )
    parser.add_argument("--report-output-dir", default=None, help="Optional folder for generated Excel reports.")
    parser.add_argument("--log-dir", default="logs", help="Directory where batch stdout/stderr logs are written.")
    parser.add_argument("--log-file", default=None, help="Exact stdout/stderr log file path. Overrides --log-dir.")
    parser.add_argument("--log-name-extra", default=None, help="Optional short text appended to the auto log filename.")
    parser.add_argument("--no-log", action="store_true", help="Do not write a stdout/stderr log file.")
    parser.add_argument(
        "--skip-existing-reports",
        action="store_true",
        help="Skip combinations whose expected report exists and, when a matching results folder exists, all eight defenses are complete.",
    )
    parser.add_argument(
        "--resume-existing-runs",
        action="store_true",
        help="Reuse matching existing attack result folders under --output-root, skip attack, and resume missing defenses.",
    )
    parser.add_argument(
        "--existing-report-dir",
        default=None,
        help="Directory checked by --skip-existing-reports. Defaults to --report-output-dir or compare.",
    )
    parser.add_argument("--skip-defense", action="store_true", help="Only run attacks.")
    parser.add_argument("--skip-report", action="store_true", help="Run attacks and defenses, but do not build reports.")
    parser.add_argument("--stop-on-error", action="store_true", help="Stop the whole batch after the first failed step.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them.")
    return parser


def main() -> None:
    parser = build_parser()
    args, extra_attack_args = parser.parse_known_args()
    log_path = None if args.no_log else resolve_log_path(args, extra_attack_args)
    log_context = nullcontext() if log_path is None else tee_console_output(log_path)
    with log_context:
        if log_path is not None:
            print(f"Batch log file: {rel(log_path)}")
            print(f"Command line: {command_text([sys.executable, *sys.argv])}")
        try:
            run_batch(parser, args, extra_attack_args, log_path)
        finally:
            if log_path is not None:
                print(f"\nBatch log written to {rel(log_path)}", flush=True)


def run_batch(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    extra_attack_args: list[str],
    log_path: Path | None,
) -> None:
    try:
        datasets = [normalize_dataset(item) for item in args.datasets]
        models = [normalize_model(item) for item in args.models]
        strengths = [normalize_strength(item) for item in args.defense_strengths]
        validate_rates(args.poison_rates, args.trigger_budgets)
        if args.min_trigger_features_follow_budget and any(
            budget >= 1.0 for budget in args.trigger_budgets
        ):
            raise ValueError(
                "--min-trigger-features-follow-budget requires every trigger budget to be "
                "a proportional value below 1."
            )
        validate_extra_attack_args(extra_attack_args)
        epoch_overrides = parse_epoch_overrides(args.epoch_overrides)
        if args.target_label is not None and args.target_labels:
            raise ValueError("Use either --target-label or --target-labels, not both.")
        global_target_labels = [args.target_label] if args.target_label is not None else parse_global_int_list(
            args.target_labels,
            "target-labels",
            allow_zero=True,
        )
        target_label_overrides = parse_dataset_label_overrides(args.target_label_overrides)
        candidate_pool_top_k_pairs = parse_candidate_pool_top_k_pairs(
            args.candidate_pool_top_k_pairs
        )
        if candidate_pool_top_k_pairs and (args.top_k is not None or args.top_k_overrides):
            raise ValueError(
                "Do not combine --candidate-pool-top-k-pairs with --top-k or "
                "--top-k-overrides."
            )
        top_k_overrides = parse_dataset_int_overrides(
            args.top_k_overrides,
            DEFAULT_DATASET_TOP_KS,
            "top-k",
            allow_zero=False,
        )
        train_batch_size_overrides = parse_dataset_int_overrides(
            args.train_batch_size_overrides,
            DEFAULT_DATASET_TRAIN_BATCH_SIZES,
            "train-batch-size",
            allow_zero=False,
        )
        reference_batch_size_overrides = parse_dataset_int_overrides(
            args.reference_batch_size_overrides,
            DEFAULT_DATASET_REFERENCE_BATCH_SIZES,
            "reference-batch-size",
            allow_zero=False,
        )
        model_train_batch_size_overrides = parse_dataset_int_overrides(
            args.model_train_batch_size_overrides,
            DEFAULT_DATASET_MODEL_TRAIN_BATCH_SIZES,
            "model-train-batch-size",
            allow_zero=False,
        )
        defense_batch_size_overrides = parse_dataset_int_overrides(
            args.defense_batch_size_overrides,
            DEFAULT_DATASET_DEFENSE_BATCH_SIZES,
            "defense-batch-size",
            allow_zero=False,
        )
        defense_extra_args = shlex.split(args.defense_extra_args) if args.defense_extra_args else []
        if args.defense_num_workers is not None and args.defense_num_workers < 0:
            raise ValueError(f"defense-num-workers must be >= 0. Got: {args.defense_num_workers}")
        if args.min_clean_source_per_class <= 0:
            raise ValueError(
                f"min-clean-source-per-class must be positive. Got: {args.min_clean_source_per_class}"
            )
        if args.num_candidates <= 0:
            raise ValueError(f"num-candidates must be positive. Got: {args.num_candidates}")
        if not (0.0 <= args.min_clean_source_fraction < 1.0):
            raise ValueError(
                f"min-clean-source-fraction must be in [0, 1). Got: {args.min_clean_source_fraction}"
            )
        if args.selection_attack_floor is not None and not (
            0.0 <= args.selection_attack_floor <= 1.0
        ):
            raise ValueError(
                "selection-attack-floor must be in [0, 1]. "
                f"Got: {args.selection_attack_floor}"
            )
        for field in [
            "target_label",
            "top_k",
            "num_candidates",
            "train_batch_size",
            "model_train_batch_size",
            "reference_batch_size",
            "defense_batch_size",
        ]:
            value = getattr(args, field)
            if value is None:
                continue
            min_allowed = 0 if field == "target_label" else 1
            if value < min_allowed:
                raise ValueError(f"{field.replace('_', '-')} must be >= {min_allowed}. Got: {value}")
    except Exception as exc:
        parser.error(str(exc))

    output_root = resolve_project_path(args.output_root)
    selection_attack_floor = resolve_selection_attack_floor(
        args.ablation_variant,
        args.selection_attack_floor,
    )
    report_output_dir = resolve_project_path(args.report_output_dir) if args.report_output_dir else None
    fixed_trigger_path = resolve_project_path(args.fixed_trigger_path) if args.fixed_trigger_path else None
    if fixed_trigger_path is not None and not fixed_trigger_path.is_file():
        parser.error(f"fixed-trigger-path does not exist or is not a file: {fixed_trigger_path}")
    existing_report_dir = (
        resolve_project_path(args.existing_report_dir)
        if args.existing_report_dir
        else (report_output_dir or DEFAULT_REPORT_OUTPUT_DIR)
    )
    if not args.dry_run:
        output_root.mkdir(parents=True, exist_ok=True)
        if report_output_dir is not None:
            report_output_dir.mkdir(parents=True, exist_ok=True)

    batch_started = datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        combinations = []
        for dataset in datasets:
            candidate_settings = candidate_pool_top_k_pairs or [
                (
                    args.num_candidates,
                    resolve_dataset_int_setting(
                        dataset,
                        top_k_overrides,
                        args.top_k,
                        DEFAULT_TOP_K,
                    ),
                )
            ]
            for num_candidates, top_k in candidate_settings:
                if top_k > num_candidates:
                    raise ValueError(
                        f"top_k={top_k} exceeds num_candidates={num_candidates} for {dataset}."
                    )
            for target_label in resolve_target_labels(dataset, target_label_overrides, global_target_labels):
                combinations.extend(
                    (
                        dataset,
                        target_label,
                        model,
                        poison_rate,
                        trigger_budget,
                        num_candidates,
                        top_k,
                        "-".join(
                            [
                                *(
                                    [f"m{num_candidates}-k{top_k}"]
                                    if candidate_pool_top_k_pairs
                                    else []
                                ),
                                *(
                                    ["minfeat-follow"]
                                    if args.min_trigger_features_follow_budget
                                    else []
                                ),
                            ]
                        )
                        or None,
                    )
                    for model, poison_rate, trigger_budget, (num_candidates, top_k)
                    in itertools.product(
                        models,
                        args.poison_rates,
                        args.trigger_budgets,
                        candidate_settings,
                    )
                )
    except Exception as exc:
        parser.error(str(exc))
    total_combinations = len(combinations)
    skipped_existing_reports: list[dict[str, Any]] = []
    if args.skip_existing_reports:
        runnable_combinations = []
        for (
            dataset,
            target_label,
            model,
            poison_rate,
            trigger_budget,
            num_candidates,
            top_k,
            experiment_tag,
        ) in combinations:
            existing_run_dir = find_existing_run_dir(
                output_root,
                dataset,
                model,
                args.ablation_variant,
                num_candidates,
                top_k,
                args.min_trigger_features_follow_budget,
                experiment_tag,
                target_label,
                poison_rate,
                trigger_budget,
                strengths,
                args.poison_rate_base,
                args.min_clean_source_per_class,
                args.min_clean_source_fraction,
                fixed_trigger_path,
            )
            report_paths = expected_report_paths(
                existing_report_dir,
                dataset,
                model,
                args.ablation_variant,
                target_label,
                poison_rate,
                trigger_budget,
                strengths,
                experiment_tag,
            )
            reports_exist = all(path.exists() for path in report_paths)
            results_complete = (
                all_strength_defenses_complete(existing_run_dir, strengths)
                if existing_run_dir is not None
                else not args.resume_existing_runs
            )
            if reports_exist and results_complete:
                skipped_existing_reports.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "adp_variant": args.ablation_variant,
                        "target_label": target_label,
                        "poison_rate": poison_rate,
                        "trigger_budget": trigger_budget,
                        "num_candidates": num_candidates,
                        "top_k": top_k,
                        "experiment_tag": experiment_tag,
                        "fixed_trigger_path": None if fixed_trigger_path is None else rel(fixed_trigger_path),
                        "run_dir": None if existing_run_dir is None else rel(existing_run_dir),
                        "reports": [rel(path) for path in report_paths],
                    }
                )
            else:
                runnable_combinations.append(
                    (
                        dataset,
                        target_label,
                        model,
                        poison_rate,
                        trigger_budget,
                        num_candidates,
                        top_k,
                        experiment_tag,
                    )
                )
        combinations = runnable_combinations
    print(f"Batch started: {batch_started}")
    print(f"Total combinations: {total_combinations}")
    if args.skip_existing_reports:
        print(f"Existing report dir: {rel(existing_report_dir)}")
        print(f"Skipped existing reports: {len(skipped_existing_reports)}")
        print(f"Remaining combinations: {len(combinations)}")

    records: list[dict[str, Any]] = []
    failed = False

    for index, (
        dataset,
        target_label,
        model,
        poison_rate,
        trigger_budget,
        num_candidates,
        top_k,
        experiment_tag,
    ) in enumerate(combinations, start=1):
        combination_started_at = datetime.now()
        combination_start_perf = time.perf_counter()
        clean_epochs, final_epochs = resolve_epochs(
            dataset,
            epoch_overrides,
            args.clean_epochs,
            args.final_epochs,
        )
        train_batch_size = resolve_dataset_int_setting(
            dataset,
            train_batch_size_overrides,
            args.train_batch_size,
            128,
        )
        reference_batch_size = resolve_dataset_int_setting(
            dataset,
            reference_batch_size_overrides,
            args.reference_batch_size,
            train_batch_size,
        )
        model_train_batch_size = resolve_dataset_int_setting(
            dataset,
            model_train_batch_size_overrides,
            args.model_train_batch_size,
            train_batch_size,
        )
        defense_batch_size = resolve_dataset_int_setting(
            dataset,
            defense_batch_size_overrides,
            args.defense_batch_size,
            train_batch_size,
        )
        complete_existing_run_dir = (
            find_existing_run_dir(
                output_root,
                dataset,
                model,
                args.ablation_variant,
                num_candidates,
                top_k,
                args.min_trigger_features_follow_budget,
                experiment_tag,
                target_label,
                poison_rate,
                trigger_budget,
                strengths,
                args.poison_rate_base,
                args.min_clean_source_per_class,
                args.min_clean_source_fraction,
                fixed_trigger_path,
            )
            if args.resume_existing_runs
            else None
        )
        trigger_resume_run_dir = (
            find_trigger_resume_run_dir(
                output_root,
                dataset,
                model,
                args.ablation_variant,
                num_candidates,
                top_k,
                args.min_trigger_features_follow_budget,
                experiment_tag,
                target_label,
                poison_rate,
                trigger_budget,
                args.poison_rate_base,
                args.min_clean_source_per_class,
                args.min_clean_source_fraction,
            )
            if args.resume_existing_runs and complete_existing_run_dir is None and fixed_trigger_path is None
            else None
        )
        existing_run_dir = complete_existing_run_dir or trigger_resume_run_dir
        resume_trigger_path = (
            fixed_trigger_path
            if fixed_trigger_path is not None
            else find_trigger_artifact(trigger_resume_run_dir) if trigger_resume_run_dir is not None else None
        )
        run_dir = existing_run_dir or unique_run_dir(
            output_root,
            dataset,
            model,
            args.ablation_variant,
            target_label,
            poison_rate,
            trigger_budget,
            experiment_tag,
        )
        record: dict[str, Any] = {
            "index": index,
            "total": len(combinations),
            "dataset": dataset,
            "model": model,
            "attack": attack_name(args.ablation_variant),
            "adp_variant": args.ablation_variant,
            "poison_rate": poison_rate,
            "trigger_budget": trigger_budget,
            "num_candidates": num_candidates,
            "target_label": target_label,
            "top_k": top_k,
            "experiment_tag": experiment_tag,
            "min_trigger_features_follow_budget": args.min_trigger_features_follow_budget,
            "train_batch_size": train_batch_size,
            "model_train_batch_size": model_train_batch_size,
            "reference_batch_size": reference_batch_size,
            "defense_batch_size": defense_batch_size,
            "defense_num_workers": args.defense_num_workers,
            "defense_extra_args": defense_extra_args,
            "fixed_trigger_path": None if fixed_trigger_path is None else rel(fixed_trigger_path),
            "clean_epochs": clean_epochs,
            "final_epochs": final_epochs,
            "poison_rate_base": args.poison_rate_base,
            "min_clean_source_per_class": args.min_clean_source_per_class,
            "min_clean_source_fraction": args.min_clean_source_fraction,
            "selection_attack_floor": selection_attack_floor,
            "run_dir": rel(run_dir),
            "resumed_existing_run": existing_run_dir is not None,
            "resumed_complete_attack_run": complete_existing_run_dir is not None,
            "resumed_from_trigger": resume_trigger_path is not None,
            "resume_trigger_path": None if resume_trigger_path is None else rel(resume_trigger_path),
            "initial_missing_defenses": {
                strength: missing_defenses(run_dir, strength)
                for strength in strengths
            }
            if existing_run_dir is not None
            else {},
            "attack_returncode": None,
            "defenses": {},
            "reports": {},
            "status": "pending",
        }
        records.append(record)

        print(
            f"\n=== Combination {index}/{len(combinations)}: "
            f"{dataset} {model} variant={args.ablation_variant} "
            f"poison={poison_rate} budget={trigger_budget} "
            f"target={target_label} pool/top_k={num_candidates}/{top_k} "
            f"adp_batch={train_batch_size} model_batch={model_train_batch_size} "
            f"epochs=({clean_epochs}, {final_epochs}) ===",
            flush=True,
        )

        if complete_existing_run_dir is not None:
            print(f"Resuming existing complete attack run: {rel(complete_existing_run_dir)}", flush=True)
            attack_rc = 0
            record["attack_returncode"] = 0
            record["attack_seconds"] = 0.0
            record["attack_skipped"] = "resumed_existing_run"
            complete_summary = find_complete_attack_summary(complete_existing_run_dir)
            record["resumed_summary_path"] = None if complete_summary is None else rel(complete_summary)
        else:
            if fixed_trigger_path is not None:
                print(f"Using fixed ADP trigger: {rel(fixed_trigger_path)}", flush=True)
            elif resume_trigger_path is not None:
                print(
                    f"Resuming incomplete attack run from trigger: {rel(resume_trigger_path)}",
                    flush=True,
                )
            attack_command = build_attack_command(
                dataset=dataset,
                python_executable=args.python,
                model=model,
                ablation_variant=args.ablation_variant,
                poison_rate=poison_rate,
                trigger_budget=trigger_budget,
                run_dir=run_dir,
                clean_epochs=clean_epochs,
                final_epochs=final_epochs,
                target_label=target_label,
                num_candidates=num_candidates,
                top_k=top_k,
                min_trigger_features_follow_budget=args.min_trigger_features_follow_budget,
                experiment_tag=experiment_tag,
                train_batch_size=train_batch_size,
                model_train_batch_size=model_train_batch_size,
                reference_batch_size=reference_batch_size,
                poison_rate_base=args.poison_rate_base,
                min_clean_source_per_class=args.min_clean_source_per_class,
                min_clean_source_fraction=args.min_clean_source_fraction,
                selection_attack_floor=selection_attack_floor,
                extra_attack_args=extra_attack_args,
                resume_trigger_path=resume_trigger_path,
            )
            start = time.perf_counter()
            if fixed_trigger_path is not None:
                attack_label = "ADP fixed trigger attack"
            elif resume_trigger_path is not None:
                attack_label = "ADP resume from trigger"
            else:
                attack_label = f"{attack_name(args.ablation_variant)} attack"
            attack_rc = run_command(attack_label, attack_command, args.dry_run)
            record["attack_returncode"] = attack_rc
            record["attack_seconds"] = round(time.perf_counter() - start, 3)
            if resume_trigger_path is not None:
                record["trigger_optimization_skipped"] = True

        if attack_rc != 0:
            record["status"] = "attack_failed"
            failed = True
            write_time_report(
                run_dir,
                record,
                combination_started_at,
                datetime.now(),
                time.perf_counter() - combination_start_perf,
                args.dry_run,
            )
            if args.stop_on_error:
                break
            continue

        summary_path = None if args.dry_run else find_complete_attack_summary(run_dir)
        record["summary_path"] = None if summary_path is None else rel(summary_path)
        if not args.dry_run and summary_path is None:
            record["status"] = "attack_incomplete_summary"
            failed = True
            write_time_report(
                run_dir,
                record,
                combination_started_at,
                datetime.now(),
                time.perf_counter() - combination_start_perf,
                args.dry_run,
            )
            if args.stop_on_error:
                break
            continue

        if args.skip_defense:
            record["status"] = "attack_completed"
            write_time_report(
                run_dir,
                record,
                combination_started_at,
                datetime.now(),
                time.perf_counter() - combination_start_perf,
                args.dry_run,
            )
            continue

        all_strengths_ok = True
        for strength in strengths:
            defense_command = build_defense_command(
                args.python,
                run_dir,
                strength,
                defense_batch_size,
                args.defense_num_workers,
                defense_extra_args,
                skip_existing=args.resume_existing_runs or existing_run_dir is not None,
            )
            defense_start = time.perf_counter()
            defense_rc = run_command(f"{strength} defense", defense_command, args.dry_run)
            record["defenses"][strength] = {
                "returncode": defense_rc,
                "seconds": round(time.perf_counter() - defense_start, 3),
            }
            if defense_rc != 0:
                all_strengths_ok = False
                failed = True

            if not args.skip_report:
                can_report = args.dry_run or defense_rc == 0 or has_defense_outputs(run_dir, strength)
                if can_report:
                    report_command = build_report_command(args.python, run_dir, strength, report_output_dir)
                    report_start = time.perf_counter()
                    report_rc = run_command(f"{strength} report", report_command, args.dry_run)
                    record["reports"][strength] = {
                        "returncode": report_rc,
                        "seconds": round(time.perf_counter() - report_start, 3),
                        "after_failed_defense": defense_rc != 0,
                    }
                    if report_rc != 0:
                        all_strengths_ok = False
                        failed = True
                else:
                    record["reports"][strength] = {
                        "returncode": None,
                        "seconds": 0.0,
                        "skipped": "defense_failed_without_outputs",
                    }

            if args.stop_on_error and (defense_rc != 0 or record["reports"].get(strength, {}).get("returncode") not in {None, 0}):
                break

        if not args.dry_run:
            record["final_missing_defenses"] = {
                strength: missing_defenses(run_dir, strength)
                for strength in strengths
            }

        if args.stop_on_error and failed:
            record["status"] = "failed"
            write_time_report(
                run_dir,
                record,
                combination_started_at,
                datetime.now(),
                time.perf_counter() - combination_start_perf,
                args.dry_run,
            )
            break
        record["status"] = "completed" if all_strengths_ok else "partial_failed"
        write_time_report(
            run_dir,
            record,
            combination_started_at,
            datetime.now(),
            time.perf_counter() - combination_start_perf,
            args.dry_run,
        )

    summary = {
        "batch_started": batch_started,
        "dry_run": args.dry_run,
        "attack": attack_name(args.ablation_variant),
        "adp_variant": args.ablation_variant,
        "project_root": str(PROJECT_ROOT),
        "python": args.python,
        "batch_log_path": None if log_path is None else rel(log_path),
        "global_target_labels": global_target_labels,
        "target_label_overrides": target_label_overrides,
        "global_top_k": args.top_k,
        "top_k_overrides": top_k_overrides,
        "global_num_candidates": args.num_candidates,
        "candidate_pool_top_k_pairs": candidate_pool_top_k_pairs,
        "min_trigger_features_follow_budget": args.min_trigger_features_follow_budget,
        "global_train_batch_size": args.train_batch_size,
        "train_batch_size_overrides": train_batch_size_overrides,
        "global_model_train_batch_size": args.model_train_batch_size,
        "model_train_batch_size_overrides": model_train_batch_size_overrides,
        "global_reference_batch_size": args.reference_batch_size,
        "reference_batch_size_overrides": reference_batch_size_overrides,
        "global_defense_batch_size": args.defense_batch_size,
        "defense_batch_size_overrides": defense_batch_size_overrides,
        "defense_num_workers": args.defense_num_workers,
        "defense_extra_args": defense_extra_args,
        "poison_rate_base": args.poison_rate_base,
        "min_clean_source_per_class": args.min_clean_source_per_class,
        "min_clean_source_fraction": args.min_clean_source_fraction,
        "selection_attack_floor": selection_attack_floor,
        "skip_existing_reports": args.skip_existing_reports,
        "resume_existing_runs": args.resume_existing_runs,
        "fixed_trigger_path": None if fixed_trigger_path is None else rel(fixed_trigger_path),
        "existing_report_dir": rel(existing_report_dir),
        "skipped_existing_reports": skipped_existing_reports,
        "extra_attack_args": extra_attack_args,
        "records": records,
        "completed": not failed,
    }
    if not args.dry_run:
        summary_path = output_root / f"adp_batch_pipeline_{batch_started}.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nBatch summary written to {rel(summary_path)}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
