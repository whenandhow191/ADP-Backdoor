# End-to-end experimental runner for the ADP Backdoor paper.
# Despite the legacy filename "run_aci_ftt.py", the registries below support all
# five paper datasets and FTT, TabNet, and SAINT. The runner wires the Method to
# final poisoning, victim training, metrics, and artifact serialization.
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.ACI import ACI
from src.dataset.BM import BankMarketing
from src.dataset.CovType import CovType
from src.dataset.CreditCard import CreditCard
from src.dataset.Poker import Poker
from src.models.FTT import FTTModel
from src.models.SAINT import SAINTModel
from src.models.Tabnet import TabNetModel

from adp.config import (
    ADP_ABLATION_VARIANTS,
    ADP_ATTACK_NAMES,
    ADPConfig,
    resolve_selection_attack_floor,
)
from adp.metrics import estimate_epsilon_act_details, evaluate_d_act_details
from adp.model_interface import default_layer_names
from adp.optimizer import ADPOptimizer
from adp.poisoning import (
    construct_poisoned_dataset,
    evaluate_core,
    evaluate_core_with_predictions,
    get_adp_core,
    make_triggered_source_dataset,
    save_dataset_payload,
    train_adp_model,
)
from adp.trigger import TriggerCandidate, load_trigger, save_trigger
from adp.stage0 import format_seconds
from adp.utils import append_history_csv, dataset_to_tensors, ensure_dir, limit_dataset, save_json, set_seed, tensors_to_dataset


DATASET_REGISTRY = {
    "aci": ACI,
    "bm": BankMarketing,
    "covtype": CovType,
    "credit_card": CreditCard,
    "poker": Poker,
}
DATASET_ALIASES = {
    "adult": "aci",
    "bank_marketing": "bm",
    "bank": "bm",
    "creditcard": "credit_card",
    "credit-card": "credit_card",
    "cover_type": "covtype",
    "covertype": "covtype",
}
MODEL_CHOICES = ("ftt", "tabnet", "saint")


def normalize_dataset_name(name: str) -> str:
    key = name.strip().lower()
    key = DATASET_ALIASES.get(key, key)
    if key not in DATASET_REGISTRY:
        raise ValueError(f"Dataset {name} is not available. Choose from: {sorted(DATASET_REGISTRY)}")
    return key


def normalize_model_name(name: str) -> str:
    key = name.strip().lower()
    if key in {"fttransformer", "ft-transformer"}:
        key = "ftt"
    if key not in MODEL_CHOICES:
        raise ValueError(f"Model {name} is not available. Choose from: {list(MODEL_CHOICES)}")
    return key


def resolve_project_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def run_prefix(args: argparse.Namespace) -> str:
    return f"{args.dataset_name}_{args.model_name}"


def attack_name(args: argparse.Namespace) -> str:
    return ADP_ATTACK_NAMES[args.ablation_variant]


def percent_label(rate: float) -> str:
    percent = float(rate) * 100.0
    return f"{percent:.6f}".rstrip("0").rstrip(".") + "%"


def poison_rate_label(rate: float) -> str:
    return f"pr{percent_label(rate)}"


def target_label_label(label: int) -> str:
    return f"tl{int(label)}"


def trigger_budget_label(args: argparse.Namespace) -> str:
    explicit_ratio = args.trigger_budget_ratio is not None or float(args.trigger_budget) < 1.0
    if explicit_ratio:
        ratio = args.trigger_budget if args.trigger_budget_ratio is None else args.trigger_budget_ratio
        return f"tb{percent_label(float(ratio))}"
    return f"tb{math.ceil(float(args.trigger_budget))}feat"


def parse_step_list(value: str | None) -> list[int]:
    if value is None or not str(value).strip():
        return []
    steps = []
    for raw in str(value).split(","):
        item = raw.strip()
        if not item:
            continue
        steps.append(int(item))
    return sorted(set(steps))


def resolve_snapshot_trigger_steps(args: argparse.Namespace) -> list[int]:
    explicit_steps = parse_step_list(args.snapshot_trigger_steps)
    if args.snapshot_trigger_interval is not None:
        interval = int(args.snapshot_trigger_interval)
        interval_steps = list(range(0, args.outer_steps + 1, interval))
        if interval_steps[-1] != args.outer_steps:
            interval_steps.append(args.outer_steps)
        explicit_steps.extend(interval_steps)
    steps = sorted(set(explicit_steps))
    invalid = [step for step in steps if step < 0 or step > args.outer_steps]
    if invalid:
        raise ValueError(
            "snapshot trigger steps must be between 0 and outer_steps="
            f"{args.outer_steps}. Invalid steps: {invalid}"
        )
    return steps


def make_timestamped_output_dir(output_root: str | Path, args: argparse.Namespace) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = resolve_project_path(output_root)
    return root / (
        f"{timestamp}_{run_prefix(args)}_{attack_name(args)}-{target_label_label(args.target_label)}-"
        f"{poison_rate_label(args.poison_rate)}-{trigger_budget_label(args)}"
    )


def output_file(output_dir: Path, args: argparse.Namespace, stem: str, suffix: str) -> Path:
    if getattr(args, "flat_output", False):
        return output_dir / f"{run_prefix(args)}_{stem}{suffix}"

    if "predictions" in stem or "confusion_matrix" in stem:
        subdir = "evaluations"
    elif stem == "adp_trigger":
        subdir = "triggers"
    elif stem == "poisoned_payload":
        subdir = "payloads"
    elif stem == "final_poisoned_converted_model":
        subdir = "models"
    elif stem in {"history", "summary"}:
        subdir = "metrics"
    else:
        subdir = "misc"

    return output_dir / subdir / f"{run_prefix(args)}_{stem}{suffix}"


def effective_clean_epochs(args: argparse.Namespace) -> int:
    if args.clean_epochs is not None:
        return args.clean_epochs
    if args.model_name == "ftt":
        if args.ftt_epochs is not None:
            return args.ftt_epochs
        return 40 if args.dataset_name == "higgs" else 20
    if args.model_name == "tabnet":
        return args.tabnet_epochs if args.tabnet_epochs is not None else 10
    if args.model_name == "saint":
        return args.saint_epochs if args.saint_epochs is not None else (50 if args.dataset_name == "higgs" else 100)
    raise ValueError(f"Unsupported model: {args.model_name}")


def model_artifact_path(path: str | Path, model_name: str) -> Path:
    path = Path(path)
    if model_name == "tabnet" and path.suffix != ".zip":
        return path.with_suffix(path.suffix + ".zip")
    return path


def default_clean_model_path(args: argparse.Namespace) -> Path:
    return resolve_project_path("saved_models/converted_clean") / f"clean_{run_prefix(args)}_converted.pth"


def resolve_clean_model_path(args: argparse.Namespace) -> Path:
    if args.clean_model_path:
        return resolve_project_path(args.clean_model_path)
    return default_clean_model_path(args)


def clean_cache_metadata(args: argparse.Namespace) -> dict:
    return {
        "dataset": args.dataset_name,
        "model": args.model_name,
        "model_type": "converted_feature_space",
        "test_size": args.test_size,
        "random_state": args.random_state,
        "train_batch_size": effective_model_train_batch_size(args),
        "max_train_samples": args.max_train_samples,
        "max_test_samples": args.max_test_samples,
        "clean_epochs": effective_clean_epochs(args),
        "early_stopping": not args.disable_early_stopping and args.early_stopping_patience > 0,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
        "restore_best_model": not args.no_restore_best_model,
        "ftt_lr": args.ftt_lr,
        "ftt_weight_decay": args.ftt_weight_decay,
        "tabnet_patience": args.tabnet_patience,
        "tabnet_virtual_batch_size": args.tabnet_virtual_batch_size,
        "tabnet_n_d": args.tabnet_n_d,
        "tabnet_n_a": args.tabnet_n_a,
        "tabnet_n_steps": args.tabnet_n_steps,
        "saint_patience": args.saint_patience,
        "saint_embedding_size": args.saint_embedding_size,
        "saint_depth": args.saint_depth,
        "saint_heads": args.saint_heads,
    }


def clean_cache_path(args: argparse.Namespace) -> tuple[Path, dict]:
    metadata = clean_cache_metadata(args)
    digest = hashlib.sha1(json.dumps(metadata, sort_keys=True).encode("utf-8")).hexdigest()[:10]
    readable = (
        f"clean_{metadata['dataset']}_{metadata['model']}_converted"
        f"_ep{metadata['clean_epochs']}"
        f"_pat{metadata['early_stopping_patience'] if metadata['early_stopping'] else 'off'}"
        f"_bs{metadata['train_batch_size']}"
        f"_seed{metadata['random_state']}"
        f"_test{str(metadata['test_size']).replace('.', 'p')}"
        f"_{digest}.pth"
    )
    return resolve_project_path(args.clean_cache_dir) / readable, metadata


def build_parser() -> argparse.ArgumentParser:
    cfg_defaults = ADPConfig()
    parser = argparse.ArgumentParser(description="Run ADP on selectable tabular datasets and models.")
    parser.add_argument("--dataset_name", "--dataset", dest="dataset_name", type=str, default=cfg_defaults.dataset_name)
    parser.add_argument("--model_name", "--model", dest="model_name", type=str, default=cfg_defaults.model_name)
    parser.add_argument("--target_label", type=int, default=cfg_defaults.target_label)
    parser.add_argument(
        "--ablation_variant",
        "--ablation-variant",
        choices=ADP_ABLATION_VARIANTS,
        default=cfg_defaults.ablation_variant,
        help=(
            "ADP module variant: full, no_stage0, no_adp_constraint, or "
            "no_state_diagnosis."
        ),
    )
    parser.add_argument("--random_state", type=int, default=cfg_defaults.random_state)
    parser.add_argument("--test_size", type=float, default=cfg_defaults.test_size)
    parser.add_argument("--num_workers", type=int, default=cfg_defaults.num_workers)
    parser.add_argument("--train_batch_size", type=int, default=cfg_defaults.train_batch_size)
    parser.add_argument(
        "--model_train_batch_size",
        type=int,
        default=None,
        help=(
            "Batch size used only for clean/final model training. "
            "If omitted, --train_batch_size is used."
        ),
    )

    parser.add_argument("--clean_epochs", type=int, default=None)
    parser.add_argument("--final_epochs", type=int, default=None)
    parser.add_argument("--early_stopping_patience", type=int, default=15)
    parser.add_argument("--early_stopping_min_delta", type=float, default=0.0)
    parser.add_argument("--disable_early_stopping", action="store_true")
    parser.add_argument("--no_restore_best_model", action="store_true")
    parser.add_argument("--ftt_epochs", type=int, default=None)
    parser.add_argument("--ftt_lr", type=float, default=3.762989816330166e-05)
    parser.add_argument("--ftt_weight_decay", type=float, default=0.0001239780004929955)
    parser.add_argument("--tabnet_epochs", type=int, default=None)
    parser.add_argument("--tabnet_patience", type=int, default=15)
    parser.add_argument("--tabnet_virtual_batch_size", type=int, default=128)
    parser.add_argument("--tabnet_n_d", type=int, default=64)
    parser.add_argument("--tabnet_n_a", type=int, default=64)
    parser.add_argument("--tabnet_n_steps", type=int, default=5)
    parser.add_argument("--saint_epochs", type=int, default=None)
    parser.add_argument("--saint_patience", type=int, default=15)
    parser.add_argument("--saint_embedding_size", type=int, default=None)
    parser.add_argument("--saint_depth", type=int, default=None)
    parser.add_argument("--saint_heads", type=int, default=None)
    parser.add_argument("--no_amp", dest="use_amp", action="store_false")
    parser.set_defaults(use_amp=True)
    parser.add_argument("--no_tf32", dest="use_tf32", action="store_false")
    parser.set_defaults(use_tf32=True)
    parser.add_argument("--quiet_reports", action="store_true")

    parser.add_argument("--clean_cache_dir", type=str, default="saved_models/adp_clean_cache")
    parser.add_argument("--no_clean_cache", action="store_true")
    parser.add_argument("--overwrite_clean_cache", action="store_true")
    parser.add_argument("--use_saved_clean", action="store_true")
    parser.add_argument("--save_clean", action="store_true")
    parser.add_argument("--clean_model_path", type=str, default=None)
    parser.add_argument("--skip_final_train", action="store_true")
    parser.add_argument(
        "--resume_trigger_path",
        "--resume-trigger-path",
        type=str,
        default=None,
        help=(
            "Load an existing ADP trigger and skip Stage 0/Stage 1 trigger optimization. "
            "The run still rebuilds the poisoned payload, trains the final poisoned model, "
            "evaluates it, and writes a complete summary."
        ),
    )

    parser.add_argument(
        "--trigger_budget",
        "--trigger-budget",
        type=float,
        default=cfg_defaults.trigger_budget,
        help=(
            "Absolute max modified-feature budget when >= 1; proportional budget ratio when < 1 "
            "(for example 0.3 means 30 percent of features, and 0.4 means 40 percent)."
        ),
    )
    parser.add_argument(
        "--trigger_budget_ratio",
        type=float,
        default=cfg_defaults.trigger_budget_ratio,
        help="Optional explicit proportional max budget ratio, for example 0.1 means 10 percent of features.",
    )
    parser.add_argument(
        "--min_max_trigger_budget",
        type=int,
        default=cfg_defaults.min_max_trigger_budget,
        help="Lower bound for the resolved maximum trigger budget when proportional budget is used.",
    )
    parser.add_argument(
        "--min_trigger_features",
        "--min-trigger-features",
        type=int,
        default=cfg_defaults.min_trigger_features,
        help=(
            "Optional lower bound for the number of modified features in Stage-0 trigger candidates. "
            "For example, use 7 on Poker to search only candidates with at least 7 modified features."
        ),
    )
    parser.add_argument(
        "--min_trigger_features_follow_budget",
        "--min-trigger-features-follow-budget",
        action="store_true",
        help=(
            "For proportional trigger budgets, set the minimum modified-feature count to "
            "ceil(feature_count * trigger_budget_ratio)."
        ),
    )
    parser.add_argument("--alpha_v", type=float, default=cfg_defaults.alpha_v)
    parser.add_argument("--num_candidates", type=int, default=cfg_defaults.num_candidates)
    parser.add_argument("--top_k", type=int, default=cfg_defaults.top_k)
    parser.add_argument("--candidate_index", type=int, default=cfg_defaults.candidate_index)
    parser.add_argument("--single_candidate", action="store_true", help="Only optimize --candidate_index instead of all top-K candidates.")

    parser.add_argument("--outer_steps", type=int, default=cfg_defaults.outer_steps)
    parser.add_argument(
        "--snapshot_trigger_steps",
        type=str,
        default=None,
        help=(
            "Comma-separated ADP optimization steps whose hard triggers should be saved, "
            "for example 0,10,20,30. Step 0 is the initial Stage-0 trigger."
        ),
    )
    parser.add_argument(
        "--snapshot_trigger_interval",
        type=int,
        default=None,
        help=(
            "Save hard-trigger snapshots at step 0, every N optimization steps, and outer_steps. "
            "Ignored unless trigger optimization runs."
        ),
    )
    parser.add_argument(
        "--snapshot_trigger_dir",
        type=str,
        default=None,
        help="Optional directory for saved trigger snapshots. Defaults to <run>/triggers/snapshots.",
    )
    parser.add_argument("--balanced_refinement_reserve_ratio", type=float, default=cfg_defaults.balanced_refinement_reserve_ratio)
    parser.add_argument("--inner_steps", type=int, default=cfg_defaults.inner_steps)
    parser.add_argument("--inner_lr", type=float, default=cfg_defaults.inner_lr)
    parser.add_argument("--inner_weight_decay", type=float, default=cfg_defaults.inner_weight_decay)
    parser.add_argument("--beta_bd", type=float, default=cfg_defaults.beta_bd)
    parser.add_argument("--eta_alpha", type=float, default=cfg_defaults.eta_alpha)
    parser.add_argument("--eta_v", type=float, default=cfg_defaults.eta_v)
    parser.add_argument("--init_logit_high", type=float, default=cfg_defaults.init_logit_high)
    parser.add_argument("--init_logit_low", type=float, default=cfg_defaults.init_logit_low)
    parser.add_argument("--temperature", type=float, default=cfg_defaults.temperature)
    parser.add_argument("--temperature_min", type=float, default=cfg_defaults.temperature_min)
    parser.add_argument("--temperature_decay", type=float, default=cfg_defaults.temperature_decay)
    parser.add_argument("--mask_threshold", type=float, default=cfg_defaults.mask_threshold)
    parser.add_argument("--projection_delta", type=float, default=cfg_defaults.projection_delta)
    parser.add_argument("--max_direction_norm", type=float, default=cfg_defaults.max_direction_norm)
    parser.add_argument("--sample_gumbel", action="store_true")
    parser.add_argument(
        "--preserve_attack_in_adp_repair",
        dest="preserve_attack_in_adp_repair",
        action="store_true",
        default=cfg_defaults.preserve_attack_in_adp_repair,
    )
    parser.add_argument(
        "--no_preserve_attack_in_adp_repair",
        dest="preserve_attack_in_adp_repair",
        action="store_false",
    )
    parser.add_argument("--attack_backtracking_steps", type=int, default=cfg_defaults.attack_backtracking_steps)
    parser.add_argument("--attack_accept_tolerance", type=float, default=cfg_defaults.attack_accept_tolerance)
    parser.add_argument("--adp_repair_backtracking_steps", type=int, default=cfg_defaults.adp_repair_backtracking_steps)
    parser.add_argument("--adp_repair_accept_tolerance", type=float, default=cfg_defaults.adp_repair_accept_tolerance)
    parser.add_argument("--adp_repair_min_d_drop_ratio", type=float, default=cfg_defaults.adp_repair_min_d_drop_ratio)
    parser.add_argument("--adp_repair_min_d_drop_abs", type=float, default=cfg_defaults.adp_repair_min_d_drop_abs)
    parser.add_argument("--adp_repair_attack_tolerance", type=float, default=cfg_defaults.adp_repair_attack_tolerance)
    parser.add_argument("--adp_repair_eta_alpha_scale", type=float, default=cfg_defaults.adp_repair_eta_alpha_scale)
    parser.add_argument("--adp_repair_eta_v_scale", type=float, default=cfg_defaults.adp_repair_eta_v_scale)
    parser.add_argument("--no_best_checkpoint", action="store_true")
    parser.add_argument("--adp_repair_max_d_jump_ratio", type=float, default=cfg_defaults.adp_repair_max_d_jump_ratio)
    parser.add_argument("--adp_repair_max_d_jump_abs", type=float, default=cfg_defaults.adp_repair_max_d_jump_abs)
    parser.add_argument("--attack_diagnosis_tol", type=float, default=cfg_defaults.attack_diagnosis_tol)

    parser.add_argument("--mu_atk", type=float, default=cfg_defaults.mu_atk)
    parser.add_argument("--beta_act", type=float, default=cfg_defaults.beta_act)
    parser.add_argument("--reference_repeats", type=int, default=cfg_defaults.reference_repeats)
    parser.add_argument("--reference_batch_size", type=int, default=cfg_defaults.reference_batch_size)
    parser.add_argument(
        "--difficulty_weight_mode",
        type=str,
        default=cfg_defaults.difficulty_weight_mode,
        choices=["softplus_true_over_target", "paper_log_odds_ratio"],
    )
    parser.add_argument("--no_detach_difficulty_weights", action="store_true")
    parser.add_argument("--layers_act", type=str, default=None)
    parser.add_argument("--poison_rate", type=float, default=cfg_defaults.poison_rate)
    parser.add_argument(
        "--poison_rate_base",
        "--poison-rate-base",
        type=str,
        default="total",
        choices=["total", "source"],
        help=(
            "Denominator used for final poisoning count. 'total' uses all training samples; "
            "'source' uses the current poisoning candidate pool, which is the non-target class "
            "when source-only poisoning is enabled."
        ),
    )
    parser.add_argument("--allow_target_poisoning", action="store_true")
    parser.add_argument(
        "--min_clean_source_per_class",
        "--min-clean-source-per-class",
        type=int,
        default=1,
        help="Minimum clean samples to preserve for every non-target class during source-only poisoning.",
    )
    parser.add_argument(
        "--min_clean_source_fraction",
        "--min-clean-source-fraction",
        type=float,
        default=0.1,
        help="Minimum clean fraction to preserve for every non-target class during poisoning.",
    )

    parser.add_argument("--feasibility_bonus", type=float, default=cfg_defaults.feasibility_bonus)
    parser.add_argument(
        "--selection_attack_floor",
        type=float,
        default=None,
        help=(
            "Minimum Stage 1 attack utility required for a checkpoint/final trigger "
            "to be eligible. Defaults to 0, matching no_stage0 behavior. "
            "Pass an explicit value to override."
        ),
    )
    parser.add_argument(
        "--selection_attack_weight",
        type=float,
        default=cfg_defaults.selection_attack_weight,
        help="Weight of attack utility in Stage 1 selection scoring. Default makes attack count twice as much as Dact.",
    )
    parser.add_argument("--selection_attack_penalty", type=float, default=cfg_defaults.selection_attack_penalty)
    parser.add_argument("--selection_adp_penalty", type=float, default=cfg_defaults.selection_adp_penalty)
    parser.add_argument("--quiet_stage0", action="store_true")
    parser.add_argument("--quiet_trigger_details", action="store_true")

    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_test_samples", type=int, default=None)
    parser.add_argument("--output_root", type=str, default="results", help="Base directory for timestamped run folders.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help=(
            "Exact output directory. If omitted, outputs go to "
            "<output_root>/<time>_<dataset>_<model>_adp-tl<target_label>-pr<poison_rate>-tb<trigger_budget>."
        ),
    )
    parser.add_argument(
        "--flat_output",
        action="store_true",
        help="Keep legacy flat files directly in the run directory instead of grouped subfolders.",
    )
    parser.add_argument(
        "--experiment_tag",
        "--experiment-tag",
        type=str,
        default=None,
        help="Optional short tag recorded in the summary and appended to generated report names.",
    )
    parser.add_argument("--smoke", action="store_true", help="Use tiny settings for an execution smoke test.")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    args.dataset_name = normalize_dataset_name(args.dataset_name)
    args.model_name = normalize_model_name(args.model_name)
    if args.ablation_variant not in ADP_ABLATION_VARIANTS:
        raise ValueError(
            f"Unknown ablation_variant={args.ablation_variant!r}. "
            f"Choose from {list(ADP_ABLATION_VARIANTS)}."
        )
    args.selection_attack_floor = resolve_selection_attack_floor(
        args.ablation_variant,
        args.selection_attack_floor,
    )
    if args.layers_act is None:
        args.layers_act = default_layer_names(args.model_name)

    positive_int_fields = [
        "train_batch_size",
        "min_max_trigger_budget",
        "num_candidates",
        "top_k",
        "reference_repeats",
        "reference_batch_size",
        "tabnet_patience",
        "tabnet_virtual_batch_size",
        "tabnet_n_d",
        "tabnet_n_a",
        "tabnet_n_steps",
        "saint_patience",
    ]
    for field in positive_int_fields:
        value = getattr(args, field)
        if value <= 0:
            raise ValueError(f"{field} must be positive. You provided: {value}")
    if args.min_trigger_features is not None and args.min_trigger_features <= 0:
        raise ValueError(
            f"min_trigger_features must be positive when provided. You provided: {args.min_trigger_features}"
        )
    if args.min_trigger_features is not None and args.min_trigger_features_follow_budget:
        raise ValueError(
            "Use either --min-trigger-features or --min-trigger-features-follow-budget, not both."
        )
    if args.min_trigger_features_follow_budget and not (
        args.trigger_budget_ratio is not None or args.trigger_budget < 1.0
    ):
        raise ValueError(
            "--min-trigger-features-follow-budget requires a proportional trigger budget below 1."
        )
    if args.model_train_batch_size is not None and args.model_train_batch_size <= 0:
        raise ValueError(
            f"model_train_batch_size must be positive. You provided: {args.model_train_batch_size}"
        )
    if args.resume_trigger_path is not None:
        resume_trigger_path = resolve_project_path(args.resume_trigger_path)
        if not resume_trigger_path.exists():
            raise ValueError(f"resume_trigger_path does not exist: {resume_trigger_path}")
        args.resume_trigger_path = str(resume_trigger_path)
    if args.snapshot_trigger_interval is not None and args.snapshot_trigger_interval <= 0:
        raise ValueError(
            "snapshot_trigger_interval must be positive when provided. "
            f"You provided: {args.snapshot_trigger_interval}"
        )
    parse_step_list(args.snapshot_trigger_steps)

    if args.trigger_budget <= 0:
        raise ValueError(f"trigger_budget must be positive. You provided: {args.trigger_budget}")
    if args.trigger_budget_ratio is not None and args.trigger_budget_ratio <= 0:
        raise ValueError(f"trigger_budget_ratio must be positive. You provided: {args.trigger_budget_ratio}")
    if args.trigger_budget_ratio is not None and args.trigger_budget_ratio > 1:
        raise ValueError(f"trigger_budget_ratio must be <= 1. You provided: {args.trigger_budget_ratio}")

    optional_positive = [
        "clean_epochs",
        "final_epochs",
        "ftt_epochs",
        "tabnet_epochs",
        "saint_epochs",
        "saint_embedding_size",
        "saint_depth",
        "saint_heads",
    ]
    for field in optional_positive:
        value = getattr(args, field)
        if value is not None and value <= 0:
            raise ValueError(f"{field} must be positive. You provided: {value}")

    if args.num_workers < 0:
        raise ValueError(f"num_workers must be non-negative. You provided: {args.num_workers}")
    if args.min_clean_source_per_class <= 0:
        raise ValueError(
            f"min_clean_source_per_class must be positive. You provided: {args.min_clean_source_per_class}"
        )
    if not (0.0 <= args.min_clean_source_fraction < 1.0):
        raise ValueError(
            "min_clean_source_fraction must be in [0, 1). "
            f"You provided: {args.min_clean_source_fraction}"
        )
    args.poison_rate_base = args.poison_rate_base.lower()
    if not (0.0 < args.test_size < 1.0):
        raise ValueError(f"test_size must be in (0, 1). You provided: {args.test_size}")
    if not (0.0 < args.poison_rate <= 1.0):
        raise ValueError(f"poison_rate must be in (0, 1]. You provided: {args.poison_rate}")
    if not (0.0 <= args.alpha_v < 0.5):
        raise ValueError(f"alpha_v must be in [0, 0.5). You provided: {args.alpha_v}")
    if args.ftt_lr <= 0 or args.ftt_weight_decay < 0:
        raise ValueError("ftt_lr must be positive and ftt_weight_decay must be non-negative.")
    if args.inner_lr <= 0 or args.inner_weight_decay < 0:
        raise ValueError("inner_lr must be positive and inner_weight_decay must be non-negative.")
    if args.eta_alpha <= 0 or args.eta_v <= 0:
        raise ValueError("eta_alpha and eta_v must be positive.")
    if args.init_logit_high <= args.init_logit_low:
        raise ValueError("init_logit_high must be greater than init_logit_low.")
    if args.temperature <= 0 or args.temperature_min <= 0 or args.temperature_decay <= 0:
        raise ValueError("temperature, temperature_min, and temperature_decay must be positive.")
    if args.projection_delta < 0:
        raise ValueError("projection_delta must be non-negative.")
    if args.max_direction_norm <= 0:
        raise ValueError("max_direction_norm must be positive.")
    if args.attack_backtracking_steps < 0:
        raise ValueError("attack_backtracking_steps must be non-negative.")
    if args.attack_accept_tolerance < 0:
        raise ValueError("attack_accept_tolerance must be non-negative.")
    if args.adp_repair_backtracking_steps < 0:
        raise ValueError("adp_repair_backtracking_steps must be non-negative.")
    if args.adp_repair_accept_tolerance < 0:
        raise ValueError("adp_repair_accept_tolerance must be non-negative.")
    if args.adp_repair_min_d_drop_ratio < 0:
        raise ValueError("adp_repair_min_d_drop_ratio must be non-negative.")
    if args.adp_repair_min_d_drop_abs < 0:
        raise ValueError("adp_repair_min_d_drop_abs must be non-negative.")
    if args.adp_repair_attack_tolerance < 0:
        raise ValueError("adp_repair_attack_tolerance must be non-negative.")
    if args.adp_repair_eta_alpha_scale <= 0:
        raise ValueError("adp_repair_eta_alpha_scale must be positive.")
    if args.adp_repair_eta_v_scale <= 0:
        raise ValueError("adp_repair_eta_v_scale must be positive.")
    if args.adp_repair_max_d_jump_ratio < 0:
        raise ValueError("adp_repair_max_d_jump_ratio must be non-negative.")
    if args.adp_repair_max_d_jump_abs < 0:
        raise ValueError("adp_repair_max_d_jump_abs must be non-negative.")
    if args.attack_diagnosis_tol < 0:
        raise ValueError("attack_diagnosis_tol must be non-negative.")
    if not (0.0 <= args.selection_attack_floor <= 1.0):
        raise ValueError(
            "selection_attack_floor must be in [0, 1]. "
            f"You provided: {args.selection_attack_floor}"
        )
    if args.selection_attack_weight <= 0:
        raise ValueError("selection_attack_weight must be positive.")
    if args.selection_attack_penalty < 0 or args.selection_adp_penalty < 0:
        raise ValueError("selection penalties must be non-negative.")
    if not (0.0 <= args.balanced_refinement_reserve_ratio <= 1.0):
        raise ValueError(
            "balanced_refinement_reserve_ratio must be in [0, 1]. "
            f"You provided: {args.balanced_refinement_reserve_ratio}"
        )


def enable_tf32() -> None:
    used_new_api = False
    cuda_matmul = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    if cuda_matmul is not None and hasattr(cuda_matmul, "fp32_precision"):
        cuda_matmul.fp32_precision = "tf32"
        used_new_api = True
    else:
        torch.backends.cuda.matmul.allow_tf32 = True

    cudnn_conv = getattr(getattr(torch.backends, "cudnn", None), "conv", None)
    if cudnn_conv is not None and hasattr(cudnn_conv, "fp32_precision"):
        cudnn_conv.fp32_precision = "tf32"
        used_new_api = True
    else:
        torch.backends.cudnn.allow_tf32 = True

    if used_new_api:
        return
    try:
        torch.set_float32_matmul_precision("high")
    except AttributeError:
        pass


def apply_runtime_overrides(args: argparse.Namespace) -> None:
    if torch.cuda.is_available() and args.use_tf32:
        enable_tf32()


def apply_smoke_overrides(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    args.clean_epochs = 1
    args.final_epochs = 1
    args.early_stopping_patience = min(args.early_stopping_patience, 2)
    args.tabnet_patience = min(args.tabnet_patience, 2)
    args.saint_patience = min(args.saint_patience, 2)
    args.max_train_samples = args.max_train_samples or 512
    args.max_test_samples = args.max_test_samples or 256
    args.train_batch_size = min(args.train_batch_size, 64)
    if args.model_train_batch_size is not None:
        args.model_train_batch_size = min(args.model_train_batch_size, 64)
    args.reference_batch_size = min(args.reference_batch_size, 64)
    args.num_candidates = min(args.num_candidates, 4)
    args.top_k = min(args.top_k, 1)
    args.outer_steps = min(args.outer_steps, 1)
    args.inner_steps = min(args.inner_steps, 1)
    args.reference_repeats = min(args.reference_repeats, 2)
    args.skip_final_train = True


def effective_model_train_batch_size(args: argparse.Namespace) -> int:
    return args.model_train_batch_size if args.model_train_batch_size is not None else args.train_batch_size


def make_original_style_args(args: argparse.Namespace, train_batch_size: int | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        dataset_name=args.dataset_name,
        model_name=args.model_name,
        target_label=args.target_label,
        train_batch_size=args.train_batch_size if train_batch_size is None else train_batch_size,
        num_workers=args.num_workers,
        ftt_epochs=args.ftt_epochs,
        ftt_lr=args.ftt_lr,
        ftt_weight_decay=args.ftt_weight_decay,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        disable_early_stopping=args.disable_early_stopping,
        no_restore_best_model=args.no_restore_best_model,
        tabnet_epochs=args.tabnet_epochs,
        tabnet_patience=args.tabnet_patience,
        tabnet_virtual_batch_size=args.tabnet_virtual_batch_size,
        tabnet_n_d=args.tabnet_n_d,
        tabnet_n_a=args.tabnet_n_a,
        tabnet_n_steps=args.tabnet_n_steps,
        saint_epochs=args.saint_epochs,
        saint_patience=args.saint_patience,
        saint_embedding_size=args.saint_embedding_size,
        saint_depth=args.saint_depth,
        saint_heads=args.saint_heads,
        use_amp=args.use_amp,
        quiet_reports=args.quiet_reports,
    )


def build_dataset(args: argparse.Namespace, src_args: SimpleNamespace):
    dataset_cls = DATASET_REGISTRY[args.dataset_name]
    return dataset_cls(src_args, test_size=args.test_size, random_state=args.random_state, batch_size=args.train_batch_size)


def get_adp_datasets(data_obj, args: argparse.Namespace):
    kwargs = {
        "dataloader": False,
        "test_size": args.test_size,
        "random_state": args.random_state,
        "batch_size": args.train_batch_size,
    }
    if getattr(data_obj, "cat_cols", []) and hasattr(data_obj, "get_converted_dataset"):
        return data_obj.get_converted_dataset(**kwargs)
    return data_obj.get_normal_datasets(**kwargs)


def build_discrete_feature_values(data_obj, x_train: torch.Tensor, y_train: torch.Tensor, target_label: int) -> dict[int, torch.Tensor]:
    discrete_values = {}
    cat_indices = [int(idx) for idx in getattr(data_obj, "cat_cols_idx", [])]
    if not cat_indices:
        return discrete_values

    target_mask = y_train == target_label
    for idx in cat_indices:
        if idx < 0 or idx >= x_train.shape[1]:
            continue
        source = x_train[target_mask, idx] if bool(target_mask.any()) else x_train[:, idx]
        values = torch.unique(source.float()).sort().values
        if values.numel() == 0:
            values = torch.unique(x_train[:, idx].float()).sort().values
        if values.numel() > 0:
            discrete_values[idx] = values
    return discrete_values


def collect_label_values(*label_tensors: torch.Tensor, target_label: int, num_classes: int | None = None) -> list[int]:
    labels = {int(target_label)}
    if num_classes is not None:
        labels.update(range(int(num_classes)))
    for tensor in label_tensors:
        if tensor is None or tensor.numel() == 0:
            continue
        labels.update(int(value) for value in torch.unique(tensor.detach().cpu().long()).tolist())
    return sorted(labels)


def confusion_matrix_from_predictions(
    true_labels: torch.Tensor,
    pred_labels: torch.Tensor,
    labels: list[int],
) -> torch.Tensor:
    label_to_row = {label: idx for idx, label in enumerate(labels)}
    matrix = torch.zeros((len(labels), len(labels)), dtype=torch.long)
    for true_label, pred_label in zip(true_labels.detach().cpu().long(), pred_labels.detach().cpu().long()):
        true_int = int(true_label)
        pred_int = int(pred_label)
        if true_int not in label_to_row or pred_int not in label_to_row:
            continue
        matrix[label_to_row[true_int], label_to_row[pred_int]] += 1
    return matrix


def save_confusion_matrix_csv(
    path: Path,
    matrix: torch.Tensor,
    labels: list[int],
    row_label_name: str,
) -> None:
    ensure_dir(path.parent)
    fieldnames = [row_label_name] + [f"pred_{label}" for label in labels] + ["row_total"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row_idx, label in enumerate(labels):
            row = {row_label_name: label}
            row_total = int(matrix[row_idx].sum().item())
            for col_idx, pred_label in enumerate(labels):
                row[f"pred_{pred_label}"] = int(matrix[row_idx, col_idx].item())
            row["row_total"] = row_total
            writer.writerow(row)


def save_triggered_source_predictions_csv(
    path: Path,
    x_triggered: torch.Tensor,
    source_indices: torch.Tensor,
    source_labels: torch.Tensor,
    target_labels: torch.Tensor,
    pred_labels: torch.Tensor,
    probabilities: torch.Tensor,
    feature_names: list[str],
    labels: list[int],
    target_label: int,
) -> None:
    ensure_dir(path.parent)
    probability_fields = [f"prob_{label}" for label in labels]
    feature_fields = [
        f"feature_{idx}_{name}" if idx < len(feature_names) else f"feature_{idx}"
        for idx, name in enumerate(feature_names)
    ]
    fieldnames = [
        "row_id",
        "original_test_index",
        "original_label",
        "attack_label",
        "pred_label",
        "success",
        "prob_target",
        *probability_fields,
        *feature_fields,
    ]

    x_cpu = x_triggered.detach().cpu().float()
    source_idx_cpu = source_indices.detach().cpu().long()
    source_labels_cpu = source_labels.detach().cpu().long()
    target_labels_cpu = target_labels.detach().cpu().long()
    pred_cpu = pred_labels.detach().cpu().long()
    prob_cpu = probabilities.detach().cpu().float()

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row_idx in range(pred_cpu.numel()):
            pred_label = int(pred_cpu[row_idx].item())
            row = {
                "row_id": row_idx,
                "original_test_index": int(source_idx_cpu[row_idx].item()),
                "original_label": int(source_labels_cpu[row_idx].item()),
                "attack_label": int(target_labels_cpu[row_idx].item()),
                "pred_label": pred_label,
                "success": int(pred_label == target_label),
                "prob_target": float(prob_cpu[row_idx, target_label].item()) if target_label < prob_cpu.shape[1] else "",
            }
            for label in labels:
                row[f"prob_{label}"] = float(prob_cpu[row_idx, label].item()) if label < prob_cpu.shape[1] else ""
            for feature_idx, field in enumerate(feature_fields):
                row[field] = float(x_cpu[row_idx, feature_idx].item())
            writer.writerow(row)


def save_triggered_source_evaluation_outputs(
    model_core: torch.nn.Module,
    triggered_dataset,
    source_indices: torch.Tensor,
    source_labels: torch.Tensor,
    labels: list[int],
    target_label: int,
    feature_names: list[str],
    predictions_path: Path,
    attack_confusion_path: Path,
    source_confusion_path: Path,
    batch_size: int,
    device: torch.device,
) -> dict:
    asr, target_labels, pred_labels, probabilities = evaluate_core_with_predictions(
        model_core, triggered_dataset, batch_size, device
    )
    x_triggered, _ = dataset_to_tensors(triggered_dataset)
    save_triggered_source_predictions_csv(
        predictions_path,
        x_triggered=x_triggered,
        source_indices=source_indices,
        source_labels=source_labels,
        target_labels=target_labels,
        pred_labels=pred_labels,
        probabilities=probabilities,
        feature_names=feature_names,
        labels=labels,
        target_label=target_label,
    )
    attack_matrix = confusion_matrix_from_predictions(target_labels, pred_labels, labels)
    source_matrix = confusion_matrix_from_predictions(source_labels, pred_labels, labels)
    save_confusion_matrix_csv(attack_confusion_path, attack_matrix, labels, "attack_label")
    save_confusion_matrix_csv(source_confusion_path, source_matrix, labels, "original_label")
    return {
        "asr": asr,
        "predictions_path": str(predictions_path),
        "confusion_matrix_path": str(attack_confusion_path),
        "original_label_confusion_matrix_path": str(source_confusion_path),
    }


def selected_candidate_details(result, candidate_summaries: list[dict]) -> dict:
    selected_summary = next(
        (row for row in candidate_summaries if row["candidate_rank"] == result.selected_candidate_rank),
        {},
    )
    checkpoint_metrics = selected_summary.get("selected_checkpoint_metrics", {})
    return {
        "rank": result.selected_candidate_rank,
        "score": result.selected_candidate.score,
        "tap": result.selected_candidate.tap,
        "tap_norm": result.selected_candidate.tap_norm,
        "budget": result.selected_candidate.budget,
        "selected_checkpoint_step": selected_summary.get("selected_checkpoint_step"),
        "selected_checkpoint_score": selected_summary.get("selected_checkpoint_score"),
        "selected_checkpoint_metrics": checkpoint_metrics,
        "final_attack_utility": selected_summary.get("final_attack_utility"),
        "final_attack_shortfall": selected_summary.get("final_attack_shortfall"),
        "final_d_act": selected_summary.get("final_d_act"),
        "final_r_atk": selected_summary.get("final_r_atk"),
        "final_r_adp": selected_summary.get("final_r_adp"),
        "hard_mask_sum": selected_summary.get("hard_mask_sum"),
        "selection_score": selected_summary.get("selection_score"),
        "selection_score_source": selected_summary.get("selection_score_source"),
    }


def build_model_wrapper(data_obj, model_name: str, src_args: SimpleNamespace):
    if model_name == "ftt":
        return FTTModel(data_obj=data_obj, args=src_args)
    if model_name == "tabnet":
        return TabNetModel(args=src_args)
    if model_name == "saint":
        return SAINTModel(data_obj=data_obj, is_numerical=True, args=src_args)
    raise ValueError(f"Unsupported model: {model_name}")


def model_to_device(model_wrapper, model_name: str, device: torch.device) -> None:
    if model_name == "ftt":
        model_wrapper.to(device, model_type="converted")
    else:
        model_wrapper.to(device)


def eval_model_wrapper(model_wrapper, model_name: str) -> None:
    if model_name == "ftt":
        model_wrapper.eval(model_type="converted")
    else:
        model_wrapper.eval()


def save_model_wrapper(model_wrapper, path: Path, model_name: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if model_name == "ftt":
        model_wrapper.save_model(path, model_type="converted")
    else:
        model_wrapper.save_model(path)
    return model_artifact_path(path, model_name)


def load_model_wrapper(model_wrapper, path: Path, model_name: str) -> Path:
    artifact_path = model_artifact_path(path, model_name)
    if model_name == "ftt":
        model_wrapper.load_model(artifact_path, model_type="converted")
    else:
        model_wrapper.load_model(artifact_path)
    return artifact_path


def train_or_load_clean_model(
    data_obj,
    args: argparse.Namespace,
    src_args: SimpleNamespace,
    device: torch.device,
    train_dataset,
    test_dataset,
):
    model = build_model_wrapper(data_obj, args.model_name, src_args)
    model_to_device(model, args.model_name, device)

    clean_path = resolve_clean_model_path(args)
    clean_artifact_path = model_artifact_path(clean_path, args.model_name)
    if args.use_saved_clean and clean_artifact_path.exists():
        print(f"Loading clean {args.model_name} model from {clean_artifact_path}")
        source = load_model_wrapper(model, clean_path, args.model_name)
        model_to_device(model, args.model_name, device)
        eval_model_wrapper(model, args.model_name)
        return model, True, source

    cache_path = None
    if not args.no_clean_cache:
        cache_path, metadata = clean_cache_path(args)
        cache_artifact_path = model_artifact_path(cache_path, args.model_name)
        if cache_artifact_path.exists() and not args.overwrite_clean_cache:
            print(f"Loading cached clean {args.model_name} model from {cache_artifact_path}")
            source = load_model_wrapper(model, cache_path, args.model_name)
            model_to_device(model, args.model_name, device)
            eval_model_wrapper(model, args.model_name)
            return model, True, source

    print(f"Training clean {args.model_name} model on {args.dataset_name}...")
    model = train_adp_model(
        data_obj=data_obj,
        args=src_args,
        model_name=args.model_name,
        train_dataset=train_dataset,
        val_dataset=test_dataset,
        epochs=effective_clean_epochs(args),
        device=device,
    )

    cache_source = None
    if cache_path is not None:
        print(f"Saving clean {args.model_name} cache to {cache_path}")
        try:
            saved_artifact = save_model_wrapper(model, cache_path, args.model_name)
            save_json(cache_path.with_suffix(".json"), metadata | {"artifact_path": str(saved_artifact)})
            cache_source = saved_artifact
        except Exception as exc:
            print(f"Warning: failed to save clean model cache at {cache_path}: {exc}")

    return model, False, cache_source


def main() -> None:
    run_start = time.perf_counter()
    os.chdir(PROJECT_ROOT)
    parser = build_parser()
    args = parser.parse_args()
    validate_args(args)
    apply_smoke_overrides(args)
    validate_args(args)
    apply_runtime_overrides(args)
    set_seed(args.random_state)

    output_dir = ensure_dir(
        resolve_project_path(args.output_dir)
        if args.output_dir
        else make_timestamped_output_dir(args.output_root, args)
    )
    print(f"Run output directory: {output_dir}")
    print(
        f"Dataset: {args.dataset_name} | Model: {args.model_name} | "
        f"ADP variant: {args.ablation_variant}",
        flush=True,
    )
    print(
        f"Batch sizes: adp_train={args.train_batch_size}, "
        f"reference={args.reference_batch_size}, "
        f"model_train={effective_model_train_batch_size(args)}",
        flush=True,
    )
    print(
        f"Stage 1 selection attack floor: {args.selection_attack_floor:.4f}",
        flush=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    src_args = make_original_style_args(args)
    model_train_src_args = make_original_style_args(
        args,
        train_batch_size=effective_model_train_batch_size(args),
    )
    data_start = time.perf_counter()
    # Experimental Setup: construct the stratified train/held-out split.
    data_obj = build_dataset(args, src_args)
    train_dataset, test_dataset = get_adp_datasets(data_obj, args)
    train_dataset = limit_dataset(train_dataset, args.max_train_samples, args.random_state)
    test_dataset = limit_dataset(test_dataset, args.max_test_samples, args.random_state + 1)
    print(
        "Data setup completed in "
        f"{format_seconds(time.perf_counter() - data_start)} "
        f"(train={len(train_dataset)}, test={len(test_dataset)}, features={len(data_obj.feature_names)}).",
        flush=True,
    )

    clean_start = time.perf_counter()
    clean_model_wrapper, clean_model_loaded, clean_model_source = train_or_load_clean_model(
        data_obj,
        args,
        model_train_src_args,
        device,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
    )
    print(f"Clean model phase completed in {format_seconds(time.perf_counter() - clean_start)}.", flush=True)
    if args.save_clean:
        save_clean_start = time.perf_counter()
        clean_path = resolve_clean_model_path(args)
        saved_clean_path = save_model_wrapper(clean_model_wrapper, clean_path, args.model_name)
        print(
            f"Saved clean {args.model_name} model to {saved_clean_path} "
            f"in {format_seconds(time.perf_counter() - save_clean_start)}.",
            flush=True,
        )

    tensor_start = time.perf_counter()
    clean_core = get_adp_core(clean_model_wrapper, args.model_name, device)
    x_train, y_train = dataset_to_tensors(train_dataset)
    x_test, y_test = dataset_to_tensors(test_dataset)
    discrete_feature_values = build_discrete_feature_values(data_obj, x_train, y_train, args.target_label)
    print(
        f"Tensor/reference setup completed in {format_seconds(time.perf_counter() - tensor_start)}.",
        flush=True,
    )
    snapshot_trigger_steps = resolve_snapshot_trigger_steps(args)

    cfg = ADPConfig(
        dataset_name=args.dataset_name,
        model_name=args.model_name,
        target_label=args.target_label,
        ablation_variant=args.ablation_variant,
        random_state=args.random_state,
        test_size=args.test_size,
        train_batch_size=args.train_batch_size,
        num_workers=args.num_workers,
        trigger_budget=args.trigger_budget,
        snapshot_trigger_steps=snapshot_trigger_steps,
        trigger_budget_ratio=args.trigger_budget_ratio,
        min_max_trigger_budget=args.min_max_trigger_budget,
        min_trigger_features=args.min_trigger_features,
        min_trigger_features_follow_budget=args.min_trigger_features_follow_budget,
        alpha_v=args.alpha_v,
        num_candidates=args.num_candidates,
        top_k=args.top_k,
        candidate_index=args.candidate_index,
        optimize_all_candidates=not args.single_candidate,
        outer_steps=args.outer_steps,
        balanced_refinement_reserve_ratio=args.balanced_refinement_reserve_ratio,
        inner_steps=args.inner_steps,
        inner_lr=args.inner_lr,
        inner_weight_decay=args.inner_weight_decay,
        beta_bd=args.beta_bd,
        eta_alpha=args.eta_alpha,
        eta_v=args.eta_v,
        init_logit_high=args.init_logit_high,
        init_logit_low=args.init_logit_low,
        temperature=args.temperature,
        temperature_min=args.temperature_min,
        temperature_decay=args.temperature_decay,
        mask_threshold=args.mask_threshold,
        projection_delta=args.projection_delta,
        max_direction_norm=args.max_direction_norm,
        sample_gumbel=args.sample_gumbel,
        preserve_attack_in_adp_repair=args.preserve_attack_in_adp_repair,
        attack_backtracking_steps=args.attack_backtracking_steps,
        attack_accept_tolerance=args.attack_accept_tolerance,
        adp_repair_backtracking_steps=args.adp_repair_backtracking_steps,
        adp_repair_accept_tolerance=args.adp_repair_accept_tolerance,
        adp_repair_min_d_drop_ratio=args.adp_repair_min_d_drop_ratio,
        adp_repair_min_d_drop_abs=args.adp_repair_min_d_drop_abs,
        adp_repair_attack_tolerance=args.adp_repair_attack_tolerance,
        adp_repair_eta_alpha_scale=args.adp_repair_eta_alpha_scale,
        adp_repair_eta_v_scale=args.adp_repair_eta_v_scale,
        use_best_checkpoint=not args.no_best_checkpoint,
        adp_repair_max_d_jump_ratio=args.adp_repair_max_d_jump_ratio,
        adp_repair_max_d_jump_abs=args.adp_repair_max_d_jump_abs,
        attack_diagnosis_tol=args.attack_diagnosis_tol,
        mu_atk=args.mu_atk,
        beta_act=args.beta_act,
        reference_repeats=args.reference_repeats,
        reference_batch_size=args.reference_batch_size,
        difficulty_weight_mode=args.difficulty_weight_mode,
        detach_difficulty_weights=not args.no_detach_difficulty_weights,
        layers_act=args.layers_act,
        feasibility_bonus=args.feasibility_bonus,
        selection_attack_floor=args.selection_attack_floor,
        selection_attack_weight=args.selection_attack_weight,
        selection_attack_penalty=args.selection_attack_penalty,
        selection_adp_penalty=args.selection_adp_penalty,
        print_stage0=not args.quiet_stage0,
        print_trigger_details=not args.quiet_trigger_details,
        poison_rate=args.poison_rate,
        source_only_poisoning=not args.allow_target_poisoning,
    )

    trigger_path = output_file(output_dir, args, "adp_trigger", ".pt")
    history_path = output_file(output_dir, args, "history", ".csv")
    payload_path = output_file(output_dir, args, "poisoned_payload", ".pt")
    summary_path = output_file(output_dir, args, "summary", ".json")

    if args.resume_trigger_path:
        trigger_load_start = time.perf_counter()
        trigger_source_path = resolve_project_path(args.resume_trigger_path)
        trigger_payload = load_trigger(trigger_source_path, map_location="cpu")
        if "mask" not in trigger_payload or "values" not in trigger_payload:
            raise ValueError(f"Trigger payload must contain 'mask' and 'values': {trigger_source_path}")
        trigger_mask = trigger_payload["mask"].detach().cpu().float()
        trigger_values = trigger_payload["values"].detach().cpu().float()
        trigger_logits = trigger_payload.get("logits")
        if trigger_logits is not None:
            trigger_logits = trigger_logits.detach().cpu().float()
        if trigger_mask.shape != trigger_values.shape:
            raise ValueError(
                f"Trigger mask/value shape mismatch: mask={tuple(trigger_mask.shape)}, "
                f"values={tuple(trigger_values.shape)}"
            )
        if trigger_mask.numel() != x_train.shape[1]:
            raise ValueError(
                f"Trigger feature count {trigger_mask.numel()} does not match dataset feature count {x_train.shape[1]}."
            )
        trigger_extra = dict(trigger_payload.get("extra") or {})
        selected_candidate = TriggerCandidate(
            mask=trigger_mask,
            values=trigger_values,
            score=float(trigger_extra.get("selected_candidate_score") or 0.0),
        )
        result = SimpleNamespace(
            mask=trigger_mask,
            values=trigger_values,
            logits=trigger_logits,
            epsilon_act=trigger_extra.get("epsilon_act"),
            resolved_min_trigger_features=trigger_extra.get("resolved_min_trigger_features"),
            resolved_max_trigger_features=trigger_extra.get("resolved_max_trigger_features"),
            selected_candidate=selected_candidate,
            selected_candidate_rank=trigger_extra.get("selected_candidate_rank"),
            candidate_summaries=[],
            history=[],
            trigger_snapshots=[],
        )
        print(
            "Loaded existing ADP trigger from "
            f"{trigger_source_path}; skipped trigger optimization in "
            f"{format_seconds(time.perf_counter() - trigger_load_start)}.",
            flush=True,
        )
    else:
        optimizer_start = time.perf_counter()
        # Method entry point. x_train drives inner adaptation and the current
        # candidate screener; x_test is supplied as the held-out reference pool.
        # ADPOptimizer documents where this differs from target-only validation.
        optimizer = ADPOptimizer(
            clean_model=clean_core,
            x_train=x_train,
            y_train=y_train,
            x_reference=x_test,
            y_reference=y_test,
            config=cfg,
            device=device,
            feature_names=data_obj.feature_names,
            discrete_feature_values=discrete_feature_values,
        )
        result = optimizer.run()
        print(f"ADP optimizer.run completed in {format_seconds(time.perf_counter() - optimizer_start)}.", flush=True)
        trigger_extra = {}
        trigger_source_path = None

    artifact_start = time.perf_counter()
    save_trigger(
        trigger_path,
        result.mask,
        result.values,
        logits=result.logits,
        extra={
            **trigger_extra,
            "config": cfg.to_dict(),
            "attack": cfg.attack_name,
            "adp_variant": cfg.ablation_variant,
            "epsilon_act": result.epsilon_act,
            "resolved_min_trigger_features": result.resolved_min_trigger_features,
            "resolved_max_trigger_features": result.resolved_max_trigger_features,
            "selected_candidate_score": result.selected_candidate.score,
            "selected_candidate_rank": result.selected_candidate_rank,
            "resumed_from_trigger_path": None if trigger_source_path is None else str(trigger_source_path),
            "trigger_optimization_skipped": bool(args.resume_trigger_path),
        },
    )
    trigger_snapshot_records = []
    if result.trigger_snapshots:
        snapshot_dir = (
            resolve_project_path(args.snapshot_trigger_dir)
            if args.snapshot_trigger_dir
            else trigger_path.parent / "snapshots"
        )
        for snapshot in result.trigger_snapshots:
            step = int(snapshot["step"])
            snapshot_path = snapshot_dir / f"{run_prefix(args)}_adp_trigger_step{step:03d}.pt"
            snapshot_extra = dict(snapshot.get("extra") or {})
            save_trigger(
                snapshot_path,
                snapshot["mask"],
                snapshot["values"],
                logits=snapshot.get("logits"),
                extra={
                    **snapshot_extra,
                    "config": cfg.to_dict(),
                    "attack": cfg.attack_name,
                    "adp_variant": cfg.ablation_variant,
                    "epsilon_act": result.epsilon_act,
                    "resolved_min_trigger_features": result.resolved_min_trigger_features,
                    "resolved_max_trigger_features": result.resolved_max_trigger_features,
                    "selected_candidate_rank": result.selected_candidate_rank,
                    "snapshot_source_run_dir": str(output_dir),
                    "trigger_optimization_skipped": False,
                },
            )
            trigger_snapshot_records.append(
                {
                    "step": step,
                    "candidate_rank": int(snapshot.get("candidate_rank", result.selected_candidate_rank or 0)),
                    "path": str(snapshot_path),
                }
            )
    append_history_csv(history_path, result.history)
    print(
        f"Trigger and history saved in {format_seconds(time.perf_counter() - artifact_start)}.",
        flush=True,
    )

    poison_start = time.perf_counter()
    # Threat-model poisoning after tau* has been selected.
    poisoned_train, poisoned_samples = construct_poisoned_dataset(
        x=x_train,
        y=y_train,
        mask=result.mask,
        values=result.values,
        target_label=args.target_label,
        poison_rate=args.poison_rate,
        source_only=not args.allow_target_poisoning,
        seed=args.random_state,
        min_clean_per_non_target_class=args.min_clean_source_per_class,
        min_clean_fraction_per_non_target_class=args.min_clean_source_fraction,
        poison_rate_base=args.poison_rate_base,
    )
    actual_poison_count = len(poisoned_samples)
    actual_poison_rate = actual_poison_count / max(int(x_train.shape[0]), 1)
    label_values, label_counts = torch.unique(poisoned_train.tensors[1], return_counts=True)
    poisoned_train_label_counts = {
        str(int(label.item())): int(count.item()) for label, count in zip(label_values, label_counts)
    }
    print(
        f"Effective poisoned samples: {actual_poison_count}/{int(x_train.shape[0])} "
        f"({actual_poison_rate:.6f}); train label counts={poisoned_train_label_counts}.",
        flush=True,
    )
    triggered_test = make_triggered_source_dataset(x_test, y_test, result.mask, result.values, args.target_label)
    source_test_indices = torch.where(y_test != args.target_label)[0]
    source_test_labels = y_test[source_test_indices]
    evaluation_labels = collect_label_values(
        y_train,
        y_test,
        target_label=args.target_label,
        num_classes=getattr(data_obj, "num_classes", None),
    )
    save_dataset_payload(
        payload_path,
        poisoned_trainset=poisoned_train,
        poisoned_samples=poisoned_samples,
        triggered_testset=triggered_test,
        triggered_source_indices=source_test_indices,
        triggered_source_original_labels=source_test_labels,
        dataset=args.dataset_name,
        model=args.model_name,
        requested_poison_rate=args.poison_rate,
        poison_rate_base=args.poison_rate_base,
        actual_poison_count=actual_poison_count,
        actual_poison_rate=actual_poison_rate,
        poisoned_train_label_counts=poisoned_train_label_counts,
        min_clean_source_per_class=args.min_clean_source_per_class,
        min_clean_source_fraction=args.min_clean_source_fraction,
    )
    print(
        f"Poisoned dataset construction/save completed in {format_seconds(time.perf_counter() - poison_start)}.",
        flush=True,
    )

    clean_eval_start = time.perf_counter()
    clean_accuracy_before = evaluate_core(clean_core, test_dataset, args.train_batch_size, device)
    source_clean_target_dataset = tensors_to_dataset(
        x_test[source_test_indices],
        torch.full_like(source_test_labels, args.target_label),
    )
    clean_source_target_rate_before = evaluate_core(
        clean_core,
        source_clean_target_dataset,
        args.train_batch_size,
        device,
    )
    clean_asr_eval = save_triggered_source_evaluation_outputs(
        clean_core,
        triggered_dataset=triggered_test,
        source_indices=source_test_indices,
        source_labels=source_test_labels,
        labels=evaluation_labels,
        target_label=args.target_label,
        feature_names=data_obj.feature_names,
        predictions_path=output_file(output_dir, args, "clean_triggered_source_predictions", ".csv"),
        attack_confusion_path=output_file(output_dir, args, "clean_triggered_source_confusion_matrix", ".csv"),
        source_confusion_path=output_file(
            output_dir, args, "clean_triggered_source_original_label_confusion_matrix", ".csv"
        ),
        batch_size=args.train_batch_size,
        device=device,
    )
    asr_before_final = clean_asr_eval["asr"]
    print(
        f"Pre-final clean evaluation completed in {format_seconds(time.perf_counter() - clean_eval_start)}.",
        flush=True,
    )
    candidate_summaries = result.candidate_summaries
    actual_trigger_feature_count = int((result.mask > 0.5).sum().item())
    final_summary = {
        "attack": cfg.attack_name,
        "adp_variant": cfg.ablation_variant,
        "dataset": args.dataset_name,
        "dataset_loader_name": getattr(data_obj, "dataset_name", args.dataset_name),
        "model": args.model_name,
        "target_label": args.target_label,
        "run_args": vars(args).copy(),
        "experiment_tag": args.experiment_tag,
        "trigger_path": str(trigger_path),
        "history_path": str(history_path),
        "trigger_snapshot_steps": snapshot_trigger_steps,
        "trigger_snapshot_paths": trigger_snapshot_records,
        "poisoned_payload_path": str(payload_path),
        "trigger_optimization_skipped": bool(args.resume_trigger_path),
        "resumed_from_trigger_path": None if trigger_source_path is None else str(trigger_source_path),
        "requested_poison_rate": args.poison_rate,
        "poison_rate_base": args.poison_rate_base,
        "actual_poison_count": actual_poison_count,
        "actual_poison_rate": actual_poison_rate,
        "poisoned_train_label_counts": poisoned_train_label_counts,
        "min_clean_source_per_class": args.min_clean_source_per_class,
        "min_clean_source_fraction": args.min_clean_source_fraction,
        "clean_model_loaded": clean_model_loaded,
        "clean_model_source": None if clean_model_source is None else str(clean_model_source),
        "candidate_summaries": candidate_summaries,
        "candidate_pool_size": args.num_candidates,
        "top_k": args.top_k,
        "resolved_min_trigger_features": result.resolved_min_trigger_features,
        "resolved_max_trigger_features": result.resolved_max_trigger_features,
        "actual_trigger_feature_count": actual_trigger_feature_count,
        "selected_candidate": selected_candidate_details(result, candidate_summaries),
        "selected_trigger": [
            {
                "index": int(idx),
                "name": data_obj.feature_names[int(idx)],
                "value": float(result.values[int(idx)]),
            }
            for idx in torch.where(result.mask > 0.5)[0]
        ],
        "epsilon_act": result.epsilon_act,
        "clean_accuracy_before_final_train": clean_accuracy_before,
        "asr_before_final_train": asr_before_final,
        "clean_source_target_rate_before_final_train": clean_source_target_rate_before,
        "asr_lift_before_final_train": asr_before_final - clean_source_target_rate_before,
        "asr_evaluation_dataset": "non-target test samples with the selected trigger applied and labels set to target_label",
        "metric_notes": {
            "history_attack_utility": (
                "Optimization proxy: difficulty-weighted target-label probability on the per-step "
                "inner-trained working model, usually with a soft trigger and mini-batch samples."
            ),
            "asr_before_final_train": (
                "Held-out triggered-source accuracy of the already trained clean model before final poisoned training."
            ),
            "asr": "Held-out triggered-source accuracy of the final poisoned model.",
        },
        "clean_triggered_source_predictions_path": clean_asr_eval["predictions_path"],
        "clean_triggered_source_confusion_matrix_path": clean_asr_eval["confusion_matrix_path"],
        "clean_triggered_source_original_label_confusion_matrix_path": clean_asr_eval[
            "original_label_confusion_matrix_path"
        ],
    }

    if not args.skip_final_train:
        final_train_start = time.perf_counter()
        print(
            f"Training final {args.model_name} model on ADP poisoned {args.dataset_name} dataset...",
            flush=True,
        )
        final_model_wrapper = train_adp_model(
            data_obj=data_obj,
            args=model_train_src_args,
            model_name=args.model_name,
            train_dataset=poisoned_train,
            val_dataset=test_dataset,
            epochs=args.final_epochs,
            device=device,
        )
        print(
            f"Final poisoned model training phase completed in "
            f"{format_seconds(time.perf_counter() - final_train_start)}.",
            flush=True,
        )
        final_eval_start = time.perf_counter()
        final_core = get_adp_core(final_model_wrapper, args.model_name, device)
        cda = evaluate_core(final_core, test_dataset, args.train_batch_size, device)
        final_asr_eval = save_triggered_source_evaluation_outputs(
            final_core,
            triggered_dataset=triggered_test,
            source_indices=source_test_indices,
            source_labels=source_test_labels,
            labels=evaluation_labels,
            target_label=args.target_label,
            feature_names=data_obj.feature_names,
            predictions_path=output_file(output_dir, args, "final_triggered_source_predictions", ".csv"),
            attack_confusion_path=output_file(output_dir, args, "final_triggered_source_confusion_matrix", ".csv"),
            source_confusion_path=output_file(
                output_dir, args, "final_triggered_source_original_label_confusion_matrix", ".csv"
            ),
            batch_size=args.train_batch_size,
            device=device,
        )
        asr = final_asr_eval["asr"]
        activation_layers = [
            part.strip()
            for part in str(args.layers_act or default_layer_names(args.model_name)).split(",")
            if part.strip()
        ]
        if result.epsilon_act is None:
            activation_reference = estimate_epsilon_act_details(
                clean_model=clean_core,
                x_reference=x_test,
                layer_names=activation_layers,
                beta_act=args.beta_act,
                repeats=args.reference_repeats,
                batch_size=args.reference_batch_size,
                device=device,
                seed=args.random_state,
            )
        else:
            activation_reference = {
                "epsilon_act": float(result.epsilon_act),
                "epsilon_act_definition": (
                    "ADP clean-model clean-clean activation boundary estimated during trigger optimization"
                ),
                "beta_act": float(args.beta_act),
                "reference_repeats": int(args.reference_repeats),
                "reference_batch_size": int(args.reference_batch_size),
                "layers_act": activation_layers,
                "seed": int(args.random_state),
                "source": "adp_optimizer",
            }
        # Final representation reporting. Paper difference: the clean side is
        # all held-out samples here, whereas Eq. (8) specifies clean target-class
        # records B_val_t.
        activation_metrics = {
            **activation_reference,
            **evaluate_d_act_details(
                poisoned_model=final_core,
                x_clean=x_test,
                x_triggered=triggered_test.tensors[0],
                layer_names=activation_layers,
                epsilon_act=activation_reference["epsilon_act"],
                batch_size=args.train_batch_size,
                device=device,
                repeats=1,
                denominator_eps=cfg.eps,
                seed=args.random_state,
            ),
        }
        final_model_path = output_file(output_dir, args, "final_poisoned_converted_model", ".pth")
        saved_final_model_path = save_model_wrapper(final_model_wrapper, final_model_path, args.model_name)
        print(
            f"Final evaluation and artifact save completed in "
            f"{format_seconds(time.perf_counter() - final_eval_start)}.",
            flush=True,
        )
        final_summary.update(
            {
                "final_model_path": str(saved_final_model_path),
                "cda": cda,
                "asr": asr,
                "epsilon_act": activation_metrics["epsilon_act"],
                "d_act": activation_metrics["d_act"],
                "d_act_norm": activation_metrics["d_act_norm"],
                "activation_metrics": activation_metrics,
                "final_triggered_source_predictions_path": final_asr_eval["predictions_path"],
                "final_triggered_source_confusion_matrix_path": final_asr_eval["confusion_matrix_path"],
                "final_triggered_source_original_label_confusion_matrix_path": final_asr_eval[
                    "original_label_confusion_matrix_path"
                ],
            }
        )

    summary_start = time.perf_counter()
    save_json(summary_path, final_summary)
    print(
        f"Summary saved in {format_seconds(time.perf_counter() - summary_start)}.",
        flush=True,
    )
    print(
        f"ADP run completed in {format_seconds(time.perf_counter() - run_start)}. Summary: {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
