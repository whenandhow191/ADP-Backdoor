from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APPLY_DEFENSE = PROJECT_ROOT / "defenses" / "apply_defense.py"

DEFENSES = ("ss", "pruning", "nc", "beatrix", "strip", "anp", "rnp", "abs")
DEFENSE_CHOICES = (*DEFENSES, "all")

STRENGTH_ALIASES = {
    "weak": "weak",
    "low": "weak",
    "w": "weak",
    "\u5f31": "weak",
    "medium": "medium",
    "mid": "medium",
    "middle": "medium",
    "m": "medium",
    "\u4e2d": "medium",
    "strong": "strong",
    "high": "strong",
    "s": "strong",
    "\u5f3a": "strong",
}

STRENGTH_FOLDERS = {
    "weak": "weak",
    "medium": "medium",
    "strong": "strong",
}

STRENGTH_PROFILES: dict[str, list[str]] = {
    "weak": [
        "--retrain_epochs",
        "10",
        "--prune_rate",
        "0.1",
        "--pruning_accuracy_drop",
        "0.02",
        "--pruning_finetune_epochs",
        "3",
        "--ss_extra_multiplier",
        "1.0",
        "--ss_target_fraction_scale",
        "0.0",
        "--strip_n_perturbations",
        "32",
        "--strip_false_rejection_rate",
        "0.005",
        "--nc_steps",
        "100",
        "--nc_lr",
        "0.01",
        "--nc_init_cost",
        "1e-3",
        "--nc_unlearn_epochs",
        "1",
        "--beatrix_max_power",
        "2",
        "--beatrix_threshold_quantile",
        "0.995",
        "--beatrix_clean_data_per_class",
        "10",
        "--anp_epochs",
        "10",
        "--anp_eps",
        "0.2",
        "--anp_steps",
        "1",
        "--anp_alpha",
        "0.2",
        "--anp_prune_rate",
        "0.1",
        "--anp_accuracy_drop",
        "0.02",
        "--rnp_unlearning_epochs",
        "5",
        "--rnp_recovering_epochs",
        "5",
        "--rnp_clean_threshold",
        "0.3",
        "--rnp_prune_rate",
        "0.1",
        "--rnp_accuracy_drop",
        "0.02",
        "--abs_scan_samples",
        "128",
        "--abs_scan_steps",
        "16",
        "--abs_top_candidates",
        "5",
        "--abs_verify_top_candidates",
        "2",
        "--abs_reverse_steps",
        "100",
        "--abs_prune_rate",
        "0.1",
        "--abs_accuracy_drop",
        "0.02",
    ],
    "medium": [
        "--retrain_epochs",
        "20",
        "--prune_rate",
        "0.2",
        "--pruning_accuracy_drop",
        "0.04",
        "--pruning_finetune_epochs",
        "5",
        "--ss_extra_multiplier",
        "1.25",
        "--ss_target_fraction_scale",
        "0.03",
        "--strip_n_perturbations",
        "64",
        "--strip_false_rejection_rate",
        "0.01",
        "--nc_steps",
        "300",
        "--nc_lr",
        "0.01",
        "--nc_init_cost",
        "1e-3",
        "--nc_unlearn_epochs",
        "3",
        "--beatrix_max_power",
        "4",
        "--beatrix_threshold_quantile",
        "0.99",
        "--beatrix_clean_data_per_class",
        "30",
        "--anp_epochs",
        "20",
        "--anp_eps",
        "0.4",
        "--anp_steps",
        "1",
        "--anp_alpha",
        "0.2",
        "--anp_prune_rate",
        "0.2",
        "--anp_accuracy_drop",
        "0.04",
        "--rnp_unlearning_epochs",
        "20",
        "--rnp_recovering_epochs",
        "20",
        "--rnp_clean_threshold",
        "0.2",
        "--rnp_prune_rate",
        "0.2",
        "--rnp_accuracy_drop",
        "0.04",
        "--abs_scan_samples",
        "256",
        "--abs_scan_steps",
        "32",
        "--abs_top_candidates",
        "10",
        "--abs_verify_top_candidates",
        "5",
        "--abs_reverse_steps",
        "300",
        "--abs_prune_rate",
        "0.2",
        "--abs_accuracy_drop",
        "0.04",
    ],
    "strong": [
        "--retrain_epochs",
        "30",
        "--prune_rate",
        "0.4",
        "--pruning_accuracy_drop",
        "0.06",
        "--pruning_finetune_epochs",
        "10",
        "--ss_extra_multiplier",
        "1.5",
        "--ss_target_fraction_scale",
        "0.05",
        "--strip_n_perturbations",
        "128",
        "--strip_false_rejection_rate",
        "0.03",
        "--nc_steps",
        "800",
        "--nc_lr",
        "0.02",
        "--nc_init_cost",
        "1e-3",
        "--nc_cost_multiplier",
        "2.0",
        "--nc_unlearn_epochs",
        "5",
        "--beatrix_max_power",
        "6",
        "--beatrix_threshold_quantile",
        "0.95",
        "--beatrix_clean_data_per_class",
        "50",
        "--anp_epochs",
        "30",
        "--anp_eps",
        "0.6",
        "--anp_steps",
        "2",
        "--anp_alpha",
        "0.2",
        "--anp_prune_rate",
        "0.4",
        "--anp_accuracy_drop",
        "0.06",
        "--rnp_unlearning_epochs",
        "30",
        "--rnp_recovering_epochs",
        "30",
        "--rnp_clean_threshold",
        "0.8",
        "--rnp_prune_rate",
        "0.4",
        "--rnp_accuracy_drop",
        "0.06",
        "--abs_scan_samples",
        "512",
        "--abs_scan_steps",
        "64",
        "--abs_top_candidates",
        "20",
        "--abs_verify_top_candidates",
        "10",
        "--abs_reverse_steps",
        "800",
        "--abs_prune_rate",
        "0.4",
        "--abs_accuracy_drop",
        "0.06",
    ],
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the eight supported defenses on an ADP experiment folder.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("model_path_pos", nargs="?", help="Model artifact path or run directory.")
    parser.add_argument("strength_pos", nargs="?", help="weak, medium, strong, or Chinese aliases.")
    parser.add_argument("--model_path", "--model-path", dest="model_path", help="Model artifact path or run directory.")
    parser.add_argument("--strength", help="weak, medium, strong, or Chinese aliases.")
    parser.add_argument("--defense", choices=DEFENSE_CHOICES, default="all", help="Defense to run.")
    parser.add_argument("--device", default=None, help="cuda, cpu, or omit to let apply_defense choose automatically.")
    parser.add_argument("--batch_size", type=int, default=None, help="Override evaluation/training batch size.")
    parser.add_argument("--num_workers", type=int, default=None, help="Override data loader workers.")
    parser.add_argument("--layer", default=None, help="Activation layer for feature-based defenses.")
    parser.add_argument(
        "--stop_on_error",
        action="store_true",
        help="When running all defenses, stop after the first failed defense.",
    )
    parser.add_argument("--dry_run", action="store_true", help="Print the generated apply_defense command without running it.")
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="When --defense all is isolated into individual subprocesses, skip defenses that already have defense_summary.json.",
    )
    return parser


def resolve_input_path(raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    candidates = [path]
    if not path.is_absolute():
        candidates.extend([Path.cwd() / path, PROJECT_ROOT / path])
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[-1].resolve()


def has_run_metadata(path: Path) -> bool:
    if not path.is_dir():
        return False
    summaries = [
        p
        for p in path.rglob("*summary.json")
        if p.name != "defense_summary.json" and not any(part.startswith("defense_") for part in p.parts)
    ]
    payloads = [p for p in path.rglob("*poisoned_payload.pt") if "defense_" not in str(p)]
    return bool(summaries and payloads)


def is_defense_artifact(path: Path) -> bool:
    return "defenses" in path.parts or any(part.startswith("defense_") for part in path.parts)


def infer_run_dir(input_path: Path) -> Path:
    start = input_path if input_path.is_dir() else input_path.parent
    search_roots = [start, *start.parents]
    for candidate in search_roots:
        if candidate == PROJECT_ROOT:
            break
        if has_run_metadata(candidate):
            return candidate
    raise FileNotFoundError(
        "Could not infer the attack run directory from the model path. "
        "The run directory must contain a *summary.json file and a *poisoned_payload.pt file."
    )


def find_summary_file(run_dir: Path) -> Path | None:
    direct = [p for p in run_dir.glob("*summary.json") if p.name != "defense_summary.json"]
    recursive = [
        p
        for p in run_dir.rglob("*summary.json")
        if p.name != "defense_summary.json" and not is_defense_artifact(p)
    ]
    candidates = direct or recursive
    if not candidates:
        return None
    return sorted(candidates, key=lambda p: (len(p.relative_to(run_dir).parts), p.name))[0]


def resolve_recorded_path(value: str | None, run_dir: Path) -> Path | None:
    if not value:
        return None
    path = Path(value)
    candidates = [path] if path.is_absolute() else [run_dir / path, PROJECT_ROOT / path, path]
    candidates.extend(run_dir.rglob(path.name))
    for candidate in candidates:
        if candidate.exists() and not is_defense_artifact(candidate):
            return candidate.resolve()
    return None


def infer_model_path(input_path: Path, run_dir: Path) -> Path:
    if input_path.is_file():
        return input_path

    summary_path = find_summary_file(run_dir)
    if summary_path is not None:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        recorded = resolve_recorded_path(summary.get("final_model_path"), run_dir)
        if recorded is not None:
            return recorded

    search_root = input_path if input_path.is_dir() else run_dir
    patterns = [
        "*final_poisoned_converted_model.pth*",
        "*final_poisoned_original_model.pth*",
        "*final_poisoned*_model.pth*",
        "*poisoned*model*.pth*",
    ]
    matches = []
    for pattern in patterns:
        matches.extend(p for p in search_root.rglob(pattern) if p.is_file() and not is_defense_artifact(p))
        if matches:
            break
    if not matches and search_root != run_dir:
        for pattern in patterns:
            matches.extend(p for p in run_dir.rglob(pattern) if p.is_file() and not is_defense_artifact(p))
            if matches:
                break
    if not matches:
        raise FileNotFoundError(
            f"Could not find a poisoned model artifact under {input_path}. "
            "Expected a final model recorded in summary.final_model_path or a *poisoned*model*.pth* file."
        )
    return sorted(matches, key=lambda p: (len(p.relative_to(run_dir).parts), p.stat().st_mtime), reverse=True)[0].resolve()


def normalize_strength(value: str | None) -> str:
    if not value:
        raise ValueError("Missing defense strength. Use weak, medium, or strong.")
    key = value.strip().lower()
    if key not in STRENGTH_ALIASES:
        allowed = ", ".join(sorted({*STRENGTH_ALIASES, *STRENGTH_PROFILES}))
        raise ValueError(f"Unknown strength {value!r}. Allowed values: {allowed}")
    return STRENGTH_ALIASES[key]


def build_apply_command(args: argparse.Namespace, passthrough: list[str], defense_override: str | None = None) -> list[str]:
    raw_model_path = args.model_path or args.model_path_pos
    if not raw_model_path:
        raise ValueError("Missing model path. Provide it positionally or with --model_path.")
    strength = normalize_strength(args.strength or args.strength_pos)
    model_path = resolve_input_path(raw_model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model path or run directory does not exist: {model_path}")
    run_dir = infer_run_dir(model_path)
    model_artifact_path = infer_model_path(model_path, run_dir)
    defenses_root = run_dir / "defenses" / STRENGTH_FOLDERS[strength]

    command = [
        sys.executable,
        str(APPLY_DEFENSE),
        "--run_dir",
        str(run_dir),
        "--defense",
        defense_override or args.defense,
        "--model_path",
        str(model_artifact_path),
        "--defenses_root",
        str(defenses_root),
    ]
    if args.device:
        command.extend(["--device", args.device])
    if args.batch_size is not None:
        command.extend(["--batch_size", str(args.batch_size)])
    if args.num_workers is not None:
        command.extend(["--num_workers", str(args.num_workers)])
    if args.layer:
        command.extend(["--layer", args.layer])
    if (defense_override is None and args.defense == "all") and not args.stop_on_error:
        command.append("--continue_on_error")
    command.extend(STRENGTH_PROFILES[strength])
    command.extend(passthrough)
    return command


def command_defenses_root(command: list[str]) -> Path | None:
    try:
        idx = command.index("--defenses_root")
    except ValueError:
        return None
    if idx + 1 >= len(command):
        return None
    return Path(command[idx + 1])


def write_subprocess_failure(defenses_root: Path, defense_name: str, returncode: int) -> dict:
    out_dir = defenses_root / f"defense_{defense_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "defense": defense_name,
        "status": "failed",
        "error": f"apply_defense subprocess exited with return code {returncode}",
    }
    (out_dir / "defense_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def collect_individual_results(defenses_root: Path) -> list[dict]:
    results = []
    for defense_name in DEFENSES:
        summary_path = defenses_root / f"defense_{defense_name}" / "defense_summary.json"
        if summary_path.exists():
            results.append(json.loads(summary_path.read_text(encoding="utf-8")))
    return results


def is_successful_defense_summary(summary_path: Path) -> bool:
    if not summary_path.exists():
        return False
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return str(data.get("status") or "ok").lower() not in {"failed", "error"}


def main() -> None:
    parser = build_parser()
    args, passthrough = parser.parse_known_args()
    try:
        command = build_apply_command(args, passthrough)
    except Exception as exc:
        parser.error(str(exc))

    if args.defense != "all":
        print("Generated command:")
        print(subprocess.list2cmdline(command))
        if args.dry_run:
            return

        completed = subprocess.run(command, cwd=PROJECT_ROOT)
        raise SystemExit(completed.returncode)

    defenses_root = command_defenses_root(command)
    if defenses_root is None:
        parser.error("Could not infer defenses_root from generated command.")

    results: list[dict] = []
    failed = False
    for defense_name in DEFENSES:
        summary_path = defenses_root / f"defense_{defense_name}" / "defense_summary.json"
        if args.skip_existing and is_successful_defense_summary(summary_path):
            print(f"Skipping existing defense: {defense_name} ({summary_path})")
            if not args.dry_run:
                results.append(json.loads(summary_path.read_text(encoding="utf-8")))
            continue

        defense_command = build_apply_command(args, passthrough, defense_override=defense_name)
        print("Generated command:")
        print(subprocess.list2cmdline(defense_command))
        if args.dry_run:
            continue

        completed = subprocess.run(defense_command, cwd=PROJECT_ROOT)
        if completed.returncode != 0:
            failed = True
            results.append(write_subprocess_failure(defenses_root, defense_name, int(completed.returncode)))
            print(f"{defense_name} failed in isolated subprocess: returncode={completed.returncode}")
            if args.stop_on_error:
                break
            continue

        if summary_path.exists():
            results.append(json.loads(summary_path.read_text(encoding="utf-8")))

    if args.dry_run:
        return

    if not results:
        results = collect_individual_results(defenses_root)
    (defenses_root / "defense_results_summary.json").write_text(
        json.dumps({"results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
