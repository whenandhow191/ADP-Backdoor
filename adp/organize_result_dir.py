from __future__ import annotations

# Post-run artifact organization only; this module is outside the four Method
# modules and does not participate in trigger or victim-model optimization.
import argparse
import json
from pathlib import Path
from typing import Any


def group_for_file(path: Path) -> str | None:
    name = path.name
    stem = path.stem
    if "predictions" in stem or "confusion_matrix" in stem:
        return "evaluations"
    if name.endswith("adp_trigger.pt"):
        return "triggers"
    if name.endswith("poisoned_payload.pt"):
        return "payloads"
    if "final_poisoned_converted" in name and (".pth" in name or name.endswith(".zip")):
        return "models"
    if name.endswith("summary.json") or name.endswith("history.csv"):
        return "metrics"
    return None


def replace_path_strings(value: Any, moved_by_name: dict[str, Path]) -> Any:
    if isinstance(value, dict):
        return {key: replace_path_strings(item, moved_by_name) for key, item in value.items()}
    if isinstance(value, list):
        return [replace_path_strings(item, moved_by_name) for item in value]
    if isinstance(value, str):
        path = Path(value)
        replacement = moved_by_name.get(path.name)
        if replacement is not None:
            return str(replacement)
    return value


def update_summaries(run_dir: Path, moved_by_name: dict[str, Path], dry_run: bool) -> list[Path]:
    updated = []
    for summary_path in run_dir.rglob("*summary.json"):
        if "defense_" in str(summary_path):
            continue
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        new_data = replace_path_strings(data, moved_by_name)
        if new_data != data:
            updated.append(summary_path)
            if not dry_run:
                summary_path.write_text(json.dumps(new_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return updated


def organize_run_dir(run_dir: Path, dry_run: bool) -> tuple[list[tuple[Path, Path]], list[Path]]:
    run_dir = run_dir.resolve()
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)
    if not run_dir.is_dir():
        raise NotADirectoryError(run_dir)

    moves: list[tuple[Path, Path]] = []
    moved_by_name: dict[str, Path] = {}
    for path in sorted(run_dir.iterdir()):
        if not path.is_file():
            continue
        group = group_for_file(path)
        if group is None:
            continue
        target = run_dir / group / path.name
        moves.append((path, target))
        moved_by_name[path.name] = target.resolve()
        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise FileExistsError(f"Target already exists: {target}")
            path.replace(target)

    updated = update_summaries(run_dir, moved_by_name, dry_run)
    return moves, updated


def main() -> None:
    parser = argparse.ArgumentParser(description="Group files inside one ADP result directory.")
    parser.add_argument("--run_dir", required=True, help="Result directory to organize.")
    parser.add_argument("--dry_run", action="store_true", help="Show planned moves without changing files.")
    args = parser.parse_args()

    moves, updated = organize_run_dir(Path(args.run_dir), dry_run=args.dry_run)
    action = "Would move" if args.dry_run else "Moved"
    for src, dst in moves:
        print(f"{action}: {src} -> {dst}")
    summary_action = "Would update" if args.dry_run else "Updated"
    for path in updated:
        print(f"{summary_action}: {path}")
    if not moves and not updated:
        print("Nothing to organize.")


if __name__ == "__main__":
    main()
