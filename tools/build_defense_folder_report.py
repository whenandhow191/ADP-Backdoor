from __future__ import annotations

# Reporting support for the paper's robustness-under-defenses experiments; this
# file does not implement any of Figure 2's four ADP optimization modules.
import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.utils import get_column_letter

from build_defense_comparison_excel import (
    COMPARE_DIR,
    DEFAULT_RUN_DIRS,
    ROOT,
    apply_chart_font,
    auto_size_sheet,
    compact,
    defense_keys,
    defended,
    load_run,
    meta_for,
    nested,
    poison_rate_slug,
    pct,
    polish,
    reduction_pp,
    resolve_run_dir,
    row_baseline,
    safe_round,
    save_workbook_with_fallback,
    set_title,
    slug,
    strength_slug,
    target_label_slug,
    trigger_budget_slug,
    widths,
    write_table,
    METRIC_FIELDS,
)


def numeric(values: list[Any]) -> list[float]:
    return [value for value in values if isinstance(value, (int, float))]


def path_text(value: Any) -> Any:
    if not value:
        return value
    path = Path(str(value))
    try:
        if path.is_absolute() and path.is_relative_to(ROOT):
            return str(path.relative_to(ROOT))
    except ValueError:
        pass
    return str(value)


def metric_value(metric: str, value: Any) -> Any:
    if metric.endswith("ASR %") and isinstance(value, (int, float)):
        return pct(value)
    return compact(value)


def summarize_key_params(row: dict[str, Any] | None, key: str, limit: int = 4) -> str:
    if not row:
        return ""
    parts = []
    for metric, path in METRIC_FIELDS.get(key, []):
        value = nested(row, path)
        if value is None:
            continue
        shown = metric_value(metric, value)
        if isinstance(shown, float):
            shown = safe_round(shown)
        parts.append(f"{metric}: {shown}")
        if len(parts) >= limit:
            break
    return "; ".join(parts)


def run_title(run: dict[str, Any]) -> str:
    dataset = run.get("dataset") or "dataset"
    model = run.get("model") or "model"
    attack = run.get("attack") or run.get("label") or "attack"
    return f"{dataset} / {model} {attack} Defense Report"


def report_output_path(run: dict[str, Any], output_dir: Path) -> Path:
    dataset = slug(str(run.get("dataset") or "dataset"))
    model = slug(str(run.get("model") or "model"))
    attack = slug(
        str(
            (run.get("summary_data") or {}).get("attack")
            or run.get("attack")
            or run.get("label")
            or "attack"
        )
    )
    target = target_label_slug(run.get("target_label"))
    poison = poison_rate_slug(run.get("poison_rate"))
    budget = trigger_budget_slug(run.get("trigger_budget"), bool(run.get("trigger_budget_is_ratio")))
    strength = strength_slug(run.get("defense_strength") or run.get("requested_strength"))
    target_part = f"_{target}" if target else ""
    budget_part = f"_{budget}" if budget else ""
    experiment_tag = slug(str(run.get("experiment_tag"))) if run.get("experiment_tag") else None
    experiment_part = f"_{experiment_tag}" if experiment_tag else ""
    return output_dir / (
        f"{dataset}_{model}_{attack}{target_part}_{poison}{budget_part}"
        f"{experiment_part}_{strength}_defense_report.xlsx"
    )


def run_baseline_row(run: dict[str, Any]) -> dict[str, Any]:
    return {
        "Attack": run["label"],
        "Run folder": run["folder"],
        "Dataset": run.get("dataset"),
        "Model": run.get("model"),
        "Model space": run.get("model_space"),
        "Poison rate %": pct(run.get("poison_rate")),
        "Trigger budget": run.get("trigger_budget"),
        "Resolved min features": run.get("resolved_min_trigger_features"),
        "Resolved max features": run.get("resolved_max_trigger_features"),
        "Actual trigger features": run.get("actual_trigger_feature_count"),
        "Candidate pool size": run.get("candidate_pool_size"),
        "Top-K": run.get("top_k"),
        "Initial ASR %": pct(run.get("baseline_asr")),
        "Initial clean accuracy %": pct(run.get("baseline_cda")),
        "Target label": run.get("target_label"),
        "epsilon_act": run.get("epsilon_act"),
        "D_act": run.get("d_act"),
        "D_act_norm": run.get("d_act_norm"),
    }


def defense_result_rows(run: dict[str, Any], keys: list[str]) -> list[dict[str, Any]]:
    rows = []
    for key in keys:
        meta = meta_for(key)
        row = run["by_defense"].get(key)
        b_asr = row_baseline(run, row, "asr")
        b_cda = row_baseline(run, row, "cda")
        d_asr = defended(row, "asr")
        d_cda = defended(row, "cda")
        status = "missing" if row is None else str(row.get("status") or "ok")
        rows.append(
            {
                "Defense": meta["display"],
                "Key": key,
                "Family": meta["family"],
                "Status": status,
                "Initial ASR %": pct(b_asr),
                "Initial clean acc %": pct(b_cda),
                "Defended ASR %": pct(d_asr),
                "Defended clean acc %": pct(d_cda),
                "ASR reduction pp": reduction_pp(row, b_asr, d_asr, "asr"),
                "Clean acc change pp": reduction_pp(row, b_cda, d_cda, "cda"),
                "ASR retention %": pct(d_asr / b_asr) if isinstance(d_asr, (int, float)) and b_asr else None,
                "Important parameters": summarize_key_params(row, key),
                "Metric focus": meta["focus"],
            }
        )
    return rows


def parameter_rows(run: dict[str, Any], keys: list[str]) -> list[dict[str, Any]]:
    rows = []
    for key in keys:
        meta = meta_for(key)
        row = run["by_defense"].get(key)
        for metric, path in METRIC_FIELDS.get(key, []):
            value = nested(row, path)
            if value is None:
                continue
            rows.append(
                {
                    "Defense": meta["display"],
                    "Metric": metric,
                    "Value": metric_value(metric, value),
                    "Why this metric matters": meta["focus"],
                }
            )
    return rows


def source_rows(run: dict[str, Any], keys: list[str], strength: str, include_missing: bool) -> list[dict[str, Any]]:
    summary = run["summary_data"]
    rows = [
        {"Item": "Run folder", "Value": run["folder"], "Notes": "Result folder used for this report."},
        {"Item": "Requested strength", "Value": strength, "Notes": "Defense strength folder under defenses/<strength>; auto chooses the richest available folder."},
        {"Item": "Loaded strength", "Value": run.get("defense_strength"), "Notes": "Actual defense strength folder used as the metric source."},
        {"Item": "Summary JSON", "Value": path_text(run.get("summary_path")), "Notes": "Original attack and poisoned-model summary."},
        {"Item": "Defense summary source", "Value": run.get("defense_summary_source"), "Notes": "Individual defense_summary.json files are preferred over aggregate defense_results_summary.json."},
        {"Item": "Defense summary folder/file", "Value": path_text(run.get("defense_summary_path")), "Notes": "Source location for post-defense metrics."},
        {"Item": "Available defenses", "Value": ", ".join(run.get("available_defenses", [])), "Notes": "Canonical defense keys discovered in defense summaries."},
        {"Item": "Included defenses", "Value": ", ".join(keys), "Notes": "Rows included in this workbook."},
        {"Item": "Missing defense policy", "Value": "show known defenses" if include_missing else "only present defenses", "Notes": "Controls whether missing standard defenses are kept as placeholder rows."},
        {"Item": "Trigger budget", "Value": run.get("trigger_budget"), "Notes": "Feature budget requested by the attack; values below 1 are ratios."},
        {"Item": "Resolved minimum trigger features", "Value": run.get("resolved_min_trigger_features"), "Notes": "Minimum candidate trigger size after resolving the configured budget rule."},
        {"Item": "Resolved maximum trigger features", "Value": run.get("resolved_max_trigger_features"), "Notes": "Maximum candidate trigger size after resolving the configured budget."},
        {"Item": "Actual trigger features", "Value": run.get("actual_trigger_feature_count"), "Notes": "Number of features selected by the final hard trigger."},
        {"Item": "Candidate pool size", "Value": run.get("candidate_pool_size"), "Notes": "Number M of Stage-0 candidates generated."},
        {"Item": "Top-K", "Value": run.get("top_k"), "Notes": "Number K of Stage-0 candidates retained for Stage 1."},
        {"Item": "Trigger path", "Value": path_text(summary.get("trigger_path")), "Notes": "Original trigger artifact from attack summary, when available."},
        {"Item": "Poisoned payload path", "Value": path_text(summary.get("poisoned_payload_path")), "Notes": "Original poisoned payload artifact, when available."},
        {"Item": "Final poisoned model path", "Value": path_text(summary.get("final_model_path")), "Notes": "Model evaluated before defenses, when available."},
        {"Item": "epsilon_act", "Value": run.get("epsilon_act"), "Notes": "Clean-model clean-clean activation-distribution upper boundary."},
        {"Item": "D_act", "Value": run.get("d_act"), "Notes": "Activation-distribution discrepancy between clean and triggered inputs on the final poisoned model."},
        {"Item": "D_act_norm", "Value": run.get("d_act_norm"), "Notes": "D_act / (epsilon_act + denominator epsilon)."},
        {"Item": "ASR evaluation dataset", "Value": summary.get("asr_evaluation_dataset"), "Notes": "Description from original summary."},
    ]
    for key in keys:
        meta = meta_for(key)
        row = run["by_defense"].get(key)
        rows.append(
            {
                "Item": f"{meta['display']} paper",
                "Value": meta.get("paper"),
                "Notes": meta.get("url"),
            }
        )
        if row:
            rows.append(
                {
                    "Item": f"{meta['display']} defended model",
                    "Value": path_text(nested(row, ["details", "defended_model_path"])),
                    "Notes": "Defense output model path, when the method writes one.",
                }
            )
    return rows


def kpi_rows(run: dict[str, Any], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    asrs = numeric([row.get("Defended ASR %") for row in rows])
    cdas = numeric([row.get("Defended clean acc %") for row in rows])
    reductions = numeric([row.get("ASR reduction pp") for row in rows])
    clean_changes = numeric([row.get("Clean acc change pp") for row in rows])
    valid_asr_rows = [row for row in rows if isinstance(row.get("Defended ASR %"), (int, float))]
    valid_cda_rows = [row for row in rows if isinstance(row.get("Defended clean acc %"), (int, float))]
    best_asr = min(valid_asr_rows, key=lambda row: row["Defended ASR %"]) if valid_asr_rows else None
    best_clean = max(valid_cda_rows, key=lambda row: row["Defended clean acc %"]) if valid_cda_rows else None
    return [
        {
            "Attack": run["label"],
            "Available defenses": len(run.get("available_defenses", [])),
            "Avg defended ASR %": mean(asrs) if asrs else None,
            "Avg defended clean acc %": mean(cdas) if cdas else None,
            "Avg ASR reduction pp": mean(reductions) if reductions else None,
            "Avg clean acc change pp": mean(clean_changes) if clean_changes else None,
            "Best defense by lowest ASR": best_asr["Defense"] if best_asr else None,
            "Best defended ASR %": best_asr["Defended ASR %"] if best_asr else None,
            "Best clean-acc defense": best_clean["Defense"] if best_clean else None,
            "Best defended clean acc %": best_clean["Defended clean acc %"] if best_clean else None,
        }
    ]


def build_report_workbook(
    run: dict[str, Any],
    keys: list[str],
    strength: str,
    include_missing: bool,
    output: Path,
) -> dict[str, Any]:
    defense_rows = defense_result_rows(run, keys)
    params = parameter_rows(run, keys)
    sources = source_rows(run, keys, strength, include_missing)

    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    set_title(ws, run_title(run), 13)

    baseline_headers = [
        "Attack",
        "Run folder",
        "Dataset",
        "Model",
        "Model space",
        "Poison rate %",
        "Trigger budget",
        "Resolved min features",
        "Resolved max features",
        "Actual trigger features",
        "Candidate pool size",
        "Top-K",
        "Initial ASR %",
        "Initial clean accuracy %",
        "Target label",
        "epsilon_act",
        "D_act",
        "D_act_norm",
    ]
    write_table(
        ws,
        3,
        1,
        baseline_headers,
        [run_baseline_row(run)],
        "AttackInfoTable",
        "TableStyleMedium9",
        header_size=14,
        data_size=14,
        header_height=42,
        data_height=42,
    )

    kpi_headers = [
        "Attack",
        "Available defenses",
        "Avg defended ASR %",
        "Avg defended clean acc %",
        "Avg ASR reduction pp",
        "Avg clean acc change pp",
        "Best defense by lowest ASR",
        "Best defended ASR %",
        "Best clean-acc defense",
        "Best defended clean acc %",
    ]
    write_table(
        ws,
        7,
        1,
        kpi_headers,
        kpi_rows(run, defense_rows),
        "RunKpiTable",
        "TableStyleMedium4",
        header_size=14,
        data_size=14,
        header_height=44,
        data_height=28,
    )

    chart_headers = ["Defense", "Defended ASR %", "Defended clean acc %", "ASR reduction pp", "Clean acc change pp"]
    chart_rows = [{header: row.get(header) for header in chart_headers} for row in defense_rows]
    write_table(
        ws,
        11,
        1,
        chart_headers,
        chart_rows,
        "RunChartData",
        "TableStyleMedium2",
        header_size=14,
        data_size=14,
        header_height=42,
        data_height=23,
    )
    if chart_rows:
        last_chart_row = 11 + len(chart_rows)
        bar = BarChart()
        bar.title = "Defended ASR by Defense"
        bar.y_axis.title = "ASR (%)"
        bar.y_axis.scaling.min = 0
        bar.y_axis.scaling.max = 100
        bar.add_data(Reference(ws, min_col=2, max_col=2, min_row=11, max_row=last_chart_row), titles_from_data=True)
        bar.set_categories(Reference(ws, min_col=1, min_row=12, max_row=last_chart_row))
        bar.height = 7.6
        bar.width = 15
        apply_chart_font(bar)
        ws.add_chart(bar, "A22")

        line = LineChart()
        line.title = "Defended Clean Accuracy"
        line.y_axis.title = "Clean accuracy (%)"
        line.y_axis.scaling.min = 75
        line.y_axis.scaling.max = 90
        line.add_data(Reference(ws, min_col=3, max_col=3, min_row=11, max_row=last_chart_row), titles_from_data=True)
        line.set_categories(Reference(ws, min_col=1, min_row=12, max_row=last_chart_row))
        line.height = 7.6
        line.width = 15
        apply_chart_font(line)
        ws.add_chart(line, "F22")

    widths(ws, {"A": 24, "B": 38, "C": 18, "D": 18, "E": 18, "F": 18, "G": 18, "H": 22, "I": 24, "J": 18, "K": 18, "L": 18, "M": 18})
    auto_size_sheet(
        ws,
        min_widths={"A": 20, "B": 34, "C": 16, "D": 16, "E": 16, "F": 17, "G": 20, "H": 22, "I": 18, "J": 22},
        max_widths={"A": 28, "B": 46, "C": 22, "D": 22, "E": 22, "F": 22, "G": 28, "H": 30, "I": 28, "J": 30},
        header_rows={3, 7, 11},
        data_min_height=24,
        header_min_height=44,
    )
    ws.row_dimensions[1].height = 30
    ws.row_dimensions[2].height = 18
    ws.row_dimensions[6].height = 18
    ws.row_dimensions[10].height = 18
    polish(ws, None)

    ws2 = wb.create_sheet("Defense_Results")
    set_title(ws2, "Defense Results", 13)
    result_headers = [
        "Defense",
        "Key",
        "Family",
        "Status",
        "Initial ASR %",
        "Initial clean acc %",
        "Defended ASR %",
        "Defended clean acc %",
        "ASR reduction pp",
        "Clean acc change pp",
        "ASR retention %",
        "Important parameters",
        "Metric focus",
    ]
    last, _ = write_table(
        ws2,
        3,
        1,
        result_headers,
        defense_rows,
        "DefenseResultsTable",
        "TableStyleMedium2",
        header_size=14,
        data_size=13,
        header_height=48,
        data_height=42,
    )
    for col_idx in [7, 9, 11]:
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
            "B": 10,
            "C": 28,
            "D": 12,
            "E": 18,
            "F": 20,
            "G": 18,
            "H": 20,
            "I": 19,
            "J": 19,
            "K": 18,
            "L": 46,
            "M": 46,
        },
    )
    auto_size_sheet(
        ws2,
        min_widths={"A": 20, "B": 9, "C": 24, "D": 10, "E": 16, "F": 18, "G": 17, "H": 18, "I": 18, "J": 18, "K": 17, "L": 42, "M": 42},
        max_widths={"A": 28, "B": 12, "C": 34, "D": 14, "E": 22, "F": 24, "G": 22, "H": 24, "I": 24, "J": 24, "K": 24, "L": 58, "M": 58},
        header_rows={3},
        data_min_height=36,
        header_min_height=48,
    )
    ws2.row_dimensions[1].height = 30
    ws2.row_dimensions[2].height = 18
    ws2.row_dimensions[3].height = 52
    polish(ws2, "A4")

    ws3 = wb.create_sheet("Important_Params")
    set_title(ws3, "Defense-Specific Indicators", 4)
    param_headers = ["Defense", "Metric", "Value", "Why this metric matters"]
    write_table(
        ws3,
        3,
        1,
        param_headers,
        params,
        "ImportantParamsTable",
        "TableStyleMedium7",
        header_size=14,
        data_size=13,
        header_height=42,
        data_height=31,
    )
    widths(ws3, {"A": 24, "B": 38, "C": 24, "D": 66})
    auto_size_sheet(
        ws3,
        min_widths={"A": 22, "B": 34, "C": 20, "D": 60},
        max_widths={"A": 30, "B": 46, "C": 30, "D": 76},
        header_rows={3},
        data_min_height=34,
        header_min_height=44,
    )
    ws3.row_dimensions[1].height = 30
    ws3.row_dimensions[2].height = 18
    polish(ws3, "A4")

    ws4 = wb.create_sheet("Source_Notes")
    set_title(ws4, "Source Notes and Definitions", 3)
    write_table(
        ws4,
        3,
        1,
        ["Item", "Value", "Notes"],
        sources,
        "FolderSourceNotesTable",
        "TableStyleMedium3",
        header_size=16,
        data_size=13,
        header_height=28,
        data_height=24,
    )
    widths(ws4, {"A": 34, "B": 76, "C": 54})
    auto_size_sheet(
        ws4,
        min_widths={"A": 30, "B": 70, "C": 48},
        max_widths={"A": 42, "B": 92, "C": 68},
        header_rows={3},
        data_min_height=26,
        header_min_height=32,
    )
    ws4.row_dimensions[1].height = 30
    ws4.row_dimensions[2].height = 18
    polish(ws4, "A4")

    output = save_workbook_with_fallback(wb, output)

    check = load_workbook(output, data_only=False)
    required = {"Summary", "Defense_Results", "Important_Params", "Source_Notes"}
    missing_sheets = required - set(check.sheetnames)
    if missing_sheets:
        raise RuntimeError(f"Missing sheets after save: {missing_sheets}")
    if check["Defense_Results"].max_row - 3 != len(keys):
        raise RuntimeError("Defense_Results row count does not match selected defenses.")

    return {
        "output": str(output),
        "sheets": check.sheetnames,
        "defense_rows": len(keys),
        "parameter_rows": len(params),
        "available_defenses": run.get("available_defenses", []),
        "defense_summary_source": run.get("defense_summary_source"),
        "defense_strength": run.get("defense_strength"),
        "missing_defenses": [key for key in keys if key not in run["by_defense"]],
    }


def resolve_output_dir(raw: Path) -> Path:
    if raw.is_absolute():
        return raw.resolve()
    return (ROOT / raw).resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build one ADP defense report Excel workbook per result directory.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "run_dirs",
        nargs="*",
        help="One or more ADP result folders.",
    )
    parser.add_argument(
        "--labels",
        nargs="*",
        help="Optional display labels. Count must match run_dirs when provided.",
    )
    parser.add_argument(
        "--strength",
        default="strong",
        choices=["strong", "medium", "weak", "auto"],
        help="Defense strength folder to read under defenses/<strength>; use auto to choose the richest summary.",
    )
    parser.add_argument(
        "--defenses",
        help="Comma-separated defense keys to include, for example ss,pruning,nc. Defaults to all known defenses plus extras.",
    )
    parser.add_argument(
        "--only-present",
        action="store_true",
        help="Only include defenses present in each result folder.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=COMPARE_DIR,
        help="Directory where the per-folder report workbooks are written.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    raw_dirs = args.run_dirs or DEFAULT_RUN_DIRS
    if args.labels and len(args.labels) != len(raw_dirs):
        parser.error("--labels must have the same count as run_dirs.")

    run_dirs = [resolve_run_dir(raw) for raw in raw_dirs]
    labels = args.labels or [None] * len(run_dirs)
    output_dir = resolve_output_dir(args.output_dir)
    selected = [item.strip() for item in args.defenses.split(",") if item.strip()] if args.defenses else None
    results = []

    for run_dir, label in zip(run_dirs, labels):
        run = load_run(run_dir, args.strength, label)
        keys = defense_keys(
            [run],
            include_missing=not args.only_present,
            selected=selected,
        )
        output = report_output_path(run, output_dir).resolve()
        results.append(build_report_workbook(run, keys, args.strength, not args.only_present, output))

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
