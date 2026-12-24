"""Aggregate independent-seed evaluation reports into paper-ready statistics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t

from src.engine.metrics import METRICS_VERSION
from src.engine.reporting import json_safe, write_report

METRICS = {
    "detection": (
        "auroc", "average_precision", "eer",
        "balanced_accuracy_at_validation_threshold",
        "sensitivity_at_validation_threshold",
        "specificity_at_validation_threshold",
    ),
    "pseudo_forgery": (
        "severity_mae", "severity_pearson_r",
        "attribution_micro_iou_at_0_5", "attribution_average_precision",
        "visual_temporal_top4_iou", "visual_temporal_precision_at_4",
        "visual_region_accuracy",
    ),
    "efficiency": (
        "params_m", "flops_g", "latency_ms_median", "latency_ms_p95",
        "peak_memory_mb",
    ),
}


def summarize_values(values: list[float | None]) -> dict[str, float | int]:
    """Sample mean/SD and a two-sided 95% Student-t confidence interval."""
    finite = np.asarray([value for value in values if value is not None and math.isfinite(value)])
    if not finite.size:
        return {"n": 0, "mean": None, "sd": None,
                "ci95_low": None, "ci95_high": None}
    mean = float(finite.mean())
    if finite.size == 1:
        return {"n": 1, "mean": mean, "sd": None,
                "ci95_low": None, "ci95_high": None}
    sd = float(finite.std(ddof=1))
    half_width = float(
        t.ppf(0.975, df=finite.size - 1) * sd / np.sqrt(finite.size))
    return {"n": int(finite.size), "mean": mean, "sd": sd,
            "ci95_low": mean - half_width, "ci95_high": mean + half_width}


def summarize_reports(paths: list[Path], expected_runs: int = 3) -> dict:
    def reject_constant(value):
        raise ValueError(f"non-standard JSON constant: {value}")
    reports = [json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
               for path in paths]
    if not reports:
        raise ValueError("at least one evaluation report is required")
    if len(reports) != expected_runs:
        raise ValueError(
            f"expected {expected_runs} evaluation reports, found {len(reports)}")
    seeds = [report["seed"] for report in reports]
    if len(set(seeds)) != len(seeds):
        raise ValueError("evaluation reports must use distinct seeds")
    if expected_runs != 3 or set(seeds) != {42, 52, 62}:
        raise ValueError("official summaries require seeds 42, 52 and 62")
    for report in reports:
        if report.get("schema_version") != 2 or report.get("status") != "licensed_dataset_result":
            raise ValueError("only schema v2 licensed-dataset evaluation reports are accepted")
        if report.get("metrics_version") != METRICS_VERSION:
            raise ValueError("reports must use the corrected grouped-tie metrics")
        for name in METRICS["detection"]:
            value = report.get("detection", {}).get(name)
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError(f"missing or invalid primary detection metric: {name}")
        for key in ("n_real", "n_fake"):
            if report["detection"].get(key, 0) <= 0:
                raise ValueError("detection reports require both real and fake samples")
        for key in ("config_sha256", "checkpoint_sha256", "manifest_sha256"):
            value = report.get(key, "")
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"missing or invalid {key}")
        runtime = report.get("runtime", {})
        if not all(runtime.get(key) is not None for key in ("device", "python", "pytorch", "torch_threads")):
            raise ValueError("report lacks evaluator runtime provenance")
    for key in ("dataset", "evaluation_mode", "campaign_name", "preprocessing",
                "methodology_version", "score_type", "config_sha256"):
        if any(report.get(key) is None for report in reports):
            raise ValueError(f"missing comparison field: {key}")
        values = {json.dumps(report[key], sort_keys=True) for report in reports}
        if len(values) != 1:
            raise ValueError(
                f"reports disagree on {key}: "
                f"{sorted(str(value) for value in values)}")
    hardware = [
        {key: report["runtime"].get(key) for key in (
            "device", "gpu", "platform", "python", "pytorch", "torch_threads",
            "source_tree_sha256")}
        for report in reports]
    if any(value != hardware[0] for value in hardware):
        raise ValueError("reports use different hardware or evaluator runtimes")
    for key in ("flops_scope", "parameter_scope", "latency_scope", "batch_size"):
        values = [report.get("efficiency", {}).get(key) for report in reports]
        if values[0] is None or any(value != values[0] for value in values):
            raise ValueError(f"incompatible efficiency scope: {key}")
    metrics = {}
    for section, names in METRICS.items():
        metrics[section] = {}
        for name in names:
            values = [report.get(section, {}).get(name) for report in reports]
            metrics[section][name] = summarize_values(values)
    return json_safe({
        "status": "independent_seed_summary",
        "schema_version": 2,
        "dataset": reports[0]["dataset"],
        "evaluation_mode": reports[0]["evaluation_mode"],
        "campaign_name": reports[0]["campaign_name"],
        "metrics_version": METRICS_VERSION,
        "runtime": hardware[0],
        "preprocessing": reports[0]["preprocessing"],
        "methodology_version": reports[0].get("methodology_version"),
        "score_type": reports[0]["score_type"],
        "config_sha256": reports[0].get("config_sha256"),
        "seeds": sorted(seeds),
        "n_runs": len(reports),
        "reports": [str(path.resolve()) for path in paths],
        "metrics": metrics,
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--expected-runs", type=int, default=3)
    parser.add_argument(
        "--output", default="experiments/reports/campaign_summary.json")
    args = parser.parse_args()
    summary = summarize_reports(
        [Path(path) for path in args.reports], args.expected_runs)
    target = Path(args.output)
    write_report(target, summary)
    print(
        f"METRIC runs={summary['n_runs']} "
        f"auroc_mean={summary['metrics']['detection']['auroc']['mean']:.4f} "
        f"auroc_sd={summary['metrics']['detection']['auroc']['sd']:.4f}")
    print(f"METRIC summary={target}")


if __name__ == "__main__":
    main()
