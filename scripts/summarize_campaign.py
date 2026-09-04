"""Aggregate independent-seed evaluation reports into paper-ready statistics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t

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


def summarize_values(values: list[float]) -> dict[str, float | int]:
    """Sample mean/SD and a two-sided 95% Student-t confidence interval."""
    finite = np.asarray([value for value in values if math.isfinite(value)])
    if not finite.size:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"),
                "ci95_low": float("nan"), "ci95_high": float("nan")}
    mean = float(finite.mean())
    if finite.size == 1:
        return {"n": 1, "mean": mean, "sd": float("nan"),
                "ci95_low": float("nan"), "ci95_high": float("nan")}
    sd = float(finite.std(ddof=1))
    half_width = float(
        t.ppf(0.975, df=finite.size - 1) * sd / np.sqrt(finite.size))
    return {"n": int(finite.size), "mean": mean, "sd": sd,
            "ci95_low": mean - half_width, "ci95_high": mean + half_width}


def summarize_reports(paths: list[Path], expected_runs: int = 3) -> dict:
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if len(reports) != expected_runs:
        raise ValueError(
            f"expected {expected_runs} evaluation reports, found {len(reports)}")
    seeds = [report["seed"] for report in reports]
    if len(set(seeds)) != len(seeds):
        raise ValueError("evaluation reports must use distinct seeds")
    for key in ("methodology_version", "score_type", "config_sha256"):
        values = {report.get(key) for report in reports}
        if len(values) != 1:
            raise ValueError(
                f"reports disagree on {key}: "
                f"{sorted(str(value) for value in values)}")
    metrics = {}
    for section, names in METRICS.items():
        metrics[section] = {}
        for name in names:
            values = [float(report[section][name]) for report in reports]
            metrics[section][name] = summarize_values(values)
    return {
        "status": "independent_seed_summary",
        "methodology_version": reports[0].get("methodology_version"),
        "score_type": reports[0]["score_type"],
        "config_sha256": reports[0].get("config_sha256"),
        "seeds": sorted(seeds),
        "n_runs": len(reports),
        "reports": [str(path.resolve()) for path in paths],
        "metrics": metrics,
    }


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
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(summary, indent=2, allow_nan=True), encoding="utf-8")
    print(
        f"METRIC runs={summary['n_runs']} "
        f"auroc_mean={summary['metrics']['detection']['auroc']['mean']:.4f} "
        f"auroc_sd={summary['metrics']['detection']['auroc']['sd']:.4f}")
    print(f"METRIC summary={target}")


if __name__ == "__main__":
    main()
