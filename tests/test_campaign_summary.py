"""Tests for independent-seed campaign aggregation."""

import json

import pytest

from scripts.summarize_campaign import METRICS, summarize_reports, summarize_values
from src.engine.metrics import METRICS_VERSION


def _report(seed):
    return {
        "schema_version": 2, "status": "licensed_dataset_result",
        "metrics_version": METRICS_VERSION,
        "seed": seed, "dataset": "fakeavceleb", "evaluation_mode": "in_domain",
        "campaign_name": "frozen", "methodology_version": "v2",
        "score_type": "authentic_centroid_l2_v2", "preprocessing": {"frames": 16},
        "config_sha256": "a" * 64, "checkpoint_sha256": "b" * 64,
        "manifest_sha256": "c" * 64,
        "runtime": {"device": "cpu", "python": "3.12", "pytorch": "2.14",
                    "platform": "test_cpu", "torch_threads": 2},
        "detection": {name: 0.7 for name in METRICS["detection"]} | {"n_real": 75, "n_fake": 354},
        "pseudo_forgery": {name: None for name in METRICS["pseudo_forgery"]},
        "efficiency": {name: 1.0 for name in METRICS["efficiency"]} | {
            "flops_scope": "supported_ops", "parameter_scope": "cml",
            "latency_scope": "encode", "batch_size": 1},
    }


def _write_reports(tmp_path, mutate=lambda report: None):
    paths = []
    for seed in (42, 52, 62):
        report = _report(seed)
        if seed == 62:
            mutate(report)
        path = tmp_path / f"{seed}.json"
        path.write_text(json.dumps(report))
        paths.append(path)
    return paths


def test_summary_uses_sample_sd_and_t_interval():
    summary = summarize_values([0.7, 0.8, 0.9])
    assert summary["mean"] == pytest.approx(0.8)
    assert summary["sd"] == pytest.approx(0.1)
    assert summary["ci95_low"] < 0.8 < summary["ci95_high"]


def test_campaign_requires_distinct_seeds(tmp_path):
    report = {
        "seed": 42,
        "methodology_version": "v2",
        "score_type": "authentic_centroid_l2_v2",
    }
    paths = []
    for index in range(2):
        path = tmp_path / f"report{index}.json"
        path.write_text(json.dumps(report))
        paths.append(path)
    with pytest.raises(ValueError, match="distinct seeds"):
        summarize_reports(paths, expected_runs=2)


def test_campaign_summary_preserves_missing_optional_metrics(tmp_path):
    summary = summarize_reports(_write_reports(tmp_path))
    assert summary["metrics"]["detection"]["auroc"]["n"] == 3
    assert summary["metrics"]["pseudo_forgery"]["severity_mae"]["n"] == 0
    json.dumps(summary, allow_nan=False)


@pytest.mark.parametrize("mutate, message", [
    (lambda r: r.update(dataset="other"), "dataset"),
    (lambda r: r.update(seed=99), "seeds"),
    (lambda r: r["runtime"].update(torch_threads=8), "runtime"),
    (lambda r: r["detection"].update(auroc=None), "primary"),
    (lambda r: r.update(config_sha256=None), "config_sha256"),
    (lambda r: r["detection"].update(auroc=float("nan")), "JSON"),
])
def test_campaign_rejects_incompatible_or_invalid_reports(tmp_path, mutate, message):
    with pytest.raises(ValueError, match=message):
        summarize_reports(_write_reports(tmp_path, mutate))
