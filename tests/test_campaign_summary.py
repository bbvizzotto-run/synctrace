"""Tests for independent-seed campaign aggregation."""

import json

import pytest

from scripts.summarize_campaign import summarize_reports, summarize_values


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
