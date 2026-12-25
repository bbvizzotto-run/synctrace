from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from scripts.score_relative_sync import (
    decide,
    donors,
    fold_curves,
    lag_curve,
    of_type,
    relative,
    scores_of,
)

PROTOCOL = yaml.safe_load(Path("config/relative_sync_score_v1.yaml").read_text(encoding="utf-8"))


def stream(seed, count=75):
    return torch.randn(count, 16, generator=torch.Generator().manual_seed(seed))


def test_curve_finds_the_true_lag_on_a_fixed_video_support():
    signal = stream(0, 90)
    curve = lag_curve(signal[:75], signal[5:80], 12, True)
    assert int(curve.argmin()) - 12 == -5
    assert curve.min() == pytest.approx(0, abs=1e-6)
    with pytest.raises(ValueError):
        lag_curve(signal[:24], signal[:24], 12, True)


def test_relative_score_cancels_a_constant_appearance_offset():
    curve = np.full((2, 25), 1.0)
    curve[:, 12] = 0.4
    curve[1] += 0.7
    scores = relative(curve, 12, PROTOCOL["reference_lags_from"])
    assert scores == pytest.approx([-0.6, -0.6])
    # Lags closer than the registered reference must not enter it.
    curve[0, 12 + 5] = 9.0
    assert relative(curve, 12, 6)[0] == pytest.approx(-0.6)
    curve[0, 12 + 6] = 9.0
    assert relative(curve, 12, 6)[0] < -0.6


def test_donors_are_authentic_and_share_no_identity():
    rows = [{"label": "real", "speaker_id": f"p{i}", "identity_ids": f"p{i}"} for i in range(6)]
    rows += [{"label": "fake", "speaker_id": f"p{i}", "identity_ids": f"p{i};p{(i + 1) % 6}"} for i in range(6)]
    chosen = donors(rows, 3)
    assert chosen == donors(rows, 3)
    for row, index in zip(rows, chosen, strict=True):
        assert rows[index]["label"] == "real"
        assert rows[index]["speaker_id"] not in row["identity_ids"].split(";")


def test_swapped_streams_remove_synchrony_from_both_classes():
    video = [stream(i) for i in range(4)]
    curves = {"latent": fold_curves(video, [item.clone() for item in video], [1, 2, 3, 0], 12, True)}
    scores = scores_of(curves, 12, 6)
    assert (scores["latent_relative"] < -1).all()
    for name in ("swapped_audio", "swapped_video"):
        assert np.abs(scores[f"latent_relative_{name}"]).max() < 0.15


def test_type_filter_keeps_scores_paired_with_rows():
    rows = {"0": [{"label": "real", "type": "R"}, {"label": "fake", "type": "A"}, {"label": "fake", "type": "B"}]}
    kept, runs = of_type(rows, [{"fold": "0", "scores": {"s": [1, 2, 3]}}], "B")
    assert [row["type"] for row in kept["0"]] == ["R", "B"]
    assert runs[0]["scores"]["s"].tolist() == [1, 3]


@pytest.mark.parametrize("change,failed", [
    ({}, []), ({"error": 0.01}, ["reproduces_saved_runs"]), ({"mean": 0.69}, ["real"]),
    ({"lower": 0.6}, ["real_interval"]), ({"swapped_audio": 0.62}, ["swapped_audio_control"]),
    ({"swapped_video": 0.38}, ["swapped_video_control"])])
def test_every_registered_threshold_can_stop_the_candidate(change, failed):
    value = {"error": 0.001, "mean": 0.75, "lower": 0.72, "swapped_audio": 0.5, "swapped_video": 0.5} | change
    summary = {"projected_relative": {"mean": value["mean"], "ci95": [value["lower"], 0.8]}} | {
        f"projected_relative_{name}": {"mean": value[name]} for name in ("swapped_audio", "swapped_video")}
    result = decide(summary, value["error"], PROTOCOL["decision"])
    assert [name for name, passed in result["checks"].items() if not passed] == failed
    assert result["candidate_for_confirmation"] == (not failed)
