from pathlib import Path

import numpy as np
import pytest
import yaml

from scripts.prepare_identity_folds import assign_folds
from scripts.run_projected_readout_folds import (
    READOUTS,
    aggregate,
    auroc,
    decide,
    training_samples,
)
from src.engine.metrics import auroc_from_scores

PROTOCOL = yaml.safe_load(Path("config/projected_readout_folds_v1.yaml").read_text(encoding="utf-8"))
PILOT = yaml.safe_load(Path("config/mouth_alignment_pilot_v1.yaml").read_text(encoding="utf-8"))


def test_model_and_budget_are_those_of_the_pilot():
    for section in ("model", "preprocessing"):
        assert PROTOCOL[section] == PILOT[section]
    assert PROTOCOL["training"] | {"report_every": 0} == PILOT["training"] | {"report_every": 0}
    for key in ("lags_frames", "temperature"):
        assert PROTOCOL["objective"][key] == PILOT["objective"][key]
    assert PROTOCOL["teacher"]["weights_sha256"] == PILOT["teacher"]["weights_sha256"]
    assert not PROTOCOL["evaluation"]["test_clips_allowed"]


def test_folds_cover_only_the_historical_training_identities_once():
    identities = {"train": {f"t{i}" for i in range(350)}, "val": {"v1"}, "test": {"x1"}}
    folds = assign_folds(identities, 5, PROTOCOL["fold_seed"])
    members = [identity for fold in folds.values() for identity in fold]
    assert [len(fold) for fold in folds.values()] == [70] * 5
    assert len(members) == len(set(members)) and set(members) == identities["train"]
    assert folds == assign_folds(identities, 5, PROTOCOL["fold_seed"])


def test_training_drops_the_evaluated_fold_and_every_fake():
    samples = [{"row": {"label": label, "fold": fold}} for label, fold in
               [("real", "0"), ("real", "1"), ("real", None), ("fake", "1")]]
    kept = training_samples(samples, "0")
    assert [(item["row"]["fold"], item["row"]["split"]) for item in kept] == [("1", "train"), (None, "train")]
    assert "split" not in samples[1]["row"]


def synthetic(rng, folds=3, speakers=30, gain=1.5):
    rows, runs = {}, []
    for fold in map(str, range(folds)):
        rows[fold] = [{"speaker_id": f"{fold}-{i}", "label": label, "type": label}
                      for i in range(speakers) for label in ("real", "fake", "fake")]
        fake = np.array([row["label"] == "fake" for row in rows[fold]])
        base = rng.normal(size=len(fake))
        # A different scale per model: pooling scores would corrupt the result.
        scale = 10.0 ** int(fold)
        scores = {name: scale * (base + (gain if name in ("projected", "teacher_raw") else 0) * fake) for name in READOUTS}
        runs.append({"fold": fold, "scores": scores, "temporal_auroc_240ms": {"projected": 0.8, "latent": 0.8}})
    return rows, runs


def test_auroc_matches_the_project_metric():
    import torch

    rng = np.random.default_rng(0)
    fake, real = rng.integers(0, 6, 40).astype(float), rng.integers(0, 5, 30).astype(float)
    assert auroc(fake, real) == pytest.approx(auroc_from_scores([torch.tensor(fake)], [torch.tensor(real)]))


def test_aggregate_averages_models_and_pairs_the_bootstrap():
    rows, runs = synthetic(np.random.default_rng(1))
    result = aggregate(rows, runs, 500, 0)
    projected, latent = result["real_auroc"]["projected"], result["real_auroc"]["latent"]
    assert projected["ci95"][0] < projected["mean"] < projected["ci95"][1]
    assert projected["mean"] > 0.75 and abs(latent["mean"] - 0.5) < 0.12
    assert result["paired_difference"]["projected_minus_latent"]["ci95"][0] > 0
    # Identical scores must give an exactly null paired interval.
    assert result["paired_difference"]["projected_minus_teacher_raw"]["ci95"] == [0.0, 0.0]


@pytest.mark.parametrize("change,failed", [
    ({}, []), ({"teacher": 0.6}, ["pipeline_valid"]), ({"projected": 0.69}, ["real"]),
    ({"lower": 0.64}, ["real_interval"]), ({"gain": -0.01}, ["better_than_latent"]),
    ({"temporal": 0.7}, ["temporal"]), ({"frozen_video": 0.35}, ["frozen_video_control"]),
    ({"frozen_audio": 0.65}, ["frozen_audio_control"])])
def test_every_registered_threshold_can_stop_the_plan(change, failed):
    value = {"teacher": 0.81, "projected": 0.74, "lower": 0.71, "gain": 0.02, "temporal": 0.85,
             "frozen_video": 0.5, "frozen_audio": 0.5} | change
    summary = {"real_auroc": {
        "teacher_raw": {"mean": value["teacher"]}, "frozen_video": {"mean": value["frozen_video"]},
        "frozen_audio": {"mean": value["frozen_audio"]},
        "projected": {"mean": value["projected"], "ci95": [value["lower"], 0.8]}},
        "paired_difference": {"projected_minus_latent": {"ci95": [value["gain"], 0.1]}},
        "temporal_auroc_240ms": {"projected": value["temporal"]}}
    result = decide(summary, PROTOCOL["decision"])
    assert [name for name, passed in result["checks"].items() if not passed] == failed
    assert result["proceed"] == (not failed)
