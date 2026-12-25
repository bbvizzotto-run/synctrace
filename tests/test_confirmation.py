import json
from pathlib import Path

import pytest
import torch
import yaml

from scripts import prepare_confirmation
from scripts.run_confirmation import decide, verify_models
from src.data.dataloaders import AVClip
from src.engine.reporting import sha256_file

PROTOCOL = yaml.safe_load(Path("config/confirmation_v1.yaml").read_text(encoding="utf-8"))
FOLDS = yaml.safe_load(Path("config/projected_readout_folds_v1.yaml").read_text(encoding="utf-8"))
RELATIVE = yaml.safe_load(Path("config/relative_sync_score_v1.yaml").read_text(encoding="utf-8"))


def test_method_is_the_one_studied_in_development():
    for section in ("training", "model", "objective", "preprocessing", "teacher"):
        assert PROTOCOL[section] == FOLDS[section]
    assert PROTOCOL["optimization_seeds"] == FOLDS["optimization_seeds"]
    assert PROTOCOL["score"]["primary"] == RELATIVE["primary"]
    for key in ("max_lag_frames", "reference_lags_from"):
        assert PROTOCOL["score"][key] == RELATIVE[key]


@pytest.fixture
def release(monkeypatch, tmp_path):
    clips = [AVClip(tmp_path / f"p{i:03d}.mp4", tmp_path, f"p{i:03d}", {}) for i in range(100)]

    class Loader:
        def __init__(self, root):
            pass

        def load(self):
            return clips

    def rows(root, selected):
        return [{"label": label, "speaker_id": person, "identity_ids": person, "type": label,
                 "relative_path": f"{label}/{person}.mp4"} for person in sorted(selected) for label in ("real", "fake")], []

    monkeypatch.setattr(prepare_confirmation, "FakeAVCelebLoader", Loader)
    monkeypatch.setattr(prepare_confirmation, "release_rows", rows)
    return tmp_path


def test_stages_never_share_an_identity(release):
    config = {"splits": {"train": 0.70, "val": 0.15, "test": 0.15}}
    train, _ = prepare_confirmation.confirmation_rows(release, config, PROTOCOL, "train")
    test, _ = prepare_confirmation.confirmation_rows(release, config, PROTOCOL, "test")
    trained, tested = ({row["speaker_id"] for row in rows} for rows in (train, test))
    assert (len(trained), len(tested)) == (85, 15) and not trained & tested
    assert {row["label"] for row in train} == {"real"}
    assert {row["label"] for row in test} == {"real", "fake"}


def test_only_registered_checkpoints_reach_the_test(tmp_path):
    seeds = PROTOCOL["optimization_seeds"]
    for seed in seeds:
        torch.save({"seed": seed}, tmp_path / f"seed{seed}.pt")
    registered = {f"seed{seed}.pt": sha256_file(tmp_path / f"seed{seed}.pt") for seed in seeds}
    assert [path.name for path in verify_models(tmp_path, registered, seeds)] == list(registered)
    with pytest.raises(ValueError, match="protocol seeds"):
        verify_models(tmp_path, {"seed42.pt": registered["seed42.pt"]}, seeds)
    torch.save({"seed": -1}, tmp_path / "seed52.pt")
    with pytest.raises(ValueError, match="seed52"):
        verify_models(tmp_path, registered, seeds)


@pytest.mark.parametrize("change,outcome,secondary", [
    ({}, "confirmed", True),
    ({"lower": 0.6999}, "not_confirmed", None),
    ({"swapped_audio": 0.61}, "not_confirmed", None),
    ({"swapped_video": 0.39}, "not_confirmed", None),
    ({"teacher": 0.74}, "invalid", None),
    ({"teacher": 0.74, "lower": 0.60}, "not_confirmed", None),
    ({"gap": -0.05}, "confirmed", False)])
def test_approved_criteria(change, outcome, secondary):
    value = {"lower": 0.70, "swapped_audio": 0.5, "swapped_video": 0.5, "teacher": 0.82, "gap": -0.04} | change
    auroc = {"projected_relative": {"mean": 0.78, "ci95": [value["lower"], 0.83]},
             "teacher_absolute": {"mean": value["teacher"]},
             **{f"projected_relative_{name}": {"mean": value[name]} for name in ("swapped_audio", "swapped_video")}}
    result = decide(auroc, {"projected_relative_minus_teacher_relative": {"ci95": [value["gap"], 0.01]}}, PROTOCOL["decision"])
    assert (result["outcome"], result["secondary_noninferior_to_teacher"]) == (outcome, secondary)
    json.dumps(result)
