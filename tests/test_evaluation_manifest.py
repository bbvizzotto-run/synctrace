"""Tests for the explicit, auditable benchmark-manifest contract."""

import csv

import pytest
import torch

from scripts.build_fakeavceleb_manifest import build_manifest
from src.engine.evaluate import load_test_manifest, validate_manifest_split


def test_manifest_loads_labeled_clips_under_dataset_root(tmp_path):
    (tmp_path / "real.mp4").touch()
    manifest = tmp_path / "test.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["relative_path", "label", "speaker_id", "source"])
        writer.writeheader()
        writer.writerow({"relative_path": "real.mp4", "label": "real", "speaker_id": "s1", "source": "test"})
    rows = load_test_manifest(str(manifest), str(tmp_path))
    assert rows[0]["label"] == "real"


def test_manifest_rejects_paths_outside_dataset_root(tmp_path):
    manifest = tmp_path / "bad.csv"
    manifest.write_text("relative_path,label,speaker_id,source\n../outside.mp4,fake,s1,test\n")
    with pytest.raises(FileNotFoundError):
        load_test_manifest(str(manifest), str(tmp_path))


def _checkpoint_split():
    return {
        "data_split": {"splits": {
            "train": {"identities": ["train_id"]},
            "val": {"identities": ["val_id"]},
            "test": {"identities": ["test_id"]},
        }},
    }


def test_manifest_rejects_any_train_identity_in_a_fake_pair(tmp_path):
    (tmp_path / "fake.mp4").touch()
    manifest = tmp_path / "test.csv"
    manifest.write_text(
        "relative_path,label,speaker_id,identity_ids,source\n"
        "fake.mp4,fake,test_id,test_id;train_id,faceswap\n")
    rows = load_test_manifest(str(manifest), str(tmp_path))
    with pytest.raises(ValueError, match="held-out test identities"):
        validate_manifest_split(rows, _checkpoint_split())


@pytest.mark.parametrize("duplicate", [None, "method_conflict", "hidden_train_identity"])
@pytest.mark.parametrize("split", ["val", "test"])
def test_builder_uses_only_checkpoint_test_identities(tmp_path, duplicate, split):
    release = tmp_path / "FakeAVCeleb_v1.2"
    real_dir = release / "RealVideo-RealAudio" / "group" / "men" / "test_id"
    fake_dir = release / "FakeVideo-RealAudio" / "group" / "men" / "test_id"
    leaked_dir = release / "FakeVideo-RealAudio" / "group" / "men" / "train_id"
    for directory, name in (
        (real_dir, "real.mp4"), (fake_dir, "fake.mp4"),
        (leaked_dir, "leaked.mp4")):
        directory.mkdir(parents=True)
        (directory / name).touch()
    metadata = release / "meta_data.csv"
    fields = [
        "source", "target1", "target2", "method", "category", "type",
        "race", "gender", "path", ""]
    with metadata.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows([
            {"source": "test_id", "target1": "-", "target2": "-",
             "method": "real", "type": "RealVideo-RealAudio",
             "path": "real.mp4", "": "FakeAVCeleb/RealVideo-RealAudio/group/men/test_id"},
            {"source": "test_id", "target1": "test_id", "target2": "-",
             "method": "faceswap", "type": "FakeVideo-RealAudio",
             "path": "fake.mp4", "": "FakeAVCeleb/FakeVideo-RealAudio/group/men/test_id"},
            {"source": "test_id", "target1": "train_id", "target2": "-",
             "method": "faceswap", "type": "FakeVideo-RealAudio",
             "path": "leaked.mp4", "": "FakeAVCeleb/FakeVideo-RealAudio/group/men/train_id"},
        ])
        if duplicate:
            writer.writerow({
                "source": "test_id", "target1": "train_id" if duplicate == "hidden_train_identity" else "test_id",
                "target2": "-", "method": "wav2lip", "type": "FakeVideo-RealAudio",
                "path": "fake.mp4", "": "FakeAVCeleb/FakeVideo-RealAudio/group/men/test_id"})
    checkpoint = tmp_path / "checkpoint.pt"
    split_state = _checkpoint_split()
    if split == "val":
        split_state["data_split"]["splits"]["val"]["identities"] = ["test_id"]
        split_state["data_split"]["splits"]["test"]["identities"] = ["other_id"]
    torch.save(split_state, checkpoint)
    output = tmp_path / "manifest.csv"

    if duplicate == "hidden_train_identity":
        with pytest.raises(ValueError, match="both authentic and fake"):
            build_manifest(tmp_path, checkpoint, output, split)
        return
    counts = build_manifest(tmp_path, checkpoint, output, split)

    assert counts == {"real": 1, "fake": 1, f"{split}_identities": 1}
    rows = list(csv.DictReader(output.open()))
    if duplicate:
        fake = next(row for row in rows if row["label"] == "fake")
        assert fake["method"] == "ambiguous"
        assert fake["method_candidates"] == "faceswap;wav2lip"
        assert fake["metadata_rows"] == "2"
    assert {row["relative_path"] for row in rows} == {
        "FakeAVCeleb_v1.2/RealVideo-RealAudio/group/men/test_id/real.mp4",
        "FakeAVCeleb_v1.2/FakeVideo-RealAudio/group/men/test_id/fake.mp4",
    }
