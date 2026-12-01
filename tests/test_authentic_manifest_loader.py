import csv

import pytest

from src.data.dataloaders import AVLipSyncTIMITLoader


def test_authentic_loader_groups_sentences_by_explicit_person_id(tmp_path):
    rows = [{"relative_path": "sentence1.mp4", "speaker_id": "person_a", "label": "real"},
            {"relative_path": "sentence2.mp4", "speaker_id": "person_a", "label": "real"}]
    for row in rows:
        (tmp_path / row["relative_path"]).touch()
    with (tmp_path / "authentic_manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    clips = AVLipSyncTIMITLoader(tmp_path).load()
    assert len(clips) == 2
    assert {clip.speaker_id for clip in clips} == {"person_a"}
    assert {clip.metadata["relative_path"] for clip in clips} == {"sentence1.mp4", "sentence2.mp4"}


def test_authentic_loader_refuses_filename_identity_assumption(tmp_path):
    (tmp_path / "TIMIT").mkdir()
    (tmp_path / "TIMIT" / "speaker_sentence.mp4").touch()
    with pytest.raises(FileNotFoundError, match="filenames are not person IDs"):
        AVLipSyncTIMITLoader(tmp_path).load()


def test_authentic_loader_rejects_fake_training_rows(tmp_path):
    (tmp_path / "fake.mp4").touch()
    (tmp_path / "authentic_manifest.csv").write_text(
        "relative_path,speaker_id,label\nfake.mp4,person_a,fake\n")
    with pytest.raises(ValueError, match="label=real"):
        AVLipSyncTIMITLoader(tmp_path).load()
