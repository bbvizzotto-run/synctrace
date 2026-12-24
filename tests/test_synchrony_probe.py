import numpy as np
import pytest
import torch

from scripts.evaluate_pretrained_validation import validate_validation_identities
from src.engine.synchrony_probe import contextual_face_crop, lag_distances


def test_lag_estimation_recovers_known_offset_without_padding_artifact():
    generator = torch.Generator().manual_seed(6)
    video = torch.randn(70, 16, generator=generator)
    audio = torch.roll(video, shifts=5, dims=0)
    profile = lag_distances(video, audio, max_shift=12)
    assert int(profile.argmin()) - 12 == 5
    assert profile.min() == 0


def test_all_lags_use_same_support_for_constant_features():
    profile = lag_distances(torch.ones(50, 4), 2 * torch.ones(50, 4), 8)
    torch.testing.assert_close(profile, 2 * torch.ones(17))


def test_short_sequences_cannot_produce_spurious_lag_scores():
    with pytest.raises(ValueError, match="support"):
        lag_distances(torch.zeros(20, 4), torch.zeros(20, 4), 12)


def test_face_crop_keeps_pixel_scale_and_pads_outside_frame():
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    frame[..., 2] = 200
    crop = contextual_face_crop(frame, (-5, 0, 30, 30))
    assert crop.shape == (224, 224, 3)
    assert crop.dtype == np.uint8
    assert crop[..., 2].max() == 200
    assert np.any(np.all(crop == 110, axis=-1))


@pytest.mark.parametrize("forbidden", ["train_id", "test_id", "missing_id"])
def test_real_deepfake_probe_cannot_read_train_or_test_donors(forbidden):
    checkpoint = {"data_split": {"splits": {name: {"identities": [name + "_id"]}
                                          for name in ("train", "val", "test")}}}
    rows = [{"label": "real", "speaker_id": "val_id", "identity_ids": "val_id"},
            {"label": "fake", "speaker_id": "val_id", "identity_ids": "val_id;" + forbidden}]
    with pytest.raises(ValueError, match="validation identities only"):
        validate_validation_identities(rows, checkpoint)


def test_real_deepfake_probe_accepts_only_audited_validation_people():
    checkpoint = {"data_split": {"splits": {name: {"identities": [name + "_id"]}
                                          for name in ("train", "val", "test")}}}
    rows = [{"label": label, "speaker_id": "val_id", "identity_ids": "val_id"}
            for label in ("real", "fake")]
    validate_validation_identities(rows, checkpoint)
