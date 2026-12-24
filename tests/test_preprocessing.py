"""Input contract consistency and invalid configuration rejection."""

import pytest

from src.data.preprocessing import Preprocessing


def test_preprocessing_rejects_inconsistent_frame_counts():
    with pytest.raises(ValueError, match="num_frames"):
        Preprocessing.from_config({"model": {"num_frames": 8}, "data": {"max_frames": 16}})


@pytest.mark.parametrize("fields", [{"frame_size": 0}, {"mel_frames": -1},
                                   {"max_duration_s": float("nan")}])
def test_preprocessing_rejects_invalid_inputs(fields):
    with pytest.raises(ValueError):
        Preprocessing(**fields)
