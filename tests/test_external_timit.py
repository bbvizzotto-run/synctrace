import wave
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.engine.external_timit import (
    clustered_comparison,
    external_frames,
    numpy_auroc,
    prepare_external_inputs,
    verified_path,
)
from src.engine.metrics import auroc_from_scores
from src.engine.reporting import sha256_file


def test_external_numpy_metric_matches_grouped_tie_auroc():
    labels, scores = [0, 1, 0, 1, 0, 1], [0.2, 0.2, 0.9, 0.7, 0.1, 0.9]
    expected = auroc_from_scores([torch.tensor([.2, .7, .9], dtype=torch.double)],
                                 [torch.tensor([.2, .9, .1], dtype=torch.double)])
    assert numpy_auroc(labels, scores) == pytest.approx(expected)
    assert numpy_auroc([0, 1], [1., 1.]) == .5
    with pytest.raises(ValueError, match="finite|invalid"):
        numpy_auroc([0, 1], [0., np.nan])


def test_paired_bootstrap_preserves_shared_originals_and_identical_model_differences():
    rows = []
    for cluster, real, fake in (("a", .2, .8), ("b", .6, .3), ("c", .5, .7)):
        for label, quality, value in ((0, "original", real), (1, "higher_quality", fake), (1, "lower_quality", fake)):
            rows.append({"pair_cluster": cluster, "quality": quality, "label": label,
                         "scores": {"reference": value, "candidate": value}})
    report = clustered_comparison(rows, ["reference", "candidate"], repeats=40, seed=42)
    assert report["n_clusters"] == 3
    assert report == clustered_comparison(rows, ["reference", "candidate"], repeats=40, seed=42)
    combined, high = report["subsets"]["combined"], report["subsets"]["higher_quality"]
    assert (combined["n_real"], combined["n_fake"]) == (3, 6)
    assert (high["n_real"], high["n_fake"]) == (3, 3)
    assert combined["models"]["reference"]["auroc"] == high["models"]["reference"]["auroc"]
    for subset in report["subsets"].values():
        assert subset["paired_auroc_difference_vs_reference"]["candidate"] == {
            "difference": 0., "donor_pair_bootstrap_percentile95": [0., 0.]}


def test_external_input_paths_require_the_frozen_hash_and_safe_relative_name(tmp_path):
    path = tmp_path / "input.wav"
    path.write_bytes(b"official bytes")
    assert verified_path(tmp_path, "input.wav", sha256_file(path)) == path
    with pytest.raises(ValueError, match="differs"):
        verified_path(tmp_path, "input.wav", "0" * 64)
    with pytest.raises(ValueError, match="unsafe"):
        verified_path(tmp_path, "../input.wav", sha256_file(path))


def test_partial_fake_decoding_cannot_silently_change_the_paired_time_support(tmp_path, monkeypatch):
    path = tmp_path / "fake.avi"
    path.write_bytes(b"encoded fixture")
    row = {"input_kind": "video", "video_path": "fake.avi", "video_sha256": sha256_file(path),
           "source_frame_count": 119, "video_frame_count": 119}
    monkeypatch.setattr("src.engine.external_timit.external_frames",
                        lambda path: ([np.zeros((384, 512, 3), dtype=np.uint8)] * 40, 25.))
    with pytest.raises(ValueError, match="support"):
        prepare_external_inputs(tmp_path, row, None, None)


@pytest.mark.parametrize("count", [57, 58])
def test_short_25fps_clips_keep_every_decoded_frame_without_float_truncation(monkeypatch, count):
    class Capture:
        position = 0
        released = False

        def get(self, prop):
            return 25.

        def isOpened(self):
            return True

        def read(self):
            self.position += 1
            return (True, self.position) if self.position <= count else (False, None)

        def release(self):
            self.released = True

    capture = Capture()
    monkeypatch.setattr("src.engine.external_timit.cv2.VideoCapture", lambda path: capture)
    frames, fps = external_frames("fixture.avi")
    assert fps == 25 and frames == list(range(1, count + 1)) and capture.released
def test_terminal_fake_frame_is_trimmed_to_original_short_clip_horizon(tmp_path, monkeypatch):
    video = tmp_path / "fake.avi"
    video.write_bytes(b"fake fixture")
    audio = tmp_path / "original.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(np.zeros(56 * 640, dtype="<i2").tobytes())
    row = {"input_kind": "video", "video_path": video.name, "video_sha256": sha256_file(video),
           "source_frame_count": 56, "video_frame_count": 57,
           "audio_path": audio.name, "audio_sha256": sha256_file(audio)}
    monkeypatch.setattr("src.engine.external_timit.external_frames",
                        lambda path: ([np.zeros((384, 512, 3), dtype=np.uint8)] * 57, 25.))
    detector = SimpleNamespace(detect=lambda frame: SimpleNamespace(x=112., y=64., w=128., h=196.))
    inputs, coefficients, metadata = prepare_external_inputs(tmp_path, row, detector,
                                             lambda pcm, rate: np.zeros((319, 13), dtype=np.float32))
    assert metadata["frames"] == 56
    assert inputs["bgr224"].shape == (56, 3, 224, 224)
    assert coefficients.shape == (13, 319)
