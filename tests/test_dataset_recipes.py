"""Tests for reproducible and effective on-the-fly pseudo-forgeries."""

from pathlib import Path

import numpy as np
import pytest

import src.data.dataset as dataset_module
from src.data.dataloaders import AVClip
from src.data.dataset import SyncTraceDataset
from src.data.pseudo_forgery_generator import PseudoForgeryGenerator


def _clip(name: str, speaker: str) -> AVClip:
    path = Path(f"/{name}.mp4")
    return AVClip(path, path, speaker, {})


def test_epoch_changes_recipe_and_visual_failure_falls_back_to_audio(monkeypatch):
    clips = [_clip("source", "speaker_a"), _clip("donor", "speaker_b")]

    def fake_frames(path, **_kwargs):
        value = 0 if path.stem == "source" else 255
        return np.full((4, 16, 16, 3), value, dtype=np.uint8)

    def fake_audio(path, *_args, **_kwargs):
        value = 0.0 if path.stem == "source" else 1.0
        return np.full(1600, value, dtype=np.float32)

    monkeypatch.setattr(dataset_module, "extract_frames", fake_frames)
    monkeypatch.setattr(dataset_module, "extract_audio", fake_audio)
    monkeypatch.setattr(
        dataset_module, "_mel_spectrogram",
        lambda *_args, **_kwargs: np.zeros((80, 10), dtype=np.float32))

    generator = PseudoForgeryGenerator(backend="opencv", seed=0)
    monkeypatch.setattr(generator, "_region_box", lambda *_args: None)
    dataset = SyncTraceDataset(
        clips, generator, sample_rate=1600, max_frames=4, mel_frames=10, seed=0,
        severity_values=(0.2, 0.4, 0.6, 0.8), regions=("lips",))

    epoch_zero = dataset[0]
    dataset.set_epoch(1)
    epoch_one = dataset[0]

    assert epoch_zero["manipulation_mode"].startswith("audio")
    assert float(epoch_zero["requested_severity"]) == pytest.approx(0.8)
    assert epoch_one["manipulation_mode"].startswith("visual_audio_fallback")
    assert float(epoch_one["requested_severity"]) == pytest.approx(0.2)
    assert not bool(epoch_one["visual_applied"])
    assert float(epoch_one["severity"]) == pytest.approx(0.2)
    assert epoch_one["attribution_gt"][:, 3:].all()
    assert bool(epoch_one["manipulation_effective"])


def test_recipe_is_reproducible_within_an_epoch(monkeypatch):
    clips = [_clip("source", "speaker_a"), _clip("donor", "speaker_b")]
    monkeypatch.setattr(
        dataset_module, "extract_frames",
        lambda *_args, **_kwargs: np.zeros((4, 16, 16, 3), dtype=np.uint8))
    monkeypatch.setattr(
        dataset_module, "extract_audio",
        lambda path, *_args, **_kwargs: np.full(
            1600, 0.0 if path.stem == "source" else 1.0,
            dtype=np.float32))
    monkeypatch.setattr(
        dataset_module, "_mel_spectrogram",
        lambda *_args, **_kwargs: np.zeros((80, 10), dtype=np.float32))
    generator = PseudoForgeryGenerator(backend="opencv", seed=4)
    monkeypatch.setattr(generator, "_region_box", lambda *_args: None)
    dataset = SyncTraceDataset(
        clips, generator, sample_rate=1600, max_frames=4, mel_frames=10, seed=4,
        severity_values=(0.2, 0.4), regions=("lips",))

    first = dataset[0]
    second = dataset[0]

    assert first["manipulation_mode"] == second["manipulation_mode"]
    assert first["requested_severity"] == second["requested_severity"]
    assert first["severity"] == second["severity"]
