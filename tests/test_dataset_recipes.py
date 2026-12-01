"""Tests for reproducible and effective on-the-fly pseudo-forgeries."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import src.data.dataset as dataset_module
from src.data.dataloaders import AVClip
from src.data.dataset import SyncTraceDataset
from src.data.pseudo_forgery_generator import PseudoForgeryGenerator


def _clip(name: str, speaker: str) -> AVClip:
    path = Path(f"/{name}.mp4")
    return AVClip(path, path, speaker, {})


def test_joint_audio_does_not_expand_visual_ground_truth(monkeypatch):
    import random

    seed = next(seed for seed in range(100) if (
        (rng := random.Random(seed)).choice((0.6,)) == 0.6
        and rng.choice(("visual", "audio", "joint")) == "joint"))
    frames = np.zeros((4, 16, 16, 3), dtype=np.uint8)
    mask = np.zeros((4, 16, 16), dtype=bool)
    mask[0, 4:8, 4:8] = True
    class Generator:
        def generate(self, src, audio, _donor_frames, _donor_audio, _sr, recipe, _ratio):
            return SimpleNamespace(
                frames=src + mask[..., None], audio=audio + 0.1,
                visual_gt_masks=mask, temporal_gt=np.ones(4, dtype=bool),
                severity=recipe.visual_severity + recipe.audio_severity)
    monkeypatch.setattr(dataset_module, "extract_frames", lambda *_a, **_k: frames)
    monkeypatch.setattr(dataset_module, "extract_audio", lambda *_a, **_k: np.zeros(1600, np.float32))
    monkeypatch.setattr(dataset_module, "_mel_spectrogram", lambda *_a: np.zeros((80, 10), np.float32))
    dataset = SyncTraceDataset([_clip("source", "a")], Generator(), max_frames=4,
                               seed=seed, severity_values=(0.6,), regions=("lips",))
    sample = dataset[0]
    assert sample["manipulation_mode"] == "joint"
    assert sample["temporal_gt"].all()
    assert sample["visual_temporal_gt"].tolist() == [1, 0, 0, 0]
    assert sample["attribution_gt"][:, 0].tolist() == [1, 0, 0, 0]
    assert sample["attribution_gt"][:, 3:].all()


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
