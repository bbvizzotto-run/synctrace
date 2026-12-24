"""Contrastive triplets built with the corrected displacement policy."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.dataset import _mel_spectrogram, fit_mel_length
from src.data.displacement import (
    POLICY,
    ViewJitter,
    apply_displacement,
    audio_window,
    draw_recipe,
    frame_window,
)
from src.data.sync_clips import load_sync_clip


def window_tensors(frames: np.ndarray, audio: np.ndarray, contract, jitter=None):
    """Shared by training, evaluation and inference, so padding cannot differ."""
    jitter = jitter or ViewJitter()
    if len(frames) < contract.max_frames:
        frames = np.concatenate([frames, np.repeat(
            frames[-1:], contract.max_frames - len(frames), axis=0)])
    video = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float() / 255.0
    if jitter.contrast != 1.0 or jitter.brightness:
        video = ((video - 0.5) * jitter.contrast + 0.5 + jitter.brightness).clamp(0, 1)
    samples = int(contract.sample_rate * contract.max_duration_s)
    audio = np.pad(audio * np.float32(jitter.gain), (0, max(0, samples - len(audio))))[:samples]
    mel = fit_mel_length(_mel_spectrogram(audio.astype(np.float32), contract.sample_rate),
                         contract.mel_frames)
    return torch.from_numpy(np.ascontiguousarray(mel)).float(), video


def authentic_tensors(clip, contract):
    """The unmodified window scored at validation, test and inference time."""
    support = clip.support_frames(contract.max_frames)
    return window_tensors(frame_window(clip, support), audio_window(clip, support), contract)


class DisplacementDataset(Dataset):
    """Same item contract as SyncTraceDataset, without its two shortcuts.

    Every view of a triplet shares one flip decision, and photometric/gain
    jitter comes from one distribution. Class therefore cannot be inferred
    from the augmentation.
    """

    def __init__(self, clips, contract, generator_config: dict, seed: int = 42,
                 augment: bool = True, loader=None):
        self.clips = clips
        self.contract = contract
        self.options = {
            "severities": tuple(generator_config["severities"]),
            "regions": tuple(generator_config["regions"]),
            "segment_ratio": generator_config["manipulate_frames_ratio"],
            "min_offset_ms": generator_config["min_offset_ms"],
            "max_offset_ms": generator_config["max_offset_ms"],
        }
        if generator_config["max_offset_ms"] > contract.context_margin_s * 1000:
            raise ValueError("max_offset_ms must fit inside data.context_margin_s")
        if not all(0 < value <= 1 for value in self.options["severities"]):
            raise ValueError("severities must lie in (0, 1]")
        self.seed, self.augment, self.epoch = seed, augment, 0
        cache_root = generator_config.get("cache_root")
        self._load = loader or (lambda path: load_sync_clip(cache_root, path, contract))

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = epoch

    def set_augment(self, enabled: bool) -> None:
        self.augment = enabled

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int) -> dict:
        contract = self.contract
        source = self.clips[index]
        clip = self._load(source.video_path)
        support = clip.support_frames(contract.max_frames)
        recipe_seed = self.seed + self.epoch * len(self.clips) + index
        recipe = draw_recipe(random.Random(recipe_seed), support, clip.fps, **self.options)
        real_v, real_a = frame_window(clip, support), audio_window(clip, support)
        fake_v, fake_a, masks = apply_displacement(clip, support, recipe)

        view_rng = random.Random(recipe_seed + 1_000_003)
        flip = self.augment and view_rng.random() < 0.5
        jitters = [ViewJitter.draw(view_rng) if self.augment else ViewJitter() for _ in range(3)]
        if flip:
            real_v, fake_v, masks = real_v[:, :, ::-1], fake_v[:, :, ::-1], masks[:, :, ::-1]
        anchor_a, anchor_v = window_tensors(real_v, real_a, contract, jitters[0])
        pos_a, pos_v = window_tensors(real_v, real_a, contract, jitters[1])
        neg_a, neg_v = window_tensors(fake_v, fake_a, contract, jitters[2])

        visual_gt = np.zeros((contract.max_frames, *masks.shape[1:]), dtype=np.float32)
        visual_gt[:support] = masks
        visual_temporal = visual_gt.reshape(contract.max_frames, -1).any(axis=1)
        attribution = np.zeros((contract.max_frames, 7), dtype=np.float32)
        attribution[visual_temporal, {"lips": 0, "lower_face": 1}[recipe.region]] = 1.0
        temporal = visual_temporal.copy()
        if recipe.audio_shift:
            attribution[:support, 3:] = 1.0
            temporal[:support] = True
        changed = bool(np.any(fake_v != real_v) or np.any(fake_a != real_a))
        severity = torch.tensor(recipe.severity, dtype=torch.float32)
        return {
            "anchor_v": anchor_v, "anchor_a": anchor_a, "pos_v": pos_v, "pos_a": pos_a,
            "neg_v": neg_v, "neg_a": neg_a,
            "severity": severity, "requested_severity": severity.clone(),
            "manipulation_mode": recipe.mode, "donor_strategy": POLICY,
            "visual_offset_frames": torch.tensor(recipe.visual_shift),
            "audio_offset_ms": torch.tensor(round(1000 * recipe.audio_shift / clip.fps)),
            "visual_applied": torch.tensor(bool(visual_temporal.any())),
            "manipulation_effective": torch.tensor(changed),
            "view_flipped": torch.tensor(flip),
            "temporal_gt": torch.from_numpy(temporal).float(),
            "visual_temporal_gt": torch.from_numpy(visual_temporal).float(),
            "visual_gt": torch.from_numpy(visual_gt),
            "attribution_gt": torch.from_numpy(attribution),
            "clip": str(source.video_path),
        }
