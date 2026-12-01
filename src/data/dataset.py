"""
SyncTrace — PyTorch Dataset for self-supervised contrastive training
====================================================================
On-the-fly pseudo-forgery generation from authentic clips. Each __getitem__
returns an anchor view (authentic augmentation), a positive view (second
augmentation of the same clip) and a negative pseudo-forgery with its
continuous severity label and automatic localization GT.
"""

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.dataloaders import (
    AVClip,
    AVLipSyncTIMITLoader,
    FakeAVCelebLoader,
    extract_audio,
    extract_frames,
)
from src.data.pseudo_forgery_generator import ForgeryRecipe, PseudoForgeryGenerator


def _mel_spectrogram(waveform: np.ndarray, sample_rate: int = 16000,
                     n_mels: int = 80, win_ms: int = 25, hop_ms: int = 10):
    """Tiny log-mel spectrogram without external deps (torchaudio fallback)."""
    try:
        import torchaudio.transforms as T
        t = T.MelSpectrogram(sample_rate=sample_rate, n_fft=512,
                             win_length=int(sample_rate * win_ms / 1000),
                             hop_length=int(sample_rate * hop_ms / 1000),
                             n_mels=n_mels)
        spec = t(torch.from_numpy(waveform))
        return (spec + 1e-6).log().numpy()
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "torchaudio with a working PyTorch backend is required to "
            "compute log-mel features; zero-valued fallback features are disabled"
        ) from exc


def fit_mel_length(spectrogram: np.ndarray, frames: int = 320) -> np.ndarray:
    """Pad or crop a log-mel spectrogram to the model's fixed time axis."""
    if spectrogram.ndim != 2:
        raise ValueError("expected a 2-D (mel, time) spectrogram")
    if spectrogram.shape[1] < frames:
        return np.pad(spectrogram, ((0, 0), (0, frames - spectrogram.shape[1])))
    return spectrogram[:, :frames]


class SyncTraceDataset(Dataset):
    """Contrastive dataset: (anchor, positive, negative, severity, gt)."""

    def __init__(self, clips: list[AVClip], generator: PseudoForgeryGenerator,
                 sample_rate: int = 16000, max_frames: int = 16,
                 max_duration_s: float = 3.2, mel_frames: int = 320,
                 cache_audio: bool = True, severity_values: tuple[float, ...] = (0.3, 0.6, 1.0),
                 regions: tuple[str, ...] = ("lips", "lower_face"),
                 manipulate_frames_ratio: float = 0.6, seed: int = 42,
                 donor_strategy: str = "self_temporal",
                 augment: bool = True, frame_size: int = 112):
        self.clips = clips
        self.generator = generator
        self.sample_rate = sample_rate
        self.max_frames = max_frames
        self.frame_size = frame_size
        self.max_duration_s = max_duration_s
        self.mel_frames = mel_frames
        self.cache_audio = cache_audio
        self.severity_values = tuple(value for value in severity_values if value > 0.0)
        if not self.severity_values:
            raise ValueError("severity_values must include at least one positive value")
        self.regions = regions
        self.manipulate_frames_ratio = manipulate_frames_ratio
        self.seed = seed
        if donor_strategy not in {"self_temporal", "cross_identity"}:
            raise ValueError(
                "donor_strategy must be 'self_temporal' or 'cross_identity'")
        self.donor_strategy = donor_strategy
        self.augment = augment
        self.epoch = 0
        self._audio_cache = {}

    def set_epoch(self, epoch: int) -> None:
        """Select a deterministic, epoch-specific pseudo-forgery recipe."""
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = epoch

    def set_augment(self, enabled: bool) -> None:
        """Enable training views or deterministic raw evaluation views."""
        self.augment = enabled

    @classmethod
    def from_config(cls, config: dict) -> "SyncTraceDataset":
        """Builds the dataset from the data section of config/train.yaml."""
        d = config["data"]
        root = Path(d["root"])
        if d["benchmark"] == "fakeavceleb":
            clips = FakeAVCelebLoader(
                root, sample_rate=d["sample_rate"],
                max_duration_s=d.get("max_duration_s", 3.2),
                max_clips=d.get("max_clips")).load()
        elif d["benchmark"] == "avlipsync-timit":
            clips = AVLipSyncTIMITLoader(
                root, sample_rate=d["sample_rate"],
                max_duration_s=d.get("max_duration_s", 3.2),
                max_clips=d.get("max_clips")).load()
        else:
            raise ValueError(f"unknown benchmark {d['benchmark']}")
        generator_config = d["generator"]
        gen = PseudoForgeryGenerator(backend=generator_config["backend"],
                                     seed=generator_config["seed"])
        return cls(clips, gen, sample_rate=d["sample_rate"],
                   frame_size=config["model"].get("frame_size", 112),
                   max_frames=d["max_frames"],
                   max_duration_s=d.get("max_duration_s", 3.2),
                   mel_frames=d.get("mel_frames", 320),
                   severity_values=tuple(generator_config["severities"]),
                   regions=tuple(generator_config["regions"]),
                   manipulate_frames_ratio=generator_config["manipulate_frames_ratio"],
                   seed=generator_config["seed"],
                   donor_strategy=generator_config.get(
                       "donor_strategy", "self_temporal"))

    def _get_audio(self, clip: AVClip) -> np.ndarray:
        if self.cache_audio and clip.video_path in self._audio_cache:
            return self._audio_cache[clip.video_path]
        audio = extract_audio(
            clip.video_path, self.sample_rate,
            max_samples=int(self.sample_rate * self.max_duration_s))
        if self.cache_audio:
            self._audio_cache[clip.video_path] = audio
        return audio

    def _augment(self, frames: np.ndarray, audio: np.ndarray, flip: bool):
        """Cheap authentic augmentation: random horizontal flip + time crop."""
        frames = frames.copy()
        if self.augment and flip:
            frames = frames[:, :, ::-1].copy()
        audio = audio.copy()
        return frames, audio

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int):
        clip = self.clips[idx]
        recipe_seed = self.seed + self.epoch * len(self.clips) + idx
        frames = extract_frames(
            clip.video_path, max_frames=self.max_frames,
            target_size=self.frame_size,
            max_duration_s=self.max_duration_s)
        audio = self._get_audio(clip)

        # anchor & positive: two authentic augmented views of the same clip
        view_rng = random.Random(recipe_seed + 1_000_003)
        anchor_flip = view_rng.random() > 0.5
        anchor_v, anchor_a = self._augment(frames, audio, anchor_flip)
        pos_v, pos_a = self._augment(frames, audio, not anchor_flip)

        # Prefer within-clip temporal perturbations. They preserve identity and
        # stop the model from solving the task through speaker/timbre cues.
        candidates = [i for i, candidate in enumerate(self.clips)
                      if candidate.speaker_id != clip.speaker_id]
        rng = random.Random(recipe_seed)
        requested_severity = rng.choice(self.severity_values)
        mode = rng.choice(("visual", "audio", "joint"))
        temporal_direction = rng.choice((-1, 1))
        if self.donor_strategy == "cross_identity" and candidates:
            donor = self.clips[candidates[recipe_seed % len(candidates)]]
            donor_frames = extract_frames(
                donor.video_path, max_frames=self.max_frames,
                target_size=self.frame_size,
                max_duration_s=self.max_duration_s)
            donor_audio = self._get_audio(donor)
            visual_offset_frames = 0
        else:
            donor = clip
            donor_frames = frames
            donor_audio = audio
            visual_offset_frames = max(
                1, round(requested_severity * max(1, self.max_frames // 4)))
            visual_offset_frames *= temporal_direction
        # Keep the requested value as the combined target. Joint recipes split
        # it equally instead of accidentally doubling/capping the label.
        visual_severity = requested_severity if mode == "visual" else (
            requested_severity / 2 if mode == "joint" else 0.0)
        audio_severity = requested_severity if mode == "audio" else (
            requested_severity / 2 if mode == "joint" else 0.0)
        recipe = ForgeryRecipe(
            visual_severity=visual_severity, audio_severity=audio_severity,
            audio_offset_ms=(
                temporal_direction * int(80 + 220 * requested_severity)
                if audio_severity else 0),
            visual_offset_frames=(
                visual_offset_frames if visual_severity else 0),
            region=rng.choice(self.regions), donor_video_path=str(donor.video_path),
            rng_seed=recipe_seed,
        )
        forgery = self.generator.generate(
            frames, audio, donor_frames, donor_audio,
            self.sample_rate, recipe, self.manipulate_frames_ratio)
        visual_applied = bool(forgery.visual_gt_masks.any())
        if recipe.visual_severity > 0.0 and not visual_applied:
            # A missed face must never create a mislabeled, unchanged
            # negative. Preserve the requested severity with an audio-only
            # fallback and record that fact for campaign diagnostics.
            mode = f"{mode}_audio_fallback"
            recipe = ForgeryRecipe(
                visual_severity=0.0,
                audio_severity=requested_severity,
                audio_offset_ms=(
                    temporal_direction * int(80 + 220 * requested_severity)),
                region=recipe.region,
                donor_video_path=str(donor.video_path),
                rng_seed=recipe_seed,
            )
            forgery = self.generator.generate(
                frames, audio, donor_frames, donor_audio,
                self.sample_rate, recipe, self.manipulate_frames_ratio)

        changed = bool(
            np.any(forgery.frames != frames) or
            not np.allclose(forgery.audio, audio, rtol=0.0, atol=1e-7))
        if not changed:
            if not candidates:
                raise RuntimeError(
                    f"could not create an effective pseudo-forgery for {clip.video_path}")
            # Exceptional rescue for silent/static clips. This path is
            # measured separately because it may reintroduce identity cues.
            rescue = self.clips[candidates[recipe_seed % len(candidates)]]
            rescue_audio = self._get_audio(rescue)
            mode = f"{mode}_cross_identity_fallback"
            recipe = ForgeryRecipe(
                visual_severity=0.0,
                audio_severity=requested_severity,
                audio_offset_ms=(
                    temporal_direction * int(80 + 220 * requested_severity)),
                region=recipe.region,
                donor_video_path=str(rescue.video_path),
                rng_seed=recipe_seed,
            )
            forgery = self.generator.generate(
                frames, audio, frames, rescue_audio,
                self.sample_rate, recipe, self.manipulate_frames_ratio)
            changed = not np.allclose(
                forgery.audio, audio, rtol=0.0, atol=1e-7)
            if not changed:
                raise RuntimeError(
                    f"pseudo-forgery rescue was ineffective for {clip.video_path}")

        # Report the final recipe, not a visual attempt that was replaced by
        # one of the explicit audio fallbacks above.
        visual_applied = bool(forgery.visual_gt_masks.any())

        attribution_gt = np.zeros((self.max_frames, 7), dtype=np.float32)
        visual_temporal_gt = forgery.visual_gt_masks.reshape(self.max_frames, -1).any(axis=1)
        if recipe.visual_severity > 0:
            region_index = {"lips": 0, "lower_face": 1, "full_face": 2}[recipe.region]
            attribution_gt[visual_temporal_gt, region_index] = 1.0
        if recipe.audio_severity > 0:
            attribution_gt[:, 3:] = 1.0

        return {
            "anchor_v": torch.from_numpy(anchor_v).permute(0, 3, 1, 2).float() / 255.0,
            "anchor_a": torch.from_numpy(fit_mel_length(
                _mel_spectrogram(anchor_a, self.sample_rate), self.mel_frames)).float(),
            "pos_v": torch.from_numpy(pos_v).permute(0, 3, 1, 2).float() / 255.0,
            "pos_a": torch.from_numpy(fit_mel_length(
                _mel_spectrogram(pos_a, self.sample_rate), self.mel_frames)).float(),
            "neg_v": torch.from_numpy(forgery.frames).permute(0, 3, 1, 2).float() / 255.0,
            "neg_a": torch.from_numpy(fit_mel_length(
                _mel_spectrogram(forgery.audio, self.sample_rate), self.mel_frames)).float(),
            "severity": torch.tensor(forgery.severity, dtype=torch.float32),
            "requested_severity": torch.tensor(
                requested_severity, dtype=torch.float32),
            "manipulation_mode": mode,
            "donor_strategy": (
                "cross_identity_fallback" if "cross_identity_fallback" in mode
                else self.donor_strategy),
            "visual_offset_frames": torch.tensor(
                recipe.visual_offset_frames, dtype=torch.int64),
            "audio_offset_ms": torch.tensor(
                recipe.audio_offset_ms, dtype=torch.int64),
            "visual_applied": torch.tensor(visual_applied),
            "manipulation_effective": torch.tensor(changed),
            "temporal_gt": torch.from_numpy(forgery.temporal_gt).float(),
            "visual_temporal_gt": torch.from_numpy(visual_temporal_gt).float(),
            "visual_gt": torch.from_numpy(forgery.visual_gt_masks).float(),
            "attribution_gt": torch.from_numpy(attribution_gt),
            "clip": str(clip.video_path),
        }
