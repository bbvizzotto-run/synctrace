"""Pure temporal displacement: the corrected SyncTrace pseudo-forgery (v2).

The v1 generator mixed the source audio with a delayed copy of itself, so the
synchronized voice always remained and the negative was an audible echo. Here a
manipulated track is one unmixed copy of the same recording, read from another
moment of the clip. Severity controls only how far it is displaced.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import cv2
import numpy as np

from src.data.sync_clips import SyncClip

POLICY = "displacement_v2"
MODES = ("audio", "visual", "joint")
REGIONS = ("lips", "lower_face")


@dataclass(frozen=True)
class DisplacementRecipe:
    """Offsets in video frames; positive means content from later in the clip."""

    mode: str
    severity: float
    audio_shift: int
    visual_shift: int
    region: str
    segment: tuple[int, int]   # [start, stop) frames whose mouth is displaced


def displacement_frames(severity: float, fps: float, min_offset_ms: float,
                        max_offset_ms: float) -> int:
    offset = min_offset_ms + (max_offset_ms - min_offset_ms) * severity
    return max(1, round(offset * fps / 1000.0))


def draw_recipe(rng: random.Random, support: int, fps: float, severities,
                regions, segment_ratio: float, min_offset_ms: float,
                max_offset_ms: float, modes=MODES) -> DisplacementRecipe:
    severity = rng.choice(tuple(severities))
    mode = rng.choice(tuple(modes))
    direction = rng.choice((-1, 1))
    total = displacement_frames(severity, fps, min_offset_ms, max_offset_ms)
    # In joint recipes the two streams move apart; moving them the same way
    # would cancel the misalignment that the label describes.
    audio = {"audio": total, "visual": 0, "joint": total - total // 2}[mode]
    visual = {"audio": 0, "visual": total, "joint": total // 2}[mode]
    length = max(1, round(support * segment_ratio))
    start = rng.randrange(support - length + 1)
    return DisplacementRecipe(mode, severity, direction * audio, -direction * visual,
                              rng.choice(tuple(regions)), (start, start + length))


def audio_window(clip: SyncClip, support: int, shift: int = 0) -> np.ndarray:
    """Read real samples around the window: no wrap, padding, or blending."""
    step = clip.samples_per_frame
    start = (clip.margin_frames + shift) * step
    stop = start + support * step
    if start < 0 or stop > len(clip.audio):
        raise ValueError("audio displacement exceeds the recorded context")
    return clip.audio[start:stop].copy()


def frame_window(clip: SyncClip, support: int, shift: int = 0) -> np.ndarray:
    start = clip.margin_frames + shift
    if start < 0 or start + support > len(clip.frames):
        raise ValueError("video displacement exceeds the recorded context")
    return clip.frames[start:start + support].copy()


def region_alpha(size: int, lips_box, region: str) -> np.ndarray:
    """Opaque core with a narrow feather that only hides the seam."""
    x, y, w, h = lips_box
    grow_w, grow_h = {"lips": (1.3, 1.6), "lower_face": (1.9, 2.6)}[region]
    mask = np.zeros((size, size), np.float32)
    cv2.ellipse(mask, (round(x + w / 2), round(y + h / 2)),
                (max(2, round(w * grow_w / 2)), max(2, round(h * grow_h / 2))),
                0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(mask, (7, 7), 0)


def apply_displacement(clip: SyncClip, support: int, recipe: DisplacementRecipe):
    """Return (frames, audio, visual_masks) for one unmixed misalignment."""
    frames = frame_window(clip, support)
    masks = np.zeros(frames.shape[:3], dtype=bool)
    if recipe.visual_shift:
        moved = frame_window(clip, support, recipe.visual_shift)
        alpha = region_alpha(frames.shape[1], clip.lips_box, recipe.region)
        start, stop = recipe.segment
        weight = alpha[None, ..., None]
        mixed = frames[start:stop] * (1 - weight) + moved[start:stop] * weight
        frames[start:stop] = np.round(mixed).astype(np.uint8)
        masks[start:stop] = alpha > 0.01
    return frames, audio_window(clip, support, recipe.audio_shift), masks


@dataclass(frozen=True)
class ViewJitter:
    """Synchrony-preserving nuisance change, drawn the same way for all views."""

    contrast: float = 1.0
    brightness: float = 0.0
    gain: float = 1.0

    @classmethod
    def draw(cls, rng: random.Random) -> ViewJitter:
        return cls(rng.uniform(0.85, 1.15), rng.uniform(-0.06, 0.06),
                   10 ** (rng.uniform(-3.0, 3.0) / 20))
