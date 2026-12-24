"""Mouth-centred 25 fps clips with real temporal context, plus a disk cache.

This module must not import torch. On Kaggle the MediaPipe pin needs NumPy 1.x,
so the cache is built in an isolated environment and only read by training.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CACHE_VERSION = 1
RELEASE_DIRS = ("RealVideo-RealAudio", "RealVideo-FakeAudio",
                "FakeVideo-RealAudio", "FakeVideo-FakeAudio")
MIN_SUPPORT_S = 1.0


class UnusableClip(ValueError):
    """The clip cannot honour the input contract (recorded, never hidden)."""


@dataclass
class SyncClip:
    """Aligned RGB crops and PCM covering margin + analysis window + margin."""

    frames: np.ndarray       # (F, S, S, 3) uint8, one frame every 1/fps seconds
    audio: np.ndarray        # (N,) float32 mono, same origin as frames
    lips_box: tuple          # (x, y, w, h) in crop pixels
    fps: float
    sample_rate: int
    margin_s: float

    @property
    def margin_frames(self) -> int:
        return round(self.margin_s * self.fps)

    @property
    def samples_per_frame(self) -> int:
        return round(self.sample_rate / self.fps)

    def support_frames(self, max_frames: int) -> int:
        """Frames usable by every view, leaving real context on both sides."""
        available = min(len(self.frames), len(self.audio) // self.samples_per_frame)
        return min(max_frames, available - 2 * self.margin_frames)


def cache_key(path: str | Path) -> str:
    """Name a clip by its position inside the release, not by the local root."""
    parts = Path(path).parts
    for index, part in enumerate(parts):
        if part in RELEASE_DIRS:
            return "/".join(parts[index:])
    raise ValueError(f"clip is outside a FakeAVCeleb release directory: {path}")


def cache_path(root: str | Path, path: str | Path) -> Path:
    digest = hashlib.sha256(cache_key(path).encode("utf-8")).hexdigest()
    return Path(root) / digest[:2] / f"{digest}.npz"


def cache_settings(contract) -> str:
    """Everything that changes cached pixels or samples, as a stable string."""
    return (f"v{CACHE_VERSION}|fps={contract.fps:g}|size={contract.frame_size}|"
            f"sr={contract.sample_rate}|margin={contract.context_margin_s:g}|"
            f"window={contract.max_duration_s:g}|crop={contract.crop}")


def mouth_square(face_box, lips_box) -> tuple[int, int, int]:
    """Clip-level square around the lips: (x0, y0, side)."""
    _, _, face_w, _ = face_box
    x, y, w, h = lips_box
    if min(face_w, w, h) <= 0:
        raise UnusableClip("degenerate face landmarks")
    side = max(8, round(0.7 * face_w))
    return round(x + w / 2 - side / 2), round(y + h / 2 - side / 2), side


def crop_square(frame: np.ndarray, square, size: int) -> np.ndarray:
    x0, y0, side = square
    height, width = frame.shape[:2]
    pad = max(0, -x0, -y0, x0 + side - width, y0 + side - height)
    if pad:
        frame = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0 = x0 + pad, y0 + pad
    return cv2.resize(frame[y0:y0 + side, x0:x0 + side], (size, size),
                      interpolation=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR)


def read_frames(path: str | Path, fps: float, count: int) -> list[np.ndarray]:
    """Sample by timestamp so that frame i is always shown at i / fps seconds."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise UnusableClip("cannot open video")
        source_fps = capture.get(cv2.CAP_PROP_FPS) or fps
        frames, source_index = [], -1
        frame = None
        for index in range(count):
            wanted = int(index * source_fps / fps + 0.5)
            while source_index < wanted:
                ok, frame = capture.read()
                if not ok:
                    return frames
                source_index += 1
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return frames
    finally:
        capture.release()


def build_sync_clip(path: str | Path, contract, detector) -> SyncClip:
    """Decode, locate the mouth once per clip, and keep the raw waveform."""
    from src.data.dataloaders import extract_audio

    seconds = contract.max_duration_s + 2 * contract.context_margin_s
    frames = read_frames(path, contract.fps, round(seconds * contract.fps))
    if not frames:
        raise UnusableClip("no decodable frames")
    faces, lips = [], []
    for frame in frames[::5]:
        region = detector.detect(frame)
        if region is not None:
            faces.append((region.x, region.y, region.w, region.h))
            lips.append(region.lips_box)
    if not faces:
        raise UnusableClip("no face landmarks")
    face, lip = np.median(faces, axis=0), np.median(lips, axis=0)
    square = mouth_square(face, lip)
    scale = contract.frame_size / square[2]
    crops = np.stack([crop_square(frame, square, contract.frame_size) for frame in frames])
    samples = int(seconds * contract.sample_rate)
    audio = _real_audio(extract_audio(Path(path), contract.sample_rate, samples))
    clip = SyncClip(crops, audio,
                    tuple(float(v) for v in ((lip[0] - square[0]) * scale, (lip[1] - square[1]) * scale,
                                             lip[2] * scale, lip[3] * scale)),
                    contract.fps, contract.sample_rate, contract.context_margin_s)
    if clip.support_frames(contract.max_frames) < round(MIN_SUPPORT_S * contract.fps):
        raise UnusableClip("shorter than the analysis window plus temporal context")
    return clip


def _real_audio(audio: np.ndarray) -> np.ndarray:
    """Drop the digital-zero tail that extract_audio appends to short tracks."""
    used = np.flatnonzero(audio)
    if not len(used):
        raise UnusableClip("silent audio track")
    return audio[:used[-1] + 1]


def save_sync_clip(target: Path, clip: SyncClip, settings: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.stem}.{os.getpid()}.tmp.npz")
    pcm = np.clip(np.round(clip.audio * 32768.0), -32768, 32767).astype(np.int16)
    np.savez(temporary, frames=clip.frames, pcm=pcm, lips_box=np.asarray(clip.lips_box),
             fps=clip.fps, sample_rate=clip.sample_rate, margin_s=clip.margin_s, settings=settings)
    temporary.replace(target)


def load_sync_clip(root: str | Path, path: str | Path, contract) -> SyncClip:
    target = cache_path(root, path)
    if not target.is_file():
        raise FileNotFoundError(
            f"no cached clip for {cache_key(path)}; run scripts/build_sync_cache.py")
    with np.load(target, allow_pickle=False) as data:
        if str(data["settings"]) != cache_settings(contract):
            raise ValueError(f"cached clip uses other settings: {data['settings']}")
        return SyncClip(data["frames"], data["pcm"].astype(np.float32) / 32768.0,
                        tuple(data["lips_box"].tolist()), float(data["fps"]),
                        int(data["sample_rate"]), float(data["margin_s"]))


def load_exclusions(root: str | Path) -> list[dict]:
    """Clips that the cache builder rejected, with the reason for each."""
    path = Path(root) / "index.json"
    if not path.is_file():
        raise FileNotFoundError(f"cache index not found: {path}; run scripts/build_sync_cache.py")
    return json.loads(path.read_text(encoding="utf-8"))["excluded"]
