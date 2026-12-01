"""
SyncTrace — Benchmark Dataloaders
===================================
Loads authentic talking-head clips from the standard audio-visual deepfake
benchmarks and feeds them to the PseudoForgeryGenerator.

Datasets (all open-access, request via their official pages):
  - FakeAVCeleb:      https://zenodo.org/records/7259623  (real videos only)
  - AV-LipSync-TIMIT: https://github.com/omkar137/avspoof  (real videos only)
  - IDForge (optional extension): multimodal forgery benchmark

Only REAL videos are ever loaded into the training loop. Fake samples are
produced on-the-fly by the pseudo-forgery generator with severity labels,
so no synthetic dataset is ever required for training.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class AVClip:
    """An authentic audio-visual clip."""
    video_path: Path
    audio_path: Path
    speaker_id: str
    metadata: dict


class FakeAVCelebLoader:
    """Loads REAL videos from the FakeAVCeleb benchmark.

    Supported layouts include the official v1.2 extraction
    (``RealVideo-RealAudio/<race>/<gender>/<id>/<clip>.mp4``), a parent
    directory containing ``FakeAVCeleb_v1.2``, and the legacy
    ``VideoData/Real`` layout.
    """

    OFFICIAL_REAL_DIR = "RealVideo-RealAudio"

    def __init__(self, root: Path, sample_rate: int = 16000,
                 max_duration_s: float = 3.2, max_clips: int | None = None):
        self.root = Path(root)
        self.sample_rate = sample_rate
        self.max_duration_s = max_duration_s
        self.max_clips = max_clips

    def real_root(self) -> Path:
        """Resolve the authentic-video directory from known extractions."""
        candidates = (
            self.root / self.OFFICIAL_REAL_DIR,
            self.root / "FakeAVCeleb_v1.2" / self.OFFICIAL_REAL_DIR,
            self.root / "VideoData" / "Real",
        )
        for candidate in candidates:
            if candidate.is_dir():
                return candidate
        rendered = "\n  - ".join(str(candidate) for candidate in candidates)
        raise FileNotFoundError(
            "FakeAVCeleb authentic-video directory not found. Checked:\n"
            f"  - {rendered}")

    def _iter_videos(self) -> list[Path]:
        videos = sorted(self.real_root().rglob("*.mp4"))
        if not videos:
            raise FileNotFoundError(
                f"no authentic MP4 files found under {self.real_root()}")
        if self.max_clips is None or self.max_clips >= len(videos):
            return videos
        if self.max_clips < 3:
            raise ValueError("max_clips must be at least 3 for identity splits")
        # Prefer one clip per identity and sample those identities across the
        # sorted directory tree. This keeps pilots diverse and preserves the
        # identity-disjoint split contract.
        by_speaker: dict[str, list[Path]] = {}
        for video in videos:
            by_speaker.setdefault(video.parent.name, []).append(video)
        speaker_groups = sorted(by_speaker.values(), key=lambda group: group[0])
        if self.max_clips <= len(speaker_groups):
            indices = np.linspace(
                0, len(speaker_groups) - 1, self.max_clips).astype(int)
            return [speaker_groups[index][0] for index in indices]

        selected = [group[0] for group in speaker_groups]
        selected_set = set(selected)
        remaining = [video for video in videos if video not in selected_set]
        extra_count = self.max_clips - len(selected)
        indices = np.linspace(0, len(remaining) - 1, extra_count).astype(int)
        return selected + [remaining[index] for index in indices]

    def load(self) -> list[AVClip]:
        base = self.real_root()
        clips = []
        for video in self._iter_videos():
            speaker = video.parent.name
            relative_parts = video.relative_to(base).parts
            metadata = {
                "benchmark": "fakeavceleb",
                "type": self.OFFICIAL_REAL_DIR,
                "relative_path": video.relative_to(base).as_posix(),
            }
            if len(relative_parts) >= 4:
                metadata.update({
                    "race": relative_parts[0],
                    "gender": relative_parts[1],
                })
            elif len(relative_parts) >= 2:
                metadata["group"] = relative_parts[0]
            clips.append(AVClip(
                video_path=video, audio_path=video,  # audio extracted below
                speaker_id=speaker,
                metadata=metadata,
            ))
        return clips


class AVLipSyncTIMITLoader:
    """Loads REAL videos from AV-LipSync-TIMIT.

    Expected layout (after extraction):
      avspoof/
        TIMIT/
          <speaker_id>.mp4
    """

    def __init__(self, root: Path, sample_rate: int = 16000,
                 max_duration_s: float = 3.2, max_clips: int | None = None):
        self.root = Path(root)
        self.sample_rate = sample_rate
        self.max_duration_s = max_duration_s
        self.max_clips = max_clips

    def _iter_videos(self) -> list[Path]:
        base = self.root / "TIMIT"
        if not base.exists():
            raise FileNotFoundError(
                f"AV-LipSync-TIMIT root not found at {base}. Clone from "
                "https://github.com/omkar137/avspoof")
        return sorted(base.glob("*.mp4"))[: self.max_clips]

    def load(self) -> list[AVClip]:
        return [
            AVClip(video_path=v, audio_path=v, speaker_id=v.stem,
                   metadata={"benchmark": "avlipsync-timit"})
            for v in self._iter_videos()
        ]


# ---------------------------------------------------------------------------
# Frame / audio extraction utilities
# ---------------------------------------------------------------------------

def extract_frames(video_path: Path, max_frames: int = 32,
                   target_size: int = 112, fps: float = 25.0,
                   max_duration_s: float | None = None) -> np.ndarray:
    """Extracts up to max_frames evenly spaced frames at target fps.

    Returns (F, H, W, 3) RGB uint8.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n_frames <= 0:
        if max_duration_s is None:
            cap.release()
            raise RuntimeError(f"unknown frame count for {video_path}; specify a duration")
        n_frames = int(max_duration_s * src_fps)
    n_frames = max(1, n_frames)
    if max_duration_s is not None:
        n_frames = min(n_frames, max(1, int(src_fps * max_duration_s)))

    # Evenly spaced frame selection inside the same bounded time window used
    # by audio preprocessing.
    indices = np.linspace(0, n_frames - 1, max_frames).astype(int)
    selected = set(indices.tolist())

    frames = []
    idx = 0
    while cap.isOpened() and idx <= indices[-1]:
        ret, frame = cap.read()
        if not ret:
            break
        if idx in selected and len(frames) < max_frames:
            frame = cv2.resize(frame, (target_size, target_size))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        idx += 1
    cap.release()

    if not frames:
        raise RuntimeError(f"no frames extracted from {video_path}")
    arr = np.stack(frames)
    # pad or truncate to exactly max_frames
    if arr.shape[0] < max_frames:
        pad = np.repeat(arr[-1:], max_frames - arr.shape[0], axis=0)
        arr = np.concatenate([arr, pad])
    return arr[:max_frames]


def extract_audio(video_or_audio_path: Path, sample_rate: int = 16000,
                  max_samples: int = 16000 * 8) -> np.ndarray:
    """Extract mono waveform via ffmpeg, failing on missing/invalid audio."""
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(prefix="synctrace-audio-") as tmp_dir:
        wav_path = Path(tmp_dir) / "audio.wav"
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(video_or_audio_path),
            "-ac", "1", "-ar", str(sample_rate),
            "-t", str(max_samples / sample_rate),
            str(wav_path),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            from scipy.io import wavfile
            actual_rate, data = wavfile.read(wav_path)
            if actual_rate != sample_rate:
                raise RuntimeError(
                    f"ffmpeg returned {actual_rate} Hz instead of {sample_rate} Hz")
            if np.issubdtype(data.dtype, np.integer):
                scale = max(abs(np.iinfo(data.dtype).min), np.iinfo(data.dtype).max)
                audio = data.astype(np.float32) / float(scale)
            else:
                audio = data.astype(np.float32)
        except FileNotFoundError as exc:
            raise RuntimeError("ffmpeg is required for audio extraction") from exc
        except subprocess.CalledProcessError as exc:
            message = exc.stderr.decode(errors="replace").strip()
            raise RuntimeError(
                f"failed to extract audio from {video_or_audio_path}: {message}"
            ) from exc
    if len(audio) < max_samples:
        audio = np.pad(audio, (0, max_samples - len(audio)))
    return audio[:max_samples]
