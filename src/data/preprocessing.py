"""The input contract shared by training, evaluation, export and the demo."""

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Preprocessing:
    sample_rate: int = 16000
    max_duration_s: float = 3.2
    mel_frames: int = 320
    max_frames: int = 16
    frame_size: int = 112
    # Defaults describe the frozen v1 contract: evenly spaced full frames.
    fps: float | None = None
    crop: str = "full_frame"
    context_margin_s: float = 0.0

    def __post_init__(self):
        for name in ("sample_rate", "mel_frames", "max_frames", "frame_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 < self.max_duration_s < float("inf"):
            raise ValueError("max_duration_s must be finite and positive")
        if (self.fps is None) != (self.crop == "full_frame"):
            raise ValueError("a mouth crop requires a fixed fps, and full frames must not set one")
        if self.crop not in {"full_frame", "mouth"}:
            raise ValueError("crop must be 'full_frame' or 'mouth'")
        if self.fps is not None:
            if not 0 < self.fps < float("inf") or not 0 < self.context_margin_s < float("inf"):
                raise ValueError("a fixed-rate contract needs positive fps and context_margin_s")
            if self.max_frames != round(self.fps * self.max_duration_s):
                raise ValueError("max_frames must equal fps * max_duration_s")

    @classmethod
    def from_config(cls, config: dict):
        data, model = config["data"], config["model"]
        contract = cls(**{
            name: data.get(name, field.default)
            for name, field in cls.__dataclass_fields__.items()
            if name != "frame_size"
        }, frame_size=model.get("frame_size", 112))
        if model.get("num_frames", 16) != contract.max_frames:
            raise ValueError("model.num_frames must equal data.max_frames")
        return contract

    def to_dict(self):
        values = asdict(self)
        if self.fps is None:
            # Keep v1 reports and ONNX sidecars byte-compatible.
            for name in ("fps", "crop", "context_margin_s"):
                del values[name]
        return values


def extract_inputs(path: str | Path, contract: Preprocessing, cache_root=None):
    """Return unbatched float tensors, mel (80,L) and RGB video (T,3,H,W)."""
    if contract.crop == "mouth":
        return _extract_mouth_inputs(path, contract, cache_root)
    import numpy as np
    import torch

    from src.data.dataloaders import extract_audio, extract_frames
    from src.data.dataset import _mel_spectrogram, fit_mel_length

    audio = extract_audio(Path(path), contract.sample_rate,
                          int(contract.sample_rate * contract.max_duration_s))
    frames = extract_frames(Path(path), contract.max_frames,
                            target_size=contract.frame_size,
                            max_duration_s=contract.max_duration_s)
    mel = fit_mel_length(_mel_spectrogram(audio, contract.sample_rate),
                         contract.mel_frames)
    video = frames.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    return (torch.from_numpy(np.ascontiguousarray(mel)).float(),
            torch.from_numpy(np.ascontiguousarray(video)).float())


def _extract_mouth_inputs(path, contract, cache_root):
    from src.data.displacement_dataset import authentic_tensors
    from src.data.sync_clips import build_sync_clip, load_sync_clip

    if cache_root is not None:
        return authentic_tensors(load_sync_clip(cache_root, path, contract), contract)
    from src.data.facemesh_backend import FaceMeshDetector

    return authentic_tensors(build_sync_clip(path, contract, FaceMeshDetector()), contract)
