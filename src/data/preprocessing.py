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

    def __post_init__(self):
        for name in ("sample_rate", "mel_frames", "max_frames", "frame_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 < self.max_duration_s < float("inf"):
            raise ValueError("max_duration_s must be finite and positive")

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
        return asdict(self)


def extract_inputs(path: str | Path, contract: Preprocessing):
    """Return unbatched float tensors, mel (80,L) and RGB video (T,3,H,W)."""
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
