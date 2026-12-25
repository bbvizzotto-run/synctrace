"""Score clips one at a time, so a dataset larger than memory can be evaluated."""

from __future__ import annotations

import numpy as np
import torch

from scripts.score_relative_sync import CONDITIONS, lag_curve
from src.encoder.local_alignment import LocalAlignmentEncoder


def load_student(path, architecture, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = LocalAlignmentEncoder(**architecture).to(device).eval()
    model.load_state_dict(state["model"])
    return model, state["mfcc_mean"][:, None], state["mfcc_std"][:, None]


@torch.no_grad()
def embed(sample: dict, students: dict, device) -> dict:
    """Teacher and latent student streams of one clip; the frames are not kept."""
    count = sample["n_windows"]
    streams = {"teacher": (sample["teacher_v"].cpu(), sample["teacher_a"].cpu())}
    frames = sample["video"].to(device).float().div(127.5).sub(1)
    for name, (model, mean, std) in students.items():
        pair = model.encode_clip(frames, ((sample["mfcc"] - mean) / std).to(device))
        streams[name] = tuple(part[:count].cpu() for part in pair)
    return streams


@torch.no_grad()
def lag_curves(pairs: list[tuple], donor: list[int], max_lag: int, device, project=None) -> dict:
    """Curves of every clip under each condition. Without a projection, distances are raw."""
    def stream(index, part):
        value = pairs[index][part].to(device)
        return value if project is None else project(value)

    curves = {name: [] for name in CONDITIONS}
    for index, other in enumerate(donor):
        video, audio = stream(index, 0), stream(index, 1)
        for name, pair in zip(CONDITIONS, ((video, audio), (video, stream(other, 1)), (stream(other, 0), audio)),
                              strict=True):
            curves[name].append(lag_curve(*pair, max_lag, project is not None))
    return {name: np.stack(values) for name, values in curves.items()}
