"""Inference for the experimental local encoder, without teacher weights."""

from pathlib import Path

import torch
from torch import nn

from src.encoder.local_alignment import LocalAlignmentEncoder


def load_local_checkpoint(path, device):
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    required = {"model", "config", "variant", "mfcc_mean", "mfcc_std", "cache_fingerprint"}
    if missing := required.difference(state):
        raise ValueError(f"local checkpoint lacks {sorted(missing)}")
    mean, std = state["mfcc_mean"], state["mfcc_std"]
    if (mean.shape != (13,) or std.shape != (13,) or not torch.isfinite(mean).all()
            or not torch.isfinite(std).all() or (std <= 0).any()):
        raise ValueError("invalid training MFCC normalization")
    model = LocalAlignmentEncoder(**state["config"]["model"])
    model.load_state_dict(state["model"], strict=True)
    # Drop the training adapter. Inference uses only the student's two towers.
    model.teacher_projection = nn.Identity()
    return model.to(device).eval(), state


def score_local_clip(model, state, video_rgb_uint8, mfcc, device):
    config = state["config"]
    size = config["preprocessing"]["frame_size"]
    if (video_rgb_uint8.dtype != torch.uint8 or video_rgb_uint8.ndim != 4
            or video_rgb_uint8.shape[1:] != (3, size, size)
            or mfcc.ndim != 2 or mfcc.shape[0] != 13 or not torch.isfinite(mfcc).all()):
        raise ValueError("expected RGB uint8 frames and finite 13-bin MFCCs")
    frames = video_rgb_uint8.to(device).float().div(127.5).sub(1)
    features = ((mfcc - state["mfcc_mean"][:, None]) / state["mfcc_std"][:, None]).to(device)
    with torch.no_grad():
        video, audio = model.encode_clip(frames, features)
        scores = (video - audio).norm(dim=-1)
    margin = config["preprocessing"]["interior_margin"]
    if len(scores) <= 2 * margin:
        raise ValueError("clip is too short for the registered common-interior score")
    fps = config["preprocessing"]["fps"]
    window = config["preprocessing"]["window_frames"]
    return {
        "status": "experimental_local_alignment_score_not_a_probability",
        "protocol": config["protocol"], "variant": state["variant"],
        "score": float(scores[margin:-margin].mean()),
        "score_type": "mean_unit_embedding_l2_at_zero_lag_common_interior",
        "teacher_required_at_inference": False,
        "inference_params": sum(p.numel() for p in model.parameters()),
        "scored_interval_s": [margin / fps, (len(scores) - margin - 1 + window) / fps],
        "windows": [{"start_s": index / fps, "end_s": (index + window) / fps,
                     "distance": float(score), "included_in_clip_score": margin <= index < len(scores) - margin}
                    for index, score in enumerate(scores.cpu())],
    }
