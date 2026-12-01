"""Executable reference, hybrid and compact local-alignment pipelines."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from src.encoder.projected_alignment import ProjectedAudio, ProjectedVisual
from src.encoder.syncnet_reference import SyncNetAudio, SyncNetVisual
from src.engine.reporting import sha256_file

OFFICIAL_SYNCNET_SHA256 = "961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442"


class AlignmentPipeline(nn.Module):
    def __init__(self, visual, audio):
        super().__init__()
        self.visual, self.audio = visual, audio

    def embeddings(self, inputs, mfcc):
        device = next(self.parameters()).device
        frames = inputs[self.visual.input_key].to(device)
        mfcc = mfcc.to(device)
        count = min(len(frames) - 5, 1 + (mfcc.shape[-1] - 20) // 4)
        if count <= 24:
            raise ValueError("insufficient common interior support")
        video = F.normalize(self.visual.encode_clip(frames, count), dim=-1)
        audio = F.normalize(self.audio.encode_clip(mfcc, count), dim=-1)
        return video, audio

    @torch.no_grad()
    def score(self, inputs, mfcc):
        if self.training:
            raise ValueError("pipeline must be in eval mode")
        video, audio = self.embeddings(inputs, mfcc)
        distances = (video - audio).norm(dim=-1)
        return {"score": float(distances[12:-12].mean()),
                "window_distances": distances.cpu().tolist(),
                "status": "development_alignment_distance_not_a_probability",
                "score_type": "unit_l2_zero_lag_common_interior", "n_windows": len(distances)}


def build_pipeline(kind, student_checkpoint, reference_weights=None):
    state = torch.load(student_checkpoint, weights_only=True, map_location="cpu")
    config = state["config"]["model"]
    mean, std = state["mfcc_mean"], state["mfcc_std"]
    if (mean.shape != (13,) or std.shape != (13,) or not torch.isfinite(mean).all()
            or not torch.isfinite(std).all() or (std <= 0).any()):
        raise ValueError("invalid authentic-training normalization")
    metadata = {"kind": kind, "student_config": config, "mfcc_mean": mean, "mfcc_std": std,
                "student_checkpoint_sha256": sha256_file(student_checkpoint),
                "cache_index_sha256": state["cache_index_sha256"],
                "teacher_weights_sha256": OFFICIAL_SYNCNET_SHA256,
                "upstream_notice": "Copyright (c) 2016-present Joon Son Chung; MIT; third_party/SYNCNET_NOTICE.md",
                "pretraining_identity_overlap": "not_audited"}
    if kind not in {"reference", "hybrid", "compact"}:
        raise ValueError("unknown alignment pipeline kind")
    if kind in {"reference", "hybrid"}:
        if reference_weights is None or sha256_file(reference_weights) != OFFICIAL_SYNCNET_SHA256:
            raise ValueError("official reference weights differ from the cached target coordinate system")
        official = torch.load(reference_weights, weights_only=True, map_location="cpu")
        visual = SyncNetVisual()
        visual.load_state_dict({key: value for key, value in official.items() if key in visual.state_dict()}, strict=True)
    else:
        visual = ProjectedVisual(config)
        visual.load_student(state["model"])
    if kind == "reference":
        audio = SyncNetAudio()
        audio.load_state_dict({key: value for key, value in official.items() if key in audio.state_dict()}, strict=True)
    else:
        audio = ProjectedAudio(config, mean, std)
        audio.load_student(state["model"])
    return AlignmentPipeline(visual, audio).eval(), metadata


def save_bundle(path, model, metadata):
    target = Path(path)
    if target.exists():
        raise ValueError("preserve previous pipeline bundles")
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "metadata": metadata}, target)


def load_bundle(path, device):
    state = torch.load(path, weights_only=True, map_location="cpu")
    metadata = state["metadata"]
    kind = metadata["kind"]
    if kind not in {"reference", "hybrid", "compact"}:
        raise ValueError("unknown bundle kind")
    visual = ProjectedVisual(metadata["student_config"]) if kind == "compact" else SyncNetVisual()
    audio = (SyncNetAudio() if kind == "reference" else
             ProjectedAudio(metadata["student_config"], metadata["mfcc_mean"], metadata["mfcc_std"]))
    model = AlignmentPipeline(visual, audio)
    model.load_state_dict(state["state"], strict=True)
    return model.to(device).eval(), metadata


def ensure_control_bundles(directory, student_checkpoint, reference_weights):
    directory = Path(directory)
    paths = {}
    for name, kind in (("reference", "reference"), ("hybrid", "hybrid"), ("compact_initial", "compact")):
        path = directory / (name + ".pt")
        if path.exists():
            _, metadata = load_bundle(path, torch.device("cpu"))
            if metadata["kind"] != kind or metadata["student_checkpoint_sha256"] != sha256_file(student_checkpoint):
                raise ValueError("existing control bundle has different provenance")
        else:
            model, metadata = build_pipeline(kind, student_checkpoint, reference_weights)
            save_bundle(path, model, metadata)
        paths[name] = path
    return paths
