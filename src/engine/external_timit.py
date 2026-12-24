"""Paired external diagnostic inputs and donor-pair clustered uncertainty."""

from pathlib import Path

import cv2
import numpy as np
import torch

from src.data.remote_archive import safe_member_path
from src.data.timit import read_pcm
from src.engine.reporting import sha256_file
from src.engine.synchrony_probe import contextual_face_crop


class MissingExternalFace(ValueError):
    pass


def external_frames(path):
    """Read the audited 25-fps stream directly, avoiding duration round-off."""
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or fps != 25:
            raise ValueError("external nominal frame rate changed")
        while len(frames) < 80:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    return frames, fps


def verified_path(root, relative, expected_sha):
    path = Path(root) / safe_member_path(relative)
    if sha256_file(path) != expected_sha:
        raise ValueError(f"external input differs from manifest: {relative}")
    return path


def prepare_external_inputs(root, row, detector, mfcc_function):
    if row["input_kind"] == "video":
        path = verified_path(root, row["video_path"], row["video_sha256"])
        frames, fps = external_frames(path)
        if fps != 25:
            raise ValueError("external nominal frame rate changed")
        if len(frames) != min(80, row["video_frame_count"]):
            raise ValueError("external decoded support differs from the audited video stream")
        # Some publisher videos contain one extra terminal frame. Analyze only
        # the original frame horizon, including on short clips; never shift time.
        frames = frames[:min(80, row["source_frame_count"])]
    elif row["input_kind"] == "jpeg_sequence":
        frames = []
        for record in row["frames"][:80]:
            path = verified_path(root, record["path"], record["sha256"])
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError("external authentic frame is unreadable")
            frames.append(frame)
    else:
        raise ValueError("unknown external input kind")
    if (len(frames) != min(80, row["source_frame_count"]) or len(frames) < 30
            or any(frame.shape != (384, 512, 3) for frame in frames)):
        raise ValueError("external frame support or geometry differs from protocol")
    boxes = []
    for frame in frames[::5]:
        face = detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if face is not None:
            boxes.append((face.x, face.y, face.w, face.h))
    if not boxes:
        raise MissingExternalFace("no face landmarks")
    box = np.median(np.asarray(boxes), axis=0)
    crops = [contextual_face_crop(frame, box) for frame in frames]
    bgr = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).contiguous()
    rgb = torch.from_numpy(np.stack([cv2.cvtColor(cv2.resize(frame, (112, 112)), cv2.COLOR_BGR2RGB)
                                   for frame in crops])).permute(0, 3, 1, 2).contiguous()
    audio_path = verified_path(root, row["audio_path"], row["audio_sha256"])
    pcm = read_pcm(audio_path, 16000)[:51200]
    if len(pcm) < 51200:
        pcm = np.pad(pcm, (0, 51200 - len(pcm)))
    coefficients = torch.from_numpy(mfcc_function(pcm, 16000).T.copy()).float()
    return {"bgr224": bgr, "rgb112": rgb}, coefficients, {
        "frames": len(frames), "crop_box": box.tolist(), "face_detection_count": len(boxes)}


def numpy_auroc(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if len(labels) != len(scores) or not np.isfinite(scores).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("invalid binary external scores")
    positive, negative = int(labels.sum()), int((1 - labels).sum())
    if not positive or not negative:
        raise ValueError("both external classes are required")
    order = np.argsort(scores, kind="stable")
    values, labels = scores[order], labels[order]
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(values)])
    ranks = np.repeat(starts + (sizes + 1) / 2, sizes)
    return float((ranks[labels == 1].sum() - positive * (positive + 1) / 2) / (positive * negative))


def clustered_comparison(rows, model_names, repeats=2000, seed=20261201):
    """Resample the same donor pairs for all models, qualities and originals."""
    clusters = sorted({row["pair_cluster"] for row in rows})
    if len(clusters) < 2:
        raise ValueError("at least two donor-pair clusters are required")
    labels = np.asarray([row["label"] for row in rows])
    scores = {name: np.asarray([row["scores"][name] for row in rows]) for name in model_names}
    subsets = {"combined": np.arange(len(rows))}
    for quality in ("higher_quality", "lower_quality"):
        subsets[quality] = np.asarray([i for i, row in enumerate(rows) if row["quality"] in ("original", quality)])
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(clusters), size=(repeats, len(clusters)))
    output = {}
    for quality, indices in subsets.items():
        members = [np.asarray([i for i in indices if rows[i]["pair_cluster"] == cluster], dtype=int)
                   for cluster in clusters]
        estimates = {name: [] for name in model_names}
        for draw in draws:
            selected = np.concatenate([members[index] for index in draw])
            for name in model_names:
                estimates[name].append(numpy_auroc(labels[selected], scores[name][selected]))
        point = {name: numpy_auroc(labels[indices], values[indices]) for name, values in scores.items()}
        output[quality] = {"n_real": int((labels[indices] == 0).sum()), "n_fake": int(labels[indices].sum()),
                           "models": {name: {"auroc": point[name],
                                     "donor_pair_bootstrap_percentile95": np.quantile(estimates[name], [.025, .975]).tolist()}
                                      for name in model_names},
                           "paired_auroc_difference_vs_reference": {
                               name: {"difference": point[name] - point["reference"],
                                      "donor_pair_bootstrap_percentile95": np.quantile(
                                          np.asarray(estimates[name]) - estimates["reference"], [.025, .975]).tolist()}
                               for name in model_names if name != "reference"}}
    return {"status": "exploratory_not_identity_audited_confirmation", "n_clusters": len(clusters),
            "bootstrap_repeats": repeats, "bootstrap_seed": seed, "subsets": output}
