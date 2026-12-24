"""Geometry and equal-support lag scores for an optional SyncNet diagnostic.

Crop geometry adapted from SyncNet, copyright (c) 2016-present Joon Son Chung.
MIT notice: third_party/SYNCNET_NOTICE.md.
"""

import cv2
import numpy as np
import torch


def contextual_face_crop(frame, box, target_size=224):
    """Oxford-style lower-face context with a fixed clip-level landmark box.

    This diagnostic uses MediaPipe boxes rather than upstream S3FD tracks.
    Returned images retain BGR and the 0..255 input scale used by SyncNet.
    """
    x, y, width, height = box
    if min(width, height) <= 0 or not np.isfinite(box).all():
        raise ValueError("face box must be finite and positive")
    scale = max(width, height) / 2
    center_x, center_y = x + width / 2, y + height / 2
    x0, x1 = int(np.floor(center_x - 1.4 * scale)), int(np.ceil(center_x + 1.4 * scale))
    y0, y1 = int(np.floor(center_y - scale)), int(np.ceil(center_y + 1.8 * scale))
    crop = np.full((y1 - y0, x1 - x0, 3), 110, dtype=frame.dtype)
    src_x0, src_y0 = max(0, x0), max(0, y0)
    src_x1, src_y1 = min(frame.shape[1], x1), min(frame.shape[0], y1)
    if src_x1 <= src_x0 or src_y1 <= src_y0:
        raise ValueError("face box does not intersect the image")
    crop[src_y0 - y0:src_y1 - y0, src_x0 - x0:src_x1 - x0] = frame[src_y0:src_y1, src_x0:src_x1]
    return cv2.resize(crop, (target_size, target_size))


def lag_distances(video_features, audio_features, max_shift=12):
    """Compare every lag on the same interior video timestamps, without padding."""
    if (video_features.ndim != 2 or audio_features.shape != video_features.shape
            or max_shift < 1 or len(video_features) <= 2 * max_shift
            or not torch.isfinite(video_features).all() or not torch.isfinite(audio_features).all()):
        raise ValueError("finite matching feature sequences and sufficient interior support required")
    start, stop = max_shift, len(video_features) - max_shift
    anchor = video_features[start:stop]
    return torch.stack([(anchor - audio_features[start + lag:stop + lag]).norm(dim=-1).mean()
                        for lag in range(-max_shift, max_shift + 1)])
