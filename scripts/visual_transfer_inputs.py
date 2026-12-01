"""One shared raw preprocessing contract for visual-transfer comparisons."""

import cv2
import numpy as np
import torch

from scripts.diagnose_pretrained_sync import dense_frames
from src.data.dataloaders import extract_audio
from src.engine.synchrony_probe import contextual_face_crop


def prepare_inputs(path, detector, mfcc_function):
    frames, source_fps = dense_frames(path)
    boxes = []
    for frame in frames[::5]:
        face = detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if face is not None:
            boxes.append((face.x, face.y, face.w, face.h))
    if not boxes:
        raise ValueError("no face landmarks for the registered visual preprocessing")
    box = np.median(np.asarray(boxes), axis=0)
    crops = [contextual_face_crop(frame, box) for frame in frames]
    bgr = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).contiguous()
    rgb = torch.from_numpy(np.stack([cv2.cvtColor(cv2.resize(frame, (112, 112)), cv2.COLOR_BGR2RGB)
                                     for frame in crops])).permute(0, 3, 1, 2).contiguous()
    waveform = extract_audio(path, 16000, int(16000 * 3.2))
    pcm = np.clip(np.rint(waveform * 32768), -32768, 32767).astype(np.int16)
    mfcc = torch.from_numpy(mfcc_function(pcm, 16000).T.copy()).float()
    return {"bgr224": bgr, "rgb112": rgb}, mfcc, {"source_nominal_fps": source_fps,
                                                            "frames": len(frames), "crop_box": box.tolist()}
