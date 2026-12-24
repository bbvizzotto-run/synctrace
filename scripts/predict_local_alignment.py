"""Run a pilot local checkpoint on one video without loading SyncNet."""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.diagnose_pretrained_sync import dense_frames
from src.data.dataloaders import extract_audio
from src.data.facemesh_backend import FaceMeshDetector
from src.engine.local_alignment_inference import load_local_checkpoint, score_local_clip
from src.engine.reporting import sha256_file, write_report
from src.engine.synchrony_probe import contextual_face_crop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dependency-root", default="experiments/workspaces/syncnet_dependencies")
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("preserve existing prediction artifacts")
    sys.path.insert(0, str(Path(args.dependency_root).resolve()))
    from python_speech_features import mfcc

    start = time.perf_counter()
    device = torch.device(args.device)
    model, state = load_local_checkpoint(args.checkpoint, device)
    contract = state["config"]["preprocessing"]
    frames, fps = dense_frames(args.video, contract["duration_s"], contract["fps"])
    detector, boxes = FaceMeshDetector(), []
    for frame in frames[::5]:
        region = detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if region is not None:
            boxes.append((region.x, region.y, region.w, region.h))
    if not boxes:
        parser.error("no facial landmarks; no anomaly verdict can be produced")
    box = np.median(np.asarray(boxes), axis=0)
    rgb = np.stack([cv2.cvtColor(cv2.resize(contextual_face_crop(frame, box),
                                           (contract["frame_size"], contract["frame_size"])), cv2.COLOR_BGR2RGB)
                    for frame in frames])
    video = torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous()
    waveform = extract_audio(Path(args.video), 16000, int(16000 * contract["duration_s"]))
    pcm = np.clip(np.rint(waveform * 32768), -32768, 32767).astype(np.int16)
    features = torch.from_numpy(mfcc(pcm, 16000).T.copy()).float()
    result = score_local_clip(model, state, video, features, device)
    result.update({"checkpoint_sha256": sha256_file(args.checkpoint), "video_sha256": sha256_file(args.video),
                   "source_nominal_fps": fps, "elapsed_scope": "cold_start_load_decode_face_mfcc_and_neural_scoring",
                   "elapsed_ms": 1000 * (time.perf_counter() - start)})
    write_report(args.output, result)
    print(f"METRIC local_score={result['score']:.6f} inference_params={result['inference_params']}")
    print(f"METRIC prediction={args.output}")


if __name__ == "__main__":
    main()
