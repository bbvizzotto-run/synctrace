"""Probe temporal information on authentic train/validation clips with SyncNet.

This is an adapted preprocessing diagnostic, not a deepfake benchmark or a
faithful reproduction of the official S3FD tracking pipeline.
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from src.data.dataloaders import extract_audio
from src.data.facemesh_backend import FaceMeshDetector
from src.engine.metrics import auroc_from_scores
from src.engine.reporting import sha256_file, write_report
from src.engine.synchrony_probe import contextual_face_crop, lag_distances
from src.engine.train import _runtime_provenance, _split_provenance, build_real_loaders


def dense_frames(path, seconds=3.2, target_fps=25):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not 1 <= fps <= 240:
        cap.release()
        raise ValueError("unreadable video or invalid nominal frame rate")
    frames = []
    while len(frames) < int(np.ceil(seconds * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if len(frames) < 5:
        raise ValueError("insufficient decoded frames")
    target_count = int(min(seconds, len(frames) / fps) * target_fps)
    indices = np.minimum(np.rint(np.arange(target_count) * fps / target_fps).astype(int), len(frames) - 1)
    return [frames[index] for index in indices], float(fps)


def sync_features(model, images, waveform, mfcc, device, batch_size):
    # Match the upstream OpenCV BGR, unnormalized pixels and PCM-int16 MFCC scale.
    video = torch.from_numpy(np.stack(images)).permute(3, 0, 1, 2).float()
    pcm = np.clip(np.rint(waveform * 32768), -32768, 32767).astype(np.int16)
    audio = torch.from_numpy(mfcc(pcm, 16000).T.copy()).float().unsqueeze(0).unsqueeze(0)
    count = min(min(len(images), len(waveform) // 640) - 5,
                1 + (audio.shape[-1] - 20) // 4)
    if count < 25:
        raise ValueError("clip is too short for the lag probe")
    lip, sound = [], []
    with torch.no_grad():
        for offset in range(0, count, batch_size):
            starts = range(offset, min(count, offset + batch_size))
            v = torch.stack([video[:, start:start + 5] for start in starts]).to(device)
            a = torch.cat([audio[..., start * 4:start * 4 + 20] for start in starts]).to(device)
            lip.append(model.forward_lip(v).cpu())
            sound.append(model.forward_aud(a).cpu())
    return torch.cat(lip), torch.cat(sound)


def load_syncnet(reference_root, dependency_root, device):
    sys.path.insert(0, str(Path(dependency_root).resolve()))
    from python_speech_features import mfcc

    reference_root = Path(reference_root).resolve()
    spec = importlib.util.spec_from_file_location("synctrace_external_syncnet", reference_root / "SyncNetModel.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.S().to(device).eval()
    weights = reference_root / "data/syncnet_v2.model"
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return model, mfcc, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", default="experiments/checkpoints/synctrace_sivp_v1/best_seed42.pt")
    parser.add_argument("--reference-root", default="experiments/workspaces/syncnet_reference")
    parser.add_argument("--dependency-root", default="experiments/workspaces/syncnet_dependencies")
    parser.add_argument("--n-train", type=int, default=16)
    parser.add_argument("--n-val", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", default="experiments/reports/recovery_pretrained_sync_seed42.json")
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("output exists; preserve the previous diagnostic")
    if min(args.n_train, args.n_val, args.batch_size) < 1:
        parser.error("counts and batch size must be positive")
    reference_root = Path(args.reference_root).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, mfcc, weights = load_syncnet(reference_root, args.dependency_root, device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config, seed = state["config"], state["seed"]
    config["training"]["num_workers"] = 0
    loaders = build_real_loaders(config, args.data_root, seed)
    ratios = tuple(config["splits"][name] for name in ("train", "val", "test"))
    if _split_provenance(loaders, seed, ratios) != state["data_split"]:
        parser.error("identity partition differs from the historical checkpoint")
    detector = FaceMeshDetector()
    rows, excluded = [], []
    for split, count in (("train", args.n_train), ("val", args.n_val)):
        clips = loaders[split].dataset.clips
        if count > len(clips):
            parser.error(f"not enough {split} clips")
        indices = torch.randperm(len(clips), generator=torch.Generator().manual_seed(seed)).tolist()[:count]
        for number, index in enumerate(indices, 1):
            clip = clips[index]
            frames, fps = dense_frames(clip.video_path)
            boxes, lips_width, lips_height = [], [], []
            for frame in frames[::5]:
                region = detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if region is not None:
                    boxes.append((region.x, region.y, region.w, region.h))
                    lips_width.append(region.lips_box[2] * 112 / frame.shape[1])
                    lips_height.append(region.lips_box[3] * 112 / frame.shape[0])
            if not boxes:
                excluded.append({"split": split, "speaker_id": clip.speaker_id, "reason": "no_face_landmarks"})
                continue
            box = np.median(np.asarray(boxes), axis=0)
            waveform = extract_audio(clip.video_path, 16000, int(16000 * 3.2))
            row = {"split": split, "speaker_id": clip.speaker_id, "nominal_source_fps": fps,
                   "dense_frames": len(frames), "sampled_face_detection_rate": len(boxes) / len(frames[::5]),
                   "lip_width_pixels_at_original_112": float(np.median(lips_width)),
                   "lip_height_pixels_at_original_112": float(np.median(lips_height)), "conditions": {}}
            for condition in ("whole_frame", "contextual_face"):
                images = ([cv2.resize(frame, (224, 224)) for frame in frames] if condition == "whole_frame"
                          else [contextual_face_crop(frame, box) for frame in frames])
                video, audio = sync_features(model, images, waveform, mfcc, device, args.batch_size)
                distances = lag_distances(video, audio, max_shift=12)
                row["conditions"][condition] = {
                    "lag_profile": distances.tolist(), "zero_lag_distance": float(distances[12]),
                    "minus_240ms_distance": float(distances[6]), "plus_240ms_distance": float(distances[18]),
                    "estimated_offset_frames": 12 - int(distances.argmin()),
                    "profile_contrast": float(distances.median() - distances.min())}
            rows.append(row)
            print(f"METRIC pretrained_sync={split}:{number}/{count}", flush=True)
    summary = {}
    for split in ("train", "val"):
        subset = [row for row in rows if row["split"] == split]
        summary[split] = {}
        if not subset:
            continue
        for condition in ("whole_frame", "contextual_face"):
            zero = [row["conditions"][condition]["zero_lag_distance"] for row in subset]
            shifted = [row["conditions"][condition][key] for row in subset
                       for key in ("minus_240ms_distance", "plus_240ms_distance")]
            summary[split][condition] = {
                "n_authentic": len(zero), "n_temporal_mismatches": len(shifted),
                "paired_lag_diagnostic_auroc": auroc_from_scores([torch.tensor(shifted)], [torch.tensor(zero)]),
                "zero_lag_distance_mean": float(np.mean(zero)), "shifted_distance_mean": float(np.mean(shifted))}
    report = {"status": "pretrained_temporal_diagnostic_not_deepfake_benchmark", "test_clips_read": 0,
              "runtime": _runtime_provenance(device), "source_split_checkpoint_sha256": sha256_file(args.checkpoint),
              "upstream": {"repository": "https://github.com/joonson/syncnet_python",
                           "commit": subprocess.run(["git", "-C", str(reference_root), "rev-parse", "HEAD"],
                                                    check=True, capture_output=True, text=True).stdout.strip(),
                           "model_sha256": sha256_file(weights), "model_source_sha256": sha256_file(reference_root / "SyncNetModel.py"),
                           "license_sha256": sha256_file(reference_root / "LICENSE.md"),
                           "pretraining_identity_overlap": "not_audited_not_identity_independent_benchmark"},
              "protocol": {"video_fps": 25, "input_size": 224, "max_duration_s": 3.2,
                           "mfcc_dependency": "python_speech_features==0.6", "window_frames": 5,
                           "lag_frames": 6, "max_profile_shift": 12, "lag_support": "same_interior_timestamps_no_zero_padding",
                           "adaptation": "median_mediapipe_face_box_not_upstream_s3fd_tracking",
                           "classification": "no_training_or_validation_tuning", "manipulation": "feature_time_pairing_no_waveform_blending"},
              "summary": summary, "rows": rows, "excluded": excluded}
    write_report(args.output, report)
    print(f"METRIC pretrained_report={args.output}", flush=True)
    print(f"METRIC pretrained_summary={summary}", flush=True)


if __name__ == "__main__":
    main()
