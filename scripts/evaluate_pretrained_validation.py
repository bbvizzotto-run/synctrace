"""Explore a fixed pretrained synchrony score on validation deepfakes only."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.diagnose_pretrained_sync import dense_frames, load_syncnet, sync_features
from src.data.dataloaders import extract_audio
from src.data.facemesh_backend import FaceMeshDetector
from src.engine.evaluate import load_test_manifest
from src.engine.metrics import auroc_from_scores, average_precision, eer_from_scores
from src.engine.reporting import sha256_file, write_report
from src.engine.synchrony_probe import contextual_face_crop
from src.engine.train import _runtime_provenance


def validate_validation_identities(rows, checkpoint):
    splits = checkpoint["data_split"]["splits"]
    allowed = set(splits["val"]["identities"])
    prohibited = set(splits["train"]["identities"]) | set(splits["test"]["identities"])
    if allowed & prohibited:
        raise ValueError("checkpoint has overlapping validation identities")
    for row in rows:
        if not row.get("identity_ids"):
            raise ValueError("diagnostic requires complete source/donor identity provenance")
        identities = set(row["identity_ids"].split(";")) | {row["speaker_id"]}
        if not identities or not identities.issubset(allowed) or identities & prohibited:
            raise ValueError("diagnostic permits validation identities only")
    if {row["label"] for row in rows} != {"real", "fake"}:
        raise ValueError("both real and fake validation videos are required")


def detection(rows):
    real = torch.tensor([row["score"] for row in rows if row["label"] == "real"])
    fake = torch.tensor([row["score"] for row in rows if row["label"] == "fake"])
    return {"n_real": len(real), "n_fake": len(fake), "auroc": auroc_from_scores([fake], [real]),
            "eer": eer_from_scores([fake], [real]), "average_precision": average_precision([fake], [real])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", default="experiments/checkpoints/synctrace_sivp_v1/best_seed42.pt")
    parser.add_argument("--reference-root", default="experiments/workspaces/syncnet_reference")
    parser.add_argument("--dependency-root", default="experiments/workspaces/syncnet_dependencies")
    parser.add_argument("--output", default="experiments/reports/recovery_syncnet_real_validation_seed42.json")
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("preserve existing validation diagnostics")
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    rows = load_test_manifest(args.manifest, args.data_root)
    validate_validation_identities(rows, checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, mfcc, weights = load_syncnet(args.reference_root, args.dependency_root, device)
    detector = FaceMeshDetector()
    predictions, excluded = [], []
    for index, row in enumerate(rows, 1):
        path = Path(args.data_root) / row["relative_path"]
        frames, fps = dense_frames(path)
        boxes = []
        for frame in frames[::5]:
            region = detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if region is not None:
                boxes.append((region.x, region.y, region.w, region.h))
        if not boxes:
            excluded.append({**row, "reason": "no_face_landmarks"})
            continue
        box = np.median(np.asarray(boxes), axis=0)
        images = [contextual_face_crop(frame, box) for frame in frames]
        waveform = extract_audio(path, 16000, int(16000 * 3.2))
        video, audio = sync_features(model, images, waveform, mfcc, device, 8)
        # Fixed beforehand: distance at nominal alignment, same interior
        # support as the temporal probe. No threshold/model fitting here.
        score = float((video[12:-12] - audio[12:-12]).norm(dim=-1).mean())
        predictions.append({**row, "score": score, "source_fps": fps})
        if index % 20 == 0 or index == len(rows):
            print(f"METRIC validation_syncnet={index}/{len(rows)}", flush=True)
    real_rows = [row for row in predictions if row["label"] == "real"]
    subgroups = {}
    for kind in sorted({row["type"] for row in predictions if row["label"] == "fake"}):
        subgroups[kind] = detection(real_rows + [row for row in predictions if row["type"] == kind])
    write_report(args.output, {
        "status": "exploratory_validation_deepfake_result_not_final_test", "test_clips_read": 0,
        "runtime": _runtime_provenance(device), "manifest_sha256": sha256_file(args.manifest),
        "split_checkpoint_sha256": sha256_file(args.checkpoint), "pretrained_model_sha256": sha256_file(weights),
        "score": "fixed_syncnet_zero_lag_l2_common_interior_mean_no_fit_no_inversion",
        "preprocessing": "25fps_3.2s_contextual_median_mediapipe_face_BGR224_MFCC_int16",
        "pretraining_identity_overlap": "not_audited_not_identity_independent_benchmark",
        "selection_scope": "development_validation_only_not_confirmatory",
        "detection": detection(predictions), "subgroups": subgroups,
        "predictions": predictions, "excluded": excluded})
    print(f"METRIC validation_report={args.output}", flush=True)
    print(f"METRIC validation_detection={detection(predictions)}", flush=True)


if __name__ == "__main__":
    main()
