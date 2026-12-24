"""Cache dense authentic-train / development-validation windows and frozen targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.diagnose_pretrained_sync import dense_frames, load_syncnet, sync_features
from scripts.evaluate_pretrained_validation import validate_validation_identities
from src.data.dataloaders import extract_audio
from src.data.facemesh_backend import FaceMeshDetector
from src.engine.evaluate import load_test_manifest
from src.engine.reporting import sha256_file, write_report
from src.engine.synchrony_probe import contextual_face_crop
from src.engine.train import _runtime_provenance, _split_provenance, build_real_loaders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", required=True, help="audited validation manifest")
    parser.add_argument("--checkpoint", default="experiments/checkpoints/synctrace_sivp_v1/best_seed42.pt")
    parser.add_argument("--reference-root", default="experiments/workspaces/syncnet_reference")
    parser.add_argument("--dependency-root", default="experiments/workspaces/syncnet_dependencies")
    parser.add_argument("--output", default="experiments/cache/local_alignment_v1")
    args = parser.parse_args()
    root, output = Path(args.data_root).resolve(), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    config, seed = state["config"], state["seed"]
    config["training"]["num_workers"] = 0
    loaders = build_real_loaders(config, str(root), seed)
    ratios = tuple(config["splits"][name] for name in ("train", "val", "test"))
    if _split_provenance(loaders, seed, ratios) != state["data_split"]:
        parser.error("historical identity split differs")
    validation = load_test_manifest(args.manifest, str(root))
    validate_validation_identities(validation, state)
    jobs = []
    for clip in loaders["train"].dataset.clips:
        jobs.append({"split": "train", "label": "real", "speaker_id": clip.speaker_id,
                     "identity_ids": clip.speaker_id, "type": "RealVideo-RealAudio",
                     "relative_path": clip.video_path.resolve().relative_to(root).as_posix()})
    jobs.extend({**row, "split": "val"} for row in validation)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, mfcc, weights = load_syncnet(args.reference_root, args.dependency_root, device)
    critical = ["scripts/cache_local_alignment.py", "scripts/diagnose_pretrained_sync.py",
                "scripts/evaluate_pretrained_validation.py", "src/engine/synchrony_probe.py",
                "src/data/dataloaders.py", "src/data/facemesh_backend.py"]
    protocol = {"version": "dense_rgb112_mfcc13_windows_v1", "fps": 25, "duration_s": 3.2,
                "frame_size": 112, "window_frames": 5, "interior_margin": 12,
                "teacher_model_sha256": sha256_file(weights),
                "teacher_source_sha256": sha256_file(Path(args.reference_root) / "SyncNetModel.py"),
                "source_files": {name: sha256_file(name) for name in critical},
                "split_checkpoint_sha256": sha256_file(args.checkpoint),
                "validation_manifest_sha256": sha256_file(args.manifest)}
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    if (output / "index.json").exists():
        previous = json.loads((output / "index.json").read_text())
        if previous["fingerprint"] != fingerprint:
            parser.error("cache exists with another preprocessing protocol; use a new path")
    detector = FaceMeshDetector()
    entries, excluded = [], []
    runtime = _runtime_provenance(device)
    for index, row in enumerate(jobs, 1):
        key = hashlib.sha256(row["relative_path"].encode()).hexdigest()
        target = output / (key + ".pt")
        source = root / row["relative_path"]
        clip_sha = sha256_file(source)
        if target.exists():
            saved = torch.load(target, map_location="cpu", weights_only=True)
            if saved["fingerprint"] != fingerprint or saved["clip_sha256"] != clip_sha or saved["row"] != row:
                parser.error(f"existing cache entry differs: {key}")
        else:
            frames, fps = dense_frames(source)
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
            waveform = extract_audio(source, 16000, int(16000 * 3.2))
            teacher_v, teacher_a = sync_features(model, images, waveform, mfcc, device, 8)
            pcm = np.clip(np.rint(waveform * 32768), -32768, 32767).astype(np.int16)
            coefficients = torch.from_numpy(mfcc(pcm, 16000).T.copy()).float()
            rgb = np.stack([cv2.cvtColor(cv2.resize(image, (112, 112)), cv2.COLOR_BGR2RGB)
                            for image in images])
            video = torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous()
            saved = {"fingerprint": fingerprint, "clip_sha256": clip_sha, "row": row,
                     "video": video, "mfcc": coefficients, "teacher_v": teacher_v,
                     "teacher_a": teacher_a, "n_windows": len(teacher_v), "source_fps": fps,
                     "resampled_timestamps_s": torch.arange(len(video)).double() / 25,
                     "source_frame_indices": torch.from_numpy(np.rint(np.arange(len(video)) * fps / 25).astype(np.int64)),
                     "crop_box_xywh": box.tolist()}
            temporary = target.with_suffix(".tmp")
            torch.save(saved, temporary)
            temporary.replace(target)
        entries.append({**row, "cache_file": target.name, "cache_sha256": sha256_file(target),
                        "clip_sha256": clip_sha, "n_windows": saved["n_windows"]})
        if index % 25 == 0 or index == len(jobs):
            print(f"METRIC alignment_cached={index}/{len(jobs)}", flush=True)
    write_report(output / "index.json", {
        "status": "completed_development_cache", "fingerprint": fingerprint, "protocol": protocol,
        "runtime": runtime, "test_clips_read": 0, "seed": seed,
        "identity_splits": state["data_split"]["splits"], "entries": entries, "excluded": excluded,
        "upstream_commit": subprocess.run(["git", "-C", args.reference_root, "rev-parse", "HEAD"],
                                           check=True, capture_output=True, text=True).stdout.strip()})
    print(f"METRIC alignment_index={output / 'index.json'}", flush=True)


if __name__ == "__main__":
    main()
