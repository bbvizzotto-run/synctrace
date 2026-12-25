"""Local alignment on v2 mouth crops, with and without SyncNet guidance.

Authentic training clips only; final-step evaluation on validation only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from scripts.diagnose_pretrained_sync import load_syncnet, sync_features
from scripts.train_local_alignment import subset_summary, train_variant
from src.data.alignment_cache import fit_mfcc_normalization
from src.data.preprocessing import Preprocessing
from src.data.sync_clips import load_sync_clip, read_frames
from src.engine.metrics import auroc_from_scores
from src.engine.reporting import sha256_file, write_report
from src.engine.synchrony_probe import contextual_face_crop
from src.engine.train import _runtime_provenance

VARIANTS = {0.0: "alignment_only", 1.0: "teacher_guided"}


def build_sample(row, root, cache_root, contract, pilot, teacher, mfcc, device) -> dict:
    """Mouth crops for the student and face-crop features of the teacher.

    Both start at time zero of the recording and use the same waveform, so
    window i covers the same 200 ms in every tensor.
    """
    import cv2

    path = root / row["relative_path"]
    fps = pilot["preprocessing"]["fps"]
    count = round(fps * pilot["preprocessing"]["duration_s"])
    clip = load_sync_clip(cache_root, path, contract)
    waveform = clip.audio[:count * clip.samples_per_frame]
    faces = [contextual_face_crop(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), row["face_box"])
             for frame in read_frames(path, fps, count)]
    if len(faces) != min(count, len(clip.frames)):
        raise ValueError(f"decoded frames disagree with the cache: {row['relative_path']}")
    teacher_v, teacher_a = sync_features(teacher, faces, waveform, mfcc, device, 32)
    pcm = np.clip(np.rint(waveform * 32768), -32768, 32767).astype(np.int16)
    return {"row": row, "n_windows": len(teacher_v), "teacher_v": teacher_v, "teacher_a": teacher_a,
            "video": torch.from_numpy(clip.frames[:count].copy()).permute(0, 3, 1, 2).contiguous(),
            "mfcc": torch.from_numpy(mfcc(pcm, clip.sample_rate).T.copy()).float()}


def distance(video, audio, margin: int, lag: int = 0) -> float:
    """Mean unit-vector distance on the same interior video timestamps."""
    stop = len(video) - margin
    video, audio = F.normalize(video, dim=-1), F.normalize(audio, dim=-1)
    return float((video[margin:stop] - audio[margin + lag:stop + lag]).norm(dim=-1).mean())


def summarize(rows, features, margin: int) -> dict:
    """Real-forgery ranking plus displacement of authentic validation clips."""
    predictions = [{**row, "score": distance(video, audio, margin)}
                   for row, (video, audio) in zip(rows, features, strict=True)]
    real = [pair for row, pair in zip(rows, features, strict=True) if row["label"] == "real"]
    aligned = [distance(*pair, margin) for pair in real]
    shifted = [distance(*pair, margin, lag) for pair in real for lag in (-6, 6)]
    return {**subset_summary(predictions), "predictions": predictions,
            "temporal_auroc_240ms": auroc_from_scores([torch.tensor(shifted)], [torch.tensor(aligned)])}


def evaluate(model, samples, mean, std, margin, device) -> dict:
    latent, projected, static = [], [], []
    with torch.no_grad():
        for sample in samples:
            frames = sample["video"].to(device).float().div(127.5).sub(1)
            mfcc = ((sample["mfcc"] - mean[:, None]) / std[:, None]).to(device)
            video, audio = (value[:sample["n_windows"]] for value in model.encode_clip(frames, mfcc))
            still, _ = model.encode_clip(frames.mean(0, keepdim=True).expand_as(frames), mfcc)
            latent.append((video.cpu(), audio.cpu()))
            projected.append((model.teacher_projection(video).cpu(), model.teacher_projection(audio).cpu()))
            static.append((still[:sample["n_windows"]].cpu(), audio.cpu()))
    rows = [sample["row"] for sample in samples]
    return {"primary": summarize(rows, latent, margin), "projected": summarize(rows, projected, margin),
            "static_video_temporal_auroc": summarize(rows, static, margin)["temporal_auroc_240ms"]}


def decide(teacher: dict, runs: list[dict], rule: dict) -> dict:
    """Apply the thresholds registered in the configuration, without tuning."""
    guided = [run["validation"] for run in runs if run["variant"] == "teacher_guided"]
    mean = {"guided_temporal": float(np.mean([run["primary"]["temporal_auroc_240ms"] for run in guided])),
            "guided_static_video": float(np.mean([run["static_video_temporal_auroc"] for run in guided])),
            "guided_real": float(np.mean([run["primary"]["detection"]["auroc"] for run in guided]))}
    low, high = rule["teacher_real_auroc"]
    checks = {"pipeline_valid": low <= teacher["detection"]["auroc"] <= high,
              "temporal": mean["guided_temporal"] >= rule["guided_temporal_auroc_min"],
              "no_audio_shortcut": mean["guided_static_video"] <= rule["static_video_auroc_max"],
              "real": mean["guided_real"] >= rule["guided_real_auroc_min"]}
    return {"means": mean, "checks": checks, "proceed": all(checks.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--boxes", required=True)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--dependency-root", required=True)
    parser.add_argument("--pilot", default="config/mouth_alignment_pilot_v1.yaml")
    parser.add_argument("--config", default="config/campaign_v2_sync.yaml")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    pilot = yaml.safe_load(Path(args.pilot).read_text(encoding="utf-8"))
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    output = Path("experiments/reports") / pilot["protocol"]
    checkpoints = Path("experiments/checkpoints") / pilot["protocol"]
    if output.exists() or checkpoints.exists():
        parser.error("preserve previous pilot outputs")
    device = torch.device(args.device)
    teacher, mfcc, weights = load_syncnet(args.reference_root, args.dependency_root, device)
    if sha256_file(weights) != pilot["teacher"]["weights_sha256"]:
        parser.error("SyncNet weights differ from the registered reference")
    scope = json.loads(Path(args.boxes).read_text(encoding="utf-8"))
    contract, cache_root = Preprocessing.from_config(config), config["data"]["generator"]["cache_root"]
    samples = {"train": [], "val": []}
    for number, row in enumerate(scope["rows"], 1):
        samples[row["split"]].append(build_sample(
            row, args.data_root.resolve(), cache_root, contract, pilot, teacher, mfcc, device))
        if number % 100 == 0 or number == len(scope["rows"]):
            print(f"METRIC teacher_features={number}/{len(scope['rows'])}", flush=True)
    del teacher
    margin = pilot["preprocessing"]["interior_margin"]
    mean, std = fit_mfcc_normalization(samples["train"])
    reference = summarize([sample["row"] for sample in samples["val"]],
                          [(sample["teacher_v"], sample["teacher_a"]) for sample in samples["val"]], margin)
    # The December 1 reference used raw, unnormalized distances: check that one.
    raw = subset_summary([{**sample["row"], "score": float(
        (sample["teacher_v"][margin:-margin] - sample["teacher_a"][margin:-margin]).norm(dim=-1).mean())}
        for sample in samples["val"]])
    print(f"METRIC teacher_raw_real_auroc={raw['detection']['auroc']:.4f} "
          f"teacher_unit_real_auroc={reference['detection']['auroc']:.4f} "
          f"teacher_temporal_auroc={reference['temporal_auroc_240ms']:.4f}", flush=True)
    output.mkdir(parents=True)
    checkpoints.mkdir(parents=True)
    runtime, runs = _runtime_provenance(device), []
    for seed in pilot["optimization_seeds"]:
        for weight in pilot["objective"]["distillation_weights"]:
            name = VARIANTS[weight]
            model, trace = train_variant({**pilot, "seed": seed}, samples["train"], mean, std, device, weight)
            target = checkpoints / f"{name}_seed{seed}.pt"
            torch.save({"model": {key: value.cpu() for key, value in model.state_dict().items()},
                        "config": pilot, "optimization_seed": seed, "variant": name,
                        "mfcc_mean": mean, "mfcc_std": std, "runtime": runtime}, target)
            result = {"variant": name, "optimization_seed": seed, "trace": trace,
                      "checkpoint_sha256": sha256_file(target),
                      "validation": evaluate(model, samples["val"], mean, std, margin, device)}
            write_report(output / f"{name}_seed{seed}.json", result)
            runs.append(result)
            primary = result["validation"]["primary"]
            print(f"METRIC variant={name} seed={seed} real_auroc={primary['detection']['auroc']:.4f} "
                  f"temporal_auroc={primary['temporal_auroc_240ms']:.4f} "
                  f"static_video={result['validation']['static_video_temporal_auroc']:.4f} "
                  f"projected_real_auroc={result['validation']['projected']['detection']['auroc']:.4f}", flush=True)
    decision = decide(raw, runs, pilot["decision"])
    for run in runs:
        for readout in ("primary", "projected"):
            run["validation"][readout].pop("predictions")
    reference.pop("predictions")
    write_report(output / "summary.json", {
        "status": "development_validation_only_not_confirmatory", "test_clips_read": 0, "config": pilot,
        "coverage": {"train": len(samples["train"]), "val": len(samples["val"]), "excluded": scope["excluded"]},
        "teacher_raw_distance": raw, "teacher_unit_distance": reference,
        "pretraining_identity_overlap": "not_audited", "runtime": runtime, "runs": runs, "decision": decision})
    print("METRIC decision=" + json.dumps(decision), flush=True)


if __name__ == "__main__":
    main()
