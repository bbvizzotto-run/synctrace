"""Matched local-alignment pilots on authentic data; final-step validation only."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from scripts.evaluate_pretrained_validation import detection
from src.data.alignment_cache import (
    fit_mfcc_normalization,
    load_entry,
    open_cache,
    window_batch,
)
from src.encoder.local_alignment import LocalAlignmentEncoder, alignment_objective
from src.engine.metrics import auroc_from_scores
from src.engine.reporting import sha256_file, write_report
from src.engine.train import _runtime_provenance, _seed_everything


def train_variant(config, samples, mean, std, device, weight):
    seed, training = config["seed"], config["training"]
    _seed_everything(seed)
    model = LocalAlignmentEncoder(**config["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["lr"], weight_decay=training["weight_decay"])
    generator = torch.Generator().manual_seed(seed + 10000)
    lags = config["objective"]["lags_frames"]
    positive = lags.index(0)
    margin = config["preprocessing"]["interior_margin"]
    trace, pending = [], []
    started = time.perf_counter()
    for step in range(1, training["steps"] + 1):
        model.train()
        indices = torch.randint(len(samples), (training["batch_size"],), generator=generator).tolist()
        starts = [int(torch.randint(margin, samples[index]["n_windows"] - margin, (1,), generator=generator))
                  for index in indices]
        batch = {key: value.to(device) for key, value in window_batch(samples, indices, starts, lags, mean, std).items()}
        output = alignment_objective(model, batch["video"], batch["audio"], batch["teacher_video"],
                                     batch["teacher_audio"], positive, config["objective"]["temperature"], weight)
        if not torch.isfinite(output["loss"]):
            raise FloatingPointError(f"nonfinite alignment objective at step {step}, weight {weight}")
        optimizer.zero_grad(set_to_none=True)
        output["loss"].backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), training["gradient_clip_norm"], error_if_nonfinite=True)
        optimizer.step()
        pending.append({key: float(value.detach()) for key, value in output.items()})
        if step % training["report_every"] == 0 or step == training["steps"]:
            row = {"step": step, "mean_over_last_steps": len(pending),
                   **{key: float(np.mean([item[key] for item in pending])) for key in pending[0]},
                   "last_unclipped_gradient_norm": float(gradient_norm),
                   "elapsed_s": time.perf_counter() - started}
            trace.append(row)
            pending.clear()
            print(f"METRIC local_alignment_weight={weight} step={step} loss={row['loss']:.4f} "
                  f"alignment_accuracy={row['alignment_accuracy']:.4f}", flush=True)
    model.zero_grad(set_to_none=True)
    return model.eval(), trace


def subset_summary(predictions):
    real = [row for row in predictions if row["label"] == "real"]
    return {"detection": detection(predictions),
            "subgroups": {kind: detection(real + [row for row in predictions if row["type"] == kind])
                          for kind in sorted({row["type"] for row in predictions if row["label"] == "fake"})}}


def evaluate_student(model, root, index, mean, std, device):
    predictions, aligned, shifted = [], [], []
    entries = [entry for entry in index["entries"] if entry["split"] == "val"]
    with torch.no_grad():
        for offset, entry in enumerate(entries, 1):
            sample = load_entry(root, entry, index["fingerprint"])
            frames = sample["video"].to(device).float().div(127.5).sub(1)
            mfcc = ((sample["mfcc"] - mean[:, None]) / std[:, None]).to(device)
            video, audio = model.encode_clip(frames, mfcc)
            if len(video) != sample["n_windows"]:
                raise ValueError("student and cached teacher windows disagree")
            anchor = video[12:-12]
            score = float((anchor - audio[12:-12]).norm(dim=-1).mean())
            predictions.append({**sample["row"], "score": score})
            if entry["label"] == "real":
                aligned.append(score)
                for lag in (-6, 6):
                    shifted.append(float((anchor - audio[12 + lag:len(audio) - 12 + lag]).norm(dim=-1).mean()))
            if offset % 100 == 0 or offset == len(entries):
                print(f"METRIC local_validation={offset}/{len(entries)}", flush=True)
    return {**subset_summary(predictions), "predictions": predictions,
            "authentic_temporal_diagnostic": {
                "auroc": auroc_from_scores([torch.tensor(shifted)], [torch.tensor(aligned)]),
                "n_authentic": len(aligned), "n_displaced": len(shifted)}}


def teacher_controls(root, index):
    raw, unit = [], []
    for entry in index["entries"]:
        if entry["split"] != "val":
            continue
        sample = load_entry(root, entry, index["fingerprint"])
        video, audio = sample["teacher_v"][12:-12], sample["teacher_a"][12:-12]
        raw.append({**sample["row"], "score": float((video - audio).norm(dim=-1).mean())})
        unit.append({**sample["row"], "score": float((F.normalize(video, dim=-1) - F.normalize(audio, dim=-1)).norm(dim=-1).mean())})
    return {"pretrained_raw_l2": subset_summary(raw), "pretrained_unit_l2": subset_summary(unit)}


def efficiency(model, sample, mean, std, device):
    frames = sample["video"].to(device).float().div(127.5).sub(1)
    mfcc = ((sample["mfcc"] - mean[:, None]) / std[:, None]).to(device)
    model.eval()
    with torch.no_grad():
        for _ in range(10):
            model.encode_clip(frames, mfcc)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        for _ in range(30):
            start = time.perf_counter()
            model.encode_clip(frames, mfcc)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append(1000 * (time.perf_counter() - start))
    return {"inference_params": sum(p.numel() for name, p in model.named_parameters() if not name.startswith("teacher_projection.")),
            "training_params": sum(p.numel() for p in model.parameters()),
            "clip_encode_ms_median": float(np.median(times)), "clip_encode_ms_p95": float(np.percentile(times, 95)),
            "cuda_allocated_peak_mb": float(torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else None,
            "scope": "all_overlapping_windows_of_one_cached_3.2s_80frame_clip_no_decode_face_crop_mfcc_or_teacher",
            "warmup": 10, "repetitions": 30}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="experiments/cache/local_alignment_v1/index.json")
    parser.add_argument("--config", default="config/local_alignment_pilot_v1.yaml")
    parser.add_argument("--output", default="experiments/reports/local_alignment_pilot_v1")
    parser.add_argument("--checkpoints", default="experiments/checkpoints/local_alignment_pilot_v1")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    output, checkpoints = Path(args.output), Path(args.checkpoints)
    if output.exists() or checkpoints.exists():
        parser.error("preserve previous pilot outputs; choose fresh paths")
    config = yaml.safe_load(Path(args.config).read_text())
    if (config["training"]["checkpoint_selection"] != "final_step" or config["evaluation"]["test_clips_allowed"]
            or config["evaluation"]["calibrate_threshold"]):
        parser.error("this pilot requires final-step selection, no test and no threshold tuning")
    lags = config["objective"]["lags_frames"]
    if lags != [-12, -6, 0, 6, 12] or config["preprocessing"]["interior_margin"] != 12:
        parser.error("unsupported temporal support; register a new protocol implementation")
    root, index = open_cache(args.cache)
    if config["seed"] != index["seed"]:
        parser.error("config seed must match cache identity partition")
    train_entries = [entry for entry in index["entries"] if entry["split"] == "train"]
    val_entries = [entry for entry in index["entries"] if entry["split"] == "val"]
    train_exclusions = [entry for entry in index["excluded"] if entry["split"] == "train"]
    if (len(train_entries) != config["data"]["usable_authentic_training"]
            or len(val_entries) != config["data"]["validation_clips"]
            or len(train_exclusions) != config["data"]["excluded_training_no_face"]
            or any(entry["reason"] != "no_face_landmarks" for entry in train_exclusions)):
        parser.error("cache coverage differs from the registered usable/excluded sample counts")
    samples = [load_entry(root, entry, index["fingerprint"]) for entry in train_entries]
    mean, std = fit_mfcc_normalization(samples)
    output.mkdir(parents=True)
    checkpoints.mkdir(parents=True)
    device = torch.device(args.device)
    runtime = _runtime_provenance(device)
    report = {"status": "local_alignment_development_pilot", "test_clips_read": 0,
              "config": config, "config_sha256": sha256_file(args.config), "cache_index_sha256": sha256_file(args.cache),
              "cache_fingerprint": index["fingerprint"], "validation_manifest_sha256": index["protocol"]["validation_manifest_sha256"],
              "runtime": runtime, "training_scope": "authentic_clips_within_clip_lag_labels_no_benchmark_fakes",
              "coverage": {"n_train": len(samples), "n_validation": len(val_entries),
                           "excluded_training_no_face": len(train_exclusions)},
              "validation_scope": "development_only_not_confirmatory_no_checkpoint_selection",
              "pretraining_identity_overlap": "not_audited",
              "mfcc_normalization": {"mean": mean.tolist(), "std": std.tolist(), "scope": "authentic_training_only"},
              "pretrained_controls": teacher_controls(root, index), "variants": []}
    write_report(output / "protocol.json", report)
    for weight in config["objective"]["distillation_weights"]:
        name = "alignment_only" if weight == 0 else "teacher_guided"
        checkpoint_path = checkpoints / f"{name}_seed{config['seed']}.pt"
        model, trace = train_variant(config, samples, mean, std, device, weight)
        torch.save({"model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                    "config": config, "variant": name, "distillation_weight": weight,
                    "mfcc_mean": mean, "mfcc_std": std, "runtime": runtime,
                    "cache_index_sha256": report["cache_index_sha256"], "cache_fingerprint": index["fingerprint"]}, checkpoint_path)
        result = {"variant": name, "distillation_weight": weight, "trace": trace,
                  "checkpoint_sha256": sha256_file(checkpoint_path),
                  "validation": evaluate_student(model, root, index, mean, std, device),
                  "efficiency": efficiency(model, samples[0], mean, std, device)}
        write_report(output / f"{name}.json", {**{key: value for key, value in report.items() if key != "variants"}, **result})
        compact = copy.deepcopy(result)
        compact["validation"].pop("predictions")
        report["variants"].append(compact)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"METRIC completed_variant={name} val_auroc={result['validation']['detection']['auroc']:.4f}", flush=True)
    report["phase"] = "complete"
    write_report(output / "summary.json", report)
    print(f"METRIC alignment_summary={output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
