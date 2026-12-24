"""Freeze student audio and compare two visual adaptation objectives."""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from scripts.train_local_alignment import subset_summary
from src.data.alignment_cache import (
    fit_mfcc_normalization,
    load_entry,
    open_cache,
    window_batch,
)
from src.encoder.projected_alignment import ProjectedAudio, ProjectedVisual
from src.engine.reporting import sha256_file, write_report
from src.engine.train import _runtime_provenance, _seed_everything
from src.engine.visual_transfer import AlignmentPipeline, save_bundle


def evaluate_cached(model, root, index, device):
    predictions = []
    entries = [entry for entry in index["entries"] if entry["split"] == "val"]
    with torch.no_grad():
        for offset, entry in enumerate(entries, 1):
            sample = load_entry(root, entry, index["fingerprint"])
            inputs = {"rgb112": sample["video"]}
            score = model.score(inputs, sample["mfcc"])["score"]
            predictions.append({**sample["row"], "score": score})
            if offset % 100 == 0 or offset == len(entries):
                print(f"METRIC visual_validation={offset}/{len(entries)}", flush=True)
    return {**subset_summary(predictions), "predictions": predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/visual_transfer_v1.yaml")
    parser.add_argument("--output", default="experiments/reports/visual_transfer_v1")
    parser.add_argument("--bundles", default="experiments/checkpoints/visual_transfer_v1")
    args = parser.parse_args()
    output, bundles = Path(args.output), Path(args.bundles)
    if output.exists() or bundles.exists():
        parser.error("preserve existing visual-transfer experiments")
    config = yaml.safe_load(Path(args.config).read_text())
    if config["test_clips_allowed"] or config["training"]["checkpoint_selection"] != "final_step":
        parser.error("development-only final-step protocol required")
    if config["lags_frames"] != [-12, -6, 0, 6, 12] or config["temperature"] <= 0:
        parser.error("invalid registered lag support or temperature")
    root, index = open_cache(config["cache_index"])
    state = torch.load(config["warm_start"], weights_only=True, map_location="cpu")
    if state["cache_index_sha256"] != sha256_file(config["cache_index"]) or config["seed"] != index["seed"]:
        parser.error("warm-start data provenance differs")
    samples = [load_entry(root, entry, index["fingerprint"]) for entry in index["entries"] if entry["split"] == "train"]
    if len(samples) != 349 or sum(entry["split"] == "val" for entry in index["entries"]) != 407:
        parser.error("registered usable training/validation coverage differs")
    mean, std = fit_mfcc_normalization(samples)
    torch.testing.assert_close(mean, state["mfcc_mean"], atol=0, rtol=0)
    torch.testing.assert_close(std, state["mfcc_std"], atol=0, rtol=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output.mkdir(parents=True)
    bundles.mkdir(parents=True)
    report = {"status": "visual_transfer_development_pilot", "test_clips_read": 0,
              "config": config, "config_sha256": sha256_file(args.config), "runtime": _runtime_provenance(device),
              "cache_index_sha256": sha256_file(config["cache_index"]),
              "warm_start_sha256": sha256_file(config["warm_start"]), "coverage": {"train": 349, "val": 407},
              "warm_start_scope": "selected_during_development_not_confirmatory",
              "pretraining_identity_overlap": "not_audited", "results": []}
    write_report(output / "protocol.json", report)
    for name, relation_weight in config["objectives"].items():
        _seed_everything(config["seed"])
        visual = ProjectedVisual(state["config"]["model"]).to(device)
        visual.load_student(state["model"])
        audio = ProjectedAudio(state["config"]["model"], mean, std).to(device)
        audio.load_student(state["model"])
        audio.requires_grad_(False).eval()
        frozen_audio = {key: value.detach().cpu().clone() for key, value in audio.state_dict().items()}
        optimizer = torch.optim.AdamW(visual.parameters(), lr=config["training"]["lr"],
                                       weight_decay=config["training"]["weight_decay"])
        generator = torch.Generator().manual_seed(config["seed"] + 10000)
        trace, pending = [], []
        started = time.perf_counter()
        for step in range(1, config["training"]["steps"] + 1):
            visual.train()
            indices = torch.randint(len(samples), (config["training"]["batch_size"],), generator=generator).tolist()
            starts = [int(torch.randint(12, samples[i]["n_windows"] - 12, (1,), generator=generator)) for i in indices]
            batch = {key: value.to(device) for key, value in window_batch(
                samples, indices, starts, config["lags_frames"], torch.zeros(13), torch.ones(13)).items()}
            batch_size, candidates, bins, steps = batch["audio"].shape
            with torch.no_grad():
                fixed_audio = audio(batch["audio"].reshape(batch_size * candidates, bins, steps)).reshape(batch_size, candidates, -1)
                teacher_video = F.normalize(batch["teacher_video"], dim=-1)
                target = F.softmax(torch.einsum("bd,bkd->bk", teacher_video, fixed_audio) / config["temperature"], dim=-1)
            predicted = visual(batch["video"])
            feature_loss = (predicted - teacher_video).square().sum(-1).mean()
            predicted_log = F.log_softmax(torch.einsum("bd,bkd->bk", predicted, fixed_audio) / config["temperature"], dim=-1)
            relation_loss = F.kl_div(predicted_log, target, reduction="batchmean")
            loss = feature_loss + relation_weight * relation_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite visual adaptation loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(visual.parameters(), config["training"]["gradient_clip_norm"], error_if_nonfinite=True)
            optimizer.step()
            pending.append((float(feature_loss.detach()), float(relation_loss.detach())))
            if step % config["training"]["report_every"] == 0 or step == config["training"]["steps"]:
                row = {"step": step, "feature_loss": float(np.mean([r[0] for r in pending])),
                       "relation_loss": float(np.mean([r[1] for r in pending])), "elapsed_s": time.perf_counter() - started}
                trace.append(row)
                pending.clear()
                print(f"METRIC visual_objective={name} step={step} feature={row['feature_loss']:.4f} relation={row['relation_loss']:.4f}", flush=True)
        if any(not torch.equal(frozen_audio[key], value.cpu()) for key, value in audio.state_dict().items()):
            raise RuntimeError("frozen audio changed during visual adaptation")
        visual.zero_grad(set_to_none=True)
        model = AlignmentPipeline(visual, audio).eval()
        metadata = {"kind": "compact", "variant": name, "student_config": state["config"]["model"],
                    "mfcc_mean": mean, "mfcc_std": std, "warm_start_sha256": report["warm_start_sha256"],
                    "cache_index_sha256": report["cache_index_sha256"], "protocol": config["protocol"],
                    "teacher_weights_sha256": index["protocol"]["teacher_model_sha256"],
                    "pretraining_identity_overlap": "not_audited"}
        path = bundles / (name + ".pt")
        save_bundle(path, model, metadata)
        result = {"variant": name, "relation_weight": relation_weight, "trace": trace,
                  "audio_exactly_unchanged": True, "bundle_sha256": sha256_file(path),
                  "parameters": sum(p.numel() for p in model.parameters()),
                  "validation": evaluate_cached(model, root, index, device)}
        write_report(output / (name + ".json"), result)
        compact = copy.deepcopy(result)
        compact["validation"].pop("predictions")
        report["results"].append(compact)
        print(f"METRIC completed_visual={name} val_auroc={result['validation']['detection']['auroc']:.4f}", flush=True)
        del model, optimizer, audio, visual, batch, predicted, loss
        if device.type == "cuda":
            torch.cuda.empty_cache()
    report["phase"] = "complete"
    write_report(output / "summary.json", report)


if __name__ == "__main__":
    main()
