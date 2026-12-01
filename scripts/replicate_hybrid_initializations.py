"""Replicate optimization seeds while preserving one audited identity partition."""

import argparse
import copy
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from scripts.train_local_alignment import subset_summary, train_variant
from src.data.alignment_cache import fit_mfcc_normalization, load_entry, open_cache
from src.engine.reporting import sha256_file, write_report
from src.engine.train import _runtime_provenance
from src.engine.visual_transfer import build_pipeline, save_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/hybrid_initialization_replicates_v1.yaml")
    parser.add_argument("--output", default="experiments/reports/hybrid_initialization_replicates_v1")
    parser.add_argument("--checkpoints", default="experiments/checkpoints/hybrid_initialization_replicates_v1")
    args = parser.parse_args()
    output, checkpoints = Path(args.output), Path(args.checkpoints)
    if output.exists() or checkpoints.exists():
        parser.error("preserve existing seed replications")
    config = yaml.safe_load(Path(args.config).read_text())
    base = yaml.safe_load(Path(config["base_training_config"]).read_text())
    root, index = open_cache(config["cache_index"])
    if (config["test_clips_allowed"] or config["identity_split_seed"] != index["seed"]
            or base["training"]["steps"] != config["steps_per_seed"]):
        parser.error("registered fixed-partition protocol differs")
    samples = [load_entry(root, entry, index["fingerprint"]) for entry in index["entries"] if entry["split"] == "train"]
    if len(samples) != 349:
        parser.error("registered authentic training coverage differs")
    mean, std = fit_mfcc_normalization(samples)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output.mkdir(parents=True)
    checkpoints.mkdir(parents=True)
    runtime = _runtime_provenance(device)
    report = {"status": "optimization_seed_replications_same_identity_partition_development_only",
              "test_clips_read": 0, "config": config, "runtime": runtime,
              "config_sha256": sha256_file(args.config), "cache_index_sha256": sha256_file(config["cache_index"]),
              "identity_split_seed": index["seed"], "n_identity_partitions": 1,
              "pretraining_identity_overlap": "not_audited", "results": []}
    write_report(output / "protocol.json", report)
    for seed in config["initialization_seeds"]:
        reused = seed == 42
        if reused:
            path = Path(config["reuse_seed42_checkpoint"])
            trace = []
            existing = torch.load(path, weights_only=True, map_location="cpu")
            if existing["cache_index_sha256"] != report["cache_index_sha256"] or existing["config"]["seed"] != seed:
                parser.error("original seed42 checkpoint does not match this comparison")
        else:
            current = copy.deepcopy(base)
            # This field controls initialization and minibatch RNG only in
            # train_variant. No loaders are rebuilt and no identities change.
            current["seed"] = seed
            model, trace = train_variant(current, samples, mean, std, device, config["distillation_weight"])
            path = checkpoints / f"student_seed{seed}.pt"
            torch.save({"model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                        "config": current, "variant": "teacher_guided", "distillation_weight": 1.0,
                        "mfcc_mean": mean, "mfcc_std": std, "runtime": runtime,
                        "cache_index_sha256": report["cache_index_sha256"], "cache_fingerprint": index["fingerprint"],
                        "identity_split_seed": index["seed"], "initialization_seed": seed,
                        "config_seed_role": "initialization_and_minibatch_order_only"}, path)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        pipeline, metadata = build_pipeline("hybrid", path, config["teacher_weights"])
        metadata.update(initialization_seed=seed, identity_split_seed=index["seed"])
        bundle = checkpoints / f"hybrid_seed{seed}.pt"
        save_bundle(bundle, pipeline, metadata)
        pipeline.to(device).eval()
        predicted = []
        with torch.no_grad():
            for entry in index["entries"]:
                if entry["split"] != "val":
                    continue
                sample = load_entry(root, entry, index["fingerprint"])
                count = sample["n_windows"]
                audio = F.normalize(pipeline.audio.encode_clip(sample["mfcc"].to(device), count), dim=-1)
                video = F.normalize(sample["teacher_v"].to(device), dim=-1)
                score = float((video[12:-12] - audio[12:-12]).norm(dim=-1).mean())
                predicted.append({**sample["row"], "score": score})
        result = {"initialization_seed": seed, "identity_split_seed": index["seed"], "reused_original_checkpoint": reused,
                  "checkpoint_sha256": sha256_file(path), "bundle_sha256": sha256_file(bundle),
                  "trace": trace, "validation": {**subset_summary(predicted), "predictions": predicted},
                  "evaluation": "cached_frozen_reference_visual_live_student_audio"}
        write_report(output / f"seed{seed}.json", result)
        compact = copy.deepcopy(result)
        compact["validation"].pop("predictions")
        report["results"].append(compact)
        print(f"METRIC hybrid_init_seed={seed} auroc={result['validation']['detection']['auroc']:.4f}", flush=True)
        del pipeline
        if device.type == "cuda":
            torch.cuda.empty_cache()
    scores = [item["validation"]["detection"]["auroc"] for item in report["results"]]
    report["aggregate"] = {"n_optimization_seeds": len(scores), "mean_auroc": statistics.mean(scores),
                           "sd_auroc": statistics.stdev(scores), "min_auroc": min(scores), "max_auroc": max(scores),
                           "scope": "conditional_on_one_fixed_validation_cohort_not_population_inference"}
    report["phase"] = "complete"
    write_report(output / "summary.json", report)


if __name__ == "__main__":
    main()
