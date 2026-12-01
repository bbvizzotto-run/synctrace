"""Measure completed models sequentially with no other compute process on GPU."""

import argparse
import os
import subprocess
from pathlib import Path

import torch

from src.engine.evaluate import _build_model, _efficiency
from src.engine.reporting import sha256_file, write_report
from src.engine.train import _runtime_provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-root", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", default="experiments/reports/controlled_efficiency.json")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        active = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            check=True, text=True, capture_output=True)
        others = {int(line.strip()) for line in active.stdout.splitlines() if line.strip().isdigit()} - {os.getpid()}
        if others:
            parser.error(f"GPU has other compute processes: {sorted(others)}; benchmark after they finish")
    runtime = _runtime_provenance(device)
    jobs = []
    for variant in ("full", "fixed_severity", "no_mamba", "dense_attention", "no_sae"):
        campaign = "synctrace_sivp_v1" + ("_" + variant if variant != "full" else "")
        for seed in (42, 52, 62):
            jobs.append((Path(args.primary_root), campaign, seed, "synctrace:" + variant))
    for backbone in ("av_cnn", "cnn_lstm_transformer", "cross_modal_transformer"):
        for seed in (42, 52, 62):
            jobs.append((Path.cwd(), "synctrace_sivp_v1_" + backbone, seed, backbone))
    # Refuse partial comparisons before any measurements are performed.
    for root, campaign, seed, _ in jobs:
        if not (root / "experiments/checkpoints" / campaign / f"best_seed{seed}.pt").is_file():
            parser.error(f"missing completed checkpoint: {campaign}, seed {seed}")
        if not (root / "experiments/reports" / f"{campaign}_fakeavceleb_seed{seed}.json").is_file():
            parser.error(f"missing completed evaluation: {campaign}, seed {seed}")
    results = []
    for root, campaign, seed, name in jobs:
        path = root / "experiments/checkpoints" / campaign / f"best_seed{seed}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        config = state["config"]
        del state
        model, decoder, state, config = _build_model(config, str(path), device)
        del decoder, state
        # Drop tensors from previous models and ensure each sample starts
        # without another checkpoint's cached allocator blocks.
        if device.type == "cuda":
            torch.cuda.empty_cache()
        metrics = _efficiency(model, config, device)
        results.append({"method": name, "seed": seed, "campaign_name": campaign,
                        "checkpoint_sha256": sha256_file(path), "efficiency": metrics})
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"METRIC efficiency_completed={len(results)}/{len(jobs)} method={name} seed={seed}", flush=True)
    write_report(args.output, {"status": "controlled_model_encode_efficiency",
                              "runtime": runtime, "runs": results,
                              "flops_status": "partial_profiler_supported_operators_not_total_flops",
                              "latency_scope": "encoder_and_projector_only_not_end_to_end"})


if __name__ == "__main__":
    main()
