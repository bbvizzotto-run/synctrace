"""Audit pseudo-forgery recipes before spending a full training budget."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.engine.train import _load_config, build_real_loaders


def audit_dataset(dataset, max_samples: int) -> dict:
    """Summarize recipe coverage, fallbacks, and tensor-level effectiveness."""
    sample_count = min(len(dataset), max_samples)
    if sample_count < 1:
        raise ValueError("audit split is empty")
    modes: Counter[str] = Counter()
    strategies: Counter[str] = Counter()
    severities: Counter[str] = Counter()
    visual_deltas = []
    audio_deltas = []
    effective = 0
    fallback = 0
    cross_identity_fallback = 0
    label_errors = []
    for index in range(sample_count):
        item = dataset[index]
        mode = item["manipulation_mode"]
        modes[mode] += 1
        strategies[item["donor_strategy"]] += 1
        severities[f"{float(item['severity']):.3f}"] += 1
        fallback += int("fallback" in mode)
        cross_identity_fallback += int("cross_identity_fallback" in mode)
        effective += int(bool(item["manipulation_effective"]))
        label_errors.append(abs(
            float(item["requested_severity"]) - float(item["severity"])))
        visual_deltas.append(float(
            (item["anchor_v"] - item["neg_v"]).abs().mean()))
        audio_deltas.append(float(
            (item["anchor_a"] - item["neg_a"]).abs().mean()))
    return {
        "n_samples": sample_count,
        "mode_counts": dict(sorted(modes.items())),
        "donor_strategy_counts": dict(sorted(strategies.items())),
        "severity_counts": dict(sorted(severities.items())),
        "effective_rate": effective / sample_count,
        "fallback_rate": fallback / sample_count,
        "cross_identity_fallback_rate": cross_identity_fallback / sample_count,
        "severity_label_mae": sum(label_errors) / sample_count,
        "mean_video_tensor_delta": sum(visual_deltas) / sample_count,
        "mean_audio_tensor_delta": sum(audio_deltas) / sample_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/campaign_local.yaml")
    parser.add_argument("--data-root", required=True)
    parser.add_argument(
        "--benchmark", choices=("fakeavceleb", "avlipsync-timit"))
    parser.add_argument("--max-clips", type=int, default=100)
    parser.add_argument("--max-samples", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument(
        "--output", default="experiments/audits/pseudo_forgery_audit.json")
    args = parser.parse_args()
    config = _load_config(args.config)
    if args.benchmark:
        config["data"]["benchmark"] = args.benchmark
    config["data"]["max_clips"] = args.max_clips
    # Single-process inspection keeps errors and recipe identities explicit.
    config["training"]["num_workers"] = 0
    loaders = build_real_loaders(config, args.data_root, args.seed)
    dataset = loaders[args.split].dataset
    dataset.set_epoch(0)
    report = {
        "status": "pseudo_forgery_preflight",
        "benchmark": config["data"]["benchmark"],
        "seed": args.seed,
        "split": args.split,
        **audit_dataset(dataset, args.max_samples),
    }
    if report["effective_rate"] < 1.0 or report["severity_label_mae"] > 1e-6:
        raise RuntimeError(
            "pseudo-forgery audit found ineffective or mislabeled samples")
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"METRIC effective_rate={report['effective_rate']:.4f} "
        f"fallback_rate={report['fallback_rate']:.4f} "
        f"cross_identity_fallback_rate="
        f"{report['cross_identity_fallback_rate']:.4f}")
    print(f"METRIC audit={target}")


if __name__ == "__main__":
    main()
