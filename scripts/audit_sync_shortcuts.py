"""Stop before GPU training if v2 negatives are echoes or flips reveal the class."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np

from src.data.displacement import audio_window, draw_recipe
from src.engine.reporting import write_report
from src.engine.shortcut_audit import summarize_audio
from src.engine.train import _load_config, build_real_loaders


def audit(dataset, epochs: int = 3) -> dict:
    contract, pairs, modes = dataset.contract, [], {}
    for epoch in range(epochs):
        for index, source in enumerate(dataset.clips):
            clip = dataset._load(source.video_path)
            support = clip.support_frames(contract.max_frames)
            seed = dataset.seed + epoch * len(dataset.clips) + index
            recipe = draw_recipe(random.Random(seed), support, clip.fps, **dataset.options)
            modes[recipe.mode] = modes.get(recipe.mode, 0) + 1
            if recipe.audio_shift:
                pairs.append((audio_window(clip, support), audio_window(clip, support, recipe.audio_shift),
                              abs(recipe.audio_shift) * 1000 / clip.fps))
    return {"mode_counts": modes,
            **summarize_audio(pairs, contract.sample_rate, dataset.options["max_offset_ms"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/campaign_v2_sync.yaml")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="experiments/audits/sync_shortcuts_v2.json")
    args = parser.parse_args()
    dataset = build_real_loaders(_load_config(args.config), args.data_root, args.seed)["train"].dataset
    report = {"status": "training_split_only", "seed": args.seed, **audit(dataset)}
    write_report(args.output, report)
    print(f"METRIC displaced_share={report['displaced_share']:.4f} "
          f"echo_auroc_audio_only={report['echo_auroc_audio_only']:.4f} audit={Path(args.output)}")
    if report["displaced_share"] < 0.95 or not np.isclose(report["echo_auroc_audio_only"], 0.5, atol=0.1):
        raise SystemExit("shortcut audit failed: do not start training")


if __name__ == "__main__":
    main()
