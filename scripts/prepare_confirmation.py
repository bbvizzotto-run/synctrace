"""Prepare one side of the confirmation: development clips or the reserved test.

Needs MediaPipe, not torch or a GPU. The two sides are never opened together.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from scripts.build_fakeavceleb_manifest import release_rows
from scripts.prepare_identity_folds import FIELDS, prepare_clips
from src.data.dataloaders import FakeAVCelebLoader
from src.data.splits import identity_disjoint_splits


def confirmation_rows(root: Path, config: dict, protocol: dict, stage: str) -> tuple[list[dict], dict]:
    """Authentic development clips, or every test clip whose identities are all reserved."""
    root = root.resolve()
    ratios = tuple(config["splits"][name] for name in ("train", "val", "test"))
    splits = identity_disjoint_splits(FakeAVCelebLoader(root).load(), seed=protocol["seed"], ratios=ratios)
    reserved = {clip.speaker_id for clip in splits["test"]}
    development = {clip.speaker_id for name in ("train", "val") for clip in splits[name]}
    if reserved & development:
        raise ValueError("development and test identities overlap")
    if stage == "train":
        rows = [{"split": "train", "label": "real", "speaker_id": clip.speaker_id, "identity_ids": clip.speaker_id,
                 "type": "RealVideo-RealAudio", "relative_path": clip.video_path.resolve().relative_to(root).as_posix()}
                for name in ("train", "val") for clip in splits[name]]
        allowed = development
    else:
        selected, missing = release_rows(root, reserved)
        if missing:
            raise FileNotFoundError(f"{len(missing)} listed videos are missing: {missing[0]}")
        rows = [{"split": "test", **{key: row[key] for key in FIELDS}} for row in selected]
        allowed = reserved
    if any(not {row["speaker_id"], *row["identity_ids"].split(";")} <= allowed for row in rows):
        raise ValueError("a clip carries an identity from the other side")
    return rows, {"stage": stage, "identities": sorted(allowed)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("train", "test"))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--config", default="config/campaign_v2_sync.yaml")
    parser.add_argument("--protocol", default="config/confirmation_v1.yaml")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    protocol = yaml.safe_load(Path(args.protocol).read_text(encoding="utf-8"))
    root, limit = args.data_root.resolve(), protocol["max_excluded_share"]
    rows, scope = confirmation_rows(root, config, protocol, args.stage)
    total = len(rows)
    rows, scope["excluded"] = prepare_clips(root, rows, config, protocol["preprocessing"], args.workers, limit)
    if len(scope["excluded"]) > limit * total:
        raise SystemExit(f"invalid run: {len(scope['excluded'])}/{total} clips excluded")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"rows": rows, **scope}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
