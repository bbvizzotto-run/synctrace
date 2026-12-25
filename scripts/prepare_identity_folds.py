"""Assign identity folds, then cache mouth crops and face boxes for them.

Needs MediaPipe, not torch or a GPU. Identities of the historical test split
are removed before any video is opened.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import yaml

from scripts import build_face_boxes, build_sync_cache
from scripts.build_fakeavceleb_manifest import release_rows
from src.data.dataloaders import FakeAVCelebLoader
from src.data.preprocessing import Preprocessing
from src.data.splits import identity_disjoint_splits
from src.data.sync_clips import cache_key, cache_settings

FIELDS = ("label", "speaker_id", "identity_ids", "type", "relative_path")


def assign_folds(identities: dict[str, set], folds: int, seed: int) -> dict[str, list[str]]:
    """Split the historical training identities into evaluation folds."""
    shuffled = np.random.default_rng(seed).permutation(sorted(identities["train"])).tolist()
    return {str(fold): sorted(shuffled[fold::folds]) for fold in range(folds)}


def fold_rows(root: Path, config: dict, protocol: dict) -> tuple[list[dict], dict]:
    """Every clip the protocol may read, tagged with its evaluation fold.

    A fake is evaluated only when all its identities share one fold. Authentic
    clips of the historical validation train every model and are never scored.
    """
    root = root.resolve()
    ratios = tuple(config["splits"][name] for name in ("train", "val", "test"))
    splits = identity_disjoint_splits(FakeAVCelebLoader(root).load(), seed=protocol["seed"], ratios=ratios)
    identities = {name: {clip.speaker_id for clip in members} for name, members in splits.items()}
    folds = assign_folds(identities, protocol["folds"], protocol["fold_seed"])
    rows = [{"fold": None, "label": "real", "speaker_id": clip.speaker_id, "identity_ids": clip.speaker_id,
             "type": "RealVideo-RealAudio", "relative_path": clip.video_path.resolve().relative_to(root).as_posix()}
            for clip in splits["val"]]
    for fold, members in folds.items():
        selected, missing = release_rows(root, set(members))
        if missing:
            raise FileNotFoundError(f"{len(missing)} listed videos are missing: {missing[0]}")
        rows += [{"fold": fold, **{key: row[key] for key in FIELDS}} for row in selected]
    if any({row["speaker_id"], *row["identity_ids"].split(";")} & identities["test"] for row in rows):
        raise ValueError("a reserved test identity entered the protocol")
    if len({row["relative_path"] for row in rows}) != len(rows):
        raise ValueError("a clip belongs to more than one fold")
    return rows, {"folds": folds, "training_only": sorted(identities["val"]),
                  "reserved_test_identities": len(identities["test"])}


def build_cache(root: Path, rows: list[dict], contract: Preprocessing, cache_root: Path, workers: int) -> dict:
    """Mouth crops and PCM of the v2 contract; returns the unusable clips."""
    items = sorted((cache_key(row["relative_path"]), root / row["relative_path"]) for row in rows)
    excluded = {}
    with get_context("spawn").Pool(workers, build_sync_cache._start, (contract, cache_root)) as pool:
        for number, (key, status) in enumerate(pool.imap_unordered(build_sync_cache._cache_one, items), 1):
            kind, _, reason = status.partition(":")
            if kind == "excluded":
                excluded[key] = reason
            if number % 200 == 0 or number == len(items):
                print(f"METRIC cached={number}/{len(items)}", flush=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    (cache_root / "index.json").write_text(json.dumps({
        "settings": cache_settings(contract), "required": len(items), "available": len(items) - len(excluded),
        "excluded": [{"key": key, "reason": reason} for key, reason in sorted(excluded.items())]},
        indent=2) + "\n", encoding="utf-8")
    return excluded


def prepare_clips(root: Path, rows: list[dict], config: dict, contract: dict, workers: int,
                  max_missing_faces: float = 0.01) -> tuple[list[dict], list[dict]]:
    """Cache every clip and locate its face; returns usable and excluded rows."""
    reasons = build_cache(root, rows, Preprocessing.from_config(config),
                          Path(config["data"]["generator"]["cache_root"]), workers)
    dropped = [{**row, "reason": reasons[cache_key(row["relative_path"])]}
               for row in rows if cache_key(row["relative_path"]) in reasons]
    if len(dropped) > 0.05 * len(rows):
        raise SystemExit(f"{len(dropped)}/{len(rows)} clips were rejected: broken detector or dataset")
    rows = [row for row in rows if cache_key(row["relative_path"]) not in reasons]
    count = round(contract["fps"] * contract["duration_s"])
    items = [(str(root / row["relative_path"]), contract["fps"], count) for row in rows]
    with get_context("spawn").Pool(workers, build_face_boxes._start) as pool:
        for number, (row, box) in enumerate(zip(rows, pool.imap(build_face_boxes._box, items)), 1):
            row["face_box"] = box
            if number % 200 == 0 or number == len(rows):
                print(f"METRIC face_boxes={number}/{len(rows)}", flush=True)
    rows, without_face = build_face_boxes.split_missing_faces(rows, max_missing_faces)
    print(f"METRIC usable_clips={len(rows)} excluded={len(dropped) + len(without_face)}", flush=True)
    return rows, dropped + without_face


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--config", default="config/campaign_v2_sync.yaml")
    parser.add_argument("--protocol", default="config/projected_readout_folds_v1.yaml")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    protocol = yaml.safe_load(Path(args.protocol).read_text(encoding="utf-8"))
    root = args.data_root.resolve()
    rows, scope = fold_rows(root, config, protocol)
    print(f"METRIC protocol_clips={len(rows)}", flush=True)
    rows, scope["excluded"] = prepare_clips(root, rows, config, protocol["preprocessing"], args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"rows": rows, **scope}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
