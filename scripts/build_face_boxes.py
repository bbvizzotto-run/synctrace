"""Median face box per pilot clip. Needs MediaPipe, not torch or a GPU.

The SyncNet reference expects a contextual face crop, which the mouth cache
does not keep. Only the boxes are stored; frames are decoded again later.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import yaml

from scripts.build_fakeavceleb_manifest import release_rows
from src.data.dataloaders import FakeAVCelebLoader
from src.data.splits import identity_disjoint_splits
from src.data.sync_clips import cache_key, load_exclusions, read_frames

_STATE = {}


def pilot_rows(root: Path, config: dict, seed: int) -> tuple[list[dict], dict]:
    """Authentic training clips and the validation manifest. Never test clips."""
    root = root.resolve()
    excluded = {row["key"]: row["reason"]
                for row in load_exclusions(config["data"]["generator"]["cache_root"])}
    ratios = tuple(config["splits"][name] for name in ("train", "val", "test"))
    splits = identity_disjoint_splits(FakeAVCelebLoader(root).load(), seed=seed, ratios=ratios)
    identities = {name: {clip.speaker_id for clip in members} for name, members in splits.items()}
    rows = [{"split": "train", "label": "real", "speaker_id": clip.speaker_id,
             "identity_ids": clip.speaker_id, "type": "RealVideo-RealAudio",
             "relative_path": clip.video_path.resolve().relative_to(root).as_posix()}
            for clip in splits["train"]]
    validation, missing = release_rows(root, identities["val"])
    if missing:
        raise FileNotFoundError(f"{len(missing)} validation videos are missing: {missing[0]}")
    rows += [{"split": "val", **{key: row[key] for key in
                                 ("label", "speaker_id", "identity_ids", "type", "relative_path")}}
             for row in validation]
    for row in rows:
        if not set(row["identity_ids"].split(";")) | {row["speaker_id"]} <= identities[row["split"]]:
            raise ValueError(f"identity outside its split: {row['relative_path']}")
    dropped = [{**row, "reason": excluded[cache_key(row["relative_path"])]}
               for row in rows if cache_key(row["relative_path"]) in excluded]
    kept = [row for row in rows if cache_key(row["relative_path"]) not in excluded]
    return kept, {"excluded": dropped,
                  "identities": {name: sorted(values) for name, values in identities.items()}}


def _start():
    from src.data.facemesh_backend import FaceMeshDetector

    _STATE["detector"] = FaceMeshDetector()


def _box(item):
    path, fps, count = item
    regions = [_STATE["detector"].detect(frame) for frame in read_frames(path, fps, count)[::5]]
    boxes = [(region.x, region.y, region.w, region.h) for region in regions if region is not None]
    return np.median(np.asarray(boxes, dtype=float), axis=0).tolist() if boxes else None


def split_missing_faces(rows: list[dict], max_share: float = 0.01) -> tuple[list[dict], list[dict]]:
    """Record clips without a detectable face, as the December pilot did."""
    kept = [row for row in rows if row["face_box"] is not None]
    dropped = [{**row, "reason": "no_face_landmarks"} for row in rows if row["face_box"] is None]
    if len(dropped) > max_share * len(rows):
        raise SystemExit(f"{len(dropped)}/{len(rows)} clips have no face: broken detector or dataset")
    return kept, dropped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--config", default="config/campaign_v2_sync.yaml")
    parser.add_argument("--pilot", default="config/mouth_alignment_pilot_v1.yaml")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    pilot = yaml.safe_load(Path(args.pilot).read_text(encoding="utf-8"))
    contract = pilot["preprocessing"]
    rows, scope = pilot_rows(args.data_root, config, pilot["seed"])
    items = [(str(args.data_root.resolve() / row["relative_path"]), contract["fps"],
              round(contract["fps"] * contract["duration_s"])) for row in rows]
    with get_context("spawn").Pool(args.workers, _start) as pool:
        for number, (row, box) in enumerate(zip(rows, pool.imap(_box, items)), 1):
            row["face_box"] = box
            if number % 100 == 0 or number == len(rows):
                print(f"METRIC face_boxes={number}/{len(rows)}", flush=True)
    rows, without_face = split_missing_faces(rows)
    scope["excluded"] += without_face
    print(f"METRIC pilot_clips={len(rows)} excluded={len(scope['excluded'])}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"rows": rows, **scope}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
