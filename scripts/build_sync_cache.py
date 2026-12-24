"""Cache mouth crops and PCM for v2. Needs MediaPipe, not torch or a GPU.

Caches every authentic clip plus the fakes that validation or test may read for
the registered seeds. Finished clips are skipped, so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import yaml

from scripts.build_fakeavceleb_manifest import release_rows
from src.data.dataloaders import FakeAVCelebLoader
from src.data.preprocessing import Preprocessing
from src.data.splits import identity_disjoint_splits
from src.data.sync_clips import (
    UnusableClip,
    build_sync_clip,
    cache_key,
    cache_path,
    cache_settings,
    load_sync_clip,
    save_sync_clip,
)

_STATE = {}


def required_clips(root: Path, config: dict) -> dict[str, Path]:
    """Every clip that training, validation or test can read, by cache key."""
    clips = FakeAVCelebLoader(root).load()
    needed = {cache_key(clip.video_path): clip.video_path for clip in clips}
    ratios = tuple(config["splits"][name] for name in ("train", "val", "test"))
    for seed in config["seeds"]:
        splits = identity_disjoint_splits(clips, seed=seed, ratios=ratios)
        for name in ("val", "test"):
            rows, missing = release_rows(root, {clip.speaker_id for clip in splits[name]})
            if missing:
                raise FileNotFoundError(f"{len(missing)} listed videos are missing: {missing[0]}")
            for row in rows:
                path = root.resolve() / row["relative_path"]
                needed.setdefault(cache_key(path), path)
    return needed


def _start(contract, cache_root):
    from src.data.facemesh_backend import FaceMeshDetector

    _STATE.update(contract=contract, root=cache_root, detector=FaceMeshDetector())


def _cache_one(item):
    key, path = item
    contract, root = _STATE["contract"], _STATE["root"]
    target = cache_path(root, path)
    if target.is_file():
        try:
            load_sync_clip(root, path, contract)
            return key, "kept"
        except Exception:  # noqa: BLE001 - truncated or stale entry: rebuild it
            target.unlink()
    try:
        save_sync_clip(target, build_sync_clip(path, contract, _STATE["detector"]),
                       cache_settings(contract))
    except UnusableClip as error:
        return key, f"excluded:{error}"
    return key, "built"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/campaign_v2_sync.yaml")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-excluded", type=float, default=0.05,
                        help="abort above this share: it signals a broken detector or dataset")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    contract = Preprocessing.from_config(config)
    cache_root = Path(config["data"]["generator"]["cache_root"])
    needed = required_clips(args.data_root, config)
    print(f"METRIC clips_required={len(needed)}", flush=True)
    counts, excluded = Counter(), []
    with get_context("spawn").Pool(args.workers, _start, (contract, cache_root)) as pool:
        for number, (key, status) in enumerate(
                pool.imap_unordered(_cache_one, sorted(needed.items())), 1):
            kind, _, reason = status.partition(":")
            counts[kind] += 1
            if kind == "excluded":
                excluded.append({"key": key, "reason": reason})
            if number % 100 == 0 or number == len(needed):
                print(f"METRIC cached={number}/{len(needed)}", flush=True)
    print(f"METRIC built={counts['built']} kept={counts['kept']} excluded={counts['excluded']}")
    if len(excluded) > args.max_excluded * len(needed):
        reasons = Counter(row["reason"] for row in excluded)
        raise SystemExit(f"{len(excluded)}/{len(needed)} clips were rejected {dict(reasons)}; "
                         "no index was written, so training stays blocked")
    index = {"settings": cache_settings(contract), "required": len(needed),
             "available": len(needed) - len(excluded),
             "excluded": sorted(excluded, key=lambda row: row["key"])}
    cache_root.mkdir(parents=True, exist_ok=True)
    (cache_root / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
