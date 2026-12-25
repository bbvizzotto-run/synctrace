"""Normalize, crop and box the clips of an external protocol. Needs MediaPipe, not torch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from scripts.normalize_clips import normalize_all
from scripts.prepare_identity_folds import fold_rows, prepare_clips
from scripts.select_lipsync_a import PROTOCOL as LIPSYNC_A
from scripts.select_lipsync_a import eligible_rows


def rehearsal_rows(root: Path, config: dict, protocol: dict) -> tuple[list[dict], dict]:
    """Development clips that the fold models never saw; the reserved test is not listed."""
    source = yaml.safe_load(Path(f"config/{protocol['rehearsal']['source_protocol']}.yaml").read_text(encoding="utf-8"))
    rows, scope = fold_rows(root, config, source)
    return [row for row in rows if row["fold"] is not None], {"stage": "rehearsal", "folds": list(scope["folds"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("rehearsal", LIPSYNC_A))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--normalized-root", required=True, type=Path)
    parser.add_argument("--config", default="config/campaign_v2_sync.yaml")
    parser.add_argument("--protocol", default="config/external_deepspeak_v1.yaml")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    protocol = yaml.safe_load(Path(args.protocol).read_text(encoding="utf-8"))
    root, target, limit = args.data_root.resolve(), args.normalized_root.resolve(), protocol["max_excluded_share"]
    rows, scope = (rehearsal_rows(root, config, protocol) if args.stage == "rehearsal"
                   else eligible_rows(root, protocol, args.workers))
    total = len(rows)
    rows, failed = normalize_all(rows, root, target, protocol["window"], protocol["encoding"], args.workers)
    contract = {"fps": protocol["encoding"]["fps"], "duration_s": protocol["window"]["duration_s"]}
    rows, excluded = prepare_clips(target, rows, config, contract, args.workers, limit)
    scope["excluded"] = failed + excluded
    if len(scope["excluded"]) > limit * total:
        raise SystemExit(f"invalid run: {len(scope['excluded'])}/{total} clips excluded")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"rows": rows, **scope}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
