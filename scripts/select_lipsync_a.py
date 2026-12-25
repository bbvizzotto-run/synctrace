"""Choose the LipSync-A clips of the external test from metadata alone, then fetch them."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
import yaml

PROTOCOL = "external_lipsync_a_v1"
SELECTION = "selected_rows.json"


def person_of(source: str) -> str:
    """Person behind a source file: VFHQ recording and face track, HDTF speaker, or the image itself."""
    name = Path(source).stem
    if match := re.match(r"Clip\+(.+)\+P(\d+)\+C\d+", name):
        return f"vfhq:{match[1]}+P{match[2]}"
    if match := re.match(r"(?:split_)?((?:RD|WDA|WRA)_[A-Za-z]+)", name):
        return f"hdtf:{match[1]}"
    return f"file:{name}"


def identity_source(entry: dict) -> str:
    """File that shows the person of the forged clip."""
    for key in ("real_video_from", "identity_video_from", "identity_image_from", "name"):
        if entry.get(key):
            return entry[key]
    raise ValueError("a listed clip has no name")


def select_rows(listing: dict[str, list[dict]], rule: dict) -> list[dict]:
    """Fakes drawn per generator, and one authentic clip per person shown in a paired recording."""
    rng, rows, authentic = np.random.default_rng(rule["selection_seed"]), [], {}
    for method in rule["audio_driven"]:
        entries = sorted(listing[method], key=lambda entry: entry["name"])
        count = min(len(entries), rule["max_fakes_per_generator"])
        for index in sorted(rng.choice(len(entries), count, replace=False).tolist()):
            entry = entries[index]
            person = person_of(identity_source(entry))
            rows.append({"label": "fake", "speaker_id": person, "identity_ids": person, "type": method,
                         "group": "audio_driven", "driving_audio": Path(str(entry.get("driving_audio_from"))).stem,
                         "source_path": f"{method}/1_fake/{entry['name']}",
                         "relative_path": f"FakeVideo-RealAudio/{method}/{entry['name']}"})
        for entry in entries:
            if entry.get("real_video"):
                # The same recording serves several generators; its first use names it.
                authentic.setdefault(person_of(entry["real_video_from"]), {}).setdefault(
                    Path(entry["real_video_from"]).name, f"{method}/{entry['real_video']}")
    for person, recordings in sorted(authentic.items()):
        for name in sorted(recordings)[:rule["authentic_per_person"]]:
            rows.append({"label": "real", "speaker_id": person, "identity_ids": person, "type": "authentic",
                         "group": "authentic", "source_path": recordings[name],
                         "relative_path": f"RealVideo-RealAudio/{recordings[name].replace('/', '__')}"})
    return rows


def seconds_with_sound(path: Path) -> float:
    """Shorter of the two streams, or zero when one of them is missing."""
    done = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "json",
                           str(path)], capture_output=True, text=True, check=False)
    streams = {item["codec_type"]: float(item.get("duration") or 0)
               for item in json.loads(done.stdout or "{}").get("streams", [])}
    return min(streams.get("video", 0.0), streams.get("audio", 0.0))


def eligible_rows(root: Path, protocol: dict, workers: int) -> tuple[list[dict], dict]:
    """Selected clips with sound and enough duration, decided before any score."""
    rows = json.loads((root / SELECTION).read_text(encoding="utf-8"))
    with ThreadPool(workers) as pool:
        seconds = pool.map(lambda row: seconds_with_sound(root / row["source_path"]), rows)
    kept = [row for row, value in zip(rows, seconds, strict=True) if value >= protocol["dataset"]["min_seconds"]]
    lost = [{"source_path": row["source_path"], "type": row["type"], "seconds": round(value, 2)}
            for row, value in zip(rows, seconds, strict=True) if value < protocol["dataset"]["min_seconds"]]
    print(f"METRIC eligible={len(kept)}/{len(rows)} short_or_silent={dict(Counter(row['type'] for row in lost))}",
          flush=True)
    return kept, {"stage": PROTOCOL, "provenance": {**protocol["dataset"], "ineligible": lost}}


def main() -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--protocol", default=f"config/{PROTOCOL}.yaml")
    args = parser.parse_args()
    rule = yaml.safe_load(Path(args.protocol).read_text(encoding="utf-8"))["dataset"]
    source = {"repo_id": rule["repository"], "repo_type": "dataset", "revision": rule["revision"]}
    listing = {method: json.loads(Path(hf_hub_download(filename=f"{method}/selection.json", **source))
                                  .read_text(encoding="utf-8")) for method in rule["audio_driven"]}
    rows = select_rows(listing, rule)
    print("METRIC selected " + json.dumps(Counter(row["type"] for row in rows)), flush=True)
    snapshot_download(**source, local_dir=args.output, allow_patterns=[row["source_path"] for row in rows], max_workers=16)
    missing = [row["source_path"] for row in rows if not (args.output / row["source_path"]).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} listed clips are missing: {missing[0]}")
    (args.output / SELECTION).write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
