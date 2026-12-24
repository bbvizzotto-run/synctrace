"""Build a leakage-safe FakeAVCeleb validation or test manifest from checkpoint splits."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def _release_root(root: Path) -> Path:
    candidates = (root, root / "FakeAVCeleb_v1.2")
    for candidate in candidates:
        if (candidate / "meta_data.csv").is_file():
            return candidate
    rendered = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"FakeAVCeleb meta_data.csv not found under: {rendered}")


def _identity_ids(row: dict[str, str]) -> list[str]:
    return [
        value.strip()
        for key in ("source", "target1", "target2")
        if (value := (row.get(key) or "").strip()) and value != "-"
    ]


def _video_path(release: Path, row: dict[str, str]) -> Path:
    """Resolve the v1.2 CSV's split directory/filename representation."""
    filename = (row.get("path") or "").strip()
    directory = (row.get("") or "").strip()
    if not directory:
        # Some corrected metadata releases omit the unnamed trailing column.
        directory = "/".join(filter(None, (
            row.get("type"), row.get("race"), row.get("gender"),
            row.get("source"))))
    normalized = directory.replace("\\", "/").strip("/")
    for prefix in ("FakeAVCeleb_v1.2/", "FakeAVCeleb/"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix):]
            break
    return release / normalized / filename


def release_rows(root: Path, selected_ids: set[str]) -> tuple[list[dict], list[Path]]:
    """Rows whose every source and donor identity belongs to selected_ids."""
    root = root.resolve()
    release = _release_root(root)
    rows = []
    missing = []
    metadata_path = release / "meta_data.csv"
    by_path = defaultdict(list)
    with metadata_path.open(newline="", encoding="utf-8-sig") as stream:
        for metadata in csv.DictReader(stream):
            video = _video_path(release, metadata).resolve()
            by_path[video].append(metadata)
    for video, entries in by_path.items():
        identities = sorted({identity for entry in entries
                             for identity in _identity_ids(entry)})
        # Check the union BEFORE selection: a duplicate row must never hide
        # a donor identity that belongs to training or validation.
        if not identities or not set(identities).issubset(selected_ids):
            continue
        if not video.is_relative_to(root) or not video.is_file():
            missing.append(video)
            continue
        labels = {"real" if (entry.get("method", "").lower() == "real" or
                             entry.get("type") == "RealVideo-RealAudio")
                  else "fake" for entry in entries}
        if len(labels) != 1:
            raise ValueError(f"conflicting real/fake labels for {video}")
        metadata = entries[0]
        methods = sorted({entry.get("method", "") for entry in entries})
        def merged(key, entries=entries):
            values = sorted({entry.get(key, "") for entry in entries})
            return values[0] if len(values) == 1 else "ambiguous:" + ";".join(values)
        rows.append({
            "relative_path": video.relative_to(root).as_posix(),
            "label": labels.pop(),
            "speaker_id": metadata["source"],
            "identity_ids": ";".join(identities),
            "source": merged("method") + ":" + merged("type"),
            "race": merged("race"), "gender": merged("gender"),
            "method": methods[0] if len(methods) == 1 else "ambiguous",
            "method_candidates": ";".join(methods),
            "metadata_rows": len(entries),
            "metadata_ambiguous": str(len(methods) > 1).lower(),
            "type": merged("type"),
        })
    rows.sort(key=lambda row: (row["label"], row["relative_path"]))
    return rows, missing


def build_manifest(
    data_root: Path, checkpoint_path: Path, output_path: Path,
    split: str = "test",
) -> dict[str, int]:
    """Write all available rows restricted to the explicitly selected split."""
    if split not in {"val", "test"}:
        raise ValueError("manifest split must be val or test")
    import torch  # The cache builder reuses release_rows without torch.

    root = data_root.resolve()
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True)
    try:
        selected_ids = set(
            checkpoint["data_split"]["splits"][split]["identities"])
    except KeyError as exc:
        raise ValueError(
            "checkpoint lacks auditable identity-disjoint split provenance") from exc
    if not selected_ids:
        raise ValueError(f"checkpoint {split} split contains no identities")

    rows, missing = release_rows(root, selected_ids)
    if missing:
        examples = "\n  - ".join(str(path) for path in missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} metadata-selected videos are missing; examples:\n"
            f"  - {examples}")
    real_count = sum(row["label"] == "real" for row in rows)
    fake_count = len(rows) - real_count
    if not real_count or not fake_count:
        raise ValueError(
            "held-out manifest must contain both authentic and fake videos; "
            f"found real={real_count}, fake={fake_count}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        "relative_path", "label", "speaker_id", "identity_ids", "source",
        "race", "gender", "method", "type", "method_candidates",
        "metadata_rows", "metadata_ambiguous")
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return {
        "real": real_count,
        "fake": fake_count,
        f"{split}_identities": len(selected_ids),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    args = parser.parse_args()
    counts = build_manifest(
        Path(args.data_root), Path(args.checkpoint), Path(args.output), args.split)
    print(
        "METRIC manifest_real={real} manifest_fake={fake} "
        f"{args.split}_identities={counts[args.split + '_identities']}".format(**counts))
    print(f"METRIC manifest={args.output}")


if __name__ == "__main__":
    main()
