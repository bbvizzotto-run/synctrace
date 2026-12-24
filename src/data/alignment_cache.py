"""Audited cache consumption and within-clip negatives for local alignment."""

import json
from pathlib import Path

import torch

from src.engine.reporting import sha256_file


def validate_cache_index(index):
    if index.get("status") != "completed_development_cache" or index.get("test_clips_read") != 0:
        raise ValueError("a completed development-only cache is required")
    sets = {split: set(index["identity_splits"][split]["identities"]) for split in ("train", "val", "test")}
    if any(sets[a] & sets[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("cache identity splits overlap")
    paths = set()
    for entry in index["entries"]:
        split = entry["split"]
        if split not in {"train", "val"}:
            raise ValueError("test entries are prohibited")
        identities = set(entry["identity_ids"].split(";")) | {entry["speaker_id"]}
        if not identities or not identities.issubset(sets[split]):
            raise ValueError("entry includes an identity outside its split")
        if split == "train" and (entry["label"] != "real" or "RealVideo-RealAudio" not in Path(entry["relative_path"]).parts):
            raise ValueError("training cache must contain authentic source clips only")
        if entry["relative_path"] in paths:
            raise ValueError("duplicate cache clip")
        paths.add(entry["relative_path"])
        if entry["n_windows"] <= 24:
            raise ValueError("insufficient support for within-clip lag candidates")
        if Path(entry["cache_file"]).name != entry["cache_file"]:
            raise ValueError("cache file must be a local basename")


def open_cache(path):
    index_path = Path(path)
    index = json.loads(index_path.read_text())
    validate_cache_index(index)
    return index_path.parent, index


def load_entry(root, entry, fingerprint):
    path = root / entry["cache_file"]
    if sha256_file(path) != entry["cache_sha256"]:
        raise ValueError("cached tensor artifact has changed")
    value = torch.load(path, map_location="cpu", weights_only=True)
    if value["fingerprint"] != fingerprint or value["clip_sha256"] != entry["clip_sha256"]:
        raise ValueError("cache preprocessing or source provenance differs")
    if any(value["row"].get(key) != entry[key] for key in
           ("relative_path", "split", "label", "speaker_id", "identity_ids", "type")):
        raise ValueError("cache row provenance differs")
    count = value["n_windows"]
    if (count != entry["n_windows"] or value["video"].dtype != torch.uint8
            or value["video"].ndim != 4 or value["video"].shape[1] != 3
            or value["mfcc"].ndim != 2 or value["mfcc"].shape[0] != 13
            or count + 5 > len(value["video"]) or (count - 1) * 4 + 20 > value["mfcc"].shape[1]
            or any(len(value[key]) != count or not torch.isfinite(value[key]).all()
                   for key in ("teacher_v", "teacher_a")) or not torch.isfinite(value["mfcc"]).all()):
        raise ValueError("cache windows or tensor contents are invalid")
    return value


def fit_mfcc_normalization(samples):
    if not samples or any(sample["row"]["split"] != "train" or sample["row"]["label"] != "real" for sample in samples):
        raise ValueError("normalization requires authentic training samples only")
    values = torch.cat([sample["mfcc"].double() for sample in samples], dim=1)
    return values.mean(1).float(), values.std(1, unbiased=False).clamp_min(1e-3).float()


def window_batch(samples, indices, starts, lags, mean, std):
    video, audio, tv, ta = [], [], [], []
    for index, start in zip(indices, starts, strict=True):
        sample = samples[index]
        if sample["row"]["split"] != "train" or sample["row"]["label"] != "real":
            raise ValueError("alignment training accepts authentic training clips only")
        if start < 0 or start + 5 > len(sample["video"]) or any(
                start + lag < 0 or start + lag >= sample["n_windows"] for lag in lags):
            raise ValueError("lag candidate crosses clip support")
        video.append(sample["video"][start:start + 5].float().div(127.5).sub(1))
        audio.append(torch.stack([(sample["mfcc"][:, (start + lag) * 4:(start + lag) * 4 + 20] - mean[:, None]) / std[:, None]
                                  for lag in lags]))
        tv.append(sample["teacher_v"][start])
        ta.append(sample["teacher_a"][[start + lag for lag in lags]])
    return {"video": torch.stack(video), "audio": torch.stack(audio),
            "teacher_video": torch.stack(tv), "teacher_audio": torch.stack(ta)}
