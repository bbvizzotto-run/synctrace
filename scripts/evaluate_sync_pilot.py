"""Validation-only go/no-go evidence for a v2 checkpoint. Never reads test clips."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.build_fakeavceleb_manifest import release_rows
from src.engine.evaluate import _build_model, _clip_tensors, split_excluded
from src.engine.metrics import auroc_from_scores, average_precision, eer_from_scores
from src.engine.reporting import sha256_file, write_report
from src.engine.train import _runtime_provenance, _split_provenance, build_real_loaders


def without_motion(video):
    """Keep appearance, remove every temporal visual cue."""
    return video.mean(dim=1, keepdim=True).expand_as(video)


def without_audio_dynamics(audio):
    return audio.mean(dim=-1, keepdim=True).expand_as(audio)


def synthetic_validation(model, loader, reference, device) -> dict:
    """Pseudo-forgery AUROC by mode, complete and with one stream neutralised."""
    conditions = {
        "audio_and_video": (lambda a: a, lambda v: v),
        "audio_only": (lambda a: a, without_motion),
        "video_only": (without_audio_dynamics, lambda v: v),
    }
    real, fake = defaultdict(list), defaultdict(lambda: defaultdict(list))
    with torch.no_grad():
        for batch in loader:
            for name, (on_audio, on_video) in conditions.items():
                scores = []
                for view in ("anchor", "neg"):
                    embedding = model.encode(on_audio(batch[view + "_a"].to(device)),
                                             on_video(batch[view + "_v"].to(device)))
                    scores.append(F.pairwise_distance(embedding, reference.expand_as(embedding)).cpu())
                real[name].append(scores[0])
                for mode, score in zip(batch["manipulation_mode"], scores[1]):
                    fake[name][mode].append(score.reshape(1))
    return {name: {"overall": auroc_from_scores([s for v in fake[name].values() for s in v], real[name]),
                   **{mode: auroc_from_scores(values, real[name])
                      for mode, values in sorted(fake[name].items())}}
            for name in conditions}


def real_validation(model, rows, config, reference, device) -> dict:
    scores = defaultdict(list)
    with torch.no_grad():
        for row in rows:
            audio, video = _clip_tensors(row["absolute_path"], config, device)
            embedding = model.encode(audio, video)
            group = "real" if row["label"] == "real" else row["type"]
            scores[group].append(F.pairwise_distance(embedding, reference.expand_as(embedding)).cpu())
    real = scores.pop("real")
    fake = [score for values in scores.values() for score in values]
    return {"n_real": len(real), "n_fake": len(fake), "auroc": auroc_from_scores(fake, real),
            "eer": eer_from_scores(fake, real), "average_precision": average_precision(fake, real),
            "auroc_by_type": {name: auroc_from_scores(values, real)
                              for name, values in sorted(scores.items())}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="experiments/reports/sync_v2_pilot_seed42.json")
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("preserve the existing pilot report")
    device = torch.device(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model, _, state, config = _build_model(state["config"], args.checkpoint, device)
    reference = state["reference_embedding"].to(device).reshape(1, -1)
    loaders = build_real_loaders(config, str(args.data_root), state["seed"])
    ratios = tuple(state["data_split"]["ratios"][name] for name in ("train", "val", "test"))
    if _split_provenance(loaders, state["seed"], ratios) != state["data_split"]:
        raise ValueError("identity partitions changed since training")
    # An identity whose authentic clip is unusable leaves the partition together
    # with its fakes; experiments/cache/sync_v2/index.json records the reason.
    rows, missing = release_rows(args.data_root, set(state["data_split"]["splits"]["val"]["identities"]))
    if missing:
        raise FileNotFoundError(f"{len(missing)} validation videos are missing: {missing[0]}")
    for row in rows:
        row["absolute_path"] = str(args.data_root.resolve() / row["relative_path"])
    rows, excluded = split_excluded(rows, config)
    synthetic = synthetic_validation(model, loaders["val"], reference, device)
    detection = real_validation(model, rows, config, reference, device)
    write_report(args.output, {
        "status": "development_validation_only_not_confirmatory", "test_clips_read": 0,
        "campaign_name": config["campaign_name"], "seed": state["seed"],
        "checkpoint_sha256": sha256_file(args.checkpoint), "runtime": _runtime_provenance(device),
        "synthetic_validation_auroc": synthetic, "real_validation": detection, "excluded": excluded})
    print("METRIC " + " ".join(f"synthetic_{name}={values['overall']:.4f}" for name, values in synthetic.items()))
    print(f"METRIC real_validation_auroc={detection['auroc']:.4f} report={args.output}")


if __name__ == "__main__":
    main()
