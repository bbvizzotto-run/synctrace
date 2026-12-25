"""Cross-fitted test of the projected readout on identities new to the hypothesis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from scripts.diagnose_pretrained_sync import load_syncnet
from scripts.run_mouth_alignment_pilot import build_sample, distance
from scripts.train_local_alignment import train_variant
from src.data.alignment_cache import fit_mfcc_normalization
from src.data.preprocessing import Preprocessing
from src.engine.reporting import sha256_file, write_report
from src.engine.train import _runtime_provenance

READOUTS = ("projected", "latent", "frozen_video", "frozen_audio", "teacher_raw")


def auroc(fake: np.ndarray, real: np.ndarray) -> float:
    return float(wins(fake, real).mean())


def wins(fake, real) -> np.ndarray:
    fake, real = np.asarray(fake)[:, None], np.asarray(real)[None]
    return (fake > real) + 0.5 * (fake == real)


def training_samples(samples: list[dict], fold: str) -> list[dict]:
    """Authentic clips outside the evaluated fold."""
    return [{**sample, "row": {**sample["row"], "split": "train"}} for sample in samples
            if sample["row"]["label"] == "real" and sample["row"]["fold"] != fold]


@torch.no_grad()
def score_fold(model, samples, mean, std, margin, device) -> dict:
    """Clip scores under every readout, plus displacement of authentic clips."""
    scores = {name: [] for name in READOUTS}
    aligned, shifted = {"projected": [], "latent": []}, {"projected": [], "latent": []}
    for sample in samples:
        count = sample["n_windows"]
        frames = sample["video"].to(device).float().div(127.5).sub(1)
        mfcc = ((sample["mfcc"] - mean[:, None]) / std[:, None]).to(device)

        def encode(frames, mfcc, count=count):
            video, audio = (value[:count] for value in model.encode_clip(frames, mfcc))
            return (video, audio), (model.teacher_projection(video), model.teacher_projection(audio))

        latent, projected = encode(frames, mfcc)
        _, still_video = encode(frames.mean(0, keepdim=True).expand_as(frames), mfcc)
        _, still_audio = encode(frames, mfcc.mean(1, keepdim=True).expand_as(mfcc))
        for name, pair in (("projected", projected), ("latent", latent),
                           ("frozen_video", still_video), ("frozen_audio", still_audio)):
            scores[name].append(distance(*pair, margin))
        video, audio = sample["teacher_v"], sample["teacher_a"]
        scores["teacher_raw"].append(float((video - audio)[margin:-margin].norm(dim=-1).mean()))
        if sample["row"]["label"] == "real":
            for name, pair in (("projected", projected), ("latent", latent)):
                aligned[name].append(distance(*pair, margin))
                shifted[name] += [distance(*pair, margin, lag) for lag in (-6, 6)]
    return {"scores": scores, "temporal_auroc_240ms": {
        name: auroc(shifted[name], aligned[name]) for name in aligned}}


def bootstrap_auroc(rows_by_fold: dict, runs: list[dict], repeats: int, seed: int, names) -> tuple[dict, dict]:
    """Mean AUROC over folds and seeds; identities resampled within each fold.

    Scores of different models share no scale, so AUROCs are averaged and
    scores are never pooled. All names share the resampled identities.
    """
    rng, layout = np.random.default_rng(seed), {}
    for fold, rows in rows_by_fold.items():
        speakers = sorted({row["speaker_id"] for row in rows})
        position = {speaker: index for index, speaker in enumerate(speakers)}
        owner = np.array([position[row["speaker_id"]] for row in rows])
        fake = np.array([row["label"] == "fake" for row in rows])
        weights = rng.multinomial(len(speakers), np.full(len(speakers), 1 / len(speakers)), size=repeats)
        layout[fold] = (fake, weights[:, owner[fake]].astype(float), weights[:, owner[~fake]].astype(float))
    points, draws = {}, {}
    for name in names:
        point, draw = [], []
        for run in runs:
            fake, fake_weight, real_weight = layout[run["fold"]]
            values = np.asarray(run["scores"][name])
            table = wins(values[fake], values[~fake])
            point.append(table.mean())
            draw.append(((fake_weight @ table) * real_weight).sum(1)
                        / (fake_weight.sum(1) * real_weight.sum(1)))
        points[name], draws[name] = float(np.mean(point)), np.mean(draw, axis=0)
    return points, draws


def interval(values) -> list[float]:
    return np.quantile(values, [0.025, 0.975]).tolist()


def aggregate(rows_by_fold: dict, runs: list[dict], repeats: int, seed: int) -> dict:
    points, draws = bootstrap_auroc(rows_by_fold, runs, repeats, seed, READOUTS)
    return {"real_auroc": {name: {"mean": points[name], "ci95": interval(draws[name])} for name in READOUTS},
            "paired_difference": {f"projected_minus_{other}": {
                "mean": points["projected"] - points[other],
                "ci95": interval(draws["projected"] - draws[other])} for other in ("latent", "teacher_raw")},
            "temporal_auroc_240ms": {name: float(np.mean([run["temporal_auroc_240ms"][name] for run in runs]))
                                     for name in ("projected", "latent")}}


def by_forgery_type(rows_by_fold: dict, runs: list[dict]) -> dict:
    kinds = sorted({row["type"] for rows in rows_by_fold.values() for row in rows if row["label"] == "fake"})
    result = {}
    for kind in kinds:
        for name in ("projected", "teacher_raw"):
            values = []
            for run in runs:
                rows, score = rows_by_fold[run["fold"]], np.asarray(run["scores"][name])
                fake = np.array([row["type"] == kind for row in rows])
                real = np.array([row["label"] == "real" for row in rows])
                if fake.any():
                    values.append(auroc(score[fake], score[real]))
            result.setdefault(kind, {})[name] = float(np.mean(values))
    return result


def decide(summary: dict, rule: dict) -> dict:
    """Apply the registered thresholds, without tuning."""
    real = summary["real_auroc"]
    low, high = rule["teacher_real_auroc"]
    checks = {
        "pipeline_valid": low <= real["teacher_raw"]["mean"] <= high,
        "real": real["projected"]["mean"] >= rule["projected_real_auroc_min"],
        "real_interval": real["projected"]["ci95"][0] >= rule["projected_real_ci_lower_min"],
        "better_than_latent": (summary["paired_difference"]["projected_minus_latent"]["ci95"][0]
                               > rule["projected_minus_latent_ci_lower_min"]),
        "temporal": summary["temporal_auroc_240ms"]["projected"] >= rule["projected_temporal_auroc_min"],
        **{f"{name}_control": abs(real[name]["mean"] - 0.5) <= rule["frozen_stream_max_deviation"]
           for name in ("frozen_video", "frozen_audio")}}
    return {"checks": checks, "proceed": all(checks.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--dependency-root", required=True)
    parser.add_argument("--config", default="config/campaign_v2_sync.yaml")
    parser.add_argument("--protocol", default="config/projected_readout_folds_v1.yaml")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    protocol = yaml.safe_load(Path(args.protocol).read_text(encoding="utf-8"))
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    output = Path("experiments/reports") / protocol["protocol"]
    checkpoints = Path("experiments/checkpoints") / protocol["protocol"]
    if output.exists() or checkpoints.exists():
        parser.error("preserve previous protocol outputs")
    device = torch.device(args.device)
    teacher, mfcc, weights = load_syncnet(args.reference_root, args.dependency_root, device)
    if sha256_file(weights) != protocol["teacher"]["weights_sha256"]:
        parser.error("SyncNet weights differ from the registered reference")
    scope = json.loads(Path(args.scope).read_text(encoding="utf-8"))
    contract, cache_root = Preprocessing.from_config(config), config["data"]["generator"]["cache_root"]
    samples = []
    for number, row in enumerate(scope["rows"], 1):
        samples.append(build_sample(row, args.data_root.resolve(), cache_root, contract,
                                    protocol, teacher, mfcc, device))
        if number % 200 == 0 or number == len(scope["rows"]):
            print(f"METRIC teacher_features={number}/{len(scope['rows'])}", flush=True)
    del teacher
    output.mkdir(parents=True)
    checkpoints.mkdir(parents=True)
    margin, runtime, runs, rows_by_fold = protocol["preprocessing"]["interior_margin"], _runtime_provenance(device), [], {}
    for fold in scope["folds"]:
        train = training_samples(samples, fold)
        held_out = [sample for sample in samples if sample["row"]["fold"] == fold]
        rows_by_fold[fold] = [sample["row"] for sample in held_out]
        seen = {sample["row"]["speaker_id"] for sample in train}
        if any(seen & {row["speaker_id"], *row["identity_ids"].split(";")} for row in rows_by_fold[fold]):
            raise ValueError("an evaluated identity was used for training")
        mean, std = fit_mfcc_normalization(train)
        for seed in protocol["optimization_seeds"]:
            model, trace = train_variant({**protocol, "seed": seed}, train, mean, std, device,
                                         protocol["objective"]["distillation_weight"])
            target = checkpoints / f"fold{fold}_seed{seed}.pt"
            torch.save({"model": {key: value.cpu() for key, value in model.state_dict().items()},
                        "config": protocol, "fold": fold, "optimization_seed": seed,
                        "mfcc_mean": mean, "mfcc_std": std, "runtime": runtime}, target)
            run = {"fold": fold, "optimization_seed": seed, "train_clips": len(train), "trace": trace,
                   "checkpoint_sha256": sha256_file(target),
                   **score_fold(model, held_out, mean, std, margin, device)}
            runs.append(run)
            write_report(output / f"fold{fold}_seed{seed}.json", {**run, "rows": rows_by_fold[fold]})
            fake = np.array([row["label"] == "fake" for row in rows_by_fold[fold]])
            values = {name: auroc(np.asarray(run["scores"][name])[fake], np.asarray(run["scores"][name])[~fake])
                      for name in READOUTS}
            print(f"METRIC fold={fold} seed={seed} " + " ".join(f"{k}={v:.4f}" for k, v in values.items())
                  + f" temporal={run['temporal_auroc_240ms']['projected']:.4f}", flush=True)
    bootstrap = protocol["evaluation"]["bootstrap"]
    summary = aggregate(rows_by_fold, runs, bootstrap["repeats"], bootstrap["seed"])
    decision = decide(summary, protocol["decision"])
    coverage = {fold: {label: sum(row["label"] == label for row in rows) for label in ("real", "fake")}
                for fold, rows in rows_by_fold.items()}
    write_report(output / "summary.json", {
        "status": "development_cross_fitting_not_confirmatory", "reserved_test_clips_read": 0,
        "config": protocol, "coverage": coverage, "excluded": scope["excluded"], **summary,
        "by_forgery_type": by_forgery_type(rows_by_fold, runs),
        "pretraining_identity_overlap": "not_audited", "runtime": runtime, "decision": decision})
    print("METRIC summary=" + json.dumps(summary), flush=True)
    print("METRIC decision=" + json.dumps(decision), flush=True)


if __name__ == "__main__":
    main()
