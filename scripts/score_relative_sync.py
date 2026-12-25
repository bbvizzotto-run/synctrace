"""Rescore the cross-fitted models by distance at zero lag relative to other lags."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from scripts.diagnose_pretrained_sync import load_syncnet
from scripts.run_mouth_alignment_pilot import build_sample
from scripts.run_projected_readout_folds import auroc, bootstrap_auroc, interval
from src.data.preprocessing import Preprocessing
from src.encoder.local_alignment import LocalAlignmentEncoder
from src.engine.reporting import sha256_file, write_report
from src.engine.train import _runtime_provenance

READOUTS = ("projected", "latent", "teacher")
CONDITIONS = ("original", "swapped_audio", "swapped_video")


def lag_curve(video, audio, max_lag: int, unit: bool) -> np.ndarray:
    """Mean distance at every lag, always on the same interior video windows."""
    count = min(len(video), len(audio))
    video, audio = video[:count].float(), audio[:count].float()
    if count <= 2 * max_lag:
        raise ValueError("clip is too short for the lag range")
    if unit:
        video, audio = F.normalize(video, dim=-1), F.normalize(audio, dim=-1)
    anchor = video[max_lag:count - max_lag]
    return torch.stack([(anchor - audio[max_lag + lag:count - max_lag + lag]).norm(dim=-1).mean()
                        for lag in range(-max_lag, max_lag + 1)]).cpu().numpy()


def relative(curves, max_lag: int, reference_from: int) -> np.ndarray:
    """Zero-lag distance minus the mean distance at clearly wrong lags."""
    curves = np.asarray(curves, dtype=float)
    lags = np.abs(np.arange(-max_lag, max_lag + 1))
    return curves[:, max_lag] - curves[:, lags >= reference_from].mean(1)


def donors(rows: list[dict], seed: int) -> list[int]:
    """For each clip, an authentic clip that shares none of its identities."""
    rng = np.random.default_rng(seed)
    real = [index for index, row in enumerate(rows) if row["label"] == "real"]

    def people(row):
        return {row["speaker_id"], *row["identity_ids"].split(";")}

    return [int(rng.choice([index for index in real if not people(rows[index]) & people(row)])) for row in rows]


def fold_curves(video: list, audio: list, donor: list[int], max_lag: int, unit: bool) -> dict:
    pairs = {"original": lambda i: (video[i], audio[i]), "swapped_audio": lambda i: (video[i], audio[donor[i]]),
             "swapped_video": lambda i: (video[donor[i]], audio[i])}
    return {name: np.stack([lag_curve(*pair(i), max_lag, unit) for i in range(len(video))])
            for name, pair in pairs.items()}


@torch.no_grad()
def frozen_audio_distance(teacher, sample, waveform_mfcc, max_lag, device) -> float:
    """SyncNet distance when every audio window is the clip's mean spectrum."""
    still = waveform_mfcc.mean(1, keepdim=True).expand(-1, 20)[None, None].to(device)
    audio = teacher.forward_aud(still).cpu()
    return float((sample["teacher_v"][max_lag:-max_lag] - audio).norm(dim=-1).mean())


def scores_of(curves: dict, max_lag: int, reference_from: int) -> dict:
    """Flat score names: readout, score kind and, for controls, the condition."""
    result = {}
    for readout, conditions in curves.items():
        for condition, values in conditions.items():
            suffix = "" if condition == "original" else f"_{condition}"
            result[f"{readout}_absolute{suffix}"] = values[:, max_lag]
            result[f"{readout}_relative{suffix}"] = relative(values, max_lag, reference_from)
    return result


@torch.no_grad()
def student_scores(path, architecture, samples, donor, reference, frozen, max_lag, reference_from, device):
    """Scores, lag curves and half-precision embeddings of one saved student."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = LocalAlignmentEncoder(**architecture).to(device).eval()
    model.load_state_dict(state["model"])
    mean, std = state["mfcc_mean"][:, None], state["mfcc_std"][:, None]
    latent = []
    for sample in samples:
        video, audio = model.encode_clip(sample["video"].to(device).float().div(127.5).sub(1),
                                         ((sample["mfcc"] - mean) / std).to(device))
        latent.append((video[:sample["n_windows"]], audio[:sample["n_windows"]]))
    projected = [tuple(model.teacher_projection(part) for part in pair) for pair in latent]
    curves = {"teacher": reference, **{name: fold_curves(*map(list, zip(*pairs, strict=True)), donor, max_lag, True)
                                       for name, pairs in (("projected", projected), ("latent", latent))}}
    scores = {**scores_of(curves, max_lag, reference_from), "teacher_absolute_frozen_audio": frozen}
    return scores, curves, [tuple(part.half().cpu() for part in pair) for pair in latent]


def of_type(rows_by_fold: dict, runs: list[dict], kind: str) -> tuple[dict, list[dict]]:
    keep = {fold: [i for i, row in enumerate(rows) if row["label"] == "real" or row["type"] == kind]
            for fold, rows in rows_by_fold.items()}
    return ({fold: [rows_by_fold[fold][i] for i in indices] for fold, indices in keep.items()},
            [{"fold": run["fold"], "scores": {name: np.asarray(values)[keep[run["fold"]]]
                                              for name, values in run["scores"].items()}} for run in runs])


def decide(summary: dict, error: float, rule: dict) -> dict:
    """Apply the registered thresholds, without tuning."""
    real = summary["projected_relative"]
    checks = {"reproduces_saved_runs": error <= rule["reproduction_max_error"],
              "real": real["mean"] >= rule["relative_real_auroc_min"],
              "real_interval": real["ci95"][0] >= rule["relative_real_ci_lower_min"],
              **{f"{name}_control": abs(summary[f"projected_relative_{name}"]["mean"] - 0.5)
                 <= rule["control_max_deviation"] for name in ("swapped_audio", "swapped_video")}}
    return {"checks": checks, "candidate_for_confirmation": all(checks.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--source", required=True, type=Path, help="experiments folder of the source run")
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--dependency-root", required=True)
    parser.add_argument("--config", default="config/campaign_v2_sync.yaml")
    parser.add_argument("--protocol", default="config/relative_sync_score_v1.yaml")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    protocol = yaml.safe_load(Path(args.protocol).read_text(encoding="utf-8"))
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    reports, checkpoints = (args.source / name / protocol["source_protocol"] for name in ("reports", "checkpoints"))
    source = json.loads((reports / "summary.json").read_text(encoding="utf-8"))["config"]
    output = Path("experiments/reports") / protocol["protocol"]
    if output.exists():
        parser.error("preserve previous protocol outputs")
    device, max_lag = torch.device(args.device), protocol["max_lag_frames"]
    if max_lag != source["preprocessing"]["interior_margin"]:
        parser.error("the lag range must match the margin of the source runs")
    teacher, mfcc, weights = load_syncnet(args.reference_root, args.dependency_root, device)
    if sha256_file(weights) != source["teacher"]["weights_sha256"]:
        parser.error("SyncNet weights differ from the source run")
    scope = json.loads(Path(args.scope).read_text(encoding="utf-8"))
    contract, cache_root = Preprocessing.from_config(config), config["data"]["generator"]["cache_root"]
    output.mkdir(parents=True)
    runs, rows_by_fold, errors = [], {}, []
    for fold in scope["folds"]:
        rows = [row for row in scope["rows"] if row["fold"] == fold]
        saved = {seed: json.loads((reports / f"fold{fold}_seed{seed}.json").read_text(encoding="utf-8"))
                 for seed in source["optimization_seeds"]}
        if any([row["relative_path"] for row in item["rows"]] != [row["relative_path"] for row in rows]
               for item in saved.values()):
            raise ValueError("the evaluated clips differ from the source run")
        samples = [build_sample(row, args.data_root.resolve(), cache_root, contract, source, teacher, mfcc, device)
                   for row in rows]
        print(f"METRIC fold={fold} clips={len(rows)}", flush=True)
        rows_by_fold[fold], donor = rows, donors(rows, protocol["controls"]["donor_seed"] + int(fold))
        fake = np.array([row["label"] == "fake" for row in rows])
        reference = fold_curves([sample["teacher_v"].to(device) for sample in samples],
                                [sample["teacher_a"].to(device) for sample in samples], donor, max_lag, False)
        frozen = np.array([frozen_audio_distance(teacher, sample, sample["mfcc"], max_lag, device)
                           for sample in samples])
        features = {"teacher": [(sample["teacher_v"].half(), sample["teacher_a"].half()) for sample in samples]}
        for seed, item in saved.items():
            path = checkpoints / f"fold{fold}_seed{seed}.pt"
            if sha256_file(path) != item["checkpoint_sha256"]:
                raise ValueError(f"checkpoint differs from its report: {path}")
            scores, curves, latent = student_scores(
                path, source["model"], samples, donor, reference, frozen, max_lag, protocol["reference_lags_from"], device)
            old = np.asarray(item["scores"]["projected"])
            values = {name: auroc(scores[name][fake], scores[name][~fake])
                      for name in ("projected_absolute", "projected_relative", "latent_relative", "teacher_relative")}
            errors.append(abs(values["projected_absolute"] - auroc(old[fake], old[~fake])))
            features[f"latent_seed{seed}"] = latent
            runs.append({"fold": fold, "seed": seed, "scores": scores})
            write_report(output / f"fold{fold}_seed{seed}.json", {
                "fold": fold, "optimization_seed": seed, "rows": rows, "donor_index": donor,
                "scores": {name: list(map(float, value)) for name, value in scores.items()},
                "lag_curves": {name: {key: value.tolist() for key, value in conditions.items()}
                               for name, conditions in curves.items()}})
            print(f"METRIC fold={fold} seed={seed} " + " ".join(f"{k}={v:.4f}" for k, v in values.items()), flush=True)
        # Embeddings let later scores be studied without video, faces or a GPU.
        torch.save({"rows": rows, "features": features}, output / f"features_fold{fold}.pt")
        del samples, features
    names, bootstrap = list(runs[0]["scores"]), protocol["evaluation"]["bootstrap"]

    def summarize(rows, runs):
        points, draws = bootstrap_auroc(rows, runs, bootstrap["repeats"], bootstrap["seed"], names)
        return {name: {"mean": points[name], "ci95": interval(draws[name])} for name in names}, points, draws

    summary, points, draws = summarize(rows_by_fold, runs)
    difference = {f"{a}_minus_{b}": {"mean": points[a] - points[b], "ci95": interval(draws[a] - draws[b])}
                  for a, b in (("projected_relative", "projected_absolute"), ("projected_relative", "teacher_relative"),
                               ("latent_relative", "projected_relative"), ("teacher_relative", "teacher_absolute"))}
    kinds = sorted({row["type"] for rows in rows_by_fold.values() for row in rows if row["label"] == "fake"})
    decision = decide(summary, max(errors), protocol["decision"])
    write_report(output / "summary.json", {
        "status": "exploratory_same_identities_not_confirmatory", "reserved_test_clips_read": 0,
        "config": protocol, "max_reproduction_error": max(errors), "auroc": summary,
        "paired_difference": difference,
        "by_forgery_type": {kind: summarize(*of_type(rows_by_fold, runs, kind))[0] for kind in kinds},
        "runtime": _runtime_provenance(device), "decision": decision})
    print(f"METRIC max_reproduction_error={max(errors):.5f}")
    print("METRIC decision=" + json.dumps(decision), flush=True)


if __name__ == "__main__":
    main()
