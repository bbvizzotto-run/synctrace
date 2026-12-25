"""Confirmation in two separate stages: train the final models, then read the test once.

The test stage refuses any checkpoint whose hash was not registered beforehand
and prints no score until every score, interval and decision is on disk.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from scripts.diagnose_pretrained_sync import load_syncnet
from scripts.run_mouth_alignment_pilot import build_sample
from scripts.run_projected_readout_folds import bootstrap_auroc, interval
from scripts.score_relative_sync import (
    donors,
    fold_curves,
    frozen_audio_distance,
    of_type,
    student_scores,
)
from scripts.train_local_alignment import train_variant
from src.data.alignment_cache import fit_mfcc_normalization
from src.data.preprocessing import Preprocessing
from src.engine.reporting import sha256_file, write_report
from src.engine.train import _runtime_provenance


def train_models(samples: list[dict], protocol: dict, target: Path, device) -> dict[str, str]:
    """One model per optimization seed, on authentic development clips only."""
    target.mkdir(parents=True)
    mean, std = fit_mfcc_normalization(samples)
    hashes, traces, runtime = {}, {}, _runtime_provenance(device)
    for seed in protocol["optimization_seeds"]:
        model, traces[str(seed)] = train_variant({**protocol, "seed": seed}, samples, mean, std, device,
                                                 protocol["objective"]["distillation_weight"])
        path = target / f"seed{seed}.pt"
        torch.save({"model": {key: value.cpu() for key, value in model.state_dict().items()},
                    "config": protocol, "optimization_seed": seed,
                    "mfcc_mean": mean, "mfcc_std": std, "runtime": runtime}, path)
        hashes[path.name] = sha256_file(path)
    write_report(target / "models.json", {"sha256": hashes, "train_clips": len(samples), "traces": traces,
                                          "config": protocol, "runtime": runtime})
    return hashes


def verify_models(folder: Path, registered: dict[str, str], seeds: list[int]) -> list[Path]:
    """Every registered checkpoint, unchanged, and no other."""
    if set(registered) != {f"seed{seed}.pt" for seed in seeds}:
        raise ValueError("the registered models do not match the protocol seeds")
    paths = [folder / name for name in registered]
    for path in paths:
        if sha256_file(path) != registered[path.name]:
            raise ValueError(f"checkpoint differs from its registered hash: {path.name}")
    return paths


def decide(auroc: dict, difference: dict, rule: dict) -> dict:
    """The approved criteria. Any scientific failure outranks an invalid run."""
    low, high = rule["swapped_control"]
    teacher_low, teacher_high = rule["teacher_absolute"]
    checks = {"primary": auroc["projected_relative"]["ci95"][0] >= rule["primary_ci_lower_min"],
              **{name: low <= auroc[f"projected_relative_{name}"]["mean"] <= high
                 for name in ("swapped_audio", "swapped_video")}}
    valid = teacher_low <= auroc["teacher_absolute"]["mean"] <= teacher_high
    outcome = "not_confirmed" if not all(checks.values()) else "confirmed" if valid else "invalid"
    secondary = (difference["projected_relative_minus_teacher_relative"]["ci95"][0]
                 > -rule["secondary_noninferiority_margin"]) if outcome == "confirmed" else None
    return {"outcome": outcome, "checks": {**checks, "processing_valid": valid},
            "secondary_noninferior_to_teacher": secondary}


def confirm(samples: list[dict], teacher, paths: list[Path], protocol: dict, output: Path, device) -> dict:
    score, rows = protocol["score"], [sample["row"] for sample in samples]
    max_lag, donor = score["max_lag_frames"], donors(rows, score["donor_seed"])
    reference = fold_curves([sample["teacher_v"].to(device) for sample in samples],
                            [sample["teacher_a"].to(device) for sample in samples], donor, max_lag, False)
    frozen = np.array([frozen_audio_distance(teacher, sample, sample["mfcc"], max_lag, device) for sample in samples])
    features = {"teacher": [(sample["teacher_v"].half(), sample["teacher_a"].half()) for sample in samples]}
    runs = []
    for path in paths:
        scores, curves, features[path.stem] = student_scores(
            path, protocol["model"], samples, donor, reference, frozen, max_lag, score["reference_lags_from"], device)
        runs.append({"fold": "test", "model": path.stem, "scores": scores})
        write_report(output / f"{path.stem}.json", {
            "model": path.stem, "rows": rows, "donor_index": donor,
            "scores": {name: list(map(float, values)) for name, values in scores.items()},
            "lag_curves": {name: {key: value.tolist() for key, value in conditions.items()}
                           for name, conditions in curves.items()}})
    torch.save({"rows": rows, "features": features}, output / "features.pt")
    names, bootstrap = list(runs[0]["scores"]), protocol["bootstrap"]

    def summarize(rows_by_fold, runs):
        points, draws = bootstrap_auroc(rows_by_fold, runs, bootstrap["repeats"], bootstrap["seed"], names)
        return {name: {"mean": points[name], "ci95": interval(draws[name])} for name in names}, points, draws

    auroc, points, draws = summarize({"test": rows}, runs)
    difference = {f"{a}_minus_{b}": {"mean": points[a] - points[b], "ci95": interval(draws[a] - draws[b])}
                  for a, b in (("projected_relative", "teacher_relative"), ("projected_relative", "projected_absolute"),
                               ("projected_absolute", "teacher_absolute"))}
    kinds = sorted({row["type"] for row in rows if row["label"] == "fake"})
    return {"coverage": {label: sum(row["label"] == label for row in rows) for label in ("real", "fake")},
            "auroc": auroc, "paired_difference": difference,
            "by_model": {run["model"]: summarize({"test": rows}, [run])[0]["projected_relative"] for run in runs},
            "by_forgery_type": {kind: summarize(*of_type({"test": rows}, runs, kind))[0] for kind in kinds},
            "decision": decide(auroc, difference, protocol["decision"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("train", "test"))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--dependency-root", required=True)
    parser.add_argument("--models", type=Path, help="test stage: folder with the trained checkpoints")
    parser.add_argument("--registry", type=Path, default=Path("config/confirmation_v1_models.json"))
    parser.add_argument("--config", default="config/campaign_v2_sync.yaml")
    parser.add_argument("--protocol", default="config/confirmation_v1.yaml")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    protocol = yaml.safe_load(Path(args.protocol).read_text(encoding="utf-8"))
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    scope = json.loads(Path(args.scope).read_text(encoding="utf-8"))
    if scope["stage"] != args.stage:
        parser.error("the prepared clips belong to the other stage")
    checkpoints = Path("experiments/checkpoints") / protocol["protocol"]
    output = Path("experiments/reports") / protocol["protocol"]
    target = checkpoints if args.stage == "train" else output
    if target.exists():
        parser.error("this stage already ran; the protocol allows a single use")
    if args.stage == "test":  # Before any test clip is decoded.
        registry = json.loads(args.registry.read_text(encoding="utf-8"))
        paths = verify_models(args.models, registry["sha256"], protocol["optimization_seeds"])
    device = torch.device(args.device)
    teacher, mfcc, weights = load_syncnet(args.reference_root, args.dependency_root, device)
    if sha256_file(weights) != protocol["teacher"]["weights_sha256"]:
        parser.error("SyncNet weights differ from the registered reference")
    contract, cache_root = Preprocessing.from_config(config), config["data"]["generator"]["cache_root"]
    samples = []
    for number, row in enumerate(scope["rows"], 1):
        samples.append(build_sample(row, args.data_root.resolve(), cache_root, contract,
                                    protocol, teacher, mfcc, device))
        if number % 100 == 0 or number == len(scope["rows"]):
            print(f"METRIC teacher_features={number}/{len(scope['rows'])}", flush=True)
    if args.stage == "train":
        hashes = train_models(samples, protocol, checkpoints, device)
        print("METRIC models=" + json.dumps(hashes), flush=True)
        return
    output.mkdir(parents=True)
    result = confirm(samples, teacher, paths, protocol, output, device)
    write_report(output / "summary.json", {
        "status": "confirmatory_single_use", "config": protocol, "models": registry["sha256"],
        "excluded": scope["excluded"], "pretraining_identity_overlap": "not_audited",
        "runtime": _runtime_provenance(device), **result})
    for group in ("auroc", "paired_difference", "by_model"):
        for name, value in result[group].items():
            print(f"RESULT {group} {name} {value['mean']:.4f} [{value['ci95'][0]:.4f}; {value['ci95'][1]:.4f}]")
    for kind, values in result["by_forgery_type"].items():
        for name in ("projected_relative", "teacher_relative", "teacher_absolute"):
            print(f"RESULT {kind} {name} {values[name]['mean']:.4f} "
                  f"[{values[name]['ci95'][0]:.4f}; {values[name]['ci95'][1]:.4f}]")
    print("RESULT coverage " + json.dumps(result["coverage"]) + f" excluded {len(scope['excluded'])}")
    print("RESULT decision " + json.dumps(result["decision"]), flush=True)


if __name__ == "__main__":
    main()
