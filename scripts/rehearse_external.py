"""Check the external preparation on development clips, against the saved scores.

Uses the held-out fold models of an earlier protocol. It also measures how well
SyncNet tells authentic pairs from swapped ones, which sets the validity limit
of the external pilot before any external clip is opened.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from scripts.diagnose_pretrained_sync import load_syncnet
from scripts.external_scoring import embed, lag_curves, load_student
from scripts.run_mouth_alignment_pilot import build_sample
from scripts.run_projected_readout_folds import bootstrap_auroc, interval
from scripts.score_relative_sync import donors, scores_of
from src.data.preprocessing import Preprocessing
from src.engine.reporting import sha256_file, write_report
from src.engine.train import _runtime_provenance


def pair_validity(rows: list[dict], curves: np.ndarray, swapped: np.ndarray) -> tuple[list[dict], np.ndarray]:
    """Authentic clips as reals; the same clips with a donor's audio as fakes."""
    real = np.array([row["label"] == "real" for row in rows])
    kept = [row for row in rows if row["label"] == "real"]
    return ([{**row, "label": "real"} for row in kept] + [{**row, "label": "fake"} for row in kept],
            np.concatenate([curves[real], swapped[real]]))


def decide(summary: dict, difference: dict, rule: dict) -> dict:
    low, high = rule["swapped_control"]
    checks = {"no_loss_beyond_margin": difference["ci95"][0] >= rule["paired_difference_ci_lower_min"],
              **{name: low <= summary[f"projected_relative_{name}"]["mean"] <= high
                 for name in ("swapped_audio", "swapped_video")}}
    return {"checks": checks, "preparation_accepted": all(checks.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path, help="normalized clips")
    parser.add_argument("--scope", required=True)
    parser.add_argument("--source", required=True, type=Path, help="experiments folder with the fold models")
    parser.add_argument("--baseline", required=True, type=Path, help="experiments folder with the saved scores")
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--dependency-root", required=True)
    parser.add_argument("--config", default="config/campaign_v2_sync.yaml")
    parser.add_argument("--protocol", default="config/external_deepspeak_v1.yaml")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    protocol = yaml.safe_load(Path(args.protocol).read_text(encoding="utf-8"))
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    rule, score = protocol["rehearsal"], protocol["score"]
    scope = json.loads(Path(args.scope).read_text(encoding="utf-8"))
    output = Path("experiments/reports") / f"{protocol['protocol']}_rehearsal"
    if scope["stage"] != "rehearsal" or output.exists():
        parser.error("needs rehearsal clips and a fresh output folder")
    reports, checkpoints = (args.source / name / rule["source_protocol"] for name in ("reports", "checkpoints"))
    source = json.loads((reports / "summary.json").read_text(encoding="utf-8"))["config"]
    baseline = args.baseline / "reports" / rule["baseline_protocol"]
    device, max_lag = torch.device(args.device), score["max_lag_frames"]
    teacher, mfcc, weights = load_syncnet(args.reference_root, args.dependency_root, device)
    if sha256_file(weights) != source["teacher"]["weights_sha256"]:
        parser.error("SyncNet weights differ from the source run")
    contract, cache_root = Preprocessing.from_config(config), config["data"]["generator"]["cache_root"]
    output.mkdir(parents=True)
    runs, rows_by_fold, valid_runs, valid_rows, peaks, dropped = [], {}, [], {}, [], 0
    for fold in scope["folds"]:
        saved = {seed: json.loads((baseline / f"fold{fold}_seed{seed}.json").read_text(encoding="utf-8"))
                 for seed in source["optimization_seeds"]}
        students = {}
        for seed in saved:
            path = checkpoints / f"fold{fold}_seed{seed}.pt"
            registered = json.loads((reports / f"fold{fold}_seed{seed}.json").read_text(encoding="utf-8"))
            if sha256_file(path) != registered["checkpoint_sha256"]:
                raise ValueError(f"checkpoint differs from its report: {path}")
            students[seed] = load_student(path, source["model"], device)
        place = {row["relative_path"]: index for index, row in enumerate(saved[source["optimization_seeds"][0]]["rows"])}
        listed = [row for row in scope["rows"] if row["fold"] == fold]
        rows = [row for row in listed if row["relative_path"] in place]
        dropped += len(place) - len(rows)
        old = [place[row["relative_path"]] for row in rows]
        streams = [embed(build_sample(row, args.data_root.resolve(), cache_root, contract, source, teacher, mfcc, device),
                         students, device) for row in rows]
        donor = donors(rows, score["donor_seed"] + int(fold))
        reference = lag_curves([item["teacher"] for item in streams], donor, max_lag, device)
        rows_by_fold[fold] = rows
        real = np.array([row["label"] == "real" for row in rows])
        peaks += (reference["original"][real].argmin(1) - max_lag).tolist()
        for seed, item in saved.items():
            curves = {"teacher": reference, "projected": lag_curves(
                [pair[seed] for pair in streams], donor, max_lag, device, students[seed][0].teacher_projection)}
            scores = scores_of(curves, max_lag, score["reference_lags_from"])
            for name in ("projected_relative", "teacher_relative"):
                scores[f"saved_{name}"] = np.asarray(item["scores"][name])[old]
            runs.append({"fold": fold, "seed": seed, "scores": scores})
            pairs = {name: pair_validity(rows, scores[name], scores[f"{name}_swapped_audio"])
                     for name in ("teacher_relative", "projected_relative")}
            valid_rows[fold] = pairs["teacher_relative"][0]
            valid_runs.append({"fold": fold, "seed": seed, "scores": {name: value for name, (_, value) in pairs.items()}})
            write_report(output / f"fold{fold}_seed{seed}.json", {
                "fold": fold, "optimization_seed": seed, "rows": rows, "donor_index": donor,
                "scores": {name: list(map(float, value)) for name, value in scores.items()}})
        print(f"METRIC fold={fold} clips={len(rows)}", flush=True)
        del streams, students
    bootstrap = protocol["bootstrap"]

    def summarize(rows, runs):
        points, draws = bootstrap_auroc(rows, runs, bootstrap["repeats"], bootstrap["seed"], list(runs[0]["scores"]))
        return {name: {"mean": points[name], "ci95": interval(draws[name])} for name in points}, points, draws

    summary, points, draws = summarize(rows_by_fold, runs)
    difference = {name: {"mean": points[name] - points[f"saved_{name}"],
                         "ci95": interval(draws[name] - draws[f"saved_{name}"])}
                  for name in ("projected_relative", "teacher_relative")}
    validity = summarize(valid_rows, valid_runs)[0]
    decision = decide(summary, difference["projected_relative"], rule)
    limit = round(validity["teacher_relative"]["mean"] - protocol["validity"]["allowance"], 4)
    starts = np.array([row["window_start_s"] for rows in rows_by_fold.values() for row in rows])
    offsets = {str(lag): peaks.count(lag) for lag in sorted(set(peaks))}
    write_report(output / "summary.json", {
        "status": "development_rehearsal_not_confirmatory", "config": protocol, "auroc": summary,
        "paired_difference": difference, "authentic_pair_validity": validity, "external_validity_limit": limit,
        "authentic_syncnet_best_lag": offsets, "clips_missing_from_baseline_comparison": dropped,
        "windows_moved_share": float((starts > 0).mean()), "excluded": scope["excluded"],
        "runtime": _runtime_provenance(device), "decision": decision})
    for group, values in (("auroc", summary), ("difference", difference), ("validity", validity)):
        for name, value in values.items():
            print(f"RESULT {group} {name} {value['mean']:.4f} [{value['ci95'][0]:.4f}; {value['ci95'][1]:.4f}]")
    print(f"RESULT validity_limit {limit} best_lag {json.dumps(offsets)} moved {(starts > 0).mean():.3f} "
          f"missing {dropped} excluded {len(scope['excluded'])}")
    print("RESULT decision " + json.dumps(decision), flush=True)


if __name__ == "__main__":
    main()
