"""Single reading of an external dataset with the confirmed models.

First a gate: on authentic clips of a few identities that never enter the test,
SyncNet must tell the right audio from a swapped one. If it cannot, the run
stops before any fake is scored. No score is printed until all are on disk.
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
from scripts.rehearse_external import pair_validity
from scripts.run_confirmation import verify_models
from scripts.run_mouth_alignment_pilot import build_sample
from scripts.run_projected_readout_folds import bootstrap_auroc, interval
from scripts.score_relative_sync import donors, scores_of
from src.data.preprocessing import Preprocessing
from src.engine.reporting import sha256_file, write_report
from src.engine.train import _runtime_provenance

NAMES = ("projected_relative", "teacher_relative")


def split_pilot(rows: list[dict], count: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Authentic clips of a few identities for the gate; those people leave the test."""
    people = sorted({row["speaker_id"] for row in rows if row["label"] == "real"})
    chosen = set(np.random.default_rng(seed).choice(people, count, replace=False).tolist())
    return ([row for row in rows if row["label"] == "real" and row["speaker_id"] in chosen],
            [row for row in rows if not chosen & set(row["identity_ids"].split(";"))])


def decide(auroc: dict, difference: dict, rule: dict) -> dict:
    """The approved criteria, applied to the primary comparison."""
    low, high = rule["swapped_control"]
    checks = {"primary": auroc["projected_relative"]["ci95"][0] >= rule["primary_ci_lower_min"],
              **{name: low <= auroc[f"projected_relative_{name}"]["mean"] <= high
                 for name in ("swapped_audio", "swapped_video")}}
    passed = all(checks.values())
    return {"checks": checks, "generalizes": passed, "secondary_noninferior_to_teacher":
            difference["ci95"][0] > -rule["secondary_noninferiority_margin"] if passed else None}


def summarize(rows: list[dict], runs: list[dict], keep: np.ndarray, bootstrap: dict) -> dict:
    """AUROC of the kept fakes against every authentic clip, and student minus teacher."""
    keep = np.flatnonzero(keep | np.array([row["label"] == "real" for row in rows]))
    names = list(runs[0]["scores"])
    points, draws = bootstrap_auroc({"test": [rows[i] for i in keep]},
                                    [{"fold": "test", "scores": {name: run["scores"][name][keep] for name in names}}
                                     for run in runs], bootstrap["repeats"], bootstrap["seed"], names)
    paired = draws["projected_relative"] - draws["teacher_relative"]
    return {"fakes": sum(rows[i]["label"] == "fake" for i in keep),
            "auroc": {name: {"mean": points[name], "ci95": interval(draws[name])} for name in names},
            "projected_minus_teacher": {"mean": points["projected_relative"] - points["teacher_relative"],
                                        "ci95": interval(paired)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path, help="normalized clips")
    parser.add_argument("--scope", required=True)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--dependency-root", required=True)
    parser.add_argument("--config", default="config/campaign_v2_sync.yaml")
    parser.add_argument("--method", default="config/confirmation_v1.yaml")
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    protocol, method, config = (yaml.safe_load(Path(path).read_text(encoding="utf-8"))
                                for path in (args.protocol, args.method, args.config))
    scope, score = json.loads(Path(args.scope).read_text(encoding="utf-8")), protocol["score"]
    output = Path("experiments/reports") / protocol["protocol"]
    if output.exists() or scope["stage"] != protocol["protocol"]:
        parser.error("needs the clips of this protocol, and allows a single reading")
    registry = json.loads(Path(protocol["models_registry"]).read_text(encoding="utf-8"))
    device, max_lag = torch.device(args.device), score["max_lag_frames"]
    students = {path.stem: load_student(path, method["model"], device)
                for path in verify_models(args.models, registry["sha256"], protocol["optimization_seeds"])}
    teacher, mfcc, weights = load_syncnet(args.reference_root, args.dependency_root, device)
    if sha256_file(weights) != method["teacher"]["weights_sha256"]:
        parser.error("SyncNet weights differ from the registered reference")
    contract, cache_root = Preprocessing.from_config(config), config["data"]["generator"]["cache_root"]

    def streams_of(rows):
        result = []
        for number, row in enumerate(rows, 1):
            result.append(embed(build_sample(row, args.data_root.resolve(), cache_root, contract, method, teacher,
                                             mfcc, device), students, device))
            if number % 500 == 0 or number == len(rows):
                print(f"METRIC embedded={number}/{len(rows)}", flush=True)
        return result

    pilot, rows = split_pilot(scope["rows"], protocol["validity"]["pilot_identities"], score["donor_seed"])
    streams, donor = streams_of(pilot), donors(pilot, score["donor_seed"])
    curves = {"teacher": lag_curves([item["teacher"] for item in streams], donor, max_lag, device)}
    scores = scores_of(curves, max_lag, score["reference_lags_from"])
    paired, values = pair_validity(pilot, scores["teacher_relative"], scores["teacher_relative_swapped_audio"])
    fake = np.array([row["label"] == "fake" for row in paired])
    points, draws = bootstrap_auroc({"pilot": paired}, [{"fold": "pilot", "scores": {"pair": values}}],
                                    protocol["bootstrap"]["repeats"], protocol["bootstrap"]["seed"], ["pair"])
    peaks = curves["teacher"]["original"].argmin(1) - max_lag
    gate = {"clips": int(fake.sum()), "auroc": points["pair"], "ci95": interval(draws["pair"]),
            "limit": protocol["validity"]["limit"], "median_best_lag": float(np.median(peaks)),
            "best_lag_within_one": float((np.abs(peaks) <= 1).mean()),
            "passed": points["pair"] >= protocol["validity"]["limit"]}
    output.mkdir(parents=True)
    write_report(output / "validity.json", {"gate": gate, "rows": pilot})
    print("RESULT validity " + json.dumps(gate), flush=True)
    if not gate["passed"]:
        print("RESULT decision " + json.dumps({"outcome": "not_started_invalid_processing"}))
        return

    streams, donor = streams_of(rows), donors(rows, score["donor_seed"])
    reference = lag_curves([item["teacher"] for item in streams], donor, max_lag, device)
    runs = []
    for name, (model, _, _) in students.items():
        curves = {"teacher": reference, "projected": lag_curves([item[name] for item in streams], donor, max_lag,
                                                                device, model.teacher_projection)}
        scores = scores_of(curves, max_lag, score["reference_lags_from"])
        runs.append({"model": name, "scores": scores})
        write_report(output / f"{name}.json", {"model": name, "rows": rows, "donor_index": donor, "scores": {
            key: list(map(float, value)) for key, value in scores.items()}})
    del streams
    column = {key: np.array([row.get(key) for row in rows]) for key in ("label", "group", "type")}
    fakes = column["label"] == "fake"
    primary = summarize(rows, runs, fakes & (column["group"] == protocol["primary_group"]), protocol["bootstrap"])
    result = {
        "coverage": {"real": int((~fakes).sum()), "identities": len({row["speaker_id"] for row in rows}),
                     "fake_by_type": {kind: int((column["type"][fakes] == kind).sum())
                                      for kind in sorted(set(column["type"][fakes]))}},
        "primary": primary,
        "by_group": {group: summarize(rows, runs, fakes & (column["group"] == group), protocol["bootstrap"])
                     for group in sorted(set(column["group"][fakes]))},
        "by_type": {kind: summarize(rows, runs, fakes & (column["type"] == kind), protocol["bootstrap"])
                    for kind in sorted(set(column["type"][fakes]))},
        "by_model": {run["model"]: summarize(rows, [run], fakes & (column["group"] == protocol["primary_group"]),
                                             protocol["bootstrap"])["auroc"]["projected_relative"] for run in runs},
        "decision": decide(primary["auroc"], primary["projected_minus_teacher"], protocol["decision"])}
    write_report(output / "summary.json", {
        "status": "external_single_reading", "config": protocol, "models": registry["sha256"], "validity": gate,
        "excluded": scope["excluded"], "provenance": scope.get("provenance"), "runtime": _runtime_provenance(device),
        **result})

    def show(label, value):
        print(f"RESULT {label} {value['mean']:.4f} [{value['ci95'][0]:.4f}; {value['ci95'][1]:.4f}]")

    for name, value in primary["auroc"].items():
        show(f"primary {name}", value)
    show("primary projected_minus_teacher", primary["projected_minus_teacher"])
    for name, value in result["by_model"].items():
        show(f"model {name}", value)
    for section in ("by_group", "by_type"):
        for kind, values in result[section].items():
            for name in (*NAMES, "teacher_absolute"):
                show(f"{section} {kind} n={values['fakes']} {name}", values["auroc"][name])
    print("RESULT coverage " + json.dumps(result["coverage"]) + f" excluded {len(scope['excluded'])}")
    print("RESULT decision " + json.dumps(result["decision"]), flush=True)


if __name__ == "__main__":
    main()
