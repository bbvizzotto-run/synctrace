"""Evaluate preregistered frozen bundles on the paired TIMIT diagnostic."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

from src.data.timit_manifest import verified_manifest
from src.engine.reporting import sha256_file, write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default="config/external_timit_diagnostic_v1.yaml")
    parser.add_argument("--root", default="data/raw/external_timit")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--dependency-root", default="experiments/workspaces/syncnet_dependencies")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-only", action="store_true",
                        help="verify the manifest and protocol without loading models or running inference")
    args = parser.parse_args()
    protocol_bytes = Path(args.protocol).read_bytes()
    protocol = yaml.safe_load(protocol_bytes)
    version = 2 if protocol["protocol"] == "external_timit_v2_local" else 1
    path = args.manifest or Path(f"experiments/manifests/external_timit_v{version}.json")
    try:
        manifest, provenance = verified_manifest(path, protocol, args.root)
    except ValueError as error:
        parser.error(str(error))
    provenance["protocol_sha256"] = hashlib.sha256(protocol_bytes).hexdigest()
    if args.verify_only:
        print(json.dumps(provenance, indent=2))
        return
    target = args.output or Path(f"experiments/reports/external_timit_v{version}.json")
    progress = target.with_suffix(".predictions.jsonl")
    if target.exists() or progress.exists():
        parser.error("preserve previous external predictions and reports")

    import torch

    from src.data.facemesh_backend import FaceMeshDetector
    from src.engine.external_timit import (
        MissingExternalFace,
        clustered_comparison,
        prepare_external_inputs,
    )
    from src.engine.train import _runtime_provenance
    from src.engine.visual_transfer import load_bundle

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runtime = _runtime_provenance(device)
    models = {}
    for name, record in protocol["models"].items():
        if sha256_file(record["bundle"]) != record["sha256"]:
            parser.error("frozen external model bundle changed")
        models[name], _ = load_bundle(record["bundle"], device)
    sys.path.insert(0, str(Path(args.dependency_root).resolve()))
    from python_speech_features import mfcc

    detector = FaceMeshDetector()
    rows, excluded = [], []
    target.parent.mkdir(parents=True, exist_ok=True)
    write_report(target.with_suffix(".started.json"), {"runtime": runtime,
                 **provenance, "status": "started_external_diagnostic"})
    with progress.open("x") as stream:
        for number, row in enumerate(manifest["rows"], 1):
            identity = {key: row[key] for key in ("id", "label", "quality", "subject", "utterance", "pair_cluster", "face_donor")}
            try:
                inputs, coefficients, metadata = prepare_external_inputs(args.root, row, detector, mfcc)
            except MissingExternalFace as error:
                excluded.append({**identity, "reason": str(error)})
                continue
            scores = {name: model.score(inputs, coefficients)["score"] for name, model in models.items()}
            predicted = {**identity, "scores": scores, "input_metadata": metadata}
            rows.append(predicted)
            stream.write(json.dumps(predicted, allow_nan=False) + "\n")
            stream.flush()
            if number % 25 == 0 or number == len(manifest["rows"]):
                print(f"METRIC external_timit={number}/{len(manifest['rows'])}", flush=True)
    # The common complete-triplet sensitivity prevents missing real faces from
    # silently leaving only their HQ/LQ counterparts in the paired comparison.
    complete = {(row["subject"], row["utterance"]) for row in rows
                if sum(other["subject"] == row["subject"] and other["utterance"] == row["utterance"] for other in rows) == 3}
    complete_rows = [row for row in rows if (row["subject"], row["utterance"]) in complete]
    report = {"runtime": runtime, "status": "external_diagnostic_identity_audit_pending", "confirmatory": False,
              "models": protocol["models"],
              **provenance, "pretraining_identity_audit": "pending",
              "cross_dataset_identity_audit": "pending", "model_selection_on_external": False,
              "score": protocol["score"], "media_confound": manifest["media_confound"],
              "summary": clustered_comparison(rows, list(models), protocol["bootstrap_repeats"], protocol["bootstrap_seed"]),
              "complete_triplet_sensitivity": clustered_comparison(complete_rows, list(models),
                                  protocol["bootstrap_repeats"], protocol["bootstrap_seed"]),
              "n_complete_triplets": len(complete), "excluded": excluded, "predictions": rows,
              "timing_status": "functional_comparison_models_co_resident_not_a_latency_benchmark"}
    write_report(target, report)
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
