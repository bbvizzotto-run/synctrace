"""Evaluate executable visual-transfer pipelines on raw validation videos."""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.evaluate_pretrained_validation import validate_validation_identities
from scripts.train_local_alignment import subset_summary
from scripts.visual_transfer_inputs import prepare_inputs
from src.data.alignment_cache import load_entry, open_cache
from src.data.facemesh_backend import FaceMeshDetector
from src.engine.evaluate import load_test_manifest
from src.engine.reporting import sha256_file, write_report
from src.engine.train import _runtime_provenance
from src.engine.visual_transfer import ensure_control_bundles, load_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cache", default="experiments/cache/local_alignment_v1/index.json")
    parser.add_argument("--identity-checkpoint", default="experiments/checkpoints/synctrace_sivp_v1/best_seed42.pt")
    parser.add_argument("--student-checkpoint", default="experiments/checkpoints/local_alignment_pilot_v1/teacher_guided_seed42.pt")
    parser.add_argument("--reference-weights", default="experiments/workspaces/syncnet_reference/data/syncnet_v2.model")
    parser.add_argument("--control-bundles", default="experiments/checkpoints/visual_transfer_controls_v1")
    parser.add_argument("--adapted-bundle", action="append", default=[])
    parser.add_argument("--output", default="experiments/reports/visual_transfer_live_v1.json")
    parser.add_argument("--dependency-root", default="experiments/workspaces/syncnet_dependencies")
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("preserve existing live validation reports")
    root, index = open_cache(args.cache)
    rows = load_test_manifest(args.manifest, args.data_root)
    original = torch.load(args.identity_checkpoint, weights_only=True, map_location="cpu")
    validate_validation_identities(rows, original)
    if sha256_file(args.manifest) != index["protocol"]["validation_manifest_sha256"]:
        parser.error("validation manifest differs from the audited cache")
    entries = {entry["relative_path"]: entry for entry in index["entries"] if entry["split"] == "val"}
    if set(entries) != {row["relative_path"] for row in rows}:
        parser.error("raw validation paths differ from the cache")
    warm = torch.load(args.student_checkpoint, weights_only=True, map_location="cpu")
    if warm["cache_index_sha256"] != sha256_file(args.cache):
        parser.error("student was fitted on a different cache")
    paths = ensure_control_bundles(args.control_bundles, args.student_checkpoint, args.reference_weights)
    if args.build_only:
        print(json.dumps({name: str(path) for name, path in paths.items()}))
        return
    for path in args.adapted_bundle:
        name = Path(path).stem
        if name in paths:
            parser.error("duplicate model name")
        paths[name] = Path(path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, descriptions = {}, {}
    for name, path in paths.items():
        model, metadata = load_bundle(path, device)
        if metadata["cache_index_sha256"] != sha256_file(args.cache):
            parser.error("pipeline bundle has different training provenance")
        models[name] = model
        descriptions[name] = {"kind": metadata["kind"], "parameters": sum(p.numel() for p in model.parameters()),
                              "bundle_sha256": sha256_file(path)}
    sys.path.insert(0, str(Path(args.dependency_root).resolve()))
    from python_speech_features import mfcc

    detector = FaceMeshDetector()
    predictions = {name: [] for name in models}
    audit = {"rgb112_bit_exact": 0, "mfcc_bit_exact": 0, "reference_video_max_abs_error": 0.0,
             "reference_audio_max_abs_error": 0.0}
    for offset, row in enumerate(rows, 1):
        inputs, coefficients, _ = prepare_inputs(Path(args.data_root) / row["relative_path"], detector, mfcc)
        cached = load_entry(root, entries[row["relative_path"]], index["fingerprint"])
        audit["rgb112_bit_exact"] += int(torch.equal(inputs["rgb112"], cached["video"]))
        audit["mfcc_bit_exact"] += int(torch.equal(coefficients, cached["mfcc"]))
        with torch.no_grad():
            for name, model in models.items():
                video, audio = model.embeddings(inputs, coefficients)
                score = float((video[12:-12] - audio[12:-12]).norm(dim=-1).mean())
                predictions[name].append({**row, "score": score})
                if name == "reference":
                    for key, live, expected in (("video", video, cached["teacher_v"]), ("audio", audio, cached["teacher_a"])):
                        error = float((live.cpu() - F.normalize(expected, dim=-1)).abs().max())
                        audit[f"reference_{key}_max_abs_error"] = max(audit[f"reference_{key}_max_abs_error"], error)
        if offset % 25 == 0 or offset == len(rows):
            print(f"METRIC live_visual_validation={offset}/{len(rows)}", flush=True)
    report = {"status": "raw_video_development_validation_not_final_test", "test_clips_read": 0,
              "runtime": _runtime_provenance(device), "cache_index_sha256": sha256_file(args.cache),
              "manifest_sha256": sha256_file(args.manifest), "input_cache_audit": audit,
              "pretraining_identity_overlap": "not_audited", "score": "unit_l2_zero_lag_common_interior",
              "timing_status": "functional_validation_models_co_resident_not_a_performance_benchmark",
              "models": {name: {**descriptions[name], **subset_summary(predicted), "predictions": predicted}
                         for name, predicted in predictions.items()}}
    write_report(args.output, report)
    for name, result in report["models"].items():
        print(f"METRIC live_model={name} auroc={result['detection']['auroc']:.4f} params={result['parameters']}", flush=True)


if __name__ == "__main__":
    main()
