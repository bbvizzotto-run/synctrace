"""Evaluate the frozen historical SyncTrace score on development validation."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.evaluate_pretrained_validation import (
    detection,
    validate_validation_identities,
)
from src.data.preprocessing import Preprocessing, extract_inputs
from src.engine.evaluate import _build_model, load_test_manifest
from src.engine.reporting import sha256_file, write_report
from src.engine.train import _runtime_provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", default="experiments/checkpoints/synctrace_sivp_v1/best_seed42.pt")
    parser.add_argument("--output", default="experiments/reports/recovery_synctrace_real_validation_seed42.json")
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("preserve existing validation diagnostics")
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    rows = load_test_manifest(args.manifest, args.data_root)
    validate_validation_identities(rows, checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = checkpoint["config"]
    model, decoder, _, _ = _build_model(config, args.checkpoint, device)
    del decoder
    reference = checkpoint["reference_embedding"].reshape(1, -1).to(device)
    contract = Preprocessing.from_config(config)
    predictions = []
    with torch.no_grad():
        for index, row in enumerate(rows, 1):
            audio, video = extract_inputs(
                Path(args.data_root) / row["relative_path"], contract,
                cache_root=config["data"]["generator"].get("cache_root"))
            embedding = model.encode(audio.unsqueeze(0).to(device), video.unsqueeze(0).to(device))
            predictions.append({**row, "score": float(F.pairwise_distance(embedding, reference))})
            if index % 50 == 0 or index == len(rows):
                print(f"METRIC validation_synctrace={index}/{len(rows)}", flush=True)
    real = [row for row in predictions if row["label"] == "real"]
    subgroups = {kind: detection(real + [row for row in predictions if row["type"] == kind])
                 for kind in sorted({row["type"] for row in predictions if row["label"] == "fake"})}
    write_report(args.output, {
        "status": "exploratory_validation_deepfake_result_not_final_test", "test_clips_read": 0,
        "runtime": _runtime_provenance(device), "manifest_sha256": sha256_file(args.manifest),
        "split_checkpoint_sha256": sha256_file(args.checkpoint), "preprocessing": contract.to_dict(),
        "score": "frozen_historical_authentic_centroid_l2_no_fit_no_inversion",
        "selection_scope": "development_validation_only_not_confirmatory",
        "detection": detection(predictions), "subgroups": subgroups,
        "predictions": predictions, "excluded": []})
    print(f"METRIC validation_detection={detection(predictions)}", flush=True)
    print(f"METRIC validation_report={args.output}", flush=True)


if __name__ == "__main__":
    main()
