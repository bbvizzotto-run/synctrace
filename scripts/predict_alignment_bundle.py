"""Run a self-contained reference, hybrid or compact development bundle."""

import argparse
import sys
import time
from pathlib import Path

import torch

from scripts.visual_transfer_inputs import prepare_inputs
from src.data.facemesh_backend import FaceMeshDetector
from src.engine.reporting import sha256_file, write_report
from src.engine.visual_transfer import load_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dependency-root", default="experiments/workspaces/syncnet_dependencies")
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("preserve existing predictions")
    sys.path.insert(0, str(Path(args.dependency_root).resolve()))
    from python_speech_features import mfcc

    started = time.perf_counter()
    model, metadata = load_bundle(args.bundle, torch.device(args.device))
    inputs, coefficients, preprocessing = prepare_inputs(Path(args.video), FaceMeshDetector(), mfcc)
    result = model.score(inputs, coefficients)
    result.update({"kind": metadata["kind"], "parameters": sum(p.numel() for p in model.parameters()),
                   "bundle_sha256": sha256_file(args.bundle), "video_sha256": sha256_file(args.video),
                   "preprocessing": preprocessing, "elapsed_ms": 1000 * (time.perf_counter() - started),
                   "timing_scope": "cold_model_load_decode_landmarks_crop_mfcc_and_neural_score",
                   "pretraining_identity_overlap": "not_audited"})
    write_report(args.output, result)
    print(f"METRIC alignment_score={result['score']:.6f} kind={metadata['kind']}", flush=True)


if __name__ == "__main__":
    main()
