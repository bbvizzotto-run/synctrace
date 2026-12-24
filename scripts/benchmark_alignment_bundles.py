"""Isolated neural and warm raw-video timings for executable alignment bundles."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from scripts.visual_transfer_inputs import prepare_inputs
from src.data.facemesh_backend import FaceMeshDetector
from src.engine.reporting import sha256_file, write_report
from src.engine.train import _runtime_provenance
from src.engine.visual_transfer import load_bundle


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", action="append", required=True, help="name=path")
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", default="experiments/reports/visual_transfer_benchmark_v1.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dependency-root", default="experiments/workspaces/syncnet_dependencies")
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("preserve existing timing reports")
    device = torch.device(args.device)
    if device.type == "cuda":
        active = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                check=True, text=True, capture_output=True)
        others = {int(line.strip()) for line in active.stdout.splitlines() if line.strip().isdigit()} - {os.getpid()}
        if others:
            parser.error(f"other GPU compute processes are active: {sorted(others)}")
    sys.path.insert(0, str(Path(args.dependency_root).resolve()))
    from python_speech_features import mfcc

    detector = FaceMeshDetector()
    inputs, coefficients, _ = prepare_inputs(Path(args.video), detector, mfcc)
    results = []
    for specification in args.bundle:
        name, path = specification.split("=", 1)
        model, metadata = load_bundle(path, device)
        key = model.visual.input_key
        resident_inputs = {key: inputs[key].to(device)}
        resident_mfcc = coefficients.to(device)
        for _ in range(10):
            model.score(resident_inputs, resident_mfcc)
        synchronize(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        neural = []
        for _ in range(30):
            started = time.perf_counter()
            model.score(resident_inputs, resident_mfcc)
            synchronize(device)
            neural.append(1000 * (time.perf_counter() - started))
        peak = float(torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else None
        del resident_inputs, resident_mfcc
        raw = []
        for _ in range(10):
            synchronize(device)
            started = time.perf_counter()
            current, current_mfcc, _ = prepare_inputs(Path(args.video), detector, mfcc)
            model.score(current, current_mfcc)
            synchronize(device)
            raw.append(1000 * (time.perf_counter() - started))
        result = {"name": name, "kind": metadata["kind"], "bundle_sha256": sha256_file(path),
                  "parameters": sum(p.numel() for p in model.parameters()),
                  "neural_ms_median": float(np.median(neural)), "neural_ms_p95": float(np.percentile(neural, 95)),
                  "warm_raw_video_ms_median": float(np.median(raw)), "warm_raw_video_ms_p95": float(np.percentile(raw, 95)),
                  "cuda_allocated_peak_neural_mb": peak}
        results.append(result)
        print(f"METRIC benchmark={name} neural_ms={result['neural_ms_median']:.3f} raw_ms={result['warm_raw_video_ms_median']:.3f}", flush=True)
        del model, current, current_mfcc
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_report(args.output, {
        "status": "single_clip_isolated_warm_pipeline_measurement_not_hardware_generalization",
        "runtime": _runtime_provenance(device), "source_video_sha256": sha256_file(args.video),
        "protocol": {"clip_duration_s": 3.2, "fps": 25, "neural_warmups": 10, "neural_repetitions": 30,
                     "raw_repetitions": 10, "model_and_detector_loaded_before_timing": True,
                     "neural_scope": "resident_preprocessed_inputs_embeddings_score_and_host_result",
                     "raw_scope": "decode_landmarks_both_crop_formats_mfcc_gpu_transfer_embeddings_and_score",
                     "memory_scope": "pytorch_cuda_allocations_only_excludes_mediapipe_and_driver",
                     "limitation": "one_authentic_validation_clip_no_cpu_timing_no_cold_start_claim"},
        "results": results})


if __name__ == "__main__":
    main()
