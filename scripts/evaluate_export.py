"""Compare PyTorch, FP32 ONNX and INT8 ONNX on the same held-out manifest."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml

from src.data.preprocessing import Preprocessing, extract_inputs
from src.engine.evaluate import (
    _build_model,
    load_test_manifest,
    validate_manifest_split,
)
from src.engine.metrics import (
    METRICS_VERSION,
    auroc_from_scores,
    average_precision,
    eer_from_scores,
)
from src.engine.reporting import sha256_file, write_report
from src.engine.train import _runtime_provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--int8", required=True)
    parser.add_argument("--max-auroc-drop", type=float, default=0.01)
    parser.add_argument("--max-disagreement", type=float, default=0.01)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not 0 <= args.max_auroc_drop <= 1 or not 0 <= args.max_disagreement <= 1:
        parser.error("quality tolerances must lie in [0,1]")
    runtime = _runtime_provenance(torch.device("cpu"))
    config = yaml.safe_load(Path(args.config).read_text())
    model, _, state, config = _build_model(config, args.checkpoint, torch.device("cpu"))
    contract = Preprocessing.from_config(config)
    rows = load_test_manifest(args.test_manifest, args.data_root)
    validate_manifest_split(rows, state)
    paths = {"fp32_onnx": Path(args.onnx), "int8_onnx": Path(args.int8)}
    sessions = {}
    checkpoint_hash = sha256_file(args.checkpoint)
    for name, path in paths.items():
        metadata = json.loads(path.with_suffix(".json").read_text())
        expected = {"checkpoint_sha256": checkpoint_hash,
                    "model_sha256": sha256_file(path),
                    "score_type": state["score_type"],
                    "decision_threshold": state["decision_threshold"],
                    "preprocessing": contract.to_dict(),
                    "quantized": name == "int8_onnx"}
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError(f"export metadata mismatch: {path}")
        if weights := metadata.get("external_weights"):
            filename = weights["filename"]
            if Path(filename).name != filename or sha256_file(path.parent / filename) != weights["sha256"]:
                raise ValueError("external ONNX weights mismatch")
        options = ort.SessionOptions()
        options.intra_op_num_threads = torch.get_num_threads()
        sessions[name] = ort.InferenceSession(str(path), sess_options=options,
                                             providers=["CPUExecutionProvider"])
    scores = {name: [] for name in ("pytorch", *sessions)}
    errors = {name: {"anomaly": [], "severity": [], "embedding": []} for name in sessions}
    reference = state["reference_embedding"].reshape(1, -1)
    predictions = []
    for index, row in enumerate(rows):
        audio, video = extract_inputs(row["absolute_path"], contract)
        audio, video = audio.unsqueeze(0), video.unsqueeze(0)
        with torch.no_grad():
            embedding = model.encode(audio, video)
            anomaly = torch.nn.functional.pairwise_distance(embedding, reference)
            severity = model.severity_head(embedding)
        expected = (anomaly.numpy(), severity.numpy(), embedding.numpy())
        scores["pytorch"].append(float(anomaly.item()))
        prediction = {"relative_path": row["relative_path"], "label": row["label"],
                      "pytorch_score": float(anomaly.item())}
        for name, session in sessions.items():
            actual = session.run(None, {"audio": audio.numpy(), "video": video.numpy()})
            for key, left, right in zip(errors[name], expected, actual):
                if not np.isfinite(right).all():
                    raise ValueError(f"non-finite {name} output for {row['relative_path']}")
                errors[name][key].append(float(np.abs(left - right).max()))
            scores[name].append(float(actual[0][0]))
            prediction[name + "_score"] = float(actual[0][0])
        predictions.append(prediction)
        if (index + 1) % 25 == 0:
            print(f"METRIC export_evaluated={index + 1}/{len(rows)}", flush=True)
    metrics = {}
    mask = np.array([row["label"] == "fake" for row in rows])
    threshold = float(state["decision_threshold"])
    for name, values in scores.items():
        tensor = torch.tensor(values, dtype=torch.float64)
        pos, neg = [tensor[mask]], [tensor[~mask]]
        metrics[name] = {
            "auroc": auroc_from_scores(pos, neg),
            "average_precision": average_precision(pos, neg), "eer": eer_from_scores(pos, neg)}
        if name != "pytorch":
            disagreement = float(np.mean((np.array(values) >= threshold) !=
                                         (np.array(scores["pytorch"]) >= threshold)))
            drop = metrics["pytorch"]["auroc"] - metrics[name]["auroc"]
            metrics[name].update({"decision_disagreement": disagreement, "auroc_drop": drop,
                                  "passed": disagreement <= args.max_disagreement and drop <= args.max_auroc_drop,
                                  "max_abs_errors": {key: max(value) for key, value in errors[name].items()}})
    report = {"status": "held_out_export_comparison", "metrics_version": METRICS_VERSION,
              "checkpoint_sha256": checkpoint_hash, "manifest_sha256": sha256_file(args.test_manifest),
              "runtime": runtime, "n_real": int((~mask).sum()), "n_fake": int(mask.sum()),
              "limits": {"max_auroc_drop": args.max_auroc_drop,
                         "max_decision_disagreement": args.max_disagreement},
              "quality_passed": all(metrics[name]["passed"] for name in sessions),
              "metrics": metrics, "predictions": predictions}
    write_report(args.output, report)
    print(f"METRIC export_quality_passed={report['quality_passed']}")
    if not report["quality_passed"]:
        parser.exit(1, "export quality limits exceeded; see report\n")


if __name__ == "__main__":
    main()
