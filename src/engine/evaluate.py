"""Evaluation for licensed SyncTrace experiments.

The test manifest is deliberately explicit: it prevents assumptions about a
dataset archive layout and makes every real/fake label, speaker, and source
auditable. Pseudo-forgeries on held-out authentic identities supply severity
and localization ground truth; real benchmark clips supply detection metrics.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.cml.contrastive_misalignment_learner import ContrastiveMisalignmentLearner
from src.data.identity_audit import validate_external_identities
from src.data.preprocessing import Preprocessing, extract_inputs
from src.data.sync_clips import cache_key, load_exclusions
from src.encoder.factory import build_encoder
from src.engine.metrics import (
    METRICS_VERSION,
    auroc_from_scores,
    average_precision,
    eer_from_scores,
)
from src.engine.reporting import sha256_file, write_report
from src.engine.train import _runtime_provenance, _split_provenance, build_real_loaders
from src.sae.spatiotemporal_attribution import (
    AttributionDecoder,
    SpatiotemporalAttributionEngine,
    frame_iou,
    precision_at_k,
)


def _load_config(path: str) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def load_test_manifest(path: str, data_root: str) -> list[dict[str, str]]:
    """Load an auditable CSV with relative_path,label,speaker_id,source columns."""
    required = {"relative_path", "label", "speaker_id", "source"}
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"manifest requires columns: {', '.join(sorted(required))}")
    root = Path(data_root).resolve()
    seen_paths = set()
    for row in rows:
        if row["label"] not in {"real", "fake"}:
            raise ValueError("manifest labels must be 'real' or 'fake'")
        clip = (root / row["relative_path"]).resolve()
        if not clip.is_relative_to(root) or not clip.exists():
            raise FileNotFoundError(f"manifest clip is missing or outside root: {row['relative_path']}")
        if not row["speaker_id"].strip():
            raise ValueError("manifest speaker_id values cannot be empty")
        if clip in seen_paths:
            raise ValueError(f"duplicate manifest clip: {row['relative_path']}")
        seen_paths.add(clip)
        row["absolute_path"] = str(clip)
    return rows


def split_excluded(rows, config):
    """Separate clips the cache builder rejected; they are reported, not hidden."""
    generator = config["data"]["generator"]
    if generator.get("policy") is None:
        return rows, []
    reasons = {row["key"]: row["reason"] for row in load_exclusions(generator["cache_root"])}
    kept, excluded = [], []
    for row in rows:
        reason = reasons.get(cache_key(row["absolute_path"]))
        if reason is None:
            kept.append(row)
        else:
            excluded.append({"relative_path": row["relative_path"],
                             "label": row["label"], "reason": reason})
    return kept, excluded


def validate_manifest_split(
    rows: list[dict[str, str]], checkpoint_state: dict[str, Any],
) -> dict[str, Any]:
    """Reject benchmark rows involving identities seen in training/validation."""
    try:
        split_details = checkpoint_state["data_split"]["splits"]
        train_ids = set(split_details["train"]["identities"])
        val_ids = set(split_details["val"]["identities"])
        test_ids = set(split_details["test"]["identities"])
    except KeyError as exc:
        raise ValueError(
            "checkpoint lacks auditable identity-disjoint split provenance") from exc
    row_ids = set()
    for row in rows:
        encoded = row.get("identity_ids", "").strip()
        identities = {
            value.strip() for value in encoded.split(";") if value.strip()
        } | {row["speaker_id"].strip()}
        leaked = identities & (train_ids | val_ids)
        unknown = identities - test_ids
        if leaked or unknown:
            details = ", ".join(sorted(leaked | unknown))
            raise ValueError(
                f"manifest row is not restricted to held-out test identities: {details}")
        row_ids.update(identities)
    return {
        "expected_test_identities": len(test_ids),
        "represented_test_identities": len(row_ids),
        "identity_coverage": len(row_ids) / len(test_ids),
    }


def _build_model(config: dict[str, Any], checkpoint: str, device: torch.device):
    # Keep archival weights on CPU; moving them as well as the live model to
    # CUDA would double-count checkpoint tensors in the memory measurement.
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    required = {
        "reference_embedding", "decision_threshold", "score_type", "config"}
    missing = required.difference(state)
    if missing:
        raise ValueError(f"checkpoint missing keys: {', '.join(sorted(missing))}")
    checkpoint_config = state["config"]
    if config.get("model") != checkpoint_config.get("model") or config.get(
            "contrastive") != checkpoint_config.get("contrastive"):
        raise ValueError(
            "evaluation model/contrastive config differs from the checkpoint")
    preprocessing_keys = (
        "sample_rate", "max_duration_s", "mel_frames", "max_frames",
        "fps", "crop", "context_margin_s")
    if any(config["data"].get(key) != checkpoint_config["data"].get(key)
           for key in preprocessing_keys):
        raise ValueError(
            "evaluation preprocessing config differs from the checkpoint")
    model_config = checkpoint_config["model"]
    projection_dim = model_config.get("projection_dim", 128)
    encoder = build_encoder(model_config)
    model = ContrastiveMisalignmentLearner(
        encoder, embed_dim=model_config["embed_dim"], projection_dim=projection_dim,
        base_margin=checkpoint_config["contrastive"]["base_margin"],
        max_margin=checkpoint_config["contrastive"]["max_margin"],
        severity_weight=checkpoint_config["contrastive"]["severity_weight"],
        manifold_weight=checkpoint_config["contrastive"].get("manifold_weight", 1.0),
        compactness_weight=checkpoint_config["contrastive"].get(
            "compactness_weight", 0.1),
        view_encoding=checkpoint_config["contrastive"].get("view_encoding", "separate"))
    decoder = AttributionDecoder(
        projection_dim, num_frames=model_config.get("num_frames", 16))
    model.load_state_dict(state["model"])
    decoder.load_state_dict(state["attribution"])
    if state["score_type"] != "authentic_centroid_l2_v2":
        raise ValueError(f"unsupported checkpoint score type: {state['score_type']}")
    return (
        model.to(device).eval(), decoder.to(device).eval(), state,
        checkpoint_config)


def _clip_tensors(path: str, config: dict[str, Any], device: torch.device):
    mel, video = extract_inputs(
        path, Preprocessing.from_config(config),
        cache_root=config["data"]["generator"].get("cache_root"))
    return mel.unsqueeze(0).to(device), video.unsqueeze(0).to(device)


def _pseudo_metrics(model, decoder, loader, device: torch.device,
                    attribution_enabled: bool = True) -> dict[str, float]:
    severity_predictions, severity_targets = [], []
    temporal_iou, temporal_patk, region_hits = [], [], []
    attribution_intersection = 0
    attribution_union = 0
    attribution_positive_scores = []
    attribution_negative_scores = []
    with torch.no_grad():
        for batch in loader:
            output = model(
                batch["anchor_a"].to(device), batch["anchor_v"].to(device),
                batch["pos_a"].to(device), batch["pos_v"].to(device),
                batch["neg_a"].to(device), batch["neg_v"].to(device), batch["severity"].to(device),
            )
            severity_predictions.extend(output["severity_pred"].cpu().tolist())
            severity_targets.extend(batch["severity"].tolist())
            if not attribution_enabled:
                continue
            logits, _ = decoder(output["anomaly_direction"])
            probabilities = logits.sigmoid().cpu()
            attribution_gt = batch["attribution_gt"].bool()
            predicted = probabilities >= 0.5
            attribution_intersection += int((predicted & attribution_gt).sum())
            attribution_union += int((predicted | attribution_gt).sum())
            attribution_positive_scores.append(probabilities[attribution_gt])
            attribution_negative_scores.append(probabilities[~attribution_gt])
            visual_scores = probabilities[..., :3].amax(dim=-1)
            visual_targets = attribution_gt[..., :3].any(dim=-1)
            for index, (score, target) in enumerate(zip(
                    visual_scores, visual_targets)):
                if not bool(batch["visual_applied"][index]) or not target.any():
                    continue
                k = min(4, score.numel())
                predicted_frames = score.argsort(descending=True)[:k]
                expected = target.flatten().nonzero().squeeze(-1)
                temporal_iou.append(frame_iou(predicted_frames, expected))
                temporal_patk.append(precision_at_k(score, target, k=k))
                expected_region = int(
                    attribution_gt[index, :, :3].sum(dim=0).argmax())
                predicted_region = int(
                    probabilities[index, :, :3].sum(dim=0).argmax())
                region_hits.append(float(expected_region == predicted_region))
    severity_predictions = np.asarray(severity_predictions)
    severity_targets = np.asarray(severity_targets)
    correlation = float("nan")
    if severity_predictions.std() > 0 and severity_targets.std() > 0:
        correlation = float(np.corrcoef(
            severity_predictions, severity_targets)[0, 1])
    attribution_ap = float("nan")
    if attribution_positive_scores and attribution_negative_scores:
        attribution_ap = average_precision(
            attribution_positive_scores, attribution_negative_scores)
    def safe_mean(values: list[float]) -> float:
        return float(np.mean(values)) if values else float("nan")
    return {
        "severity_mae": float(np.mean(np.abs(
            severity_predictions - severity_targets))),
        "severity_pearson_r": correlation,
        "attribution_micro_iou_at_0_5": (
            attribution_intersection / attribution_union
            if attribution_union else float("nan")),
        "attribution_average_precision": attribution_ap,
        "visual_temporal_top4_iou": safe_mean(temporal_iou),
        "visual_temporal_precision_at_4": safe_mean(temporal_patk),
        "visual_region_accuracy": safe_mean(region_hits),
        "n_visual_localization": len(temporal_iou),
        "decoder_reference": "batch_authentic_centroid_v2",
        "audio_target_scope": "whole_clip_modality_not_frequency_localization",
        "attribution_status": (
            "evaluated" if attribution_enabled else "disabled_by_ablation"),
    }


def _gradcam_metrics(model, decoder, loader, reference, device):
    """Evaluate the maps actually displayed by the PyTorch demo, separately."""
    engine = SpatiotemporalAttributionEngine(decoder)
    spatial_ious, temporal_ious, precision, temporal_auroc = [], [], [], []
    try:
        for batch in loader:
            for index, applied in enumerate(batch["visual_applied"]):
                if not bool(applied):
                    continue
                result = engine.attribution_map(
                    model, batch["neg_a"][index:index + 1].to(device),
                    batch["neg_v"][index:index + 1].to(device), reference,
                    temporal_gt=batch["visual_temporal_gt"][index],
                    spatial_gt=batch["visual_gt"][index])
                metrics = result["metrics"]
                spatial_ious.append(metrics.miou_spatial)
                temporal_ious.append(metrics.miou_temporal)
                precision.append(metrics.precision_at_k)
                temporal_auroc.append(metrics.auroc)
    finally:
        for handle in engine._hook_handles:
            handle.remove()
        engine._activation.clear()
    def mean(values):
        finite = [value for value in values if np.isfinite(value)]
        return float(np.mean(finite)) if finite else None
    return {
        "reference": "checkpoint_training_authentic_centroid",
        "status": "evaluated" if spatial_ious else "no_visual_targets",
        "n_visual_localization": len(spatial_ious),
        "n_temporal_auroc": int(sum(np.isfinite(value) for value in temporal_auroc)),
        "spatial_miou_at_0_5": mean(spatial_ious),
        "temporal_top4_iou": mean(temporal_ious),
        "temporal_precision_at_4": mean(precision),
        "temporal_auroc": mean(temporal_auroc),
        "spectral_localization": "not_validated_no_band_specific_ground_truth",
    }


def _efficiency(model, config: dict[str, Any], device: torch.device) -> dict[str, Any]:
    audio = torch.randn(1, 80, config["data"].get("mel_frames", 320), device=device)
    video = torch.randn(1, config["model"]["num_frames"], 3, config["model"]["frame_size"], config["model"]["frame_size"], device=device)
    with torch.no_grad():
        for _ in range(10):
            model.encode(audio, video)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        timings = []
        for _ in range(30):
            start = time.perf_counter()
            model.encode(audio, video)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append((time.perf_counter() - start) * 1000)
    # PyTorch's profiler counts supported convolution/matmul operations only.
    # Keep that limitation explicit instead of presenting a constant as FLOPs.
    with torch.no_grad(), torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True) as profile:
        model.encode(audio, video)
    flops = sum(event.flops for event in profile.key_averages())
    return {
        "params_m": sum(parameter.numel() for parameter in model.parameters()) / 1e6,
        "flops_g": flops / 1e9,
        "flops_scope": "profiler_supported_conv_matmul_only_not_total_model_flops",
        "flops_convention": "multiply_add_counts_as_two",
        "parameter_scope": "encoder_projector_severity_head_excludes_attribution",
        "latency_scope": "encode_only_excludes_preprocessing_severity_and_attribution",
        "batch_size": 1,
        "memory_status": "cuda_allocated_peak" if device.type == "cuda" else "not_measured_cpu",
        "latency_ms_median": float(np.median(timings)),
        "latency_ms_p95": float(np.percentile(timings, 95)),
        "peak_memory_mb": float(torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/campaign.yaml")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--evaluation-mode", choices=("in_domain", "cross_dataset"), default="in_domain")
    parser.add_argument("--target-dataset")
    parser.add_argument("--identity-audit", help="curated canonical-person mapping for external evaluation")
    parser.add_argument("--output", default="experiments/reports/evaluation.json")
    args = parser.parse_args()
    config = _load_config(args.config)
    device = torch.device(args.device)
    runtime = _runtime_provenance(device)
    model, decoder, checkpoint_state, config = _build_model(
        config, args.checkpoint, device)
    if args.seed != checkpoint_state.get("seed"):
        raise ValueError(
            f"--seed {args.seed} does not match checkpoint seed "
            f"{checkpoint_state.get('seed')}")
    reference = checkpoint_state["reference_embedding"].to(device).reshape(1, -1)
    real_scores, fake_scores, predictions = [], [], []
    rows = load_test_manifest(args.test_manifest, args.data_root)
    if args.evaluation_mode == "cross_dataset":
        if not args.target_dataset or not args.identity_audit:
            parser.error("cross_dataset requires --target-dataset and --identity-audit")
        identity_coverage = validate_external_identities(
            rows, checkpoint_state, args.target_dataset, args.identity_audit)
        loaders = None
    else:
        if args.target_dataset or args.identity_audit:
            parser.error("external dataset arguments require --evaluation-mode cross_dataset")
        loaders = build_real_loaders(config, args.data_root, args.seed)
        rebuilt = _split_provenance(loaders, args.seed, tuple(
            checkpoint_state["data_split"]["ratios"][key] for key in ("train", "val", "test")))
        if rebuilt != checkpoint_state["data_split"]:
            raise ValueError("dataset identity splits or clip manifests changed since training")
        identity_coverage = validate_manifest_split(rows, checkpoint_state)
    rows, excluded = split_excluded(rows, config)
    threshold = float(checkpoint_state["decision_threshold"])
    with torch.no_grad():
        for index, row in enumerate(rows):
            audio, video = _clip_tensors(row["absolute_path"], config, device)
            embedding = model.encode(audio, video)
            score = torch.pairwise_distance(
                embedding, reference.expand_as(embedding)).cpu()
            (real_scores if row["label"] == "real" else fake_scores).append(score)
            score_value = float(score.item())
            if (index + 1) % 25 == 0:
                print(f"METRIC evaluated={index + 1}/{len(rows)}", flush=True)
            predictions.append({
                key: row[key] for key in (
                    "relative_path", "label", "speaker_id", "identity_ids",
                    "source", "race", "gender", "method", "type",
                    "method_candidates", "metadata_rows", "metadata_ambiguous")
                if key in row
            } | {
                "score": score_value,
                "predicted_label": "fake" if score_value >= threshold else "real",
            })
    if not real_scores or not fake_scores:
        raise ValueError("test manifest must contain at least one real and one fake clip")
    real_tensor = torch.cat(real_scores)
    fake_tensor = torch.cat(fake_scores)
    specificity = float((real_tensor < threshold).float().mean())
    sensitivity = float((fake_tensor >= threshold).float().mean())
    manifest_sha256 = sha256_file(args.test_manifest)
    report = {
        "schema_version": 2,
        "metrics_version": METRICS_VERSION,
        "evaluation_target_version": "pixel_visual_gt_v1",
        "status": "licensed_dataset_result",
        "evaluation_mode": args.evaluation_mode,
        "campaign_name": config.get("campaign_name", "synctrace"),
        "backbone": config["model"].get("backbone", "synctrace"),
        "preprocessing": Preprocessing.from_config(config).to_dict(),
        "runtime": runtime,
        "training_runtime": checkpoint_state.get("runtime"),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "dataset": args.target_dataset or config["data"]["benchmark"], "seed": args.seed,
        "training_dataset": config["data"]["benchmark"],
        "methodology_version": checkpoint_state.get("methodology_version"),
        "config_sha256": checkpoint_state.get("config_sha256"),
        "score_type": checkpoint_state["score_type"],
        "manifest": str(Path(args.test_manifest).resolve()),
        "manifest_sha256": manifest_sha256,
        "test_split": identity_coverage,
        "detection": {
            "auroc": auroc_from_scores(fake_scores, real_scores),
            "eer": eer_from_scores(fake_scores, real_scores),
            "average_precision": average_precision(fake_scores, real_scores),
            "n_real": len(real_scores), "n_fake": len(fake_scores),
            "decision_threshold": threshold,
            "sensitivity_at_validation_threshold": sensitivity,
            "specificity_at_validation_threshold": specificity,
            "balanced_accuracy_at_validation_threshold": (
                sensitivity + specificity) / 2,
        },
        "validation_calibration": checkpoint_state.get("calibration"),
        "pseudo_forgery": _pseudo_metrics(
            model, decoder, loaders["test"], device,
            attribution_enabled=config["contrastive"].get(
                "attribution_weight", 0.0) > 0.0) if loaders is not None else {
                    "attribution_status": "not_evaluated_external_without_pseudo_ground_truth"},
        "gradcam": _gradcam_metrics(
            model, decoder, loaders["test"], reference.squeeze(0), device) if loaders is not None else {
                "status": "not_evaluated_external_without_localization_ground_truth"},
        "efficiency": _efficiency(model, config, device),
        "predictions": predictions,
        "excluded": excluded,
    }
    write_report(args.output, report)
    print(f"METRIC mode=licensed_dataset auroc={report['detection']['auroc']:.4f}")
    print(f"METRIC report={args.output}")


if __name__ == "__main__":
    main()
