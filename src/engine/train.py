"""SyncTrace training entry point for CI smoke runs and licensed datasets.

Without ``--data-root`` this module intentionally performs a synthetic smoke
run. With a root of an approved dataset it creates identity-disjoint splits,
trains on authentic clips plus on-the-fly pseudo-forgeries, and selects a
checkpoint using the configured validation detection objective. Smoke metrics
are never benchmark data.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.cml.contrastive_misalignment_learner import ContrastiveMisalignmentLearner
from src.data.dataloaders import AVLipSyncTIMITLoader, FakeAVCelebLoader
from src.data.dataset import SyncTraceDataset
from src.data.displacement import POLICY as DISPLACEMENT_POLICY
from src.data.displacement_dataset import DisplacementDataset
from src.data.preprocessing import Preprocessing
from src.data.pseudo_forgery_generator import PseudoForgeryGenerator
from src.data.splits import identity_disjoint_splits
from src.data.sync_clips import cache_key, cache_path, load_exclusions
from src.encoder.factory import build_encoder
from src.engine.metrics import auroc_from_scores, binary_curve
from src.sae.spatiotemporal_attribution import AttributionDecoder


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_config(path: str) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _uses_displacement(config: dict[str, Any]) -> bool:
    policy = config["data"]["generator"].get("policy")
    if policy not in {None, DISPLACEMENT_POLICY}:
        raise ValueError(f"unknown generator policy: {policy!r}")
    return policy is not None


def _make_dataset(config: dict[str, Any], clips, seed: int,
                  augment: bool) -> SyncTraceDataset | DisplacementDataset:
    data = config["data"]
    contract = Preprocessing.from_config(config)
    generator_config = data["generator"]
    if _uses_displacement(config):
        return DisplacementDataset(
            clips, contract, generator_config, seed=seed, augment=augment)
    generator = PseudoForgeryGenerator(
        backend=generator_config["backend"], seed=seed)
    return SyncTraceDataset(
        clips, generator, sample_rate=data["sample_rate"],
        frame_size=contract.frame_size,
        max_frames=data["max_frames"],
        max_duration_s=data.get("max_duration_s", 3.2),
        mel_frames=data.get("mel_frames", 320),
        cache_audio=config["training"].get("num_workers", 0) == 0,
        severity_values=tuple(generator_config["severities"]),
        regions=tuple(generator_config["regions"]),
        manipulate_frames_ratio=generator_config["manipulate_frames_ratio"],
        seed=seed,
        donor_strategy=generator_config.get(
            "donor_strategy", "self_temporal"),
        augment=augment,
    )


def build_real_loaders(config: dict[str, Any], root: str, seed: int) -> dict[str, DataLoader]:
    """Build train/validation/test loaders for an officially accessible root."""
    data = config["data"]
    benchmark = data["benchmark"]
    if benchmark == "fakeavceleb":
        clips = FakeAVCelebLoader(
            Path(root), sample_rate=data["sample_rate"],
            max_duration_s=data.get("max_duration_s", 3.2),
            max_clips=data.get("max_clips")).load()
    elif benchmark == "avlipsync-timit":
        clips = AVLipSyncTIMITLoader(
            Path(root), sample_rate=data["sample_rate"],
            max_duration_s=data.get("max_duration_s", 3.2),
            max_clips=data.get("max_clips")).load()
    else:
        raise ValueError(f"unknown benchmark: {benchmark}")
    split_config = config.get("splits", {})
    ratios = tuple(split_config.get(name, default) for name, default in (
        ("train", 0.70), ("val", 0.15), ("test", 0.15)))
    partitions = identity_disjoint_splits(clips, seed=seed, ratios=ratios)
    if _uses_displacement(config):
        # Split first, then drop clips recorded as unusable, so v2 keeps the
        # identity partitions of v1. The cache index lists every exclusion.
        cache_root = data["generator"]["cache_root"]
        excluded = {row["key"] for row in load_exclusions(cache_root)}
        partitions = {name: [clip for clip in members
                             if cache_key(clip.video_path) not in excluded]
                      for name, members in partitions.items()}
        missing = [clip.video_path for members in partitions.values() for clip in members
                   if not cache_path(cache_root, clip.video_path).is_file()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} authentic clips are not cached (first: {missing[0]}); "
                "run scripts/build_sync_cache.py")
    batch_size = config["training"]["batch_size"]
    workers = config["training"].get("num_workers", 0)
    loaders = {}
    for offset, (split, split_clips) in enumerate(partitions.items()):
        loader_seed = seed + offset
        loaders[split] = DataLoader(
            _make_dataset(
                config, split_clips, loader_seed, augment=split == "train"),
            batch_size=batch_size,
            shuffle=split == "train", num_workers=workers, pin_memory=True,
            generator=torch.Generator().manual_seed(loader_seed),
        )
    return loaders


def _split_provenance(loaders: dict[str, DataLoader], seed: int,
                      ratios: tuple[float, float, float]) -> dict[str, Any]:
    """Record identity membership and a root-independent clip manifest hash."""
    splits = {}
    for name, loader in loaders.items():
        clips = loader.dataset.clips
        identities = sorted({clip.speaker_id for clip in clips})
        manifest_rows = sorted(
            f"{clip.speaker_id}\t{clip.metadata.get('relative_path', clip.video_path.name)}"
            for clip in clips
        )
        digest = hashlib.sha256("\n".join(manifest_rows).encode()).hexdigest()
        splits[name] = {
            "n_clips": len(clips),
            "n_identities": len(identities),
            "identities": identities,
            "clip_manifest_sha256": digest,
        }
    identity_sets = {
        name: set(details["identities"]) for name, details in splits.items()}
    if any(identity_sets[left] & identity_sets[right] for left, right in (
        ("train", "val"), ("train", "test"), ("val", "test"))):
        raise RuntimeError("identity leakage detected while recording splits")
    return {
        "strategy": "identity_disjoint_v1",
        "seed": seed,
        "ratios": {name: ratio for name, ratio in zip(
            ("train", "val", "test"), ratios)},
        "splits": splits,
    }


def _dependency_versions() -> dict[str, str]:
    """Record installed versions; hosted images may ship another OpenCV wheel."""
    versions = {}
    for name in ("torch", "torchvision", "torchaudio", "numpy", "mediapipe",
                 "opencv-contrib-python", "opencv-python", "opencv-python-headless",
                 "onnxruntime"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _runtime_provenance(device: torch.device) -> dict[str, Any]:
    """Capture enough environment metadata to reproduce reported runs."""
    git_commit = "unavailable"
    git_dirty = None
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True,
            text=True).stdout.strip()
        git_dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], check=True,
            capture_output=True, text=True).stdout.strip())
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    runtime = {
        "python": sys.version.split()[0],
        "pytorch": str(torch.__version__),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "device": str(device),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "torch_threads": torch.get_num_threads(),
        "dependencies": _dependency_versions(),
    }
    source_paths = sorted({
        *Path("src").rglob("*.py"), *Path("scripts").glob("*.py"),
        *Path("config").glob("*.yaml"),
        Path("requirements.txt"), Path("requirements-dev.txt"),
    })
    source_manifest = {
        path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_paths if path.is_file()
    }
    runtime["source_manifest"] = source_manifest
    runtime["source_tree_sha256"] = hashlib.sha256(
        json.dumps(source_manifest, sort_keys=True).encode()).hexdigest()
    if device.type == "cuda":
        runtime["gpu"] = torch.cuda.get_device_name(device)
    return runtime


def _clip_task_gradients(model, attrib, max_norm):
    # A detached SAE loss must not rescale detection gradients through a
    # shared clipping norm. This also keeps no_sae a clean ablation.
    for module in (model, attrib):
        torch.nn.utils.clip_grad_norm_(module.parameters(), max_norm=max_norm,
                                      error_if_nonfinite=True)


def _batch_metrics(
    model: ContrastiveMisalignmentLearner,
    attrib: AttributionDecoder,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    attribution_weight: float,
    optimizer: torch.optim.Optimizer | None = None,
    scaler=None,
    mixed_precision: bool = False,
    gradient_clip_norm: float | None = None,
) -> dict[str, float]:
    tensor_batch = {key: value.to(device) for key, value in batch.items() if isinstance(value, torch.Tensor)}
    training = optimizer is not None
    amp_enabled = mixed_precision and device.type == "cuda"
    with torch.set_grad_enabled(training), torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=amp_enabled,
    ):
        output = model(
            tensor_batch["anchor_a"], tensor_batch["anchor_v"],
            tensor_batch["pos_a"], tensor_batch["pos_v"],
            tensor_batch["neg_a"], tensor_batch["neg_v"], tensor_batch["severity"],
        )
        # SAE is a post-hoc explainer: train the decoder without allowing its
        # auxiliary objective to reshape the primary detection manifold.
        _, attribution_loss = attrib(
            output["anomaly_direction"].detach(), tensor_batch["attribution_gt"]
        )
        loss = output["loss"] + attribution_weight * attribution_loss
        if not torch.isfinite(loss):
            components = {
                key: float(value.detach())
                for key, value in output.items()
                if (
                    key.startswith("loss_")
                    and isinstance(value, torch.Tensor)
                    and value.numel() == 1
                )
            }
            components["attribution_loss"] = float(attribution_loss.detach())
            raise FloatingPointError(
                f"non-finite objective detected: {components}"
            )
        if training:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if gradient_clip_norm is not None:
                    _clip_task_gradients(model, attrib, gradient_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if gradient_clip_norm is not None:
                    _clip_task_gradients(model, attrib, gradient_clip_norm)
                optimizer.step()
    modes = batch.get("manipulation_mode", [])
    batch_count = max(1, len(modes))
    fallback_count = sum("fallback" in mode for mode in modes)
    cross_identity_fallback_count = sum(
        "cross_identity_fallback" in mode for mode in modes)
    visual_requested_count = sum(
        mode.startswith(("visual", "joint")) for mode in modes)
    return {
        "_n_samples": float(batch_count),
        "loss": float(loss.detach()),
        "contrastive_loss": float(output["loss_contrastive"]),
        "paired_triplet_loss": float(output["loss_paired_triplet"]),
        "manifold_separation_loss": float(
            output["loss_manifold_separation"]),
        "authentic_compactness_loss": float(
            output["loss_authentic_compactness"]),
        "severity_loss": float(output["loss_severity"]),
        "severity_mae": float((output["severity_pred"] - tensor_batch["severity"]).abs().mean()),
        "authentic_severity_mae": float(
            output["authentic_severity_pred"].abs().mean()),
        "attribution_loss": float(attribution_loss.detach()),
        "fallback_rate": fallback_count / batch_count,
        "cross_identity_fallback_rate": (
            cross_identity_fallback_count / batch_count),
        "visual_requested_rate": visual_requested_count / batch_count,
        "visual_applied_rate": float(
            batch.get("visual_applied", torch.zeros(batch_count)).float().mean()),
        "severity_label_mae": float((
            tensor_batch.get("requested_severity", tensor_batch["severity"]) -
            tensor_batch["severity"]).abs().mean()),
        "ineffective_manipulation_rate": 1.0 - float(
            tensor_batch["manipulation_effective"].float().mean()),
    }


def _mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        raise ValueError("dataset split produced no batches")
    total = sum(row["_n_samples"] for row in rows)
    return {
        key: float(sum(
            row[key] * row["_n_samples"] for row in rows) / total)
        for key in rows[0]
        if key != "_n_samples"
    }


def _reference_embedding(model, loader: DataLoader, device: torch.device) -> torch.Tensor:
    """Compute the normalized centroid of authentic training embeddings."""
    embeddings = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            embeddings.append(model.encode(
                batch["anchor_a"].to(device), batch["anchor_v"].to(device)))
    if not embeddings:
        raise ValueError("cannot compute an authentic reference from an empty loader")
    return F.normalize(torch.cat(embeddings).mean(dim=0), dim=0)


def _calibrate_threshold(model, loader: DataLoader, reference: torch.Tensor,
                         device: torch.device) -> tuple[float, float, dict[str, float]]:
    """Calibrate distance to the authentic reference using validation only."""
    authentic, forged = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            z_real = model.encode(batch["anchor_a"].to(device), batch["anchor_v"].to(device))
            z_fake = model.encode(batch["neg_a"].to(device), batch["neg_v"].to(device))
            ref = reference.unsqueeze(0)
            authentic.append(F.pairwise_distance(
                z_real, ref.expand_as(z_real)).cpu())
            forged.append(F.pairwise_distance(
                z_fake, ref.expand_as(z_fake)).cpu())
    if not authentic or not forged:
        raise ValueError("validation data is required to calibrate the decision threshold")
    real_scores, fake_scores = torch.cat(authentic), torch.cat(forged)
    fpr, tpr, candidates = binary_curve([fake_scores], [real_scores])
    balanced = (1 - fpr + tpr) / 2
    best = int(balanced.argmax())
    best_threshold = float(candidates[best])
    best_balanced_accuracy = float(balanced[best])
    true_negative_rate = float((real_scores < best_threshold).float().mean())
    true_positive_rate = float((fake_scores >= best_threshold).float().mean())
    diagnostics = {
        "real_score_mean": float(real_scores.mean()),
        "real_score_std": float(real_scores.std(unbiased=False)),
        "pseudo_score_mean": float(fake_scores.mean()),
        "pseudo_score_std": float(fake_scores.std(unbiased=False)),
        "auroc": auroc_from_scores([fake_scores], [real_scores]),
        "true_negative_rate": true_negative_rate,
        "true_positive_rate": true_positive_rate,
    }
    return best_threshold, best_balanced_accuracy, diagnostics


def run_real_training(config: dict[str, Any], root: str, seed: int, device: torch.device) -> dict[str, Any]:
    """Train a single seed with real, licensed clips and validation checkpointing."""
    _seed_everything(seed)
    loaders = build_real_loaders(config, root, seed)
    split_config = config.get("splits", {})
    split_ratios = tuple(split_config.get(name, default) for name, default in (
        ("train", 0.70), ("val", 0.15), ("test", 0.15)))
    data_split = _split_provenance(loaders, seed, split_ratios)
    runtime = _runtime_provenance(device)
    config_sha256 = hashlib.sha256(json.dumps(
        config, sort_keys=True, default=str).encode()).hexdigest()
    model_config = config["model"]
    projection_dim = model_config.get("projection_dim", 128)
    encoder = build_encoder(model_config).to(device)
    model = ContrastiveMisalignmentLearner(
        encoder, embed_dim=model_config["embed_dim"], projection_dim=projection_dim,
        base_margin=config["contrastive"]["base_margin"],
        max_margin=config["contrastive"]["max_margin"],
        severity_weight=config["contrastive"]["severity_weight"],
        manifold_weight=config["contrastive"].get("manifold_weight", 1.0),
        compactness_weight=config["contrastive"].get(
            "compactness_weight", 0.1),
        view_encoding=config["contrastive"].get("view_encoding", "separate"),
    ).to(device)
    attrib = AttributionDecoder(
        projection_dim, num_frames=model_config.get("num_frames", 16)).to(device)
    train_config = config["training"]
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(attrib.parameters()), lr=train_config["lr"],
        weight_decay=train_config.get("weight_decay", 0.0),
    )
    checkpoint_dir = Path("experiments/checkpoints") / config.get("campaign_name", "synctrace")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_metric = train_config.get("checkpoint_metric", "val_contrastive_loss")
    if not checkpoint_metric.startswith("val_"):
        raise ValueError("training.checkpoint_metric must start with 'val_'")
    checkpoint_key = checkpoint_metric.removeprefix("val_")
    best_checkpoint_value = float("inf")
    history = []
    attribution_weight = config["contrastive"].get("attribution_weight", 0.0)
    mixed_precision = bool(train_config.get("mixed_precision", False))
    gradient_clip_norm = train_config.get("gradient_clip_norm", 1.0)
    if gradient_clip_norm is not None and gradient_clip_norm <= 0.0:
        raise ValueError("training.gradient_clip_norm must be positive or null")
    scaler = torch.amp.GradScaler(
        device.type, enabled=mixed_precision and device.type == "cuda")
    checkpoint_path = checkpoint_dir / f"best_seed{seed}.pt"
    for epoch in range(train_config["epochs"]):
        loaders["train"].dataset.set_epoch(epoch)
        loaders["val"].dataset.set_epoch(0)
        model.train()
        attrib.train()
        train_metrics = _mean_metrics([
            _batch_metrics(model, attrib, batch, device, attribution_weight, optimizer,
                           scaler=scaler, mixed_precision=mixed_precision,
                           gradient_clip_norm=gradient_clip_norm)
            for batch in loaders["train"]
        ])
        model.eval()
        attrib.eval()
        val_metrics = _mean_metrics([
            _batch_metrics(model, attrib, batch, device, attribution_weight,
                           mixed_precision=mixed_precision)
            for batch in loaders["val"]
        ])
        record = {"epoch": epoch + 1, "train": train_metrics, "val": val_metrics}
        history.append(record)
        if checkpoint_key not in val_metrics:
            available = ", ".join(sorted(f"val_{key}" for key in val_metrics))
            raise ValueError(
                f"unknown checkpoint metric {checkpoint_metric!r}; available: {available}"
            )
        selection_value = val_metrics[checkpoint_key]
        print(
            f"METRIC epoch={epoch + 1} train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_contrastive_loss={val_metrics['contrastive_loss']:.4f}"
        )
        if selection_value < best_checkpoint_value:
            best_checkpoint_value = selection_value
            torch.save({
                "seed": seed, "epoch": epoch + 1, "config": config,
                "config_sha256": config_sha256,
                "methodology_version": (
                    "synctrace_displacement_v2" if _uses_displacement(config)
                    else "synctrace_visual_gt_v3"),
                "data_split": data_split,
                "runtime": runtime,
                "model": model.state_dict(), "attribution": attrib.state_dict(),
                "validation": val_metrics,
                "checkpoint_metric": checkpoint_metric,
                "checkpoint_value": selection_value,
            }, checkpoint_path)

    best_state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    best_val = float(best_state["validation"]["loss"])
    model.load_state_dict(best_state["model"])
    attrib.load_state_dict(best_state["attribution"])
    loaders["train"].dataset.set_epoch(0)
    loaders["train"].dataset.set_augment(False)
    loaders["val"].dataset.set_epoch(0)
    reference = _reference_embedding(model, loaders["train"], device)
    threshold, balanced_accuracy, calibration_diagnostics = _calibrate_threshold(
        model, loaders["val"], reference, device)
    calibration = {
        "split": "validation",
        "score_type": "authentic_centroid_l2_v2",
        "metric": "balanced_accuracy",
        "value": balanced_accuracy,
        **calibration_diagnostics,
    }
    best_state.update({
        "reference_embedding": reference.detach().cpu(),
        "decision_threshold": threshold,
        "score_type": "authentic_centroid_l2_v2",
        "calibration": calibration,
    })
    torch.save(best_state, checkpoint_path)
    return {"seed": seed, "best_epoch": best_state["epoch"],
            "methodology_version": best_state["methodology_version"],
            "score_type": best_state["score_type"],
            "config_sha256": config_sha256,
            "resolved_config": config,
            "runtime": runtime, "data_split": data_split,
            "best_val_loss": best_val, "history": history,
            "decision_threshold": threshold,
            "calibration_balanced_accuracy": balanced_accuracy,
            "calibration_auroc": calibration_diagnostics["auroc"],
            "calibration_real_score_mean": calibration_diagnostics["real_score_mean"],
            "calibration_pseudo_score_mean": calibration_diagnostics["pseudo_score_mean"],
            "n_train": len(loaders["train"].dataset), "n_val": len(loaders["val"].dataset),
            "n_test": len(loaders["test"].dataset)}


def run_smoke(args: argparse.Namespace, config: dict[str, Any], device: torch.device) -> None:
    """Small synthetic execution for CI; its output is explicitly non-benchmark."""
    model_config = config["model"]
    contrastive = config["contrastive"]
    embed_dim = model_config["embed_dim"]
    projection_dim = model_config.get("projection_dim", 128)
    encoder = build_encoder(model_config)
    model = ContrastiveMisalignmentLearner(
        encoder, embed_dim=embed_dim, projection_dim=projection_dim,
        base_margin=contrastive.get("base_margin", 0.3),
        max_margin=contrastive.get("max_margin", 1.2),
        severity_weight=contrastive.get("severity_weight", 0.5),
        manifold_weight=contrastive.get("manifold_weight", 1.0),
        compactness_weight=contrastive.get("compactness_weight", 0.1),
    ).to(device)
    attrib = AttributionDecoder(projection_dim).to(device)
    optimizer = torch.optim.Adam(list(model.parameters()) + list(attrib.parameters()), lr=1e-3)
    for epoch in range(args.epochs):
        losses = []
        for _ in range(4):
            audio = torch.randn(2, 80, 320, device=device)
            video = torch.randn(2, 16, 3, 112, 112, device=device)
            severity = torch.tensor([0.3, 0.7], device=device)
            output = model(audio, video, audio, video, audio, video, severity)
            _, attribution_loss = attrib(
                output["anomaly_direction"].detach(),
                torch.zeros(2, 16, 7, device=device),
            )
            loss = output["loss"] + 0.25 * attribution_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        average = float(np.mean(losses))
        print(f"METRIC mode=smoke epoch={epoch} mean_loss={average:.4f}")
    Path("experiments").mkdir(exist_ok=True)
    margin = contrastive.get("base_margin", 0.3)
    (Path("experiments") / f"smoke_embed{embed_dim}_margin{margin}.yaml").write_text(
        yaml.dump({"mode": "synthetic_smoke_not_benchmark", "epochs": args.epochs,
                   "embed_dim": embed_dim, "base_margin": margin,
                   "mean_loss": average}),
        encoding="utf-8",
    )
    print(f"METRIC mode=smoke final_loss={average:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/train.yaml")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device")
    parser.add_argument("--embed-dim", "--embed_dim", dest="embed_dim", type=int)
    parser.add_argument("--margin", type=float)
    parser.add_argument("--ablation", choices=("full", "fixed_severity", "no_mamba",
                                                "dense_attention", "no_sae"), default="full")
    parser.add_argument("--benchmark", choices=("fakeavceleb", "avlipsync-timit"))
    parser.add_argument("--max-clips", type=int,
                        help="deterministic dataset subset for pilot runs only")
    parser.add_argument("--data-root", help="officially authorized benchmark root; activates real training")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = _load_config(args.config)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.embed_dim is not None:
        config["model"]["embed_dim"] = args.embed_dim
    if args.margin is not None:
        config["contrastive"]["base_margin"] = args.margin
    if args.benchmark is not None:
        config["data"]["benchmark"] = args.benchmark
    if args.max_clips is not None:
        if args.max_clips < 12:
            parser.error(
                "--max-clips must be at least 12 so every split can contain "
                "multiple identities")
        config["data"]["max_clips"] = args.max_clips
        config["campaign_name"] = (
            f"{config.get('campaign_name', 'synctrace')}_pilot{args.max_clips}")
    if args.ablation == "fixed_severity":
        config["data"]["generator"]["severities"] = [0.6]
    elif args.ablation == "no_mamba":
        config["model"]["num_mamba_blocks"] = 0
    elif args.ablation == "dense_attention":
        config["model"]["keep_ratio"] = 1.0
    elif args.ablation == "no_sae":
        config["contrastive"]["attribution_weight"] = 0.0
    if args.ablation != "full":
        config["campaign_name"] = (
            f"{config.get('campaign_name', 'synctrace')}_{args.ablation}")
    requested_device = args.device or config["training"].get("device", "cpu")
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available; pass --device cpu for a smoke run")
    device = torch.device(requested_device)
    args.epochs = config["training"]["epochs"]
    if args.data_root:
        config["training"]["device"] = requested_device
        run = run_real_training(config, args.data_root, args.seed, device)
        report = Path("experiments") / (
            f"training_{config.get('campaign_name', 'synctrace')}_"
            f"{config['data']['benchmark']}_seed{args.seed}.yaml")
        report.parent.mkdir(exist_ok=True)
        report.write_text(yaml.dump(run, sort_keys=False), encoding="utf-8")
        print(f"METRIC mode=licensed_dataset best_val_loss={run['best_val_loss']:.4f}")
    else:
        run_smoke(args, config, device)


if __name__ == "__main__":
    main()
