"""SyncTrace training entry point for CI smoke runs and licensed datasets.

Without ``--data-root`` this module intentionally performs a synthetic smoke
run. With a root of an approved dataset it creates identity-disjoint splits,
trains on authentic clips plus on-the-fly pseudo-forgeries, and selects a
checkpoint using validation loss only. Smoke metrics are never benchmark data.
"""

from __future__ import annotations

import argparse
import random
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
from src.data.pseudo_forgery_generator import PseudoForgeryGenerator
from src.data.splits import identity_disjoint_splits
from src.encoder.sync_encoder import SyncEncoder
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


def _make_dataset(config: dict[str, Any], clips, seed: int) -> SyncTraceDataset:
    data = config["data"]
    generator_config = data["generator"]
    generator = PseudoForgeryGenerator(
        backend=generator_config["backend"], seed=seed)
    return SyncTraceDataset(
        clips, generator, sample_rate=data["sample_rate"],
        max_frames=data["max_frames"],
        max_duration_s=data.get("max_duration_s", 3.2),
        mel_frames=data.get("mel_frames", 320),
        cache_audio=config["training"].get("num_workers", 0) == 0,
        severity_values=tuple(generator_config["severities"]),
        regions=tuple(generator_config["regions"]),
        manipulate_frames_ratio=generator_config["manipulate_frames_ratio"],
        seed=seed,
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
    batch_size = config["training"]["batch_size"]
    workers = config["training"].get("num_workers", 0)
    return {
        split: DataLoader(
            _make_dataset(config, split_clips, seed + offset), batch_size=batch_size,
            shuffle=split == "train", num_workers=workers, pin_memory=True,
            persistent_workers=workers > 0,
        )
        for offset, (split, split_clips) in enumerate(partitions.items())
    }


def _batch_metrics(
    model: ContrastiveMisalignmentLearner,
    attrib: AttributionDecoder,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    attribution_weight: float,
    optimizer: torch.optim.Optimizer | None = None,
    scaler=None,
    mixed_precision: bool = False,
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
        _, attribution_loss = attrib(output["anomaly_direction"], tensor_batch["attribution_gt"])
        loss = output["loss"] + attribution_weight * attribution_loss
        if training:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
    return {
        "loss": float(loss.detach()),
        "contrastive_loss": float(output["loss_contrastive"]),
        "severity_loss": float(output["loss_severity"]),
        "severity_mae": float((output["severity_pred"] - tensor_batch["severity"]).abs().mean()),
        "authentic_severity_mae": float(
            output["authentic_severity_pred"].abs().mean()),
        "attribution_loss": float(attribution_loss.detach()),
    }


def _mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        raise ValueError("dataset split produced no batches")
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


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


def _calibrate_threshold(model, loader: DataLoader,
                         device: torch.device) -> tuple[float, float, dict[str, float]]:
    """Calibrate the deployed severity score using validation data only."""
    authentic, forged = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            z_real = model.encode(batch["anchor_a"].to(device), batch["anchor_v"].to(device))
            z_fake = model.encode(batch["neg_a"].to(device), batch["neg_v"].to(device))
            authentic.append(model.severity_head(z_real).cpu())
            forged.append(model.severity_head(z_fake).cpu())
    if not authentic or not forged:
        raise ValueError("validation data is required to calibrate the decision threshold")
    real_scores, fake_scores = torch.cat(authentic), torch.cat(forged)
    values = torch.unique(torch.cat([real_scores, fake_scores])).sort().values
    if values.numel() == 1:
        threshold_candidates = values
    else:
        midpoints = (values[:-1] + values[1:]) / 2
        threshold_candidates = torch.cat([values[:1], midpoints, values[-1:]])
    best_threshold, best_balanced_accuracy = float(threshold_candidates[0]), -1.0
    for threshold in threshold_candidates:
        true_negative_rate = (real_scores < threshold).float().mean()
        true_positive_rate = (fake_scores >= threshold).float().mean()
        balanced_accuracy = float((true_negative_rate + true_positive_rate) / 2)
        if balanced_accuracy > best_balanced_accuracy:
            best_threshold = float(threshold)
            best_balanced_accuracy = balanced_accuracy
    true_negative_rate = float((real_scores < best_threshold).float().mean())
    true_positive_rate = float((fake_scores >= best_threshold).float().mean())
    comparisons = (
        (fake_scores[:, None] > real_scores[None, :]).float() +
        0.5 * (fake_scores[:, None] == real_scores[None, :]).float())
    diagnostics = {
        "real_score_mean": float(real_scores.mean()),
        "real_score_std": float(real_scores.std(unbiased=False)),
        "pseudo_score_mean": float(fake_scores.mean()),
        "pseudo_score_std": float(fake_scores.std(unbiased=False)),
        "auroc": float(comparisons.mean()),
        "true_negative_rate": true_negative_rate,
        "true_positive_rate": true_positive_rate,
    }
    return best_threshold, best_balanced_accuracy, diagnostics


def run_real_training(config: dict[str, Any], root: str, seed: int, device: torch.device) -> dict[str, Any]:
    """Train a single seed with real, licensed clips and validation checkpointing."""
    _seed_everything(seed)
    loaders = build_real_loaders(config, root, seed)
    model_config = config["model"]
    projection_dim = model_config.get("projection_dim", 128)
    encoder = SyncEncoder(
        embed_dim=model_config["embed_dim"], stem_embed=model_config.get("stem_embed", 128),
        num_mamba_blocks=model_config.get("num_mamba_blocks", 2),
        d_state=model_config.get("d_state", 16), keep_ratio=model_config.get("keep_ratio", 0.5),
        frame_size=model_config["frame_size"],
    ).to(device)
    model = ContrastiveMisalignmentLearner(
        encoder, embed_dim=model_config["embed_dim"], projection_dim=projection_dim,
        base_margin=config["contrastive"]["base_margin"],
        max_margin=config["contrastive"]["max_margin"],
        severity_weight=config["contrastive"]["severity_weight"],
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
    best_val = float("inf")
    history = []
    attribution_weight = config["contrastive"].get("attribution_weight", 0.0)
    mixed_precision = bool(train_config.get("mixed_precision", False))
    scaler = torch.amp.GradScaler(
        device.type, enabled=mixed_precision and device.type == "cuda")
    checkpoint_path = checkpoint_dir / f"best_seed{seed}.pt"
    for epoch in range(train_config["epochs"]):
        model.train()
        attrib.train()
        train_metrics = _mean_metrics([
            _batch_metrics(model, attrib, batch, device, attribution_weight, optimizer,
                           scaler=scaler, mixed_precision=mixed_precision)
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
        print(f"METRIC epoch={epoch + 1} train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f}")
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save({
                "seed": seed, "epoch": epoch + 1, "config": config,
                "model": model.state_dict(), "attribution": attrib.state_dict(),
                "validation": val_metrics,
            }, checkpoint_path)

    best_state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(best_state["model"])
    attrib.load_state_dict(best_state["attribution"])
    reference = _reference_embedding(model, loaders["train"], device)
    threshold, balanced_accuracy, calibration_diagnostics = _calibrate_threshold(
        model, loaders["val"], device)
    calibration = {
        "split": "validation",
        "score_type": "severity_head_v1",
        "metric": "balanced_accuracy",
        "value": balanced_accuracy,
        **calibration_diagnostics,
    }
    best_state.update({
        "reference_embedding": reference.detach().cpu(),
        "decision_threshold": threshold,
        "score_type": "severity_head_v1",
        "calibration": calibration,
    })
    torch.save(best_state, checkpoint_path)
    return {"seed": seed, "best_val_loss": best_val, "history": history,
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
    encoder = SyncEncoder(
        embed_dim=embed_dim, stem_embed=model_config.get("stem_embed", 128),
        num_mamba_blocks=model_config.get("num_mamba_blocks", 2),
        d_state=model_config.get("d_state", 16),
        keep_ratio=model_config.get("keep_ratio", 0.5),
        frame_size=model_config.get("frame_size", 112),
    )
    model = ContrastiveMisalignmentLearner(
        encoder, embed_dim=embed_dim, projection_dim=projection_dim,
        base_margin=contrastive.get("base_margin", 0.3),
        max_margin=contrastive.get("max_margin", 1.2),
        severity_weight=contrastive.get("severity_weight", 0.5),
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
            _, attribution_loss = attrib(output["anomaly_direction"], torch.zeros(2, 16, 7, device=device))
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
        config["data"]["generator"]["severities"] = [0.5]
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
