"""Diagnose fixed-example learning and frozen scores without reading test clips."""

from __future__ import annotations

import argparse
import copy
import hashlib
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import default_collate

from src.cml.contrastive_misalignment_learner import ContrastiveMisalignmentLearner
from src.encoder.sync_encoder import SyncEncoder
from src.engine.diagnostics import FrozenEmbeddingProbes, separation_metrics
from src.engine.evaluate import _build_model
from src.engine.metrics import auroc_from_scores
from src.engine.reporting import sha256_file, write_report
from src.engine.train import (
    _runtime_provenance,
    _seed_everything,
    _split_provenance,
    build_real_loaders,
)

KEYS = ("anchor_a", "anchor_v", "pos_a", "pos_v", "neg_a", "neg_v", "severity")


def new_model(config, device, severity_weight, view_encoding="separate"):
    c, m = config["contrastive"], config["model"]
    encoder = SyncEncoder(embed_dim=m["embed_dim"], stem_embed=m["stem_embed"],
                          num_mamba_blocks=m["num_mamba_blocks"], d_state=m["d_state"],
                          keep_ratio=m["keep_ratio"], frame_size=m["frame_size"])
    return ContrastiveMisalignmentLearner(
        encoder, embed_dim=m["embed_dim"], projection_dim=m["projection_dim"],
        base_margin=c["base_margin"], max_margin=c["max_margin"],
        severity_weight=severity_weight, manifold_weight=c["manifold_weight"],
        compactness_weight=c["compactness_weight"], view_encoding=view_encoding).to(device)


def freeze_batch_norm(model):
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def encode_samples(model, samples, device, batch_size, view):
    values = []
    with torch.no_grad():
        for offset in range(0, len(samples), batch_size):
            batch = default_collate(samples[offset:offset + batch_size])
            values.append(model.encode(batch[view + "_a"].to(device),
                                       batch[view + "_v"].to(device)).cpu())
    return torch.cat(values)


def measure_memorization(model, samples, device, batch_size, frozen_bn):
    """Measure inference and training modes, restoring every running BN buffer."""
    buffers = {name: tensor.clone() for name, tensor in model.named_buffers()}
    measurements = {}
    severity = torch.stack([row["severity"] for row in samples])
    margins = model.triplet_loss.margin_for(severity)
    for training in (False, True):
        model.train(training)
        if frozen_bn:
            freeze_batch_norm(model)
        real = encode_samples(model, samples, device, batch_size, "anchor")
        positive = encode_samples(model, samples, device, batch_size, "pos")
        pseudo = encode_samples(model, samples, device, batch_size, "neg")
        metrics = separation_metrics(real, pseudo)
        d_pos = F.pairwise_distance(real, positive)
        d_neg = F.pairwise_distance(real, pseudo)
        metrics["paired_triplet_margin_satisfied_rate"] = float((d_neg >= d_pos + margins).float().mean())
        metrics["paired_triplet_loss"] = float(F.relu(d_pos - d_neg + margins).mean())
        measurements["train_mode" if training else "inference_mode"] = metrics
        with torch.no_grad():
            for name, tensor in model.named_buffers():
                tensor.copy_(buffers[name])
    return measurements


def fit_fixed_examples(config, samples, device, args):
    results = []
    variants = (
        ("original_severity_separate_bn", config["contrastive"]["severity_weight"], False),
        ("detection_only_separate_bn", 0.0, False),
        ("detection_only_frozen_bn", 0.0, True),
    )
    for name, severity_weight, frozen_bn in variants:
        _seed_everything(args.seed)
        model = new_model(config, device, severity_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["training"]["lr"],
                                       weight_decay=config["training"]["weight_decay"])
        order_rng = torch.Generator().manual_seed(args.seed)
        trace = [{"step": 0, "measurements": measure_memorization(
            model, samples, device, args.batch_size, frozen_bn)}]
        print(f"METRIC fixed_examples_started={name}", flush=True)
        gradient_audit = []
        for step in range(1, args.steps + 1):
            model.train()
            if frozen_bn:
                freeze_batch_norm(model)
            indices = torch.randperm(len(samples), generator=order_rng)[:args.batch_size].tolist()
            batch = {key: value.to(device) for key, value in
                     default_collate([{key: samples[i][key] for key in KEYS} for i in indices]).items()}
            output = model(*(batch[key] for key in KEYS))
            loss = output["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite diagnostic loss in {name} at {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if step in (1, args.steps):
                groups = {}
                for part in ("audio_stem", "video_stem", "cross_modal_fusion", "mamba_blocks"):
                    parameters = getattr(model.encoder, part).parameters()
                    squares = [p.grad.detach().square().sum() for p in parameters if p.grad is not None]
                    groups[part] = float(torch.stack(squares).sum().sqrt()) if squares else 0.0
                gradient_audit.append({"step": step, "unclipped_l2": groups})
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step % args.measure_every == 0 or step == args.steps:
                metrics = measure_memorization(model, samples, device, args.batch_size, frozen_bn)
                trace.append({"step": step, "objective": float(loss.detach()), "measurements": metrics})
                print(f"METRIC fixed_examples={name} step={step} "
                      f"eval_auroc={metrics['inference_mode']['auroc']:.4f} "
                      f"margin_rate={metrics['inference_mode']['paired_triplet_margin_satisfied_rate']:.4f}", flush=True)
        results.append({"variant": name, "severity_weight": severity_weight,
                        "batch_norm_frozen": frozen_bn, "gradient_audit": gradient_audit, "trace": trace})
        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


def normalization_pilot(config, samples, device, args):
    """Matched fixed-training-set pilots, evaluated on other authentic people."""
    results = []
    for name, encoding, frozen_bn in (
            ("separate_bn", "separate", False),
            ("joint_views_bn", "joint", False),
            ("frozen_bn", "separate", True)):
        _seed_everything(args.seed)
        model = new_model(config, device, config["contrastive"]["severity_weight"], encoding)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["training"]["lr"],
                                       weight_decay=config["training"]["weight_decay"])
        order_rng = torch.Generator().manual_seed(args.seed)
        trace = []
        for step in range(args.steps + 1):
            if step % args.measure_every == 0 or step == args.steps:
                model.eval()
                train_real = encode_samples(model, samples["train"], device, args.batch_size, "anchor")
                train_pseudo = encode_samples(model, samples["train"], device, args.batch_size, "neg")
                center = F.normalize(train_real.mean(0), dim=0)
                val_real = encode_samples(model, samples["val"], device, args.batch_size, "anchor")
                val_pseudo = encode_samples(model, samples["val"], device, args.batch_size, "neg")
                metrics = {"step": step,
                           "train": separation_metrics(train_real, train_pseudo, center),
                           "validation": separation_metrics(val_real, val_pseudo, center)}
                trace.append(metrics)
                print(f"METRIC normalization={name} step={step} "
                      f"train_auroc={metrics['train']['auroc']:.4f} "
                      f"val_pseudo_auroc={metrics['validation']['auroc']:.4f}", flush=True)
            if step == args.steps:
                break
            model.train()
            if frozen_bn:
                freeze_batch_norm(model)
            indices = torch.randperm(len(samples["train"]), generator=order_rng)[:args.batch_size].tolist()
            batch = {key: value.to(device) for key, value in default_collate(
                [{key: samples["train"][i][key] for key in KEYS} for i in indices]).items()}
            output = model(*(batch[key] for key in KEYS))
            if not torch.isfinite(output["loss"]):
                raise FloatingPointError(f"nonfinite pilot loss in {name} at {step}")
            optimizer.zero_grad(set_to_none=True)
            output["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        results.append({"variant": name, "view_encoding": encoding, "batch_norm_frozen": frozen_bn,
                        "selection": "last_step_predeclared_not_best_validation", "trace": trace})
        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="experiments/checkpoints/synctrace_sivp_v1/best_seed42.pt")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=64)
    parser.add_argument("--n-val", type=int, default=75)
    parser.add_argument("--n-memorize", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--measure-every", type=int, default=50)
    parser.add_argument("--normalization-pilot", action="store_true")
    parser.add_argument("--output", default="experiments/reports/recovery_diagnostic_seed42.json")
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("output already exists; preserve the previous diagnostic")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if min(args.n_train, args.n_val, args.n_memorize, args.batch_size, args.steps, args.measure_every) < 1:
        parser.error("sample counts, batch size and steps must be positive")
    if not 2 <= args.n_memorize <= args.n_train or args.batch_size > args.n_memorize:
        parser.error("require 2 <= n_memorize <= n_train and batch_size <= n_memorize")
    _seed_everything(args.seed)
    device = torch.device(args.device)
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if state["seed"] != args.seed:
        parser.error("diagnostic seed must match the checkpoint identity split")
    config = copy.deepcopy(state["config"])
    config["training"]["num_workers"] = 0
    loaders = build_real_loaders(config, args.data_root, args.seed)
    ratios = tuple(config["splits"][name] for name in ("train", "val", "test"))
    reconstructed = _split_provenance(loaders, args.seed, ratios)
    if reconstructed != state["data_split"]:
        parser.error("reconstructed split differs from the frozen checkpoint")
    model, decoder, _, _ = _build_model(state["config"], args.checkpoint, device)
    del decoder
    reference = state["reference_embedding"].to(device).reshape(-1).cpu()
    snapshots = []
    pilot_samples = {"train": [], "val": []}
    mode_counts = {}
    input_effects = []
    embeddings = {}
    subsets = {}
    for split, count in (("train", args.n_train), ("val", args.n_val)):
        dataset = loaders[split].dataset
        dataset.set_augment(False)
        dataset.set_epoch(0)
        if count > len(dataset):
            parser.error(f"requested {count} {split} samples, only {len(dataset)} available")
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.seed)).tolist()[:count]
        selected_clips = [dataset.clips[i] for i in indices]
        subsets[split] = {
            "n": count, "identities": sorted({clip.speaker_id for clip in selected_clips}),
            "selected_manifest_sha256": hashlib.sha256("\n".join(
                f"{clip.speaker_id}\t{clip.metadata['relative_path']}" for clip in selected_clips).encode()).hexdigest(),
        }
        real, pseudo = [], []
        modes = Counter()
        for offset, index in enumerate(indices):
            sample = dataset[index]
            if args.normalization_pilot:
                pilot_samples[split].append({key: sample[key] for key in KEYS})
            modes[sample["manipulation_mode"]] += 1
            with torch.no_grad():
                for view, destination in (("anchor", real), ("neg", pseudo)):
                    destination.append(model.encode(sample[view + "_a"].unsqueeze(0).to(device),
                                                    sample[view + "_v"].unsqueeze(0).to(device)).cpu())
            if split == "train" and offset < args.n_memorize:
                snapshots.append({key: sample[key] for key in KEYS})
                input_effects.append({"mode": sample["manipulation_mode"],
                                     "video_mean_absolute_delta": float((sample["anchor_v"] - sample["neg_v"]).abs().mean()),
                                     "mel_mean_absolute_delta": float((sample["anchor_a"] - sample["neg_a"]).abs().mean())})
            if (offset + 1) % 16 == 0 or offset + 1 == count:
                print(f"METRIC frozen_encoded={split}:{offset + 1}/{count}", flush=True)
        embeddings[split] = (torch.cat(real), torch.cat(pseudo))
        mode_counts[split] = dict(modes)
    probes = FrozenEmbeddingProbes(*embeddings["train"])
    real_val, pseudo_val = embeddings["val"]
    real_scores, pseudo_scores = probes.scores(real_val), probes.scores(pseudo_val)
    probe_metrics = {key: {"validation_pseudo_auroc": auroc_from_scores(
        [pseudo_scores[key]], [real_scores[key]])} for key in real_scores}
    frozen = {"checkpoint_reference_validation": separation_metrics(real_val, pseudo_val, reference),
              "subset_train_geometry": separation_metrics(*embeddings["train"]),
              "probe_metrics": probe_metrics}
    for name, metric in probe_metrics.items():
        print(f"METRIC frozen_probe={name} val_pseudo_auroc={metric['validation_pseudo_auroc']:.4f}", flush=True)
    del model, state
    if device.type == "cuda":
        torch.cuda.empty_cache()
    cache_path = Path(args.output).with_suffix(".embeddings.pt")
    torch.save({"embeddings": embeddings, "subsets": subsets, "fitting_scope": "train_only"}, cache_path)
    report = {
        "status": "controlled_learning_diagnostic_not_benchmark", "test_clips_read": 0,
        "seed": args.seed, "runtime": _runtime_provenance(device),
        "checkpoint_sha256": sha256_file(args.checkpoint), "subsets": subsets,
        "mode_counts": mode_counts, "memorization_input_effects": input_effects,
        "protocol": {"steps": args.steps, "batch_size": args.batch_size,
                     "n_memorize": args.n_memorize, "fixed_epoch": 0,
                     "augmentation": "none_anchor_positive_identical_sanity_check",
                     "probe_hyperparameters": "fixed_before_validation_no_tuning",
                     "nearest_neighbors": 5, "covariance_shrinkage": 0.1, "linear_l2": 0.001,
                     "attribution": "not_trained_detached_decoder_does_not_affect_detector"},
        "frozen_encoder": frozen,
    }
    write_report(args.output, {**report, "phase": "frozen_probes_completed"})
    if args.normalization_pilot:
        report["protocol"]["normalization_pilot"] = "all_training_samples_fixed_no_real_deepfakes_no_validation_selection"
        report["normalization_pilot"] = normalization_pilot(config, pilot_samples, device, args)
    else:
        report["fixed_examples"] = fit_fixed_examples(config, snapshots, device, args)
    report["phase"] = "complete"
    write_report(args.output, report)
    print(f"METRIC diagnostic_report={args.output}", flush=True)


if __name__ == "__main__":
    main()
