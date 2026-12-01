"""
SyncTrace — ONNX export for edge deployment
=============================================
Exports the SyncTrace inference pipeline as ONNX, suitable for ONNX Runtime
(CPU edge, x86/ARM) or Mobile runtime (CoreML/Core ML via conversion).

Exported graph: inference-only wrapper (encoder + projector + severity head
+ anomaly distance) that maps (audio mel, video frames) -> (anomaly_score,
severity_pred, normalized_embedding). No training artifacts (dropout,
contrastive heads) in the graph.

Optimizations:
  1. static batch=1, preserving the trained sparse-attention architecture
  2. opset 18
  3. optional INT8 dynamic quantization (per-tensor) for latency-bound edge

The export reproduces PyTorch outputs within a tolerance (max abs error and
cosine similarity of the embedding), enabling the paper to report
"ONNX vs PyTorch equivalence" numbers.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.preprocessing import Preprocessing
from src.engine.reporting import sha256_file, write_report


class InferenceWrapper(torch.nn.Module):
    """Deploy-only graph: encoder -> projector -> severity + anomaly.

    Inputs:  audio (B, 80, 320) log-mel, video (B, 16, 3, 112, 112)
    Outputs: anomaly_score (B,), severity_pred (B,), embedding (B, 128)
    """

    def __init__(self, encoder: torch.nn.Module,
                 projector: torch.nn.Module,
                 severity_head: torch.nn.Module,
                 reference_anomaly: torch.Tensor,
                 export_mode: bool = False):
        super().__init__()
        self.projector = projector
        self.severity_head = severity_head
        if export_mode:
            raise ValueError("dense replacement export is unsupported; preserve trained sparse attention")
        self.encoder = encoder
        self.preprocessing = Preprocessing()
        # fixed reference embedding: the mean of N authentic clips, learned
        # from the authentic training split during calibration
        ref = reference_anomaly.detach().float().squeeze(0)
        if ref.dim() != 1:
            raise ValueError("reference_anomaly must be a 1-D embedding")
        self.register_buffer("reference", ref, persistent=True)

    def forward(self, audio: torch.Tensor, video: torch.Tensor) -> dict:
        fused = self.encoder(audio, video)          # (B, embed)
        z = F.normalize(self.projector(fused), dim=-1)  # (B, proj)
        severity_pred = self.severity_head(z)           # (B,)
        anomaly_score = F.pairwise_distance(
            z, self.reference.unsqueeze(0).expand_as(z))
        return anomaly_score, severity_pred, z


def export_onnx(model: InferenceWrapper, out_path: str | Path,
                quantize_int8: bool = False) -> dict:
    """Export to ONNX, optionally quantize. Returns summary metrics."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    contract = model.preprocessing
    audio = torch.randn(1, 80, contract.mel_frames)
    video = torch.randn(1, contract.max_frames, 3, contract.frame_size, contract.frame_size)

    torch.onnx.export(
        model,
        (audio, video),
        str(out_path),
        input_names=["audio", "video"],
        output_names=["anomaly_score", "severity_pred", "embedding"],
        # NOTE: dynamic batch axes are deliberately omitted — with torch
        # 2.6+ (dynamo exporter) a symbolic batch axis on the inputs bakes
        # an inconsistent reshape into the multi-head attention projection
        # (e.g. (B, T, 64) -> (16, 64) traced at B=1 but executed at B>1).
        # The exported graph targets batch=1, which matches the standard
        # edge-deployment scenario (one clip processed at a time).
        opset_version=18,
        do_constant_folding=True,
    )

    size = out_path.stat().st_size
    summary = {"onnx_path": str(out_path), "size_bytes": size,
               "quantized": False, "opset_version": 18}

    if quantize_int8:
        try:
            import onnx
            from onnxruntime.quantization import QuantType
            from onnxruntime.quantization.quantize import quantize_dynamic
        except ImportError:
            summary["quantize_error"] = "onnxruntime[tools] not installed"
            return summary
        # dynamic quantization requires a shape-inferred graph.
        # NOTE: the dynamo-exported graph can carry stale shape annotations on
        # the multi-head attention projection (dim 128 vs 64); clearing those
        # annotations and re-running shape inference yields a consistent graph
        # that quantize_dynamic accepts.
        model = onnx.load(str(out_path))
        # remove all shape annotations: the dynamo-exported graph can carry
        # stale annotations on the attention projection (dim 128 vs 64) that
        # break quantize_dynamic's own re-shape-inference pass; a clean
        # re-inference resolves the inconsistency
        del model.graph.value_info[:]
        for o in model.graph.output:
            o.ClearField("type")
        model = onnx.shape_inference.infer_shapes(model)
        q_path = out_path.with_name(out_path.stem + "_int8.onnx")
        quantize_dynamic(model, str(q_path), weight_type=QuantType.QUInt8)
        summary["int8_path"] = str(q_path)
        summary["int8_size_bytes"] = q_path.stat().st_size
        summary["quantized"] = True
    return summary


def verify_equivalence(model: InferenceWrapper, onnx_path: str | Path,
                       batch: int = 1, atol: float = 1e-3,
                       rtol: float = 1e-3, seed: int = 123) -> dict:
    """Run both graphs on identical inputs and compare outputs."""
    try:
        import onnxruntime as ort
    except ImportError:
        return {"error": "onnxruntime not installed", "equivalent": None}

    sess = ort.InferenceSession(str(onnx_path))
    contract = model.preprocessing
    rng = torch.Generator().manual_seed(seed)
    audio = torch.randn(batch, 80, contract.mel_frames, generator=rng)
    video = torch.randn(batch, contract.max_frames, 3, contract.frame_size,
                        contract.frame_size, generator=rng)

    with torch.no_grad():
        pt_anom, pt_sev, pt_emb = model(audio, video)

    feeds = {"audio": audio.numpy(), "video": video.numpy()}
    onn = sess.run(None, feeds)
    onn_anom = torch.from_numpy(onn[0])
    onn_sev = torch.from_numpy(onn[1])
    onn_emb = torch.from_numpy(onn[2])

    def close(a: torch.Tensor, b: torch.Tensor) -> bool:
        return bool(torch.allclose(a, b, atol=atol, rtol=rtol))

    def cos(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(F.cosine_similarity(a.flatten().unsqueeze(0),
                                         b.flatten().unsqueeze(0)).item())

    return {
        "equivalent": (close(pt_anom, onn_anom) and close(pt_sev, onn_sev)
                       and close(pt_emb, onn_emb)),
        "anom_max_abs_error": float((pt_anom - onn_anom).abs().max()),
        "sev_max_abs_error": float((pt_sev - onn_sev).abs().max()),
        "emb_cosine_similarity": cos(pt_emb, onn_emb),
        "emb_max_abs_error": float((pt_emb - onn_emb).abs().max()),
        "input_seed": seed,
        "validation_scope": "synthetic_numerical_check_not_benchmark_quality",
        "atol": atol, "rtol": rtol,
    }


def verify_export_bundle(wrapper, summary: dict, int8_atol: float = 0.03) -> dict:
    if int8_atol < 0 or not float(int8_atol) < float("inf"):
        raise ValueError("INT8 tolerance must be finite and non-negative")
    results = {}
    for name, path, tolerance in (
        ("fp32", summary["onnx_path"], 1e-3),
        ("int8", summary.get("int8_path"), int8_atol),
    ):
        if path:
            results[name] = [verify_equivalence(wrapper, path, atol=tolerance, seed=seed)
                             for seed in (123, 456, 789)]
    passed = all(result.get("equivalent") is True
                 for checks in results.values() for result in checks)
    if summary.get("quantize_error"):
        passed = False
    return {"passed": passed, "checks": results,
            "quality_status": "requires_real_manifest_evaluation"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="artifacts/synctrace.onnx")
    p.add_argument("--quantize", action="store_true",
                   help="also produce an INT8 quantized graph")
    p.add_argument("--verify", action="store_true",
                   help="verify ONNX vs PyTorch equivalence")
    p.add_argument("--int8-atol", type=float, default=0.03,
                   help="absolute numerical tolerance for the separate INT8 check")
    p.add_argument("--ckpt", required=True,
                   help="trained checkpoint with reference embedding and calibrated threshold")
    args = p.parse_args()

    from src.cml.contrastive_misalignment_learner import ContrastiveMisalignmentLearner
    from src.encoder.sync_encoder import SyncEncoder

    checkpoint_path = Path(args.ckpt)
    if not checkpoint_path.exists():
        p.error(f"checkpoint does not exist: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    required = {
        "model", "reference_embedding", "decision_threshold", "score_type", "config"}
    missing = required.difference(state)
    if missing:
        p.error(f"checkpoint missing keys: {', '.join(sorted(missing))}")
    if state["score_type"] != "authentic_centroid_l2_v2":
        p.error(f"unsupported checkpoint score type: {state['score_type']}")
    cfg = state["config"]
    mcfg = cfg.get("model", {})
    embed_dim = mcfg.get("embed_dim", 256)

    encoder = SyncEncoder(embed_dim=embed_dim,
                          stem_embed=mcfg.get("stem_embed", 128),
                          num_mamba_blocks=mcfg.get("num_mamba_blocks", 2),
                          d_state=mcfg.get("d_state", 16),
                          keep_ratio=mcfg.get("keep_ratio", 0.5),
                          frame_size=mcfg.get("frame_size", 112))
    contrastive = cfg["contrastive"]
    cml = ContrastiveMisalignmentLearner(
        encoder, embed_dim=embed_dim,
        projection_dim=mcfg.get("projection_dim", 128),
        base_margin=contrastive.get("base_margin", 0.3),
        max_margin=contrastive.get("max_margin", 1.2),
        severity_weight=contrastive.get("severity_weight", 0.5),
        manifold_weight=contrastive.get("manifold_weight", 1.0),
        compactness_weight=contrastive.get("compactness_weight", 0.1),
    )
    cml.load_state_dict(state["model"])

    wrapper = InferenceWrapper(
        encoder=cml.encoder, projector=cml.projector,
        severity_head=cml.severity_head,
        reference_anomaly=state["reference_embedding"], export_mode=False)
    wrapper.preprocessing = Preprocessing.from_config(cfg)
    wrapper.eval()

    summary = export_onnx(wrapper, args.out, quantize_int8=args.quantize)
    metadata = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "config_sha256": state.get("config_sha256"),
        "preprocessing": wrapper.preprocessing.to_dict(),
        "batch_size": 1,
        "opset_version": summary["opset_version"],
        "decision_threshold": float(state["decision_threshold"]),
        "score_type": state["score_type"],
        "calibration": state.get("calibration"),
    }
    output_paths = [Path(args.out)]
    if summary.get("int8_path"):
        output_paths.append(Path(summary["int8_path"]))
    if args.verify:
        verification = verify_export_bundle(wrapper, summary, args.int8_atol)
        write_report(Path(args.out).with_suffix(".verification.json"), verification)
        if not verification["passed"]:
            p.exit(1, f"ONNX numerical verification failed: {verification}\n")
    for model_path in output_paths:
        model_metadata = metadata | {"model_sha256": sha256_file(model_path),
                                     "quantized": model_path != Path(args.out)}
        weights_path = Path(str(model_path) + ".data")
        if weights_path.exists():
            model_metadata["external_weights"] = {
                "filename": weights_path.name,
                "sha256": sha256_file(weights_path),
            }
        write_report(model_path.with_suffix(".json"), model_metadata)
    for k, v in summary.items():
        print(f"METRIC export_{k}={v}")


if __name__ == "__main__":
    main()
