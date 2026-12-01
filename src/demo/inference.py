"""
SyncTrace — web demo inference pipeline
========================================
Single entry point used by the FastAPI demo app. Given an uploaded video
file, it:
  1. extracts a mel spectrogram and 16 evenly spaced frames
     (dataloaders.extract_frames / extract_audio + dataset._mel_spectrogram),
  2. runs the trained CML model (PyTorch) OR the quantized INT8 ONNX graph
     (ONNX Runtime, default) to compute anomaly score, severity and the
     128-d embedding,
  3. runs GradCAM attribution (SAE) to obtain per-frame heatmaps,
  4. returns everything as JSON-serializable structures (base64 PNG
     heatmaps + numeric scores).

The PyTorch backend requires a trained checkpoint containing an authentic
reference embedding and a validation-calibrated decision threshold.
"""
from __future__ import annotations

import base64
import io
import time
from pathlib import Path

import numpy as np
import torch

from src.data.preprocessing import Preprocessing
from src.data.preprocessing import extract_inputs as _extract_inputs
from src.sae.spatiotemporal_attribution import (
    SpatiotemporalAttributionEngine,
    colorize_heatmap,
)

MAX_FRAMES = 16
MAX_AUDIO_S = 3.2
SAMPLE_RATE = 16000
MAX_AUDIO_SAMPLES = int(SAMPLE_RATE * MAX_AUDIO_S)


def extract_inputs(video_path: str | Path):
    """Use the default input contract (legacy convenience entry point)."""
    return _extract_inputs(video_path, Preprocessing())


def _tensorify(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr))


def _pil_save_png(arr: np.ndarray) -> str:
    from PIL import Image

    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode()


class SyncTraceDemo:
    """Demo inference backend (PyTorch path)."""

    def __init__(self, cml_model, attribution_decoder,
                 reference_embedding: torch.Tensor, decision_threshold: float,
                 device: str = "cpu", preprocessing: Preprocessing | None = None):
        import torch

        self.preprocessing = preprocessing or Preprocessing()
        self.device = torch.device(device)
        self.cml = cml_model.to(self.device).eval()
        self.engine = SpatiotemporalAttributionEngine(
            attribution_decoder.to(self.device).eval())
        self.engine._register_hook(self.engine.get_target_layer(self.cml))
        reference = reference_embedding.detach().to(self.device)
        self._reference = reference.squeeze(0)
        self.decision_threshold = float(decision_threshold)

    def _load_inputs(self, video_path: str | Path):
        return _extract_inputs(video_path, self.preprocessing)

    def score(self, video_path: str | Path) -> dict:
        """Anomaly + severity + heatmap over one video clip."""
        import torch

        t0 = time.perf_counter()
        audio, video = self._load_inputs(video_path)
        t_prep = time.perf_counter() - t0

        audio = audio.unsqueeze(0).to(self.device)
        video = video.unsqueeze(0).to(self.device)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_inference = time.perf_counter()
        with torch.no_grad():
            embedding = self.cml.encode(audio, video)
            reference = self._reference.unsqueeze(0).expand_as(embedding)
            anomaly = float(torch.nn.functional.pairwise_distance(
                embedding, reference)[0])
            severity = float(self.cml.severity_head(embedding)[0].clamp(0, 1))

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        inference_ms = (time.perf_counter() - t_inference) * 1000
        t_attribution = time.perf_counter()
        heatmaps = []
        audio.requires_grad_(True)
        video.requires_grad_(True)
        attrib = self.engine.attribution_map(
            self.cml, audio, video, reference_embedding=self._reference)
        spatial = attrib["video_heatmap"][0]  # (T, H, W)
        for i in range(spatial.size(0)):
            rgb = colorize_heatmap(spatial[i].cpu()).numpy()
            heatmaps.append(_pil_save_png(rgb))

        return {
            "anomaly_score": round(anomaly, 4),
            "severity": round(severity, 4),
            "verdict": "FAKE" if anomaly >= self.decision_threshold else "REAL",
            "decision_threshold": round(self.decision_threshold, 4),
            "heatmaps_png": heatmaps,
            "n_frames": self.preprocessing.max_frames,
            "inference_time_ms": round(inference_ms, 2),
            "attribution_time_ms": round((time.perf_counter() - t_attribution) * 1000, 2),
            "total_time_ms": round((time.perf_counter() - t0) * 1000, 2),
            "attribution_status": "gradcam",
            "backend": "pytorch",
            "prep_time_s": round(t_prep, 4),
        }


class OnnxSyncTraceDemo:
    """ONNX prediction backend; the exported graph has no attribution maps."""

    def __init__(self, onnx_path: str | Path, decision_threshold: float,
                 preprocessing: Preprocessing | None = None):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(onnx_path),
                                         providers=["CPUExecutionProvider"])
        self.preprocessing = preprocessing or Preprocessing()
        self.path = str(onnx_path)
        self.decision_threshold = float(decision_threshold)

    def _load_inputs(self, video_path: str | Path):
        audio, video = _extract_inputs(video_path, self.preprocessing)
        return (audio.unsqueeze(0).numpy(), video.unsqueeze(0).numpy())

    def score(self, video_path: str | Path) -> dict:
        t0 = time.perf_counter()
        a, v = self._load_inputs(video_path)
        t_prep = time.perf_counter() - t0
        t1 = time.perf_counter()
        anom, sev, _emb = self.sess.run(None, {"audio": a, "video": v})
        t_inf = time.perf_counter() - t1
        anomaly = float(anom[0])
        severity = float(np.clip(sev[0], 0.0, 1.0))
        return {
            "anomaly_score": round(anomaly, 4),
            "severity": round(severity, 4),
            "verdict": "FAKE" if anomaly >= self.decision_threshold else "REAL",
            "decision_threshold": round(self.decision_threshold, 4),
            "inference_time_ms": round(t_inf * 1000, 2),
            "prep_time_s": round(t_prep, 4),
            "backend": "onnxruntime_int8",
            "heatmaps_png": [],
            "n_frames": getattr(self, "preprocessing", Preprocessing()).max_frames,
            "attribution_time_ms": 0.0,
            "attribution_status": "unavailable_in_onnx_graph",
            "total_time_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
