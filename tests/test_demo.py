"""Tests for the SyncTrace web demo (FastAPI app + inference pipeline)."""

import pytest
import torch

pytest.importorskip("fastapi")


@pytest.fixture()
def tmp_video(tmp_path):
    """Tiny synthetic AV file via ffmpeg (or a fallback raw MP4-like stub)."""
    import subprocess

    out = tmp_path / "clip.mp4"
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc=duration=2:size=112x112:rate=25",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                "-c:v", "libx264", "-c:a", "aac", "-t", "2",
                str(out),
            ],
            check=True, capture_output=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("ffmpeg not available")
    return out


def test_pipeline_onnx_score(tmp_video, monkeypatch):
    import numpy as np

    from src.demo.inference import OnnxSyncTraceDemo

    class FakeSession:
        def run(self, *_args, **_kwargs):
            return (np.array([0.7], dtype=np.float32),
                    np.array([0.4], dtype=np.float32),
                    np.zeros((1, 128), dtype=np.float32))

    demo = object.__new__(OnnxSyncTraceDemo)
    demo.sess = FakeSession()
    demo.path = "model.onnx"
    demo.decision_threshold = 0.6
    monkeypatch.setattr(
        demo, "_load_inputs",
        lambda *_args: (np.zeros((1, 80, 320), dtype=np.float32),
                        np.zeros((1, 16, 3, 112, 112), dtype=np.float32)),
    )
    res = demo.score(tmp_video)
    assert isinstance(res["anomaly_score"], float)
    assert 0 <= res["severity"] <= 1
    assert res["verdict"] in {"REAL", "FAKE"}
    assert res["n_frames"] == 16
    assert res["backend"] == "onnxruntime_int8"
    assert "top_suspicious_frame" not in res
    assert res["attribution_status"] == "unavailable_in_onnx_graph"


def test_pipeline_pytorch_score(tmp_video):

    from src.cml.contrastive_misalignment_learner import (
        ContrastiveMisalignmentLearner,
    )
    from src.demo.inference import SyncTraceDemo
    from src.encoder.sync_encoder import SyncEncoder
    from src.sae.spatiotemporal_attribution import AttributionDecoder

    cml = ContrastiveMisalignmentLearner(SyncEncoder(embed_dim=256))
    reference = torch.nn.functional.normalize(torch.randn(128), dim=0)
    demo = SyncTraceDemo(cml, AttributionDecoder(128), reference, 0.6)
    res = demo.score(tmp_video)
    assert isinstance(res["anomaly_score"], float)
    assert res["verdict"] in {"REAL", "FAKE"}
    # 16 GradCAM heatmaps rendered as PNG data-URIs
    assert len(res["heatmaps_png"]) == 16
    assert res["inference_time_ms"] >= 0
    assert res["attribution_time_ms"] >= 0
    assert res["total_time_ms"] >= res["inference_time_ms"]
    assert res["heatmaps_png"][0].startswith("data:image/png;base64,")


class _FakeDemo:
    def score(self, _path):
        return {
            "anomaly_score": 0.7, "severity": 0.4, "verdict": "FAKE",
            "heatmaps_png": [], "n_frames": 16, "prep_time_s": 0.01,
        }


def _configure_fake_app(monkeypatch):
    import src.demo.app as demo_app

    monkeypatch.setattr(demo_app, "_demo", _FakeDemo())
    monkeypatch.setattr(demo_app, "_demo_info", {"backend": "test"})
    return demo_app.app


def test_app_analyze(tmp_video, monkeypatch):
    from fastapi.testclient import TestClient

    app = _configure_fake_app(monkeypatch)

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        with open(tmp_video, "rb") as fh:
            r = client.post("/analyze",
                            files={"video": ("clip.mp4", fh, "video/mp4")})
        assert r.status_code == 200, r.text
        j = r.json()
        assert "anomaly_score" in j and "severity" in j and "verdict" in j


def test_app_rejects_bad_extension(tmp_video, monkeypatch):
    from fastapi.testclient import TestClient

    app = _configure_fake_app(monkeypatch)

    with TestClient(app) as client:
        with open(tmp_video, "rb") as fh:
            r = client.post("/analyze",
                            files={"video": ("bad.txt", fh, "text/plain")})
        assert r.status_code == 400


def test_index_html():
    from fastapi.testclient import TestClient

    from src.demo.app import app

    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert "SyncTrace" in r.text


def test_copy_upload_stops_before_writing_over_limit(monkeypatch):
    import io

    from fastapi import HTTPException

    import src.demo.app as module

    monkeypatch.setattr(module, "MAX_UPLOAD_BYTES", 4)
    target = io.BytesIO()
    with pytest.raises(HTTPException) as error:
        module._copy_upload(io.BytesIO(b"123456"), target)
    assert error.value.status_code == 413
    assert target.tell() <= 4
