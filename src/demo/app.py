"""
SyncTrace — web demo
=====================
FastAPI app exposing a single `/analyze` endpoint plus a self-contained
HTML interface. The demo loads the INT8-quantized ONNX graph when available,
or a trained PyTorch checkpoint. It never presents random-weight output as a
real detector result.

Run locally:
    pip install fastapi uvicorn
    PYTHONPATH=. python -m uvicorn src.demo.app:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse

from src.data.preprocessing import Preprocessing
from src.demo.inference import OnnxSyncTraceDemo, SyncTraceDemo
from src.engine.reporting import sha256_file

app = FastAPI(title="SyncTrace Demo", version="0.1.0")

_demo = None
_demo_info: dict = {}
_demo_lock = threading.RLock()

DEFAULT_ONNX = Path("artifacts/synctrace_int8.onnx")
DEFAULT_CHECKPOINT = Path(
    "experiments/checkpoints/synctrace_official_v3/best_seed42.pt")
MAX_UPLOAD_BYTES = 100 * 1024 * 1024


def _make_demo_unlocked():
    global _demo, _demo_info
    if _demo is not None:
        return
    onnx_path = Path(os.getenv("SYNCTRACE_ONNX_PATH", DEFAULT_ONNX))
    if onnx_path.exists():
        metadata_path = onnx_path.with_suffix(".json")
        try:
            if not metadata_path.exists():
                raise FileNotFoundError(f"missing ONNX metadata: {metadata_path}")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("model_sha256") != sha256_file(onnx_path):
                raise ValueError("ONNX metadata does not match the model hash; re-export the checkpoint")
            if weights := metadata.get("external_weights"):
                filename = weights["filename"]
                if Path(filename).name != filename:
                    raise ValueError("invalid external ONNX weights filename")
                if sha256_file(onnx_path.parent / filename) != weights["sha256"]:
                    raise ValueError("external ONNX weights hash mismatch")
            if metadata.get("score_type") != "authentic_centroid_l2_v2":
                raise ValueError("ONNX metadata has an unsupported score type")
            _demo = OnnxSyncTraceDemo(
                onnx_path, decision_threshold=metadata["decision_threshold"],
                preprocessing=Preprocessing(**metadata["preprocessing"]))
            _demo_info = {"backend": "onnx_int8", "model": str(onnx_path)}
        except Exception as exc:  # noqa: BLE001
            _demo = None
            _demo_info = {
                "backend": "unavailable",
                "error": str(exc),
            }
        return
    checkpoint_path = Path(os.getenv("SYNCTRACE_CHECKPOINT", DEFAULT_CHECKPOINT))
    if not checkpoint_path.exists():
        _demo_info = {
            "backend": "unavailable",
            "error": (
                "no trained model found; set SYNCTRACE_CHECKPOINT or "
                "SYNCTRACE_ONNX_PATH"
            ),
        }
        return
    try:
        import torch

        from src.cml.contrastive_misalignment_learner import (
            ContrastiveMisalignmentLearner,
        )
        from src.encoder.sync_encoder import SyncEncoder
        from src.sae.spatiotemporal_attribution import AttributionDecoder

        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        required = {
            "model", "attribution", "reference_embedding",
            "decision_threshold", "score_type", "config",
        }
        missing = required.difference(state)
        if missing:
            raise ValueError(f"checkpoint missing keys: {', '.join(sorted(missing))}")
        if state["score_type"] != "authentic_centroid_l2_v2":
            raise ValueError(f"unsupported checkpoint score type: {state['score_type']}")
        cfg = state["config"]
        model_cfg = cfg["model"]
        contrastive = cfg["contrastive"]
        projection_dim = model_cfg.get("projection_dim", 128)
        encoder = SyncEncoder(
            embed_dim=model_cfg["embed_dim"],
            stem_embed=model_cfg.get("stem_embed", 128),
            num_mamba_blocks=model_cfg.get("num_mamba_blocks", 2),
            d_state=model_cfg.get("d_state", 16),
            keep_ratio=model_cfg.get("keep_ratio", 0.5),
            frame_size=model_cfg.get("frame_size", 112),
        )
        cml = ContrastiveMisalignmentLearner(
            encoder, embed_dim=model_cfg["embed_dim"],
            projection_dim=projection_dim,
            base_margin=contrastive["base_margin"],
            max_margin=contrastive["max_margin"],
            severity_weight=contrastive["severity_weight"],
            manifold_weight=contrastive.get("manifold_weight", 1.0),
            compactness_weight=contrastive.get("compactness_weight", 0.1),
        )
        decoder = AttributionDecoder(
            projection_dim, num_frames=model_cfg.get("num_frames", 16))
        cml.load_state_dict(state["model"])
        decoder.load_state_dict(state["attribution"])
        device = "cpu"
        _demo = SyncTraceDemo(
            cml, decoder, state["reference_embedding"],
            state["decision_threshold"], device=device,
            preprocessing=Preprocessing.from_config(cfg))
        _demo_info = {
            "backend": "pytorch", "device": device,
            "model": str(checkpoint_path),
        }
    except Exception as exc:  # noqa: BLE001
        _demo = None
        _demo_info = {"backend": "unavailable", "error": str(exc)}


def _make_demo():
    with _demo_lock:
        _make_demo_unlocked()


def _copy_upload(source, target):
    size = 0
    while chunk := source.read(min(1024 * 1024, MAX_UPLOAD_BYTES - size + 1)):
        size += len(chunk)
        if size > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "video exceeds the 100 MB upload limit")
        target.write(chunk)
    if size == 0:
        raise HTTPException(400, "empty video upload")


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    _make_demo()
    return INDEX_HTML


@app.post("/analyze")
def analyze(video: UploadFile = File(...)):  # noqa: B008
    _make_demo()
    if _demo is None:
        raise HTTPException(503, _demo_info.get("error", "model unavailable"))
    if not video.filename:
        raise HTTPException(400, "no filename")
    ext = Path(video.filename).suffix.lower()
    if ext not in {".mp4", ".webm", ".mov", ".avi", ".mkv"}:
        raise HTTPException(400, f"unsupported extension {ext}")
    with tempfile.TemporaryDirectory(prefix="synctrace-upload-") as directory:
        tmp_path = Path(directory) / ("clip" + ext)
        with tmp_path.open("wb") as target:
            _copy_upload(video.file, target)
        # Sync routes run in FastAPI's worker pool. Serialize access to the
        # stateful Grad-CAM hooks while leaving the ASGI event loop free.
        with _demo_lock:
            try:
                result = _demo.score(tmp_path)
            except (RuntimeError, ValueError) as exc:
                raise HTTPException(400, "cannot analyze video: invalid input or model output") from exc
            return result | _demo_info


@app.get("/health")
def health():
    _make_demo()
    return {"status": "ok" if _demo is not None else "unavailable", **_demo_info}


INDEX_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SyncTrace — Audio-Video Deepfake Forensics Demo</title>
<style>
:root{--bg:#0b1020;--card:#121a33;--accent:#4f8cff;--ok:#36d399;--bad:#f87171;--txt:#e6edf7}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--txt);font-family:system-ui,sans-serif;min-height:100vh;padding:2rem 1rem}
.wrap{max-width:880px;margin:0 auto}
h1{font-size:1.6rem;margin-bottom:.25rem}
h1 span{color:var(--accent)}
p.sub{opacity:.7;margin-bottom:1.5rem;font-size:.9rem}
.card{background:var(--card);border:1px solid #1e2a4a;border-radius:14px;padding:1.5rem;margin-bottom:1.25rem}
label.drop{display:block;border:2px dashed #2a3a66;border-radius:12px;padding:2.5rem 1rem;text-align:center;cursor:pointer;transition:.2s}
label.drop:hover, label.drop.drag{border-color:var(--accent);background:#101a38}
input[type=file]{display:none}
button{background:var(--accent);color:#fff;border:none;border-radius:10px;padding:.75rem 1.6rem;font-size:1rem;cursor:pointer;margin-top:1rem}
button:disabled{opacity:.45;cursor:not-allowed}
.row{display:flex;gap:.75rem;flex-wrap:wrap;margin-top:1.25rem}
.stat{flex:1;min-width:120px;background:#0d1530;border-radius:10px;padding:1rem;text-align:center}
.stat .v{font-size:1.5rem;font-weight:700}
.stat .k{opacity:.6;font-size:.75rem;text-transform:uppercase;letter-spacing:.05em}
.verdict-fake{color:var(--bad)}.verdict-real{color:var(--ok)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:.6rem;margin-top:1rem}
.grid img{width:100%;border-radius:8px;border:1px solid #1e2a4a}
pre{white-space:pre-wrap;font-size:.75rem;opacity:.6;margin-top:.75rem;max-height:180px;overflow:auto}
#spin{display:none;margin:1rem auto;width:34px;height:34px;border:4px solid #223;border-top-color:var(--accent);border-radius:50%;animation:sp .8s linear infinite}
@keyframes sp{to{transform:rotate(360deg)}}
</style>
</head>
<body>
<div class="wrap">
  <h1>Sync<span>Trace</span></h1>
  <p class="sub">Real-time audio-video deepfake forensics via self-supervised contrastive misalignment learning.
  Upload a short video clip to get an anomaly score, a continuous manipulation severity estimate and explainable attribution heatmaps.</p>

  <div class="card">
    <label class="drop" id="drop">
      <strong>Click or drop a video here</strong><br>
      <small>MP4 / WebM / MOV / AVI — the first 3.2 s are analyzed</small>
      <input type="file" id="file" accept="video/*">
    </label>
    <div style="text-align:center"><div id="spin"></div></div>
    <div style="text-align:center"><button id="btn" disabled>Analyze</button></div>
  </div>

  <div class="card" id="result" style="display:none">
    <div class="row">
      <div class="stat"><div class="v" id="anom">—</div><div class="k">Anomaly score</div></div>
      <div class="stat"><div class="v" id="sev">—</div><div class="k">Severity (0&ndash;1)</div></div>
      <div class="stat"><div class="v" id="vrd">—</div><div class="k">Verdict</div></div>
      <div class="stat"><div class="v" id="ms">—</div><div class="k">Inference</div></div>
    </div>
    <div id="hm-wrap" style="display:none"><h3 style="margin-top:1rem;font-size:1rem">Per-frame attribution heatmaps</h3>
      <div class="grid" id="hm"></div></div>
    <pre id="meta"></pre>
  </div>
</div>
<script>
const drop=document.getElementById('drop'),file=document.getElementById('file'),
      btn=document.getElementById('btn'),spin=document.getElementById('spin');
let chosen=null;
drop.addEventListener('dragover',e=>{e.preventDefault();drop.classList.add('drag')});
drop.addEventListener('dragleave',()=>drop.classList.remove('drag'));
drop.addEventListener('drop',e=>{e.preventDefault();drop.classList.remove('drag');if(e.dataTransfer.files[0]){chosen=e.dataTransfer.files[0];ready()}});
file.addEventListener('change',()=>{if(file.files[0]){chosen=file.files[0];ready()}});
function ready(){drop.querySelector('strong').textContent=chosen.name;btn.disabled=false}
btn.addEventListener('click',async()=>{
  btn.disabled=true;spin.style.display='block';
  const fd=new FormData();fd.append('video',chosen);
  try{
    const r=await fetch('/analyze',{method:'POST',body:fd});
    if(!r.ok)throw new Error(await r.text());
    const j=await r.json();
    document.getElementById('result').style.display='block';
    document.getElementById('anom').textContent=j.anomaly_score;
    document.getElementById('sev').textContent=j.severity;
    const v=document.getElementById('vrd');v.textContent=j.verdict;
    v.className='v '+(j.verdict==='FAKE'?'verdict-fake':'verdict-real');
    document.getElementById('ms').textContent=(j.inference_time_ms===undefined?'—':j.inference_time_ms+' ms');
    const hm=document.getElementById('hm'),w=document.getElementById('hm-wrap');
    hm.innerHTML='';w.style.display='none';
    if(j.heatmaps_png&&j.heatmaps_png.length){w.style.display='block';
      j.heatmaps_png.forEach(s=>{const im=document.createElement('img');im.src=s;hm.appendChild(im)})}
    document.getElementById('meta').textContent='backend: '+(j.backend||'?')+' — '+((j.model&&'model: '+j.model+' — ')||'')+'prep: '+j.prep_time_s+' s';
  }catch(e){alert('Error: '+e.message)}
  finally{btn.disabled=false;spin.style.display='none'}
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
