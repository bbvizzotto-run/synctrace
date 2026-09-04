<div align="center">
  <img src="assets/synctrace_logo.png" alt="SyncTrace — A DeepFake detector" width="420"/>
</div>

# SyncTrace

**Real-time audio–video deepfake detection via self-supervised contrastive misalignment learning and localizable spatiotemporal attribution.**

Manuscript in preparation for *Multimedia Tools and Applications* (Springer).

> **Manuscript status:** `paper/manuscript.pdf` is a pre-campaign snapshot.
> Its warm-start/synthetic numbers are not publishable benchmark results and
> must be replaced after the licensed-data campaign.

---

SyncTrace detects, localizes and explains audio–visual lip-sync forgeries by
learning the manifold of **legitimate lip–speech synchrony** exclusively from
authentic videos. No labeled synthetic deepfakes are required: a
controlled-severity pseudo-forgery generator supplies both the contrastive
signal and the automatic ground truth for localization evaluation.
Its default perturbations shift audio and facial motion within the same clip,
preserving identity so speaker/timbre mismatch cannot become a shortcut.

## Scientific contributions

| Contribution | What it means |
|---|---|
| Self-supervised contrastive learning | Trained only on real videos — no dataset/generator bias from synthetic labels |
| Continuous severity regression | Learns authentic clips as severity 0 and pseudo-forgeries on a 0–1 scale alongside manifold-distance detection |
| Localizable explainability | GradCAM-based heatmaps over frames, facial regions (lips / lower face / full face) and mel-frequency audio bands, with objective metrics (mIoU, Precision@k, AUROC) |
| Edge-oriented backbone | Hybrid Mamba SSM + sparse frame Attention, exportable to ONNX opset 17 with optional INT8 dynamic quantization; latency must be measured on the target hardware |

## Repository layout

```
config/                       Declarative YAML configuration (train.yaml)
paper/                        Snapshot PDF do manuscrito (fonte LaTeX no Overleaf/Prism)
src/
  encoder/                    SyncEncoder — Mamba–Attention hybrid backbone
  cml/                        Contrastive Misalignment Learner + severity regressor
  sae/                        Spatiotemporal Attribution Engine (heatmaps + mIoU metrics)
  data/                       Loaders (FakeAVCeleb, AV-LipSync-TIMIT), PyTorch dataset
                              and controlled-severity pseudo-forgery generator
                              (MediaPipe FaceMesh, 478 landmarks, automatic GT masks)
  engine/                     Training loop and benchmark harness (METRIC output)
  demo/                       FastAPI web app: trained-model video analysis,
                              severity, verdict and heatmap visualization
  export/                     ONNX export (torch dynamo, opset 17) + INT8 quantization
                              and exact PyTorch↔ONNX Runtime equivalence verification
tests/                        Unit and integration test suite (pytest)
experiments/                  Protocols, run configs and execution guides
.github/workflows/            ci.yml (lint/tests/smoke), experiment.yml (CPU smoke grid)
scripts/check_run.sh          Helper to poll GitHub Actions run status
```

## Quick start

```bash
git clone https://github.com/bbvizzotto-run/synctrace.git && cd synctrace
pip install -r requirements-dev.txt

# Software-only synthetic smoke test (not a scientific benchmark)
python -m src.engine.train --config config/train.yaml --epochs 1 --device cpu

# Small licensed-data pilot (the official v1.2 parent directory is detected)
python -m src.engine.train --config config/campaign.yaml \
  --data-root /path/to/FakeAV --max-clips 12 --epochs 1 --device cuda

# Export a calibrated checkpoint
python -m src.export.export_onnx \
  --ckpt experiments/checkpoints/synctrace_official_v3/best_seed42.pt \
  --out artifacts/synctrace.onnx --quantize --verify

# Web demo. It refuses to produce predictions without a trained checkpoint
# (or an ONNX graph plus its generated JSON metadata sidecar).
SYNCTRACE_CHECKPOINT=experiments/checkpoints/synctrace_official_v3/best_seed42.pt \
  python -m uvicorn src.demo.app:app --port 8000
```

Run the test suite with `PYTHONPATH=. pytest tests/` and lint with
`ruff check src tests`.

Training and diagnostic commands emit `METRIC`-formatted lines. Real-training
checkpoints embed the resolved configuration, seed, validation metrics,
authentic reference centroid, score type and validation-calibrated decision
threshold, plus software/GPU and identity-split provenance. Manifold
separation is optimized during training, and evaluation,
ONNX export, attribution and the demo all use distance to that same authentic
reference as the anomaly score.

## CI / automation

| Workflow | Trigger | What it does |
|---|---|---|
| `ci.yml` | Every push | `ruff` lint + full pytest suite + 1-epoch smoke training |
| `experiment.yml` | Manual dispatch | Runs a CPU synthetic smoke grid to validate hyperparameter wiring; it does not produce publishable benchmark results |

## Citing

If you use SyncTrace, please cite the upcoming *Multimedia Tools and
Applications* paper (Springer).
