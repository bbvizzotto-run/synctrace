<div align="center">
  <img src="assets/synctrace_logo.png" alt="SyncTrace — A DeepFake detector" width="420"/>
</div>

# SyncTrace

**Audio–video deepfake detection via self-supervised contrastive misalignment learning and localizable spatiotemporal attribution.**

Manuscript planned for *Signal, Image and Video Processing* (SIVP, Springer).
Author affiliation: Universidade Federal do Pampa (UNIPAMPA), Brazil.
The subscription publication route has no APC.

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
| Localizable explainability | Grad-CAM video maps and a separately evaluated attribution decoder; current audio targets identify the affected modality, not a specific frequency band |
| Edge-oriented backbone | Hybrid Mamba SSM + sparse frame Attention, exportable to ONNX opset 18 with optional INT8 dynamic quantization; latency must be measured on the target hardware |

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
python -m src.engine.train --config config/campaign_sivp_v1.yaml \
  --data-root /path/to/FakeAV --max-clips 12 --epochs 1 --device cuda

# Export a calibrated checkpoint
python -m src.export.export_onnx \
  --ckpt experiments/checkpoints/synctrace_sivp_v1/best_seed42.pt \
  --out artifacts/synctrace.onnx --quantize --verify

# Web demo. It refuses to produce predictions without a trained checkpoint
# (or an ONNX graph plus its generated JSON metadata sidecar).
SYNCTRACE_CHECKPOINT=experiments/checkpoints/synctrace_sivp_v1/best_seed42.pt \
  python -m uvicorn src.demo.app:app --port 8000
```

Run the test suite with `PYTHONPATH=. pytest tests/` and lint with
`ruff check src tests`.

Training and diagnostic commands emit `METRIC`-formatted lines. Real-training
checkpoints embed the resolved configuration, seed, validation metrics,
authentic reference centroid, score type and validation-calibrated decision
threshold, plus software/GPU and identity-split provenance. New reports use grouped-tie
ranking metrics, strict JSON and source/checkpoint/manifest hashes. Manifold
separation is optimized during training, and evaluation,
ONNX export, attribution and the demo all use distance to that same authentic
reference as the anomaly score.

## CI / automation

| Workflow | Trigger | What it does |
|---|---|---|
| `ci.yml` | Every push | `ruff` lint + full pytest suite + 1-epoch smoke training |
| `experiment.yml` | Manual dispatch | Runs a CPU synthetic smoke grid to validate hyperparameter wiring; it does not produce publishable benchmark results |

## Experimental status

The canonical protocol is `config/campaign_sivp_v1.yaml`: FP32, independent
clipping of detector/decoder gradients and visual targets derived from pixel
masks. `scripts/run_campaign.py --data-root ./FakeAV --stage plan` plans the
three-seed, five-variant matrix. Executing `--stage all --device cuda` refuses
to overwrite existing checkpoints or reports.

A historical detection-v3 checkpoint reached test AUROC 0.5204 on 75 real and
352 unique fake videos. This single-seed development result does not establish
competitive detection. All final claims depend on the new campaign, baselines
and any external evaluation that remains in scope. See
`ANALISE_E_PLANO_CONCLUSAO_SYNCTRACE.md` for the audit and current progress.

## Citing

There is no accepted publication yet. For software use, identify this
repository and the exact commit. Dataset use must cite its official papers.

## License

The project code is available under the [MIT license](LICENSE). Dataset, third-party dependency and publisher-template licenses remain separate.
