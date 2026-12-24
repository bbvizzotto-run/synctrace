<div align="center">
  <img src="assets/synctrace_logo.png" alt="SyncTrace — A DeepFake detector" width="420"/>
</div>

# SyncTrace

**Audio–video deepfake detection via self-supervised contrastive misalignment learning and localizable spatiotemporal attribution.**

Manuscript planned for *Signal, Image and Video Processing* (SIVP, Springer).
Author affiliation: Universidade Federal do Pampa (UNIPAMPA), Brazil.
The subscription publication route has no APC.

> **Experimental status:** 24 frozen runs are complete. Full SyncTrace achieved
> AUROC **0.4503 ± 0.0268** across three seed/split repetitions; the architecture
> controls also remained near chance. These results do not establish useful
> real-deepfake detection. See [results and remaining work](PENDENCIAS_SIVP_20261201.md).
> `paper/manuscript.pdf` and the imported LaTeX are archival drafts requiring revision.

> **Known v1 defect (24 December 2026):** v1 audio negatives blended each clip with
> a delayed copy of itself, so the synchronized voice always remained and the
> training signal was an echo rather than a misalignment. The frozen v1 numbers
> describe that signal. The corrected policy, `displacement_v2`, has tests but no
> real-data result yet. See the [v2 protocol and Kaggle guide](experiments/KAGGLE_V2.md).

The subsequent [local-alignment pilot](RESULTADOS_ALINHAMENTO_LOCAL_20261201.md)
implements an experimental lightweight student and teacher-guided training.
Its registered validation AUROC was 0.6543 at 2,000 updates and 0.5784 at 8,000;
these single-seed development results do not replace the frozen v1 benchmark.
The later [executable hybrid](RESULTADOS_HIBRIDO_20261201.md) achieved validation
AUROC 0.7936 ± 0.0018 over three optimization seeds on one fixed identity split.
It has 8.49 M parameters and remains an uncalibrated development candidate.
The [paired DeepfakeTIMIT diagnostic](RESULTADOS_EXTERNOS_20261202.md) then
evaluated 960 inputs without exclusions: primary hybrid AUROC **0.6397** versus
reference **0.6684**. Identity overlap remains unaudited, and this face-swap
diagnostic does not replace AV-LipSync-TIMIT or establish independent lip-sync
generalization. Local pdfLaTeX now compiles the official SIVP template.

A [complete revised manuscript](paper/sivp/revised/README.md) is available with
a [nine-page review PDF](paper/sivp/revised/manuscript_draft.pdf), generated
tables/figures and the supplied author declarations. It presents an empirical,
exploratory study and remains subject to final author review; it has not been submitted.

The later [SIVP submission preparation](ENCAMINHAMENTOS_SUBMISSAO_SIVP_20261202.md)
provides a clean candidate, supplementary material, numerical score reproduction,
cover letter and submission fields. The user reported coauthor approval on
2 December; approved artifact hashes are recorded. Journal upload remains pending.

---

SyncTrace investigates audio–visual anomaly detection and attribution by
learning embeddings exclusively from authentic videos and generated perturbations.
Training uses no benchmark deepfake clips: a
controlled-severity pseudo-forgery generator supplies both the contrastive
signal and the automatic ground truth for localization evaluation.
Its default perturbations shift audio and facial motion within the same clip,
preserving identity so speaker/timbre mismatch cannot become a shortcut.

## Implemented components

| Contribution | What it means |
|---|---|
| Self-supervised contrastive learning | Uses authentic source clips and generated perturbations; transfer to real forgeries is not established |
| Continuous severity regression | Learns authentic clips as severity 0 and pseudo-forgeries on a 0–1 scale alongside manifold-distance detection |
| Localizable explainability | Grad-CAM video maps and a separately evaluated attribution decoder; current audio targets identify the affected modality, not a specific frequency band |
| Edge-oriented backbone | Hybrid Mamba SSM + sparse frame Attention, exportable to ONNX opset 18 with optional INT8 dynamic quantization; latency must be measured on the target hardware |

## Repository layout

```
config/                       Declarative YAML configuration (train.yaml)
paper/                        Archival PDF, imported LaTeX, author metadata and revision notes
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
  export/                     ONNX export (torch dynamo, opset 18) + INT8 quantization
                              and tolerance-based PyTorch/ONNX Runtime verification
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
