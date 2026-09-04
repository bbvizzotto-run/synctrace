# Official Experimental Protocol

## Scope and scientific claim

SyncTrace learns legitimate audio-video synchrony from authentic training
videos. Synthetic smoke runs validate software only and are never benchmark
results. Pseudo-forgeries are training/evaluation supervision derived from
authentic clips; final detection is measured on the real and manipulated
videos distributed by the licensed benchmark.

The primary anomaly score is the L2 distance between a clip embedding and the
centroid of authentic **training** embeddings. The auxiliary severity head is
reported separately and is never substituted for that score. The
severity-aware triplet objective is

`max(0, d(anchor, positive) - d(anchor, negative) + margin(severity))`.

This sign convention must also be used in the manuscript equation.

## Data partition and leakage controls

For each seed (42, 52, and 62), identities are partitioned 70%/15%/15% into
train/validation/test. No identity may occur in more than one partition. The
checkpoint records every split identity and a root-independent SHA-256 hash of
its clip manifest.

Pseudo-forgeries use temporal perturbations from the same authentic clip by
default. This preserves identity and prevents the task from being solved with
speaker or timbre mismatch. If a silent/static clip cannot be altered, an
explicitly counted cross-identity audio fallback is permitted. The preflight
audit must show an effective-manipulation rate of 1.0, severity-label MAE near
zero, and disclose both fallback rates.

The FakeAVCeleb benchmark manifest is built from `meta_data.csv`. A fake row is
eligible only when its source and every target identity belong to the
checkpoint's held-out test split. Evaluation fails if any train/validation or
unknown identity appears. All eligible test rows are retained and per-clip
scores are saved for subgroup/error analysis.

## Model selection and calibration

Training uses authentic clips and on-the-fly pseudo-forgeries. Recipes vary
deterministically by epoch; validation recipes and authentic views remain
fixed. The best checkpoint is selected solely by total validation loss. After
selection, an authentic centroid is computed from the training split and the
decision threshold is chosen on validation pseudo-forgeries by balanced
accuracy. Neither model selection, centroid estimation nor threshold
calibration may use the test set.

All methods receive 16 RGB frames at 112 by 112 pixels and an 80-bin,
320-step log-mel representation from the same 3.2-second window. Configuration,
commit, dependency versions, device, GPU, split provenance, score version and
calibration diagnostics are embedded in the checkpoint/report.

## Outcomes and reporting

Primary detection outcomes are AUROC, average precision and EER. Sensitivity,
specificity and balanced accuracy use the validation-selected threshold.
Pseudo-forgery outcomes are severity MAE/Pearson correlation and attribution
AP/micro-IoU. Visual temporal Top-4 IoU, Precision@4 and region accuracy are
computed only for examples where a visual manipulation was successfully
applied.

Efficiency is measured on the same device after warm-up using parameters,
analytical FLOPs, peak memory, and median/p95 latency. Each table reports
mean, sample standard deviation and 95% Student-t confidence interval across
the three independent seeds, plus sample counts. Per-clip predictions and
subgroup fields (manipulation type, race and gender when supplied by the
dataset) remain available for error and robustness analysis.

## Baselines and ablations

Baselines must use the same identity split, preprocessing, test manifest,
optimization budget and seeds. Planned baselines are audio-video Xception,
CNN-LSTM-Transformer and a cross-modal Transformer. Comparisons are paired by
seed; effect sizes and uncertainty are reported rather than conclusions based
only on a single best run.

`fixed_severity` uses severity 0.6. `no_mamba` removes state-space blocks.
`dense_attention` keeps all frames. `no_sae` removes attribution supervision.
Every ablation retains the full model's data, optimizer, update budget and
seed. The no-SAE model is compared on detection/severity, while its untrained
decoder must not be presented as a localization result.
