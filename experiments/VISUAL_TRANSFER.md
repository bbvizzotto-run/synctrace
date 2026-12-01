# Fixed-audio visual transfer and executable hybrid controls

This is a development comparison on the seed-42 identity partition. The code
and configuration were committed before the two adaptation runs in source
commit `a79ee2f`. A preserved user-local untracked configuration makes the Git
working-tree flag dirty; the actual source manifest and its verified source
snapshot are recorded in the reports. No final-test clips are read.

## What is held fixed

The audio encoder, its normalization and projection come from the original
2,000-step guided student checkpoint. That warm start was selected during
development after previous validation observations; this is not an independent
confirmation. The two new visual objectives start with the same visual weights
and use the same minibatch sequence, 349 authentic training clips, 2,000 updates,
batch 32, LR 0.0003 and final-step selection. The audio state is checked bit for
bit after training.

The visual projector is now independent of the audio projector. Thus visual
adaptation can change its teacher-coordinate map while leaving the complete
audio function fixed. This changes the compact parameter inventory to 1,029,408;
do not reuse the prior 767,264 or 898,336 counts.

- `feature_only`: squared distance between unit student/teacher visual features.
- `feature_and_relation`: the same feature loss plus KL between teacher/student
  audiovisual similarity distributions over the five same-clip candidate lags.

The fixed score is mean unit-embedding L2 at nominal alignment over identical
interior timestamps, in the 1,024-dimensional teacher coordinate system. No fake
training labels, threshold fitting or best-validation checkpoint is used in
these adaptation runs. Two available validation fake categories are reported;
audio-only falsifications remain absent from this manifest.

## Executable control architectures

`src/encoder/syncnet_reference.py` adapts the upstream MIT architecture with
compatible weight names. Older weights lack BatchNorm batch counters, which
PyTorch's normal backward-compatible loading initializes; learned tensors are
loaded strictly. The official checkpoint SHA-256 is checked before deriving
the controls. Copyright and upstream attribution are retained in
`third_party/SYNCNET_NOTICE.md`.

The reference visual path evaluates contiguous windows as a temporal sequence.
Because every layer after its first temporal convolution has temporal width
one, this is equivalent to independent five-frame windows in eval mode.
Unit tests compare both paths and reject training-mode BatchNorm. Real-input
preflight checks also compare live embeddings against the earlier cached
reference outputs, retaining floating-point discrepancies rather than claiming
bit-identical neural arithmetic.

The executable bundles are:

| Bundle | Visual branch | Audio branch | Parameters |
| --- | --- | --- | ---: |
| reference | upstream pretrained | upstream pretrained | 13,631,616 |
| hybrid | upstream pretrained | fixed projected student | 8,490,304 |
| compact_initial | original projected student | fixed projected student | 1,029,408 |
| feature_only | adapted projected student | fixed projected student | 1,029,408 |
| feature_and_relation | adapted projected student | fixed projected student | 1,029,408 |

Each bundle contains all weights it needs, normalization and provenance. Running
one bundle does not require the original upstream repository or separate weight
file. The optional MFCC implementation remains a dependency. Pretrained weights
inside the reference/hybrid bundle retain their upstream terms and attribution;
no bundle is committed or redistributed by this repository.

## Reproduction

Use the cache and optional MFCC dependency described in
[LOCAL_ALIGNMENT_PILOT.md](LOCAL_ALIGNMENT_PILOT.md). Then:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. venv/bin/python -u scripts/train_visual_transfer.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. venv/bin/python -u scripts/evaluate_visual_transfer_live.py \
  --data-root ./FakeAV --manifest experiments/manifests/recovery_validation_seed42.csv \
  --adapted-bundle experiments/checkpoints/visual_transfer_v1/feature_only.pt \
  --adapted-bundle experiments/checkpoints/visual_transfer_v1/feature_and_relation.pt
```

The live evaluator decodes each validation video, detects landmarks, builds both
crop formats and computes MFCCs again. All models receive the same preprocessed
source. Identity and manifest checks reject training/test donors or an altered
validation cohort. Pixel and MFCC equality against the cache and neural-feature
errors against the reference are reported. Models are co-resident during this
functional check, so its runtime is not used as a performance comparison.

For a single video:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. venv/bin/python scripts/predict_alignment_bundle.py \
  --bundle experiments/checkpoints/visual_transfer_controls_v1/hybrid.pt \
  --video /path/to/video.mp4 --output experiments/reports/hybrid_prediction.json
```

The output is an experimental continuous distance, not a probability or a
calibrated authenticity verdict. The legacy demo, severity and attribution
paths are not silently replaced by this model.

## Separate timing experiment

After training, live evaluation and tests end, run:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. venv/bin/python -u scripts/benchmark_alignment_bundles.py \
  --video /path/to/an/authentic/validation/clip.mp4 \
  --bundle reference=experiments/checkpoints/visual_transfer_controls_v1/reference.pt \
  --bundle hybrid=experiments/checkpoints/visual_transfer_controls_v1/hybrid.pt \
  --bundle compact_initial=experiments/checkpoints/visual_transfer_controls_v1/compact_initial.pt \
  --bundle feature_only=experiments/checkpoints/visual_transfer_v1/feature_only.pt \
  --bundle feature_and_relation=experiments/checkpoints/visual_transfer_v1/feature_and_relation.pt
```

The tool refuses competing GPU compute processes and measures one model at a
time. Neural timing uses resident inputs, ten warmups and thirty repeats,
including scoring and host results. Warm raw-video timing uses ten repeats of
decode, landmarks, both crop formats, MFCC, transfer and neural scoring, after
the model and detector have loaded. Both full-reference and hybrid models use
the same dense visual implementation, preventing a speed comparison confounded
by different visual execution strategies. This is one validation clip on one
GPU; it does not establish CPU speed, cold-start latency or general throughput.

The full source snapshot can be preserved with
`scripts/snapshot_experiment_sources.py`. Datasets, images, per-video predictions,
caches, snapshots and model bundles remain ignored local artifacts. The prior
pretraining-identity overlap limitation remains unresolved.

## Initialization replications and frozen candidate

`config/hybrid_initialization_replicates_v1.yaml` fixes identity split 42 while
varying initialization/minibatch seeds 42, 52 and 62. Seed 42 reuses the original
checkpoint; 52 and 62 are trained from scratch for the same 2,000 updates using
the original guided objective and identical authentic data. These are not three
independent identity partitions.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. venv/bin/python -u scripts/replicate_hybrid_initializations.py
```

The two new bundles were also evaluated on raw video with
`evaluate_visual_transfer_live.py --adapted-bundle .../hybrid_seed52.pt
--adapted-bundle .../hybrid_seed62.pt --output <fresh-report-path>`.
The raw-video aggregate is AUROC 0.7936 ± 0.0018; the cached aggregate rounds
to 0.7935. All scalar scores and small numerical rank differences are retained.

`config/hybrid_candidate_v1.yaml` pins the first registered seed's executable
bundle and checksum, without selecting the maximum validation AUROC. It remains
an uncalibrated development candidate; external evaluation and pretraining-identity
auditing are pending. The archived source versions for the visual experiment and
the initialization replications are recorded separately.
