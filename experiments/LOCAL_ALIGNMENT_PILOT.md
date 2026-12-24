# Local-alignment student pilot

This is an experimental student architecture, distinct from the v1 global
centroid detector. It is not yet connected to the public demo, legacy export
path, severity head or attribution decoder. No final test is read.

## Registered comparison

`config/local_alignment_pilot_v1.yaml` registers 2,000 updates per variant;
`config/local_alignment_budget_v1.yaml` registers a matched 8,000-update budget
ablation. Both use seed 42, batch 32, AdamW LR 0.0003, five candidate lags and
final-step evaluation. No best-validation checkpoint or threshold is selected.
The longer budget was motivated by late learning in training curves, not a
search over validation checkpoints. Both complete budgets must be retained.

The training source partition has 350 authentic videos. MediaPipe did not detect
a face in one video; its exclusion is explicit in the cache index. Both variants
use the same 349 usable authentic videos. The validation partition remains
75 real / 332 fake videos, with source and donor identities confined to validation.
No benchmark deepfake is used for normalization, minibatches or loss targets.

Each sample contains one five-frame video window (25 fps) and five audio windows
from the same clip, at offsets -480, -240, 0, +240, +480 ms. This avoids
cross-identity negatives. Positive labels follow nominal timestamps; natural
recording offsets remain a source of label noise. Inputs are a contextual face
crop at RGB 112 px and 13 MFCC coefficients per 10 ms, standardized using training
statistics only. This intentionally revises the v1 16-frame/log-mel contract.

The student reuses lightweight convolutional stems and Mamba-style reference
blocks, with separate audio/video towers, spatial pooling at 4×4 and GroupNorm.
Unit-normalized 128-D embeddings are aligned by within-clip temporal candidate
cross-entropy. The guided variant adds a fixed-weight directional feature loss
against frozen SyncNet targets using one shared training adapter. The scratch
variant has weight zero. All other architecture, sampling and optimizer settings
match. The directional target loss differs from the reference's raw-distance
score; both raw and normalized pretrained controls are therefore reported.

There are 767,264 inference parameters, plus a 131,072-parameter training-only
adapter. The adapter is discarded by the standalone inference loader. Teacher
weights are never needed to score a video with the trained student. The original
reference's pretraining identities remain unaudited for overlap with FakeAVCeleb;
this limitation also applies to teacher-guided results.

## Reproduction

Use the optional SyncNet source, official weights and isolated MFCC dependency
prepared in [RECOVERY_DIAGNOSTICS.md](RECOVERY_DIAGNOSTICS.md). Then:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. venv/bin/python -u scripts/cache_local_alignment.py \
  --data-root ./FakeAV --manifest experiments/manifests/recovery_validation_seed42.csv
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. venv/bin/python -u scripts/train_local_alignment.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. venv/bin/python -u scripts/train_local_alignment.py \
  --config config/local_alignment_budget_v1.yaml \
  --output experiments/reports/local_alignment_budget_v1 \
  --checkpoints experiments/checkpoints/local_alignment_budget_v1
```

The cache has a versioned preprocessing fingerprint, source-video hashes,
per-tensor artifact hashes, sampled source-frame indices, resampled timestamps,
crop boxes, MFCCs and frozen target embeddings. Its consumer rejects corrupted
artifacts, unknown or overlapping identities, fake training rows, test entries,
duplicate paths and temporal candidates crossing clip boundaries. Cache creation
may resume matching entries; model training refuses existing output paths.

Validation records every video score, the two available manipulation categories,
and an authentic-only ±240 ms temporal diagnostic. The registered clip score is
mean unit-embedding L2 at zero lag on the common interior support; it is not a
probability or a calibrated binary verdict. Both learned models evaluate exactly
the same validation paths. No missing audio-only category is inferred.

For one-video inference without the teacher:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. venv/bin/python scripts/predict_local_alignment.py \
  --video /path/to/video.mp4 \
  --checkpoint experiments/checkpoints/local_alignment_pilot_v1/teacher_guided_seed42.pt \
  --output experiments/reports/local_prediction.json
```

The output contains a continuous score and per-window distances. In a real-video
round trip, raw preprocessing and cached evaluation produced identical scores.
The test used a validation authentic clip, not a final-test video.

## Provenance and measurement limits

Post-hoc latent/projected and modality controls are implemented in
`scripts/audit_local_readouts.py`. The optional `--hybrid` flag pairs a student's
projected tower with cached teacher features. These are later development
diagnostics, not substitutes for the registered latent-space primary outcomes.
They do not establish runtime of an integrated hybrid system. Keep all readouts
and all supplied checkpoints, including unfavorable results.

These exploratory runs were started with new source files in a dirty working
tree. Their source hashes and complete source manifests are retained. Verified
source snapshots preserve the exact bytes listed in each manifest:

```bash
PYTHONPATH=. venv/bin/python scripts/snapshot_experiment_sources.py \
  --report experiments/reports/local_alignment_pilot_v1/protocol.json \
  --output experiments/reports/local_alignment_pilot_v1/source_snapshot.zip
```

Snapshots and caches are local ignored artifacts, including a user's local
configuration referenced by the source manifest. They are not redistributed.
Public evidence contains hashes and aggregate results only. A later confirmatory
campaign must start from a clean frozen commit and independently audited data.

Model timing covers all overlapping windows of one cached 3.2-second/80-frame
clip, with shared frame CNN computation. It excludes model loading, decoding,
landmarks/crop extraction, MFCC calculation and the teacher. CUDA timings use ten
warmups and thirty repetitions after training, with no other GPU compute
processes. One cold-start raw prediction also records elapsed time, but that
functional check ran alongside training and is not a performance benchmark.
