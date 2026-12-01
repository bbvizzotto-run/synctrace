# Learning recovery diagnostics

These commands investigate the negative SIVP v1 result. They are development
experiments, not a new confirmed benchmark. None reads the seed-42 test clips.
Outputs refuse to replace an existing report; use a new output path for a
different protocol. Keep the reports and their original source hashes.

## Fixed examples and frozen embedding probes

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. venv/bin/python -u scripts/diagnose_learning.py \
  --data-root ./FakeAV --device cuda
```

Reconstructs and verifies the original checkpoint split; selects 64 train clips
and 75 validation clips using the recorded seed. Recipes stay at epoch zero and
authentic augmentation is disabled: the positive equals the anchor. This is a
deliberately simple memorization control, not the original dynamic training
protocol. The encoder is initially frozen to compare train-fitted centroid,
5-NN, shrinkage Mahalanobis and a fixed-penalty linear classifier. No validation
data fits their coefficients. The historical full-training centroid is also
measured as a consistency check.

Three identically initialized models then learn the first 16 fixed training
examples for 300 updates: original severity objective; zero severity weight;
zero severity weight with BatchNorm buffers fixed. Attribution is omitted because
its detached loss cannot change detector gradients. Reports distinguish training
and inference modes and restore running buffers after each diagnostic read.

## Normalization hypothesis on other identities

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. venv/bin/python -u scripts/diagnose_learning.py \
  --data-root ./FakeAV --device cuda --normalization-pilot \
  --steps 400 --measure-every 100 \
  --output experiments/reports/recovery_normalization_pilot_seed42.json
```

Fits all 64 fixed training examples and evaluates the same 75 validation
identities. The three conditions keep the original severity weight and differ
only in BatchNorm handling: separate passes, joint views in one pass, or fixed
buffers. The final step is declared in advance; the best validation step is not
selected. `contrastive.view_encoding: joint` is an opt-in experimental switch;
the default remains `separate` and old state dictionaries are compatible.

The pilot did not establish a correction: final validation pseudo-AUROC was
0.5408, 0.4805 and 0.5470 respectively. Do not promote the joint mode into the
production configuration based on the small-set training-mode result.

## Optional pretrained synchrony reference

SyncNet is obtained separately from its authors; its source and weights are not
vendored or redistributed by this project. Keep the upstream MIT notice and
cite Chung and Zisserman, *Out of time: automated lip sync in the wild* (2016).
[Official code](https://github.com/joonson/syncnet_python).

The checked source commit was `907c0b579c2e2d83f0eae1b2ac9e720cde4e5623`.
Its dependency is installed into an isolated directory, without upgrading the
main environment:

```bash
git clone https://github.com/joonson/syncnet_python.git experiments/workspaces/syncnet_reference
git -C experiments/workspaces/syncnet_reference checkout 907c0b579c2e2d83f0eae1b2ac9e720cde4e5623
venv/bin/python -m pip install --no-deps --target experiments/workspaces/syncnet_dependencies python_speech_features==0.6
mkdir -p experiments/workspaces/syncnet_reference/data
curl --fail --location --output experiments/workspaces/syncnet_reference/data/syncnet_v2.model \
  https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model
```

The official example returned offset 3 frames, minimum distance 5.358 and
confidence 10.081, close to the upstream documented 3 / 5.353 / 10.021. Do not
interpret small numerical differences as a detection benchmark.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. venv/bin/python -u scripts/diagnose_pretrained_sync.py \
  --data-root ./FakeAV
```

This uses 16 authentic train clips and 32 authentic validation clips, without
training. It compares whole frames and contextual face crops at 25 fps / 224 px,
with upstream BGR pixel scaling and PCM-int16 MFCCs. Face boxes use the median
of MediaPipe detections, not the original S3FD tracking pipeline. Nominal frame
rates are resampled by timestamp; this is not a general VFR decoding contract.
The validation inputs included nominal 25 and 29.97 fps videos.

The lag probe compares audio/video feature windows at nominal alignment and
±240 ms on identical interior video timestamps. It does not blend or circularly
roll waveforms, and no zero-padded boundary features enter the distance profile.
This differs from the original SyncTrace pseudoforgery task. Its AUROC cannot be
used as a matched performance comparison against the v1 detector.

Pretraining identities have not been audited for overlap with FakeAVCeleb.
These results are representation diagnostics and cannot establish identity-
independent or cross-dataset generalization.

## Real deepfakes restricted to development validation

```bash
PYTHONPATH=. venv/bin/python scripts/build_fakeavceleb_manifest.py \
  --data-root ./FakeAV --checkpoint experiments/checkpoints/synctrace_sivp_v1/best_seed42.pt \
  --split val --output experiments/manifests/recovery_validation_seed42.csv
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. venv/bin/python -u scripts/evaluate_pretrained_validation.py \
  --data-root ./FakeAV --manifest experiments/manifests/recovery_validation_seed42.csv
```

The builder consolidates duplicate paths before checking all source/donor IDs.
The evaluator rejects train/test donors or missing identity provenance. Its
predeclared score is mean zero-lag SyncNet L2 distance on common interior windows,
using the contextual face crop. There is no model fitting, threshold search,
score inversion or candidate selection inside this evaluation. Subgroup reports
separate the available manipulation types, and face-detection exclusions remain
explicit. Reading validation fake labels makes this a development evaluation;
it must not be reported as a final test or as proof that no fake labels were
used anywhere in method development.

For the same-manifest historical SyncTrace comparison:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. venv/bin/python -u scripts/evaluate_synctrace_validation.py \
  --data-root ./FakeAV --manifest experiments/manifests/recovery_validation_seed42.csv
```

The completed validation comparison was 0.4363 AUROC for frozen SyncTrace and
0.8166 for the adapted pretrained SyncNet score on identical 75 real / 332 fake
paths. This does not identify which of architecture, pretraining, preprocessing
and score caused the difference. It is not a result for a revised SyncTrace.
