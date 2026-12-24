# Numerical companion: external diagnostic

This package reproduces the existing external statistics without videos,
checkpoints, PyTorch, face detectors, or a GPU. It contains all 960 numerical
records from all four frozen models, not a selected subset.

```bash
python -m pip install numpy
python reproduce_external.py
```

The reference environment used NumPy 1.26.4. The script verifies checksums,
recalculates 12 AUROCs, percentile intervals and nine paired differences using
2,000 shared donor-pair resamples (seed 20261201), and compares all values with
the original summary at absolute tolerance 1e-12.

`record_id`, `triplet_id`, `source_group`, and `pair_cluster` are opaque
bookkeeping labels. The label-to-original-media mapping is not supplied.
These labels are not a guarantee of anonymization. No original paths, names,
bounding boxes, crops, audio, video, or model weights are included.

`score_provenance.json` binds the CSV to the original report and committed
evidence by SHA-256. `export_external_scores.py` is the local export procedure;
it requires the original, ignored report and is not needed for reproduction.
The CSV is a derived numerical result, not a distribution of the source datasets.
Their original terms remain applicable to any separate use of the media.

This remains an exploratory face-swap diagnostic. It does not establish
independent pretraining identities, remove JPEG/H.264 confounding, or replace
evaluation on an audio-manipulation/lip-sync benchmark.
