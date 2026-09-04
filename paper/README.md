# Manuscript status

`manuscript.pdf` is an archival pre-campaign snapshot, not a submission-ready
version. Its source is maintained outside this repository.

Before submission, replace or remove the following statements using verified
outputs from the licensed-data campaign:

- 32-test count (the current suite contains 37 tests);
- approximately 1.30 M parameters;
- approximately 14 ms inference latency;
- the warm-start detection, severity and localization table;
- claims that the CI workflow performs a publishable GPU/CPU benchmark;
- any comparison expressed as an order-of-magnitude advantage without matched
  measurements on the same hardware and input protocol.

The final manuscript should report mean and dispersion across seeds 42, 52 and
62, identify the exact commit and dataset manifests, separate preprocessing
latency from model latency, and retain the distinction between synthetic smoke
validation and licensed-dataset evaluation.
