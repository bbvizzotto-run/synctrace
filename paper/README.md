# Manuscript status

`manuscript.pdf` is an archival pre-campaign snapshot, not a submission-ready
version. Its source is maintained outside this repository.

Before submission, replace or remove the following statements using verified
outputs from the licensed-data campaign:

- historical test counts (the current suite contains 76 tests);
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

The confirmed target is Signal, Image and Video Processing (SIVP, Springer),
using the subscription route without APC. The author is affiliated with
Universidade Federal do Pampa (UNIPAMPA), Brazil. Replace the placeholder
Independent Research affiliation and user@example.com contact in the source.
The SKKU team supplied dataset material; cite the official dataset papers
and acknowledge the actual contribution without assigning the author a SKKU
affiliation.

The author will download the LaTeX source from Prism into this project.
Article writing/revision follows the validated campaign, not the historical
v3 test result of AUROC 0.5204. The full AV-LipSync-TIMIT dataset is currently
unavailable; cross-dataset claims remain unsupported.

The final text must distinguish decoder localization from the Grad-CAM maps
shown in the demo, limit audio claims to the available modality targets, and
state profiler/latency measurement scopes. Current ONNX exports use opset 18.
