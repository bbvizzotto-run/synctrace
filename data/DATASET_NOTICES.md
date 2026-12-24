# Dataset Notices

## VidTIMIT

The `data/raw/vidtimit` directory is reserved for the publicly accessible VidTIMIT source. Distribution and research usage are governed by the conditions published by the dataset maintainer at https://conradsanderson.id.au/vidtimit/. Any resulting publication must cite Sanderson and Lovell, *Multi-Region Probabilistic Histograms for Robust and Scalable Identity Inference* (LNCS 5558, 2009).

## FakeAVCeleb and LipSyncTIMIT

Do not place, mirror, redistribute, or commit either dataset to this repository. Both complete datasets require acceptance of a maintainer-controlled request process. Local paths for datasets obtained under those approvals must be supplied through configuration or environment variables and remain excluded from Git.

## Paired DeepfakeTIMIT / VidTIMIT diagnostic

The complementary diagnostic uses official DeepfakeTIMIT (https://zenodo.org/records/4068245) and selected matching VidTIMIT members (https://zenodo.org/records/158963), stored locally under `data/raw/external_timit/`. The Zenodo records state CC BY-NC-ND 4.0. Preserve the original publisher notices and documentation. Cite Korshunov and Marcel, *DeepFakes: a New Threat to Face Recognition? Assessment and Detection* (Idiap-RR-18-2018), and Sanderson and Lovell (2009). The repository's MIT licence does not cover these media. Do not commit or redistribute videos, audio, JPEGs, or derived face crops. Archive integrity and selected-member checks do not establish independent human identities across datasets or pretrained models.
