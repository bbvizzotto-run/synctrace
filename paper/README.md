# Manuscript status — 1 December 2026

The supplied `synctrace_latex_overleaf(2)(1).zip` was checked and imported into
`latex_original_20261201/`. That ignored directory preserves the original source,
PDF, figures and import hashes. The existing `manuscript.pdf` is also archival.
Neither PDF is ready for submission.

The target is Signal, Image and Video Processing (SIVP, Springer), with the
subscription publication route previously selected by the authors. Author names,
emails and UNIPAMPA affiliation are recorded in `sivp/author_metadata.json` and
`sivp/authors.tex`. The SKKU team supplied dataset material; it is not the authors'
affiliation. Author order follows the list provided by the user and remains
subject to normal final author review.

The completed campaign contains 24 runs: five SyncTrace variants and three
architecture controls, each with seeds 42, 52 and 62. Full SyncTrace obtained
AUROC 0.4503 ± 0.0268. The evidence does not support the original manuscript's
claims of competitive detection, superior efficiency or validated generalization.
The three controls use the same learning objective; they are not reproductions
of published state-of-the-art methods.

Read [the manuscript review](sivp/REVISAO_MANUSCRITO.md) and
[the completed-campaign assessment](../PENDENCIAS_SIVP_20261201.md) before editing
the article. Machine-readable evidence is in
`../experiments/results/sivp_v1_completed_evidence.json`.

The external dataset remains unavailable. Cross-dataset evaluation code and an
identity-audit contract exist on PR #2, but no external performance was measured.
No LaTeX compiler is currently installed. A rewritten source and a successfully
compiled PDF are still required after the scientific scope has been resolved.
