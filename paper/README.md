# Manuscript status — 1 December 2026

**Submission preparation, 2 December:** a clean
[submission candidate and supplements](sivp/submission/README.md) now accompany
the review draft. See the [submission assessment](../ENCAMINHAMENTOS_SUBMISSAO_SIVP_20261202.md)
for completed checks, recorded coauthor approval and upload instructions.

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

On 2 December, the complementary paired DeepfakeTIMIT/VidTIMIT diagnostic
finished with 960 inputs and no exclusions. The preregistered hybrid seed 42
obtained combined AUROC 0.6397 versus reference 0.6684. This is exploratory:
cross-dataset/pretraining identity overlap and visual encoding confounds remain
unresolved. It is not AV-LipSync-TIMIT, which remains unavailable. Read
[the external results](../RESULTADOS_EXTERNOS_20261202.md) before interpreting it.

Local pdfLaTeX / TeX Live 2026 now compiles the official two-column template;
see [build instructions](sivp/COMPILACAO.md). The complete revised manuscript is
available as [LaTeX](sivp/revised/main.tex) and a
[nine-page review PDF](sivp/revised/manuscript_draft.pdf), with generated assets
and a [review checklist](sivp/revised/REVISAO_FINAL.md).
The supported scope is an empirical study
of synthetic-supervision limitations and asymmetric-compression tradeoffs,
not the original claim of competitive detection. Author declarations were
supplied on 2 December: Bruno corresponds and contributed concept/software;
Mauro provided analytical/mathematical review and Ricardo general manuscript
review; no funding or conflicts, with acknowledgement to UNIPAMPA.
Coauthor approval was reported by the user on 2 December and recorded with
artifact hashes in `sivp/submission/approval_manifest.json`; journal upload is
still pending. Current requirements and the subscription route without
APC are recorded in [the SIVP checklist](sivp/REQUISITOS_SIVP_20261201.md).
