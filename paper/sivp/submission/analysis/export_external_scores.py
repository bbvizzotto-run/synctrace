"""Export numerical benchmark outputs, without media paths or identity mapping.

Run locally against the already completed, hash-pinned report. This never
loads a model, changes a score, selects a seed or performs new inference.
Opaque record labels are bookkeeping labels, not a claim of anonymization.
"""

import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
MODELS = ["reference", "hybrid_seed42", "hybrid_seed52", "hybrid_seed62"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    evidence = ROOT / "experiments/results/external_timit_20261202.json"
    original = ROOT / "experiments/reports/external_timit_v1.json"
    reference = json.loads(evidence.read_text())
    if sha256(original) != reference["report_sha256"]:
        raise ValueError("original external report no longer matches committed evidence")
    report = json.loads(original.read_text())
    rows = report["predictions"]
    if len(rows) != 960 or report["excluded"] or report["n_complete_triplets"] != 320:
        raise ValueError("unexpected original cohort coverage")
    pairs = {name: f"C{index:02d}" for index, name in enumerate(sorted({row["pair_cluster"] for row in rows}))}
    subjects = {name: f"S{index:02d}" for index, name in enumerate(sorted({row["subject"] for row in rows}))}
    triplets = {}
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=["record_id", "triplet_id", "source_group", "pair_cluster",
                                             "quality", "label", *MODELS], lineterminator="\n")
    writer.writeheader()
    for index, row in enumerate(rows):
        key = row["subject"], row["utterance"]
        if key not in triplets:
            triplets[key] = f"T{len(triplets):03d}"
        writer.writerow({"record_id": f"R{index:03d}", "triplet_id": triplets[key],
                         "source_group": subjects[row["subject"]], "pair_cluster": pairs[row["pair_cluster"]],
                         "quality": row["quality"], "label": row["label"], **row["scores"]})
    data = output.getvalue().encode()
    path = HERE / "external_scores.csv"
    if path.exists() and path.read_bytes() != data:
        raise ValueError("preserve existing score tables with different contents")
    path.write_bytes(data)
    (HERE / "expected_external_summary.json").write_text(json.dumps(reference["summary"], indent=2) + "\n")
    metadata = {"status": "derived_numerical_outputs_no_new_model_inference", "rows": len(rows),
                "triplets": len(triplets), "source_groups": len(subjects), "donor_pair_clusters": len(pairs),
                "score_table_sha256": sha256(path), "original_report_sha256": sha256(original),
                "committed_evidence_sha256": sha256(evidence),
                "expected_summary_sha256": sha256(HERE / "expected_external_summary.json"),
                "identity_mapping_distributed": False, "raw_media_distributed": False,
                "record_labels": "opaque_bookkeeping_labels_not_a_guarantee_of_anonymization",
                "scope": "all_four_frozen_models_all_960_records_no_target_selection"}
    (HERE / "score_provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
