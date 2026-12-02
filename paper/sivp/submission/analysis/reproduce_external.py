"""Recompute the published external analysis using numerical scores and NumPy.

No raw dataset, neural-network package, model weights or GPU are needed.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = ["reference", "hybrid_seed42", "hybrid_seed52", "hybrid_seed62"]


def auc(labels, scores):
    """Trapezoidal ROC integration, grouping all tied scores at one threshold."""
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)
    if not np.isfinite(scores).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("nonfinite score or invalid class")
    positive, negative = labels.sum(), (1 - labels).sum()
    if not positive or not negative:
        raise ValueError("both classes are required")
    order = np.argsort(-scores, kind="stable")
    values, classes = scores[order], labels[order]
    ends = np.r_[np.flatnonzero(values[1:] != values[:-1]), len(values) - 1]
    tp = classes.cumsum()[ends]
    fp = ends + 1 - tp
    x, y = np.r_[0., fp / negative], np.r_[0., tp / positive]
    return float(((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2).sum())


def assert_equal(actual, expected, path="summary"):
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise AssertionError(f"different keys at {path}")
        for key in expected:
            assert_equal(actual[key], expected[key], path + "." + key)
    elif isinstance(expected, list):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, err_msg=path)
    elif isinstance(expected, float):
        if abs(actual - expected) > 1e-12:
            raise AssertionError(f"different value at {path}")
    elif actual != expected:
        raise AssertionError(f"different value at {path}")


def main():
    provenance = json.loads((HERE / "score_provenance.json").read_text())
    for name, key in [("external_scores.csv", "score_table_sha256"),
                      ("expected_external_summary.json", "expected_summary_sha256")]:
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != provenance[key]:
            raise ValueError("input checksum differs from score provenance")
    with (HERE / "external_scores.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    labels = np.asarray([int(row["label"]) for row in rows])
    scores = {name: np.asarray([float(row[name]) for row in rows]) for name in MODELS}
    clusters = sorted({row["pair_cluster"] for row in rows})
    if (len(rows), len(clusters), len({row["triplet_id"] for row in rows})) != (960, 16, 320):
        raise ValueError("unexpected score cohort")
    expected = json.loads((HERE / "expected_external_summary.json").read_text())
    draws = np.random.default_rng(expected["bootstrap_seed"]).integers(
        len(clusters), size=(expected["bootstrap_repeats"], len(clusters)))
    subsets = {}
    for quality in ("combined", "higher_quality", "lower_quality"):
        indices = np.asarray([i for i, row in enumerate(rows)
                              if quality == "combined" or row["quality"] in ("original", quality)])
        members = [np.asarray([i for i in indices if rows[i]["pair_cluster"] == cluster]) for cluster in clusters]
        bootstrap = {name: [] for name in MODELS}
        for draw in draws:
            selected = np.concatenate([members[index] for index in draw])
            for name in MODELS:
                bootstrap[name].append(auc(labels[selected], scores[name][selected]))
        points = {name: auc(labels[indices], scores[name][indices]) for name in MODELS}
        subsets[quality] = {"n_real": int((labels[indices] == 0).sum()), "n_fake": int(labels[indices].sum()),
                            "models": {name: {"auroc": points[name], "donor_pair_bootstrap_percentile95":
                                               np.quantile(bootstrap[name], [.025, .975]).tolist()} for name in MODELS},
                            "paired_auroc_difference_vs_reference": {
                                name: {"difference": points[name] - points["reference"],
                                       "donor_pair_bootstrap_percentile95": np.quantile(
                                           np.asarray(bootstrap[name]) - bootstrap["reference"], [.025, .975]).tolist()}
                                for name in MODELS if name != "reference"}}
        print(f"Recomputed {quality}: all four models, 2000 shared donor-pair bootstrap draws", flush=True)
    actual = {**{key: value for key, value in expected.items() if key != "subsets"}, "subsets": subsets}
    assert_equal(actual, expected)
    print("PASS: all AUROCs and paired/unpaired percentile endpoints reproduce within 1e-12.")


if __name__ == "__main__":
    main()
