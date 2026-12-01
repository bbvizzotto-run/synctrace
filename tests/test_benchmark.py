"""Unit tests for the benchmark metric helpers."""

import pytest
import torch

from src.engine.benchmark import auroc_from_scores, average_precision, eer_from_scores


def test_eer_perfect_separation():
    pos = [torch.tensor([0.9, 0.95])]
    neg = [torch.tensor([0.1, 0.05])]
    assert eer_from_scores(pos, neg) < 1e-9


def test_eer_reports_error_rate_not_crossing_gap():
    pos = [torch.tensor([0.1, 0.2, 0.3, 0.4])]
    neg = [torch.tensor([0.1, 0.2, 0.3, 0.4])]
    assert eer_from_scores(pos, neg) == 0.5


def test_auroc_perfect():
    pos = [torch.tensor([0.9, 0.8])]
    neg = [torch.tensor([0.2, 0.1])]
    assert auroc_from_scores(pos, neg) == 1.0


def test_average_precision_monotonic():
    # good positives clearly above all negatives; bad positives interleaved
    pos_good = [torch.tensor([0.9, 0.85, 0.8, 0.75])]
    pos_bad = [torch.tensor([0.12, 0.06, 0.16, 0.09])]
    neg = [torch.tensor([0.1, 0.05, 0.15, 0.08])]
    assert average_precision(pos_good, neg) > average_precision(pos_bad, neg)


def test_tied_scores_are_indistinguishable():
    pos, neg = [torch.tensor([0.5])], [torch.tensor([0.5])]
    assert average_precision(pos, neg) == 0.5
    assert auroc_from_scores(pos, neg) == 0.5
    assert eer_from_scores(pos, neg) == 0.5


def test_average_precision_groups_partial_ties_and_ignores_order():
    pos = [torch.tensor([0.9, 0.5])]
    neg = [torch.tensor([0.5, 0.1])]
    expected = (1 + 2 / 3) / 2
    assert average_precision(pos, neg) == pytest.approx(expected)
    assert average_precision([pos[0].flip(0)], [neg[0].flip(0)]) == pytest.approx(expected)


def test_ranking_metrics_reject_nonfinite_scores():
    for metric in (average_precision, auroc_from_scores, eer_from_scores):
        with pytest.raises(ValueError, match="finite"):
            metric([torch.tensor([float('nan')])], [torch.tensor([0.0])])


def test_auroc_large_tied_input_does_not_require_pairwise_matrix():
    assert auroc_from_scores([torch.ones(20000)], [torch.ones(20000)]) == 0.5
