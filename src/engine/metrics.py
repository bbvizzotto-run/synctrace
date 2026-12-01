"""Binary ranking metrics with grouped ties and O(n log n) memory-safe sorting."""

import torch

METRICS_VERSION = "binary_grouped_ties_v1"


def binary_curve(positives: list, negatives: list):
    """Return FPR, TPR and >= decision thresholds, grouping equal scores.

    Thresholds lie between distinct scores so calibration never depends on
    the arbitrary ordering of examples with equal scores. Both classes are
    required; NaN/Inf predictions are rejected rather than silently ranked.
    """
    if not positives or not negatives:
        raise ValueError("binary metrics require both positive and negative scores")
    pos = torch.cat([s.detach().flatten().cpu().double() for s in positives])
    neg = torch.cat([s.detach().flatten().cpu().double() for s in negatives])
    if not pos.numel() or not neg.numel():
        raise ValueError("binary metrics require both positive and negative scores")
    scores = torch.cat([pos, neg])
    if not torch.isfinite(scores).all():
        raise ValueError("binary scores must be finite")
    labels = torch.cat([torch.ones_like(pos), torch.zeros_like(neg)])
    order = scores.argsort(descending=True)
    scores, labels = scores[order], labels[order]
    last = torch.cat([scores[:-1] != scores[1:], torch.tensor([True])])
    ends = last.nonzero().flatten()
    tp = labels.cumsum(0)[ends]
    fp = (ends + 1).double() - tp
    unique = scores[ends]
    thresholds = unique.clone()
    thresholds[:-1] = unique[:-1] / 2 + unique[1:] / 2
    epsilon = torch.finfo(torch.float32).eps * max(1.0, float(unique.abs().max())) * 4
    thresholds[-1] = unique[-1] - epsilon
    above = unique[0] + epsilon
    zero = torch.zeros(1, dtype=torch.float64)
    return (torch.cat([zero, fp / neg.numel()]),
            torch.cat([zero, tp / pos.numel()]),
            torch.cat([above.reshape(1), thresholds]))


def auroc_from_scores(positives: list, negatives: list) -> float:
    fpr, tpr, _ = binary_curve(positives, negatives)
    return float(torch.trapezoid(tpr, fpr))


def average_precision(positives: list, negatives: list) -> float:
    fpr, recall, _ = binary_curve(positives, negatives)
    n_pos = sum(s.numel() for s in positives)
    n_neg = sum(s.numel() for s in negatives)
    tp, fp = recall[1:] * n_pos, fpr[1:] * n_neg
    precision = tp / (tp + fp)
    return float(((recall[1:] - recall[:-1]) * precision).sum())


def eer_from_scores(positives: list, negatives: list, n_thr: int = 400) -> float:
    """Interpolated ROC crossing; n_thr retained for API compatibility."""
    fpr, tpr, _ = binary_curve(positives, negatives)
    fnr = 1 - tpr
    difference = fpr - fnr
    right = int((difference >= 0).nonzero()[0])
    if difference[right] == 0:
        return float(fpr[right])
    left = right - 1
    fraction = -difference[left] / (difference[right] - difference[left])
    return float(fpr[left] + fraction * (fpr[right] - fpr[left]))
