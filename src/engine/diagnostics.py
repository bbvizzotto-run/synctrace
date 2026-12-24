"""Train-only embedding probes for controlled learning diagnostics.

Scores increase towards the pseudo-forged class. Probe hyperparameters are
fixed before validation; no benchmark deepfake labels are accepted here.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.engine.metrics import auroc_from_scores


def embedding_geometry(embeddings: torch.Tensor) -> dict:
    values = embeddings.detach().double().cpu()
    if values.ndim != 2 or values.shape[0] < 2 or not torch.isfinite(values).all():
        raise ValueError("geometry requires at least two finite embedding rows")
    centered = values - values.mean(0)
    singular = torch.linalg.svdvals(centered)
    energy = singular.square()
    probabilities = energy / energy.sum().clamp_min(1e-30)
    positive = probabilities[probabilities > 0]
    effective_rank = float((-positive * positive.log()).sum().exp()) if len(positive) else 0.0
    normalized = F.normalize(values, dim=-1)
    similarity = normalized @ normalized.T
    off_diagonal = ~torch.eye(len(values), dtype=torch.bool)
    return {
        "n": len(values), "dimension": values.shape[1],
        "mean_coordinate_variance": float(centered.square().mean()),
        "effective_covariance_rank": effective_rank,
        "mean_off_diagonal_cosine": float(similarity[off_diagonal].mean()),
        "centroid_norm": float(values.mean(0).norm()),
    }


class FrozenEmbeddingProbes:
    """Centroid, 5-NN, shrinkage distance and a regularized linear probe.

    Authentic reference and all learned coefficients use training rows only.
    The caller is responsible for separating identities before fitting.
    """

    def __init__(self, authentic: torch.Tensor, pseudo: torch.Tensor):
        real, fake = authentic.detach().double().cpu(), pseudo.detach().double().cpu()
        if (real.ndim != 2 or fake.ndim != 2 or real.shape != fake.shape
                or len(real) < 2 or not torch.isfinite(real).all()
                or not torch.isfinite(fake).all()):
            raise ValueError("probes require matching finite authentic/pseudo matrices, n >= 2")
        self.authentic = real
        self.centroid = F.normalize(real.mean(0), dim=0)
        self.mean = real.mean(0)
        centered = real - self.mean
        covariance = centered.T @ centered / (len(real) - 1)
        dimension = real.shape[1]
        scale = covariance.trace() / dimension
        self.covariance = (0.9 * covariance +
                           (0.1 * scale + 1e-6) * torch.eye(dimension, dtype=torch.double))
        # Balanced classes; fixed L2 penalty. No validation-based tuning.
        features = torch.cat([real, fake])
        target = torch.cat([torch.zeros(len(real)), torch.ones(len(fake))]).double()
        self.weight = torch.zeros(dimension, dtype=torch.double, requires_grad=True)
        self.bias = torch.zeros((), dtype=torch.double, requires_grad=True)
        optimizer = torch.optim.LBFGS([self.weight, self.bias], max_iter=100,
                                      tolerance_grad=1e-9, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(features @ self.weight + self.bias, target)
            loss = loss + 0.001 * self.weight.square().sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        self.weight = self.weight.detach()
        self.bias = self.bias.detach()

    def scores(self, embeddings: torch.Tensor) -> dict[str, torch.Tensor]:
        values = embeddings.detach().double().cpu()
        if values.ndim != 2 or values.shape[1] != self.authentic.shape[1] or not torch.isfinite(values).all():
            raise ValueError("invalid query embeddings")
        centered = values - self.mean
        return {
            "train_subset_normalized_centroid": (values - self.centroid).norm(dim=-1),
            "train_authentic_5nn": torch.cdist(values, self.authentic).topk(
                min(5, len(self.authentic)), largest=False).values.mean(-1),
            "train_authentic_shrinkage_mahalanobis": (
                centered * torch.linalg.solve(self.covariance, centered.T).T).sum(-1),
            "train_pseudo_linear_logit": values @ self.weight + self.bias,
        }


def separation_metrics(real: torch.Tensor, pseudo: torch.Tensor,
                       authentic_center: torch.Tensor | None = None) -> dict:
    real, pseudo = real.detach().cpu(), pseudo.detach().cpu()
    center = (F.normalize(real.mean(0), dim=0) if authentic_center is None
              else authentic_center.detach().cpu())
    real_radius = (real - center).norm(dim=-1)
    fake_radius = (pseudo - center).norm(dim=-1)
    return {
        "auroc": auroc_from_scores([fake_radius], [real_radius]),
        "real_radius_mean": float(real_radius.mean()),
        "pseudo_radius_mean": float(fake_radius.mean()),
        "paired_distance_mean": float((real - pseudo).norm(dim=-1).mean()),
        "authentic_geometry": embedding_geometry(real),
        "pseudo_geometry": embedding_geometry(pseudo),
    }
