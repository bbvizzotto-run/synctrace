"""
SyncTrace — Contrastive Misalignment Learner (CML)
===================================================
Core scientific module. Learns the distribution of LEGITIMATE lip-speech
synchrony exclusively from authentic videos via a seeded triplet contrastive
objective over pseudo-forgeries with CONTINUOUS severity labels.

Key design:
  - Triplet (anchor, positive, negative) where anchor/positive are
    authentic-augmented views of the same clip and negative is a
    pseudo-forgery whose severity label drives a severity-aware margin.
  - A parallel severity regressor head enables quantifying HOW MUCH a video
    is manipulated (novel contribution), not just binarizing real/fake.
"""

import torch
import torch.nn.functional as F
from torch import nn


class SeverityAwareTripletLoss(nn.Module):
    """Triplet margin loss whose margin scales with forged severity.

    Severe forgeries must be pushed further from the legitimate synchrony
    manifold than subtle ones. Detection still uses calibrated distance to a
    training-only authentic centroid; severity is estimated by a separate
    auxiliary regressor.
    """

    def __init__(self, base_margin: float = 0.3, max_margin: float = 1.2):
        super().__init__()
        self.base_margin = base_margin
        self.max_margin = max_margin

    def forward(self, anchor: torch.Tensor, positive: torch.Tensor,
                negative: torch.Tensor, severity: torch.Tensor) -> torch.Tensor:
        margin = self.margin_for(severity)
        d_pos = F.pairwise_distance(anchor, positive, p=2)
        d_neg = F.pairwise_distance(anchor, negative, p=2)
        return F.relu(d_pos - d_neg + margin).mean()

    def margin_for(self, severity: torch.Tensor) -> torch.Tensor:
        return self.base_margin + (
            self.max_margin - self.base_margin) * severity


class SeverityRegressor(nn.Module):
    """Maps contrastive embeddings to a severity score in [0, 1]."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(embed_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ContrastiveMisalignmentLearner(nn.Module):
    """CML: contrastive encoder wrapper + triplet loss + severity head.

    Takes fused audio-visual embeddings from the SyncEncoder and organizes
    them into a legitimacy manifold. Downstream consumers (the classifier,
    the attribution engine) operate on distances inside this manifold.
    """

    def __init__(self, encoder: nn.Module, embed_dim: int = 256,
                 projection_dim: int = 128, base_margin: float = 0.3,
                 max_margin: float = 1.2, severity_weight: float = 0.5,
                 manifold_weight: float = 1.0,
                 compactness_weight: float = 0.1,
                 view_encoding: str = "separate"):
        super().__init__()
        if not 0.0 <= base_margin <= max_margin:
            raise ValueError("expected 0 <= base_margin <= max_margin")
        if severity_weight < 0.0:
            raise ValueError("severity_weight must be non-negative")
        if manifold_weight < 0.0 or compactness_weight < 0.0:
            raise ValueError("manifold weights must be non-negative")
        if view_encoding not in {"separate", "joint"}:
            raise ValueError("view_encoding must be 'separate' or 'joint'")
        self.view_encoding = view_encoding
        self.encoder = encoder  # SyncEncoder (Mamba-Attention hybrid)
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, projection_dim),
            nn.GELU(),
            nn.Linear(projection_dim, projection_dim),
        )
        self.severity_head = SeverityRegressor(projection_dim)
        self.triplet_loss = SeverityAwareTripletLoss(base_margin, max_margin)
        self.severity_weight = severity_weight
        self.manifold_weight = manifold_weight
        self.compactness_weight = compactness_weight

    def encode(self, audio: torch.Tensor, video: torch.Tensor) -> torch.Tensor:
        fused = self.encoder(audio, video)          # (B, embed_dim)
        return F.normalize(self.projector(fused), dim=-1)

    def severity_score(self, audio: torch.Tensor,
                       video: torch.Tensor) -> torch.Tensor:
        """Return the complementary learned severity estimate in [0, 1]."""
        return self.severity_head(self.encode(audio, video))

    def forward(self, anchor_a, anchor_v, pos_a, pos_v, neg_a, neg_v,
                severity: torch.Tensor) -> dict:
        if self.view_encoding == "joint":
            # Diagnostic alternative: BatchNorm sees all classes together,
            # rather than updating its moments on each view sequentially.
            sizes = (len(anchor_a), len(pos_a), len(neg_a))
            if len(set(sizes)) != 1:
                raise ValueError("triplet views must have equal batch sizes")
            z_anchor, z_pos, z_neg = self.encode(
                torch.cat([anchor_a, pos_a, neg_a]),
                torch.cat([anchor_v, pos_v, neg_v])).split(sizes)
        else:
            z_anchor = self.encode(anchor_a, anchor_v)
            z_pos = self.encode(pos_a, pos_v)
            z_neg = self.encode(neg_a, neg_v)

        paired_triplet_loss = self.triplet_loss(
            z_anchor, z_pos, z_neg, severity)
        authentic_embeddings = torch.cat([z_anchor, z_pos], dim=0)
        authentic_center = F.normalize(
            authentic_embeddings.mean(dim=0), dim=0).detach()
        center_for_authentic = authentic_center.unsqueeze(0).expand_as(
            authentic_embeddings)
        compactness_loss = F.pairwise_distance(
            authentic_embeddings, center_for_authentic, p=2).square().mean()
        center_for_anchor = authentic_center.unsqueeze(0).expand_as(z_anchor)
        authentic_radius = F.pairwise_distance(
            z_anchor, center_for_anchor, p=2)
        pseudo_radius = F.pairwise_distance(
            z_neg, center_for_anchor, p=2)
        manifold_separation_loss = F.relu(
            authentic_radius - pseudo_radius +
            self.triplet_loss.margin_for(severity)).mean()
        loss_contrast = (
            paired_triplet_loss +
            self.manifold_weight * manifold_separation_loss +
            self.compactness_weight * compactness_loss)
        authentic_anchor_pred = self.severity_head(z_anchor)
        authentic_positive_pred = self.severity_head(z_pos)
        severity_pred = self.severity_head(z_neg)
        authentic_target = torch.zeros_like(severity)
        authentic_loss = 0.5 * (
            F.mse_loss(authentic_anchor_pred, authentic_target) +
            F.mse_loss(authentic_positive_pred, authentic_target))
        forged_loss = F.mse_loss(severity_pred, severity)
        # Balance authentic and pseudo-forged supervision. The previous
        # implementation trained the head only on positive severities, while
        # deployment thresholded an unrelated distance-to-centroid score.
        loss_severity = 0.5 * (authentic_loss + forged_loss)

        anomaly_score = pseudo_radius.detach()
        return {
            "loss": loss_contrast + self.severity_weight * loss_severity,
            "loss_contrastive": loss_contrast.detach(),
            "loss_paired_triplet": paired_triplet_loss.detach(),
            "loss_manifold_separation": manifold_separation_loss.detach(),
            "loss_authentic_compactness": compactness_loss.detach(),
            "loss_severity": loss_severity.detach(),
            "anomaly_score": anomaly_score,
            "severity_pred": severity_pred.detach(),
            "authentic_severity_pred": (
                0.5 * (authentic_anchor_pred + authentic_positive_pred)).detach(),
            "anomaly_direction": z_neg - center_for_anchor,
        }
