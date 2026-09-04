"""Tests that training, calibration and deployment share one score."""

import torch
import torch.nn.functional as F
from torch import nn

from src.cml.contrastive_misalignment_learner import (
    ContrastiveMisalignmentLearner,
)
from src.engine.train import _calibrate_threshold


class _IdentityEncoder(nn.Module):
    def forward(self, audio, _video):
        return audio


def test_severity_loss_supervises_authentic_and_forged_embeddings():
    model = ContrastiveMisalignmentLearner(
        _IdentityEncoder(), embed_dim=4, projection_dim=4,
        base_margin=0.0, max_margin=0.0)
    model.eval()
    anchor = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    positive = torch.tensor([[0.9, 0.1, 0.0, 0.0]])
    negative = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    video = torch.empty(1)
    severity = torch.tensor([0.8])

    output = model(
        anchor, video, positive, video, negative, video, severity)

    with torch.no_grad():
        anchor_pred = model.severity_head(model.encode(anchor, video))
        positive_pred = model.severity_head(model.encode(positive, video))
        forged_pred = model.severity_head(model.encode(negative, video))
        authentic_loss = 0.5 * (
            F.mse_loss(anchor_pred, torch.zeros_like(severity)) +
            F.mse_loss(positive_pred, torch.zeros_like(severity)))
        expected = 0.5 * (
            authentic_loss + F.mse_loss(forged_pred, severity))
    assert torch.allclose(output["loss_severity"], expected)
    assert torch.allclose(output["anomaly_score"], output["severity_pred"])


class _ScoreModel:
    def eval(self):
        return self

    @staticmethod
    def encode(audio, _video):
        return audio

    @staticmethod
    def severity_head(embedding):
        return embedding.squeeze(-1)


def test_calibration_thresholds_the_trained_severity_score():
    loader = [{
        "anchor_a": torch.tensor([[0.10], [0.20], [0.30]]),
        "anchor_v": torch.empty(3, 0),
        "neg_a": torch.tensor([[0.70], [0.80], [0.90]]),
        "neg_v": torch.empty(3, 0),
    }]

    threshold, balanced_accuracy, diagnostics = _calibrate_threshold(
        _ScoreModel(), loader, torch.device("cpu"))

    assert 0.30 < threshold < 0.70
    assert balanced_accuracy == 1.0
    assert diagnostics["auroc"] == 1.0
    assert diagnostics["pseudo_score_mean"] > diagnostics["real_score_mean"]
