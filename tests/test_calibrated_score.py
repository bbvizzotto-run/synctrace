"""Tests that manifold training, calibration and deployment share one score."""

import torch
import torch.nn.functional as F
from torch import nn

from src.cml.contrastive_misalignment_learner import (
    ContrastiveMisalignmentLearner,
)
from src.engine.train import _calibrate_threshold, _clip_task_gradients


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
    with torch.no_grad():
        anchor_z = model.encode(anchor, video)
        positive_z = model.encode(positive, video)
        negative_z = model.encode(negative, video)
        center = F.normalize(
            torch.cat([anchor_z, positive_z]).mean(dim=0), dim=0)
        expected_anomaly = F.pairwise_distance(
            negative_z, center.unsqueeze(0))
    assert torch.allclose(output["anomaly_score"], expected_anomaly)


def test_manifold_loss_penalizes_nearby_pseudo_forgery_more():
    model = ContrastiveMisalignmentLearner(
        _IdentityEncoder(), embed_dim=2, projection_dim=2,
        base_margin=0.3, max_margin=1.2)
    model.projector = nn.Identity()
    model.eval()
    authentic = torch.tensor([[1.0, 0.0], [0.98, 0.02]])
    near = torch.tensor([[0.90, 0.10], [0.85, 0.15]])
    far = torch.tensor([[-1.0, 0.0], [-0.98, -0.02]])
    video = torch.empty(1)
    severity = torch.ones(2)

    near_output = model(
        authentic, video, authentic, video, near, video, severity)
    far_output = model(
        authentic, video, authentic, video, far, video, severity)

    assert (near_output["loss_manifold_separation"] >
            far_output["loss_manifold_separation"])


class _EmbeddingModel:
    def eval(self):
        return self

    @staticmethod
    def encode(audio, _video):
        return audio

def test_calibration_thresholds_distance_to_authentic_reference():
    loader = [{
        "anchor_a": torch.tensor([[0.10], [0.20], [0.30]]),
        "anchor_v": torch.empty(3, 0),
        "neg_a": torch.tensor([[0.70], [0.80], [0.90]]),
        "neg_v": torch.empty(3, 0),
    }]

    threshold, balanced_accuracy, diagnostics = _calibrate_threshold(
        _EmbeddingModel(), loader, torch.tensor([0.0]), torch.device("cpu"))

    assert 0.30 < threshold < 0.70
    assert balanced_accuracy == 1.0
    assert diagnostics["auroc"] == 1.0
    assert diagnostics["pseudo_score_mean"] > diagnostics["real_score_mean"]


def test_calibration_all_ties_has_reproducible_balanced_accuracy():
    loader = [{"anchor_a": torch.ones(2, 1), "anchor_v": torch.empty(2, 0),
               "neg_a": torch.ones(2, 1), "neg_v": torch.empty(2, 0)}]
    threshold, accuracy, diagnostics = _calibrate_threshold(
        _EmbeddingModel(), loader, torch.zeros(1), torch.device("cpu"))
    assert threshold > 1.0
    assert accuracy == 0.5
    assert (diagnostics["true_negative_rate"] + diagnostics["true_positive_rate"]) / 2 == accuracy


def test_attribution_gradient_scale_cannot_change_detection_clipping():
    detector, decoder = nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False)
    detector.weight.grad = torch.full_like(detector.weight, 2)
    decoder.weight.grad = torch.full_like(decoder.weight, 10000)
    _clip_task_gradients(detector, decoder, 1.0)
    assert float(detector.weight.grad) > 0.99
    assert float(decoder.weight.grad) <= 1.0
