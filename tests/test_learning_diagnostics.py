import pytest
import torch

from src.cml.contrastive_misalignment_learner import ContrastiveMisalignmentLearner
from src.engine.diagnostics import (
    FrozenEmbeddingProbes,
    embedding_geometry,
    separation_metrics,
)


def test_rank_collapsed_geometry_is_distinguished_from_diverse_embeddings():
    collapsed = embedding_geometry(torch.ones(6, 4))
    diverse = embedding_geometry(torch.eye(6))
    assert collapsed["effective_covariance_rank"] == 0
    assert collapsed["mean_coordinate_variance"] == 0
    assert diverse["effective_covariance_rank"] == pytest.approx(5)


def test_probes_remain_finite_when_authentic_covariance_is_singular():
    real = torch.tensor([[1., 0., 0.], [1., 0., 0.]])
    fake = -real
    probes = FrozenEmbeddingProbes(real, fake)
    real_scores, fake_scores = probes.scores(real), probes.scores(fake)
    for name in real_scores:
        assert torch.isfinite(real_scores[name]).all()
        assert torch.isfinite(fake_scores[name]).all()
        assert fake_scores[name].mean() > real_scores[name].mean()


def test_query_rows_do_not_change_fitted_probe_or_other_predictions():
    probes = FrozenEmbeddingProbes(torch.eye(4), -torch.eye(4))
    point = torch.tensor([[0.8, 0.2, 0., 0.]])
    before = probes.weight.clone()
    alone = probes.scores(point)
    together = probes.scores(torch.cat([point, torch.ones(9, 4)]))
    assert torch.equal(before, probes.weight)
    for key in alone:
        torch.testing.assert_close(alone[key], together[key][:1])


@pytest.mark.parametrize("bad", [torch.zeros(1, 4), torch.full((3, 4), float("nan"))])
def test_invalid_probe_training_data_are_rejected(bad):
    with pytest.raises(ValueError, match="matching finite"):
        FrozenEmbeddingProbes(bad, bad)


def test_separation_uses_supplied_training_center_without_refitting():
    real = torch.tensor([[0., 1.], [0., 1.]])
    fake = torch.tensor([[1., 0.], [1., 0.]])
    assert separation_metrics(real, fake)["auroc"] == 1
    result = separation_metrics(real, fake, torch.tensor([1., 0.]))
    assert result["auroc"] == 0


class _BNEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = torch.nn.BatchNorm1d(4)

    def forward(self, audio, _video):
        return self.bn(audio)


def test_joint_views_update_batch_norm_once_and_preserve_inference_loss():
    torch.manual_seed(7)
    separate = ContrastiveMisalignmentLearner(_BNEncoder(), embed_dim=4, projection_dim=4)
    joint = ContrastiveMisalignmentLearner(_BNEncoder(), embed_dim=4, projection_dim=4,
                                          view_encoding="joint")
    joint.load_state_dict(separate.state_dict())
    real, positive, fake = torch.randn(5, 4), torch.randn(5, 4), torch.randn(5, 4) + 3
    video, severity = torch.empty(5, 0), torch.ones(5)
    arguments = (real, video, positive, video, fake, video, severity)
    separate.eval()
    joint.eval()
    torch.testing.assert_close(separate(*arguments)["loss"], joint(*arguments)["loss"])
    separate.train()
    joint.train()
    separate(*arguments)
    output = joint(*arguments)
    assert separate.encoder.bn.num_batches_tracked == 3
    assert joint.encoder.bn.num_batches_tracked == 1
    output["loss"].backward()
    assert joint.encoder.bn.weight.grad is not None
    assert torch.isfinite(joint.encoder.bn.weight.grad).all()


def test_unknown_view_encoding_is_rejected_before_training():
    with pytest.raises(ValueError, match="view_encoding"):
        ContrastiveMisalignmentLearner(_BNEncoder(), view_encoding="invalid")
