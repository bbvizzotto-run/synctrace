"""Architectural controls must preserve shape, gradients and legacy loading."""

import pytest
import torch

from src.cml.contrastive_misalignment_learner import ContrastiveMisalignmentLearner
from src.encoder.factory import build_encoder
from src.encoder.sync_encoder import SyncEncoder


@pytest.mark.parametrize("backbone", ["av_cnn", "cnn_lstm_transformer", "cross_modal_transformer"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_baseline_embeddings_have_finite_gradients_in_both_modalities(backbone, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    encoder = build_encoder({"backbone": backbone, "embed_dim": 64, "stem_embed": 32, "num_frames": 4})
    model = ContrastiveMisalignmentLearner(encoder, embed_dim=64, projection_dim=32).to(device).eval()
    audio = torch.randn(2, 80, 64, requires_grad=True, device=device)
    video = torch.randn(2, 4, 3, 32, 32, requires_grad=True, device=device)
    embedding = model.encode(audio, video)
    assert embedding.shape == (2, 32)
    assert torch.allclose(embedding.norm(dim=1), torch.ones(2, device=device), atol=1e-5)
    embedding[:, 0].sum().backward()
    for gradient in (audio.grad, video.grad):
        assert gradient.isfinite().all()
        assert gradient.abs().sum() > 0


def test_legacy_synctrace_checkpoint_loads_without_key_changes():
    legacy = SyncEncoder(embed_dim=64, stem_embed=32, num_mamba_blocks=1).eval()
    actual = build_encoder({"embed_dim": 64, "stem_embed": 32, "num_mamba_blocks": 1}).eval()
    actual.load_state_dict(legacy.state_dict(), strict=True)
    audio, video = torch.randn(1, 80, 64), torch.randn(1, 4, 3, 32, 32)
    with torch.no_grad():
        assert torch.equal(legacy(audio, video), actual(audio, video))


def test_unknown_backbone_fails_before_training():
    with pytest.raises(ValueError, match="unknown backbone"):
        build_encoder({"backbone": "not_a_model"})
