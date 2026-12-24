"""Unit tests for the SyncEncoder hybrid backbone."""

import torch

from src.encoder.mamba_ssm import SelectiveSSMCell
from src.encoder.sync_encoder import (
    SparseFrameAttention,
    SyncEncoder,
    _flops_per_second,
)


def test_selective_ssm_cell_shape_and_time():
    cell = SelectiveSSMCell(d_model=32, d_state=8)
    x = torch.randn(2, 16, 32)
    y = cell(x)
    assert y.shape == (2, 16, 32)


def test_sync_encoder_shapes():
    enc = SyncEncoder(embed_dim=256, stem_embed=64, num_mamba_blocks=1)
    enc.eval()
    audio = torch.randn(2, 80, 320)
    video = torch.randn(2, 16, 3, 112, 112)
    out = enc(audio, video)
    assert out.shape == (2, 256)


def test_sync_encoder_backward():
    enc = SyncEncoder(embed_dim=64, stem_embed=32, num_mamba_blocks=1)
    audio = torch.randn(1, 80, 320)
    video = torch.randn(1, 8, 3, 112, 112)
    out = enc(audio, video)
    out.sum().backward()
    grads = [p.grad for p in enc.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_flops_helper():
    assert _flops_per_second(1e6, fps=25.0) == 25e6


def test_lower_face_activity_tracks_raw_mouth_region_motion():
    video = torch.zeros(1, 3, 3, 20, 20)
    video[:, 1, :, 10:, 5:15] = 1.0
    video[:, 2, :, 10:, 5:15] = 1.0

    activity = SparseFrameAttention.lower_face_activity(video)

    assert activity.shape == (1, 3)
    assert activity[0, 1] > activity[0, 0]
    assert activity[0, 1] > activity[0, 2]


def test_sync_encoder_is_sensitive_to_cross_modal_timing():
    torch.manual_seed(7)
    encoder = SyncEncoder(
        embed_dim=64, stem_embed=32, num_mamba_blocks=1).eval()
    audio = torch.randn(1, 80, 320)
    video = torch.randn(1, 16, 3, 112, 112)

    with torch.no_grad():
        aligned = encoder(audio, video)
        shifted = encoder(audio.roll(80, dims=-1), video)

    assert not torch.allclose(aligned, shifted, atol=1e-5, rtol=1e-5)
