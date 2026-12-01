import copy

import pytest
import torch
import torch.nn.functional as F

from src.encoder.local_alignment import LocalAlignmentEncoder
from src.encoder.projected_alignment import ProjectedAudio, ProjectedVisual
from src.encoder.syncnet_reference import SyncNetVisual
from src.engine.visual_transfer import AlignmentPipeline, load_bundle, save_bundle

CONFIG = {"stem_embed": 16, "embedding_dim": 8, "teacher_dim": 12, "d_state": 4}


def test_dense_reference_equals_independent_windows_and_rejects_training_bn():
    torch.manual_seed(9)
    visual = SyncNetVisual().eval()
    frames = torch.randn(7, 3, 224, 224)
    with torch.no_grad():
        expected = visual(torch.stack([frames[t:t + 5].permute(1, 0, 2, 3) for t in range(3)]))
        actual = visual.encode_clip(frames, count=3, batch_size=2)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    visual.train()
    with pytest.raises(ValueError, match="eval-mode"):
        visual.encode_clip(frames, 3)


def test_split_student_towers_preserve_projected_embeddings_and_do_not_alias():
    source = LocalAlignmentEncoder(**CONFIG).eval()
    mean, std = torch.linspace(-2, 2, 13), torch.linspace(0.5, 2, 13)
    audio = ProjectedAudio(CONFIG, mean, std).eval()
    visual = ProjectedVisual(CONFIG).eval()
    audio.load_student(source.state_dict())
    visual.load_student(source.state_dict())
    assert audio.teacher_projection.weight.data_ptr() != visual.teacher_projection.weight.data_ptr()
    images, coefficients = torch.randn(3, 5, 3, 32, 32), torch.randn(3, 13, 20)
    with torch.no_grad():
        normalized = (coefficients - mean[None, :, None]) / std[None, :, None]
        expected_audio = F.normalize(source.teacher_projection(source.encode_audio(normalized)), dim=-1)
        expected_video = F.normalize(source.teacher_projection(source.encode_video(images)), dim=-1)
        torch.testing.assert_close(audio(coefficients), expected_audio)
        torch.testing.assert_close(visual(images), expected_video)
    invalid = dict(source.state_dict())
    del invalid["audio_head.1.weight"]
    with pytest.raises(KeyError):
        audio.load_student(invalid)


def test_visual_adaptation_does_not_change_frozen_audio_weights_or_outputs():
    audio = ProjectedAudio(CONFIG, torch.zeros(13), torch.ones(13)).eval().requires_grad_(False)
    visual = ProjectedVisual(CONFIG)
    before = copy.deepcopy(audio.state_dict())
    coefficients = torch.randn(2, 13, 20)
    fixed = audio(coefficients).detach()
    optimizer = torch.optim.SGD(visual.parameters(), lr=0.01)
    predicted = visual(torch.randn(2, 5, 3, 32, 32))
    loss = (predicted - fixed).square().sum(-1).mean()
    loss.backward()
    optimizer.step()
    assert all(parameter.grad is None for parameter in audio.parameters())
    assert all(torch.equal(before[key], value) for key, value in audio.state_dict().items())
    torch.testing.assert_close(audio(coefficients), fixed, atol=0, rtol=0)


def test_executable_compact_bundle_round_trip_needs_no_upstream_weights(tmp_path):
    model = AlignmentPipeline(ProjectedVisual(CONFIG), ProjectedAudio(CONFIG, torch.zeros(13), torch.ones(13))).eval()
    inputs, mfcc = {"rgb112": torch.randint(256, (40, 3, 32, 32), dtype=torch.uint8)}, torch.randn(13, 159)
    before = model.score(inputs, mfcc)
    target = tmp_path / "bundle.pt"
    save_bundle(target, model, {"kind": "compact", "student_config": CONFIG,
                               "mfcc_mean": torch.zeros(13), "mfcc_std": torch.ones(13)})
    restored, _ = load_bundle(target, torch.device("cpu"))
    after = restored.score(inputs, mfcc)
    assert before["score"] == after["score"]
    with pytest.raises(ValueError, match="preserve"):
        save_bundle(target, model, {})


def test_hybrid_bundle_carries_visual_weights_without_an_external_checkpoint(tmp_path):
    config = {**CONFIG, "teacher_dim": 1024}
    model = AlignmentPipeline(SyncNetVisual(), ProjectedAudio(config, torch.zeros(13), torch.ones(13))).eval()
    path = tmp_path / "hybrid.pt"
    metadata = {"kind": "hybrid", "student_config": config, "mfcc_mean": torch.zeros(13), "mfcc_std": torch.ones(13)}
    save_bundle(path, model, metadata)
    restored, _ = load_bundle(path, torch.device("cpu"))
    window = torch.randn(1, 3, 5, 224, 224)
    with torch.no_grad():
        torch.testing.assert_close(restored.visual(window), model.visual(window), atol=0, rtol=0)
    assert not list(tmp_path.glob("syncnet*.model"))
