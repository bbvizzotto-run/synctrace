import copy

import pytest
import torch

from src.data.alignment_cache import (
    fit_mfcc_normalization,
    validate_cache_index,
    window_batch,
)
from src.encoder.local_alignment import LocalAlignmentEncoder, alignment_objective
from src.engine.local_alignment_inference import load_local_checkpoint, score_local_clip


def small_model():
    return LocalAlignmentEncoder(stem_embed=16, embedding_dim=8, teacher_dim=12, d_state=4)


def sample():
    return {"row": {"split": "train", "label": "real"}, "n_windows": 40,
            "video": torch.randint(256, (45, 3, 32, 32), dtype=torch.uint8),
            "mfcc": torch.arange(13 * 180).reshape(13, 180).float(),
            "teacher_v": torch.randn(40, 12), "teacher_a": torch.randn(40, 12)}


def test_shared_frame_inference_matches_explicit_five_frame_windows():
    torch.manual_seed(3)
    model = small_model().eval()
    video, audio = torch.randn(15, 3, 32, 32), torch.randn(13, 60)
    with torch.no_grad():
        zv, za = model.encode_clip(video, audio, batch_size=3)
        expected_video = model.encode_video(torch.stack([video[t:t + 5] for t in range(10)]))
        expected_audio = model.encode_audio(torch.stack([audio[:, t * 4:t * 4 + 20] for t in range(10)]))
    torch.testing.assert_close(zv, expected_video, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(za, expected_audio, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(zv.norm(dim=-1), torch.ones(10))


def test_both_towers_receive_gradients_while_teacher_targets_stay_detached():
    model = small_model()
    video = torch.randn(3, 5, 3, 32, 32)
    audio = torch.randn(3, 5, 13, 20)
    tv, ta = torch.randn(3, 12, requires_grad=True), torch.randn(3, 5, 12, requires_grad=True)
    result = alignment_objective(model, video, audio, tv, ta, 2, distillation_weight=1)
    result["loss"].backward()
    for head in (model.visual_stem, model.audio_stem, model.teacher_projection):
        gradients = [p.grad for p in head.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        assert sum(float(g.abs().sum()) for g in gradients) > 0
    assert tv.grad is None and ta.grad is None


def test_sampler_keeps_each_lag_inside_the_same_clip_and_correct_mfcc_clock():
    item = sample()
    batch = window_batch([item], [0], [15], [-12, -6, 0, 6, 12], torch.zeros(13), torch.ones(13))
    torch.testing.assert_close(batch["audio"][0, 0], item["mfcc"][:, 12:32])
    torch.testing.assert_close(batch["audio"][0, 2], item["mfcc"][:, 60:80])
    torch.testing.assert_close(batch["teacher_video"][0], item["teacher_v"][15])
    torch.testing.assert_close(batch["teacher_audio"][0, 4], item["teacher_a"][27])
    with pytest.raises(ValueError, match="support"):
        window_batch([item], [0], [2], [-12, 0, 12], torch.zeros(13), torch.ones(13))


@pytest.mark.parametrize("split,label", [("val", "real"), ("train", "fake"), ("test", "real")])
def test_training_and_normalization_reject_validation_test_and_fake_rows(split, label):
    item = sample()
    item["row"].update(split=split, label=label)
    with pytest.raises(ValueError, match="authentic"):
        fit_mfcc_normalization([item])
    with pytest.raises(ValueError, match="authentic"):
        window_batch([item], [0], [15], [-12, 0, 12], torch.zeros(13), torch.ones(13))


def index_fixture():
    return {"status": "completed_development_cache", "test_clips_read": 0,
            "identity_splits": {name: {"identities": [name]} for name in ("train", "val", "test")},
            "entries": [{"split": "train", "label": "real", "speaker_id": "train", "identity_ids": "train",
                         "relative_path": "RealVideo-RealAudio/train/video.mp4", "cache_file": "one.pt", "n_windows": 40},
                        {"split": "val", "label": "fake", "speaker_id": "val", "identity_ids": "val",
                         "relative_path": "FakeVideo-FakeAudio/val/video.mp4", "cache_file": "two.pt", "n_windows": 40}]}


@pytest.mark.parametrize("bad", ["donor", "test_entry", "fake_training", "duplicate", "path_escape"])
def test_cache_contract_rejects_leakage_and_mislabelled_training(bad):
    index = index_fixture()
    if bad == "donor":
        index["entries"][1]["identity_ids"] = "val;test"
    elif bad == "test_entry":
        index["entries"][1]["split"] = "test"
    elif bad == "fake_training":
        index["entries"][0]["label"] = "fake"
    elif bad == "duplicate":
        index["entries"].append(copy.deepcopy(index["entries"][0]))
    else:
        index["entries"][0]["cache_file"] = "../outside.pt"
    with pytest.raises(ValueError):
        validate_cache_index(index)


def test_cache_contract_accepts_audited_train_and_validation_entries():
    validate_cache_index(index_fixture())


def test_saved_student_runs_without_teacher_and_keeps_the_registered_score(tmp_path):
    model = small_model().eval()
    config = {"protocol": "local_alignment_test", "model": {"stem_embed": 16, "embedding_dim": 8,
               "teacher_dim": 12, "d_state": 4}, "preprocessing": {"frame_size": 32, "fps": 25,
               "window_frames": 5, "interior_margin": 12}}
    state = {"model": model.state_dict(), "config": config, "variant": "teacher_guided",
             "mfcc_mean": torch.zeros(13), "mfcc_std": torch.ones(13), "cache_fingerprint": "test"}
    path = tmp_path / "student.pt"
    torch.save(state, path)
    restored, state = load_local_checkpoint(path, torch.device("cpu"))
    assert not any(name.startswith("teacher_projection.") for name, _ in restored.named_parameters())
    frames, mfcc = torch.randint(256, (40, 3, 32, 32), dtype=torch.uint8), torch.randn(13, 159)
    result = score_local_clip(restored, state, frames, mfcc, torch.device("cpu"))
    with torch.no_grad():
        zv, za = model.encode_clip(frames.float().div(127.5).sub(1), mfcc)
    expected = float((zv[12:-12] - za[12:-12]).norm(dim=-1).mean())
    assert result["score"] == pytest.approx(expected, abs=1e-6)
    assert result["teacher_required_at_inference"] is False
