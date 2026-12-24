"""The v2 negatives must be real misalignments, not echoes, blends or flip cues."""

import random
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.data.dataloaders import AVClip
from src.data.displacement import (
    DisplacementRecipe,
    apply_displacement,
    audio_window,
    draw_recipe,
    frame_window,
)
from src.data.displacement_dataset import DisplacementDataset, authentic_tensors
from src.data.preprocessing import Preprocessing
from src.data.pseudo_forgery_generator import ForgeryRecipe, PseudoForgeryGenerator
from src.data.sync_clips import SyncClip
from src.engine.shortcut_audit import summarize_audio

CONFIG = yaml.safe_load(Path("config/campaign_v2_sync.yaml").read_text(encoding="utf-8"))
CONTRACT = Preprocessing.from_config(CONFIG)
GENERATOR = CONFIG["data"]["generator"]
OPTIONS = {"severities": GENERATOR["severities"], "regions": GENERATOR["regions"],
           "segment_ratio": GENERATOR["manipulate_frames_ratio"],
           "min_offset_ms": GENERATOR["min_offset_ms"], "max_offset_ms": GENERATOR["max_offset_ms"]}


def speech_like(seed, seconds=4.24, rate=16000):
    """Coloured noise with irregular syllable bursts: broadband and aperiodic."""
    rng = np.random.default_rng(seed)
    noise = np.convolve(rng.normal(size=int(seconds * rate)), [1.0, 0.8, 0.5, 0.2], "same")
    knots = np.arange(0, seconds + 0.1, 0.1)
    envelope = np.interp(np.arange(len(noise)) / rate, knots, rng.uniform(0.02, 1, len(knots)) ** 2)
    return (0.1 * noise * envelope).astype(np.float32)


def make_clip(seed=0, frames=106, size=112):
    """Every frame index is written in its pixels, so displacement is readable."""
    video = np.zeros((frames, size, size, 3), np.uint8)
    video += np.arange(frames, dtype=np.uint8)[:, None, None, None]
    video[:, :, :size // 4] += 120   # left/right asymmetry reveals a flip
    return SyncClip(video, speech_like(seed), (36.0, 48.0, 40.0, 16.0), 25, 16000, 0.52)


def make_dataset(count=48, **kwargs):
    clips = [AVClip(Path(f"/{i}.mp4"), Path(f"/{i}.mp4"), str(i), {}) for i in range(count)]
    cached = {clip.video_path: make_clip(i) for i, clip in enumerate(clips)}
    return DisplacementDataset(clips, CONTRACT, GENERATOR, loader=cached.__getitem__, **kwargs)


def test_every_registered_severity_moves_the_whole_audio_track():
    pairs = []
    for index in range(80):
        clip = make_clip(index)
        recipe = draw_recipe(random.Random(index), 80, 25, **OPTIONS, modes=("audio", "joint"))
        pairs.append((audio_window(clip, 80), apply_displacement(clip, 80, recipe)[1],
                      abs(recipe.audio_shift) * 40.0))
    result = summarize_audio(pairs, 16000, OPTIONS["max_offset_ms"])
    assert result["displaced_share"] == 1.0
    assert result["still_synchronized_share"] == 0.0
    assert result["echo_auroc_audio_only"] == pytest.approx(0.5, abs=0.12)


def test_audit_rejects_the_v1_echo():
    """Regression: v1 kept the synchronized voice and added a delayed copy."""
    pairs = []
    for index in range(40):
        audio = speech_like(index, seconds=3.2)
        severity = (0.1, 0.2, 0.3, 0.4)[index % 4]
        offset = int(80 + 220 * 2 * severity)
        recipe = ForgeryRecipe(audio_severity=severity, audio_offset_ms=offset)
        mixed = PseudoForgeryGenerator.apply_audio_manipulation(audio, audio, 16000, recipe)
        pairs.append((audio, mixed, float(offset)))
    result = summarize_audio(pairs, 16000, 300)
    assert result["still_synchronized_share"] == 1.0
    assert result["displaced_share"] == 0.0
    assert result["echo_auroc_audio_only"] > 0.95


def test_displaced_audio_is_an_exact_unmixed_slice():
    clip = make_clip()
    recipe = DisplacementRecipe("audio", 0.8, 10, 0, "lips", (0, 48))
    frames, audio, masks = apply_displacement(clip, 80, recipe)
    start = (13 + 10) * 640
    np.testing.assert_array_equal(audio, clip.audio[start:start + 80 * 640])
    np.testing.assert_array_equal(frames, frame_window(clip, 80))
    assert not masks.any()


@pytest.mark.parametrize("shift", [-10, 10])
def test_visual_displacement_replaces_the_mouth_without_ghosting(shift):
    clip = make_clip()
    recipe = DisplacementRecipe("visual", 0.8, 0, shift, "lips", (5, 53))
    frames, audio, masks = apply_displacement(clip, 80, recipe)
    center = frames[:, 56, 56, 0].astype(int)
    expected = np.arange(80) + 13
    expected[5:53] += shift
    np.testing.assert_array_equal(center, expected)
    np.testing.assert_array_equal(audio, audio_window(clip, 80))
    assert masks.any(axis=(1, 2)).tolist() == [5 <= i < 53 for i in range(80)]
    np.testing.assert_array_equal(frames[~masks], frame_window(clip, 80)[~masks])


def test_joint_recipes_move_streams_apart():
    for seed in range(200):
        recipe = draw_recipe(random.Random(seed), 80, 25, **OPTIONS)
        total = round((80 + 400 * recipe.severity) / 40)
        assert abs(recipe.audio_shift - recipe.visual_shift) == total
        if recipe.mode == "joint":
            assert recipe.audio_shift * recipe.visual_shift < 0


def test_flip_is_shared_by_the_triplet_and_its_mask():
    dataset, flips = make_dataset(), []
    for index in range(len(dataset)):
        item = dataset[index]
        seen = [bool(item[f"{view}_v"][0, 0, :, -8:].mean() > item[f"{view}_v"][0, 0, :, :8].mean())
                for view in ("anchor", "pos", "neg")]
        assert len(set(seen)) == 1
        assert seen[0] == bool(item["view_flipped"])
        flips.append(seen[0])
    assert 0.25 < np.mean(flips) < 0.75
    dataset.set_augment(False)
    item = dataset[0]
    assert not item["view_flipped"]
    assert (item["anchor_v"] == item["pos_v"]).all() and (item["anchor_a"] == item["pos_a"]).all()


def test_mask_follows_a_flipped_negative():
    # An off-centre mouth moves to the other side when the view is mirrored.
    clip = make_clip()
    clip.lips_box = (10.0, 48.0, 24.0, 14.0)
    source = AVClip(Path("/a.mp4"), Path("/a.mp4"), "a", {})
    sides = {}
    for seed in range(60):
        item = DisplacementDataset([source], CONTRACT, GENERATOR, seed=seed, loader=lambda _p: clip)[0]
        if item["visual_applied"]:
            columns = item["visual_gt"].sum(dim=(0, 1))
            sides[bool(item["view_flipped"])] = bool(columns[:56].sum() > columns[56:].sum())
    assert sides == {False: True, True: False}


def test_view_jitter_has_the_same_distribution_for_all_views():
    dataset = make_dataset(count=150)
    levels = {view: [] for view in ("anchor", "pos", "neg")}
    for index in range(len(dataset)):
        item = dataset[index]
        for view, values in levels.items():
            values.append(float(item[f"{view}_v"][:, :, 0].mean()))
    means = [np.mean(values) for values in levels.values()]
    spreads = [np.std(values) for values in levels.values()]
    assert max(means) - min(means) < 0.02
    assert max(spreads) / min(spreads) < 1.35


def test_short_clips_use_equal_support_and_no_class_dependent_padding():
    clip = make_clip(frames=76)
    clip.audio = clip.audio[:76 * 640]
    source = AVClip(Path("/a.mp4"), Path("/a.mp4"), "a", {})
    dataset = DisplacementDataset([source], CONTRACT, GENERATOR, augment=False, loader=lambda _p: clip)
    assert clip.support_frames(80) == 50
    for epoch in range(12):
        dataset.set_epoch(epoch)
        item = dataset[0]
        tail = {view: item[f"{view}_a"][:, 210:] for view in ("anchor", "neg")}
        assert (tail["anchor"] == tail["neg"]).all()
        assert not item["temporal_gt"][50:].any() and not item["attribution_gt"][50:].any()
        assert (item["neg_v"][50:] == item["neg_v"][49]).all()


def test_evaluation_window_equals_the_training_anchor():
    clip = make_clip()
    source = AVClip(Path("/a.mp4"), Path("/a.mp4"), "a", {})
    item = DisplacementDataset([source], CONTRACT, GENERATOR, augment=False, loader=lambda _p: clip)[0]
    audio, video = authentic_tensors(clip, CONTRACT)
    assert (item["anchor_a"] == audio).all() and (item["anchor_v"] == video).all()


def test_offsets_must_fit_the_recorded_context():
    with pytest.raises(ValueError, match="context_margin_s"):
        DisplacementDataset([], CONTRACT, GENERATOR | {"max_offset_ms": 900})
    with pytest.raises(ValueError, match="recorded context"):
        audio_window(make_clip(), 80, 14)
