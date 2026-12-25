import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from scripts.external_scoring import lag_curves
from scripts.normalize_clips import normalize, normalize_all, read_audio, window_start
from scripts.rehearse_external import decide, pair_validity
from scripts.score_relative_sync import fold_curves
from src.data.sync_clips import read_frames

PROTOCOL = yaml.safe_load(Path("config/external_deepspeak_v1.yaml").read_text(encoding="utf-8"))
CONFIRMED = yaml.safe_load(Path("config/confirmation_v1.yaml").read_text(encoding="utf-8"))
RULE, ENCODING, RATE = PROTOCOL["window"], PROTOCOL["encoding"], PROTOCOL["encoding"]["sample_rate"]


def test_method_is_the_confirmed_one():
    assert PROTOCOL["optimization_seeds"] == CONFIRMED["optimization_seeds"]
    for key in ("primary", "max_lag_frames", "reference_lags_from", "donor_seed"):
        assert PROTOCOL["score"][key] == CONFIRMED["score"][key]
    assert RULE["duration_s"] == CONFIRMED["preprocessing"]["duration_s"]
    assert ENCODING["fps"] == CONFIRMED["preprocessing"]["fps"]


def noise(seconds, level, seed=0):
    return np.random.default_rng(seed).normal(0, level, round(seconds * RATE))


def test_window_skips_silence_and_a_single_clap():
    audio = np.concatenate([noise(5, 1e-4), noise(3.2, 0.05), noise(4, 1e-4)])
    audio[2 * RATE:2 * RATE + 800] = 0.9
    assert window_start(audio, RATE, RULE) == pytest.approx(5, abs=0.05)


def test_window_keeps_the_context_and_the_start_of_short_clips():
    late = np.concatenate([noise(5, 1e-4), noise(3.2, 0.05)])
    assert window_start(late, RATE, RULE) <= len(late) / RATE - RULE["duration_s"] - RULE["context_s"] + 1e-6
    assert window_start(noise(3, 0.05), RATE, RULE) == 0
    with pytest.raises(RuntimeError):
        window_start(np.zeros(RATE * 6), RATE, RULE)


@pytest.fixture(scope="module")
def flashes(tmp_path_factory):
    """White flash and tone at the same instants, 30 fps, sound only from 6.5 to 9.7 s."""
    path = tmp_path_factory.mktemp("clip") / "source.mp4"
    on = "between(t,7.6,7.8)+between(t,8.8,9)"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=65x64:r=30:d=12",
                    "-f", "lavfi", "-i", f"aevalsrc='0.5*sin(2*PI*440*t)*({on})+0.02*random(0)*between(t,6.5,9.7)':s=44100:d=12",
                    "-vf", f"drawbox=color=white:t=fill:enable='{on}',format=yuv444p", "-c:a", "aac", path], check=True)
    return path


def onset(path, threshold=0.2):
    frames = np.array([frame.mean() for frame in read_frames(path, 25, 106)])
    audio = np.abs(read_audio(path, RATE))
    return np.flatnonzero(frames > 120)[0] / 25, np.flatnonzero(audio > threshold)[0] / RATE, len(frames), len(audio)


@pytest.mark.parametrize("variable", [False, True])
def test_normalization_preserves_synchrony(flashes, tmp_path, variable):
    source = flashes
    if variable:  # Drop frames irregularly, as a webcam recording does.
        source = tmp_path / "variable.mkv"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", flashes, "-vf", "select='not(lt(t,6)*mod(n,3))'",
                        "-fps_mode", "vfr", "-c:a", "pcm_s16le", source], check=True)
    target = tmp_path / "normalized.mp4"
    start = normalize(source, target, RULE, ENCODING)
    seen, heard, frames, samples = onset(target)
    assert start == pytest.approx(6.5, abs=0.1)
    assert start + heard == pytest.approx(7.6, abs=0.02)
    assert seen == pytest.approx(heard, abs=0.045)
    assert frames == 106 and samples == pytest.approx(4.24 * RATE, abs=RATE * 0.03)


def test_late_audio_keeps_its_offset(flashes, tmp_path):
    source, target = tmp_path / "late.mkv", tmp_path / "out" / "late.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", flashes, "-itsoffset", "0.4", "-i", flashes,
                    "-map", "0:v", "-map", "1:a", "-c", "copy", source], check=True)
    normalize(source, target, RULE, ENCODING)
    seen, heard, *_ = onset(target)
    assert heard - seen == pytest.approx(0.4, abs=0.045)


def test_broken_clips_are_recorded_and_the_order_is_kept(flashes, tmp_path):
    (tmp_path / "bad.mp4").write_bytes(b"not a video")
    (tmp_path / "good.mp4").write_bytes(flashes.read_bytes())
    rows, failed = normalize_all([{"relative_path": "bad.mp4"}, {"relative_path": "good.mp4"}],
                                 tmp_path, tmp_path / "out", RULE, ENCODING, 2)
    assert [row["relative_path"] for row in rows] == ["good.mp4"] and "normalization" in failed[0]["reason"]


def test_streaming_curves_match_the_confirmed_code():
    make = torch.Generator().manual_seed(0)
    pairs = [(torch.randn(76, 8, generator=make), torch.randn(76, 8, generator=make)) for _ in range(4)]
    donor, project = [1, 2, 3, 0], torch.nn.Linear(8, 16)
    with torch.no_grad():
        projected = [tuple(project(part) for part in pair) for pair in pairs]
    for expected, actual in ((fold_curves(*map(list, zip(*pairs, strict=True)), donor, 12, False),
                              lag_curves(pairs, donor, 12, "cpu")),
                             (fold_curves(*map(list, zip(*projected, strict=True)), donor, 12, True),
                              lag_curves(pairs, donor, 12, "cpu", project))):
        for name, values in expected.items():
            np.testing.assert_allclose(actual[name], values, atol=1e-6)


def test_validity_compares_authentic_clips_with_themselves():
    rows = [{"label": "real", "speaker_id": "a"}, {"label": "fake", "speaker_id": "b"}]
    kept, values = pair_validity(rows, np.array([-1.0, 5]), np.array([0.0, 5]))
    assert [(row["speaker_id"], row["label"]) for row in kept] == [("a", "real"), ("a", "fake")]
    assert values.tolist() == [-1, 0]


@pytest.mark.parametrize("change,failed", [
    ({}, []), ({"lower": -0.051}, ["no_loss_beyond_margin"]), ({"swapped_audio": 0.61}, ["swapped_audio"]),
    ({"swapped_video": 0.39}, ["swapped_video"])])
def test_each_rehearsal_threshold_can_reject_the_preparation(change, failed):
    value = {"lower": -0.02, "swapped_audio": 0.5, "swapped_video": 0.5} | change
    summary = {f"projected_relative_{name}": {"mean": value[name]} for name in ("swapped_audio", "swapped_video")}
    result = decide(summary, {"ci95": [value["lower"], 0.01]}, PROTOCOL["rehearsal"])
    assert [name for name, passed in result["checks"].items() if not passed] == failed
    assert result["preparation_accepted"] == (not failed)
