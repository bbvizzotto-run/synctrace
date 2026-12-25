import copy
from pathlib import Path

import pytest
import torch
import yaml

from scripts.build_face_boxes import split_missing_faces
from scripts.run_mouth_alignment_pilot import decide, distance, summarize

PILOT = yaml.safe_load(Path("config/mouth_alignment_pilot_v1.yaml").read_text(encoding="utf-8"))
FACE = yaml.safe_load(Path("config/local_alignment_pilot_v1.yaml").read_text(encoding="utf-8"))


def features(count=75, seed=0):
    values = torch.randn(count, 16, generator=torch.Generator().manual_seed(seed))
    return values, values.clone()


def test_only_the_crop_changes_from_the_face_pilot():
    for section in ("training", "model", "objective"):
        assert PILOT[section] == FACE[section]
    shared = PILOT["preprocessing"].keys() & FACE["preprocessing"].keys()
    assert all(PILOT["preprocessing"][key] == FACE["preprocessing"][key] for key in shared)
    assert not PILOT["evaluation"]["test_clips_allowed"]


def test_distance_uses_the_same_video_support_for_every_lag():
    video, audio = features()
    assert distance(video, audio, 12) == pytest.approx(0.0, abs=1e-6)
    assert distance(video[6:], audio[:-6], 12, lag=6) == pytest.approx(0.0, abs=1e-6)
    assert distance(video, audio, 12, lag=6) > 0.5


def test_summary_ranks_mismatched_streams_as_fake():
    rows = [{"label": "real", "type": "RealVideo-RealAudio"}] * 4 + [
        {"label": "fake", "type": "FakeVideo-RealAudio"}] * 4
    pairs = [features(seed=i) for i in range(4)]
    pairs += [(features(seed=i)[0], features(seed=i + 50)[1]) for i in range(4)]
    result = summarize(rows, pairs, 12)
    assert result["detection"]["auroc"] == 1.0
    assert result["temporal_auroc_240ms"] == 1.0


@pytest.mark.parametrize("key,value,check", [
    (None, None, None), ("teacher", 0.5, "pipeline_valid"), ("temporal", 0.7, "temporal"),
    ("static", 0.7, "no_audio_shortcut"), ("real", 0.69, "real")])
def test_every_registered_threshold_can_stop_the_plan(key, value, check):
    values = {"teacher": 0.81, "temporal": 0.8, "static": 0.5, "real": 0.72}
    if key:
        values[key] = value
    run = {"variant": "teacher_guided", "validation": {
        "primary": {"temporal_auroc_240ms": values["temporal"], "detection": {"auroc": values["real"]}},
        "static_video_temporal_auroc": values["static"]}}
    scratch = copy.deepcopy(run) | {"variant": "alignment_only"}
    scratch["validation"]["primary"]["detection"]["auroc"] = 0.1
    result = decide({"detection": {"auroc": values["teacher"]}}, [run, scratch], PILOT["decision"])
    assert result["proceed"] is (key is None)
    assert [name for name, passed in result["checks"].items() if not passed] == ([check] if check else [])


def test_missing_faces_are_recorded_and_a_broken_detector_aborts():
    rows = [{"relative_path": str(i), "face_box": [1, 1, 2, 2]} for i in range(200)]
    rows[7]["face_box"] = None
    kept, dropped = split_missing_faces(rows)
    assert len(kept) == 199
    assert [(row["relative_path"], row["reason"]) for row in dropped] == [("7", "no_face_landmarks")]
    for row in rows[:10]:
        row["face_box"] = None
    with pytest.raises(SystemExit):
        split_missing_faces(rows)
