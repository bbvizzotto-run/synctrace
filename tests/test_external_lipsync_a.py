import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from scripts import select_lipsync_a
from scripts.score_external import decide, split_pilot, summarize
from scripts.select_lipsync_a import eligible_rows, person_of, select_rows

PROTOCOL = yaml.safe_load(Path("config/external_lipsync_a_v1.yaml").read_text(encoding="utf-8"))
DEEPSPEAK = yaml.safe_load(Path("config/external_deepspeak_v1.yaml").read_text(encoding="utf-8"))


def test_criteria_and_method_are_the_approved_ones():
    for section in ("models_registry", "optimization_seeds", "window", "encoding", "score", "bootstrap",
                    "max_excluded_share", "decision"):
        assert PROTOCOL[section] == DEEPSPEAK[section]


@pytest.mark.parametrize("source,person", [
    ("/x/VFHQ_videos/Clip+7GvNO3h-_4M+P3+C0+F6748-6895.mp4", "vfhq:7GvNO3h-_4M+P3"),
    ("/x/VFHQ_videos/Clip+7GvNO3h-_4M+P3+C1+F9-20.mp4", "vfhq:7GvNO3h-_4M+P3"),
    ("/x/split_WRA_DeanHeller_000/WRA_DeanHeller_000_part0000.mp4", "hdtf:WRA_DeanHeller"),
    ("/x/LaPa/train/images/2629356729_0.jpg", "file:2629356729_0")])
def test_people_are_read_from_the_source_names(source, person):
    assert person_of(source) == person


def listing():
    clip = "/v/Clip+{}+P0+C0+F{}.mp4".format
    paired = [{"name": f"a_{i:03d}.mp4", "real_video": f"0_real/a_{i:03d}.mp4", "real_video_from": clip(f"id{i % 5}", i % 10),
               "driving_audio_from": f"/w/p1_{i}.wav"} for i in range(20)]
    still = [{"name": f"b_{i:03d}.mp4", "identity_image_from": f"/l/{i}.jpg"} for i in range(4)]
    return {"A": paired, "B": still}


def test_selection_is_capped_and_has_one_authentic_clip_per_person():
    rule = {"audio_driven": ["A", "B"], "max_fakes_per_generator": 6, "authentic_per_person": 1, "selection_seed": 1}
    rows = select_rows(listing(), rule)
    assert rows == select_rows(listing(), rule)
    assert [sum(row["type"] == kind for row in rows) for kind in ("A", "B", "authentic")] == [6, 4, 5]
    real = [row for row in rows if row["label"] == "real"]
    assert len({row["speaker_id"] for row in real}) == 5 and real[0]["source_path"].startswith("A/0_real/")
    assert len({row["relative_path"] for row in rows}) == len(rows)


def test_short_or_silent_clips_leave_before_scoring(monkeypatch, tmp_path):
    rows = [{"source_path": name, "type": "A"} for name in ("long", "short", "silent")]
    (tmp_path / select_lipsync_a.SELECTION).write_text(json.dumps(rows))
    monkeypatch.setattr(select_lipsync_a, "seconds_with_sound",
                        lambda path: {"long": 4.0, "short": 2.1, "silent": 0.0}[path.name])
    kept, scope = eligible_rows(tmp_path, PROTOCOL, 1)
    assert [row["source_path"] for row in kept] == ["long"]
    assert [row["source_path"] for row in scope["provenance"]["ineligible"]] == ["short", "silent"]


def test_pilot_people_never_reach_the_test():
    rows = [{"label": label, "speaker_id": f"p{i}", "identity_ids": f"p{i}"} for i in range(30) for label in ("real", "fake")]
    pilot, test = split_pilot(rows, 10, 3)
    assert len(pilot) == 10 and {row["label"] for row in pilot} == {"real"}
    assert not {row["speaker_id"] for row in pilot} & {row["speaker_id"] for row in test} and len(test) == 40


def test_summary_only_counts_the_requested_fakes():
    rows = [{"label": label, "speaker_id": f"{label}{i}", "type": "A" if i % 2 else "B"}
            for label in ("real", "fake") for i in range(20)]
    fake = np.array([row["label"] == "fake" for row in rows])
    kind = np.array([row["type"] for row in rows])
    good = np.where(fake & (kind == "A"), 1.0, 0.0)
    runs = [{"scores": {"projected_relative": good, "teacher_relative": np.zeros(40)}}]
    bootstrap = {"repeats": 50, "seed": 0}
    part = summarize(rows, runs, fake & (kind == "A"), bootstrap)
    assert part["fakes"] == 10 and part["auroc"]["projected_relative"]["mean"] == 1
    assert part["projected_minus_teacher"]["mean"] == pytest.approx(0.5)
    assert summarize(rows, runs, fake, bootstrap)["auroc"]["projected_relative"]["mean"] == pytest.approx(0.75)


@pytest.mark.parametrize("change,failed", [
    ({}, []), ({"lower": 0.599}, ["primary"]), ({"swapped_audio": 0.61}, ["swapped_audio"]),
    ({"swapped_video": 0.39}, ["swapped_video"])])
def test_each_approved_criterion_can_fail_the_test(change, failed):
    value = {"lower": 0.65, "swapped_audio": 0.5, "swapped_video": 0.5} | change
    auroc = {"projected_relative": {"mean": 0.7, "ci95": [value["lower"], 0.75]}} | {
        f"projected_relative_{name}": {"mean": value[name]} for name in ("swapped_audio", "swapped_video")}
    result = decide(auroc, {"ci95": [-0.06, 0]}, PROTOCOL["decision"])
    assert [name for name, passed in result["checks"].items() if not passed] == failed
    assert result["secondary_noninferior_to_teacher"] is (None if failed else False)
