"""Tests for supported benchmark extraction layouts."""

from src.data.dataloaders import FakeAVCelebLoader


def _fakeav_video(root, race, gender, speaker, clip="00001.mp4"):
    path = (root / "FakeAVCeleb_v1.2" / "RealVideo-RealAudio" /
            race / gender / speaker / clip)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def test_fakeavceleb_v12_parent_is_resolved_with_metadata(tmp_path):
    expected = _fakeav_video(
        tmp_path, "Caucasian (European)", "men", "id00990", "00160.mp4")

    clips = FakeAVCelebLoader(tmp_path).load()

    assert len(clips) == 1
    assert clips[0].video_path == expected
    assert clips[0].speaker_id == "id00990"
    assert clips[0].metadata["race"] == "Caucasian (European)"
    assert clips[0].metadata["gender"] == "men"


def test_fakeavceleb_pilot_uses_distinct_identities_across_tree(tmp_path):
    for index in range(20):
        race = "African" if index < 10 else "Asian (East)"
        _fakeav_video(tmp_path, race, "women", f"id{index:05d}")

    clips = FakeAVCelebLoader(tmp_path, max_clips=12).load()

    assert len(clips) == 12
    assert len({clip.speaker_id for clip in clips}) == 12
    assert {clip.metadata["race"] for clip in clips} == {"African", "Asian (East)"}


def test_fakeavceleb_legacy_layout_remains_supported(tmp_path):
    video = tmp_path / "VideoData" / "Real" / "English" / "id00001" / "clip.mp4"
    video.parent.mkdir(parents=True)
    video.touch()

    clips = FakeAVCelebLoader(tmp_path).load()

    assert clips[0].speaker_id == "id00001"
    assert clips[0].metadata["group"] == "English"
