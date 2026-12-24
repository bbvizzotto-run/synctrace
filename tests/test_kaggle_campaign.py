"""Cache isolation, resumability and protocol order for hosted GPU sessions."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from scripts import run_kaggle_campaign as campaign
from src.data.preprocessing import Preprocessing
from src.data.sync_clips import (
    SyncClip,
    cache_key,
    cache_settings,
    crop_square,
    load_sync_clip,
    save_sync_clip,
)
from src.data.sync_clips import cache_path as cached
from src.engine.evaluate import split_excluded

CONFIG = yaml.safe_load(Path("config/campaign_v2_sync.yaml").read_text(encoding="utf-8"))
CONTRACT = Preprocessing.from_config(CONFIG)
VIDEO = "/kaggle/input/x/FakeAVCeleb_v1.2/RealVideo-RealAudio/African/men/id1/0.mp4"


def test_cache_builder_does_not_import_torch():
    code = ("import sys; import scripts.build_sync_cache, src.data.facemesh_backend; "
            "sys.exit('torch' in sys.modules)")
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_cache_is_independent_of_the_dataset_location_and_checks_settings(tmp_path):
    assert cache_key(VIDEO) == cache_key("/home/me/FakeAV/RealVideo-RealAudio/African/men/id1/0.mp4")
    with pytest.raises(ValueError, match="outside"):
        cache_key("/tmp/0.mp4")
    audio = np.linspace(-0.5, 0.5, 16000, dtype=np.float32)
    clip = SyncClip(np.zeros((25, 112, 112, 3), np.uint8), audio, (1, 2, 3, 4), 25, 16000, 0.52)
    save_sync_clip(cached(tmp_path, VIDEO), clip, cache_settings(CONTRACT))
    loaded = load_sync_clip(tmp_path, VIDEO, CONTRACT)
    assert np.abs(loaded.audio - audio).max() < 1e-4
    assert loaded.lips_box == (1, 2, 3, 4)
    save_sync_clip(cached(tmp_path, VIDEO), clip, "other")
    with pytest.raises(ValueError, match="other settings"):
        load_sync_clip(tmp_path, VIDEO, CONTRACT)


def test_crop_near_the_border_keeps_its_scale():
    frame = np.zeros((224, 224, 3), np.uint8)
    frame[200:, 100:120] = 255
    assert crop_square(frame, (60, 150, 100), 100).shape == (100, 100, 3)
    assert crop_square(frame, (60, 150, 100), 100)[60, 50, 0] == 255


def test_exclusions_are_reported_and_v1_rows_are_untouched(tmp_path):
    (tmp_path / "index.json").write_text(json.dumps(
        {"excluded": [{"key": cache_key(VIDEO), "reason": "no face landmarks"}]}))
    rows = [{"absolute_path": VIDEO, "relative_path": "a", "label": "real"},
            {"absolute_path": VIDEO.replace("id1", "id2"), "relative_path": "b", "label": "real"}]
    config = {"data": {"generator": {"policy": "displacement_v2", "cache_root": str(tmp_path)}}}
    kept, excluded = split_excluded(rows, config)
    assert [row["relative_path"] for row in kept] == ["b"]
    assert excluded == [{"relative_path": "a", "label": "real", "reason": "no face landmarks"}]
    assert split_excluded(rows, {"data": {"generator": {}}}) == (rows, [])


def test_v1_input_contract_is_unchanged():
    config = yaml.safe_load(Path("config/campaign_sivp_v1.yaml").read_text())
    assert Preprocessing.from_config(config).to_dict() == {
        "sample_rate": 16000, "max_duration_s": 3.2, "mel_frames": 320,
        "max_frames": 16, "frame_size": 112}
    with pytest.raises(ValueError, match="fps"):
        Preprocessing(crop="mouth")


def test_v2_keeps_the_v1_objective_budget_and_partitions():
    v1 = yaml.safe_load(Path("config/campaign_sivp_v1.yaml").read_text())
    for section in ("contrastive", "splits", "seeds"):
        assert CONFIG[section] == v1[section]
    assert {**CONFIG["model"], "num_frames": 16} == v1["model"]
    assert {**CONFIG["training"], "num_workers": 4} == v1["training"]
    for path in campaign.CONFIGS[1:]:
        control = yaml.safe_load(Path(path).read_text())
        for section in ("contrastive", "splits", "seeds", "training", "data"):
            assert control[section] == CONFIG[section]


def test_matrix_has_24_runs_with_the_primary_model_first(tmp_path):
    runs = campaign.planned_runs(tmp_path)
    assert len({run["checkpoint"] for run in runs}) == 24
    assert [(run["campaign_name"], run["seed"]) for run in runs[:3]] == [
        ("synctrace_v2_sync", seed) for seed in (42, 52, 62)]


def _state(run, **extra):
    return {"seed": run["seed"], "config": {"campaign_name": run["campaign_name"]},
            "runtime": {"source_tree_sha256": "tree"}, **extra}


def test_only_calibrated_checkpoints_of_this_revision_are_finished(tmp_path):
    run = {"checkpoint": str(tmp_path / "best.pt"), "seed": 42, "campaign_name": "v2"}
    assert not campaign.finished(run, "tree")
    torch.save(_state(run), run["checkpoint"])
    assert not campaign.finished(run, "tree")
    torch.save(_state(run, calibration={}), run["checkpoint"])
    assert campaign.finished(run, "tree")
    with pytest.raises(ValueError, match="revision"):
        campaign.finished(run, "new tree")
    Path(run["checkpoint"]).write_bytes(b"truncated")
    assert not campaign.finished(run, "tree")


def test_restore_never_overwrites_and_skips_the_cache(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    for name in ("reports/a.json", "reports/b.json", "cache/sync_v2/x.npz"):
        (old / name).parent.mkdir(parents=True, exist_ok=True)
        (old / name).write_text("old")
    (new / "reports").mkdir(parents=True)
    (new / "reports/a.json").write_text("new")
    assert campaign.restore([old], new) == 1
    assert (new / "reports/a.json").read_text() == "new"
    assert not (new / "cache").exists()


def test_restore_prefers_the_finished_checkpoint_of_a_later_session(tmp_path):
    first, second, new = tmp_path / "1", tmp_path / "2", tmp_path / "new"
    for folder, state in ((first, {"epoch": 3}), (second, {"epoch": 50, "calibration": {}})):
        (folder / "checkpoints").mkdir(parents=True)
        torch.save(state, folder / "checkpoints/best.pt")
    assert campaign.restore([first, second], new) == 1
    assert torch.load(new / "checkpoints/best.pt", weights_only=True)["epoch"] == 50


def _command(code, name):
    return {"train": [sys.executable, "-c", code], "campaign_name": name, "seed": 42}


def test_scheduler_uses_each_gpu_and_stops_at_the_deadline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report = "import os; print(os.environ['CUDA_VISIBLE_DEVICES'])"
    runs = [_command(report, f"r{i}") for i in range(4)]
    assert campaign.train_all(runs, [0, 1], time.monotonic() + 60, 0.05) == (4, 0)
    seen = {path.read_text().strip() for path in Path("experiments/logs").glob("*.log")}
    assert seen == {"0", "1"}
    slow = [_command("import time; time.sleep(60)", "slow")]
    started = time.monotonic()
    assert campaign.train_all(slow, [0], started + 0.5, 0.05) == (0, 0)
    assert time.monotonic() - started < 20
    assert campaign.train_all([_command("raise SystemExit(3)", "bad"), *runs], [0],
                              time.monotonic() + 60, 0.05) == (0, 1)
