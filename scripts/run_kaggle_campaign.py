"""Resumable v2 matrix for time-limited sessions with one or more GPUs.

A run counts as finished only after its checkpoint is calibrated. Finished runs
are never repeated; an interrupted run starts again from its first epoch.
Test clips are read only by the evaluate stage, after all 24 trainings exist.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml

from scripts.run_campaign import ABLATIONS, campaign_runs
from src.engine.train import _runtime_provenance

CONFIGS = ("config/campaign_v2_sync.yaml", "config/baseline_v2_av_cnn.yaml",
           "config/baseline_v2_cnn_lstm_transformer.yaml",
           "config/baseline_v2_cross_modal_transformer.yaml")


def planned_runs(root, device="cuda") -> list[dict]:
    """All 24 runs, with the primary model first so a pilot is never wasted."""
    runs = []
    for number, config in enumerate(CONFIGS):
        runs.extend(campaign_runs(config, root, device,
                                  ablations=ABLATIONS if number == 0 else ("full",)))
    return runs


def calibrated(path: Path) -> bool:
    """Whether a checkpoint was completely written and calibrated."""
    try:
        return "calibration" in torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - the session ended while writing the file
        return False


def finished(run: dict, source_tree: str) -> bool:
    path = Path(run["checkpoint"])
    if not path.is_file() or not calibrated(path):
        return False
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["seed"] != run["seed"] or state["config"]["campaign_name"] != run["campaign_name"]:
        raise ValueError(f"checkpoint belongs to another run: {path}")
    if state["runtime"]["source_tree_sha256"] != source_tree:
        raise ValueError(f"{path} was trained by another code revision; do not mix revisions")
    return True


def restore(sources, target=Path("experiments")) -> int:
    """Copy results of earlier sessions without replacing anything local.

    Interrupted checkpoints are skipped: they would hide the finished version
    that a later session may have produced.
    """
    copied = 0
    for source in sources:
        for path in sorted(Path(source).rglob("*")):
            relative = path.relative_to(source)
            if not path.is_file() or relative.parts[0] == "cache":
                continue
            if path.suffix == ".pt" and not calibrated(path):
                continue
            destination = target / relative
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
                copied += 1
    return copied


def train_all(runs, gpus, deadline: float, poll_s: float = 5.0) -> tuple[int, int]:
    """Run one training per GPU; start none that is unlikely to finish in time."""
    logs = Path("experiments/logs")
    logs.mkdir(parents=True, exist_ok=True)
    waiting, active, longest, done, failed = list(runs), {}, 0.0, 0, 0
    try:
        while waiting or active:
            for gpu in gpus:
                fits = time.monotonic() + 1.15 * longest < deadline
                if gpu in active or not waiting or failed or not fits:
                    continue
                run = waiting.pop(0)
                name = f"{run['campaign_name']}_seed{run['seed']}"
                stream = (logs / f"{name}.log").open("w", encoding="utf-8")
                process = subprocess.Popen(
                    run["train"], stdout=stream, stderr=subprocess.STDOUT,
                    env=os.environ | {"CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": "."})
                active[gpu] = (process, name, time.monotonic(), stream)
                print(f"START gpu={gpu} run={name}", flush=True)
            if not active:
                break
            time.sleep(poll_s)
            for gpu, (process, name, started, stream) in list(active.items()):
                if process.poll() is None:
                    if time.monotonic() < deadline:
                        continue
                    process.terminate()
                    process.wait()
                    print(f"STOPPED run={name} reason=session_time (will restart)", flush=True)
                else:
                    minutes = (time.monotonic() - started) / 60
                    if process.returncode:
                        failed += 1
                        print(f"FAILED run={name} log=experiments/logs/{name}.log", flush=True)
                    else:
                        done += 1
                        longest = max(longest, time.monotonic() - started)
                        print(f"DONE run={name} minutes={minutes:.1f}", flush=True)
                stream.close()
                del active[gpu]
    finally:
        for process, _, _, stream in active.values():
            process.kill()
            stream.close()
    return done, failed


def evaluate_all(runs) -> None:
    """Read the test split once per run, all in one session and environment."""
    for run in runs:
        if Path(run["report"]).exists():
            print(f"KEEP report={run['report']}", flush=True)
            continue
        state = torch.load(run["checkpoint"], map_location="cpu", weights_only=True)
        resolved = Path(run["resolved_config"])
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(yaml.safe_dump(state["config"], sort_keys=False), encoding="utf-8")
        environment = os.environ | {"PYTHONPATH": "."}
        subprocess.run(run["manifest_command"], check=True, env=environment)
        subprocess.run(run["evaluate"], check=True, env=environment)
    for campaign in dict.fromkeys(run["campaign_name"] for run in runs):
        reports = [run["report"] for run in runs if run["campaign_name"] == campaign]
        subprocess.run([sys.executable, "scripts/summarize_campaign.py", *reports, "--output",
                        f"experiments/reports/{campaign}_summary.json"], check=True,
                       env=os.environ | {"PYTHONPATH": "."})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--stage", choices=("status", "pilot", "train", "evaluate"), default="status")
    parser.add_argument("--restore-from", nargs="*", default=[],
                        help="experiments directories saved by earlier sessions")
    parser.add_argument("--max-hours", type=float, default=11.0)
    args = parser.parse_args()
    deadline = time.monotonic() + args.max_hours * 3600
    if args.restore_from:
        print(f"RESTORED files={restore(args.restore_from)}", flush=True)
    source_tree = _runtime_provenance(torch.device("cpu"))["source_tree_sha256"]
    runs = planned_runs(args.data_root)
    pending = [run for run in runs if not finished(run, source_tree)]
    print(f"STATUS finished={len(runs) - len(pending)}/{len(runs)}", flush=True)
    if args.stage == "status":
        for run in pending:
            print(f"PENDING {run['campaign_name']}_seed{run['seed']}")
        return
    if not torch.cuda.is_available():
        parser.error("no GPU: select the GPU T4 x2 accelerator for this stage")
    if args.stage == "evaluate":
        if pending:
            parser.error("the test split stays closed until every training is finished")
        evaluate_all(runs)
        return
    if args.stage == "pilot":
        pending = [run for run in pending if run is runs[0]]
    done, failed = train_all(pending, list(range(torch.cuda.device_count())), deadline)
    print(f"STATUS completed_now={done} failed={failed} remaining={len(pending) - done}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
