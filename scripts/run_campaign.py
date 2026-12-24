"""Plan or execute the frozen seed/ablation matrix, without silent overwrites."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
import yaml

ABLATIONS = ("full", "fixed_severity", "no_mamba", "dense_attention", "no_sae")


def campaign_runs(config_path, root, device, seeds=(42, 52, 62), ablations=ABLATIONS):
    config = yaml.safe_load(Path(config_path).read_text())
    if config["training"].get("mixed_precision") is not False:
        raise ValueError("this frozen campaign requires FP32")
    if config["training"].get("checkpoint_metric") != "val_contrastive_loss":
        raise ValueError("freeze checkpoint selection at val_contrastive_loss")
    if config["model"].get("backbone", "synctrace") != "synctrace" and tuple(ablations) != ("full",):
        raise ValueError("reference baselines require --ablations full")
    for ablation in ablations:
        campaign = config["campaign_name"] + (f"_{ablation}" if ablation != "full" else "")
        for seed in seeds:
            stem = f"{campaign}_fakeavceleb_seed{seed}"
            checkpoint = f"experiments/checkpoints/{campaign}/best_seed{seed}.pt"
            resolved = f"experiments/resolved/{stem}.yaml"
            manifest = f"experiments/manifests/{stem}.csv"
            report = f"experiments/reports/{stem}.json"
            common = ["--data-root", str(Path(root).resolve())]
            yield {
                "seed": seed, "ablation": ablation, "campaign_name": campaign,
                "checkpoint": checkpoint, "resolved_config": resolved,
                "manifest": manifest, "report": report,
                "train": [sys.executable, "-u", "-m", "src.engine.train",
                          "--config", str(config_path), *common, "--benchmark", "fakeavceleb",
                          "--seed", str(seed), "--device", device, "--ablation", ablation],
                "manifest_command": [sys.executable, "scripts/build_fakeavceleb_manifest.py",
                                     *common, "--checkpoint", checkpoint, "--output", manifest],
                "evaluate": [sys.executable, "-u", "-m", "src.engine.evaluate",
                             "--config", resolved, *common, "--checkpoint", checkpoint,
                             "--seed", str(seed), "--device", device,
                             "--test-manifest", manifest, "--output", report],
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/campaign_sivp_v1.yaml")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--stage", choices=("plan", "train", "evaluate", "all"), default="plan")
    parser.add_argument("--seeds", nargs="+", type=int, choices=(42, 52, 62), default=[42, 52, 62])
    parser.add_argument("--ablations", nargs="+", choices=ABLATIONS, default=list(ABLATIONS))
    parser.add_argument("--output", default="experiments/campaign_plan.json")
    args = parser.parse_args()
    runs = list(campaign_runs(args.config, args.data_root, args.device, args.seeds, args.ablations))
    if args.stage == "plan":
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"status": "plan_not_executed", "runs": runs}, indent=2) + "\n")
        print(f"METRIC planned_runs={len(runs)} plan={path}")
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; restore the GPU environment before the frozen campaign")
    if len(args.seeds) != len(set(args.seeds)) or len(args.ablations) != len(set(args.ablations)):
        parser.error("duplicate seeds or ablations")
    # Preflight every selected output before starting an expensive matrix.
    for run in runs:
        if args.stage in {"train", "all"} and Path(run["checkpoint"]).exists():
            parser.error(f"checkpoint already exists; preserve it and select missing runs: {run['checkpoint']}")
        if args.stage in {"evaluate", "all"} and Path(run["report"]).exists():
            parser.error(f"report already exists: {run['report']}")
        if args.stage == "evaluate" and not Path(run["checkpoint"]).is_file():
            parser.error(f"missing checkpoint: {run['checkpoint']}")
    for run in runs:
        if args.stage in {"train", "all"}:
            subprocess.run(run["train"], check=True)
        if args.stage in {"evaluate", "all"}:
            state = torch.load(run["checkpoint"], map_location="cpu", weights_only=True)
            if state["seed"] != run["seed"] or state["config"]["campaign_name"] != run["campaign_name"]:
                raise ValueError("checkpoint does not match the planned run")
            resolved = Path(run["resolved_config"])
            resolved.parent.mkdir(parents=True, exist_ok=True)
            resolved.write_text(yaml.safe_dump(state["config"], sort_keys=False))
            subprocess.run(run["manifest_command"], check=True)
            subprocess.run(run["evaluate"], check=True)


if __name__ == "__main__":
    main()
