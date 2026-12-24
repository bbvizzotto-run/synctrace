"""Post-hoc development audit of latent versus teacher-projected distances.

No fitting or threshold tuning. All supplied checkpoints and both readouts are
reported; this audit must not replace the pilots' predeclared primary outcomes.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.train_local_alignment import subset_summary
from src.data.alignment_cache import load_entry, open_cache
from src.encoder.local_alignment import LocalAlignmentEncoder
from src.engine.reporting import sha256_file, write_report
from src.engine.train import _runtime_provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="experiments/cache/local_alignment_v1/index.json")
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--output", default="experiments/reports/local_alignment_readout_audit.json")
    parser.add_argument("--hybrid", action="store_true", help="also diagnose one student tower paired with one teacher tower")
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("preserve existing readout audits")
    root, index = open_cache(args.cache)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for path in args.checkpoint:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["cache_index_sha256"] != sha256_file(args.cache):
            parser.error("checkpoint was trained against another cache")
        model = LocalAlignmentEncoder(**state["config"]["model"]).to(device).eval()
        model.load_state_dict(state["model"], strict=True)
        predictions = {"latent_unit_l2_primary": [], "teacher_projection_unit_l2_posthoc": []}
        if args.hybrid:
            predictions.update(student_video_teacher_audio_posthoc=[], teacher_video_student_audio_posthoc=[])
        mean, std = state["mfcc_mean"], state["mfcc_std"]
        with torch.no_grad():
            for entry in index["entries"]:
                if entry["split"] != "val":
                    continue
                sample = load_entry(root, entry, index["fingerprint"])
                frames = sample["video"].to(device).float().div(127.5).sub(1)
                mfcc = ((sample["mfcc"] - mean[:, None]) / std[:, None]).to(device)
                video, audio = model.encode_clip(frames, mfcc)
                latent = float((video[12:-12] - audio[12:-12]).norm(dim=-1).mean())
                vp = F.normalize(model.teacher_projection(video[12:-12]), dim=-1)
                ap = F.normalize(model.teacher_projection(audio[12:-12]), dim=-1)
                projected = float((vp - ap).norm(dim=-1).mean())
                scores = {"latent_unit_l2_primary": latent, "teacher_projection_unit_l2_posthoc": projected}
                if args.hybrid:
                    tv = F.normalize(sample["teacher_v"][12:-12].to(device), dim=-1)
                    ta = F.normalize(sample["teacher_a"][12:-12].to(device), dim=-1)
                    scores["student_video_teacher_audio_posthoc"] = float((vp - ta).norm(dim=-1).mean())
                    scores["teacher_video_student_audio_posthoc"] = float((tv - ap).norm(dim=-1).mean())
                for key, score in scores.items():
                    predictions[key].append({**sample["row"], "score": score})
        result = {"checkpoint_sha256": sha256_file(path), "protocol": state["config"]["protocol"],
                  "variant": state["variant"], "readouts": {key: subset_summary(rows) for key, rows in predictions.items()}}
        results.append(result)
        print(f"METRIC readout_audit={result['protocol']}:{result['variant']} "
              f"results={[(key, value['detection']['auroc']) for key, value in result['readouts'].items()]}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_report(args.output, {"status": "posthoc_validation_readout_diagnostic_not_primary_or_confirmatory",
                              "test_clips_read": 0, "runtime": _runtime_provenance(device),
                              "cache_index_sha256": sha256_file(args.cache), "results": results})


if __name__ == "__main__":
    main()
