"""Audit paired official TIMIT media and freeze an external diagnostic manifest."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import resample_poly

from src.data.timit import read_pcm
from src.engine.reporting import sha256_file, write_report


def probe_video(path):
    process = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
                             check=True, capture_output=True, text=True)
    streams = json.loads(process.stdout)["streams"]
    video = [item for item in streams if item["codec_type"] == "video"]
    if len(video) != 1:
        raise ValueError("expected one video stream")
    item = video[0]
    if (item["width"], item["height"], item["avg_frame_rate"]) != (512, 384, "25/1"):
        raise ValueError("unexpected official fake video geometry")
    return {"frames": int(item["nb_frames"]), "video_codec": item["codec_name"],
            "audio_codecs": [item["codec_name"] for item in streams if item["codec_type"] == "audio"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/raw/external_timit")
    parser.add_argument("--output", default="experiments/manifests/external_timit_v1.json")
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("preserve previous manifest")
    root = Path(args.root)
    completed = root / "acquisition_completed.json"
    if not completed.is_file():
        parser.error("complete the official data acquisition first")
    rows, audits, donor_map = [], [], {}
    for number, directory in enumerate(sorted((root / "DeepfakeTIMIT/higher_quality").iterdir()), 1):
        if not directory.is_dir():
            continue
        subject = directory.name
        report = json.loads((root / "subject_manifests" / (subject + ".json")).read_text())
        source_files = {item["path"]: item for item in report["files"]}
        for video in sorted(directory.glob("*.avi")):
            sentence, donor = video.stem.split("-video-")
            if subject in donor_map and donor_map[subject] != donor:
                raise ValueError("a source subject has multiple donor partners")
            donor_map[subject] = donor
            group = "__".join(sorted((subject, donor)))
            audio = directory / (sentence + ".wav")
            pcm = read_pcm(audio, 16000)
            original_path = root / "VidTIMIT" / subject / "audio" / (sentence + ".wav")
            original = read_pcm(original_path, 32000)
            if sha256_file(original_path) != source_files[str(original_path.relative_to(root / "VidTIMIT"))]["sha256"]:
                raise ValueError("authentic source audio changed after extraction")
            resampled = resample_poly(original.astype(np.float64), 1, 2)
            count = min(len(pcm), len(resampled))
            correlation = float(np.corrcoef(pcm[:count], resampled[:count])[0, 1])
            if abs(len(pcm) - len(resampled)) > 1 or not np.isfinite(correlation) or correlation < 0.98:
                raise ValueError(f"published sidecar does not match original zero-lag audio: {subject}/{sentence}")
            frame_dir = root / "VidTIMIT" / subject / "video" / sentence
            frame_paths = sorted((path for path in frame_dir.iterdir() if path.name.isdigit()), key=lambda path: int(path.name))
            if [int(path.name) for path in frame_paths] != list(range(1, len(frame_paths) + 1)):
                raise ValueError("non-contiguous original frame sequence")
            frame_records = []
            for frame in frame_paths:
                expected = source_files[str(frame.relative_to(root / "VidTIMIT"))]
                if sha256_file(frame) != expected["sha256"]:
                    raise ValueError("authentic frame changed after extraction")
                frame_records.append({"path": str(frame.relative_to(root)), "sha256": expected["sha256"]})
            image = cv2.imread(str(frame_paths[0]))
            if image is None or image.shape != (384, 512, 3):
                raise ValueError("invalid authentic JPEG geometry")
            common = {"subject": subject, "utterance": sentence, "pair_cluster": group,
                      "audio_path": str(audio.relative_to(root)), "audio_sha256": sha256_file(audio),
                      "source_frame_count": len(frame_paths)}
            rows.append({**common, "id": f"real/{subject}/{sentence}", "label": 0, "quality": "original",
                         "input_kind": "jpeg_sequence", "frames": frame_records, "face_donor": None})
            quality_audits = {}
            for quality in ("higher_quality", "lower_quality"):
                fake = root / "DeepfakeTIMIT" / quality / subject / video.name
                if read_pcm(fake.with_name(sentence + ".wav"), 16000).tobytes() != pcm.tobytes():
                    raise ValueError("quality variants do not share the original sidecar PCM")
                metadata = probe_video(fake)
                delta = metadata["frames"] - len(frame_paths)
                if delta and (abs(delta) > 1 or min(metadata["frames"], len(frame_paths)) < 80):
                    raise ValueError("original/fake frame difference affects the frozen analysis horizon")
                if abs(len(pcm) / 16000 - len(frame_paths) / 25) > 0.041:
                    raise ValueError("original video and sidecar durations differ")
                metadata["frame_count_difference_vs_original"] = delta
                metadata["analysis_horizon_frames"] = min(80, len(frame_paths))
                rows.append({**common, "id": f"{quality}/{subject}/{sentence}", "label": 1, "quality": quality,
                             "input_kind": "video", "video_path": str(fake.relative_to(root)),
                             "video_sha256": sha256_file(fake), "face_donor": donor})
                quality_audits[quality] = metadata
            audits.append({"subject": subject, "utterance": sentence, "original_frames": len(frame_paths),
                           "sidecar_samples": len(pcm), "original_to_sidecar_zero_lag_correlation": correlation,
                           "qualities": quality_audits})
        print(f"AUDIT subject={subject} completed={number}/32", flush=True)
    if (len(rows), len(audits), len(donor_map)) != (960, 320, 32):
        raise ValueError("unexpected complete paired benchmark count")
    if any(donor_map.get(donor) != subject for subject, donor in donor_map.items()):
        raise ValueError("donor graph is not the documented 16 disjoint pairs")
    write_report(args.output, {"status": "external_diagnostic_identity_audit_pending", "confirmatory": False,
                 "dataset": "DeepfakeTIMIT_and_paired_VidTIMIT", "models_executed": 0,
                 "cross_dataset_identity_audit": "pending_not_audited_by_name_or_namespace",
                 "acquisition_report_sha256": sha256_file(completed), "rows": rows, "media_audit": audits,
                 "counts": {"real": 320, "fake_hq": 320, "fake_lq": 320, "subjects": 32, "donor_pair_clusters": 16},
                 "sources": ["https://zenodo.org/records/4068245", "https://zenodo.org/records/158963"],
                 "media_confound": "original_JPEG_vs_fake_H264_video_unresolved",
                 "audio_contract": "published_16k_PCM_sidecar_shared_by_real_HQ_LQ_verified_against_32k_original",
                 "donor_map": donor_map})
    print(f"MANIFEST saved={args.output}", flush=True)


if __name__ == "__main__":
    main()
