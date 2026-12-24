"""Audit paired official TIMIT media and freeze an external diagnostic manifest."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import yaml
from scipy.signal import resample_poly

from src.data.timit import read_pcm
from src.data.timit_manifest import manifest_bytes
from src.engine.reporting import sha256_file

FROZEN_PROTOCOL = Path(__file__).resolve().parents[1] / "config/external_timit_diagnostic_v1.yaml"


def check_geometry(path):
    import cv2

    image = cv2.imread(str(path))
    if image is None or image.shape != (384, 512, 3):
        raise ValueError("invalid authentic JPEG geometry")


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
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--frozen-acquisition", type=Path,
                      help="reconstruct v1 using the original acquisition_completed.json and verify its frozen pin")
    mode.add_argument("--freeze-local-protocol", type=Path,
                      help="write a separate local v2 protocol for future repeats of this acquisition")
    args = parser.parse_args()
    version = 1 if args.frozen_acquisition else 2
    output = args.output or Path(f"experiments/manifests/external_timit_v{version}.json")
    local = args.freeze_local_protocol
    if output.exists() or (local and (local.exists() or local.resolve() == output.resolve())):
        parser.error("preserve existing manifests and protocols and use distinct new paths")
    root = Path(args.root)
    completed = root / "acquisition_completed.json"
    if not completed.is_file():
        parser.error("complete the official data acquisition first")
    receipt = json.loads(completed.read_bytes())
    subjects = {item["subject"]: item for item in receipt["subjects"]}
    if len(subjects) != 32 or len(receipt["subjects"]) != 32:
        parser.error("expected 32 distinct subject manifests in the acquisition")
    rows, audits, donor_map = [], [], {}
    for number, directory in enumerate(sorted((root / "DeepfakeTIMIT/higher_quality").iterdir()), 1):
        if not directory.is_dir():
            continue
        subject = directory.name
        report_bytes = (root / "subject_manifests" / (subject + ".json")).read_bytes()
        if subject not in subjects or hashlib.sha256(report_bytes).hexdigest() != subjects[subject]["manifest_sha256"]:
            raise ValueError("subject manifest differs from the acquisition")
        report = json.loads(report_bytes)
        if report["subject"] != subject:
            raise ValueError("subject manifest names a different subject")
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
            if sha256_file(original_path) != source_files[original_path.relative_to(root / "VidTIMIT").as_posix()]["sha256"]:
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
                expected = source_files[frame.relative_to(root / "VidTIMIT").as_posix()]
                if sha256_file(frame) != expected["sha256"]:
                    raise ValueError("authentic frame changed after extraction")
                frame_records.append({"path": frame.relative_to(root).as_posix(), "sha256": expected["sha256"]})
            check_geometry(frame_paths[0])
            common = {"subject": subject, "utterance": sentence, "pair_cluster": group,
                      "audio_path": audio.relative_to(root).as_posix(), "audio_sha256": sha256_file(audio),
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
                if delta not in (0, 1):
                    raise ValueError("unexpected original/fake frame count difference")
                if abs(len(pcm) / 16000 - len(frame_paths) / 25) > 0.041:
                    raise ValueError("original video and sidecar durations differ")
                metadata["frame_count_difference_vs_original"] = delta
                metadata["analysis_horizon_frames"] = min(80, len(frame_paths))
                rows.append({**common, "id": f"{quality}/{subject}/{sentence}", "label": 1, "quality": quality,
                             "input_kind": "video", "video_path": fake.relative_to(root).as_posix(),
                             "video_sha256": sha256_file(fake), "face_donor": donor,
                             "video_frame_count": metadata["frames"]})
                quality_audits[quality] = metadata
            audits.append({"subject": subject, "utterance": sentence, "original_frames": len(frame_paths),
                           "sidecar_samples": len(pcm), "original_to_sidecar_zero_lag_correlation": correlation,
                           "qualities": quality_audits})
        print(f"AUDIT subject={subject} completed={number}/32", flush=True)
    if (len(rows), len(audits), len(donor_map)) != (960, 320, 32):
        raise ValueError("unexpected complete paired benchmark count")
    if any(donor == subject or donor_map.get(donor) != subject for subject, donor in donor_map.items()):
        raise ValueError("donor graph is not the documented 16 disjoint pairs")
    manifest = {
        "status": "external_diagnostic_identity_audit_pending", "confirmatory": False,
        "dataset": "DeepfakeTIMIT_and_paired_VidTIMIT", "models_executed": 0,
        "cross_dataset_identity_audit": "pending_not_audited_by_name_or_namespace",
        "rows": rows, "media_audit": audits,
        "counts": {"real": 320, "fake_hq": 320, "fake_lq": 320, "subjects": 32, "donor_pair_clusters": 16},
        "sources": ["https://zenodo.org/records/4068245", "https://zenodo.org/records/158963"],
        "media_confound": "original_JPEG_vs_fake_H264_video_unresolved",
        "audio_contract": "published_16k_PCM_sidecar_shared_by_real_HQ_LQ_verified_against_32k_original",
        "donor_map": donor_map,
    }
    protocol = yaml.safe_load(FROZEN_PROTOCOL.read_bytes())
    payload = manifest_bytes(manifest, receipt, args.frozen_acquisition, protocol["manifest_sha256"])
    digest = hashlib.sha256(payload).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(payload)
    if local:
        # Never update the published protocol or silently re-pin a repeat.
        protocol.update(protocol="external_timit_v2_local", manifest_sha256=digest,
                        source_protocol_sha256=sha256_file(FROZEN_PROTOCOL),
                        manifest_scope="independent_local_freeze")
        local.parent.mkdir(parents=True, exist_ok=True)
        with local.open("x", encoding="utf-8", newline="\n") as stream:
            yaml.safe_dump(protocol, stream, sort_keys=False)
        print(f"LOCAL protocol={local}", flush=True)
    print(f"MANIFEST saved={output} sha256={digest}", flush=True)


if __name__ == "__main__":
    main()
