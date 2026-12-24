"""Acquire paired official TIMIT data without model inference or head sequences.

Network operations are sequential. Selected VidTIMIT ZIP members are verified
by ZIP CRC and SHA256; a partial archive is never called whole-MD5-verified.
"""

import argparse
import hashlib
import json
import stat
import tarfile
import urllib.request
import wave
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from src.data.remote_archive import (
    RangeZipReader,
    safe_member_path,
    selected_entry_ranges,
)
from src.data.timit_manifest import acquisition_content_sha256

DEEPFAKE_SHA = "9291bb413e0998484a3fbd7f875a3ec08f33093a6056dbcd746dfcf311650b59"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def persist(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"existing file differs: {path}")
    else:
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_bytes(data)
        temporary.replace(path)


def write_json(path, obj):
    persist(path, (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode())


def record_completion(path, metadata):
    receipt = {**metadata, "completed_utc": datetime.now(UTC).isoformat()}
    if path.exists():
        # A replay must retain the original receipt and its historical hash.
        previous = json.loads(path.read_bytes())
        if acquisition_content_sha256(previous) != acquisition_content_sha256(receipt):
            raise ValueError(f"existing acquisition differs: {path}")
        return
    write_json(path, receipt)


def get(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def extract_fakes(root):
    archive_path = root / "DeepfakeTIMIT.tar.gz"
    if digest(archive_path.read_bytes()) != DEEPFAKE_SHA:
        raise ValueError("DeepfakeTIMIT publisher-verified archive changed")
    files, names = [], set()
    with tarfile.open(archive_path) as archive:
        members = archive.getmembers()
        if sum(item.size for item in members) > 300_000_000:
            raise ValueError("unexpected expanded tar size")
        for member in members:
            relative = safe_member_path(member.name)
            if member.name in names or not (member.isfile() or member.isdir()):
                raise ValueError("duplicate or special tar entry")
            names.add(member.name)
            if member.isdir():
                continue
            data = archive.extractfile(member).read()
            if len(data) != member.size:
                raise ValueError("truncated tar entry")
            persist(root / relative, data)
            files.append({"path": str(relative), "bytes": len(data), "sha256": digest(data)})
    write_json(root / "deepfake_extraction.json", {"archive_sha256": DEEPFAKE_SHA, "files": files})
    wanted = {}
    for video in sorted((root / "DeepfakeTIMIT/higher_quality").glob("*/*.avi")):
        subject, sentence = video.parent.name, video.name.split("-video-")[0]
        donor = video.stem.split("-video-")[1]
        wanted.setdefault(subject, []).append(sentence)
        low = root / "DeepfakeTIMIT/lower_quality" / subject / video.name
        if not low.is_file() or donor == subject:
            raise ValueError("missing quality pair or invalid donor")
        waves = []
        for quality in ("higher_quality", "lower_quality"):
            with wave.open(str(root / "DeepfakeTIMIT" / quality / subject / (sentence + ".wav"))) as stream:
                if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
                    raise ValueError("unexpected published sidecar PCM format")
                waves.append(stream.readframes(stream.getnframes()))
        if waves[0] != waves[1]:
            raise ValueError("published quality variants have different audio")
    if len(wanted) != 32 or any(len(sentences) != 10 for sentences in wanted.values()):
        raise ValueError("unexpected DeepfakeTIMIT population")
    return wanted


def acquire_subject(root, subject, sentences, entry):
    reader = RangeZipReader(entry["links"]["self"], entry["size"], root / "ranges" / subject)
    reader.prefetch(max(0, entry["size"] - 1024**2), entry["size"])
    with zipfile.ZipFile(reader) as archive:
        infos = archive.infolist()
        selected, seen = [], set()
        for info in infos:
            path = safe_member_path(info.filename)
            if info.filename in seen or stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ValueError("duplicate ZIP name or symlink")
            seen.add(info.filename)
            speech_frame = (len(path.parts) == 4 and path.parts[:2] == (subject, "video")
                            and path.parts[2] in sentences and path.parts[3].isdigit())
            speech_audio = (len(path.parts) == 3 and path.parts[:2] == (subject, "audio")
                            and path.stem in sentences and path.suffix == ".wav")
            if speech_frame or speech_audio:
                if info.file_size > 2_000_000 or info.flag_bits & 1:
                    raise ValueError("unexpected JPEG member size or encryption")
                selected.append(info)
        if {Path(info.filename).parts[2] for info in selected if "/video/" in info.filename} != set(sentences):
            raise ValueError("missing authentic speech sequence")
        if {Path(info.filename).stem for info in selected if "/audio/" in info.filename} != set(sentences):
            raise ValueError("missing authentic speech audio")
        if sum(info.file_size for info in selected) > 150_000_000:
            raise ValueError("unexpected selected expansion size")
        spans = selected_entry_ranges(infos, selected, archive.start_dir)
        print(f"ACQUIRE subject={subject} members={len(selected)} ranges={len(spans)} bytes={sum(b-a for a,b in spans)}", flush=True)
        files = []
        for start, stop in spans:
            reader.prefetch(start, stop)
        for info in selected:
            data = archive.read(info)  # ZIP CRC is checked by zipfile.read.
            persist(root / "VidTIMIT" / safe_member_path(info.filename), data)
            files.append({"path": info.filename, "bytes": len(data), "zip_crc32": f"{info.CRC:08x}",
                          "sha256": digest(data)})
    report = {"subject": subject, "publisher_archive": {"key": entry["key"], "size": entry["size"],
              "checksum": entry["checksum"], "url": entry["links"]["self"]},
              "whole_archive_checksum_verified": False,
              "integrity": "selected_members_zip_crc32_and_sha256_cached_http_ranges_sha256",
              "selected_compressed_ranges": spans, "files": files}
    write_json(root / "subject_manifests" / (subject + ".json"), report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/raw/external_timit")
    parser.add_argument("--metadata", help="Optional saved official Zenodo 158963 API JSON")
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    wanted = extract_fakes(root)
    if args.extract_only:
        print(f"EXTRACT verified subjects={len(wanted)} fake_videos=640", flush=True)
        return
    metadata_path = root / "vidtimit_zenodo_158963.json"
    if not metadata_path.exists():
        persist(metadata_path, Path(args.metadata).read_bytes() if args.metadata else get("https://zenodo.org/api/records/158963"))
    metadata = json.loads(metadata_path.read_text())
    if metadata["id"] != 158963:
        raise ValueError("unexpected official record")
    pdf = root / "vidtimit_documentation.pdf"
    if not pdf.exists():
        persist(pdf, get("https://conradsanderson.id.au/vidtimit/zips/vidtimit_documentation.pdf"))
    notice = root / "vidtimit_publisher_page.html"
    if not notice.exists():
        persist(notice, get("https://conradsanderson.id.au/vidtimit/"))
    entries = {item["key"]: item for item in metadata["files"]}
    reports = []
    for subject, sentences in sorted(wanted.items()):
        report = acquire_subject(root, subject, sentences, entries[subject + ".zip"])
        reports.append({"subject": subject, "members": len(report["files"]),
                        "manifest_sha256": digest((root / "subject_manifests" / (subject + ".json")).read_bytes())})
        print(f"COMPLETE subjects={len(reports)}/{len(wanted)} subject={subject}", flush=True)
    record_completion(root / "acquisition_completed.json", {
        "subjects": reports, "fake_videos": 640, "authentic_sequences": 320,
        "deepfake_archive_sha256": DEEPFAKE_SHA, "models_executed": 0,
        "identity_audit": "pending_cross_dataset_and_pretraining",
        "vidtimit_documentation_sha256": digest(pdf.read_bytes()),
        "vidtimit_publisher_notice_sha256": digest(notice.read_bytes()),
    })


if __name__ == "__main__":
    main()
