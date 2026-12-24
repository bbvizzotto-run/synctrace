"""Archive the exact source bytes recorded by an experimental runtime manifest."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from src.engine.reporting import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    target = Path(args.output)
    if target.exists():
        parser.error("preserve previous source snapshots")
    runtime = json.loads(Path(args.report).read_text())["runtime"]
    manifest = runtime["source_manifest"]
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if digest != runtime["source_tree_sha256"]:
        parser.error("runtime source manifest does not match its fingerprint")
    payload = {}
    for name, expected in manifest.items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or sha256_file(path) != expected:
            parser.error(f"source no longer matches the experiment: {name}")
        payload[name] = path.read_bytes()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload["SOURCE_MANIFEST.json"] = (json.dumps({"source_tree_sha256": digest,
                                                 "source_manifest": manifest}, indent=2) + "\n").encode()
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in sorted(payload.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    print(f"METRIC source_snapshot={target} sha256={sha256_file(target)} files={len(manifest)}")


if __name__ == "__main__":
    main()
