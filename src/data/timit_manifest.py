"""Separate TIMIT acquisition provenance from reproducible input identity."""

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path


def acquisition_content_sha256(receipt):
    """Keep every acquisition field except the UTC completion time."""
    content = dict(receipt)
    timestamp = content.pop("completed_utc", None)
    if not isinstance(timestamp, str) or datetime.fromisoformat(timestamp).utcoffset() != timedelta(0):
        raise ValueError("expected a UTC completion timestamp")
    payload = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def manifest_bytes(manifest, receipt, frozen_acquisition=None, expected_v1_sha256=None):
    """Serialize a deterministic manifest or reconstruct the exact archived v1."""
    content_sha = acquisition_content_sha256(receipt)
    if frozen_acquisition is None:
        data = {**manifest, "manifest_version": 2, "acquisition_content_sha256": content_sha}
        return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")

    # v1 bound the entire receipt, timestamp included. Rebuild its original
    # field order and require the *complete* historical digest before writing.
    archived = Path(frozen_acquisition).read_bytes()
    if acquisition_content_sha256(json.loads(archived)) != content_sha:
        raise ValueError("acquisition differs from the archived receipt")
    data = {}
    for key, value in manifest.items():
        if key == "rows":
            data["acquisition_report_sha256"] = hashlib.sha256(archived).hexdigest()
        data[key] = value
    payload = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if hashlib.sha256(payload).hexdigest() != expected_v1_sha256:
        raise ValueError("reconstructed manifest differs from frozen v1")
    return payload


def verified_manifest(path, protocol, root):
    """Verify the exact bytes used for inference, without accepting a new pin."""
    payload = Path(path).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != protocol["manifest_sha256"]:
        raise ValueError("external input manifest differs from the pinned protocol")
    manifest = json.loads(payload)
    if (manifest["counts"] != protocol["expected_counts"] or manifest["confirmatory"] is not False
            or manifest["status"] != "external_diagnostic_identity_audit_pending"):
        raise ValueError("external diagnostic manifest has a different cohort or audit status")
    provenance = {"manifest_sha256": digest, "protocol": protocol["protocol"]}
    version = manifest.get("manifest_version", 1)
    if version == 2:
        receipt = (Path(root) / "acquisition_completed.json").read_bytes()
        content_sha = acquisition_content_sha256(json.loads(receipt))
        if content_sha != manifest["acquisition_content_sha256"]:
            raise ValueError("acquisition differs from the pinned manifest")
        provenance.update(acquisition_content_sha256=content_sha,
                          acquisition_report_sha256=hashlib.sha256(receipt).hexdigest())
    elif version != 1:
        raise ValueError("unknown external manifest version")
    return manifest, provenance
