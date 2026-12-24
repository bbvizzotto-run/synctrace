"""Require a curated person-identity mapping before cross-dataset evaluation."""

import hashlib
import json
from pathlib import Path

from src.engine.reporting import sha256_file


def identity_set_sha256(identities):
    return hashlib.sha256("\n".join(sorted(set(identities))).encode()).hexdigest()


def validate_external_identities(rows, state, target_dataset, audit_path):
    source_dataset = state["config"]["data"]["benchmark"]
    if not target_dataset or target_dataset == source_dataset:
        raise ValueError("cross-dataset evaluation requires a distinct target dataset")
    audit = json.loads(Path(audit_path).read_text())
    if audit.get("source_dataset") != source_dataset or audit.get("target_dataset") != target_dataset:
        raise ValueError("identity audit dataset names do not match this evaluation")
    if not all(isinstance(audit.get(key), str) and audit[key].strip()
               for key in ("verified_by", "verification_method", "evidence")):
        raise ValueError("identity audit requires a curator, verification method and evidence")
    source_ids = {identity for split in state["data_split"]["splits"].values()
                  for identity in split["identities"]}
    target_ids = set()
    for row in rows:
        encoded = row.get("identity_ids", "").strip()
        if row["label"] == "fake" and not encoded:
            raise ValueError("external fake rows require explicit identity_ids including all donors")
        target_ids.update(value.strip() for value in encoded.split(";") if value.strip())
        target_ids.add(row["speaker_id"].strip())
    for name, identities in (("source", source_ids), ("target", target_ids)):
        if audit.get(name + "_identity_sha256") != identity_set_sha256(identities):
            raise ValueError(f"identity audit {name} identity set hash mismatch")
    mapping = audit.get("canonical_identity_map", {})
    required = {"source:" + identity for identity in source_ids} | {
        "target:" + identity for identity in target_ids}
    if any(not isinstance(mapping.get(key), str) or not mapping[key].strip() for key in required):
        raise ValueError("identity audit must map every source and target ID to a canonical person ID")
    source_people = {mapping["source:" + identity].strip() for identity in source_ids}
    target_people = {mapping["target:" + identity].strip() for identity in target_ids}
    if source_people & target_people:
        raise ValueError("cross-dataset identity overlap detected in canonical person IDs")
    return {"identity_audit_sha256": sha256_file(audit_path),
            "source_dataset": source_dataset, "target_dataset": target_dataset,
            "n_source_identities": len(source_ids), "n_target_identities": len(target_ids),
            "canonical_people_overlap": 0,
            "verification_scope": "curated_identity_mapping_not_automatic_biometric_verification"}
