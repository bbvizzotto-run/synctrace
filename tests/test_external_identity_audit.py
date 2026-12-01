import json

import pytest

from src.data.identity_audit import identity_set_sha256, validate_external_identities


def _inputs(tmp_path):
    state = {"config": {"data": {"benchmark": "fakeavceleb"}}, "data_split": {"splits": {
        "train": {"identities": ["a"]}, "val": {"identities": ["b"]},
        "test": {"identities": ["c"]}}}}
    rows = [{"label": "fake", "speaker_id": "d", "identity_ids": "d;e"}]
    audit = {"source_dataset": "fakeavceleb", "target_dataset": "external",
             "verified_by": "curator", "verification_method": "dataset subject provenance",
             "evidence": "reviewed registry", "source_identity_sha256": identity_set_sha256(["a", "b", "c"]),
             "target_identity_sha256": identity_set_sha256(["d", "e"]),
             "canonical_identity_map": {"source:a": "person_a", "source:b": "person_b",
                                        "source:c": "person_c", "target:d": "person_d", "target:e": "person_e"}}
    path = tmp_path / "audit.json"
    return state, rows, audit, path


def test_external_audit_accepts_explicit_disjoint_mapping(tmp_path):
    state, rows, audit, path = _inputs(tmp_path)
    path.write_text(json.dumps(audit))
    assert validate_external_identities(rows, state, "external", path)["canonical_people_overlap"] == 0


@pytest.mark.parametrize("mutation, message", [
    (lambda a: a["canonical_identity_map"].update({"target:d": "person_a"}), "overlap"),
    (lambda a: a["canonical_identity_map"].pop("target:e"), "every"),
    (lambda a: a.update(evidence=""), "evidence"),
    (lambda a: a.update(target_identity_sha256="wrong"), "hash"),
])
def test_external_audit_rejects_missing_provenance_or_hidden_overlap(tmp_path, mutation, message):
    state, rows, audit, path = _inputs(tmp_path)
    mutation(audit)
    path.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match=message):
        validate_external_identities(rows, state, "external", path)


def test_external_audit_does_not_accept_an_implicit_donor_identity(tmp_path):
    state, rows, audit, path = _inputs(tmp_path)
    rows[0].pop("identity_ids")
    path.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="including all donors"):
        validate_external_identities(rows, state, "external", path)
