"""Offline regression tests for repeat acquisition and the frozen v1 protocol."""

import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import yaml

from scripts import acquire_external_timit as acquire
from scripts import build_external_timit_manifest as build
from scripts import evaluate_external_timit as evaluate
from src.data.timit_manifest import (
    acquisition_content_sha256,
    manifest_bytes,
    verified_manifest,
)
from src.engine.reporting import sha256_file, write_report

FIRST = "2026-12-02T09:30:00+00:00"
LATER = "2026-12-24T11:00:00+00:00"


class TestManifest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.completed = self.root / "acquisition_completed.json"
        self.receipt = {"completed_utc": FIRST, "subjects": [{"subject": "A", "manifest_sha256": "a" * 64}]}
        acquire.write_json(self.completed, self.receipt)

    def test_repeat_preserves_original_receipt_and_rejects_changes(self):
        before = self.completed.read_bytes()
        acquire.record_completion(self.completed, {"subjects": self.receipt["subjects"]})
        self.assertEqual(self.completed.read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "existing acquisition differs"):
            acquire.record_completion(self.completed, {"subjects": []})
        self.assertEqual(self.completed.read_bytes(), before)

    def test_only_completion_time_is_ignored(self):
        digest = acquisition_content_sha256(self.receipt)
        self.assertEqual(digest, acquisition_content_sha256(dict(self.receipt, completed_utc=LATER)))
        self.assertNotEqual(digest, acquisition_content_sha256(dict(self.receipt, additional_field=1)))
        changed = {"subjects": [{"subject": "A", "manifest_sha256": "b" * 64}], "completed_utc": FIRST}
        self.assertNotEqual(digest, acquisition_content_sha256(changed))
        for value in [None, "", "2026-12-02", "invalid"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                acquisition_content_sha256(dict(self.receipt, completed_utc=value))

    def test_v1_exact_bytes_or_fail_closed(self):
        original = self.root / "v1.json"
        fields = {"status": "external_diagnostic_identity_audit_pending", "confirmatory": False}
        data = {"rows": [{"label": 0}], "counts": {"real": 1}}
        # The pre-fix writer included the raw receipt hash immediately before rows.
        write_report(original, {**fields, "acquisition_report_sha256": sha256_file(self.completed), **data})
        protocol = {"manifest_sha256": sha256_file(original), "expected_counts": data["counts"],
                    "protocol": "external_timit_diagnostic_v1"}
        manifest = {**fields, **data}
        fresh = dict(self.receipt, completed_utc=LATER)
        args = (self.completed, protocol["manifest_sha256"])
        self.assertEqual(manifest_bytes(manifest, fresh, *args), original.read_bytes())
        with self.assertRaisesRegex(ValueError, "archived receipt"):
            manifest_bytes(manifest, dict(fresh, subjects=[]), *args)
        with self.assertRaisesRegex(ValueError, "frozen v1"):
            manifest_bytes(dict(manifest, rows=[{"label": 1}]), fresh, *args)
        self.completed.unlink()
        self.assertEqual(verified_manifest(original, protocol, self.root)[0]["rows"], data["rows"])
        original.write_bytes(manifest_bytes(manifest, fresh))
        with self.assertRaisesRegex(ValueError, "pinned protocol"):
            verified_manifest(original, protocol, self.root)

    def test_full_cohort_two_clocks_and_changed_inputs(self):
        # Tiny placeholders exercise the real manifest builder and evaluator CLI.
        # Only media decoding and geometry checks are replaced.
        records = []
        for i in range(32):
            speaker, donor = f"s{i:02}", f"s{i ^ 1:02}"
            files = []
            for j in range(10):
                for quality in ("higher_quality", "lower_quality"):
                    directory = self.root / "DeepfakeTIMIT" / quality / speaker
                    directory.mkdir(parents=True, exist_ok=True)
                    (directory / f"{j}-video-{donor}.avi").write_bytes(b"fixture")
                    (directory / f"{j}.wav").write_bytes(b"fixture")
                for name in (f"{speaker}/video/{j}/1", f"{speaker}/audio/{j}.wav"):
                    path = self.root / "VidTIMIT" / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"fixture")
                    files.append({"path": name, "sha256": sha256_file(path)})
            report = self.root / "subject_manifests" / f"{speaker}.json"
            acquire.write_json(report, {"subject": speaker, "files": files})
            records.append({"subject": speaker, "manifest_sha256": sha256_file(report)})
        first, repeat = self.root / "first.json", self.root / "repeat.json"
        local = self.root / "local.yaml"
        protocol_hash = sha256_file(build.FROZEN_PROTOCOL)
        original = np.arange(1280, dtype=np.int16)
        sidecar = build.resample_poly(original.astype(np.float64), 1, 2).astype(np.int16)

        def generate(output, timestamp, *extra):
            write_report(self.completed, {"subjects": records, "completed_utc": timestamp})
            argv = ["build", "--root", str(self.root), "--output", str(output), *extra]
            with (patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()),
                  patch.object(build, "check_geometry", return_value=None),
                  patch.object(build, "read_pcm", lambda path, rate: original if rate == 32000 else sidecar),
                  patch.object(build, "probe_video", lambda path: {"frames": 1})):
                build.main()

        generate(first, FIRST, "--freeze-local-protocol", str(local))
        acquisition_hash = sha256_file(self.completed)
        generate(repeat, LATER)
        self.assertNotEqual(acquisition_hash, sha256_file(self.completed))
        self.assertEqual(first.read_bytes(), repeat.read_bytes())
        self.assertEqual(sha256_file(build.FROZEN_PROTOCOL), protocol_hash)
        protocol = yaml.safe_load(local.read_bytes())
        self.assertEqual(protocol["models"], yaml.safe_load(build.FROZEN_PROTOCOL.read_bytes())["models"])
        self.assertEqual(protocol["manifest_sha256"], sha256_file(first))
        manifest, audit = verified_manifest(repeat, protocol, self.root)
        self.assertEqual(len(manifest["rows"]), 960)
        self.assertEqual(audit["acquisition_report_sha256"], sha256_file(self.completed))
        argv = ["evaluate", "--root", str(self.root), "--protocol", str(local),
                "--manifest", str(repeat), "--verify-only"]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as stream:
            evaluate.main()
        self.assertEqual(json.loads(stream.getvalue())["manifest_sha256"], sha256_file(first))
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            generate(self.root / "new.json", LATER, "--freeze-local-protocol", str(local))
        changed = self.root / "changed.json"
        (self.root / "DeepfakeTIMIT/higher_quality/s00/0-video-s01.avi").write_bytes(b"changed")
        generate(changed, LATER)
        with self.assertRaisesRegex(ValueError, "pinned protocol"):
            verified_manifest(changed, protocol, self.root)
        write_report(self.completed, {"subjects": records, "completed_utc": LATER, "extra": True})
        with self.assertRaisesRegex(ValueError, "acquisition differs"):
            verified_manifest(first, protocol, self.root)
        report.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "subject manifest"):
            generate(self.root / "invalid.json", LATER)
