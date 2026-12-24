import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_release_manifest import build_manifest


class ReleaseManifestTests(unittest.TestCase):
    def test_manifest_binds_exact_approval_bytes_and_model_version(self):
        approval = {
            "modelVersion": "vbi-test-1",
            "modelVersionMatchesCurrent": True,
            "reportProvenance": {
                "modelVersion": "vbi-test-1",
                "sourceSha256": "backtest-hash",
            },
        }
        raw = json.dumps(approval, separators=(",", ":")).encode()
        manifest = build_manifest(raw, "commit-123")
        import hashlib
        self.assertEqual(manifest["modelVersion"], "vbi-test-1")
        self.assertEqual(manifest["approvalSha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(manifest["backtestSha256"], "backtest-hash")
        self.assertEqual(manifest["sourceCommit"], "commit-123")

    def test_manifest_rejects_model_version_mismatch(self):
        approval = {
            "modelVersion": "vbi-test-1",
            "modelVersionMatchesCurrent": False,
            "reportProvenance": {"modelVersion": "vbi-test-0", "sourceSha256": "x"},
        }
        with self.assertRaises(ValueError):
            build_manifest(json.dumps(approval).encode(), "commit-123")

    def test_manifest_rejects_missing_backtest_provenance(self):
        approval = {
            "modelVersion": "vbi-test-1",
            "modelVersionMatchesCurrent": True,
            "reportProvenance": {"modelVersion": "vbi-test-1"},
        }
        with self.assertRaises(ValueError):
            build_manifest(json.dumps(approval).encode(), "commit-123")

    def test_dashboard_and_both_release_workflows_enforce_manifest(self):
        dashboard = Path("index.html").read_text(encoding="utf-8")
        pages = Path(".github/workflows/deploy-pages.yml").read_text(encoding="utf-8")
        android = Path(".github/workflows/android-apk.yml").read_text(encoding="utf-8")
        self.assertIn("releaseIntegrityPromise", dashboard)
        self.assertIn("crypto.subtle.digest('SHA-256'", dashboard)
        self.assertIn("releaseIntegrityPromise.then(()=>fetch('./data/fixtures.json'", dashboard)
        self.assertIn("python scripts/generate_release_manifest.py", pages)
        self.assertIn("python scripts/generate_release_manifest.py", android)


if __name__ == "__main__":
    unittest.main()
