import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_release_manifest import build_manifest


class ReleaseManifestTests(unittest.TestCase):
    def test_manifest_binds_exact_approval_bytes_and_model_version(self):
        import hashlib
        backtest = {"modelVersion": "vbi-test-1", "rows": [1, 2, 3]}
        backtest_raw = json.dumps(backtest).encode()
        canonical = json.dumps(backtest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        backtest_hash = hashlib.sha256(canonical).hexdigest()
        approval = {
            "modelVersion": "vbi-test-1",
            "modelVersionMatchesCurrent": True,
            "reportProvenance": {
                "modelVersion": "vbi-test-1",
                "sourceSha256": backtest_hash,
            },
        }
        raw = json.dumps(approval, separators=(",", ":")).encode()
        manifest = build_manifest(raw, backtest_raw, "commit-123")
        self.assertEqual(manifest["modelVersion"], "vbi-test-1")
        self.assertEqual(manifest["approvalSha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(manifest["backtestSha256"], backtest_hash)
        self.assertEqual(manifest["backtestFileSha256"], hashlib.sha256(backtest_raw).hexdigest())
        self.assertEqual(manifest["sourceCommit"], "commit-123")

    def test_manifest_rejects_model_version_mismatch(self):
        approval = {
            "modelVersion": "vbi-test-1",
            "modelVersionMatchesCurrent": False,
            "reportProvenance": {"modelVersion": "vbi-test-0", "sourceSha256": "x"},
        }
        with self.assertRaises(ValueError):
            build_manifest(json.dumps(approval).encode(), json.dumps({"modelVersion":"vbi-test-1"}).encode(), "commit-123")

    def test_manifest_rejects_missing_backtest_provenance(self):
        approval = {
            "modelVersion": "vbi-test-1",
            "modelVersionMatchesCurrent": True,
            "reportProvenance": {"modelVersion": "vbi-test-1"},
        }
        with self.assertRaises(ValueError):
            build_manifest(json.dumps(approval).encode(), json.dumps({"modelVersion":"vbi-test-1"}).encode(), "commit-123")
    def test_manifest_rejects_backtest_hash_mismatch(self):
        backtest = {"modelVersion": "vbi-test-1", "rows": [1]}
        approval = {
            "modelVersion": "vbi-test-1",
            "modelVersionMatchesCurrent": True,
            "reportProvenance": {"modelVersion": "vbi-test-1", "sourceSha256": "0" * 64},
        }
        with self.assertRaises(ValueError):
            build_manifest(json.dumps(approval).encode(), json.dumps(backtest).encode(), "commit-123")

    def test_dashboard_and_both_release_workflows_enforce_manifest(self):
        dashboard = Path("index.html").read_text(encoding="utf-8")
        pages = Path(".github/workflows/deploy-pages.yml").read_text(encoding="utf-8")
        android = Path(".github/workflows/android-apk.yml").read_text(encoding="utf-8")
        evidence = Path(".github/workflows/backtest-pr-evidence.yml").read_text(encoding="utf-8")
        self.assertIn("releaseIntegrityPromise", dashboard)
        self.assertIn("crypto.subtle.digest('SHA-256'", dashboard)
        self.assertIn("releaseIntegrityPromise.then(()=>fetch('./data/fixtures.json'", dashboard)
        self.assertIn("python scripts/generate_release_manifest.py", pages)
        self.assertIn("python scripts/generate_release_manifest.py", android)
        self.assertIn(
            'VITANGI_HISTORICAL_ORIGINAL_CERT_SHA256: "1EFAE29D767EB46562F73EE17D496E016E5A7F6C044239779B19E7CFE994A761"',
            android,
        )
        self.assertIn(
            'VITANGI_ROTATED_CERT_SHA256: "943726C69AC579E712D3977229B7B8AA530FB2837E541F5AD164270E956FE41D"',
            android,
        )
        self.assertIn('mode=diagnostic', android)
        self.assertIn('mode=original-pinned', android)
        self.assertIn('mode=rotated', android)
        self.assertIn("keytool -list -v", android)
        self.assertIn("not an update-compatible release", android)
        self.assertIn("reactivecircus/android-emulator-runner@v2", android)
        self.assertIn("adb install --no-streaming -r", android)
        self.assertIn("adb shell monkey -p com.vitangi.betintelligence 1", android)
        self.assertIn("adb shell pidof com.vitangi.betintelligence", android)
        self.assertIn("python scripts/backtest.py", evidence)
        self.assertIn("python scripts/probability_engine.py", evidence)
        self.assertIn("vitangi-pr-model-evidence", evidence)
        self.assertIn('approval.get("modelApproval") != "NOT_APPROVED"', evidence)


    def test_dashboard_shows_only_approved_qualified_picks_in_four_markets(self):
        dashboard = Path("index.html").read_text(encoding="utf-8")
        self.assertIn("x.modelValidated===true && x.decision==='QUALIFIED'", dashboard)
        self.assertNotIn("experimental-estimates", dashboard)
        self.assertNotIn("Core 12 Markets + Under 4.5", dashboard)
        self.assertNotIn('<option value="women">', dashboard)
        self.assertNotIn('<option value="amateur">', dashboard)
        self.assertNotIn('<option value="u21">', dashboard)
        self.assertIn("Team to score at least one goal", dashboard)
        self.assertIn(".slice(0,5)", dashboard)

if __name__ == "__main__":
    unittest.main()
