#!/usr/bin/env python3
"""Create a release manifest binding dashboard and Android bundles to one approval artifact."""
import hashlib
import json
import os
import subprocess
from pathlib import Path


def build_manifest(approval_bytes, backtest_bytes, source_commit):
    report = json.loads(approval_bytes.decode("utf-8"))
    backtest = json.loads(backtest_bytes.decode("utf-8"))
    version = report.get("modelVersion")
    provenance = report.get("reportProvenance") or {}
    if not version or provenance.get("modelVersion") != version:
        raise ValueError("Approval report model version is missing or inconsistent.")
    if report.get("modelVersionMatchesCurrent") is not True:
        raise ValueError("Approval report does not match the current model version.")
    if not provenance.get("sourceSha256"):
        raise ValueError("Approval report is missing its backtest provenance hash.")
    if backtest.get("modelVersion") != version:
        raise ValueError("Backtest artifact model version does not match the approval report.")
    canonical_backtest = json.dumps(
        backtest, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    actual_backtest_sha = hashlib.sha256(canonical_backtest).hexdigest()
    if actual_backtest_sha != provenance["sourceSha256"]:
        raise ValueError("Backtest artifact hash does not match approval provenance.")
    return {
        "schemaVersion": 1,
        "modelVersion": version,
        "approvalSha256": hashlib.sha256(approval_bytes).hexdigest(),
        "backtestSha256": provenance["sourceSha256"],
        "backtestFileSha256": hashlib.sha256(backtest_bytes).hexdigest(),
        "sourceCommit": source_commit,
    }


def main():
    approval_path = Path("data/model_approval.json")
    backtest_path = Path("data/backtest.json")
    if not approval_path.is_file() or not backtest_path.is_file():
        raise SystemExit("Cannot build release manifest: approval or backtest artifact is missing.")
    source_commit = os.environ.get("VITANGI_SOURCE_COMMIT", "").strip() or os.environ.get("GITHUB_SHA", "").strip()
    if not source_commit:
        source_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    manifest = build_manifest(approval_path.read_bytes(), backtest_path.read_bytes(), source_commit)
    Path("data/release_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "Release manifest created for model "
        + manifest["modelVersion"]
        + " with approval SHA-256 "
        + manifest["approvalSha256"]
    )


if __name__ == "__main__":
    main()
