#!/usr/bin/env python3
"""Fail-closed, league- and market-specific production activation checks."""
from datetime import datetime
from pathlib import Path
import hashlib
import json

MODEL_VERSION = "vbi-poisson-2026-12-14.2"
APPROVAL_REPORT_SCHEMA_VERSION = 2
APPROVABLE_MARKETS = {
    "over_1_5", "team_to_score", "btts", "straight_win",
    "home_team_to_score", "away_team_to_score",
}
REVIEW_ELIGIBLE = "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"


def load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _has_current_report_provenance(report, backtest, model_version):
    """Verify report provenance against the exact backtest artifact being consumed."""
    if not isinstance(report, dict) or not isinstance(backtest, dict):
        return False
    provenance = report.get("reportProvenance")
    if not isinstance(provenance, dict):
        return False
    if provenance.get("generator") != "scripts/model_approval.py":
        return False
    if provenance.get("sourceArtifact") != "data/backtest.json":
        return False
    if provenance.get("modelVersion") != model_version or backtest.get("modelVersion") != model_version:
        return False
    if not isinstance(backtest.get("method"), str) or not backtest["method"].strip():
        return False
    fingerprint = provenance.get("sourceSha256")
    if (not isinstance(fingerprint, str) or len(fingerprint) != 64
            or any(character not in "0123456789abcdef" for character in fingerprint)):
        return False
    canonical_backtest = json.dumps(
        backtest, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    expected_fingerprint = hashlib.sha256(canonical_backtest).hexdigest()
    if provenance.get("sourceSha256") != expected_fingerprint:
        return False
    recent = backtest.get("recentChronologicalHoldout")
    if not isinstance(recent, dict):
        return False
    cutoff = recent.get("cutoff")
    fixtures = backtest.get("historyFixtures")
    if not isinstance(cutoff, str) or not cutoff.strip() or provenance.get("holdoutCutoff") != cutoff:
        return False
    try:
        datetime.fromisoformat(cutoff)
    except ValueError:
        return False
    if isinstance(fixtures, bool) or not isinstance(fixtures, int) or fixtures <= 0:
        return False
    if provenance.get("historyFixtures") != fixtures or provenance.get("method") != backtest.get("method"):
        return False
    return True


def market_is_approved(market, league_id, activation, approval_report, backtest, model_version=MODEL_VERSION):
    """Require explicit human approval and current league-specific holdout evidence."""
    if not isinstance(activation, dict) or not isinstance(approval_report, dict):
        return False
    if market not in APPROVABLE_MARKETS or league_id is None:
        return False
    if activation.get("schemaVersion") != 1 or activation.get("modelVersion") != model_version:
        return False
    # Activation config schema and approval-report schema evolve independently.
    if approval_report.get("schemaVersion") != APPROVAL_REPORT_SCHEMA_VERSION:
        return False
    if not _has_current_report_provenance(approval_report, backtest, model_version):
        return False
    matches = [item for item in activation.get("approvedMarkets", [])
               if isinstance(item, dict) and item.get("market") == market
               and str(item.get("leagueId")) == str(league_id)]
    if len(matches) != 1:
        return False
    item = matches[0]
    if item.get("approved") is not True or item.get("modelVersion") != model_version:
        return False
    if not isinstance(item.get("approvedBy"), str) or not item["approvedBy"].strip():
        return False
    if not isinstance(item.get("approvedAt"), str):
        return False
    try:
        datetime.fromisoformat(item["approvedAt"].replace("Z", "+00:00"))
    except ValueError:
        return False
    leagues = [value for value in (approval_report.get("leagueAssessments") or {}).values()
               if isinstance(value, dict) and str(value.get("leagueId")) == str(league_id)]
    if len(leagues) != 1:
        return False
    side_assessment = leagues[0].get("teamToScoreSideAssessments") or {}
    side_rows = side_assessment.get("sides") or {}
    if market in {"home_team_to_score", "away_team_to_score"}:
        # Side-specific approval uses only that side's own chronological evidence.
        return (side_rows.get(market) or {}).get("status") == REVIEW_ELIGIBLE
    status = ((leagues[0].get("markets") or {}).get(market) or {}).get("status")
    # Aggregate Team-to-Score requires both sides. Cross-check the nested
    # side evidence instead of trusting a potentially inconsistent summary.
    if market == "team_to_score":
        return (
            status == REVIEW_ELIGIBLE
            and side_assessment.get("allSidesEligible") is True
            and all(
                (side_rows.get(side) or {}).get("status") == REVIEW_ELIGIBLE
                for side in ("home_team_to_score", "away_team_to_score")
            )
        )
    return status == REVIEW_ELIGIBLE


def load_activation_state(activation_path="data/market_activation.json",
                          report_path="data/model_approval.json",
                          backtest_path="data/backtest.json"):
    return (
        load_json(activation_path),
        load_json(report_path),
        load_json(backtest_path),
    )
