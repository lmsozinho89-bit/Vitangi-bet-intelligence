#!/usr/bin/env python3
"""Fail-closed, league- and market-specific production activation checks."""
from datetime import datetime
from pathlib import Path
import hashlib
import json
import re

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
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}


def _has_current_report_provenance(report, model_version, backtest_path="data/backtest.json"):
    provenance = report.get("reportProvenance")
    if not isinstance(provenance, dict):
        return False
    fingerprint = provenance.get("sourceSha256")
    if not isinstance(fingerprint, str) or re.fullmatch(r"[0-9a-f]{64}", fingerprint) is None:
        return False
    # Verify provenance against the actual current source artifact. A well-formed
    # hash string alone is not evidence that this report describes this backtest.
    try:
        source = json.loads(Path(backtest_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    canonical_source = json.dumps(
        source, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    if not isinstance(source, dict) or hashlib.sha256(canonical_source).hexdigest() != fingerprint:
        return False
    # Bind every provenance identity field to the producer contract and
    # requested model version; otherwise a valid source hash could be paired
    # with a report that falsely claims another generator or artifact.
    if provenance.get("generator") != "scripts/model_approval.py":
        return False
    if provenance.get("sourceArtifact") != "data/backtest.json":
        return False
    if provenance.get("modelVersion") != model_version:
        return False
    if source.get("modelVersion") != model_version:
        return False
    if provenance.get("historyFixtures") != source.get("historyFixtures"):
        return False
    if provenance.get("method") != source.get("method"):
        return False
    source_holdout = source.get("recentChronologicalHoldout")
    source_holdout = source_holdout if isinstance(source_holdout, dict) else {}
    if provenance.get("holdoutCutoff") != source_holdout.get("cutoff"):
        return False
    if not isinstance(provenance.get("holdoutCutoff"), str) or not provenance["holdoutCutoff"].strip():
        return False
    fixtures = provenance.get("historyFixtures")
    if isinstance(fixtures, bool) or not isinstance(fixtures, int) or fixtures <= 0:
        return False
    return True


def market_is_approved(market, league_id, activation, approval_report, model_version=MODEL_VERSION,
                       backtest_path="data/backtest.json"):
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
    if not _has_current_report_provenance(approval_report, model_version, backtest_path):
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
                          report_path="data/model_approval.json"):
    return load_json(activation_path), load_json(report_path)
