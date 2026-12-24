#!/usr/bin/env python3
"""Fail-closed, league- and market-specific production activation checks."""
from datetime import datetime
from pathlib import Path
import json

MODEL_VERSION = "vbi-poisson-2026-12-24.1"

def load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

def market_is_approved(market, league_id, activation, approval_report, model_version=MODEL_VERSION):
    """Require explicit human approval and current league-specific holdout evidence."""
    if not isinstance(activation, dict) or not isinstance(approval_report, dict):
        return False
    if activation.get("schemaVersion") != 2 or activation.get("modelVersion") != model_version:
        return False
    if approval_report.get("schemaVersion") != 2 or league_id is None:
        return False
    provenance = approval_report.get("reportProvenance")
    if not isinstance(provenance, dict):
        return False
    evidence_sha = provenance.get("sourceSha256")
    if (not isinstance(evidence_sha, str) or len(evidence_sha) != 64
            or any(char not in "0123456789abcdef" for char in evidence_sha.lower())):
        return False
    matches = [item for item in activation.get("approvedMarkets", [])
               if isinstance(item, dict) and item.get("market") == market
               and str(item.get("leagueId")) == str(league_id)]
    if len(matches) != 1:
        return False
    item = matches[0]
    if item.get("approved") is not True or item.get("modelVersion") != model_version:
        return False
    if item.get("evidenceSha256") != evidence_sha:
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
        # Side-specific approval uses only that side own chronological evidence.
        return (side_rows.get(market) or {}).get("status") == "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"
    status = ((leagues[0].get("markets") or {}).get(market) or {}).get("status")
    if status != "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW":
        return False
    if market == "team_to_score":
        # A Team-to-Score pick selects one side. At least one side must pass
        # its own league-specific holdout; the unselected side cannot veto it.
        if not any(
            (side_rows.get(side) or {}).get("status") == "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"
            for side in ("home_team_to_score", "away_team_to_score")
        ):
            return False
    return True

def load_activation_state(activation_path="data/market_activation.json",
                          report_path="data/model_approval.json"):
    return load_json(activation_path), load_json(report_path)
