#!/usr/bin/env python3
"""Fail-closed, market-specific model approval readiness report.

This module never activates the prediction model. It only determines whether
market evidence is strong enough to request independent human sign-off.
"""
import hashlib
import json
import math
from pathlib import Path

REQUIRED_MARKETS = (
    "over_1_5",
    "team_to_score",
    "btts",
    "straight_win",
)

REQUIREMENTS = {
    "minimum_training_selections": 100,
    "minimum_holdout_selections": 100,
    "minimum_brier_skill_score": 0.0,
    "maximum_calibration_gap": 0.05,
    "maximum_expected_calibration_error": 0.05,
    "maximum_calibration_error": 0.10,
}


def _number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False



def _valid_count(value, minimum=0):
    """Accept only genuine, non-negative integer sample counts."""
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= minimum
    )


def _valid_metric(value):
    """Accept finite probability/calibration metrics in their valid range."""
    return _number(value) and 0 <= value <= 1

def assess_market(market_data):
    """Assess threshold-qualified picks using only their untouched holdout."""
    market_data = market_data if isinstance(market_data, dict) else {}
    selected = market_data.get("thresholdSelectionHoldout")
    selected = selected if isinstance(selected, dict) else {}
    calibrated = selected.get("calibrated")
    calibrated = calibrated if isinstance(calibrated, dict) else {}
    checks = {
        "training_sample": _valid_count(
            selected.get("trainingObservations"),
            REQUIREMENTS["minimum_training_selections"],
        ),
        "holdout_sample": _valid_count(
            selected.get("observations"),
            REQUIREMENTS["minimum_holdout_selections"],
        ),
        "calibrated_holdout_available": bool(calibrated),
        "positive_brier_skill": _valid_metric(calibrated.get("brierSkillScore"))
        and calibrated["brierSkillScore"] > REQUIREMENTS["minimum_brier_skill_score"],
        "calibration_gap": _valid_metric(calibrated.get("absoluteCalibrationGap"))
        and calibrated["absoluteCalibrationGap"] <= REQUIREMENTS["maximum_calibration_gap"],
        "expected_calibration_error": _valid_metric(calibrated.get("expectedCalibrationError"))
        and calibrated["expectedCalibrationError"] <= REQUIREMENTS["maximum_expected_calibration_error"],
        "maximum_calibration_error": _valid_metric(calibrated.get("maximumCalibrationError"))
        and calibrated["maximumCalibrationError"] <= REQUIREMENTS["maximum_calibration_error"],
        # Equal-frequency bins expose local overconfidence hidden by sparse
        # fixed-width bins. Missing diagnostics fail closed for approval.
        "equal_frequency_expected_calibration_error": _number(
            calibrated.get("equalFrequencyExpectedCalibrationError")
        ) and _valid_metric(calibrated.get("equalFrequencyExpectedCalibrationError"))
        and calibrated["equalFrequencyExpectedCalibrationError"]
        <= REQUIREMENTS["maximum_expected_calibration_error"],
        "equal_frequency_maximum_calibration_error": _valid_metric(
            calibrated.get("equalFrequencyMaximumCalibrationError")
        ) and calibrated["equalFrequencyMaximumCalibrationError"]
        <= REQUIREMENTS["maximum_calibration_error"],
    }
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "status": "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW" if not failed else "NOT_READY",
        "checks": checks,
        "failedChecks": failed,
        "trainingSelections": selected.get("trainingObservations", 0),
        "holdoutSelections": selected.get("observations", 0),
        "calibratedHoldout": calibrated or None,
    }



def assess_team_to_score_sides(market_data):
    """Report home/away Team-to-Score evidence independently, never pooling sides."""
    market_data = market_data if isinstance(market_data, dict) else {}
    sides = {}
    for side in ("home_team_to_score", "away_team_to_score"):
        row = market_data.get(side)
        row = row if isinstance(row, dict) else {}
        # recentChronologicalHoldout stores selected-pick evidence under
        # each market's thresholdSelectionHoldout object.
        chronological = row.get("chronologicalHoldout")
        chronological = chronological if isinstance(chronological, dict) else {}
        selected = row.get("thresholdSelectionHoldout")
        if not isinstance(selected, dict):
            selected = chronological.get("thresholdSelectionHoldout")
        selected = selected if isinstance(selected, dict) else {}
        sides[side] = assess_market({
            "thresholdSelectionHoldout": selected
        })
    eligible_sides = [
        side for side, result in sides.items()
        if result["status"] == "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"
    ]
    all_sides_eligible = len(eligible_sides) == len(sides)
    return {
        "status": (
            "BOTH_SIDES_ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"
            if all_sides_eligible else
            "PARTIAL_SIDE_EVIDENCE_ONLY"
            if eligible_sides else "NOT_READY"
        ),
        "allSidesEligible": all_sides_eligible,
        "eligibleSides": eligible_sides,
        "sides": sides,
        "sideSelectionCounts": {
            side: {
                "trainingSelections": result["trainingSelections"],
                "holdoutSelections": result["holdoutSelections"],
            }
            for side, result in sides.items()
        },
        "note": "Home and away require separate approval evidence. Counts and calibration are never pooled; one passing side cannot approve the combined market.",
    }


def _team_to_score_market_assessment(side_assessment):
    """Require both independently evaluated sides; never report pooled sample counts."""
    side_assessment = side_assessment if isinstance(side_assessment, dict) else {}
    sides = side_assessment.get("sides", {})
    sides = sides if isinstance(sides, dict) else {}
    all_sides_eligible = side_assessment.get("allSidesEligible") is True
    failed_sides = [
        side for side in ("home_team_to_score", "away_team_to_score")
        if not isinstance(sides.get(side), dict)
        or sides[side].get("status") != "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"
    ]
    return {
        "status": "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW" if all_sides_eligible else "NOT_READY",
        "checks": {
            "home_side_independently_eligible": "home_team_to_score" not in failed_sides,
            "away_side_independently_eligible": "away_team_to_score" not in failed_sides,
        },
        "failedChecks": [f"{side}_not_independently_eligible" for side in failed_sides],
        # Deliberately no aggregate trainingSelections/holdoutSelections.
        "sideSelectionCounts": side_assessment.get("sideSelectionCounts", {}),
        "eligibleSides": side_assessment.get("eligibleSides", []),
        "note": "Both home and away sides must independently pass all evidence gates. Side counts remain separate.",
    }


def assess_league(league_data):
    """Assess a league using only its own chronological selected-pick holdouts."""
    league_data = league_data if isinstance(league_data, dict) else {}
    market_data = league_data.get("markets", {})
    market_data = market_data if isinstance(market_data, dict) else {}
    assessments = {}
    missing = [market for market in REQUIRED_MARKETS if market not in market_data]
    for market in REQUIRED_MARKETS:
        league_market = market_data.get(market)
        league_market = league_market if isinstance(league_market, dict) else {}
        holdout = league_market.get("chronologicalHoldout")
        holdout = holdout if isinstance(holdout, dict) else {}
        assessments[market] = assess_market({
            "thresholdSelectionHoldout": holdout.get("thresholdSelectionHoldout")
        })
    team_to_score_sides = assess_team_to_score_sides(market_data)
    assessments["team_to_score"] = _team_to_score_market_assessment(team_to_score_sides)
    # Build this league's market-level view after the side-aware override.
    market_review_readiness = {
        market: {
            "status": assessment["status"],
            "failedChecks": assessment["failedChecks"],
            "trainingSelections": assessment.get("trainingSelections"),
            "holdoutSelections": assessment.get("holdoutSelections"),
            "sideSelectionCounts": assessment.get("sideSelectionCounts"),
        }
        for market, assessment in assessments.items()
    }
    ready = not missing and team_to_score_sides["allSidesEligible"] and all(
        item["status"] == "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"
        for item in assessments.values()
    )
    return {
        "leagueId": (league_data or {}).get("leagueId"),
        "league": (league_data or {}).get("league", "Unknown"),
        "status": "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW" if ready else "NOT_READY",
        "markets": assessments,
        "teamToScoreSideAssessments": team_to_score_sides,
        "marketReviewReadiness": market_review_readiness,
        "marketSummary": {
            "marketsEligibleForIndependentHumanReview": sum(
                item["status"] == "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"
                for item in assessments.values()
            ),
            "marketsNotReady": sum(
                item["status"] == "NOT_READY" for item in assessments.values()
            ),
        },
        "missingMarkets": missing,
        "note": "League evidence is assessed independently; pooled results cannot substitute for league-specific evidence.",
    }


def _registered_league_breakdown(league_breakdown, coverage_audit):
    """Represent every provider-available league, including zero-fixture leagues."""
    if not isinstance(coverage_audit, dict):
        return league_breakdown, {"status": "NOT_SUPPLIED", "registeredLeagueCount": None,
                                  "fixtureLeagueCount": None, "missingFixtureLeagueIds": []}
    audit_status = coverage_audit.get("availabilityAuditStatus")
    available = coverage_audit.get("availableLeagues")
    if audit_status != "available":
        return league_breakdown, {
            "status": "UNAVAILABLE",
            "registeredLeagueCount": len(available) if isinstance(available, list) else None,
            "fixtureLeagueCount": None,
            "missingFixtureLeagueIds": [],
        }
    if not isinstance(available, list):
        return league_breakdown, {"status": "INVALID_AVAILABLE_LEAGUES", "registeredLeagueCount": 0,
                                  "fixtureLeagueCount": 0, "missingFixtureLeagueIds": []}

    # A provider audit is an approval input, not descriptive metadata. Validate
    # the complete league partition before using it: malformed, duplicate,
    # omitted, or foreign IDs must never make coverage appear complete.
    valid_rows = [
        row for row in available
        if isinstance(row, dict)
        and isinstance(row.get("id"), int) and not isinstance(row.get("id"), bool)
        and row.get("id") > 0
        and isinstance(row.get("name"), str) and bool(row.get("name").strip())
    ]
    available_ids = [row["id"] for row in valid_rows]
    fixture_values = coverage_audit.get("leaguesWithFixtures")
    without_values = coverage_audit.get("availableLeaguesWithoutFixturesInWindow")
    without_values = without_values if isinstance(without_values, list) else None
    fixture_values = fixture_values if isinstance(fixture_values, list) else None
    fixture_ids = fixture_values if fixture_values is not None else []
    without_ids = [
        row.get("id") for row in without_values
        if isinstance(row, dict)
    ] if without_values is not None else []
    partition_valid = (
        len(valid_rows) == len(available)
        and len(set(available_ids)) == len(available_ids)
        and fixture_values is not None
        and without_values is not None
        and all(isinstance(value, int) and not isinstance(value, bool) and value > 0
                for value in fixture_ids)
        and len(set(fixture_ids)) == len(fixture_ids)
        and len(without_ids) == len(without_values)
        and all(isinstance(value, int) and not isinstance(value, bool) and value > 0
                for value in without_ids)
        and len(set(without_ids)) == len(without_ids)
        and set(fixture_ids).isdisjoint(without_ids)
        and set(fixture_ids).issubset(set(available_ids))
        and set(without_ids).issubset(set(available_ids))
        and set(fixture_ids).union(without_ids) == set(available_ids)
        and (
            coverage_audit.get("availableLeagueCount") is None
            or coverage_audit.get("availableLeagueCount") == len(available)
        )
    )
    if not partition_valid:
        return league_breakdown, {
            "status": "INVALID_COVERAGE_AUDIT",
            "registeredLeagueCount": len(available),
            "fixtureLeagueCount": len(set(fixture_ids)) if fixture_values is not None else None,
            "missingFixtureLeagueIds": [],
        }
    fixture_ids = set(fixture_ids)
    without_ids = set(without_ids)
    result = dict(league_breakdown)
    missing_ids = []
    for row in available:
        if not isinstance(row, dict):
            continue
        league_id, name = row.get("id"), row.get("name")
        if not isinstance(league_id, int) or isinstance(league_id, bool) or not isinstance(name, str):
            continue
        existing_key = next((
            key for key, value in result.items()
            if isinstance(value, dict) and value.get("leagueId") == league_id
        ), None)
        key = existing_key if existing_key is not None else f"{league_id}::{name}"
        coverage_status = (
            "HAS_FIXTURES_IN_WINDOW" if league_id in fixture_ids else
            "NO_FIXTURES_IN_WINDOW" if league_id in without_ids else
            "NO_BACKTEST_ROWS"
        )
        if existing_key is None:
            result[key] = {
                "leagueId": league_id,
                "league": name,
                "markets": {},
                "coverageStatus": coverage_status,
                "fixtureCount": 0,
            }
        else:
            # Provider coverage is authoritative for the audited window.
            # Never let a stale/pre-existing backtest row bypass a current
            # zero-fixture or missing-row status.
            result[key] = dict(result[key])
            result[key]["coverageStatus"] = coverage_status
            result[key].setdefault("fixtureCount", 0)
        if coverage_status != "HAS_FIXTURES_IN_WINDOW":
            missing_ids.append(league_id)
    return result, {
        "status": "COMPLETE" if audit_status == "available" and not missing_ids else
                  "GAPS_DETECTED" if audit_status == "available" else "UNAVAILABLE",
        "registeredLeagueCount": len(available),
        "fixtureLeagueCount": len(fixture_ids),
        "missingFixtureLeagueIds": missing_ids,
    }


def build_approval_report(backtest, coverage_audit=None):
    backtest = backtest if isinstance(backtest, dict) else {}
    recent = backtest.get("recentChronologicalHoldout", {})
    recent = recent if isinstance(recent, dict) else {}
    market_data = recent.get("markets", {})
    market_data = market_data if isinstance(market_data, dict) else {}
    assessments = {
        market: assess_market(market_data.get(market))
        for market in REQUIRED_MARKETS
    }
    team_to_score_sides = assess_team_to_score_sides(market_data)
    assessments["team_to_score"] = _team_to_score_market_assessment(team_to_score_sides)
    missing = [market for market in REQUIRED_MARKETS if market not in market_data]
    league_breakdown = backtest.get("leagueBreakdown", {})
    league_breakdown = league_breakdown if isinstance(league_breakdown, dict) else {}
    league_breakdown, league_coverage_summary = _registered_league_breakdown(
        league_breakdown, coverage_audit
    )
    league_assessments = {key: assess_league(value) for key, value in league_breakdown.items()}
    for key, assessment in league_assessments.items():
        source = league_breakdown.get(key, {})
        if isinstance(source, dict) and source.get("coverageStatus"):
            assessment["coverageStatus"] = source["coverageStatus"]
            assessment["fixtureCount"] = source.get("fixtureCount", 0)
            if source["coverageStatus"] != "HAS_FIXTURES_IN_WINDOW":
                assessment["status"] = "NOT_READY"
                assessment["coverageFailed"] = True
                assessment["failedChecks"] = list(assessment.get("failedChecks", [])) + [
                    "NO_FIXTURES_IN_WINDOW" if source["coverageStatus"] == "NO_FIXTURES_IN_WINDOW"
                    else "NO_BACKTEST_ROWS"
                ]
    # Missing league-level evidence must never pass through vacuous all([]).
    all_leagues_ready = bool(league_assessments) and all(
        item["status"] == "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"
        for item in league_assessments.values()
    )
    # Keep global model sign-off strict, but expose independent market
    # readiness so one weak market cannot hide a market that is reviewable.
    # League-level evidence remains separately visible and cannot be inferred
    # from pooled evidence.
    market_review_readiness = {
        market: {
            "status": assessment["status"],
            "failedChecks": assessment["failedChecks"],
            "trainingSelections": assessment.get("trainingSelections"),
            "holdoutSelections": assessment.get("holdoutSelections"),
            "sideSelectionCounts": assessment.get("sideSelectionCounts"),
        }
        for market, assessment in assessments.items()
    }
    all_ready = (
        not missing
        and all_leagues_ready
        and league_coverage_summary["status"] in ("COMPLETE", "NOT_SUPPLIED")
        and team_to_score_sides["allSidesEligible"]
        and all(
            item["status"] == "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"
            for item in assessments.values()
        )
    )
    # Readiness is reported per market AND per league. A weak BTTS model or
    # one weak league must not hide a different market/league pair that has
    # independently passed the evidence gates. This is visibility only:
    # it does not approve or activate any market.
    market_league_readiness = {}
    for market in REQUIRED_MARKETS:
        eligible_leagues = []
        for league_key, league in league_assessments.items():
            market_result = (league.get("markets") or {}).get(market) or {}
            # Per-market evidence is reviewable only when the league itself
            # passed its registered-window coverage gate. Stale market rows
            # cannot override a provider audit showing zero fixtures or gaps.
            if (
                league.get("status") == "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"
                and league.get("coverageStatus", "HAS_FIXTURES_IN_WINDOW") == "HAS_FIXTURES_IN_WINDOW"
                and market_result.get("status") == "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"
            ):
                eligible_leagues.append({
                    "leagueKey": league_key,
                    "leagueId": league.get("leagueId"),
                    "league": league.get("league"),
                })
        market_league_readiness[market] = {
            "status": "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW" if eligible_leagues else "NOT_READY",
            "eligibleLeagues": eligible_leagues,
            "eligibleLeagueCount": len(eligible_leagues),
        }
    any_market_league_ready = any(
        item["eligibleLeagueCount"] > 0
        for item in market_league_readiness.values()
    )
    readiness = (
        "READY_FOR_INDEPENDENT_HUMAN_SIGNOFF" if all_ready else
        "PARTIALLY_READY_FOR_INDEPENDENT_HUMAN_REVIEW" if any_market_league_ready else
        "NOT_READY"
    )
    # Hash the exact input artifact for reproducible audit and comparison.
    canonical_backtest = json.dumps(
        backtest, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    backtest_fingerprint = hashlib.sha256(canonical_backtest).hexdigest()
    return {
        "schemaVersion": 2,
        "reportProvenance": {
            "generator": "scripts/model_approval.py",
            "sourceArtifact": "data/backtest.json",
            "sourceSha256": backtest_fingerprint,
            "modelVersion": backtest.get("modelVersion"),
            "method": backtest.get("method"),
            "historyFixtures": backtest.get("historyFixtures", 0),
            "holdoutCutoff": recent.get("cutoff"),
            "reproducibleFrom": "data/backtest.json at the same model/code revision",
        },
        "modelApproval": "NOT_APPROVED",
        "activationAllowed": False,
        "readiness": readiness,
        "holdoutCutoff": recent.get("cutoff"),
        "historyFixtures": backtest.get("historyFixtures", 0),
        "requiredMarkets": list(REQUIRED_MARKETS),
        "requirements": dict(REQUIREMENTS),
        "markets": assessments,
        "teamToScoreSideAssessments": team_to_score_sides,
        "marketReviewReadiness": market_review_readiness,
        "marketLeagueReviewReadiness": market_league_readiness,
        "marketSummary": {
            "marketsEligibleForIndependentHumanReview": sum(
                item["status"] == "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"
                for item in assessments.values()
            ),
            "marketsNotReady": sum(
                item["status"] == "NOT_READY" for item in assessments.values()
            ),
        },
        "missingMarkets": missing,
        "leagueAssessments": league_assessments,
        "leagueCoverage": league_coverage_summary,
        "leagueSummary": {
            "leaguesEvaluated": len(league_assessments),
            "leaguesReadyForIndependentHumanReview": sum(item["status"] == "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW" for item in league_assessments.values()),
            "leaguesNotReady": sum(item["status"] == "NOT_READY" for item in league_assessments.values()),
        },
        "decision": (
            "Evidence gates passed. Independent human review and explicit approval are still required."
            if all_ready else
            "Some market/league pairs are eligible for independent review, but other required evidence is still missing. Do not approve or activate." if any_market_league_ready else
            "Do not approve or activate. No market/league pair has sufficient independent evidence."
        ),
        "safety": [
            "This report is a readiness assessment, not model approval.",
            "A software test pass or high historical hit rate cannot approve the model.",
            "Never treat missing, uncalibrated or undersampled evidence as a pass.",
            "Approval must be explicit, versioned and independently reviewed.",
        ],
    }


def main():
    source = Path("data/backtest.json")
    if not source.exists():
        raise SystemExit("data/backtest.json is missing; approval readiness cannot be assessed.")
    backtest = json.loads(source.read_text(encoding="utf-8"))
    coverage_path = Path("data/league_coverage.json")
    if not coverage_path.exists():
        raise SystemExit("data/league_coverage.json is missing; registered league coverage cannot be verified.")
    coverage_audit = json.loads(coverage_path.read_text(encoding="utf-8"))
    report = build_approval_report(backtest, coverage_audit=coverage_audit)
    target = Path("data/model_approval.json")
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "readiness": report["readiness"],
        "modelApproval": report["modelApproval"],
        "marketsReady": sum(
            item["status"] == "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"
            for item in report["markets"].values()
        ),
        "marketsRequired": len(REQUIRED_MARKETS),
    }, indent=2))


if __name__ == "__main__":
    main()
