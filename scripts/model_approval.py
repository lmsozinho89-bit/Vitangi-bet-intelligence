#!/usr/bin/env python3
"""Fail-closed, market-specific model approval readiness report.

This module never activates the prediction model. It only determines whether
market evidence is strong enough to request independent human sign-off.
"""
import hashlib
import json
import math
from pathlib import Path

try:
    from .probability_engine import MODEL_VERSION, THRESHOLDS
except ImportError:
    from probability_engine import MODEL_VERSION, THRESHOLDS

REQUIRED_MARKETS = (
    "over_1_5",
    "over_2_5",
    "under_2_5",
    "under_3_5",
    "under_4_5",
    "either_team_to_score",
    "home_team_to_score",
    "away_team_to_score",
    "team_to_score",
    "btts",
    "btts_no",
    "home_win",
    "away_win",
    "draw",
    "double_chance",
    "straight_win",
)

# The twelve core product markets requested for the VBI launch. Other
# assessments remain useful diagnostics, but must not inflate the product
# readiness headline (for example, either_team_to_score is a diagnostic).
LAUNCH_FOUR_MARKETS = (
    "team_to_score",
    "btts",
    "straight_win",
    "over_1_5",
)

# Retain the broader diagnostic and historical review set independently.
CORE_TWELVE_MARKETS = (
    "over_1_5",
    "over_2_5",
    "under_2_5",
    "under_3_5",
    "btts",
    "btts_no",
    "home_team_to_score",
    "away_team_to_score",
    "home_win",
    "away_win",
    "draw",
    "double_chance",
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

def assess_market(market_data, market="over_1_5"):
    """Assess threshold-qualified picks against calibration and the required hit-rate floor."""
    market_data = market_data if isinstance(market_data, dict) else {}
    selected = market_data.get("thresholdSelectionHoldout")
    selected = selected if isinstance(selected, dict) else {}
    calibrated = selected.get("calibrated")
    calibrated = calibrated if isinstance(calibrated, dict) else {}
    required_probability = THRESHOLDS.get(market)
    confidence_interval = calibrated.get("observedSuccessRateCI95")
    valid_confidence_interval = (
        isinstance(confidence_interval, (list, tuple))
        and len(confidence_interval) == 2
        and _valid_metric(confidence_interval[0])
        and _valid_metric(confidence_interval[1])
        and confidence_interval[0] <= confidence_interval[1]
    )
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
        # A point estimate above the requested probability is not enough:
        # the untouched holdout 95% Wilson lower bound must also clear it.
        "hit_rate_confidence_floor": (
            required_probability is not None
            and valid_confidence_interval
            and confidence_interval[0] >= required_probability
        ),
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
        "requiredProbability": required_probability,
        "holdoutHitRateLowerBound95": (
            confidence_interval[0] if valid_confidence_interval else None
        ),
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
        }, market=side)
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
        "note": "Home and away are assessed independently. A passing side may qualify a generic Team-to-Score pick on that side, but never approves the opposite-side market or the global model.",
    }


def _team_to_score_market_assessment(side_assessment):
    """Qualify a generic Team-to-Score pick only on a side that passes independently."""
    side_assessment = side_assessment if isinstance(side_assessment, dict) else {}
    sides = side_assessment.get("sides", {})
    sides = sides if isinstance(sides, dict) else {}
    eligible_sides = [
        side for side in ("home_team_to_score", "away_team_to_score")
        if isinstance(sides.get(side), dict)
        and sides[side].get("status") == "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"
    ]
    ineligible_sides = [
        side for side in ("home_team_to_score", "away_team_to_score")
        if side not in eligible_sides
    ]
    has_eligible_side = bool(eligible_sides)
    return {
        "status": "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW" if has_eligible_side else "NOT_READY",
        "checks": {
            "at_least_one_side_independently_eligible": has_eligible_side,
            "home_side_independently_eligible": "home_team_to_score" in eligible_sides,
            "away_side_independently_eligible": "away_team_to_score" in eligible_sides,
        },
        "failedChecks": [] if has_eligible_side else ["no_side_independently_eligible"],
        "ineligibleSides": ineligible_sides,
        # Deliberately no aggregate trainingSelections/holdoutSelections.
        "sideSelectionCounts": side_assessment.get("sideSelectionCounts", {}),
        "eligibleSides": eligible_sides,
        "note": "Generic Team-to-Score may select only an independently eligible side. Home and away evidence and counts are never pooled; side-specific markets retain their own gates.",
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
        }, market=market)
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
        "country": (league_data or {}).get("country", "Unknown"),
        "competitionType": (league_data or {}).get("competitionType", "unknown"),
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


def build_approval_report(backtest):
    backtest = backtest if isinstance(backtest, dict) else {}
    recent = backtest.get("recentChronologicalHoldout", {})
    recent = recent if isinstance(recent, dict) else {}
    market_data = recent.get("markets", {})
    market_data = market_data if isinstance(market_data, dict) else {}
    assessments = {
        market: assess_market(market_data.get(market), market=market)
        for market in REQUIRED_MARKETS
    }
    # Carry the fixed-threshold sensitivity audit into the approval artifact.
    # These lower cutoffs are diagnostic only: they never alter THRESHOLDS or
    # contribute to approval, and the calibrated/raw views remain separate.
    for market, assessment in assessments.items():
        row = market_data.get(market)
        row = row if isinstance(row, dict) else {}
        assessment["thresholdSensitivity"] = (
            row.get("thresholdSensitivity")
            if isinstance(row.get("thresholdSensitivity"), list) else []
        )
        assessment["rawThresholdSensitivity"] = (
            row.get("rawThresholdSensitivity")
            if isinstance(row.get("rawThresholdSensitivity"), list) else []
        )
    team_to_score_sides = assess_team_to_score_sides(market_data)
    assessments["team_to_score"] = _team_to_score_market_assessment(team_to_score_sides)
    missing = [market for market in REQUIRED_MARKETS if market not in market_data]
    model_version_matches = backtest.get("modelVersion") == MODEL_VERSION
    league_breakdown = backtest.get("leagueBreakdown", {})
    league_breakdown = league_breakdown if isinstance(league_breakdown, dict) else {}
    league_assessments = {key: assess_league(value) for key, value in league_breakdown.items()}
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
        model_version_matches
        and not missing
        and all_leagues_ready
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
            if market_result.get("status") == "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW":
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
        "NOT_READY" if not model_version_matches else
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
        "modelVersion": backtest.get("modelVersion"),
        "modelVersionMatchesCurrent": model_version_matches,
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
        # Keep the launch-market headline separate from helper/diagnostic
        # markets so internal evidence cannot be mistaken for product readiness.
        "coreTwelveMarketSummary": {
            "marketsRequired": len(CORE_TWELVE_MARKETS),
            "marketsEligibleForIndependentHumanReview": sum(
                assessments[market]["status"] == "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"
                for market in CORE_TWELVE_MARKETS
            ),
            "marketsNotReady": sum(
                assessments[market]["status"] == "NOT_READY"
                for market in CORE_TWELVE_MARKETS
            ),
            "markets": {
                market: {
                    "status": assessments[market]["status"],
                    "failedChecks": assessments[market]["failedChecks"],
                    "trainingSelections": assessments[market].get("trainingSelections"),
                    "holdoutSelections": assessments[market].get("holdoutSelections"),
                    "requiredProbability": assessments[market].get("requiredProbability"),
                    "holdoutHitRateLowerBound95": assessments[market].get("holdoutHitRateLowerBound95"),
                }
                for market in CORE_TWELVE_MARKETS
            },
        },
        "launchFourMarketSummary": {
            "marketsRequired": len(LAUNCH_FOUR_MARKETS),
            "marketsEligibleForIndependentHumanReview": sum(
                assessments[market]["status"] == "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"
                for market in LAUNCH_FOUR_MARKETS
            ),
            "marketsNotReady": sum(
                assessments[market]["status"] == "NOT_READY"
                for market in LAUNCH_FOUR_MARKETS
            ),
            "markets": {
                market: {
                    "status": assessments[market]["status"],
                    "failedChecks": assessments[market]["failedChecks"],
                    "trainingSelections": assessments[market].get("trainingSelections"),
                    "holdoutSelections": assessments[market].get("holdoutSelections"),
                    "requiredProbability": assessments[market].get("requiredProbability"),
                    "holdoutHitRateLowerBound95": assessments[market].get("holdoutHitRateLowerBound95"),
                    "eligibleSides": assessments[market].get("eligibleSides"),
                    "ineligibleSides": assessments[market].get("ineligibleSides"),
                }
                for market in LAUNCH_FOUR_MARKETS
            },
            "note": "Product launch markets are reported separately; this summary does not bypass global, league, calibration, sample-size, or human sign-off requirements.",
        },
        "missingMarkets": missing,
        "leagueAssessments": league_assessments,
        "leagueSummary": {
            "leaguesEvaluated": len(league_assessments),
            "leaguesReadyForIndependentHumanReview": sum(item["status"] == "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW" for item in league_assessments.values()),
            "leaguesNotReady": sum(item["status"] == "NOT_READY" for item in league_assessments.values()),
        },
        "decision": (
            "Do not approve or activate. Backtest evidence was generated by a different or missing model version."
            if not model_version_matches else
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
            "Backtest evidence must match the exact current model version before sign-off or activation."
        ],
    }


def main():
    source = Path("data/backtest.json")
    if not source.exists():
        raise SystemExit("data/backtest.json is missing; approval readiness cannot be assessed.")
    backtest = json.loads(source.read_text(encoding="utf-8"))
    report = build_approval_report(backtest)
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
