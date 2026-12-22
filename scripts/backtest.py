#!/usr/bin/env python3
"""Walk-forward historical evaluation for VBI's experimental probability engine.

Each historical fixture is predicted using only earlier results. This report is
diagnostic: it never switches MODEL_VALIDATED on or approves betting selections.
"""
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    from .probability_engine import FINISHED_STATUSES, THRESHOLDS, estimate_fixture, valid_result
    from .market_activation import MODEL_VERSION
    from .home_scoring_ml import extract_home_scoring_features, evaluate_home_scoring_feature_challenger
    from .market_feature_challengers import (
        BTTS_KEYS, STRAIGHT_KEYS, extract_btts_features, extract_straight_features,
        evaluate_market_challenger,
    )
    from .btts_empirical_bayes import evaluate_btts_empirical_bayes
    from .dixon_coles_challenger import fit_league_rho, scoreline_probabilities, evaluate_scoreline_challenger
except ImportError:
    from probability_engine import FINISHED_STATUSES, THRESHOLDS, estimate_fixture, valid_result
    from market_activation import MODEL_VERSION
    from home_scoring_ml import extract_home_scoring_features, evaluate_home_scoring_feature_challenger
    from market_feature_challengers import (
        BTTS_KEYS, STRAIGHT_KEYS, extract_btts_features, extract_straight_features,
        evaluate_market_challenger,
    )
    from btts_empirical_bayes import evaluate_btts_empirical_bayes
    from dixon_coles_challenger import fit_league_rho, scoreline_probabilities, evaluate_scoreline_challenger

MARKET_NAMES = (
    "over_1_5", "over_2_5", "under_2_5", "under_3_5",
    "either_team_to_score", "home_team_to_score", "away_team_to_score",
    "team_to_score", "btts", "straight_win",
)
MIN_OBSERVATIONS_FOR_REVIEW = 100
BACKTEST_LOOKBACK_DAYS = 365
# Fine-grained low-strength candidates help diagnose markets where full Platt
# adjustment is too aggressive. These remain diagnostic and never change live probabilities.
CALIBRATION_CHALLENGER_STRENGTHS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 1.00)

# Predeclared, diagnostic-only alternatives to the Home Team-to-Score blend.
# The current production formula remains 65% Poisson + 35% venue posterior,
# with four effective league-prior matches. These candidates never change live
# probabilities; they are ranked on inner chronological folds only.
HOME_SCORING_CHALLENGERS = (
    {"id": "current_65_35_prior4", "poissonWeight": 0.65, "priorMatches": 4},
    {"id": "poisson_only", "poissonWeight": 1.00, "priorMatches": 4},
    {"id": "poisson_80_20_prior4", "poissonWeight": 0.80, "priorMatches": 4},
    {"id": "poisson_50_50_prior4", "poissonWeight": 0.50, "priorMatches": 4},
    {"id": "poisson_65_35_prior2", "poissonWeight": 0.65, "priorMatches": 2},
    {"id": "poisson_65_35_prior8", "poissonWeight": 0.65, "priorMatches": 8},
    {"id": "venue_posterior_only_prior4", "poissonWeight": 0.00, "priorMatches": 4},
    # Log-odds pooling is structurally different from the linear blend grid.
    # It is diagnostic only and is evaluated on the same chronological folds.
    {"id": "logit_pool_50_50_prior4", "pooling": "logit", "logitPoolWeight": 0.50, "priorMatches": 4},
)
HOME_SCORING_BASELINE_ID = "current_65_35_prior4"


def parse_date(match):
    value = match.get("date")
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        # Normalize aware timestamps to UTC before removing tzinfo. Stripping
        # offsets directly can misorder fixtures near timezone boundaries.
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
        return parsed
    except (TypeError, ValueError):
        return None


def _straight_win_outcome(match, selection):
    """Score the model-selected side; a draw is a losing straight-win result."""
    home_goals, away_goals = match["homeGoals"], match["awayGoals"]
    if selection == "HOME":
        return int(home_goals > away_goals)
    if selection == "AWAY":
        return int(away_goals > home_goals)
    raise ValueError("Straight-win selection must be HOME or AWAY.")


def _valid_probability(value):
    """Accept only finite numeric probabilities in the closed interval [0, 1]."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0 <= value <= 1
    )


def _best_team_score_entry(markets):
    """Select the highest valid Team-to-Score side; malformed values fail closed."""
    if not isinstance(markets, dict):
        return None
    choices = [
        ("HOME", markets.get("home_team_to_score")),
        ("AWAY", markets.get("away_team_to_score")),
    ]
    choices = [
        (side, entry) for side, entry in choices
        if isinstance(entry, dict) and _valid_probability(entry.get("probability"))
    ]
    if not choices:
        return None
    # Stable tie-break: HOME is listed first and wins an exact tie.
    side, entry = max(choices, key=lambda item: item[1]["probability"])
    return {**entry, "selection": side}


def _team_score_outcome(match, selection):
    if selection == "HOME":
        return int(match["homeGoals"] >= 1)
    if selection == "AWAY":
        return int(match["awayGoals"] >= 1)
    raise ValueError("Team-to-score selection must be HOME or AWAY.")


def _market_outcome(match, market, entry, actual_outcomes):
    if market == "straight_win":
        return _straight_win_outcome(match, entry.get("selection"))
    if market == "team_to_score":
        return _team_score_outcome(match, entry.get("selection"))
    return actual_outcomes[market]


def outcomes(match):
    hg, ag = match["homeGoals"], match["awayGoals"]
    return {
        "over_1_5": int(hg + ag >= 2),
        "over_2_5": int(hg + ag >= 3),
        "under_2_5": int(hg + ag <= 2),
        "under_3_5": int(hg + ag <= 3),
        "either_team_to_score": int(hg + ag >= 1),
        "home_team_to_score": int(hg >= 1),
        "away_team_to_score": int(ag >= 1),
        "btts": int(hg >= 1 and ag >= 1),
        "straight_win": int(hg > ag) if hg != ag else 0,
    }



def _wilson_interval(successes, observations, z=1.96):
    """Return a 95% Wilson score interval for a binomial success rate."""
    if observations <= 0:
        return None
    rate = successes / observations
    z2 = z * z
    denominator = 1 + z2 / observations
    center = (rate + z2 / (2 * observations)) / denominator
    margin = (
        z * math.sqrt(
            rate * (1 - rate) / observations
            + z2 / (4 * observations * observations)
        ) / denominator
    )
    return [round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)]


def _variant_holdout_summary(dated_rows, threshold_dated_rows):
    """Score each ablation on a date-disjoint final holdout using training-only base rate."""
    training, holdout, cutoff = _chronological_split(dated_rows)
    training_rate = sum(y for _, y in training) / len(training) if training else None
    diagnostics = _calibration_diagnostics(holdout, reference_rate=training_rate)
    threshold_holdout = [
        (probability, outcome)
        for date, probability, outcome in threshold_dated_rows
        if cutoff is not None and _calendar_date(date) >= cutoff
    ]
    return {
        "cutoff": cutoff.isoformat() if cutoff is not None else None,
        "trainingObservations": len(training),
        "holdout": diagnostics,
        "thresholdHoldout": _summarize_threshold(threshold_holdout),
        "status": "EVALUATED" if cutoff is not None else "INSUFFICIENT_DISTINCT_DATES",
    }


def _summarize_threshold(rows):
    """Summarize only historical predictions that met their market threshold."""
    count = len(rows)
    if not count:
        return {
            "observations": 0,
            "hitRate": None,
            "hitRateCI95": None,
            "brierScore": None,
            "meanPredictedProbability": None,
            "status": "INSUFFICIENT_SAMPLE",
        }
    return {
        "observations": count,
        "hitRate": round(sum(y for _, y in rows) / count, 4),
        "hitRateCI95": _wilson_interval(sum(y for _, y in rows), count),
        "brierScore": round(sum((p - y) ** 2 for p, y in rows) / count, 4),
        "meanPredictedProbability": round(sum(p for p, _ in rows) / count, 4),
        "status": "READY_FOR_MANUAL_REVIEW" if count >= MIN_OBSERVATIONS_FOR_REVIEW else "INSUFFICIENT_SAMPLE",
    }


def _equal_frequency_calibration(rows, bins=10):
    """Supplement fixed-width reliability bins with balanced equal-count bins."""
    if not rows:
        return {"expectedCalibrationError": None, "maximumCalibrationError": None, "bins": []}
    ordered = sorted(
        ((max(1e-9, min(1 - 1e-9, float(p))), int(y)) for p, y in rows),
        key=lambda item: item[0],
    )
    count = len(ordered)
    bucket_count = min(max(1, int(bins)), count)
    details = []
    weighted_gaps = []
    for index in range(bucket_count):
        start = index * count // bucket_count
        end = (index + 1) * count // bucket_count
        bucket = ordered[start:end]
        predicted = sum(p for p, _ in bucket) / len(bucket)
        observed = sum(y for _, y in bucket) / len(bucket)
        gap = abs(predicted - observed)
        details.append({
            "observations": len(bucket),
            "meanPredicted": round(predicted, 4),
            "observedRate": round(observed, 4),
            "absoluteGap": round(gap, 4),
        })
        weighted_gaps.append((len(bucket) / count, gap))
    return {
        "expectedCalibrationError": round(sum(weight * gap for weight, gap in weighted_gaps), 4),
        "maximumCalibrationError": round(max(gap for _, gap in weighted_gaps), 4),
        "bins": details,
    }


def _calibration_diagnostics(rows, reference_rate=None, bins=10):
    """Return reliability and Brier diagnostics for a chronological test slice."""
    if not rows:
        return {
            "observations": 0, "brierScore": None, "meanPredictedProbability": None,
            "observedSuccessRate": None, "absoluteCalibrationGap": None,
            "expectedCalibrationError": None, "maximumCalibrationError": None,
            "equalFrequencyExpectedCalibrationError": None,
            "equalFrequencyMaximumCalibrationError": None, "equalFrequencyCalibrationBins": [],
            "logLoss": None, "referenceBrierScore": None, "brierSkillScore": None,
        }
    probabilities = [max(1e-9, min(1 - 1e-9, float(p))) for p, _ in rows]
    outcomes_ = [int(y) for _, y in rows]
    count = len(rows)
    mean_predicted = sum(probabilities) / count
    observed = sum(outcomes_) / count
    brier = sum((p - y) ** 2 for p, y in zip(probabilities, outcomes_)) / count
    reference = observed if reference_rate is None else max(0.0, min(1.0, reference_rate))
    reference_brier = sum((reference - y) ** 2 for y in outcomes_) / count
    bucket_gaps = []
    for index in range(bins):
        bucket = [(p, y) for p, y in zip(probabilities, outcomes_)
                  if min(int(p * bins), bins - 1) == index]
        if bucket:
            predicted = sum(p for p, _ in bucket) / len(bucket)
            actual = sum(y for _, y in bucket) / len(bucket)
            bucket_gaps.append((len(bucket) / count, abs(predicted - actual)))
    ece = sum(weight * gap for weight, gap in bucket_gaps)
    mce = max(gap for _, gap in bucket_gaps)
    log_loss = -sum(y * math.log(p) + (1 - y) * math.log(1 - p)
                    for p, y in zip(probabilities, outcomes_)) / count
    equal_frequency = _equal_frequency_calibration(rows, bins=bins)
    return {
        "observations": count,
        "brierScore": round(brier, 4),
        "meanPredictedProbability": round(mean_predicted, 4),
        "observedSuccessRate": round(observed, 4),
        "absoluteCalibrationGap": round(abs(mean_predicted - observed), 4),
        "expectedCalibrationError": round(ece, 4),
        "maximumCalibrationError": round(mce, 4),
        "equalFrequencyExpectedCalibrationError": equal_frequency["expectedCalibrationError"],
        "equalFrequencyMaximumCalibrationError": equal_frequency["maximumCalibrationError"],
        "equalFrequencyCalibrationBins": equal_frequency["bins"],
        "logLoss": round(log_loss, 4),
        "referenceBrierScore": round(reference_brier, 4),
        "brierSkillScore": round(1 - brier / reference_brier, 4) if reference_brier > 0 else None,
    }



def _calibration_metrics_non_inferior(baseline, challenger, fields, tolerance=0.02):
    """Require every declared calibration diagnostic to remain within tolerance."""
    if not isinstance(baseline, dict) or not isinstance(challenger, dict):
        return False
    for field in fields:
        base_value = baseline.get(field)
        candidate_value = challenger.get(field)
        if (not isinstance(base_value, (int, float)) or isinstance(base_value, bool)
                or not math.isfinite(base_value) or not 0 <= base_value <= 1
                or not isinstance(candidate_value, (int, float)) or isinstance(candidate_value, bool)
                or not math.isfinite(candidate_value) or not 0 <= candidate_value <= 1
                or candidate_value > base_value + tolerance):
            return False
    return True


def _finite_metric(value, maximum):
    """Accept only finite, non-boolean calibration metrics in [0, maximum]."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0 <= value <= maximum
    )


def _meets_sample_minimum(value, minimum):
    """Reject strings, booleans and fractional counts instead of coercing them."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _calibration_review(diagnostics, minimum_observations=100, minimum_training=100,
                        maximum_gap=0.05, maximum_ece=0.05, maximum_mce=0.10):
    """Conservative review gate; passing it still never enables live betting."""
    diagnostics = diagnostics if isinstance(diagnostics, dict) else {}
    calibrated = diagnostics.get("calibratedHoldout")
    calibrated = calibrated if isinstance(calibrated, dict) else {}
    # Both reliability views are mandatory. Missing, malformed, non-finite,
    # or out-of-range diagnostics fail closed rather than silently reverting
    # to potentially sparse fixed-width bins.
    brier_skill = calibrated.get("brierSkillScore")
    checks = {
        "holdout_sample": _meets_sample_minimum(
            diagnostics.get("observations"), minimum_observations
        ),
        "training_sample": _meets_sample_minimum(
            diagnostics.get("trainingObservations"), minimum_training
        ),
        "positive_brier_skill": (
            isinstance(brier_skill, (int, float))
            and not isinstance(brier_skill, bool)
            and math.isfinite(brier_skill)
            and 0 < brier_skill <= 1
        ),
        "calibration_gap": _finite_metric(
            calibrated.get("absoluteCalibrationGap"), maximum_gap
        ),
        "expected_calibration_error": _finite_metric(
            calibrated.get("expectedCalibrationError"), maximum_ece
        ),
        "maximum_calibration_error": _finite_metric(
            calibrated.get("maximumCalibrationError"), maximum_mce
        ),
        "equal_frequency_expected_calibration_error": _finite_metric(
            calibrated.get("equalFrequencyExpectedCalibrationError"), maximum_ece
        ),
        "equal_frequency_maximum_calibration_error": _finite_metric(
            calibrated.get("equalFrequencyMaximumCalibrationError"), maximum_mce
        ),
    }
    return {
        "status": "PASS_FOR_MANUAL_REVIEW" if all(checks.values()) else "NOT_READY",
        "checks": checks,
        "note": "A pass permits manual review only; it does not approve or activate the model.",
    }


def _logit(probability):
    probability = max(1e-6, min(1 - 1e-6, float(probability)))
    return math.log(probability / (1 - probability))


def _sigmoid(value):
    if value >= 0:
        exp_value = math.exp(-min(value, 700))
        return 1 / (1 + exp_value)
    exp_value = math.exp(max(value, -700))
    return exp_value / (1 + exp_value)


def _fit_platt_scaler(rows, ridge=0.01, minimum_observations=100):
    """Fit a regularized monotonic logistic calibrator on training predictions only."""
    if len(rows) < minimum_observations:
        return None
    xs = [_logit(p) for p, _ in rows]
    ys = [int(y) for _, y in rows]
    intercept, slope = 0.0, 1.0
    for _ in range(100):
        probabilities = [_sigmoid(intercept + slope * x) for x in xs]
        weights = [max(1e-8, p * (1 - p)) for p in probabilities]
        residuals = [p - y for p, y in zip(probabilities, ys)]
        g0 = sum(residuals)
        g1 = sum(r * x for r, x in zip(residuals, xs)) + ridge * slope
        h00 = sum(weights)
        h01 = sum(w * x for w, x in zip(weights, xs))
        h11 = sum(w * x * x for w, x in zip(weights, xs)) + ridge
        determinant = h00 * h11 - h01 * h01
        if determinant <= 1e-12:
            return None
        step0 = (g0 * h11 - g1 * h01) / determinant
        step1 = (g1 * h00 - g0 * h01) / determinant
        next_intercept = intercept - step0
        next_slope = max(0.01, slope - step1)
        if not math.isfinite(next_intercept) or not math.isfinite(next_slope):
            return None
        if abs(next_intercept - intercept) + abs(next_slope - slope) < 1e-7:
            intercept, slope = next_intercept, next_slope
            break
        intercept, slope = next_intercept, next_slope
    return {"intercept": round(intercept, 6), "slope": round(slope, 6), "method": "regularized_monotonic_platt"}


def _apply_platt_scaler(rows, scaler):
    strength = max(0.0, min(1.0, float(scaler.get("strength", 1.0))))
    adjusted = []
    for probability, outcome in rows:
        raw_logit = _logit(probability)
        calibrated_logit = scaler["intercept"] + scaler["slope"] * raw_logit
        blended_logit = raw_logit + strength * (calibrated_logit - raw_logit)
        adjusted.append((_sigmoid(blended_logit), outcome))
    return adjusted



def _binary_log_loss(rows):
    """Return mean binary log loss with clipping for numerical stability."""
    if not rows:
        return None
    total = 0.0
    for probability, outcome in rows:
        if (
            not isinstance(probability, (int, float))
            or isinstance(probability, bool)
            or not math.isfinite(probability)
            or not 0 <= probability <= 1
        ):
            raise ValueError("Calibration probabilities must be finite values in [0, 1].")
        if (
            not isinstance(outcome, (int, float))
            or isinstance(outcome, bool)
            or not math.isfinite(outcome)
            or outcome not in (0, 1)
        ):
            raise ValueError("Calibration outcomes must be numeric binary values (0 or 1).")
        p = max(1e-9, min(1 - 1e-9, float(probability)))
        y = int(outcome)
        total -= y * math.log(p) + (1 - y) * math.log(1 - p)
    return total / len(rows)


def _select_platt_scaler(dated_training_rows, minimum_inner_training=100,
                         minimum_validation=30, minimum_brier_improvement=0.0005,
                         minimum_log_loss_improvement=0.0001):
    """Select a conservative calibration strength across rolling-origin folds.

    The outer holdout is never used to choose calibration. A transform is
    activated only when the same strength improves Brier score on at least two
    non-overlapping chronological validation windows.
    """
    ordered = sorted(dated_training_rows, key=lambda row: row[0])
    distinct_dates = sorted({_calendar_date(row[0]) for row in ordered})
    fold_specs = ((0.50, 0.70), (0.70, 0.85), (0.85, 1.00))
    fold_inputs = []

    for fit_fraction, validation_end_fraction in fold_specs:
        date_count = len(distinct_dates)
        if date_count < 5:
            break
        fit_index = max(1, min(date_count - 1, int(date_count * fit_fraction)))
        end_index = min(date_count, max(fit_index + 1, int(date_count * validation_end_fraction)))
        fit_cutoff = distinct_dates[fit_index]
        end_cutoff = distinct_dates[end_index] if end_index < date_count else None
        fit_rows = [
            (probability, outcome) for date, probability, outcome in ordered
            if _calendar_date(date) < fit_cutoff
        ]
        validation_rows = [
            (probability, outcome) for date, probability, outcome in ordered
            if _calendar_date(date) >= fit_cutoff
            and (end_cutoff is None or _calendar_date(date) < end_cutoff)
        ]
        if len(fit_rows) < minimum_inner_training or len(validation_rows) < minimum_validation:
            continue
        candidate = _fit_platt_scaler(fit_rows, minimum_observations=minimum_inner_training)
        if candidate is not None:
            fold_inputs.append((fit_rows, validation_rows, candidate))

    if len(fold_inputs) < 2:
        return None, "IDENTITY_INSUFFICIENT_ROLLING_VALIDATION"

    strength_results = []
    for strength in CALIBRATION_CHALLENGER_STRENGTHS:
        fold_results = []
        for fit_rows, validation_rows, candidate in fold_inputs:
            raw_brier = sum((p - y) ** 2 for p, y in validation_rows) / len(validation_rows)
            raw_log_loss = _binary_log_loss(validation_rows)
            calibrated_rows = _apply_platt_scaler(validation_rows, {**candidate, "strength": strength})
            calibrated_brier = sum((p - y) ** 2 for p, y in calibrated_rows) / len(calibrated_rows)
            calibrated_log_loss = _binary_log_loss(calibrated_rows)
            fold_results.append({
                "fitObservations": len(fit_rows),
                "validationObservations": len(validation_rows),
                "rawBrierScore": round(raw_brier, 6),
                "calibratedBrierScore": round(calibrated_brier, 6),
                "brierImprovement": round(raw_brier - calibrated_brier, 6),
                "rawLogLoss": round(raw_log_loss, 6),
                "calibratedLogLoss": round(calibrated_log_loss, 6),
                "logLossImprovement": round(raw_log_loss - calibrated_log_loss, 6),
            })
        positive_brier_folds = sum(
            fold["brierImprovement"] >= minimum_brier_improvement
            for fold in fold_results
        )
        positive_log_loss_folds = sum(
            fold["logLossImprovement"] >= minimum_log_loss_improvement
            for fold in fold_results
        )
        mean_brier_improvement = sum(
            fold["brierImprovement"] for fold in fold_results
        ) / len(fold_results)
        mean_log_loss_improvement = sum(
            fold["logLossImprovement"] for fold in fold_results
        ) / len(fold_results)
        # A calibrator must improve both proper scoring rules on at least
        # two chronological validation windows. This avoids selecting a
        # transform that improves average squared error while worsening
        # probability-tail penalties in log loss.
        if (
            positive_brier_folds >= 2
            and positive_log_loss_folds >= 2
            and mean_brier_improvement > minimum_brier_improvement
            and mean_log_loss_improvement > minimum_log_loss_improvement
        ):
            strength_results.append({
                "strength": strength,
                "positiveFolds": positive_brier_folds,
                "positiveBrierFolds": positive_brier_folds,
                "positiveLogLossFolds": positive_log_loss_folds,
                "meanBrierImprovement": mean_brier_improvement,
                "meanLogLossImprovement": mean_log_loss_improvement,
                "folds": fold_results,
            })

    if not strength_results:
        return None, "IDENTITY_CALIBRATION_DID_NOT_IMPROVE_ROLLING_VALIDATION"

    # Prefer the smallest strength among near-ties to avoid unnecessary
    # probability movement while retaining a consistent validation gain.
    strength_results.sort(key=lambda result: (-result["meanBrierImprovement"], result["strength"]))
    best = strength_results[0]
    final_rows = [(probability, outcome) for _, probability, outcome in ordered]
    final_scaler = _fit_platt_scaler(final_rows)
    if final_scaler is None:
        return None, "IDENTITY_FINAL_CALIBRATOR_UNAVAILABLE"
    final_scaler["strength"] = best["strength"]
    final_scaler["innerValidation"] = {
        "method": "non_overlapping_rolling_origin_folds",
        "strengthsTested": list(CALIBRATION_CHALLENGER_STRENGTHS),
        "eligibleStrengths": [result["strength"] for result in strength_results],
        "foldCount": len(best["folds"]),
        "positiveFolds": best["positiveFolds"],
        "meanBrierImprovement": round(best["meanBrierImprovement"], 6),
        "strength": best["strength"],
        "folds": best["folds"],
    }
    return final_scaler, "CHRONOLOGICALLY_VALIDATED_PLATT"



def _finite_fold_value(value):
    """Return whether a numeric fold metric is finite, including huge ints."""
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def _fold_robustness_summary(folds):
    """Summarize chronological fold gains; reject malformed evidence fail-closed.

    A partial summary could hide a damaged regime if malformed folds were
    silently skipped, so any invalid fold invalidates aggregate diagnostics.
    """
    empty = {
        "status": "NO_VALIDATION_FOLDS",
        "validFoldCount": 0,
        "invalidFoldCount": 0,
        "worstBrierImprovement": None,
        "worstLogLossImprovement": None,
        "brierImprovementRange": None,
        "logLossImprovementRange": None,
        "brierSignConsistency": None,
        "logLossSignConsistency": None,
    }
    if not isinstance(folds, (list, tuple)):
        empty["status"] = "INVALID_FOLD_CONTAINER"
        empty["invalidFoldCount"] = 1
        return empty
    if not folds:
        return empty

    brier, log_loss = [], []
    for fold in folds:
        if not isinstance(fold, dict):
            empty["status"] = "INVALID_FOLD_DATA"
            empty["invalidFoldCount"] = len(folds)
            return empty
        values = (fold.get("brierImprovement"), fold.get("logLossImprovement"))
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not _finite_fold_value(value)
            for value in values
        ):
            empty["status"] = "INVALID_FOLD_DATA"
            empty["invalidFoldCount"] += 1
            continue
        brier.append(float(values[0]))
        log_loss.append(float(values[1]))

    if empty["invalidFoldCount"]:
        empty["status"] = "INVALID_FOLD_DATA"
        empty["validFoldCount"] = len(brier)
        return empty

    return {
        "status": "OK",
        "validFoldCount": len(brier),
        "invalidFoldCount": 0,
        "worstBrierImprovement": round(min(brier), 6),
        "worstLogLossImprovement": round(min(log_loss), 6),
        "brierImprovementRange": round(max(brier) - min(brier), 6),
        "logLossImprovementRange": round(max(log_loss) - min(log_loss), 6),
        "brierSignConsistency": round(sum(value > 0 for value in brier) / len(brier), 4),
        "logLossSignConsistency": round(sum(value > 0 for value in log_loss) / len(log_loss), 4),
    }


def _compare_calibration_strengths(dated_training_rows, minimum_inner_training=100,
                                   minimum_validation=30, minimum_brier_improvement=0.0005,
                                   minimum_log_loss_improvement=0.0001):
    """Compare fixed Platt strengths on rolling-origin training folds only.

    This diagnostic never reads the outer holdout. It reports every tested
    strength, including failures, so calibration selection remains auditable.
    """
    ordered = sorted(dated_training_rows, key=lambda row: row[0])
    distinct_dates = sorted({_calendar_date(row[0]) for row in ordered})
    fold_specs = ((0.50, 0.70), (0.70, 0.85), (0.85, 1.00))
    fold_inputs = []
    for fit_fraction, validation_end_fraction in fold_specs:
        date_count = len(distinct_dates)
        if date_count < 5:
            break
        fit_index = max(1, min(date_count - 1, int(date_count * fit_fraction)))
        end_index = min(date_count, max(fit_index + 1, int(date_count * validation_end_fraction)))
        fit_cutoff = distinct_dates[fit_index]
        end_cutoff = distinct_dates[end_index] if end_index < date_count else None
        fit_rows = [
            (probability, outcome) for date, probability, outcome in ordered
            if _calendar_date(date) < fit_cutoff
        ]
        validation_rows = [
            (probability, outcome) for date, probability, outcome in ordered
            if _calendar_date(date) >= fit_cutoff
            and (end_cutoff is None or _calendar_date(date) < end_cutoff)
        ]
        if len(fit_rows) < minimum_inner_training or len(validation_rows) < minimum_validation:
            continue
        candidate = _fit_platt_scaler(fit_rows, minimum_observations=minimum_inner_training)
        if candidate is not None:
            fold_inputs.append((fit_rows, validation_rows, candidate))

    if len(fold_inputs) < 2:
        return {
            "status": "INSUFFICIENT_ROLLING_VALIDATION",
            "method": "non_overlapping_rolling_origin_folds",
            "foldCount": len(fold_inputs),
            "candidateStrengths": [],
            "strengthsTested": list(CALIBRATION_CHALLENGER_STRENGTHS),
            "selectedStrength": None,
            "outerHoldoutUsedForSelection": False,
        }

    candidates = []
    for strength in CALIBRATION_CHALLENGER_STRENGTHS:
        fold_results = []
        for fit_rows, validation_rows, candidate in fold_inputs:
            raw_brier = sum((p - y) ** 2 for p, y in validation_rows) / len(validation_rows)
            raw_log_loss = _binary_log_loss(validation_rows)
            calibrated_rows = _apply_platt_scaler(
                validation_rows, {**candidate, "strength": strength}
            )
            calibrated_brier = sum((p - y) ** 2 for p, y in calibrated_rows) / len(calibrated_rows)
            calibrated_log_loss = _binary_log_loss(calibrated_rows)
            fold_results.append({
                "fitObservations": len(fit_rows),
                "validationObservations": len(validation_rows),
                "rawBrierScore": round(raw_brier, 6),
                "calibratedBrierScore": round(calibrated_brier, 6),
                "brierImprovement": round(raw_brier - calibrated_brier, 6),
                "rawLogLoss": round(raw_log_loss, 6),
                "calibratedLogLoss": round(calibrated_log_loss, 6),
                "logLossImprovement": round(raw_log_loss - calibrated_log_loss, 6),
            })
        positive_brier = sum(
            fold["brierImprovement"] >= minimum_brier_improvement for fold in fold_results
        )
        positive_log_loss = sum(
            fold["logLossImprovement"] >= minimum_log_loss_improvement for fold in fold_results
        )
        mean_brier = sum(fold["brierImprovement"] for fold in fold_results) / len(fold_results)
        mean_log_loss = sum(fold["logLossImprovement"] for fold in fold_results) / len(fold_results)
        eligible = (
            positive_brier >= 2 and positive_log_loss >= 2
            and mean_brier > minimum_brier_improvement
            and mean_log_loss > minimum_log_loss_improvement
        )
        candidates.append({
            "strength": strength,
            "eligible": eligible,
            "positiveBrierFolds": positive_brier,
            "positiveLogLossFolds": positive_log_loss,
            "meanBrierImprovement": round(mean_brier, 6),
            "meanLogLossImprovement": round(mean_log_loss, 6),
            "temporalRobustness": _fold_robustness_summary(fold_results),
            "folds": fold_results,
        })

    eligible_candidates = [candidate for candidate in candidates if candidate["eligible"]]
    eligible_candidates.sort(
        key=lambda candidate: (-candidate["meanBrierImprovement"], candidate["strength"])
    )
    selected = eligible_candidates[0]["strength"] if eligible_candidates else None
    return {
        "status": "CANDIDATE_SELECTED" if selected is not None else "NO_STRENGTH_PASSED",
        "method": "non_overlapping_rolling_origin_folds",
        "foldCount": len(fold_inputs),
        "candidateStrengths": candidates,
        "strengthsTested": list(CALIBRATION_CHALLENGER_STRENGTHS),
        "selectedStrength": selected,
        "outerHoldoutUsedForSelection": False,
    }

def _rolling_oof_calibrated_rows(dated_rows, strength=None, minimum_training=100, minimum_validation=30):
    """Create training-only OOF probabilities using the already-selected calibration strength.

    A missing strength means the outer-training validation selected identity;
    in that case OOF rows must remain raw rather than silently applying a
    separate, unvalidated full-strength Platt transform.
    """
    ordered = sorted(dated_rows, key=lambda row: row[0])
    if strength is not None and (
        isinstance(strength, bool) or not isinstance(strength, (int, float))
        or not math.isfinite(strength) or not 0 < strength <= 1
    ):
        raise ValueError("OOF calibration strength must be None or a finite value in (0, 1].")
    distinct_dates = sorted({_calendar_date(row[0]) for row in ordered})
    if len(distinct_dates) < 5:
        return [], [{
            "calibrationSelection": "INSUFFICIENT_DISTINCT_DATES",
            "distinctDates": len(distinct_dates),
            "calibratorApplied": False,
        }]
    fold_specs = ((0.50, 0.70), (0.70, 0.85), (0.85, 1.00))
    calibrated_rows, fold_reports = [], []
    date_count = len(distinct_dates)
    for fit_fraction, validation_end_fraction in fold_specs:
        fit_index = max(1, min(date_count - 1, int(date_count * fit_fraction)))
        end_index = min(date_count, max(fit_index + 1, int(date_count * validation_end_fraction)))
        fit_cutoff = distinct_dates[fit_index]
        end_cutoff = distinct_dates[end_index] if end_index < date_count else None
        fit_dated = [row for row in ordered if _calendar_date(row[0]) < fit_cutoff]
        validation_dated = [
            row for row in ordered
            if _calendar_date(row[0]) >= fit_cutoff
            and (end_cutoff is None or _calendar_date(row[0]) < end_cutoff)
        ]
        if len(fit_dated) < minimum_training or len(validation_dated) < minimum_validation:
            continue
        fit_pairs = [(probability, outcome) for _, probability, outcome in fit_dated]
        scaler = _fit_platt_scaler(fit_pairs) if strength is not None else None
        if strength is not None and scaler is None:
            # The outer-training selection chose Platt calibration. Falling
            # back to raw probabilities in just one OOF fold would mix two
            # probability scales in the training threshold cohort and could
            # make its selection counts incomparable with calibrated holdout.
            fold_reports.append({
                "fitObservations": len(fit_dated),
                "validationObservations": len(validation_dated),
                "calibrationSelection": "SELECTED_PLATT_FIT_UNAVAILABLE",
                "selectedStrength": float(strength),
                "calibratorApplied": False,
                "rowsIncluded": False,
            })
            continue
        if scaler is not None:
            scaler["strength"] = float(strength)
        method = "SELECTED_STRENGTH_TRAINING_ONLY_PLATT" if scaler is not None else "IDENTITY_SELECTED"
        pairs = [(probability, outcome) for _, probability, outcome in validation_dated]
        calibrated_pairs = _apply_platt_scaler(pairs, scaler) if scaler is not None else pairs
        calibrated_rows.extend(
            (date, calibrated_probability, outcome)
            for (date, _, outcome), (calibrated_probability, _) in zip(validation_dated, calibrated_pairs)
        )
        fold_reports.append({
            "fitObservations": len(fit_dated),
            "validationObservations": len(validation_dated),
            "calibrationSelection": method,
            "selectedStrength": float(strength) if strength is not None else None,
            "calibratorApplied": scaler is not None,
            "rowsIncluded": True,
        })
    if not calibrated_rows:
        return [], fold_reports or [{
            "calibrationSelection": "INSUFFICIENT_OUT_OF_FOLD_VALIDATION",
            "calibratorApplied": False,
        }]
    return sorted(calibrated_rows, key=lambda row: row[0]), fold_reports




def _home_scoring_candidate_probabilities(prediction):
    """Build Home-to-Score challengers only from exact engine-emitted evidence.

    Rounded dashboard/sample fields are deliberately not accepted: if exact
    counts or raw probabilities are absent, the row is excluded fail-closed.
    """
    if not isinstance(prediction, dict):
        return {}
    model = prediction.get("teamScoringModel")
    if not isinstance(model, dict):
        return {}
    evidence = model.get("homeScoringEvidence")
    if not isinstance(evidence, dict):
        return {}
    poisson = evidence.get("poissonProbability")
    sample_count = evidence.get("sampleCount")
    scored_count = evidence.get("scoredCount")
    league_rate = evidence.get("leaguePriorRate")
    prior_matches = evidence.get("priorMatches")
    baseline = evidence.get("rawProbability")
    sample_source = evidence.get("sampleSource")
    numeric_values = (poisson, baseline, prior_matches)
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in numeric_values
    ):
        return {}
    if not 0 <= poisson <= 1 or not 0 <= baseline <= 1 or prior_matches != 4.0:
        return {}
    if sample_source == "poisson_fallback":
        if (
            isinstance(sample_count, bool) or not isinstance(sample_count, int)
            or sample_count != 0
            or isinstance(scored_count, bool) or not isinstance(scored_count, int)
            or scored_count != 0 or league_rate is not None
            or evidence.get("venuePosterior") is not None
        ):
            return {}
        posterior = None
    elif sample_source in ("venue_sample", "overall_form_fallback"):
        if (
            isinstance(sample_count, bool) or not isinstance(sample_count, int)
            or sample_count <= 0
            or isinstance(scored_count, bool) or not isinstance(scored_count, int)
            or not 0 <= scored_count <= sample_count
            or isinstance(league_rate, bool) or not isinstance(league_rate, (int, float))
            or not math.isfinite(league_rate) or not 0.05 <= league_rate <= 0.95
        ):
            return {}
        posterior = (scored_count + prior_matches * league_rate) / (sample_count + prior_matches)
        reported_posterior = evidence.get("venuePosterior")
        if (
            isinstance(reported_posterior, bool)
            or not isinstance(reported_posterior, (int, float))
            or not math.isfinite(reported_posterior)
            or not math.isclose(reported_posterior, posterior, rel_tol=0.0, abs_tol=1e-12)
        ):
            return {}
    else:
        return {}

    expected_baseline = (
        poisson if posterior is None
        else 0.65 * poisson + 0.35 * posterior
    )
    if not math.isclose(baseline, expected_baseline, rel_tol=0.0, abs_tol=1e-12):
        return {}
    probabilities = {}
    for candidate in HOME_SCORING_CHALLENGERS:
        candidate_id = candidate["id"]
        if candidate_id == HOME_SCORING_BASELINE_ID:
            probability = baseline
        elif posterior is None:
            probability = poisson
        else:
            candidate_prior = float(candidate["priorMatches"])
            candidate_posterior = (
                scored_count + candidate_prior * league_rate
            ) / (sample_count + candidate_prior)
            if candidate.get("pooling") == "logit":
                epsilon = 1e-9
                poisson_clamped = min(1 - epsilon, max(epsilon, poisson))
                posterior_clamped = min(1 - epsilon, max(epsilon, candidate_posterior))
                weight = float(candidate["logitPoolWeight"])
                pooled_log_odds = (
                    weight * math.log(poisson_clamped / (1 - poisson_clamped))
                    + (1 - weight) * math.log(posterior_clamped / (1 - posterior_clamped))
                )
                probability = 1 / (1 + math.exp(-pooled_log_odds))
            else:
                weight = float(candidate["poissonWeight"])
                probability = weight * poisson + (1 - weight) * candidate_posterior
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            return {}
        probabilities[candidate_id] = probability
    return probabilities

def _home_scoring_candidate_rows(dated_rows, candidate_id):
    return [
        (probabilities[candidate_id], outcome)
        for _, probabilities, outcome in dated_rows
        if isinstance(probabilities, dict) and candidate_id in probabilities
    ]


def _home_scoring_fold_metrics(rows):
    threshold_rows = [
        (probability, outcome)
        for probability, outcome in rows
        if probability >= THRESHOLDS["home_team_to_score"]
    ]
    return {
        "observations": len(rows),
        "brierScore": round(
            sum((probability - outcome) ** 2 for probability, outcome in rows) / len(rows), 6
        ) if rows else None,
        "logLoss": round(_binary_log_loss(rows), 6) if rows else None,
        "thresholdSelections": _summarize_threshold(threshold_rows),
    }


def _paired_home_scoring_threshold_comparison(rows):
    """Compare baseline and challenger Brier scores on the identical union of picks.

    A fixture enters the comparison cohort when either model crosses the
    predeclared threshold. Both probabilities are then scored on that same
    fixture set; separate selection summaries retain each model's own picks.
    """
    threshold = THRESHOLDS["home_team_to_score"]
    validated_rows = []
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != 3:
            raise ValueError("Home scoring comparison rows must contain baseline, challenger, outcome.")
        baseline, challenger, outcome = row
        probabilities = (baseline, challenger)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
            for value in probabilities
        ):
            raise ValueError("Home scoring comparison probabilities must be finite values in [0, 1].")
        if isinstance(outcome, bool) or not isinstance(outcome, int) or outcome not in (0, 1):
            raise ValueError("Home scoring comparison outcomes must be integer 0 or 1.")
        validated_rows.append((baseline, challenger, outcome))
    cohort = [
        (baseline, challenger, outcome)
        for baseline, challenger, outcome in validated_rows
        if baseline >= threshold or challenger >= threshold
    ]
    if not cohort:
        return {
            "observations": 0,
            "baselineBrierScore": None,
            "challengerBrierScore": None,
            "brierImprovement": None,
        }
    baseline_brier = sum((baseline - outcome) ** 2 for baseline, _, outcome in cohort) / len(cohort)
    challenger_brier = sum((challenger - outcome) ** 2 for _, challenger, outcome in cohort) / len(cohort)
    return {
        "observations": len(cohort),
        "baselineBrierScore": round(baseline_brier, 6),
        "challengerBrierScore": round(challenger_brier, 6),
        "brierImprovement": round(baseline_brier - challenger_brier, 6),
    }


def _compare_home_scoring_challengers(dated_rows, outer_cutoff,
                                      minimum_training=100, minimum_validation=30,
                                      minimum_threshold_validation=30,
                                      minimum_brier_improvement=0.0005,
                                      minimum_log_loss_improvement=0.0001):
    """Compare fixed Home-to-Score blends without touching the outer holdout.

    Candidate settings are predeclared. Selection uses only three non-overlapping
    rolling-origin windows inside the outer training segment. The final holdout
    is opened once, and only for the single inner-selected candidate.
    """
    ordered = sorted(dated_rows, key=lambda row: row[0])
    training_rows = [
        row for row in ordered
        if outer_cutoff is not None and _calendar_date(row[0]) < outer_cutoff
    ]
    outer_rows = [
        row for row in ordered
        if outer_cutoff is not None and _calendar_date(row[0]) >= outer_cutoff
    ]
    distinct_dates = sorted({_calendar_date(row[0]) for row in training_rows})
    fold_specs = ((0.50, 0.70), (0.70, 0.85), (0.85, 1.00))
    fold_inputs = []
    for fit_fraction, validation_end_fraction in fold_specs:
        date_count = len(distinct_dates)
        if date_count < 5:
            break
        fit_index = max(1, min(date_count - 1, int(date_count * fit_fraction)))
        end_index = min(
            date_count,
            max(fit_index + 1, int(date_count * validation_end_fraction)),
        )
        fit_cutoff = distinct_dates[fit_index]
        end_cutoff = distinct_dates[end_index] if end_index < date_count else None
        fit_rows = [
            row for row in training_rows
            if _calendar_date(row[0]) < fit_cutoff
        ]
        validation_rows = [
            row for row in training_rows
            if _calendar_date(row[0]) >= fit_cutoff
            and (end_cutoff is None or _calendar_date(row[0]) < end_cutoff)
        ]
        if len(fit_rows) < minimum_training or len(validation_rows) < minimum_validation:
            continue
        fold_inputs.append((fit_rows, validation_rows))

    candidate_reports = []
    if len(fold_inputs) == len(fold_specs):
        for candidate in HOME_SCORING_CHALLENGERS:
            candidate_id = candidate["id"]
            if candidate_id == HOME_SCORING_BASELINE_ID:
                continue
            fold_results = []
            for fold_index, (fit_rows, validation_rows) in enumerate(fold_inputs, start=1):
                baseline_rows = [
                    (probabilities[HOME_SCORING_BASELINE_ID], outcome)
                    for _, probabilities, outcome in validation_rows
                ]
                challenger_rows = [
                    (probabilities[candidate_id], outcome)
                    for _, probabilities, outcome in validation_rows
                ]
                baseline_metrics = _home_scoring_fold_metrics(baseline_rows)
                challenger_metrics = _home_scoring_fold_metrics(challenger_rows)
                baseline_threshold = baseline_metrics["thresholdSelections"]
                challenger_threshold = challenger_metrics["thresholdSelections"]
                paired_threshold = _paired_home_scoring_threshold_comparison([
                    (baseline_probability, challenger_probability, outcome)
                    for (baseline_probability, outcome), (challenger_probability, _)
                    in zip(baseline_rows, challenger_rows)
                ])
                threshold_comparable = (
                    baseline_threshold["observations"] >= minimum_threshold_validation
                    and challenger_threshold["observations"] >= minimum_threshold_validation
                    and paired_threshold["observations"] >= minimum_threshold_validation
                )
                threshold_brier_improvement = (
                    paired_threshold["brierImprovement"]
                    if threshold_comparable else None
                )
                fold_results.append({
                    "fold": fold_index,
                    "fitObservations": len(fit_rows),
                    "validationObservations": len(validation_rows),
                    "baselineBrierScore": baseline_metrics["brierScore"],
                    "challengerBrierScore": challenger_metrics["brierScore"],
                    "brierImprovement": round(
                        baseline_metrics["brierScore"] - challenger_metrics["brierScore"], 6
                    ),
                    "baselineLogLoss": baseline_metrics["logLoss"],
                    "challengerLogLoss": challenger_metrics["logLoss"],
                    "logLossImprovement": round(
                        baseline_metrics["logLoss"] - challenger_metrics["logLoss"], 6
                    ),
                    "baselineThresholdSelections": baseline_threshold["observations"],
                    "challengerThresholdSelections": challenger_threshold["observations"],
                    "baselineThresholdHitRate": baseline_threshold["hitRate"],
                    "challengerThresholdHitRate": challenger_threshold["hitRate"],
                    "thresholdBrierImprovement": threshold_brier_improvement,
                    "thresholdComparisonObservations": paired_threshold["observations"],
                    "thresholdComparisonAvailable": threshold_comparable,
                })
            brier_improvements = [fold["brierImprovement"] for fold in fold_results]
            log_loss_improvements = [fold["logLossImprovement"] for fold in fold_results]
            threshold_improvements = [
                fold["thresholdBrierImprovement"] for fold in fold_results
                if fold["thresholdBrierImprovement"] is not None
            ]
            positive_brier = sum(value >= minimum_brier_improvement for value in brier_improvements)
            positive_log_loss = sum(
                value >= minimum_log_loss_improvement for value in log_loss_improvements
            )
            positive_threshold = sum(
                value >= minimum_brier_improvement for value in threshold_improvements
            )
            mean_brier = sum(brier_improvements) / len(brier_improvements) if brier_improvements else None
            mean_log_loss = sum(log_loss_improvements) / len(log_loss_improvements) if log_loss_improvements else None
            mean_threshold = (
                sum(threshold_improvements) / len(threshold_improvements)
                if threshold_improvements else None
            )
            threshold_samples_complete = len(threshold_improvements) == len(fold_specs)
            eligible = (
                len(fold_results) == len(fold_specs)
                and threshold_samples_complete
                and positive_brier >= 2
                and positive_log_loss >= 2
                and positive_threshold >= 2
                and mean_brier is not None and mean_brier > minimum_brier_improvement
                and mean_log_loss is not None and mean_log_loss > minimum_log_loss_improvement
                and mean_threshold is not None and mean_threshold > minimum_brier_improvement
                and min(brier_improvements) >= -0.001
                and min(log_loss_improvements) >= -0.002
                and min(threshold_improvements) >= -0.002
            )
            candidate_reports.append({
                "candidate": candidate_id,
                **{key: candidate[key] for key in ("poissonWeight", "priorMatches", "pooling", "logitPoolWeight") if key in candidate},
                "eligible": eligible,
                "foldCount": len(fold_results),
                "positiveBrierFolds": positive_brier,
                "positiveLogLossFolds": positive_log_loss,
                "positiveThresholdBrierFolds": positive_threshold,
                "meanBrierImprovement": round(mean_brier, 6) if mean_brier is not None else None,
                "meanLogLossImprovement": round(mean_log_loss, 6) if mean_log_loss is not None else None,
                "meanThresholdBrierImprovement": round(mean_threshold, 6) if mean_threshold is not None else None,
                "worstBrierImprovement": round(min(brier_improvements), 6) if brier_improvements else None,
                "worstLogLossImprovement": round(min(log_loss_improvements), 6) if log_loss_improvements else None,
                "worstThresholdBrierImprovement": round(min(threshold_improvements), 6) if threshold_improvements else None,
                "folds": fold_results,
            })

    eligible_candidates = [item for item in candidate_reports if item["eligible"]]
    eligible_candidates.sort(key=lambda item: (
        -item["meanThresholdBrierImprovement"],
        -item["meanBrierImprovement"],
        -item["meanLogLossImprovement"],
    ))
    selected = eligible_candidates[0] if eligible_candidates else None

    baseline_training = _home_scoring_candidate_rows(training_rows, HOME_SCORING_BASELINE_ID)
    baseline_holdout = _home_scoring_candidate_rows(outer_rows, HOME_SCORING_BASELINE_ID)
    training_rate = (
        sum(outcome for _, outcome in baseline_training) / len(baseline_training)
        if baseline_training else None
    )
    threshold_training = [
        row for row in baseline_training
        if row[0] >= THRESHOLDS["home_team_to_score"]
    ]
    baseline_threshold_training_rate = (
        sum(outcome for _, outcome in threshold_training) / len(threshold_training)
        if threshold_training else None
    )
    baseline_threshold_holdout = _summarize_threshold([
        row for row in baseline_holdout
        if row[0] >= THRESHOLDS["home_team_to_score"]
    ])
    baseline_all_holdout = _calibration_diagnostics(
        baseline_holdout, reference_rate=training_rate
    )
    outer_report = {
        "cutoff": outer_cutoff.isoformat() if outer_cutoff else None,
        "trainingObservations": len(baseline_training),
        "trainingThresholdSelections": len(threshold_training),
        "holdoutObservations": len(baseline_holdout),
        "threshold": THRESHOLDS["home_team_to_score"],
        "baseline": {
            "allPredictions": baseline_all_holdout,
            "thresholdSelections": baseline_threshold_holdout,
        },
        "candidate": None,
        "improvements": None,
        "status": "NOT_EVALUATED_NO_ROBUST_INNER_CANDIDATE",
    }
    if selected is not None:
        selected_id = selected["candidate"]
        candidate_training = _home_scoring_candidate_rows(training_rows, selected_id)
        candidate_holdout = _home_scoring_candidate_rows(outer_rows, selected_id)
        candidate_threshold_training = [
            row for row in candidate_training
            if row[0] >= THRESHOLDS["home_team_to_score"]
        ]
        candidate_threshold_holdout = [
            row for row in candidate_holdout
            if row[0] >= THRESHOLDS["home_team_to_score"]
        ]
        candidate_threshold_summary = _summarize_threshold(candidate_threshold_holdout)
        paired_threshold_holdout = _paired_home_scoring_threshold_comparison([
            (probabilities[HOME_SCORING_BASELINE_ID], probabilities[selected_id], outcome)
            for _, probabilities, outcome in outer_rows
            if isinstance(probabilities, dict)
            and HOME_SCORING_BASELINE_ID in probabilities
            and selected_id in probabilities
        ])
        candidate_diagnostics = _calibration_diagnostics(
            candidate_holdout, reference_rate=training_rate
        )
        candidate_threshold_rate = (
            sum(outcome for _, outcome in candidate_threshold_training)
            / len(candidate_threshold_training)
            if candidate_threshold_training else None
        )
        candidate_threshold_diagnostics = _calibration_diagnostics(
            candidate_threshold_holdout, reference_rate=candidate_threshold_rate
        )
        candidate_all_calibration_review = _calibration_review({
            "observations": len(candidate_holdout),
            "trainingObservations": len(candidate_training),
            "calibratedHoldout": candidate_diagnostics,
        })
        candidate_threshold_calibration_review = _calibration_review({
            "observations": len(candidate_threshold_holdout),
            "trainingObservations": len(candidate_threshold_training),
            "calibratedHoldout": candidate_threshold_diagnostics,
        })
        improvements = {
            "brierImprovement": round(
                baseline_all_holdout["brierScore"] - candidate_diagnostics["brierScore"], 6
            ) if baseline_all_holdout["brierScore"] is not None
            and candidate_diagnostics["brierScore"] is not None else None,
            "logLossImprovement": round(
                baseline_all_holdout["logLoss"] - candidate_diagnostics["logLoss"], 6
            ) if baseline_all_holdout["logLoss"] is not None
            and candidate_diagnostics["logLoss"] is not None else None,
            "thresholdBrierImprovement": paired_threshold_holdout["brierImprovement"]
            if (
                paired_threshold_holdout["observations"] >= 100
                and baseline_threshold_holdout["observations"] >= 100
                and candidate_threshold_summary["observations"] >= 100
            ) else None,
            "thresholdHitRateChange": round(
                candidate_threshold_summary["hitRate"] - baseline_threshold_holdout["hitRate"], 6
            ) if candidate_threshold_summary["hitRate"] is not None
            and baseline_threshold_holdout["hitRate"] is not None else None,
        }
        confirmed = (
            len(candidate_holdout) >= 100
            and len(candidate_training) >= 100
            and len(threshold_training) >= 100
            and baseline_threshold_holdout["observations"] >= 100
            and len(candidate_threshold_training) >= 100
            and candidate_threshold_summary["observations"] >= 100
            and improvements["brierImprovement"] is not None
            and improvements["brierImprovement"] > 0
            and improvements["logLossImprovement"] is not None
            and improvements["logLossImprovement"] > 0
            and improvements["thresholdBrierImprovement"] is not None
            and improvements["thresholdBrierImprovement"] > 0
            and paired_threshold_holdout["observations"] >= 100
            and candidate_threshold_calibration_review["status"] == "PASS_FOR_MANUAL_REVIEW"
        )
        outer_report.update({
            "selectedCandidate": selected_id,
            "candidate": {
                "allPredictions": candidate_diagnostics,
                "thresholdSelections": candidate_threshold_summary,
                "thresholdCalibration": candidate_threshold_diagnostics,
                "allPredictionCalibrationReview": candidate_all_calibration_review,
                "thresholdCalibrationReview": candidate_threshold_calibration_review,
            },
            "improvements": improvements,
            "pairedThresholdComparison": paired_threshold_holdout,
            "status": "OUTER_HOLDOUT_CONFIRMED" if confirmed else "OUTER_HOLDOUT_NOT_CONFIRMED",
        })

    return {
        "status": (
            "NO_ROBUST_CANDIDATE" if selected is None
            else "CANDIDATE_SURVIVED_OUTER_HOLDOUT"
            if outer_report["status"] == "OUTER_HOLDOUT_CONFIRMED"
            else "CANDIDATE_NOT_CONFIRMED_ON_OUTER_HOLDOUT"
        ),
        "method": "Predeclared Poisson/venue blend grid; three non-overlapping rolling-origin inner folds; one untouched final 20% outer holdout",
        "baselineCandidate": HOME_SCORING_BASELINE_ID,
        "candidateGrid": [
            {key: candidate[key] for key in ("id", "poissonWeight", "priorMatches", "pooling", "logitPoolWeight") if key in candidate}
            for candidate in HOME_SCORING_CHALLENGERS
        ],
        "trainingObservations": len(training_rows),
        "outerHoldoutObservations": len(outer_rows),
        "innerFoldCount": len(fold_inputs),
        "outerHoldoutUsedForSelection": False,
        "selectedCandidate": selected["candidate"] if selected else None,
        "candidates": candidate_reports,
        "outerHoldout": outer_report,
        "activationAllowed": False,
        "note": "Diagnostic challenger only. A candidate must improve Brier, log loss and threshold-selected Brier across chronological folds and then survive the untouched outer holdout. No live probability or approval gate is changed.",
    }

def _btts_comparison_row(date, production_markets, challenger_markets, outcome):
    """Build a BTTS comparison against the actual production prediction."""
    baseline = production_markets.get("btts") if isinstance(production_markets, dict) else None
    challenger = challenger_markets.get("btts") if isinstance(challenger_markets, dict) else None
    if (date is None or not isinstance(baseline, dict) or not isinstance(challenger, dict)
            or not _valid_probability(baseline.get("probability"))
            or not _valid_probability(challenger.get("probability"))
            or isinstance(outcome, bool) or outcome not in (0, 1)):
        return None
    return (date, float(baseline["probability"]), float(challenger["probability"]), int(outcome))


def _btts_diagnostic_challenger(dated_rows, minimum_training=100, minimum_validation=30):
    """Compare predeclared BTTS challenger using matched chronological cohorts.

    The final 20% is evaluated once and never used to choose or tune the candidate.
    Inner and outer comparisons require both Brier and log-loss improvement.
    Outer calibration must also be non-inferior within a declared tolerance.
    Rows are (date, production_probability, challenger_probability, outcome).
    """
    valid = []
    for row in dated_rows:
        if not isinstance(row, (tuple, list)) or len(row) != 4:
            continue
        date, baseline, challenger, outcome = row
        if (date is None or not _valid_probability(baseline)
                or not _valid_probability(challenger)
                or outcome not in (0, 1) or isinstance(outcome, bool)):
            continue
        valid.append((date, float(baseline), float(challenger), int(outcome)))
    ordered = sorted(valid, key=lambda row: row[0])
    dates = sorted({_calendar_date(row[0]) for row in ordered})
    if len(dates) < 5:
        return {
            "status": "INSUFFICIENT_DISTINCT_DATES",
            "observations": len(ordered),
            "innerFoldCount": 0,
            "outerHoldoutUsedForSelection": False,
            "activationAllowed": False,
        }
    cutoff = dates[max(1, min(len(dates) - 1, int(len(dates) * 0.8)))]
    training = [row for row in ordered if _calendar_date(row[0]) < cutoff]
    holdout = [row for row in ordered if _calendar_date(row[0]) >= cutoff]
    train_dates = sorted({_calendar_date(row[0]) for row in training})
    folds = []
    for fit_fraction, end_fraction in ((0.50, 0.70), (0.70, 0.85), (0.85, 1.00)):
        if len(train_dates) < 5:
            break
        fit_index = max(1, min(len(train_dates) - 1, int(len(train_dates) * fit_fraction)))
        end_index = min(len(train_dates), max(fit_index + 1, int(len(train_dates) * end_fraction)))
        fit_cutoff = train_dates[fit_index]
        end_cutoff = train_dates[end_index] if end_index < len(train_dates) else None
        fit = [r for r in training if _calendar_date(r[0]) < fit_cutoff]
        validation = [
            r for r in training
            if _calendar_date(r[0]) >= fit_cutoff
            and (end_cutoff is None or _calendar_date(r[0]) < end_cutoff)
        ]
        if len(fit) < minimum_training or len(validation) < minimum_validation:
            continue
        baseline_rows = [(r[1], r[3]) for r in validation]
        challenger_rows = [(r[2], r[3]) for r in validation]
        baseline_brier = sum((p - y) ** 2 for p, y in baseline_rows) / len(baseline_rows)
        challenger_brier = sum((p - y) ** 2 for p, y in challenger_rows) / len(challenger_rows)
        baseline_log_loss = _binary_log_loss(baseline_rows)
        challenger_log_loss = _binary_log_loss(challenger_rows)
        threshold = THRESHOLDS["btts"]
        threshold_cohort = [r for r in validation if r[2] >= threshold]
        threshold_brier_improvement = (
            sum((r[1] - r[3]) ** 2 for r in threshold_cohort) / len(threshold_cohort)
            - sum((r[2] - r[3]) ** 2 for r in threshold_cohort) / len(threshold_cohort)
            if threshold_cohort else None
        )
        folds.append({
            "fitObservations": len(fit),
            "validationObservations": len(validation),
            "baselineBrier": round(baseline_brier, 6),
            "challengerBrier": round(challenger_brier, 6),
            "brierImprovement": round(baseline_brier - challenger_brier, 6),
            "baselineLogLoss": round(baseline_log_loss, 6),
            "challengerLogLoss": round(challenger_log_loss, 6),
            "logLossImprovement": round(baseline_log_loss - challenger_log_loss, 6),
            "candidateThresholdObservations": len(threshold_cohort),
            "baselineThresholdObservations": sum(r[1] >= threshold for r in validation),
            "thresholdBrierImprovement": (
                round(threshold_brier_improvement, 6)
                if threshold_brier_improvement is not None else None
            ),
        })
    baseline_holdout = [(r[1], r[3]) for r in holdout]
    challenger_holdout = [(r[2], r[3]) for r in holdout]
    baseline_rate = sum(r[3] for r in training) / len(training) if training else None
    baseline_metrics = _calibration_diagnostics(baseline_holdout, reference_rate=baseline_rate)
    challenger_metrics = _calibration_diagnostics(challenger_holdout, reference_rate=baseline_rate)
    brier_improvement = (
        baseline_metrics["brierScore"] - challenger_metrics["brierScore"]
        if baseline_metrics.get("brierScore") is not None
        and challenger_metrics.get("brierScore") is not None else None
    )
    log_loss_improvement = (
        baseline_metrics["logLoss"] - challenger_metrics["logLoss"]
        if baseline_metrics.get("logLoss") is not None
        and challenger_metrics.get("logLoss") is not None else None
    )
    threshold = THRESHOLDS["btts"]
    threshold_holdout = [r for r in holdout if r[2] >= threshold]
    threshold_brier_improvement = (
        sum((r[1] - r[3]) ** 2 for r in threshold_holdout) / len(threshold_holdout)
        - sum((r[2] - r[3]) ** 2 for r in threshold_holdout) / len(threshold_holdout)
        if threshold_holdout else None
    )
    calibration_tolerance = 0.02
    calibration_fields = (
        "absoluteCalibrationGap", "expectedCalibrationError", "maximumCalibrationError",
        "equalFrequencyExpectedCalibrationError", "equalFrequencyMaximumCalibrationError",
    )
    # Use the shared fail-closed validator: bool is an int subclass in Python,
    # and NaN/inf or out-of-range diagnostics must never qualify as calibrated.
    calibration_non_inferior = _calibration_metrics_non_inferior(
        baseline_metrics, challenger_metrics, calibration_fields,
        tolerance=calibration_tolerance,
    )
    inner_brier_passes = sum(f["brierImprovement"] > 0 for f in folds)
    inner_log_loss_passes = sum(f["logLossImprovement"] > 0 for f in folds)
    inner_threshold_passes = sum(
        f["candidateThresholdObservations"] >= minimum_validation
        and f["thresholdBrierImprovement"] is not None
        and f["thresholdBrierImprovement"] > 0
        for f in folds
    )
    eligible = (
        len(folds) == 3
        and len(holdout) >= minimum_validation
        and inner_brier_passes >= 2
        and inner_log_loss_passes >= 2
        and inner_threshold_passes >= 2
        and sum(f["brierImprovement"] for f in folds) / len(folds) > 0
        and sum(f["logLossImprovement"] for f in folds) / len(folds) > 0
        and brier_improvement is not None and brier_improvement > 0
        and log_loss_improvement is not None and log_loss_improvement > 0
        and all(f["candidateThresholdObservations"] >= minimum_validation for f in folds)
        and len(threshold_holdout) >= minimum_validation
        and threshold_brier_improvement is not None and threshold_brier_improvement > 0
        and calibration_non_inferior
    )
    return {
        "status": "DIAGNOSTIC_CANDIDATE_SURVIVED_INNER_AND_OUTER" if eligible
                  else "DIAGNOSTIC_CANDIDATE_NOT_CONFIRMED",
        "method": "matched fixtures; three rolling-origin inner folds; untouched final 20% holdout",
        "candidate": "poisson_plus_team_btts_form",
        "observations": len(ordered),
        "trainingObservations": len(training),
        "outerHoldoutObservations": len(holdout),
        "outerHoldoutCutoff": cutoff.isoformat(),
        "innerFoldCount": len(folds),
        "innerFolds": folds,
        "innerSummary": {
            "brierImprovingFolds": inner_brier_passes,
            "logLossImprovingFolds": inner_log_loss_passes,
            "thresholdBrierImprovingFolds": inner_threshold_passes,
        },
        "outerHoldout": {
            "baseline": baseline_metrics,
            "challenger": challenger_metrics,
            "brierImprovement": round(brier_improvement, 6) if brier_improvement is not None else None,
            "logLossImprovement": round(log_loss_improvement, 6) if log_loss_improvement is not None else None,
            "candidateThresholdObservations": len(threshold_holdout),
            "baselineThresholdObservations": sum(r[1] >= threshold for r in holdout),
            "threshold": threshold,
            "thresholdBrierImprovement": (
                round(threshold_brier_improvement, 6)
                if threshold_brier_improvement is not None else None
            ),
            "calibrationTolerance": calibration_tolerance,
            "calibrationNonInferior": calibration_non_inferior,
        },
        "outerHoldoutUsedForSelection": False,
        "activationAllowed": False,
        "note": "Diagnostic only; candidate must improve Brier and log loss on inner folds and untouched holdout, with calibration non-inferior. It does not alter live probabilities, thresholds, market allocation, or approval.",
    }

def _straight_win_diagnostic_challengers(rows_by_candidate, minimum_training=100, minimum_validation=30):
    """Select a single Straight Win challenger on inner folds, then test it once."""
    threshold = THRESHOLDS["straight_win"]
    calibration_fields = (
        "absoluteCalibrationGap", "expectedCalibrationError", "maximumCalibrationError",
        "equalFrequencyExpectedCalibrationError", "equalFrequencyMaximumCalibrationError",
    )
    prepared = {}
    reports = {}

    for name, source_rows in (rows_by_candidate or {}).items():
        rows = []
        for row in source_rows:
            if not isinstance(row, (tuple, list)) or len(row) != 7:
                continue
            date, bh, ba, ch, ca, hg, ag = row
            if date is None or any(not _valid_probability(x) for x in (bh, ba, ch, ca)):
                continue
            # Straight Win has three mutually exclusive outcomes: home win,
            # draw, away win. Home/away probabilities must therefore leave
            # non-negative probability mass for the draw.
            if float(bh) + float(ba) > 1.0 + 1e-9 or float(ch) + float(ca) > 1.0 + 1e-9:
                continue
            if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in (hg, ag)):
                continue
            side = "HOME" if ch >= ca else "AWAY"
            base = float(bh if side == "HOME" else ba)
            candidate = float(ch if side == "HOME" else ca)
            outcome = int(hg > ag) if side == "HOME" else int(ag > hg)
            base_side = "HOME" if bh >= ba else "AWAY"
            rows.append((date, base, candidate, outcome, int(side == base_side)))
        rows.sort(key=lambda x: x[0])
        dates = sorted({_calendar_date(r[0]) for r in rows})
        if len(dates) < 5:
            reports[name] = {
                "status": "INSUFFICIENT_DISTINCT_DATES",
                "observations": len(rows),
                "innerFoldCount": 0,
                "outerHoldoutUsedForSelection": False,
                "activationAllowed": False,
            }
            continue

        cutoff = dates[max(1, min(len(dates) - 1, int(len(dates) * 0.8)))]
        training = [r for r in rows if _calendar_date(r[0]) < cutoff]
        holdout = [r for r in rows if _calendar_date(r[0]) >= cutoff]
        train_dates = sorted({_calendar_date(r[0]) for r in training})
        folds = []
        for fit_fraction, end_fraction in ((0.50, 0.70), (0.70, 0.85), (0.85, 1.00)):
            if len(train_dates) < 5:
                break
            fit_index = max(1, min(len(train_dates) - 1, int(len(train_dates) * fit_fraction)))
            end_index = min(len(train_dates), max(fit_index + 1, int(len(train_dates) * end_fraction)))
            fit_cutoff = train_dates[fit_index]
            end_cutoff = train_dates[end_index] if end_index < len(train_dates) else None
            fit = [r for r in training if _calendar_date(r[0]) < fit_cutoff]
            validation = [
                r for r in training
                if _calendar_date(r[0]) >= fit_cutoff
                and (end_cutoff is None or _calendar_date(r[0]) < end_cutoff)
            ]
            if len(fit) < minimum_training or len(validation) < minimum_validation:
                continue

            baseline_pairs = [(r[1], r[3]) for r in validation]
            candidate_pairs = [(r[2], r[3]) for r in validation]
            baseline_rate = sum(r[3] for r in fit) / len(fit)
            baseline_metrics = _calibration_diagnostics(baseline_pairs, reference_rate=baseline_rate)
            candidate_metrics = _calibration_diagnostics(candidate_pairs, reference_rate=baseline_rate)
            threshold_cohort = [r for r in validation if r[2] >= threshold]
            threshold_gain = (
                sum((r[1] - r[3]) ** 2 for r in threshold_cohort) / len(threshold_cohort)
                - sum((r[2] - r[3]) ** 2 for r in threshold_cohort) / len(threshold_cohort)
                if threshold_cohort else None
            )
            baseline_brier = sum((p - y) ** 2 for p, y in baseline_pairs) / len(baseline_pairs)
            candidate_brier = sum((p - y) ** 2 for p, y in candidate_pairs) / len(candidate_pairs)
            baseline_log_loss = _binary_log_loss(baseline_pairs)
            candidate_log_loss = _binary_log_loss(candidate_pairs)
            folds.append({
                "fitObservations": len(fit),
                "validationObservations": len(validation),
                "brierImprovement": round(baseline_brier - candidate_brier, 6),
                "logLossImprovement": round(baseline_log_loss - candidate_log_loss, 6),
                "candidateThresholdObservations": len(threshold_cohort),
                "baselineThresholdObservations": sum(r[1] >= threshold for r in validation),
                "thresholdBrierImprovement": round(threshold_gain, 6) if threshold_gain is not None else None,
                "calibrationNonInferior": _calibration_metrics_non_inferior(
                    baseline_metrics, candidate_metrics, calibration_fields
                ),
            })

        brier_passes = sum(f["brierImprovement"] > 0 for f in folds)
        log_loss_passes = sum(f["logLossImprovement"] > 0 for f in folds)
        threshold_passes = sum(
            f["candidateThresholdObservations"] >= minimum_validation
            and f["thresholdBrierImprovement"] is not None
            and f["thresholdBrierImprovement"] > 0
            for f in folds
        )
        mean_brier_gain = (
            sum(f["brierImprovement"] for f in folds) / len(folds) if folds else None
        )
        mean_log_loss_gain = (
            sum(f["logLossImprovement"] for f in folds) / len(folds) if folds else None
        )
        mean_threshold_gain = (
            sum(f["thresholdBrierImprovement"] for f in folds
                if f["thresholdBrierImprovement"] is not None)
            / sum(f["thresholdBrierImprovement"] is not None for f in folds)
            if folds and any(f["thresholdBrierImprovement"] is not None for f in folds) else None
        )
        inner_eligible = (
            len(folds) == 3
            and all(f["candidateThresholdObservations"] >= minimum_validation for f in folds)
            and brier_passes >= 2
            and log_loss_passes >= 2
            and threshold_passes >= 2
            and mean_brier_gain is not None and mean_brier_gain > 0
            and mean_log_loss_gain is not None and mean_log_loss_gain > 0
            and all(f["calibrationNonInferior"] for f in folds)
        )
        reports[name] = {
            "status": "INNER_CANDIDATE_ELIGIBLE" if inner_eligible else "INNER_CANDIDATE_NOT_CONFIRMED",
            "observations": len(rows),
            "trainingObservations": len(training),
            "outerHoldoutObservations": len(holdout),
            "outerHoldoutCutoff": cutoff.isoformat(),
            "innerFoldCount": len(folds),
            "innerFolds": folds,
            "innerSummary": {
                "brierImprovingFolds": brier_passes,
                "logLossImprovingFolds": log_loss_passes,
                "thresholdBrierImprovingFolds": threshold_passes,
                "meanBrierImprovement": round(mean_brier_gain, 6) if mean_brier_gain is not None else None,
                "meanLogLossImprovement": round(mean_log_loss_gain, 6) if mean_log_loss_gain is not None else None,
                "meanThresholdBrierImprovement": round(mean_threshold_gain, 6) if mean_threshold_gain is not None else None,
                "allFoldCalibrationNonInferior": all(f["calibrationNonInferior"] for f in folds) if folds else False,
            },
            "outerHoldout": {"status": "NOT_EVALUATED_PENDING_INNER_SELECTION"},
            "outerHoldoutUsedForSelection": False,
            "activationAllowed": False,
        }
        if inner_eligible:
            prepared[name] = {
                "rows": rows, "training": training, "holdout": holdout,
                "cutoff": cutoff, "innerSummary": reports[name]["innerSummary"],
            }

    if not prepared:
        return {
            "method": "inner-fold candidate selection; one untouched outer holdout evaluation; fixed threshold",
            "threshold": threshold,
            "status": "NO_ROBUST_INNER_CANDIDATE",
            "selectedCandidate": None,
            "outerHoldout": {"status": "NOT_EVALUATED_NO_INNER_CANDIDATE"},
            "outerHoldoutUsedForSelection": False,
            "candidates": reports,
            "activationAllowed": False,
        }

    selected_name = max(
        prepared,
        key=lambda name: (
            prepared[name]["innerSummary"]["meanBrierImprovement"],
            prepared[name]["innerSummary"]["meanLogLossImprovement"],
            prepared[name]["innerSummary"]["meanThresholdBrierImprovement"] or float("-inf"),
            name,
        ),
    )
    for name in reports:
        if name != selected_name:
            if name in prepared:
                reports[name]["status"] = "INNER_ELIGIBLE_NOT_SELECTED"
            reports[name]["outerHoldout"] = {"status": "NOT_EVALUATED_NOT_SELECTED_ON_INNER_FOLDS"}

    selected = prepared[selected_name]
    training, holdout = selected["training"], selected["holdout"]
    baseline_rows = [(r[1], r[3]) for r in holdout]
    candidate_rows = [(r[2], r[3]) for r in holdout]
    baseline_rate = sum(r[3] for r in training) / len(training) if training else None
    baseline_metrics = _calibration_diagnostics(baseline_rows, reference_rate=baseline_rate)
    candidate_metrics = _calibration_diagnostics(candidate_rows, reference_rate=baseline_rate)
    threshold_cohort = [r for r in holdout if r[2] >= threshold]
    threshold_gain = (
        sum((r[1] - r[3]) ** 2 for r in threshold_cohort) / len(threshold_cohort)
        - sum((r[2] - r[3]) ** 2 for r in threshold_cohort) / len(threshold_cohort)
        if threshold_cohort else None
    )
    brier_gain = (
        baseline_metrics["brierScore"] - candidate_metrics["brierScore"]
        if baseline_metrics.get("brierScore") is not None and candidate_metrics.get("brierScore") is not None
        else None
    )
    log_loss_gain = (
        baseline_metrics["logLoss"] - candidate_metrics["logLoss"]
        if baseline_metrics.get("logLoss") is not None and candidate_metrics.get("logLoss") is not None
        else None
    )
    calibration_ok = _calibration_metrics_non_inferior(
        baseline_metrics, candidate_metrics, calibration_fields
    )
    outer_pass = (
        len(holdout) >= minimum_validation
        and brier_gain is not None and brier_gain > 0
        and log_loss_gain is not None and log_loss_gain > 0
        and len(threshold_cohort) >= minimum_validation
        and threshold_gain is not None and threshold_gain > 0
        and calibration_ok
    )
    outer_report = {
        "status": "OUTER_HOLDOUT_CONFIRMED" if outer_pass else "OUTER_HOLDOUT_NOT_CONFIRMED",
        "baseline": baseline_metrics,
        "challenger": candidate_metrics,
        "brierImprovement": round(brier_gain, 6) if brier_gain is not None else None,
        "logLossImprovement": round(log_loss_gain, 6) if log_loss_gain is not None else None,
        "candidateThresholdObservations": len(threshold_cohort),
        "baselineThresholdObservations": sum(r[1] >= threshold for r in holdout),
        "thresholdBrierImprovement": round(threshold_gain, 6) if threshold_gain is not None else None,
        "selectionAgreementRate": round(sum(r[4] for r in holdout) / len(holdout), 4) if holdout else None,
        "calibrationNonInferior": calibration_ok,
        "calibrationTolerance": 0.02,
    }
    reports[selected_name]["status"] = (
        "CANDIDATE_SURVIVED_OUTER_HOLDOUT" if outer_pass
        else "CANDIDATE_NOT_CONFIRMED_ON_OUTER_HOLDOUT"
    )
    reports[selected_name]["outerHoldout"] = outer_report
    reports[selected_name]["outerHoldoutUsedForSelection"] = False
    return {
        "method": "inner-fold candidate selection; one untouched outer holdout evaluation; fixed threshold",
        "threshold": threshold,
        "status": "CANDIDATE_SURVIVED_OUTER_HOLDOUT" if outer_pass
                  else "CANDIDATE_NOT_CONFIRMED_ON_OUTER_HOLDOUT",
        "selectedCandidate": selected_name,
        "outerHoldout": outer_report,
        "outerHoldoutUsedForSelection": False,
        "candidates": reports,
        "activationAllowed": False,
    }


def _threshold_for_market(market):
    return THRESHOLDS["home_team_to_score"] if market == "team_to_score" else THRESHOLDS[market]


def _calibrated_threshold_evidence(dated_rows, threshold_dated_rows, cutoff, market, scaler):
    """Apply the same training-only market calibrator before its threshold."""
    cutoff = _calendar_date(cutoff) if cutoff is not None else None
    training_dated = [row for row in dated_rows if cutoff is not None and _calendar_date(row[0]) < cutoff]
    holdout_dated = [row for row in dated_rows if cutoff is not None and _calendar_date(row[0]) >= cutoff]
    selected_strength = scaler.get("strength") if isinstance(scaler, dict) else None
    oof_training, fold_reports = _rolling_oof_calibrated_rows(
        training_dated, strength=selected_strength
    )
    training_pairs = [(p, y) for _, p, y in oof_training]
    holdout_pairs = [(p, y) for _, p, y in holdout_dated]
    calibrated_holdout = _apply_platt_scaler(holdout_pairs, scaler) if scaler is not None else holdout_pairs
    threshold = _threshold_for_market(market)
    training_picks = [(p, y) for p, y in training_pairs if p >= threshold]
    holdout_picks = [(p, y) for p, y in calibrated_holdout if p >= threshold]
    raw_training_picks = sum(
        _calendar_date(date) < cutoff and probability >= threshold
        for date, probability, _ in threshold_dated_rows
    ) if cutoff is not None else 0
    raw_holdout_picks = sum(
        _calendar_date(date) >= cutoff and probability >= threshold
        for date, probability, _ in threshold_dated_rows
    ) if cutoff is not None else 0
    calibrated_dated = oof_training + [
        (date, probability, outcome)
        for (date, _, outcome), (probability, _) in zip(holdout_dated, calibrated_holdout)
    ]
    return {
        "training": training_picks, "holdout": holdout_picks,
        "rawTrainingSelections": raw_training_picks,
        "rawHoldoutSelections": raw_holdout_picks,
        "calibratedDatedRows": sorted(calibrated_dated, key=lambda row: row[0]),
        "trainingCalibrationFolds": fold_reports, "threshold": threshold,
    }


def _calendar_date(value):
    """Normalize kickoff timestamps to calendar dates for leakage-safe splits."""
    return value.date() if isinstance(value, datetime) else value


def _chronological_cutoff(dates, train_fraction=0.8, minimum_dates=5):
    """Choose a cutoff from distinct calendar dates, never individual kickoffs."""
    distinct_dates = sorted({_calendar_date(value) for value in dates})
    if len(distinct_dates) < minimum_dates:
        return None
    split_index = max(1, min(
        len(distinct_dates) - 1, int(len(distinct_dates) * train_fraction)
    ))
    return distinct_dates[split_index]


def _chronological_split(dated_rows, train_fraction=0.8, minimum_dates=5):
    """Keep every fixture on a calendar date wholly in train or holdout."""
    ordered = sorted(dated_rows, key=lambda row: row[0])
    cutoff = _chronological_cutoff(
        (row[0] for row in ordered), train_fraction, minimum_dates
    )
    if cutoff is None:
        return [], [(p, y) for _, p, y in ordered], None
    training = [(p, y) for date, p, y in ordered if _calendar_date(date) < cutoff]
    holdout = [(p, y) for date, p, y in ordered if _calendar_date(date) >= cutoff]
    return training, holdout, cutoff


def _threshold_sensitivity(dated_rows, cutoff, thresholds=(0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85),
                          minimum_training=100, minimum_holdout=100):
    """Audit fixed probability thresholds on a chronological, untouched holdout.

    The 0.45 and 0.50 diagnostic points expose whether conservative markets
    such as BTTS and Straight Win are being starved of qualifying selections.
    This audit never changes production thresholds or selects a threshold
    from holdout outcomes; the production gate remains separately enforced.
    """
    report = []
    for threshold in thresholds:
        training = [
            (probability, result) for date, probability, result in dated_rows
            if cutoff is not None and _calendar_date(date) < cutoff and probability >= threshold
        ]
        holdout = [
            (probability, result) for date, probability, result in dated_rows
            if cutoff is not None and _calendar_date(date) >= cutoff and probability >= threshold
        ]
        training_rate = (
            sum(result for _, result in training) / len(training) if training else None
        )
        if holdout:
            hit_rate = sum(result for _, result in holdout) / len(holdout)
            brier = sum((probability - result) ** 2 for probability, result in holdout) / len(holdout)
            reference = training_rate
            reference_brier = (
                sum((reference - result) ** 2 for _, result in holdout) / len(holdout)
                if reference is not None else None
            )
            skill = (
                1 - brier / reference_brier
                if reference_brier is not None and reference_brier > 0 else None
            )
        else:
            hit_rate = brier = reference_brier = skill = None
        ready = len(training) >= minimum_training and len(holdout) >= minimum_holdout
        report.append({
            "threshold": threshold,
            "trainingSelections": len(training),
            "holdoutSelections": len(holdout),
            "holdoutHitRate": round(hit_rate, 4) if hit_rate is not None else None,
            "holdoutBrierScore": round(brier, 4) if brier is not None else None,
            "trainingBaseRate": round(training_rate, 4) if training_rate is not None else None,
            "holdoutReferenceBrierScore": round(reference_brier, 4) if reference_brier is not None else None,
            "holdoutBrierSkillScore": round(skill, 4) if skill is not None else None,
            "sampleStatus": "SUFFICIENT_FOR_REVIEW" if ready else "INSUFFICIENT_SAMPLE",
        })
    return report


def _league_market_holdout(dated_rows, threshold_dated_rows, market="over_1_5"):
    """Evaluate league/market probabilities using calibration-before-threshold."""
    training, holdout, cutoff = _chronological_split(dated_rows)
    reference_rate = (sum(y for _, y in training) / len(training)) if training else None
    diagnostics = _calibration_diagnostics(holdout, reference_rate=reference_rate)
    diagnostics.update({
        "cutoff": cutoff.isoformat() if cutoff else None,
        "method": "League-specific final 20% of distinct match dates; training-only benchmark and calibrator",
        "trainingObservations": len(training),
        "status": "READY_FOR_REVIEW" if len(holdout) >= 50 else "INSUFFICIENT_SAMPLE",
    })
    dated_training = [row for row in dated_rows if cutoff is not None and _calendar_date(row[0]) < cutoff]
    scaler, calibration_method = _select_platt_scaler(dated_training)
    diagnostics["calibrationMethod"] = (
        {**scaler, "selection": calibration_method} if scaler is not None else calibration_method
    )
    selected_holdout = _apply_platt_scaler(holdout, scaler) if scaler is not None else holdout
    diagnostics["calibratedHoldout"] = _calibration_diagnostics(selected_holdout, reference_rate=reference_rate)
    diagnostics["calibrationReview"] = _calibration_review(diagnostics)

    evidence = _calibrated_threshold_evidence(dated_rows, threshold_dated_rows, cutoff, market, scaler)
    threshold_training, threshold_holdout = evidence["training"], evidence["holdout"]
    threshold_reference = (
        sum(y for _, y in threshold_training) / len(threshold_training) if threshold_training else None
    )
    calibrated_threshold = _calibration_diagnostics(threshold_holdout, reference_rate=threshold_reference)
    threshold_diagnostics = dict(calibrated_threshold or {})
    threshold_diagnostics.update({
        "cutoff": cutoff.isoformat() if cutoff else None,
        "method": "League-specific predictions calibrated on earlier dates before applying the market threshold",
        "trainingObservations": len(threshold_training),
        "rawTrainingSelections": evidence["rawTrainingSelections"],
        "rawHoldoutSelections": evidence["rawHoldoutSelections"],
        "threshold": evidence["threshold"],
        "calibrationMethod": {
            "method": "market_calibrator_applied_before_threshold",
            "selection": calibration_method,
            "trainingOofFolds": evidence["trainingCalibrationFolds"],
        },
        "calibrated": calibrated_threshold,
        "calibrationReview": _calibration_review({
            "observations": len(threshold_holdout),
            "trainingObservations": len(threshold_training),
            "calibratedHoldout": calibrated_threshold or {},
        }),
    })
    diagnostics["thresholdSelectionHoldout"] = threshold_diagnostics
    # Report the fixed threshold grid separately for each league and market.
    # The cutoff comes from all league/market predictions, not from a
    # threshold-filtered subset, so changing a diagnostic threshold cannot
    # move the chronological boundary or leak holdout outcomes into training.
    diagnostics["thresholdSensitivity"] = _threshold_sensitivity(
        dated_rows, cutoff
    )
    return diagnostics


def _prior_history(ordered, index, when, lookback_days=BACKTEST_LOOKBACK_DAYS):
    """Return results strictly before kickoff inside an exact rolling time window.

    Earlier fixtures on the same day are valid evidence; fixtures at the same
    kickoff time or later are excluded. The model boundary applies the same
    strict timestamp cutoff again before calculating any features.
    """
    cutoff = when - timedelta(days=lookback_days)
    selected = []
    for row in ordered[:index]:
        kickoff = parse_date(row)
        if kickoff is not None and cutoff <= kickoff < when:
            selected.append(row)
    return selected

def _deduplicate_history(rows):
    """Remove duplicate provider fixtures before scoring or counting evidence.

    Sportmonks fixture IDs are authoritative. For legacy rows without IDs, use
    a stable kickoff/competition/team identity so repeated imports cannot
    inflate training or holdout sample counts.
    """
    unique = []
    seen = set()
    duplicates = 0
    for row in rows:
        fixture_id = row.get("id")
        if fixture_id is not None:
            key = ("fixture_id", str(fixture_id))
        else:
            kickoff = parse_date(row)
            if kickoff is None:
                # Undated rows are excluded by evaluate; retain a deterministic
                # fallback for direct callers of this helper.
                kickoff = row.get("date")
            key = (
                "fixture_identity",
                str(row.get("leagueId") or ""),
                str(kickoff),
                str(row.get("homeId") or row.get("home") or "").casefold(),
                str(row.get("awayId") or row.get("away") or "").casefold(),
            )
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        unique.append(row)
    return unique, duplicates


def evaluate(history):
    eligible = [m for m in history if valid_result(m) and parse_date(m)]
    ordered, duplicate_fixtures_removed = _deduplicate_history(
        sorted(eligible, key=parse_date)
    )
    samples = defaultdict(list)
    threshold_samples = defaultdict(list)
    baseline_samples = defaultdict(list)
    baseline_threshold_samples = defaultdict(list)
    # Ablation variants isolate the contribution of league-market priors and Elo.
    # They are diagnostic only; no variant can approve or activate a market.
    variant_samples = {
        "poisson_plus_market_priors": defaultdict(list),
        "poisson_plus_elo": defaultdict(list),
        "poisson_goal_priors_plus_elo_without_outcome_priors": defaultdict(list),
        "poisson_market_priors_and_elo": defaultdict(list),
        "poisson_plus_team_btts_form": defaultdict(list),
    }
    variant_threshold_samples = {
        name: defaultdict(list) for name in variant_samples
    }
    variant_dated_samples = {
        name: defaultdict(list) for name in variant_samples
    }
    variant_dated_threshold_samples = {
        name: defaultdict(list) for name in variant_samples
    }
    league_variant_samples = defaultdict(
        lambda: {name: defaultdict(list) for name in variant_samples}
    )
    league_variant_threshold_samples = defaultdict(
        lambda: {name: defaultdict(list) for name in variant_samples}
    )
    league_variant_dated_samples = defaultdict(
        lambda: {name: defaultdict(list) for name in variant_samples}
    )
    league_variant_dated_threshold_samples = defaultdict(
        lambda: {name: defaultdict(list) for name in variant_samples}
    )
    league_samples = defaultdict(lambda: defaultdict(list))
    league_threshold_samples = defaultdict(lambda: defaultdict(list))
    league_dated_samples = defaultdict(lambda: defaultdict(list))
    league_dated_threshold_samples = defaultdict(lambda: defaultdict(list))
    league_metadata = {}
    # Keep every valid dated competition in the approval denominator, even
    # when its fixtures cannot yet be predicted because prior history is sparse.
    for fixture in ordered:
        league_key = (fixture.get("leagueId"), fixture.get("league") or "Unknown")
        league_metadata[league_key] = {
            "leagueId": fixture.get("leagueId"),
            "league": fixture.get("league") or "Unknown",
        }
        league_samples[league_key]
    dated_samples = defaultdict(list)
    dated_threshold_samples = defaultdict(list)
    home_scoring_dated_samples = []
    home_scoring_feature_dated_samples = []
    btts_diagnostic_dated_samples = []
    straight_win_diagnostic_dated_samples = defaultdict(list)
    btts_feature_dated_samples = []
    straight_win_feature_dated_samples = []
    dixon_coles_btts_rows = []
    dixon_coles_straight_rows = []
    skipped = 0
    for index, actual in enumerate(ordered):
        when = parse_date(actual)
        prior = _prior_history(ordered, index, when)
        prediction = estimate_fixture(actual, prior)
        baseline_prediction = estimate_fixture(actual, prior, use_market_priors=False, use_elo=False)
        ablation_predictions = {
            "poisson_plus_market_priors": estimate_fixture(actual, prior, use_market_priors=True, use_elo=False),
            "poisson_plus_elo": estimate_fixture(actual, prior, use_market_priors=False, use_elo=True),
            "poisson_goal_priors_plus_elo_without_outcome_priors": estimate_fixture(
                actual, prior, use_market_priors=True, use_outcome_market_priors=False, use_elo=True
            ),
            "poisson_market_priors_and_elo": estimate_fixture(actual, prior, use_market_priors=True, use_outcome_market_priors=True, use_elo=True),
            "poisson_plus_team_btts_form": estimate_fixture(actual, prior, use_market_priors=True, use_elo=False, use_btts_team_form=True),
        }
        if (prediction.get("status") != "ESTIMATED"
                or baseline_prediction.get("status") != "ESTIMATED"
                or any(value.get("status") != "ESTIMATED" for value in ablation_predictions.values())):
            skipped += 1
            continue
        actual_outcomes = outcomes(actual)
        home_candidate_probabilities = _home_scoring_candidate_probabilities(prediction)
        if home_candidate_probabilities:
            home_outcome = int(actual["homeGoals"] >= 1)
            home_scoring_dated_samples.append((
                when, home_candidate_probabilities, home_outcome
            ))
            feature_vector = extract_home_scoring_features(prediction)
            baseline_probability = home_candidate_probabilities.get(HOME_SCORING_BASELINE_ID)
            if feature_vector is not None and baseline_probability is not None:
                home_scoring_feature_dated_samples.append((
                    when, feature_vector, float(baseline_probability), home_outcome
                ))
        prediction_markets = dict(prediction.get("markets", {}))
        prediction_markets["team_to_score"] = _best_team_score_entry(prediction_markets)

        # Independent low-score-dependence challenger. rho is fitted from the
        # fixture's prior league history only; this path is diagnostic-only.
        expected_goals = prediction.get("expectedGoals") or {}
        home_lambda, away_lambda = expected_goals.get("home"), expected_goals.get("away")
        if (isinstance(home_lambda, (int, float)) and not isinstance(home_lambda, bool)
                and math.isfinite(home_lambda) and 0 < home_lambda <= 5
                and isinstance(away_lambda, (int, float)) and not isinstance(away_lambda, bool)
                and math.isfinite(away_lambda) and 0 < away_lambda <= 5 and when is not None):
            rho_fit = fit_league_rho(prior, actual.get("leagueId"), actual.get("league"))
            dc = scoreline_probabilities(float(home_lambda), float(away_lambda), rho_fit["rho"])
            # Compare raw model probabilities on both sides; production-calibrated
            # probabilities would otherwise give the challenger a different input scale.
            btts_base = (prediction_markets.get("btts") or {}).get("rawProbability")
            if _valid_probability(btts_base):
                dixon_coles_btts_rows.append((
                    when, dc["btts"], float(btts_base),
                    int(actual["homeGoals"] > 0 and actual["awayGoals"] > 0),
                ))
            straight_base = prediction_markets.get("straight_win") or {}
            dc_side = "HOME" if dc["homeWin"] >= dc["awayWin"] else "AWAY"
            dc_probability = dc["homeWin"] if dc_side == "HOME" else dc["awayWin"]
            # Compare both models on the same selected side. Comparing the
            # challenger-selected side's outcome against the baseline's
            # max(home, away) probability is invalid when their side choices
            # differ: it silently scores the baseline on a different event.
            baseline_side_probability = (
                straight_base.get("homeWinProbability")
                if dc_side == "HOME"
                else straight_base.get("awayWinProbability")
            )
            if _valid_probability(baseline_side_probability):
                dixon_coles_straight_rows.append((
                    when, dc_probability, float(baseline_side_probability),
                    _straight_win_outcome(actual, dc_side),
                ))
        baseline_markets = dict(baseline_prediction.get("markets", {}))
        baseline_markets["team_to_score"] = _best_team_score_entry(baseline_markets)
        variant_markets = {}
        for variant_name, variant_prediction in ablation_predictions.items():
            market_rows = dict(variant_prediction.get("markets", {}))
            market_rows["team_to_score"] = _best_team_score_entry(market_rows)
            variant_markets[variant_name] = market_rows

        btts_comparison = _btts_comparison_row(
            when, prediction_markets,
            variant_markets["poisson_plus_team_btts_form"],
            int(actual["homeGoals"] >= 1 and actual["awayGoals"] >= 1),
        )
        if btts_comparison is not None:
            btts_diagnostic_dated_samples.append(btts_comparison)
        btts_features = extract_btts_features(prediction)
        production_btts = prediction_markets.get("btts")
        if btts_features is not None and isinstance(production_btts, dict):
            btts_probability = production_btts.get("probability")
            if _valid_probability(btts_probability):
                btts_feature_dated_samples.append((
                    when, btts_features, float(btts_probability),
                    int(actual["homeGoals"] > 0 and actual["awayGoals"] > 0),
                ))

        straight_features = extract_straight_features(prediction)
        if straight_features is not None:
            straight_vector, straight_side = straight_features
            straight_probability = (prediction_markets.get("straight_win") or {}).get("probability")
            if _valid_probability(straight_probability):
                straight_win_feature_dated_samples.append((
                    when, straight_vector, float(straight_probability),
                    _straight_win_outcome(actual, straight_side),
                ))

        production_straight = prediction_markets.get("straight_win")
        if isinstance(production_straight, dict):
            bh, ba = production_straight.get("homeWinProbability"), production_straight.get("awayWinProbability")
            if _valid_probability(bh) and _valid_probability(ba):
                for variant_name, markets in variant_markets.items():
                    candidate_straight = markets.get("straight_win")
                    if not isinstance(candidate_straight, dict):
                        continue
                    ch, ca = candidate_straight.get("homeWinProbability"), candidate_straight.get("awayWinProbability")
                    if _valid_probability(ch) and _valid_probability(ca):
                        straight_win_diagnostic_dated_samples[variant_name].append((
                            when, float(bh), float(ba), float(ch), float(ca),
                            int(actual["homeGoals"]), int(actual["awayGoals"]),
                        ))

        for market in MARKET_NAMES:
            entry = prediction_markets.get(market)
            if not entry or entry.get("probability") is None:
                continue
            # Score the same side-selection rule used by the dashboard.
            result = _market_outcome(actual, market, entry, actual_outcomes)
            probability = float(entry["probability"])
            pair = (probability, result)
            samples[market].append(pair)
            dated_samples[market].append((when, probability, result))
            for variant_name, variant_prediction in ablation_predictions.items():
                variant_entry = variant_markets[variant_name].get(market)
                if not variant_entry or variant_entry.get("probability") is None:
                    continue
                variant_probability = float(variant_entry["probability"])
                variant_result = _market_outcome(actual, market, variant_entry, actual_outcomes)
                variant_pair = (variant_probability, variant_result)
                variant_samples[variant_name][market].append(variant_pair)
                variant_dated_samples[variant_name][market].append(
                    (when, variant_probability, variant_result)
                )
                if variant_probability >= float(variant_entry.get("minimum", 0.0)):
                    variant_threshold_samples[variant_name][market].append(variant_pair)
                    variant_dated_threshold_samples[variant_name][market].append(
                        (when, variant_probability, variant_result)
                    )
            baseline_entry = baseline_markets.get(market)
            if baseline_entry and baseline_entry.get("probability") is not None:
                baseline_probability = float(baseline_entry["probability"])
                baseline_result = _market_outcome(actual, market, baseline_entry, actual_outcomes)
                baseline_pair = (baseline_probability, baseline_result)
                baseline_samples[market].append(baseline_pair)
                if baseline_probability >= float(baseline_entry.get("minimum", 0.0)):
                    baseline_threshold_samples[market].append(baseline_pair)
            minimum = float(entry.get("minimum", 0.0))
            if probability >= minimum:
                threshold_samples[market].append(pair)
                dated_threshold_samples[market].append((when, probability, result))
            league_key = (actual.get("leagueId"), actual.get("league") or "Unknown")
            for variant_name, variant_prediction in ablation_predictions.items():
                variant_entry = variant_markets[variant_name].get(market)
                if not variant_entry or variant_entry.get("probability") is None:
                    continue
                variant_probability = float(variant_entry["probability"])
                variant_result = _market_outcome(actual, market, variant_entry, actual_outcomes)
                variant_pair = (variant_probability, variant_result)
                league_variant_samples[league_key][variant_name][market].append(variant_pair)
                league_variant_dated_samples[league_key][variant_name][market].append(
                    (when, variant_probability, variant_result)
                )
                if variant_probability >= float(variant_entry.get("minimum", 0.0)):
                    league_variant_threshold_samples[league_key][variant_name][market].append(
                        variant_pair
                    )
                    league_variant_dated_threshold_samples[league_key][variant_name][market].append(
                        (when, variant_probability, variant_result)
                    )
            league_samples[league_key][market].append(pair)
            league_dated_samples[league_key][market].append((when, probability, result))
            league_metadata[league_key] = {"leagueId": actual.get("leagueId"), "league": actual.get("league") or "Unknown"}
            if probability >= minimum:
                league_threshold_samples[league_key][market].append(pair)
                league_dated_threshold_samples[league_key][market].append((when, probability, result))

    report = {}
    for market in MARKET_NAMES:
        rows = samples[market]
        if not rows:
            report[market] = {"observations": 0, "status": "INSUFFICIENT_SAMPLE", "thresholdPerformance": _summarize_threshold([])}
            continue
        brier = sum((p - y) ** 2 for p, y in rows) / len(rows)
        mean_probability = sum(p for p, _ in rows) / len(rows)
        observed_rate = sum(y for _, y in rows) / len(rows)
        calibration_gap = abs(mean_probability - observed_rate)
        report[market] = {
            "observations": len(rows),
            "brierScore": round(brier, 4),
            "meanPredictedProbability": round(mean_probability, 4),
            "observedSuccessRate": round(observed_rate, 4),
            "absoluteCalibrationGap": round(calibration_gap, 4),
            # Review readiness must reflect the number of selections that
            # actually passed the market threshold, not every evaluated match.
            "status": _summarize_threshold(threshold_samples[market])["status"],
            "predictionSampleStatus": "READY_FOR_MANUAL_REVIEW" if len(rows) >= MIN_OBSERVATIONS_FOR_REVIEW else "INSUFFICIENT_SAMPLE",
            "thresholdPerformance": _summarize_threshold(threshold_samples[market]),
        }

    for market, rows in samples.items():
        bins = []
        bounds = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.000001)
        for low, high in zip(bounds, bounds[1:]):
            bucket = [(p, y) for p, y in rows if low <= p < high]
            if bucket:
                bins.append({
                    "range": f"{low:.1f}-{min(high, 1.0):.1f}",
                    "observations": len(bucket),
                    "meanPredicted": round(sum(p for p, _ in bucket) / len(bucket), 4),
                    "observedRate": round(sum(y for _, y in bucket) / len(bucket), 4),
                })
        report[market]["calibrationBins"] = bins

    # A final chronological 20% of DISTINCT match dates is reported as a
    # recent holdout. Keeping each calendar date intact prevents simultaneous
    # fixtures from leaking across the train/holdout boundary.
    holdout_cutoff = _chronological_cutoff(parse_date(row) for row in ordered)
    holdout_report = {}
    for market in MARKET_NAMES:
        dated = dated_samples[market]
        if holdout_cutoff is None:
            train_rows, holdout_rows = [], []
        else:
            train_rows = [(p, y) for date, p, y in dated if _calendar_date(date) < holdout_cutoff]
            holdout_rows = [(p, y) for date, p, y in dated if _calendar_date(date) >= holdout_cutoff]
        training_rate = (sum(y for _, y in train_rows) / len(train_rows)) if train_rows else None
        diagnostics = _calibration_diagnostics(holdout_rows, reference_rate=training_rate)
        diagnostics["status"] = "READY_FOR_REVIEW" if len(holdout_rows) >= 50 else "INSUFFICIENT_SAMPLE"
        diagnostics["trainingObservations"] = len(train_rows)
        # Fit only on the earlier chronological training segment; assess once
        # on the untouched final 20% holdout.
        dated_training_rows = [
            (date, probability, result) for date, probability, result in dated
            if holdout_cutoff is not None and _calendar_date(date) < holdout_cutoff
        ]
        scaler, calibration_method = _select_platt_scaler(dated_training_rows)
        if market in ("over_1_5", "home_team_to_score", "away_team_to_score"):
            # Team-to-Score challengers use each side own outcome stream.
            diagnostics["calibrationChallenger"] = _compare_calibration_strengths(
                dated_training_rows
            )
            if market == "home_team_to_score":
                diagnostics["modelChallenger"] = _compare_home_scoring_challengers(
                    home_scoring_dated_samples, holdout_cutoff
                )
                diagnostics["featureBasedChallenger"] = evaluate_home_scoring_feature_challenger(
                    home_scoring_feature_dated_samples, holdout_cutoff
                )
            if market in ("home_team_to_score", "away_team_to_score"):
                diagnostics["calibrationChallenger"]["market"] = market
                diagnostics["calibrationChallenger"]["side"] = (
                    "HOME" if market == "home_team_to_score" else "AWAY"
                )
        diagnostics["calibrationMethod"] = (
            {**scaler, "selection": calibration_method}
            if scaler is not None else calibration_method
        )
        selected_holdout_rows = (
            _apply_platt_scaler(holdout_rows, scaler) if scaler is not None else holdout_rows
        )
        diagnostics["calibratedHoldout"] = _calibration_diagnostics(
            selected_holdout_rows, reference_rate=training_rate
        )
        diagnostics["calibrationReview"] = _calibration_review(diagnostics)

        # Apply the same training-only market calibrator before checking the threshold.
        threshold_dated = dated_threshold_samples[market]
        evidence = _calibrated_threshold_evidence(dated, threshold_dated, holdout_cutoff, market, scaler)
        threshold_train, threshold_holdout = evidence["training"], evidence["holdout"]
        threshold_reference = (
            sum(y for _, y in threshold_train) / len(threshold_train) if threshold_train else None
        )
        calibrated_threshold = _calibration_diagnostics(threshold_holdout, reference_rate=threshold_reference)
        threshold_diagnostics = dict(calibrated_threshold or {})
        threshold_diagnostics.update({
            "trainingObservations": len(threshold_train),
            "rawTrainingSelections": evidence["rawTrainingSelections"],
            "rawHoldoutSelections": evidence["rawHoldoutSelections"],
            "threshold": evidence["threshold"],
            "calibrationMethod": {
                "method": "market_calibrator_applied_before_threshold",
                "selection": calibration_method,
                "trainingOofFolds": evidence["trainingCalibrationFolds"],
            },
            "calibrated": calibrated_threshold,
            "calibrationReview": _calibration_review({
                "observations": len(threshold_holdout),
                "trainingObservations": len(threshold_train),
                "calibratedHoldout": calibrated_threshold or {},
            }),
        })
        diagnostics["thresholdSelectionHoldout"] = threshold_diagnostics
        diagnostics["thresholdSensitivity"] = _threshold_sensitivity(evidence["calibratedDatedRows"], holdout_cutoff)
        diagnostics["rawThresholdSensitivity"] = _threshold_sensitivity(dated, holdout_cutoff)
        calibrated_threshold_rows = threshold_train + threshold_holdout
        report[market]["thresholdPerformance"] = _summarize_threshold(calibrated_threshold_rows)
        report[market]["status"] = report[market]["thresholdPerformance"]["status"]
        holdout_report[market] = diagnostics

    league_report = {}
    for league_key, markets in sorted(
        league_samples.items(),
        key=lambda item: (str(item[0][0] or ""), str(item[0][1])),
    ):
        metadata = league_metadata.get(league_key, {"leagueId": league_key[0], "league": league_key[1]})
        league_entry = {
            "leagueId": metadata["leagueId"],
            "league": metadata["league"],
            "markets": {},
            "modelVariantComparison": {},
        }
        for market, rows in markets.items():
            league_entry["modelVariantComparison"][market] = {
                variant_name: {
                    "observations": len(league_variant_samples[league_key][variant_name][market]),
                    "brierScore": round(
                        sum(
                            (p - y) ** 2
                            for p, y in league_variant_samples[league_key][variant_name][market]
                        ) / len(league_variant_samples[league_key][variant_name][market]), 4
                    ) if league_variant_samples[league_key][variant_name][market] else None,
                    "thresholdPerformance": _summarize_threshold(
                        league_variant_threshold_samples[league_key][variant_name][market]
                    ),
                    "chronologicalHoldout": _variant_holdout_summary(
                        league_variant_dated_samples[league_key][variant_name][market],
                        league_variant_dated_threshold_samples[league_key][variant_name][market],
                    ),
                }
                for variant_name in variant_samples
            }
            mean_probability = sum(p for p, _ in rows) / len(rows)
            observed_rate = sum(y for _, y in rows) / len(rows)
            threshold_summary = _summarize_threshold(league_threshold_samples[league_key][market])
            league_entry["markets"][market] = {
                "observations": len(rows),
                "brierScore": round(sum((p - y) ** 2 for p, y in rows) / len(rows), 4),
                "meanPredictedProbability": round(mean_probability, 4),
                "observedSuccessRate": round(observed_rate, 4),
                "absoluteCalibrationGap": round(abs(mean_probability - observed_rate), 4),
                # Review status must use the number of threshold-qualified
                # selections, not the larger pool of all evaluated predictions.
                "status": threshold_summary["status"],
                "thresholdPerformance": threshold_summary,
                "chronologicalHoldout": _league_market_holdout(
                    league_dated_samples[league_key][market],
                    league_dated_threshold_samples[league_key][market],
                    market,
                ),
            }
        league_report[f"{metadata['leagueId'] or 'unknown'}::{metadata['league']}"] = league_entry

    return {
        "modelVersion": MODEL_VERSION,
        "method": f"Chronological walk-forward; each prediction uses only prior {BACKTEST_LOOKBACK_DAYS}-day results",
        "historyFixtures": len(ordered),
        "duplicateFixturesRemoved": duplicate_fixtures_removed,
        "skippedForInsufficientHistory": skipped,
        "minimumObservationsForManualReview": MIN_OBSERVATIONS_FOR_REVIEW,
        "markets": report,
        "bttsDiagnosticChallenger": _btts_diagnostic_challenger(btts_diagnostic_dated_samples),
        "bttsFeatureDiagnosticChallenger": evaluate_market_challenger(
            btts_feature_dated_samples, BTTS_KEYS, threshold=THRESHOLDS["btts"]
        ),
        "bttsEmpiricalBayesDiagnosticChallenger": evaluate_btts_empirical_bayes(
            btts_feature_dated_samples, threshold=THRESHOLDS["btts"]
        ),
        "straightWinFeatureDiagnosticChallenger": evaluate_market_challenger(
            straight_win_feature_dated_samples, STRAIGHT_KEYS,
            threshold=THRESHOLDS["straight_win"],
        ),
        "dixonColesBttsDiagnosticChallenger": evaluate_scoreline_challenger(
            dixon_coles_btts_rows, threshold=THRESHOLDS["btts"]
        ),
        "dixonColesStraightWinDiagnosticChallenger": evaluate_scoreline_challenger(
            dixon_coles_straight_rows, threshold=THRESHOLDS["straight_win"]
        ),
        "straightWinDiagnosticChallengers": _straight_win_diagnostic_challengers(
            straight_win_diagnostic_dated_samples
        ),
        "modelVariantComparison": {
            market: {
                "ablations": {
                    variant_name: {
                        "observations": len(variant_samples[variant_name][market]),
                        "brierScore": round(
                            sum((p - y) ** 2 for p, y in variant_samples[variant_name][market])
                            / len(variant_samples[variant_name][market]), 4
                        ) if variant_samples[variant_name][market] else None,
                        "thresholdPerformance": _summarize_threshold(
                            variant_threshold_samples[variant_name][market]
                        ),
                        "chronologicalHoldout": _variant_holdout_summary(
                            variant_dated_samples[variant_name][market],
                            variant_dated_threshold_samples[variant_name][market],
                        ),
                    }
                    for variant_name in variant_samples
                },
                "baseline": {
                    "observations": len(baseline_samples[market]),
                    "brierScore": round(sum((p - y) ** 2 for p, y in baseline_samples[market]) / len(baseline_samples[market]), 4)
                        if baseline_samples[market] else None,
                    "thresholdPerformance": _summarize_threshold(baseline_threshold_samples[market]),
                },
                "candidate": {
                    "observations": len(samples[market]),
                    "brierScore": report[market].get("brierScore"),
                    "thresholdPerformance": report[market]["thresholdPerformance"],
                },
            }
            for market in MARKET_NAMES
        },
        "recentChronologicalHoldout": {
            "method": "Final 20% of dated history; benchmark event rates come only from the earlier 80%",
            "cutoff": holdout_cutoff.isoformat() if holdout_cutoff else None,
            "markets": holdout_report,
        },
        "leagueBreakdown": league_report,
        "modelValidation": "NOT_APPROVED",
        "note": "This diagnostic report does not validate or enable the model. Review sample size, calibration, league coverage and market-specific performance before any approval.",
    }


def main():
    path = Path("data/history.json")
    if not path.exists():
        raise SystemExit("data/history.json is missing; cannot run historical evaluation.")
    history = json.loads(path.read_text(encoding="utf-8")).get("fixtures", [])
    result = evaluate(history)
    Path("data/backtest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    try:
        from .model_approval import build_approval_report
    except ImportError:
        from model_approval import build_approval_report
    coverage_path = Path("data/league_coverage.json")
    if not coverage_path.exists():
        raise SystemExit(
            "data/league_coverage.json is missing; registered league coverage cannot be verified."
        )
    coverage_audit = json.loads(coverage_path.read_text(encoding="utf-8"))
    approval_report = build_approval_report(result, coverage_audit=coverage_audit)
    Path("data/model_approval.json").write_text(
        json.dumps(approval_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "historyFixtures": result["historyFixtures"],
        "skippedForInsufficientHistory": result["skippedForInsufficientHistory"],
        "modelValidation": result["modelValidation"],
        "marketObservations": {k: v.get("observations", 0) for k, v in result["markets"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
