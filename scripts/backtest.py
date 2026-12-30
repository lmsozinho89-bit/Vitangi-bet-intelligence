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
except ImportError:
    from probability_engine import FINISHED_STATUSES, THRESHOLDS, estimate_fixture, valid_result
    from market_activation import MODEL_VERSION

MARKET_NAMES = (
    "over_1_5", "over_2_5", "under_2_5", "under_3_5",
    "under_4_5", "either_team_to_score", "home_team_to_score", "away_team_to_score",
    "team_to_score", "btts", "btts_no", "home_win", "away_win", "draw",
    "double_chance", "straight_win",
)
MIN_OBSERVATIONS_FOR_REVIEW = 100
BACKTEST_LOOKBACK_DAYS = 365
# Fine-grained low-strength candidates help diagnose markets where full Platt
# adjustment is too aggressive. These remain diagnostic and never change live probabilities.
CALIBRATION_CHALLENGER_STRENGTHS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 1.00)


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
    if market == "double_chance":
        selection = entry.get("selection")
        if selection == "HOME_OR_DRAW":
            return int(match["homeGoals"] >= match["awayGoals"])
        if selection == "AWAY_OR_DRAW":
            return int(match["awayGoals"] >= match["homeGoals"])
        raise ValueError("Double-chance selection must include HOME_OR_DRAW or AWAY_OR_DRAW.")
    return actual_outcomes[market]


def outcomes(match):
    hg, ag = match["homeGoals"], match["awayGoals"]
    return {
        "over_1_5": int(hg + ag >= 2),
        "over_2_5": int(hg + ag >= 3),
        "under_2_5": int(hg + ag <= 2),
        "under_3_5": int(hg + ag <= 3),
        "under_4_5": int(hg + ag <= 4),
        "either_team_to_score": int(hg + ag >= 1),
        "home_team_to_score": int(hg >= 1),
        "away_team_to_score": int(ag >= 1),
        "btts": int(hg >= 1 and ag >= 1),
        "btts_no": int(not (hg >= 1 and ag >= 1)),
        "home_win": int(hg > ag),
        "away_win": int(ag > hg),
        "draw": int(hg == ag),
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
    """Build near-equal-count reliability bins without splitting tied forecasts.

    Splitting identical probabilities across bins can manufacture apparent
    local miscalibration from input ordering. Quantile boundaries therefore
    fall only between distinct probability values; fewer bins are returned
    when the data do not contain enough distinct forecast values.
    """
    if not rows:
        return {"expectedCalibrationError": None, "maximumCalibrationError": None, "bins": []}

    ordered = sorted(
        ((max(1e-9, min(1 - 1e-9, float(p))), int(y)) for p, y in rows),
        key=lambda item: item[0],
    )
    groups = []
    for probability, outcome in ordered:
        if not groups or groups[-1][0] != probability:
            groups.append([probability, [outcome]])
        else:
            groups[-1][1].append(outcome)

    count = len(ordered)
    bucket_count = min(max(1, int(bins)), len(groups))
    details = []
    weighted_gaps = []
    group_start = 0
    consumed = 0

    for index in range(bucket_count):
        remaining_bins = bucket_count - index - 1
        target = count * (index + 1) / bucket_count
        latest_end = len(groups) - remaining_bins
        cumulative = consumed
        best_end = group_start + 1
        best_distance = float("inf")
        for end in range(group_start + 1, latest_end + 1):
            cumulative += len(groups[end - 1][1])
            distance = abs(cumulative - target)
            if distance < best_distance:
                best_distance = distance
                best_end = end
            if cumulative >= target:
                break

        bucket = [
            (probability, outcome)
            for probability, outcomes_in_group in groups[group_start:best_end]
            for outcome in outcomes_in_group
        ]
        consumed += len(bucket)
        group_start = best_end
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
            "observedSuccessRate": None, "observedSuccessRateCI95": None, "absoluteCalibrationGap": None,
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
        "observedSuccessRateCI95": _wilson_interval(sum(outcomes_), count),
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



def _fold_robustness_summary(folds):
    """Quantify temporal fragility without changing candidate eligibility.

    Positive mean gains can conceal a damaging regime. These diagnostics make
    the worst chronological window and fold-to-fold dispersion explicit.
    """
    if not folds:
        return {
            "worstBrierImprovement": None,
            "worstLogLossImprovement": None,
            "brierImprovementRange": None,
            "logLossImprovementRange": None,
            "brierSignConsistency": None,
            "logLossSignConsistency": None,
        }
    brier = [float(fold["brierImprovement"]) for fold in folds]
    log_loss = [float(fold["logLossImprovement"]) for fold in folds]
    return {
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

def _rolling_oof_calibrated_rows(dated_rows, minimum_training=100, minimum_validation=30):
    """Create training-only calibrated probabilities for threshold sample counts."""
    ordered = sorted(dated_rows, key=lambda row: row[0])
    distinct_dates = sorted({_calendar_date(row[0]) for row in ordered})
    if len(distinct_dates) < 5:
        return list(ordered), []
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
        scaler = _fit_platt_scaler(fit_pairs)
        if scaler is not None:
            scaler["strength"] = 1.0  # Predeclared OOF strength; no validation-label tuning.
        method = "FIXED_STRENGTH_TRAINING_ONLY_PLATT" if scaler is not None else "IDENTITY_FIT_UNAVAILABLE"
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
            "calibratorApplied": scaler is not None,
        })
    if not calibrated_rows:
        return list(ordered), fold_reports
    return sorted(calibrated_rows, key=lambda row: row[0]), fold_reports


def _threshold_for_market(market):
    return THRESHOLDS["home_team_to_score"] if market == "team_to_score" else THRESHOLDS[market]


def _calibrated_threshold_evidence(dated_rows, threshold_dated_rows, cutoff, market, scaler):
    """Apply the same training-only market calibrator before its threshold."""
    cutoff = _calendar_date(cutoff) if cutoff is not None else None
    training_dated = [row for row in dated_rows if cutoff is not None and _calendar_date(row[0]) < cutoff]
    holdout_dated = [row for row in dated_rows if cutoff is not None and _calendar_date(row[0]) >= cutoff]
    oof_training, fold_reports = _rolling_oof_calibrated_rows(training_dated)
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
        training_ci = (
            _wilson_interval(sum(result for _, result in training), len(training))
            if training else None
        )
        if holdout:
            holdout_successes = sum(result for _, result in holdout)
            hit_rate = holdout_successes / len(holdout)
            hit_rate_ci = _wilson_interval(holdout_successes, len(holdout))
            brier = sum((probability - result) ** 2 for probability, result in holdout) / len(holdout)
            mean_probability = sum(probability for probability, _ in holdout) / len(holdout)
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
            hit_rate = hit_rate_ci = brier = mean_probability = reference_brier = skill = None
        ready = len(training) >= minimum_training and len(holdout) >= minimum_holdout
        report.append({
            "threshold": threshold,
            "trainingSelections": len(training),
            "trainingHitRate": round(training_rate, 4) if training_rate is not None else None,
            "trainingHitRateCI95": training_ci,
            "holdoutSelections": len(holdout),
            "holdoutHitRate": round(hit_rate, 4) if hit_rate is not None else None,
            "holdoutHitRateCI95": hit_rate_ci,
            "holdoutHitRateLowerBound95": hit_rate_ci[0] if hit_rate_ci else None,
            "holdoutMeanPredictedProbability": round(mean_probability, 4) if mean_probability is not None else None,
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


def _competition_type_calibration_report(dated_samples, holdout_cutoff):
    """Fit and report separate chronological calibrators for each competition type."""
    report = {}
    cutoff_date = _calendar_date(holdout_cutoff) if holdout_cutoff is not None else None
    for competition_type, markets in sorted(dated_samples.items()):
        # Unknown/legacy records are not a safe calibration pool.
        if not competition_type or competition_type in {"unknown", "none", "null"}:
            continue
        type_markets = {}
        for market in MARKET_NAMES:
            dated = markets.get(market, [])
            training = [
                (date, probability, outcome) for date, probability, outcome in dated
                if cutoff_date is not None and _calendar_date(date) < cutoff_date
            ]
            holdout = [
                (probability, outcome) for date, probability, outcome in dated
                if cutoff_date is not None and _calendar_date(date) >= cutoff_date
            ]
            training_rate = (
                sum(outcome for _, _, outcome in training) / len(training)
                if training else None
            )
            scaler, selection = _select_platt_scaler(training)
            calibrated = _apply_platt_scaler(holdout, scaler) if scaler is not None else holdout
            diagnostics = _calibration_diagnostics(calibrated, reference_rate=training_rate)
            diagnostics.update({
                "trainingObservations": len(training),
                "calibrationMethod": (
                    {**scaler, "selection": selection}
                    if scaler is not None else selection
                ),
                "calibrationReview": _calibration_review({
                    "observations": len(holdout),
                    "trainingObservations": len(training),
                    "calibratedHoldout": diagnostics,
                }),
            })
            type_markets[market] = diagnostics
        report[competition_type] = {"markets": type_markets}
    return report

def evaluate(history):
    # Keep a transparent account of records excluded before walk-forward
    # evaluation. Undated finished results are never used as model evidence.
    history = history if isinstance(history, list) else []
    valid_finished = [row for row in history if valid_result(row)]
    undated_finished = [
        row for row in valid_finished if parse_date(row) is None
    ]
    malformed_kickoff = [
        row for row in valid_finished
        if row.get("date") not in (None, "") and parse_date(row) is None
    ]
    eligible = [row for row in valid_finished if parse_date(row) is not None]
    ordered, duplicate_fixtures_removed = _deduplicate_history(
        sorted(eligible, key=parse_date)
    )
    input_audit = {
        "receivedRecords": len(history),
        "validFinishedRecords": len(valid_finished),
        "eligibleDatedFinishedRecords": len(eligible),
        "undatedFinishedRecordsExcluded": len(undated_finished),
        "malformedKickoffRecordsExcluded": len(malformed_kickoff),
        "duplicateFixturesRemoved": duplicate_fixtures_removed,
        "missingLeagueIdentityRecords": sum(
            1 for row in eligible if row.get("leagueId") is None and not row.get("league")
        ),
        "unknownCompetitionTypeRecords": sum(
            1 for row in eligible
            if str(row.get("type") or "").strip().lower()
            in {"", "unknown", "none", "null"}
        ),
        "missingKickoffPredictionCount": 0,
        "undatedHistoryUsedForPredictionCount": 0,
        "chronologyEnforcement": {
            "missingKickoffTargetPolicy": "FAIL_CLOSED_NO_MARKETS",
            "undatedHistoryPolicy": "EXCLUDED",
            "futureOrSameKickoffHistoryPolicy": "EXCLUDED",
            "competitionTypePolicy": "EXACT_MATCH_REQUIRED",
            "targetLeagueBaselinePolicy": "NO_GLOBAL_FALLBACK",
        },
        "status": "AUDITED",
    }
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
        "poisson_dixon_coles_correlation": defaultdict(list),
        # Predeclared Elo-strength challengers; production remains at 0.35.
        "poisson_elo_blend_50": defaultdict(list),
        "poisson_elo_blend_65": defaultdict(list),
        "poisson_elo_blend_75": defaultdict(list),
        "poisson_elo_blend_80": defaultdict(list),
        "poisson_elo_blend_90": defaultdict(list),
        "poisson_elo_blend_95": defaultdict(list),
        "poisson_btts_form_weight_0_5": defaultdict(list),
        "poisson_btts_form_weight_1": defaultdict(list),
        "poisson_btts_form_weight_2": defaultdict(list),
        "poisson_btts_form_weight_8": defaultdict(list),
        "poisson_dixon_coles_btts_form_weight_2": defaultdict(list),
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
            "country": fixture.get("country") or "Unknown",
            "competitionType": fixture.get("type") or "unknown",
        }
        league_samples[league_key]
    dated_samples = defaultdict(list)
    dated_threshold_samples = defaultdict(list)
    competition_type_dated_samples = defaultdict(lambda: defaultdict(list))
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
            "poisson_dixon_coles_correlation": estimate_fixture(actual, prior, use_dixon_coles=True),
            "poisson_elo_blend_50": estimate_fixture(actual, prior, elo_blend_weight=0.50),
            "poisson_elo_blend_65": estimate_fixture(actual, prior, elo_blend_weight=0.65),
            "poisson_elo_blend_75": estimate_fixture(actual, prior, elo_blend_weight=0.75),
            "poisson_elo_blend_80": estimate_fixture(actual, prior, elo_blend_weight=0.80),
            "poisson_elo_blend_90": estimate_fixture(actual, prior, elo_blend_weight=0.90),
            "poisson_elo_blend_95": estimate_fixture(actual, prior, elo_blend_weight=0.95),
            "poisson_btts_form_weight_0_5": estimate_fixture(actual, prior, use_btts_team_form=True, btts_team_form_weight=0.5),
            "poisson_btts_form_weight_1": estimate_fixture(actual, prior, use_btts_team_form=True, btts_team_form_weight=1.0),
            "poisson_btts_form_weight_2": estimate_fixture(actual, prior, use_btts_team_form=True, btts_team_form_weight=2.0),
            "poisson_btts_form_weight_8": estimate_fixture(actual, prior, use_btts_team_form=True, btts_team_form_weight=8.0),
            "poisson_dixon_coles_btts_form_weight_2": estimate_fixture(actual, prior, use_dixon_coles=True, use_btts_team_form=True, btts_team_form_weight=2.0),
        }
        # The production candidate owns the primary backtest denominator.
        # A failed baseline or experimental ablation must not erase a valid
        # candidate prediction; score each comparator only when it is available.
        if prediction.get("status") != "ESTIMATED":
            skipped += 1
            continue
        actual_outcomes = outcomes(actual)
        prediction_markets = dict(prediction.get("markets", {}))
        prediction_markets["team_to_score"] = _best_team_score_entry(prediction_markets)
        baseline_markets = dict(baseline_prediction.get("markets", {}))
        baseline_markets["team_to_score"] = _best_team_score_entry(baseline_markets)
        variant_markets = {}
        for variant_name, variant_prediction in ablation_predictions.items():
            if variant_prediction.get("status") != "ESTIMATED":
                continue
            market_rows = dict(variant_prediction.get("markets", {}))
            market_rows["team_to_score"] = _best_team_score_entry(market_rows)
            variant_markets[variant_name] = market_rows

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
            competition_type = str(actual.get("type") or "unknown").strip().lower()
            competition_type_dated_samples[competition_type][market].append(
                (when, probability, result)
            )
            for variant_name, variant_prediction in ablation_predictions.items():
                if variant_prediction.get("status") != "ESTIMATED":
                    continue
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
                if variant_prediction.get("status") != "ESTIMATED":
                    continue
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
            league_metadata[league_key] = {
                "leagueId": actual.get("leagueId"),
                "league": actual.get("league") or "Unknown",
                "country": actual.get("country") or "Unknown",
                "competitionType": actual.get("type") or "unknown",
            }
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
    cutoff_date = _calendar_date(holdout_cutoff) if holdout_cutoff is not None else None
    holdout_report = {}
    for market in MARKET_NAMES:
        dated = dated_samples[market]
        if holdout_cutoff is None:
            train_rows, holdout_rows = [], []
        else:
            train_rows = [(p, y) for date, p, y in dated if _calendar_date(date) < cutoff_date]
            holdout_rows = [(p, y) for date, p, y in dated if _calendar_date(date) >= cutoff_date]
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
            "country": metadata.get("country", "Unknown"),
            "competitionType": metadata.get("competitionType", "unknown"),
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
        "inputAudit": input_audit,
        "coreTwelveMarketThresholds": {
            market: THRESHOLDS[market]
            for market in (
                "over_1_5", "over_2_5", "under_2_5", "under_3_5",
                "btts", "btts_no", "home_team_to_score", "away_team_to_score",
                "home_win", "away_win", "draw", "double_chance",
            )
        },
        "method": f"Chronological walk-forward; each prediction uses only prior {BACKTEST_LOOKBACK_DAYS}-day results",
        "historyFixtures": len(ordered),
        "duplicateFixturesRemoved": duplicate_fixtures_removed,
        "skippedForInsufficientHistory": skipped,
        "minimumObservationsForManualReview": MIN_OBSERVATIONS_FOR_REVIEW,
        "markets": report,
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
            "competitionTypes": _competition_type_calibration_report(
                competition_type_dated_samples, holdout_cutoff
            ),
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
    approval_report = build_approval_report(result)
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
