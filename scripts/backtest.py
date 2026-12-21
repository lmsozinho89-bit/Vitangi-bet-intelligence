#!/usr/bin/env python3
"""Walk-forward historical evaluation for VBI's experimental probability engine.

Each historical fixture is predicted using only earlier results. This report is
diagnostic: it never switches MODEL_VALIDATED on or approves betting selections.
"""
import json
import math
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

try:
    from .probability_engine import FINISHED_STATUSES, THRESHOLDS, estimate_fixture, valid_result
    from .market_activation import MODEL_VERSION
    from .home_scoring_ml import extract_home_scoring_features, extract_away_scoring_features, evaluate_home_scoring_feature_challenger, AWAY_MODEL_ID, AWAY_FEATURE_KEYS, new_team_score_evidence_coverage, record_team_score_evidence_coverage
    from .isotonic_calibration import compare_isotonic_calibration
except ImportError:
    from probability_engine import FINISHED_STATUSES, THRESHOLDS, estimate_fixture, valid_result
    from market_activation import MODEL_VERSION
    from home_scoring_ml import extract_home_scoring_features, extract_away_scoring_features, evaluate_home_scoring_feature_challenger, AWAY_MODEL_ID, AWAY_FEATURE_KEYS, new_team_score_evidence_coverage, record_team_score_evidence_coverage
    from isotonic_calibration import compare_isotonic_calibration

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




def _fit_beta_calibrator(rows, minimum_observations=100, ridge=0.05, iterations=1600):
    """Fit identity-centred beta calibration on training predictions only."""
    if (not isinstance(rows, (list, tuple))
            or not isinstance(minimum_observations, int) or isinstance(minimum_observations, bool)
            or minimum_observations < 1
            or not isinstance(iterations, int) or isinstance(iterations, bool)
            or iterations < 1
            or len(rows) < minimum_observations):
        return None
    if (not isinstance(ridge, (int, float)) or isinstance(ridge, bool)
            or not math.isfinite(ridge) or ridge <= 0):
        return None
    xs = []
    ys = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            return None
        probability, outcome = row
        if (not isinstance(probability, (int, float)) or isinstance(probability, bool)
                or not math.isfinite(probability) or not 0 <= probability <= 1
                or not isinstance(outcome, int) or isinstance(outcome, bool)
                or outcome not in (0, 1)):
            return None
        p = max(1e-6, min(1 - 1e-6, float(probability)))
        xs.append((math.log(p), -math.log1p(-p)))
        ys.append(int(outcome))
    # Identity is a=1, b=1, intercept=0. Ridge shrinks toward identity.
    a, b, intercept = 1.0, 1.0, 0.0
    for _ in range(iterations):
        gradients = [0.0, 0.0, 0.0]
        for (x1, x2), y in zip(xs, ys):
            z = max(-35.0, min(35.0, a * x1 + b * x2 + intercept))
            probability = 1.0 / (1.0 + math.exp(-z))
            error = probability - y
            gradients[0] += error * x1
            gradients[1] += error * x2
            gradients[2] += error
        gradients[0] = gradients[0] / len(rows) + ridge * (a - 1.0)
        gradients[1] = gradients[1] / len(rows) + ridge * (b - 1.0)
        gradients[2] = gradients[2] / len(rows) + ridge * intercept
        rate = 0.03
        a = max(0.0, min(10.0, a - rate * gradients[0]))
        b = max(0.0, min(10.0, b - rate * gradients[1]))
        intercept = max(-5.0, min(5.0, intercept - rate * gradients[2]))
    if not all(math.isfinite(value) for value in (a, b, intercept)):
        return None
    return {"a": a, "b": b, "intercept": intercept, "ridge": ridge}


def _apply_beta_calibrator(rows, calibrator):
    """Apply beta calibration without refitting or using evaluation outcomes."""
    if not isinstance(rows, (list, tuple)) or not isinstance(calibrator, dict):
        return []
    parameters = (calibrator.get("a"), calibrator.get("b"), calibrator.get("intercept"))
    if (not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) for value in parameters)
            or not 0 <= parameters[0] <= 10
            or not 0 <= parameters[1] <= 10
            or not -5 <= parameters[2] <= 5):
        return []
    result = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            return []
        probability, outcome = row
        if (not isinstance(probability, (int, float)) or isinstance(probability, bool)
                or not math.isfinite(probability) or not 0 <= probability <= 1
                or not isinstance(outcome, int) or isinstance(outcome, bool)
                or outcome not in (0, 1)):
            return []
        p = max(1e-6, min(1 - 1e-6, float(probability)))
        z = parameters[0] * math.log(p) - parameters[1] * math.log1p(-p) + parameters[2]
        z = max(-35.0, min(35.0, z))
        result.append((1.0 / (1.0 + math.exp(-z)), outcome))
    return result


def _beta_threshold_calibration_passes(metrics):
    """Use the canonical equal-frequency calibration metric names."""
    if not isinstance(metrics, dict):
        return False
    ece = metrics.get("equalFrequencyExpectedCalibrationError")
    maximum_gap = metrics.get("equalFrequencyMaximumCalibrationError")
    brier_skill = metrics.get("brierSkillScore")
    return (
        isinstance(brier_skill, (int, float)) and not isinstance(brier_skill, bool)
        and math.isfinite(brier_skill) and brier_skill > 0
        and isinstance(ece, (int, float)) and not isinstance(ece, bool)
        and math.isfinite(ece) and ece <= 0.05
        and isinstance(maximum_gap, (int, float)) and not isinstance(maximum_gap, bool)
        and math.isfinite(maximum_gap) and maximum_gap <= 0.10
    )


def _compare_beta_calibration(dated_training_rows, threshold=0.70,
                              minimum_training=100, minimum_validation=30,
                              minimum_threshold_observations=30,
                              outer_holdout_rows=None):
    """Diagnostic beta-calibration challenger with chronological inner folds only."""
    invalid_training = (
        not isinstance(dated_training_rows, (list, tuple))
        or any(
            not isinstance(row, (list, tuple)) or len(row) != 3
            or not isinstance(row[0], (date, datetime))
            or not isinstance(row[1], (int, float)) or isinstance(row[1], bool)
            or not math.isfinite(row[1]) or not 0 <= row[1] <= 1
            or not isinstance(row[2], int) or isinstance(row[2], bool)
            or row[2] not in (0, 1)
            for row in (dated_training_rows if isinstance(dated_training_rows, (list, tuple)) else [])
        )
    )
    valid_threshold = (
        isinstance(threshold, (int, float)) and not isinstance(threshold, bool)
        and math.isfinite(threshold) and 0 <= threshold <= 1
    )
    valid_minima = all(
        isinstance(value, int) and not isinstance(value, bool) and value >= 1
        for value in (minimum_training, minimum_validation, minimum_threshold_observations)
    )
    if invalid_training or not valid_threshold or not valid_minima:
        return {
            "model": "beta_calibration_identity_centred_v1",
            "status": "INVALID_INPUT_DATA",
            "threshold": threshold if valid_threshold else None,
            "foldCount": 0, "qualifiedThresholdFoldCount": 0,
            "positiveBrierFolds": 0, "positiveLogLossFolds": 0,
            "thresholdCalibrationPassingFolds": 0, "folds": [],
            "outerHoldout": {"status": "NOT_EVALUATED_INVALID_INPUT"},
            "outerHoldoutUsedForSelection": False,
            "diagnosticOnly": True, "activationAllowed": False,
        }
    ordered = sorted(dated_training_rows, key=lambda row: row[0])
    dates = sorted({_calendar_date(row[0]) for row in ordered})
    fold_specs = ((0.50, 0.70), (0.70, 0.85), (0.85, 1.00))
    folds = []
    for fit_fraction, end_fraction in fold_specs:
        if len(dates) < 8:
            break
        start = max(1, min(len(dates) - 1, int(len(dates) * fit_fraction)))
        end = min(len(dates), max(start + 1, int(len(dates) * end_fraction)))
        fit_rows = [(p, y) for day, p, y in ordered if _calendar_date(day) < dates[start]]
        validation = [(p, y) for day, p, y in ordered
                      if dates[start] <= _calendar_date(day) < (dates[end] if end < len(dates) else dates[-1] + timedelta(days=1))]
        if len(fit_rows) < minimum_training or len(validation) < minimum_validation:
            continue
        calibrator = _fit_beta_calibrator(fit_rows, minimum_observations=minimum_training)
        if calibrator is None:
            continue
        candidate = _apply_beta_calibrator(validation, calibrator)
        candidate_full = _calibration_diagnostics(candidate)
        baseline_full = _calibration_diagnostics(validation)
        candidate_picks = [row for row in candidate if row[0] >= threshold]
        baseline_picks = [row for row in validation if row[0] >= threshold]
        training_rate = sum(y for _, y in fit_rows) / len(fit_rows)
        candidate_threshold = _calibration_diagnostics(candidate_picks, reference_rate=training_rate)
        baseline_threshold = _calibration_diagnostics(baseline_picks, reference_rate=training_rate)
        paired_rows = [
            (candidate[index][0], validation[index][0], validation[index][1])
            for index in range(len(validation))
            if candidate[index][0] >= threshold or validation[index][0] >= threshold
        ]
        paired_candidate = _calibration_diagnostics(
            [(candidate_p, outcome) for candidate_p, _, outcome in paired_rows],
            reference_rate=training_rate,
        )
        paired_baseline = _calibration_diagnostics(
            [(baseline_p, outcome) for _, baseline_p, outcome in paired_rows],
            reference_rate=training_rate,
        )
        folds.append({
            "trainingObservations": len(fit_rows),
            "validationObservations": len(validation),
            "candidate": candidate_full,
            "baseline": baseline_full,
            "candidateThreshold": candidate_threshold,
            "baselineThreshold": baseline_threshold,
            "pairedThresholdComparison": {
                "observations": len(paired_rows),
                "candidate": paired_candidate,
                "baseline": paired_baseline,
                "brierImprovement": (
                    round(paired_baseline["brierScore"] - paired_candidate["brierScore"], 6)
                    if paired_rows else None
                ),
                "logLossImprovement": (
                    round(paired_baseline["logLoss"] - paired_candidate["logLoss"], 6)
                    if paired_rows else None
                ),
            },
            "calibrator": calibrator,
        })
    qualified = [fold for fold in folds
                 if fold["candidateThreshold"]["observations"] >= minimum_threshold_observations]
    positive_brier = sum(
        fold["pairedThresholdComparison"]["brierImprovement"] is not None
        and fold["pairedThresholdComparison"]["brierImprovement"] > 0
        for fold in qualified
    )
    positive_log_loss = sum(
        fold["pairedThresholdComparison"]["logLossImprovement"] is not None
        and fold["pairedThresholdComparison"]["logLossImprovement"] > 0
        for fold in qualified
    )
    threshold_calibrated = sum(
        _beta_threshold_calibration_passes(fold["candidateThreshold"])
        for fold in qualified
    )
    eligible = (
        len(folds) >= 2 and len(qualified) >= 2
        and positive_brier >= 2 and positive_log_loss >= 2
        and threshold_calibrated >= 2
    )
    outer_report = {"status": "NOT_EVALUATED_INNER_GATES_FAILED"}
    valid_outer = (
        isinstance(outer_holdout_rows, list)
        and all(
            isinstance(row, (list, tuple)) and len(row) == 2
            and isinstance(row[0], (int, float)) and not isinstance(row[0], bool)
            and math.isfinite(row[0]) and 0 <= row[0] <= 1
            and isinstance(row[1], int) and not isinstance(row[1], bool)
            and row[1] in (0, 1)
            for row in outer_holdout_rows
        )
    )
    if eligible and valid_outer:
        final_training = [(p, y) for _, p, y in ordered]
        final_calibrator = _fit_beta_calibrator(
            final_training, minimum_observations=minimum_training
        )
        if final_calibrator is not None:
            raw_outer = list(outer_holdout_rows)
            calibrated_outer = _apply_beta_calibrator(raw_outer, final_calibrator)
            training_rate = (
                sum(y for _, y in final_training) / len(final_training)
                if final_training else None
            )
            raw_picks = [row for row in raw_outer if row[0] >= threshold]
            calibrated_picks = [row for row in calibrated_outer if row[0] >= threshold]
            paired = [
                (calibrated_outer[index][0], raw_outer[index][0], raw_outer[index][1])
                for index in range(len(raw_outer))
                if calibrated_outer[index][0] >= threshold or raw_outer[index][0] >= threshold
            ]
            paired_candidate = _calibration_diagnostics(
                [(p, y) for p, _, y in paired], reference_rate=training_rate
            )
            paired_baseline = _calibration_diagnostics(
                [(p, y) for _, p, y in paired], reference_rate=training_rate
            )
            outer_report = {
                "status": "OUTER_HOLDOUT_EVALUATED",
                "observations": len(raw_outer),
                "trainingObservations": len(final_training),
                "candidate": _calibration_diagnostics(calibrated_outer, reference_rate=training_rate),
                "baseline": _calibration_diagnostics(raw_outer, reference_rate=training_rate),
                "candidateThreshold": _calibration_diagnostics(
                    calibrated_picks, reference_rate=training_rate
                ),
                "baselineThreshold": _calibration_diagnostics(
                    raw_picks, reference_rate=training_rate
                ),
                "pairedThresholdComparison": {
                    "observations": len(paired),
                    "candidate": paired_candidate,
                    "baseline": paired_baseline,
                    "brierImprovement": (
                        round(paired_baseline["brierScore"] - paired_candidate["brierScore"], 6)
                        if paired else None
                    ),
                    "logLossImprovement": (
                        round(paired_baseline["logLoss"] - paired_candidate["logLoss"], 6)
                        if paired else None
                    ),
                },
                "candidateThresholdSelections": len(calibrated_picks),
                "baselineThresholdSelections": len(raw_picks),
                "calibrator": final_calibrator,
            }
    return {
        "model": "beta_calibration_identity_centred_v1",
        "status": "CANDIDATE_SELECTED_INNER_FOLDS" if eligible else "NO_ROBUST_BETA_CALIBRATION_CANDIDATE",
        "threshold": threshold,
        "foldCount": len(folds),
        "qualifiedThresholdFoldCount": len(qualified),
        "positiveBrierFolds": positive_brier,
        "positiveLogLossFolds": positive_log_loss,
        "thresholdCalibrationPassingFolds": threshold_calibrated,
        "folds": folds,
        "outerHoldout": outer_report,
        "outerHoldoutUsedForSelection": False,
        "diagnosticOnly": True,
        "activationAllowed": False,
    }



def _compare_threshold_conditioned_beta_calibration(
        dated_training_rows, threshold=0.70, minimum_training=100,
        minimum_validation=30, minimum_threshold_observations=30,
        outer_holdout_rows=None):
    """Evaluate beta calibration fitted only on prior threshold-qualified rows.

    The raw threshold cohort is held fixed in every fold and on the outer
    holdout. This isolates conditional probability reliability from changes
    in selection membership. It is diagnostic-only and never changes picks.
    """
    ordered = sorted(dated_training_rows, key=lambda row: row[0])
    dates = sorted({_calendar_date(row[0]) for row in ordered})
    folds = []
    for fit_fraction, end_fraction in ((0.50, 0.70), (0.70, 0.85), (0.85, 1.00)):
        if len(dates) < 8:
            break
        start = max(1, min(len(dates) - 1, int(len(dates) * fit_fraction)))
        end = min(len(dates), max(start + 1, int(len(dates) * end_fraction)))
        fit_all = [(p, y) for day, p, y in ordered if _calendar_date(day) < dates[start]]
        valid_all = [
            (p, y) for day, p, y in ordered
            if dates[start] <= _calendar_date(day) <
            (dates[end] if end < len(dates) else dates[-1] + timedelta(days=1))
        ]
        fit_band = [row for row in fit_all if row[0] >= threshold]
        valid_band = [row for row in valid_all if row[0] >= threshold]
        if len(fit_band) < minimum_training or len(valid_band) < minimum_validation:
            continue
        calibrator = _fit_beta_calibrator(
            fit_band, minimum_observations=minimum_training
        )
        if calibrator is None:
            continue
        candidate = _apply_beta_calibrator(valid_band, calibrator)
        training_rate = sum(y for _, y in fit_band) / len(fit_band)
        candidate_metrics = _calibration_diagnostics(
            candidate, reference_rate=training_rate
        )
        baseline_metrics = _calibration_diagnostics(
            valid_band, reference_rate=training_rate
        )
        folds.append({
            "trainingSelections": len(fit_band),
            "validationSelections": len(valid_band),
            "candidate": candidate_metrics,
            "baseline": baseline_metrics,
            "brierImprovement": round(
                baseline_metrics["brierScore"] - candidate_metrics["brierScore"], 6
            ),
            "logLossImprovement": round(
                baseline_metrics["logLoss"] - candidate_metrics["logLoss"], 6
            ),
            "calibrationPass": _beta_threshold_calibration_passes(candidate_metrics),
            "calibrator": calibrator,
        })
    qualified = [
        fold for fold in folds
        if fold["validationSelections"] >= minimum_threshold_observations
    ]
    positive_brier = sum(fold["brierImprovement"] > 0 for fold in qualified)
    positive_log_loss = sum(fold["logLossImprovement"] > 0 for fold in qualified)
    calibration_passes = sum(fold["calibrationPass"] for fold in qualified)
    eligible = (
        len(qualified) >= 2 and positive_brier >= 2
        and positive_log_loss >= 2 and calibration_passes >= 2
    )
    outer = {"status": "NOT_EVALUATED_INNER_GATES_FAILED"}
    if eligible and isinstance(outer_holdout_rows, list):
        final_training_band = [
            (p, y) for _, p, y in ordered if p >= threshold
        ]
        final_outer_band = [
            row for row in outer_holdout_rows if row[0] >= threshold
        ]
        calibrator = _fit_beta_calibrator(
            final_training_band, minimum_observations=minimum_training
        )
        if calibrator is not None and len(final_outer_band) >= minimum_validation:
            calibrated = _apply_beta_calibrator(final_outer_band, calibrator)
            training_rate = (
                sum(y for _, y in final_training_band) / len(final_training_band)
            )
            outer = {
                "status": "OUTER_HOLDOUT_EVALUATED",
                "selectionCohort": "UNCHANGED_RAW_PROBABILITY_AT_OR_ABOVE_THRESHOLD",
                "trainingSelections": len(final_training_band),
                "holdoutSelections": len(final_outer_band),
                "candidate": _calibration_diagnostics(
                    calibrated, reference_rate=training_rate
                ),
                "baseline": _calibration_diagnostics(
                    final_outer_band, reference_rate=training_rate
                ),
                "brierImprovement": round(
                    _calibration_diagnostics(final_outer_band, reference_rate=training_rate)["brierScore"]
                    - _calibration_diagnostics(calibrated, reference_rate=training_rate)["brierScore"], 6
                ),
                "logLossImprovement": round(
                    _calibration_diagnostics(final_outer_band, reference_rate=training_rate)["logLoss"]
                    - _calibration_diagnostics(calibrated, reference_rate=training_rate)["logLoss"], 6
                ),
                "calibrator": calibrator,
            }
    return {
        "model": "threshold_conditioned_beta_v1",
        "status": "CANDIDATE_SELECTED_INNER_FOLDS" if eligible else "NO_ROBUST_THRESHOLD_CONDITIONED_CANDIDATE",
        "threshold": threshold,
        "foldCount": len(folds),
        "qualifiedThresholdFoldCount": len(qualified),
        "positiveBrierFolds": positive_brier,
        "positiveLogLossFolds": positive_log_loss,
        "thresholdCalibrationPassingFolds": calibration_passes,
        "folds": folds,
        "outerHoldout": outer,
        "outerHoldoutUsedForSelection": False,
        "selectionCohortChanged": False,
        "diagnosticOnly": True,
        "activationAllowed": False,
    }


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




def _home_scoring_candidate_probabilities(prediction, side="HOME"):
    """Build Home-to-Score challengers only from exact engine-emitted evidence.

    Rounded dashboard/sample fields are deliberately not accepted: if exact
    counts or raw probabilities are absent, the row is excluded fail-closed.
    """
    if not isinstance(prediction, dict):
        return {}
    model = prediction.get("teamScoringModel")
    if not isinstance(model, dict):
        return {}
    if side not in ("HOME", "AWAY"):
        return {}
    evidence = model.get("homeScoringEvidence" if side == "HOME" else "awayScoringEvidence")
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
                                      minimum_log_loss_improvement=0.0001,
                                      threshold=None):
    """Compare fixed Home-to-Score blends without touching the outer holdout.

    Candidate settings are predeclared. Selection uses only three non-overlapping
    rolling-origin windows inside the outer training segment. The final holdout
    is opened once, and only for the single inner-selected candidate.
    """
    threshold = THRESHOLDS["home_team_to_score"] if threshold is None else threshold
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



OVER15_MODEL_CHALLENGERS = (
    "league_rate_blend_10",
    "league_rate_blend_15",
    "league_rate_blend_20",
    "league_rate_blend_25",
    "league_rate_blend_30",
    "league_rate_blend_35",
    "team_form_blend_20",
    "hierarchical_team_form_blend_25",
)


def _over15_candidate_probabilities(prediction):
    """Create prior-only empirical challengers for Over 1.5 without changing production."""
    if not isinstance(prediction, dict) or prediction.get("status") != "ESTIMATED":
        return {}
    markets = prediction.get("markets") or {}
    entry = markets.get("over_1_5") or {}
    baseline = entry.get("rawProbability")
    if not _valid_probability(baseline):
        return {}
    form = prediction.get("form") or {}
    home = form.get("home") or {}
    away = form.get("away") or {}
    league = prediction.get("leagueBaseline") or {}
    if not all(isinstance(value, dict) for value in (home, away, league)):
        return {}
    league_rate = league.get("over15Rate")
    if not _valid_probability(league_rate):
        return {}
    def valid_profile(profile):
        count, rate = profile.get("matches"), profile.get("over15Rate")
        return (
            isinstance(count, int) and not isinstance(count, bool) and count > 0
            and _valid_probability(rate)
        )
    if not valid_profile(home) or not valid_profile(away):
        return {}
    prior_strength = 8.0
    home_rate = (home["matches"] * home["over15Rate"] + prior_strength * league_rate) / (home["matches"] + prior_strength)
    away_rate = (away["matches"] * away["over15Rate"] + prior_strength * league_rate) / (away["matches"] + prior_strength)
    team_rate = (home_rate + away_rate) / 2.0
    candidates = {
        f"league_rate_blend_{weight}": (1.0 - weight / 100.0) * baseline
        + (weight / 100.0) * league_rate
        for weight in (10, 15, 20, 25, 30, 35)
    }
    candidates.update({
        "team_form_blend_20": 0.80 * baseline + 0.20 * (
            home["over15Rate"] + away["over15Rate"]
        ) / 2.0,
        "hierarchical_team_form_blend_25": 0.75 * baseline + 0.25 * team_rate,
    })
    return {
        key: min(1.0, max(0.0, value))
        for key, value in candidates.items()
        if math.isfinite(value) and 0.0 <= value <= 1.0
    }


def _evaluate_over15_model_challengers(dated_rows, outer_cutoff, threshold=0.80,
                                        minimum_validation=30):
    """Select a diagnostic Over-1.5 blend on inner chronological folds; test once outside."""
    ordered = sorted(dated_rows, key=lambda row: row[0])
    training = [row for row in ordered if outer_cutoff is not None and _calendar_date(row[0]) < outer_cutoff]
    holdout = [row for row in ordered if outer_cutoff is not None and _calendar_date(row[0]) >= outer_cutoff]
    dates = sorted({_calendar_date(row[0]) for row in training})
    fold_specs = ((0.50, 0.70), (0.70, 0.85), (0.85, 1.00))
    folds = []
    for fit_fraction, end_fraction in fold_specs:
        if len(dates) < 8:
            break
        start = max(1, min(len(dates) - 1, int(len(dates) * fit_fraction)))
        end = min(len(dates), max(start + 1, int(len(dates) * end_fraction)))
        start_day = dates[start]
        end_day = dates[end] if end < len(dates) else None
        validation = [
            row for row in training
            if _calendar_date(row[0]) >= start_day
            and (end_day is None or _calendar_date(row[0]) < end_day)
        ]
        if len(validation) < minimum_validation:
            continue
        baseline = [(row[1]["baseline"], row[2]) for row in validation]
        candidate_results = {}
        for candidate_id in OVER15_MODEL_CHALLENGERS:
            pairs = [(row[1][candidate_id], row[2]) for row in validation if candidate_id in row[1]]
            if len(pairs) != len(validation):
                continue
            brier = sum((p-y)**2 for p,y in pairs) / len(pairs)
            base_brier = sum((p-y)**2 for p,y in baseline) / len(baseline)
            loss = _binary_log_loss(pairs)
            base_loss = _binary_log_loss(baseline)
            picks = [(p,y) for p,y in pairs if p >= threshold]
            paired = [
                (base_p, candidate_p, outcome)
                for (base_p, outcome), (candidate_p, _) in zip(baseline, pairs)
                if base_p >= threshold or candidate_p >= threshold
            ]
            paired_base_brier = (
                sum((base_p-outcome)**2 for base_p,_,outcome in paired) / len(paired)
                if paired else None
            )
            paired_candidate_brier = (
                sum((candidate_p-outcome)**2 for _,candidate_p,outcome in paired) / len(paired)
                if paired else None
            )
            candidate_results[candidate_id] = {
                "observations": len(pairs),
                "brierScore": round(brier, 6),
                "logLoss": round(loss, 6),
                "brierImprovement": round(base_brier-brier, 6),
                "logLossImprovement": round(base_loss-loss, 6),
                "thresholdSelections": len(picks),
                "thresholdBrierScore": round(sum((p-y)**2 for p,y in picks)/len(picks), 6) if picks else None,
                "thresholdHitRate": round(sum(y for _,y in picks)/len(picks), 6) if picks else None,
                "pairedThresholdObservations": len(paired),
                "pairedThresholdBrierImprovement": (
                    round(paired_base_brier-paired_candidate_brier, 6)
                    if paired else None
                ),
            }
        folds.append({"validationObservations":len(validation),"candidates":candidate_results})
    robustness = {}
    for candidate_id in OVER15_MODEL_CHALLENGERS:
        results = [fold["candidates"][candidate_id] for fold in folds if candidate_id in fold["candidates"]]
        positive_brier = sum(row["brierImprovement"] > 0 for row in results)
        positive_log_loss = sum(row["logLossImprovement"] > 0 for row in results)
        positive_threshold = sum(
            row["pairedThresholdBrierImprovement"] is not None
            and row["pairedThresholdBrierImprovement"] > 0
            and row["pairedThresholdObservations"] >= 30
            for row in results
        )
        robustness[candidate_id] = {
            "evaluatedFolds":len(results),
            "positiveBrierFolds":positive_brier,
            "positiveLogLossFolds":positive_log_loss,
            "positivePairedThresholdBrierFolds":positive_threshold,
            "eligibleOnInnerFolds":(
                len(results) == 3 and positive_brier == 3
                and positive_log_loss == 3 and positive_threshold == 3
            ),
        }
    eligible = [key for key,value in robustness.items() if value["eligibleOnInnerFolds"]]
    selected = min(
        eligible,
        key=lambda key: (
            sum(f["candidates"][key]["brierScore"] for f in folds if key in f["candidates"]) /
            max(1, robustness[key]["evaluatedFolds"]),
            sum(f["candidates"][key]["logLoss"] for f in folds if key in f["candidates"]) /
            max(1, robustness[key]["evaluatedFolds"]),
        ),
    ) if eligible else None
    outer = {"status":"NOT_EVALUATED_NO_INNER_CANDIDATE"}
    if selected is not None and holdout and all(selected in row[1] for row in holdout):
        raw = [(row[1]["baseline"], row[2]) for row in holdout]
        candidate = [(row[1][selected], row[2]) for row in holdout]
        threshold_rows = [(p,y) for p,y in candidate if p >= threshold]
        baseline_threshold_rows = [(p,y) for p,y in raw if p >= threshold]
        paired_threshold_rows = [
            (base_p, candidate_p, outcome)
            for (base_p, outcome), (candidate_p, _) in zip(raw, candidate)
            if base_p >= threshold or candidate_p >= threshold
        ]
        paired_baseline_brier = (
            sum((base_p-outcome)**2 for base_p,_,outcome in paired_threshold_rows)
            / len(paired_threshold_rows) if paired_threshold_rows else None
        )
        paired_candidate_brier = (
            sum((candidate_p-outcome)**2 for _,candidate_p,outcome in paired_threshold_rows)
            / len(paired_threshold_rows) if paired_threshold_rows else None
        )
        training_rate = sum(row[2] for row in training) / len(training) if training else None
        reference = [(training_rate,y) for _,y in raw] if training_rate is not None else []
        outer = {
            "status":"OUTER_HOLDOUT_EVALUATED",
            "candidateId":selected,
            "observations":len(candidate),
            "baselineBrierScore":round(sum((p-y)**2 for p,y in raw)/len(raw),6),
            "candidateBrierScore":round(sum((p-y)**2 for p,y in candidate)/len(candidate),6),
            "baselineLogLoss":round(_binary_log_loss(raw),6),
            "candidateLogLoss":round(_binary_log_loss(candidate),6),
            "brierSkillVsTrainingBaseRate":(
                round(1-(sum((p-y)**2 for p,y in candidate)/len(candidate))/(sum((p-y)**2 for p,y in reference)/len(reference)),6)
                if reference and sum((p-y)**2 for p,y in reference)>0 else None
            ),
            "thresholdSelections":len(threshold_rows),
            "baselineThresholdSelections":len(baseline_threshold_rows),
            "thresholdHitRate":round(sum(y for _,y in threshold_rows)/len(threshold_rows),6) if threshold_rows else None,
            "thresholdBrierScore":round(sum((p-y)**2 for p,y in threshold_rows)/len(threshold_rows),6) if threshold_rows else None,
            "thresholdMeanProbability":round(sum(p for p,_ in threshold_rows)/len(threshold_rows),6) if threshold_rows else None,
            "thresholdCalibration":_equal_frequency_calibration(threshold_rows),
            "pairedThresholdObservations":len(paired_threshold_rows),
            "pairedThresholdBrierImprovement":(
                round(paired_baseline_brier-paired_candidate_brier,6)
                if paired_threshold_rows else None
            ),
            "activationAllowed":False,
        }
    return {
        "status":"CANDIDATE_SELECTED_INNER_FOLDS" if selected else "NO_ROBUST_OVER15_MODEL_CANDIDATE",
        "threshold":threshold,
        "candidateDefinitions":{
            **{
                f"league_rate_blend_{weight}": (
                    f"{100-weight}% raw Poisson baseline + {weight}% prior-only "
                    "league Over-1.5 rate"
                )
                for weight in (10, 15, 20, 25, 30, 35)
            },
            "team_form_blend_20":"80% raw Poisson baseline + 20% mean recent home/away team Over-1.5 rates",
            "hierarchical_team_form_blend_25":"75% raw Poisson baseline + 25% home/away team rates shrunk toward league rate with 8 prior matches",
        },
        "innerFolds":folds,
        "innerRobustness":robustness,
        "selectedCandidate":selected,
        "outerHoldoutUsedForSelection":False,
        "outerHoldout":outer,
        "diagnosticOnly":True,
        "activationAllowed":False,
    }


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
    over15_model_dated_samples = []
    home_scoring_dated_samples = []
    away_scoring_dated_samples = []
    home_scoring_feature_dated_samples = []
    away_scoring_feature_dated_samples = []
    team_score_evidence_coverage = new_team_score_evidence_coverage()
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
        over15_candidates = _over15_candidate_probabilities(prediction)
        over15_baseline = (prediction.get("markets", {}).get("over_1_5") or {}).get("rawProbability")
        if _valid_probability(over15_baseline) and len(over15_candidates) == len(OVER15_MODEL_CHALLENGERS):
            over15_model_dated_samples.append((
                when, {"baseline": float(over15_baseline), **over15_candidates},
                actual_outcomes["over_1_5"],
            ))
        home_evidence = (prediction.get("teamScoringModel") or {}).get("homeScoringEvidence") or {}
        home_feature_vector = extract_home_scoring_features(prediction)
        record_team_score_evidence_coverage(
            team_score_evidence_coverage, "home", home_evidence,
            home_evidence.get("rawProbability") if isinstance(home_evidence, dict) else None,
            home_feature_vector,
        )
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
        away_evidence = (prediction.get("teamScoringModel") or {}).get("awayScoringEvidence") or {}
        away_probability = away_evidence.get("rawProbability")
        away_feature_vector = extract_away_scoring_features(prediction)
        record_team_score_evidence_coverage(
            team_score_evidence_coverage, "away", away_evidence, away_probability,
            away_feature_vector,
        )
        away_candidate_probabilities = _home_scoring_candidate_probabilities(prediction, side="AWAY")
        if away_candidate_probabilities:
            away_scoring_dated_samples.append((
                when, away_candidate_probabilities, int(actual["awayGoals"] >= 1)
            ))
        if (away_feature_vector is not None
                and isinstance(away_probability, (int, float))
                and not isinstance(away_probability, bool)
                and math.isfinite(away_probability)
                and 0 <= away_probability <= 1):
            away_scoring_feature_dated_samples.append((
                when, away_feature_vector, float(away_probability),
                int(actual["awayGoals"] >= 1)
            ))
        prediction_markets = dict(prediction.get("markets", {}))
        prediction_markets["team_to_score"] = _best_team_score_entry(prediction_markets)
        baseline_markets = dict(baseline_prediction.get("markets", {}))
        baseline_markets["team_to_score"] = _best_team_score_entry(baseline_markets)
        variant_markets = {}
        for variant_name, variant_prediction in ablation_predictions.items():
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
            if market == "over_1_5":
                diagnostics["goalModelChallenger"] = _evaluate_over15_model_challengers(
                    over15_model_dated_samples, holdout_cutoff,
                    threshold=THRESHOLDS["over_1_5"],
                )
            # Team-to-Score challengers use each side own outcome stream.
            diagnostics["calibrationChallenger"] = _compare_calibration_strengths(
                dated_training_rows
            )
            diagnostics["betaCalibrationChallenger"] = _compare_beta_calibration(
                dated_training_rows,
                threshold=_threshold_for_market(market),
                outer_holdout_rows=holdout_rows,
            )
            diagnostics["thresholdConditionedBetaCalibrationChallenger"] = (
                _compare_threshold_conditioned_beta_calibration(
                    dated_training_rows,
                    threshold=_threshold_for_market(market),
                    outer_holdout_rows=holdout_rows,
                )
            )
            diagnostics["isotonicCalibrationChallenger"] = compare_isotonic_calibration(
                dated_training_rows,
                threshold=_threshold_for_market(market),
                outer_holdout_rows=holdout_rows,
            )
            if market == "home_team_to_score":
                diagnostics["modelChallenger"] = _compare_home_scoring_challengers(
                    home_scoring_dated_samples, holdout_cutoff
                )
                diagnostics["featureBasedChallenger"] = evaluate_home_scoring_feature_challenger(
                    home_scoring_feature_dated_samples, holdout_cutoff
                )
            if market == "away_team_to_score":
                diagnostics["modelChallenger"] = _compare_home_scoring_challengers(
                    away_scoring_dated_samples, holdout_cutoff,
                    threshold=THRESHOLDS["away_team_to_score"],
                )
                diagnostics["modelChallenger"]["side"] = "AWAY"
                diagnostics["featureBasedChallenger"] = evaluate_home_scoring_feature_challenger(
                    away_scoring_feature_dated_samples, holdout_cutoff,
                    model_id=AWAY_MODEL_ID, feature_keys=AWAY_FEATURE_KEYS,
                )
                diagnostics["featureBasedChallenger"]["side"] = "AWAY"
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
        "teamToScoreEvidenceCoverage": team_score_evidence_coverage,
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
    if not isinstance(coverage_audit, dict):
        raise SystemExit("data/league_coverage.json must contain a JSON object.")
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
