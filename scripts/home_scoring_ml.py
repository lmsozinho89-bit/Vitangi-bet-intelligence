"""Diagnostic feature-based home/away Team to Score challengers.

This module is deliberately independent of the production probability engine.
It consumes only features already computed from each fixture's prior-only history,
fits a regularised logistic model on earlier dates, and never activates a market.
"""
import math
from datetime import date, datetime

FEATURE_KEYS = (
    "base_logit", "poisson_logit", "venue_posterior_logit",
    "league_prior_logit", "venue_sample_count", "venue_scoring_rate",
    "home_goals_for_avg", "away_goals_against_avg",
    "home_failed_to_score_rate", "away_clean_sheet_rate",
    "home_over15_rate", "away_over15_rate", "league_matches_log",
    "expected_home_goals",
)
MODEL_ID = "ridge_logistic_home_scoring_v1"
AWAY_MODEL_ID = "ridge_logistic_away_scoring_v1"
AWAY_FEATURE_KEYS = (
    "base_logit", "poisson_logit", "venue_posterior_logit",
    "league_prior_logit", "away_venue_sample_count", "away_venue_scoring_rate",
    "away_team_goals_for_avg", "home_team_goals_against_avg",
    "away_team_failed_to_score_rate", "home_team_clean_sheet_rate",
    "away_team_over15_rate", "home_team_over15_rate", "league_matches_log",
    "expected_away_goals",
)
REGULARIZATION = 2.0
THRESHOLD = 0.70
EPSILON = 1e-8


def _number(value, default=0.0):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return float(default)
    value = float(value)
    return value if math.isfinite(value) else float(default)


def _calendar_day(value):
    """Normalize date and datetime inputs to a comparable calendar date."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return None


def _logit(value):
    p = min(1.0 - EPSILON, max(EPSILON, _number(value, 0.5)))
    return math.log(p / (1.0 - p))


def extract_home_scoring_features(prediction):
    """Build a fixed, auditable vector from prior-only prediction diagnostics."""
    if not isinstance(prediction, dict) or prediction.get("status") != "ESTIMATED":
        return None
    scoring = prediction.get("teamScoringModel") or {}
    form = prediction.get("form") or {}
    if not isinstance(scoring, dict) or not isinstance(form, dict):
        return None
    evidence = scoring.get("homeScoringEvidence") or {}
    home_venue = form.get("homeAtHome") or {}
    away_venue = form.get("awayAway") or {}
    home_all = form.get("home") or {}
    away_all = form.get("away") or {}
    if not all(isinstance(value, dict) for value in (
        evidence, home_venue, away_venue, home_all, away_all
    )):
        return None
    base = _number(evidence.get("rawProbability"), float("nan"))
    if not math.isfinite(base) or not 0.0 <= base <= 1.0:
        return None
    poisson = _number(evidence.get("poissonProbability"), base)
    posterior = evidence.get("venuePosterior")
    if posterior is None:
        posterior = evidence.get("leaguePriorRate", base)
    league_rate = evidence.get("leaguePriorRate")
    if league_rate is None:
        league_rate = base
    sample_count = evidence.get("sampleCount", 0)
    scored_count = evidence.get("scoredCount", 0)
    def valid_count(value):
        return (
            isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0 and int(value) == value
        )
    if (not valid_count(sample_count) or sample_count < 1
            or not valid_count(scored_count) or scored_count > sample_count):
        return None
    count = int(sample_count)
    scored = int(scored_count)
    venue_rate = scored / count if count else _number(league_rate, base)
    expected = prediction.get("expectedGoals") or {}
    league = prediction.get("leagueBaseline") or {}
    if not isinstance(expected, dict) or not isinstance(league, dict):
        return None
    values = {
        "base_logit": _logit(base),
        "poisson_logit": _logit(poisson),
        "venue_posterior_logit": _logit(posterior),
        "league_prior_logit": _logit(league_rate),
        "venue_sample_count": count / 5.0,
        "venue_scoring_rate": venue_rate,
        "home_goals_for_avg": _number(home_venue.get("goalsForAvg"), _number(home_all.get("goalsForAvg"), 0.0)),
        "away_goals_against_avg": _number(away_venue.get("goalsAgainstAvg"), _number(away_all.get("goalsAgainstAvg"), 0.0)),
        "home_failed_to_score_rate": _number(home_venue.get("failedToScoreRate"), _number(home_all.get("failedToScoreRate"), 0.5)),
        "away_clean_sheet_rate": _number(away_venue.get("cleanSheetRate"), _number(away_all.get("cleanSheetRate"), 0.5)),
        "home_over15_rate": _number(home_venue.get("over15Rate"), _number(home_all.get("over15Rate"), 0.5)),
        "away_over15_rate": _number(away_venue.get("over15Rate"), _number(away_all.get("over15Rate"), 0.5)),
        "league_matches_log": math.log1p(max(0.0, _number(league.get("matches"), 0.0))),
        "expected_home_goals": _number(expected.get("home"), 0.0),
    }
    vector = [values[key] for key in FEATURE_KEYS]
    return vector if all(math.isfinite(value) for value in vector) else None


def _valid_optional_range(container, key, minimum, maximum):
    """Reject malformed supplied evidence while allowing genuinely missing fields."""
    value = container.get(key)
    if value is None:
        return True
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and minimum <= value <= maximum
    )


def extract_away_scoring_features(prediction):
    """Build explicitly named away-side features from validated prior-only evidence."""
    if not isinstance(prediction, dict) or prediction.get("status") != "ESTIMATED":
        return None
    scoring = prediction.get("teamScoringModel") or {}
    form = prediction.get("form") or {}
    if not isinstance(scoring, dict) or not isinstance(form, dict):
        return None
    evidence = scoring.get("awayScoringEvidence") or {}
    away_venue = form.get("awayAway") or {}
    home_venue = form.get("homeAtHome") or {}
    away_all = form.get("away") or {}
    home_all = form.get("home") or {}
    if not all(isinstance(value, dict) for value in (
        evidence, away_venue, home_venue, away_all, home_all
    )):
        return None

    # Counts and rates are evidence, not values to silently coerce. Reject
    # impossible denominators and malformed rates before fitting the model.
    sample_count = evidence.get("sampleCount", 0)
    scored_count = evidence.get("scoredCount", 0)

    def valid_count(value):
        return (
            isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0 and int(value) == value
        )

    if (not valid_count(sample_count) or sample_count < 1
            or not valid_count(scored_count) or scored_count > sample_count):
        return None
    rate_groups = (away_venue, home_venue, away_all, home_all)
    rate_keys = ("failedToScoreRate", "cleanSheetRate", "over15Rate")
    if any(not _valid_optional_range(group, key, 0.0, 1.0)
           for group in rate_groups for key in rate_keys):
        return None
    if (not _valid_optional_range(evidence, "rawProbability", 0.0, 1.0)
            or not _valid_optional_range(evidence, "poissonProbability", 0.0, 1.0)
            or not _valid_optional_range(evidence, "venuePosterior", 0.0, 1.0)
            or not _valid_optional_range(evidence, "leaguePriorRate", 0.0, 1.0)):
        return None

    base = _number(evidence.get("rawProbability"), float("nan"))
    if not math.isfinite(base) or not 0.0 <= base <= 1.0:
        return None
    poisson = _number(evidence.get("poissonProbability"), base)
    posterior = evidence.get("venuePosterior")
    if posterior is None:
        posterior = evidence.get("leaguePriorRate", base)
    league_rate = evidence.get("leaguePriorRate")
    if league_rate is None:
        league_rate = base
    count = int(sample_count)
    scored = int(scored_count)
    venue_rate = scored / count if count else _number(league_rate, base)

    expected = prediction.get("expectedGoals") or {}
    league = prediction.get("leagueBaseline") or {}
    if not isinstance(expected, dict) or not isinstance(league, dict):
        return None
    expected_away = expected.get("away")
    if (expected_away is None
            or (not isinstance(expected_away, (int, float))
                 or isinstance(expected_away, bool)
                 or not math.isfinite(expected_away) or expected_away < 0)):
        return None
    for group, key in ((away_venue, "goalsForAvg"), (home_venue, "goalsAgainstAvg"),
                       (away_all, "goalsForAvg"), (home_all, "goalsAgainstAvg")):
        value = group.get(key)
        if (value is not None
                and (not isinstance(value, (int, float)) or isinstance(value, bool)
                     or not math.isfinite(value) or value < 0)):
            return None
    league_matches = league.get("matches")
    if (league_matches is not None
            and (not isinstance(league_matches, (int, float))
                 or isinstance(league_matches, bool)
                 or not math.isfinite(league_matches) or league_matches < 0)):
        return None

    values = {
        "base_logit": _logit(base),
        "poisson_logit": _logit(poisson),
        "venue_posterior_logit": _logit(posterior),
        "league_prior_logit": _logit(league_rate),
        "away_venue_sample_count": count / 5.0,
        "away_venue_scoring_rate": venue_rate,
        "away_team_goals_for_avg": _number(away_venue.get("goalsForAvg"), _number(away_all.get("goalsForAvg"), 0.0)),
        "home_team_goals_against_avg": _number(home_venue.get("goalsAgainstAvg"), _number(home_all.get("goalsAgainstAvg"), 0.0)),
        "away_team_failed_to_score_rate": _number(away_venue.get("failedToScoreRate"), _number(away_all.get("failedToScoreRate"), 0.5)),
        "home_team_clean_sheet_rate": _number(home_venue.get("cleanSheetRate"), _number(home_all.get("cleanSheetRate"), 0.5)),
        "away_team_over15_rate": _number(away_venue.get("over15Rate"), _number(away_all.get("over15Rate"), 0.5)),
        "home_team_over15_rate": _number(home_venue.get("over15Rate"), _number(home_all.get("over15Rate"), 0.5)),
        "league_matches_log": math.log1p(max(0.0, _number(league_matches, 0.0))),
        "expected_away_goals": _number(expected_away, 0.0),
    }
    vector = [values[key] for key in AWAY_FEATURE_KEYS]
    return vector if all(math.isfinite(value) for value in vector) else None


def _sigmoid(value):
    if value >= 0:
        z = math.exp(-min(value, 700.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(value, -700.0))
    return z / (1.0 + z)


def _fit(rows, regularization=REGULARIZATION, iterations=1200, learning_rate=0.08, feature_count=None):
    if len(rows) < 2 or len({outcome for _, outcome in rows}) < 2:
        return None
    width = len(FEATURE_KEYS) if feature_count is None else feature_count
    if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
        return None
    if any(not isinstance(vector, (list, tuple)) or len(vector) != width for vector, _ in rows):
        return None
    means = [sum(row[0][j] for row in rows) / len(rows) for j in range(width)]
    scales = []
    for j in range(width):
        variance = sum((row[0][j] - means[j]) ** 2 for row in rows) / len(rows)
        scales.append(math.sqrt(variance) if variance > 1e-12 else 1.0)
    matrix = [[(x[j] - means[j]) / scales[j] for j in range(width)] for x, _ in rows]
    labels = [float(y) for _, y in rows]
    weights = [0.0] * (width + 1)
    # Deterministic full-batch gradient descent; the intercept is unpenalised.
    for _ in range(iterations):
        gradients = [0.0] * (width + 1)
        for vector, label in zip(matrix, labels):
            probability = _sigmoid(weights[0] + sum(weights[j + 1] * vector[j] for j in range(width)))
            error = probability - label
            gradients[0] += error
            for j in range(width):
                gradients[j + 1] += error * vector[j]
        n = float(len(rows))
        gradients[0] /= n
        for j in range(width):
            gradients[j + 1] = gradients[j + 1] / n + regularization * weights[j + 1] / n
        weights = [w - learning_rate * g for w, g in zip(weights, gradients)]
        if not all(math.isfinite(w) for w in weights):
            return None
    return {"means": means, "scales": scales, "weights": weights}


def _predict(model, vector, feature_count=None):
    width = len(FEATURE_KEYS) if feature_count is None else feature_count
    if model is None or not isinstance(vector, (list, tuple)) or len(vector) != width:
        return None
    if len(model.get("means", [])) != width or len(model.get("scales", [])) != width or len(model.get("weights", [])) != width + 1:
        return None
    standardized = [(vector[j] - model["means"][j]) / model["scales"][j] for j in range(width)]
    probability = _sigmoid(model["weights"][0] + sum(model["weights"][j + 1] * standardized[j] for j in range(width)))
    return probability if math.isfinite(probability) else None


def _paired_threshold_comparison(candidate_rows, baseline_rows, minimum_observations=30):
    """Compare both models on the identical union of threshold-qualified fixtures."""
    if len(candidate_rows) != len(baseline_rows):
        return {"available": False, "reason": "ROW_COUNT_MISMATCH"}
    if any(candidate[1] != baseline[1]
           for candidate, baseline in zip(candidate_rows, baseline_rows)):
        return {"available": False, "reason": "OUTCOME_ALIGNMENT_MISMATCH"}
    cohort = [
        (candidate[0], baseline[0], candidate[1])
        for candidate, baseline in zip(candidate_rows, baseline_rows)
        if candidate[0] >= THRESHOLD or baseline[0] >= THRESHOLD
    ]
    candidate_selections = sum(p >= THRESHOLD for p, _ in candidate_rows)
    baseline_selections = sum(p >= THRESHOLD for p, _ in baseline_rows)
    if (candidate_selections < minimum_observations
            or baseline_selections < minimum_observations
            or len(cohort) < minimum_observations):
        return {
            "available": False,
            "candidateSelections": candidate_selections,
            "baselineSelections": baseline_selections,
            "comparisonObservations": len(cohort),
            "reason": "INSUFFICIENT_THRESHOLD_SAMPLE",
        }
    candidate_brier = sum((p - y) ** 2 for p, _, y in cohort) / len(cohort)
    baseline_brier = sum((p - y) ** 2 for _, p, y in cohort) / len(cohort)
    return {
        "available": True,
        "candidateSelections": candidate_selections,
        "baselineSelections": baseline_selections,
        "comparisonObservations": len(cohort),
        "candidateBrierScore": round(candidate_brier, 6),
        "baselineBrierScore": round(baseline_brier, 6),
        "brierImprovement": round(baseline_brier - candidate_brier, 6),
    }


def _metrics(rows):
    if not rows:
        return {"observations": 0, "brierScore": None, "logLoss": None, "hitRate": None,
                "absoluteCalibrationGap": None, "expectedCalibrationError": None,
                "equalFrequencyExpectedCalibrationError": None,
                "equalFrequencyMaximumCalibrationGap": None}
    n = len(rows)
    brier = sum((p - y) ** 2 for p, y in rows) / n
    log_loss = -sum(y * math.log(max(EPSILON, p)) + (1 - y) * math.log(max(EPSILON, 1 - p)) for p, y in rows) / n
    gap = abs(sum(p for p, _ in rows) / n - sum(y for _, y in rows) / n)
    bins = [[] for _ in range(10)]
    for probability, outcome in rows:
        bins[min(9, int(probability * 10))].append((probability, outcome))
    ece = sum(
        len(bucket) / n * abs(
            sum(p for p, _ in bucket) / len(bucket)
            - sum(y for _, y in bucket) / len(bucket)
        )
        for bucket in bins if bucket
    )
    # Equal-frequency bins expose local probability-band failures that can be
    # hidden by a small aggregate gap or sparse equal-width bins.
    ordered = sorted(rows, key=lambda item: item[0])
    # Partition into exactly ten near-equal groups (or one per observation
    # for tiny samples), matching the backtest's balanced reliability bins.
    frequency_bin_count = min(10, n)
    frequency_bins = [
        ordered[(index * n) // frequency_bin_count:
                ((index + 1) * n) // frequency_bin_count]
        for index in range(frequency_bin_count)
    ]
    frequency_gaps = [
        abs(sum(p for p, _ in bucket) / len(bucket)
            - sum(y for _, y in bucket) / len(bucket))
        for bucket in frequency_bins if bucket
    ]
    frequency_ece = sum(
        len(bucket) / n * gap_value
        for bucket, gap_value in zip(frequency_bins, frequency_gaps)
    )
    return {
        "observations": n,
        "brierScore": round(brier, 6),
        "logLoss": round(log_loss, 6),
        "hitRate": round(sum(y for _, y in rows) / n, 6),
        "absoluteCalibrationGap": round(gap, 6),
        "expectedCalibrationError": round(ece, 6),
        "equalFrequencyExpectedCalibrationError": round(frequency_ece, 6),
        "equalFrequencyMaximumCalibrationGap": round(max(frequency_gaps), 6) if frequency_gaps else None,
        "equalFrequencyBinCount": len(frequency_bins),
        "equalFrequencyBinSizes": [len(bucket) for bucket in frequency_bins],
    }


def new_team_score_evidence_coverage():
    """Track evidence availability without silently shrinking the evaluation cohort."""
    return {
        side: {"fixtures": 0, "evidence_present": 0, "valid_probability": 0,
               "valid_features": 0, "missing_evidence": 0, "missing_features": 0,
               "invalid_probability": 0, "invalid_features": 0}
        for side in ("home", "away")
    }


def record_team_score_evidence_coverage(coverage, side, evidence, probability, features):
    """Count every evaluated fixture and distinguish missing from malformed evidence."""
    if side not in ("home", "away") or not isinstance(coverage, dict):
        return
    row = coverage.setdefault(side, {})
    for key in ("fixtures", "evidence_present", "valid_probability", "valid_features",
                "missing_evidence", "missing_features", "invalid_probability", "invalid_features"):
        row.setdefault(key, 0)
    row["fixtures"] += 1
    if not isinstance(evidence, dict) or not evidence:
        row["missing_evidence"] += 1
    else:
        row["evidence_present"] += 1
    valid_probability = (
        isinstance(probability, (int, float)) and not isinstance(probability, bool)
        and math.isfinite(probability) and 0.0 <= probability <= 1.0
    )
    if valid_probability:
        row["valid_probability"] += 1
    elif isinstance(evidence, dict) and evidence:
        row["invalid_probability"] += 1
    if isinstance(features, (list, tuple)) and features and all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value) for value in features
    ):
        row["valid_features"] += 1
    elif not isinstance(evidence, dict) or not evidence:
        row["missing_features"] += 1
    else:
        row["invalid_features"] += 1


def evaluate_home_scoring_feature_challenger(
    dated_rows, outer_cutoff, minimum_training=100, minimum_validation=30,
    model_id=MODEL_ID, feature_keys=FEATURE_KEYS,
    regularization_grid=(0.5, 1.0, 2.0, 4.0, 8.0),
):
    """Select ridge strength on expanding inner folds; evaluate once on untouched holdout."""
    cutoff = _calendar_day(outer_cutoff)
    grid = tuple(sorted({float(value) for value in regularization_grid
                         if isinstance(value, (int, float)) and not isinstance(value, bool)
                         and math.isfinite(value) and value > 0}))
    if cutoff is None or not grid:
        return {
            "model": model_id, "trainingObservations": 0, "outerHoldoutObservations": 0,
            "innerFoldCount": 0, "innerFolds": [], "outerHoldoutUsedForSelection": False,
            "selected": False, "outerHoldout": None, "activationAllowed": False,
            "status": "INVALID_OUTER_CUTOFF" if cutoff is None else "INVALID_REGULARIZATION_GRID",
        }
    valid = []
    for when, features, baseline_probability, outcome in dated_rows:
        day = _calendar_day(when)
        if (day is None or features is None or not isinstance(features, (list, tuple))
                or len(features) != len(feature_keys)
                or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in features)
                or not isinstance(baseline_probability, (int, float))
                or isinstance(baseline_probability, bool)
                or not math.isfinite(baseline_probability)
                or not 0 <= baseline_probability <= 1
                or outcome not in (0, 1) or isinstance(outcome, bool)):
            continue
        valid.append((day, list(features), float(baseline_probability), int(outcome)))
    valid.sort(key=lambda row: row[0])
    training = [row for row in valid if row[0] < cutoff]
    holdout = [row for row in valid if row[0] >= cutoff]
    dates = sorted({row[0] for row in training})
    fold_splits = []
    if len(dates) >= 8:
        starts = [int(len(dates) * fraction) for fraction in (0.50, 0.65, 0.80)]
        ends = [starts[1], starts[2], len(dates)]
        for index, (fold_start, fold_end) in enumerate(zip(starts, ends)):
            train_dates = set(dates[:fold_start])
            validation_dates = set(dates[fold_start:fold_end])
            train_rows = [(row[1], row[3]) for row in training if row[0] in train_dates]
            validation = [row for row in training if row[0] in validation_dates]
            fold_splits.append((index + 1, train_rows, validation))

    candidate_reports = []
    eligible_candidates = []
    for regularization in grid:
        fold_reports = []
        inner_candidate = []
        inner_baseline = []
        inner_training_reference = []
        inner_candidate_threshold = []
        inner_baseline_threshold = []
        for index, train_rows, validation in fold_splits:
            if len(train_rows) < minimum_training or len(validation) < minimum_validation:
                fold_reports.append({
                    "fold": index, "status": "INSUFFICIENT_FOLD_DATA",
                    "trainingObservations": len(train_rows), "validationObservations": len(validation),
                })
                continue
            model = _fit(train_rows, regularization=regularization,
                         feature_count=len(feature_keys))
            predicted = [(_predict(model, row[1], feature_count=len(feature_keys)), row[3])
                         for row in validation]
            predicted = [(p, y) for p, y in predicted if p is not None]
            base = [(row[2], row[3]) for row in validation]
            # Use only the expanding training window to construct the naive
            # prevalence reference for this fold; validation labels never
            # influence its probability.
            training_rate = (
                sum(label for _, label in train_rows) / len(train_rows)
                if train_rows else None
            )
            training_reference = (
                [(training_rate, row[3]) for row in validation]
                if training_rate is not None else []
            )
            if len(predicted) != len(validation):
                fold_reports.append({"fold": index, "status": "MODEL_FIT_FAILED"})
                continue
            threshold_comparison = _paired_threshold_comparison(
                predicted, base, minimum_observations=minimum_validation
            )
            inner_candidate.extend(predicted)
            inner_baseline.extend(base)
            inner_training_reference.extend(training_reference)
            inner_candidate_threshold.extend((p, y) for p, y in predicted if p >= THRESHOLD)
            inner_baseline_threshold.extend((p, y) for p, y in base if p >= THRESHOLD)
            fold_reports.append({
                "fold": index, "status": "EVALUATED",
                "trainingObservations": len(train_rows),
                "validationObservations": len(validation),
                "candidate": _metrics(predicted), "baseline": _metrics(base),
                "trainingOnlyBaseRateReference": _metrics(training_reference),
                "candidateThreshold": _metrics([(p, y) for p, y in predicted if p >= THRESHOLD]),
                "baselineThreshold": _metrics([(p, y) for p, y in base if p >= THRESHOLD]),
                "pairedThresholdComparison": threshold_comparison,
            })

        candidate_metrics = _metrics(inner_candidate)
        baseline_metrics = _metrics(inner_baseline)
        training_reference_metrics = _metrics(inner_training_reference)
        candidate_threshold_metrics = _metrics(inner_candidate_threshold)
        baseline_threshold_metrics = _metrics(inner_baseline_threshold)
        evaluated = [fold for fold in fold_reports if fold.get("status") == "EVALUATED"]
        paired = [fold["pairedThresholdComparison"] for fold in evaluated
                  if fold.get("pairedThresholdComparison", {}).get("available") is True]
        positive_brier = sum(fold["candidate"]["brierScore"] < fold["baseline"]["brierScore"]
                             for fold in evaluated)
        positive_log_loss = sum(fold["candidate"]["logLoss"] < fold["baseline"]["logLoss"]
                                for fold in evaluated)
        positive_training_base_rate_brier = sum(
            fold["candidate"]["brierScore"] < fold["trainingOnlyBaseRateReference"]["brierScore"]
            for fold in evaluated
        )
        positive_threshold = sum(item["brierImprovement"] > 0 for item in paired)
        mean_threshold = (sum(item["brierImprovement"] for item in paired) / len(paired)
                          if paired else None)
        eligible = (
            len(fold_reports) == 3 and len(evaluated) == 3 and len(paired) == 3
            and candidate_metrics["observations"] >= minimum_validation * 3
            and candidate_metrics["brierScore"] is not None
            and baseline_metrics["brierScore"] is not None
            and candidate_metrics["brierScore"] < baseline_metrics["brierScore"]
            and candidate_metrics["logLoss"] < baseline_metrics["logLoss"]
            and training_reference_metrics["brierScore"] is not None
            and candidate_metrics["brierScore"] < training_reference_metrics["brierScore"]
            and positive_brier >= 2 and positive_log_loss >= 2
            and positive_training_base_rate_brier >= 2
            and positive_threshold >= 2 and mean_threshold is not None and mean_threshold > 0
            # Select on the actual bettable population too. A model that
            # improves all-fixture scores but is overconfident above threshold
            # is not a useful Team-to-Score challenger.
            and candidate_threshold_metrics["observations"] >= 100
            and baseline_threshold_metrics["observations"] >= 100
            and candidate_threshold_metrics["equalFrequencyExpectedCalibrationError"] is not None
            and candidate_threshold_metrics["equalFrequencyExpectedCalibrationError"] <= 0.05
            and candidate_threshold_metrics["equalFrequencyMaximumCalibrationGap"] is not None
            and candidate_threshold_metrics["equalFrequencyMaximumCalibrationGap"] <= 0.10
        )
        rejection_reasons = []
        if len(evaluated) != 3 or len(paired) != 3:
            rejection_reasons.append("incomplete_chronological_folds")
        if (candidate_metrics["brierScore"] is None or baseline_metrics["brierScore"] is None
                or candidate_metrics["brierScore"] >= baseline_metrics["brierScore"]):
            rejection_reasons.append("no_aggregate_brier_improvement")
        if (candidate_metrics["logLoss"] is None or baseline_metrics["logLoss"] is None
                or candidate_metrics["logLoss"] >= baseline_metrics["logLoss"]):
            rejection_reasons.append("no_aggregate_log_loss_improvement")
        if positive_brier < 2:
            rejection_reasons.append("insufficient_positive_brier_folds")
        if positive_log_loss < 2:
            rejection_reasons.append("insufficient_positive_log_loss_folds")
        if (training_reference_metrics["brierScore"] is None
                or candidate_metrics["brierScore"] is None
                or candidate_metrics["brierScore"] >= training_reference_metrics["brierScore"]):
            rejection_reasons.append("no_brier_skill_vs_training_only_base_rate")
        if positive_training_base_rate_brier < 2:
            rejection_reasons.append("insufficient_positive_training_base_rate_brier_folds")
        if positive_threshold < 2 or mean_threshold is None or mean_threshold <= 0:
            rejection_reasons.append("insufficient_paired_threshold_improvement")
        if candidate_threshold_metrics["observations"] < 100:
            rejection_reasons.append("insufficient_candidate_threshold_selections")
        if baseline_threshold_metrics["observations"] < 100:
            rejection_reasons.append("insufficient_baseline_threshold_selections")
        if (candidate_threshold_metrics["equalFrequencyExpectedCalibrationError"] is None
                or candidate_threshold_metrics["equalFrequencyExpectedCalibrationError"] > 0.05):
            rejection_reasons.append("threshold_equal_frequency_ece_above_0.05")
        if (candidate_threshold_metrics["equalFrequencyMaximumCalibrationGap"] is None
                or candidate_threshold_metrics["equalFrequencyMaximumCalibrationGap"] > 0.10):
            rejection_reasons.append("threshold_equal_frequency_max_gap_above_0.10")

        candidate_report = {
            "regularization": regularization,
            "rejectionReasons": rejection_reasons,
            "innerFoldCount": len(fold_reports),
            "innerFolds": fold_reports,
            "innerCandidate": candidate_metrics,
            "innerBaseline": baseline_metrics,
            "innerTrainingOnlyBaseRateReference": training_reference_metrics,
            "innerBrierSkillVsTrainingOnlyBaseRate": (
                round(1.0 - candidate_metrics["brierScore"] / training_reference_metrics["brierScore"], 6)
                if candidate_metrics["brierScore"] is not None
                and training_reference_metrics["brierScore"] is not None
                and training_reference_metrics["brierScore"] > 0 else None
            ),
            "innerCandidateThreshold": candidate_threshold_metrics,
            "innerBaselineThreshold": baseline_threshold_metrics,
            "innerFoldRobustness": {
                "positiveBrierFolds": positive_brier,
                "positiveLogLossFolds": positive_log_loss,
                "positiveTrainingBaseRateBrierFolds": positive_training_base_rate_brier,
                "positivePairedThresholdBrierFolds": positive_threshold,
                "pairedThresholdFoldsAvailable": len(paired),
                "meanPairedThresholdBrierImprovement": (
                    round(mean_threshold, 6) if mean_threshold is not None else None
                ),
                "requiredPositiveFolds": 2,
            },
            "eligible": bool(eligible),
        }
        candidate_reports.append(candidate_report)
        if eligible:
            eligible_candidates.append(candidate_report)

    # Selection uses inner-fold results only. Deterministic tie-breaks favour
    # lower inner Brier, then lower log loss, then stronger regularisation.
    selected = min(
        eligible_candidates,
        key=lambda item: (
            item["innerCandidate"]["brierScore"],
            item["innerCandidate"]["logLoss"],
            -item["regularization"],
        ),
    ) if eligible_candidates else None
    best_rejected = min(
        candidate_reports,
        key=lambda item: (
            len(item.get("rejectionReasons", [])),
            item.get("innerCandidate", {}).get("brierScore")
                if item.get("innerCandidate", {}).get("brierScore") is not None else float("inf"),
            item["regularization"],
        ),
    ) if candidate_reports and not eligible_candidates else None
    report = {
        "model": model_id, "featureKeys": list(feature_keys),
        "bestRejectedCandidate": best_rejected,
        "candidateRejectionSummary": [
            {"regularization": item["regularization"],
             "rejectionReasons": item.get("rejectionReasons", [])}
            for item in candidate_reports
        ],
        "regularization": selected["regularization"] if selected else None,
        "regularizationGrid": list(grid),
        "regularizationCandidates": candidate_reports,
        "threshold": THRESHOLD,
        "trainingObservations": len(training), "outerHoldoutObservations": len(holdout),
        "innerFoldCount": selected["innerFoldCount"] if selected else (len(fold_splits)),
        "innerFolds": selected["innerFolds"] if selected else [],
        "innerCandidate": selected["innerCandidate"] if selected else _metrics([]),
        "innerBaseline": selected["innerBaseline"] if selected else _metrics([]),
        "innerTrainingOnlyBaseRateReference": (
            selected["innerTrainingOnlyBaseRateReference"] if selected else _metrics([])
        ),
        "innerBrierSkillVsTrainingOnlyBaseRate": (
            selected["innerBrierSkillVsTrainingOnlyBaseRate"] if selected else None
        ),
        "innerFoldRobustness": selected["innerFoldRobustness"] if selected else {},
        "outerHoldoutUsedForSelection": False, "selected": bool(selected),
        "outerHoldout": None, "activationAllowed": False,
        "method": "predeclared ridge regularization grid selected on expanding chronological inner folds; one untouched outer holdout",
    }
    if selected is None:
        report["status"] = "NO_ROBUST_FEATURE_CANDIDATE"
        return report

    chosen_regularization = selected["regularization"]
    model = _fit([(row[1], row[3]) for row in training],
                 regularization=chosen_regularization, feature_count=len(feature_keys))
    candidate = [(_predict(model, row[1], feature_count=len(feature_keys)), row[3])
                 for row in holdout]
    candidate = [(p, y) for p, y in candidate if p is not None]
    baseline = [(row[2], row[3]) for row in holdout]
    candidate_metrics, baseline_metrics = _metrics(candidate), _metrics(baseline)
    training_rate = sum(row[3] for row in training) / len(training) if training else None
    reference = [(training_rate, row[3]) for row in holdout] if training_rate is not None else []
    reference_metrics = _metrics(reference)
    brier_skill = (
        1.0 - candidate_metrics["brierScore"] / reference_metrics["brierScore"]
        if candidate_metrics["brierScore"] is not None
        and reference_metrics["brierScore"] is not None
        and reference_metrics["brierScore"] > 0 else None
    )
    candidate_picks = [(p, y) for p, y in candidate if p >= THRESHOLD]
    baseline_picks = [(p, y) for p, y in baseline if p >= THRESHOLD]
    # Reconstruct threshold counts from the selected fold reports.
    candidate_training_count = sum(
        fold["pairedThresholdComparison"].get("candidateSelections", 0)
        for fold in selected["innerFolds"] if fold.get("status") == "EVALUATED"
    )
    baseline_training_count = sum(
        fold["pairedThresholdComparison"].get("baselineSelections", 0)
        for fold in selected["innerFolds"] if fold.get("status") == "EVALUATED"
    )
    candidate_threshold_metrics = _metrics(candidate_picks)
    baseline_threshold_metrics = _metrics(baseline_picks)
    outer_threshold_comparison = _paired_threshold_comparison(
        candidate, baseline, minimum_observations=100
    )
    confirmed = (
        len(training) >= minimum_training and len(holdout) >= 100
        and candidate_metrics["observations"] == len(holdout)
        and candidate_metrics["brierScore"] < baseline_metrics["brierScore"]
        and candidate_metrics["logLoss"] < baseline_metrics["logLoss"]
        and brier_skill is not None and brier_skill > 0
        and candidate_metrics["absoluteCalibrationGap"] <= 0.05
        and candidate_metrics["expectedCalibrationError"] <= 0.05
        and candidate_metrics["equalFrequencyExpectedCalibrationError"] is not None
        and candidate_metrics["equalFrequencyExpectedCalibrationError"] <= 0.05
        and candidate_metrics["equalFrequencyMaximumCalibrationGap"] is not None
        and candidate_metrics["equalFrequencyMaximumCalibrationGap"] <= 0.10
        and candidate_training_count >= 100 and baseline_training_count >= 100
        and len(candidate_picks) >= 100 and len(baseline_picks) >= 100
        and outer_threshold_comparison.get("available") is True
        and outer_threshold_comparison["brierImprovement"] > 0
    )
    report["outerHoldout"] = {
        "candidate": candidate_metrics, "baseline": baseline_metrics,
        "trainingOnlyBaseRateReference": reference_metrics,
        "candidateBrierSkillScore": round(brier_skill, 6) if brier_skill is not None else None,
        "candidateTrainingThresholdSelections": candidate_training_count,
        "baselineTrainingThresholdSelections": baseline_training_count,
        "candidateThresholdSelections": candidate_threshold_metrics,
        "baselineThresholdSelections": baseline_threshold_metrics,
        "pairedThresholdComparison": outer_threshold_comparison,
        "status": "OUTER_HOLDOUT_CONFIRMED" if confirmed else "OUTER_HOLDOUT_NOT_CONFIRMED",
    }
    report["status"] = "CANDIDATE_SURVIVED_OUTER_HOLDOUT" if confirmed else "CANDIDATE_NOT_CONFIRMED_ON_OUTER_HOLDOUT"
    return report
