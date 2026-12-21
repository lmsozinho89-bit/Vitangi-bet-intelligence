"""Prior-only ridge-logistic diagnostic challengers for BTTS and Straight Win.

Fixed features and regularization are predeclared. Every fit uses earlier dates only;
the final chronological holdout is never used to select features or hyperparameters.
This module is diagnostic and cannot activate or alter production markets.
"""
import math
from datetime import date, datetime

EPSILON = 1e-8
REGULARIZATION = 4.0
THRESHOLD = 0.70
MIN_TRAINING = 100
MIN_VALIDATION = 30

BTTS_KEYS = (
    "production_logit", "poisson_logit", "home_btts_rate", "away_btts_rate",
    "league_btts_rate", "home_scoring_rate", "away_scoring_rate",
    "home_conceding_rate", "away_conceding_rate", "expected_home_goals",
    "expected_away_goals", "goal_total",
)
STRAIGHT_KEYS = (
    "favourite_logit", "home_win_probability", "away_win_probability",
    "draw_probability", "expected_goal_difference", "absolute_goal_difference",
    "favourite_attack_rate", "favourite_defence_weakness",
    "opponent_attack_rate", "opponent_defence_weakness",
    "league_home_win_rate", "league_away_win_rate",
)


def _required_number(profile, key, minimum=None, maximum=None):
    """Read a required finite numeric feature; never invent a default value."""
    if not isinstance(profile, dict):
        return None
    value = profile.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    if minimum is not None and value < minimum:
        return None
    if maximum is not None and value > maximum:
        return None
    return value


def _logit(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        return None
    p = min(1.0 - EPSILON, max(EPSILON, float(value)))
    return math.log(p / (1.0 - p))


def _rate(profile, key):
    return _required_number(profile, key, minimum=0.0, maximum=1.0)


def _observed_profile(venue_profile, overall_profile):
    """Use venue history only when it has observations; otherwise use overall history."""
    if isinstance(venue_profile, dict):
        count = venue_profile.get("matches")
        if isinstance(count, int) and not isinstance(count, bool) and count > 0:
            return venue_profile
    return overall_profile if isinstance(overall_profile, dict) else None


def extract_btts_features(prediction):
    if not isinstance(prediction, dict) or prediction.get("status") != "ESTIMATED":
        return None
    markets = prediction.get("markets") or {}
    market = markets.get("btts") or {}
    prior = prediction.get("marketPriorModel") or {}
    form = prediction.get("form") or {}
    overall_home, overall_away = form.get("home"), form.get("away")
    home = _observed_profile(form.get("homeAtHome"), overall_home)
    away = _observed_profile(form.get("awayAway"), overall_away)
    goals = prediction.get("expectedGoals") or {}

    baseline = _required_number(market, "rawProbability", minimum=0.0, maximum=1.0)
    poisson = _required_number(prior, "rawBttsProbability", minimum=0.0, maximum=1.0)
    home_btts = _rate(overall_home, "bttsRate")
    away_btts = _rate(overall_away, "bttsRate")
    league_btts = _rate(prior, "leagueBttsRate")
    home_scoring = _rate(home, "failedToScoreRate")
    away_scoring = _rate(away, "failedToScoreRate")
    home_conceding = _rate(home, "cleanSheetRate")
    away_conceding = _rate(away, "cleanSheetRate")
    expected_home = _required_number(goals, "home", minimum=0.0)
    expected_away = _required_number(goals, "away", minimum=0.0)

    required = (
        baseline, poisson, home_btts, away_btts, league_btts,
        home_scoring, away_scoring, home_conceding, away_conceding,
        expected_home, expected_away,
    )
    if any(value is None for value in required):
        return None
    production_logit = _logit(baseline)
    poisson_logit = _logit(poisson)
    if production_logit is None or poisson_logit is None:
        return None

    values = {
        "production_logit": production_logit,
        "poisson_logit": poisson_logit,
        "home_btts_rate": home_btts,
        "away_btts_rate": away_btts,
        "league_btts_rate": league_btts,
        "home_scoring_rate": 1.0 - home_scoring,
        "away_scoring_rate": 1.0 - away_scoring,
        "home_conceding_rate": 1.0 - home_conceding,
        "away_conceding_rate": 1.0 - away_conceding,
        "expected_home_goals": expected_home,
        "expected_away_goals": expected_away,
        "goal_total": expected_home + expected_away,
    }
    vector = [values[key] for key in BTTS_KEYS]
    return vector if all(math.isfinite(x) for x in vector) else None


def extract_straight_features(prediction):
    if not isinstance(prediction, dict) or prediction.get("status") != "ESTIMATED":
        return None
    outcome = prediction.get("matchOutcomeProbabilities") or {}
    form = prediction.get("form") or {}
    home, away = form.get("home"), form.get("away")
    home_p = _required_number(outcome, "homeWin", minimum=0.0, maximum=1.0)
    away_p = _required_number(outcome, "awayWin", minimum=0.0, maximum=1.0)
    draw_p = _required_number(outcome, "draw", minimum=0.0, maximum=1.0)
    if any(value is None for value in (home_p, away_p, draw_p)):
        return None
    # The 1X2 probabilities must describe one coherent mutually-exclusive vector.
    if abs((home_p + draw_p + away_p) - 1.0) > 0.001:
        return None

    home_favourite = home_p >= away_p
    favourite = home_p if home_favourite else away_p
    favourite_form = home if home_favourite else away
    opponent_form = away if home_favourite else home
    goals = prediction.get("expectedGoals") or {}
    league = prediction.get("leagueBaseline") or {}
    home_goals = _required_number(goals, "home", minimum=0.0)
    away_goals = _required_number(goals, "away", minimum=0.0)
    favourite_attack = _required_number(favourite_form, "goalsForAvg", minimum=0.0)
    favourite_clean_sheet = _rate(favourite_form, "cleanSheetRate")
    opponent_attack = _required_number(opponent_form, "goalsForAvg", minimum=0.0)
    opponent_clean_sheet = _rate(opponent_form, "cleanSheetRate")
    league_home = _rate(league, "homeWinRate")
    league_away = _rate(league, "awayWinRate")
    required = (
        home_goals, away_goals, favourite_attack, favourite_clean_sheet,
        opponent_attack, opponent_clean_sheet, league_home, league_away,
    )
    if any(value is None for value in required):
        return None

    goal_diff = home_goals - away_goals
    signed_diff = goal_diff if home_favourite else -goal_diff
    favourite_logit = _logit(favourite)
    if favourite_logit is None:
        return None
    values = {
        "favourite_logit": favourite_logit,
        "home_win_probability": home_p,
        "away_win_probability": away_p,
        "draw_probability": draw_p,
        "expected_goal_difference": signed_diff,
        "absolute_goal_difference": abs(goal_diff),
        "favourite_attack_rate": favourite_attack,
        "favourite_defence_weakness": 1.0 - favourite_clean_sheet,
        "opponent_attack_rate": opponent_attack,
        "opponent_defence_weakness": 1.0 - opponent_clean_sheet,
        "league_home_win_rate": league_home,
        "league_away_win_rate": league_away,
    }
    vector = [values[key] for key in STRAIGHT_KEYS]
    return (vector, "HOME" if home_favourite else "AWAY") if all(math.isfinite(x) for x in vector) else None


def _sigmoid(value):
    if value >= 0:
        z = math.exp(-min(value, 700.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(value, -700.0))
    return z / (1.0 + z)


def _fit(rows, width, regularization=REGULARIZATION, iterations=1000, learning_rate=0.06):
    if len(rows) < 2 or len({y for _, y in rows}) < 2:
        return None
    means = [sum(x[j] for x, _ in rows) / len(rows) for j in range(width)]
    scales = []
    for j in range(width):
        variance = sum((x[j] - means[j]) ** 2 for x, _ in rows) / len(rows)
        scales.append(math.sqrt(variance) if variance > 1e-12 else 1.0)
    matrix = [[(x[j] - means[j]) / scales[j] for j in range(width)] for x, _ in rows]
    weights = [0.0] * (width + 1)
    for _ in range(iterations):
        gradients = [0.0] * (width + 1)
        for vector, (_, label) in zip(matrix, rows):
            error = _sigmoid(weights[0] + sum(weights[j + 1] * vector[j] for j in range(width))) - label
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
    return means, scales, weights


def _predict(model, vector):
    if model is None:
        return None
    means, scales, weights = model
    standardized = [(vector[j] - means[j]) / scales[j] for j in range(len(vector))]
    value = _sigmoid(weights[0] + sum(weights[j + 1] * standardized[j] for j in range(len(vector))))
    return value if math.isfinite(value) else None


def _metrics(rows):
    if not rows:
        return {"observations": 0, "brier": None, "logLoss": None, "ece": None}
    n = len(rows)
    brier = sum((p-y)**2 for p,y in rows) / n
    logloss = -sum(y*math.log(max(EPSILON,p))+(1-y)*math.log(max(EPSILON,1-p)) for p,y in rows) / n
    bins = [[] for _ in range(10)]
    for p,y in rows:
        bins[min(9, int(p*10))].append((p,y))
    ece = sum(len(b)/n * abs(sum(p for p,_ in b)/len(b)-sum(y for _,y in b)/len(b)) for b in bins if b)
    ordered = sorted(rows, key=lambda item: item[0])
    frequency_count = min(10, n)
    frequency_bins = [
        ordered[(index * n) // frequency_count:((index + 1) * n) // frequency_count]
        for index in range(frequency_count)
    ]
    frequency_gaps = [
        abs(sum(p for p,_ in bucket)/len(bucket)-sum(y for _,y in bucket)/len(bucket))
        for bucket in frequency_bins if bucket
    ]
    frequency_ece = sum(
        len(bucket)/n * gap for bucket, gap in zip(frequency_bins, frequency_gaps)
    )
    return {
        "observations": n, "brier": round(brier, 6), "logLoss": round(logloss, 6),
        "ece": round(ece, 6), "equalFrequencyEce": round(frequency_ece, 6),
        "equalFrequencyMaxGap": round(max(frequency_gaps), 6) if frequency_gaps else None,
    }


def evaluate_market_challenger(dated_rows, feature_keys, threshold=THRESHOLD,
                               minimum_training=MIN_TRAINING, minimum_validation=MIN_VALIDATION):
    """Rows are (date, features, production_probability, binary_outcome)."""
    valid = []
    for row in dated_rows:
        if not isinstance(row, (tuple,list)) or len(row) != 4:
            continue
        when, features, baseline, outcome = row
        if isinstance(when, datetime):
            day = when.date()
        elif isinstance(when, date):
            day = when
        else:
            continue
        if (not isinstance(features,(tuple,list)) or len(features)!=len(feature_keys)
                or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in features)
                or isinstance(baseline,bool) or not isinstance(baseline,(int,float))
                or not math.isfinite(baseline) or not 0 <= baseline <= 1
                or isinstance(outcome,bool) or outcome not in (0,1)):
            continue
        valid.append((day,list(features),float(baseline),int(outcome)))
    valid.sort(key=lambda r:r[0])
    dates=sorted({r[0] for r in valid})
    if len(dates)<10:
        return {"status":"INSUFFICIENT_DATES","observations":len(valid),"activationAllowed":False}
    cutoff=dates[max(1,min(len(dates)-1,int(len(dates)*0.8)))]
    training=[r for r in valid if r[0]<cutoff]
    holdout=[r for r in valid if r[0]>=cutoff]
    train_dates=sorted({r[0] for r in training})
    folds=[]
    for start_fraction,end_fraction in ((0.50,0.70),(0.70,0.85),(0.85,1.0)):
        fit_end=max(1,min(len(train_dates)-1,int(len(train_dates)*start_fraction)))
        val_end=min(len(train_dates),max(fit_end+1,int(len(train_dates)*end_fraction)))
        fit=[r for r in training if r[0]<train_dates[fit_end]]
        validation=[r for r in training if train_dates[fit_end]<=r[0] and (val_end==len(train_dates) or r[0]<train_dates[val_end])]
        if len(fit)<minimum_training or len(validation)<minimum_validation:
            continue
        model=_fit([(r[1],r[3]) for r in fit],len(feature_keys))
        candidate=[(_predict(model,r[1]),r[3]) for r in validation]
        candidate=[(p,y) for p,y in candidate if p is not None]
        if len(candidate)!=len(validation):
            continue
        base=[(r[2],r[3]) for r in validation]
        cohort=[(r[2],p,y) for r,(p,y) in zip(validation,candidate) if p>=threshold]
        gain=(sum((b-y)**2-(p-y)**2 for b,p,y in cohort)/len(cohort)) if len(cohort)>=minimum_validation else None
        cm,bm=_metrics(candidate),_metrics(base)
        calibration_non_inferior = (
            cm["ece"] <= bm["ece"] + 0.02
            and cm["equalFrequencyEce"] <= bm["equalFrequencyEce"] + 0.02
            and cm["equalFrequencyMaxGap"] <= bm["equalFrequencyMaxGap"] + 0.05
        )
        folds.append({"fitObservations":len(fit),"validationObservations":len(validation),
                      "candidate":cm,"baseline":bm,"calibrationNonInferior":calibration_non_inferior,
                      "thresholdObservations":len(cohort),
                      "thresholdBrierImprovement":round(gain,6) if gain is not None else None})
    fold_passes=sum(f["candidate"]["brier"]<f["baseline"]["brier"] and f["candidate"]["logLoss"]<f["baseline"]["logLoss"] for f in folds)
    threshold_passes=sum(f["thresholdObservations"]>=minimum_validation and f["thresholdBrierImprovement"] is not None and f["thresholdBrierImprovement"]>0 for f in folds)
    inner_ok=(
        len(folds)==3 and fold_passes>=2 and threshold_passes>=2
        and all(f["calibrationNonInferior"] for f in folds)
    )
    report={"status":"NO_ROBUST_INNER_CANDIDATE","method":"fixed ridge-logistic prior-only features; three chronological folds; untouched final 20% holdout",
            "observations":len(valid),"trainingObservations":len(training),"outerHoldoutObservations":len(holdout),
            "outerHoldoutCutoff":cutoff.isoformat(),"innerFolds":folds,"innerFoldCount":len(folds),
            "innerImprovingFolds":fold_passes,"innerThresholdImprovingFolds":threshold_passes,
            "outerHoldoutUsedForSelection":False,"activationAllowed":False}
    if not inner_ok:
        return report
    model=_fit([(r[1],r[3]) for r in training],len(feature_keys))
    candidate=[(_predict(model,r[1]),r[3]) for r in holdout]
    candidate=[(p,y) for p,y in candidate if p is not None]
    baseline=[(r[2],r[3]) for r in holdout]
    threshold_rows=[(r[2],p,y) for r,(p,y) in zip(holdout,candidate) if p>=threshold]
    cm,bm=_metrics(candidate),_metrics(baseline)
    threshold_gain=(sum((b-y)**2-(p-y)**2 for b,p,y in threshold_rows)/len(threshold_rows)) if len(threshold_rows)>=minimum_validation else None
    confirmed=(len(candidate)==len(holdout) and len(holdout)>=minimum_validation
               and cm["brier"]<bm["brier"] and cm["logLoss"]<bm["logLoss"]
               and cm["ece"]<=bm["ece"]+0.02
               and cm["equalFrequencyEce"]<=bm["equalFrequencyEce"]+0.02
               and cm["equalFrequencyMaxGap"]<=bm["equalFrequencyMaxGap"]+0.05
               and threshold_gain is not None and threshold_gain>0
               and len(threshold_rows)>=minimum_validation)
    report.update({"status":"DIAGNOSTIC_CANDIDATE_SURVIVED_OUTER" if confirmed else "CANDIDATE_NOT_CONFIRMED_ON_OUTER_HOLDOUT",
                   "outerHoldout":{"candidate":cm,"baseline":bm,"thresholdObservations":len(threshold_rows),
                                   "thresholdBrierImprovement":round(threshold_gain,6) if threshold_gain is not None else None},
                   "activationAllowed":False})
    return report
