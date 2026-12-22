"""Diagnostic-only Dixon-Coles scoreline-dependence challenger.

The existing engine assumes independent home/away Poisson scores. This module
fits a league-level low-score dependence parameter using prior results only,
then applies the Dixon-Coles tau correction to the fixture score matrix.
It never changes production probabilities or approval state.
"""
import math

RHO_GRID = tuple(-0.15 + i * 0.005 for i in range(61))
MIN_LEAGUE_MATCHES = 80
EPSILON = 1e-12


def _valid(row):
    return (
        isinstance(row, dict)
        and row.get("status") in {"FT", "AET", "PEN"}
        and isinstance(row.get("homeGoals"), int) and not isinstance(row.get("homeGoals"), bool)
        and isinstance(row.get("awayGoals"), int) and not isinstance(row.get("awayGoals"), bool)
        and row["homeGoals"] >= 0 and row["awayGoals"] >= 0
    )


def _poisson_pmf(k, lam):
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1))


def _tau(home_goals, away_goals, home_lambda, away_lambda, rho):
    if home_goals == 0 and away_goals == 0:
        return 1.0 - home_lambda * away_lambda * rho
    if home_goals == 0 and away_goals == 1:
        return 1.0 + home_lambda * rho
    if home_goals == 1 and away_goals == 0:
        return 1.0 + away_lambda * rho
    if home_goals == 1 and away_goals == 1:
        return 1.0 - rho
    return 1.0


def fit_league_rho(history, league_id=None, league_name=None):
    """Estimate rho from prior league scorelines using sufficient statistics.

    The low-score correction depends on four scoreline counts and the two
    league goal means. Aggregate once, then evaluate the rho grid without
    rescanning every historical match for every candidate.
    """
    league_key = str(league_id) if league_id is not None else None
    rows = [
        r for r in history if _valid(r) and (
            (league_key is not None and str(r.get("leagueId")) == league_key)
            or (league_key is None and league_name and r.get("league") == league_name)
        )
    ]
    observations = len(rows)
    if observations < MIN_LEAGUE_MATCHES:
        return {"rho": 0.0, "observations": observations, "status": "INSUFFICIENT_LEAGUE_SAMPLE"}

    home_total = sum(r["homeGoals"] for r in rows)
    away_total = sum(r["awayGoals"] for r in rows)
    home_mean = home_total / observations
    away_mean = away_total / observations
    if home_mean <= 0 or away_mean <= 0:
        return {"rho": 0.0, "observations": observations, "status": "INVALID_LEAGUE_GOAL_MEAN"}

    low_score_counts = {
        (0, 0): 0,
        (0, 1): 0,
        (1, 0): 0,
        (1, 1): 0,
    }
    for row in rows:
        score = (row["homeGoals"], row["awayGoals"])
        if score in low_score_counts:
            low_score_counts[score] += 1

    best_likelihood, best_rho = float("-inf"), 0.0
    for rho in RHO_GRID:
        tau00 = 1.0 - home_mean * away_mean * rho
        tau01 = 1.0 + home_mean * rho
        tau10 = 1.0 + away_mean * rho
        tau11 = 1.0 - rho
        taus = (tau00, tau01, tau10, tau11)
        if any(tau <= 0 for tau in taus):
            continue
        likelihood = (
            low_score_counts[(0, 0)] * math.log(tau00)
            + low_score_counts[(0, 1)] * math.log(tau01)
            + low_score_counts[(1, 0)] * math.log(tau10)
            + low_score_counts[(1, 1)] * math.log(tau11)
        )
        if likelihood > best_likelihood:
            best_likelihood, best_rho = likelihood, rho
    return {"rho": best_rho, "observations": observations, "status": "FITTED"}


def scoreline_probabilities(home_lambda, away_lambda, rho):
    """Return normalized score matrix and coherent BTTS/home/draw/away probabilities."""
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           for v in (home_lambda, away_lambda, rho)):
        raise ValueError("Scoreline inputs must be finite numbers.")
    if home_lambda <= 0 or away_lambda <= 0 or not -0.15 <= rho <= 0.15:
        raise ValueError("Scoreline inputs are outside the supported range.")
    # Dixon-Coles tau factors must remain positive for all four corrected
    # low-score cells. League-fitted rho can be too large for an individual
    # fixture with unusually high lambdas, so constrain only the applied value.
    lower_rho = max(-0.15, -(1.0 - EPSILON) / home_lambda,
                    -(1.0 - EPSILON) / away_lambda)
    upper_rho = min(0.15, (1.0 - EPSILON) / (home_lambda * away_lambda))
    applied_rho = min(upper_rho, max(lower_rho, rho))
    maximum = max(12, int(max(home_lambda, away_lambda) + 10 * math.sqrt(max(home_lambda, away_lambda)) + 8))
    cells = []
    total = 0.0
    for hg in range(maximum + 1):
        ph = _poisson_pmf(hg, home_lambda)
        for ag in range(maximum + 1):
            value = ph * _poisson_pmf(ag, away_lambda) * _tau(hg, ag, home_lambda, away_lambda, applied_rho)
            if value < 0:
                raise ValueError("Dixon-Coles correction produced negative score mass.")
            cells.append((hg, ag, value))
            total += value
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Invalid scoreline probability mass.")
    btts = home = draw = away = 0.0
    for hg, ag, value in cells:
        p = value / total
        if hg > 0 and ag > 0:
            btts += p
        if hg > ag:
            home += p
        elif hg == ag:
            draw += p
        else:
            away += p
    return {"btts": btts, "homeWin": home, "draw": draw, "awayWin": away,
            "sum": home + draw + away, "rhoApplied": applied_rho}


def evaluate_scoreline_challenger(rows, threshold=0.70, minimum=100):
    """Evaluate (date, candidate, baseline, outcome) rows on a chronological holdout."""
    valid = sorted((r for r in rows if isinstance(r, (tuple, list)) and len(r) == 4
                    and isinstance(r[1], (int, float)) and math.isfinite(r[1])
                    and isinstance(r[2], (int, float)) and math.isfinite(r[2])
                    and r[1] >= 0 and r[1] <= 1 and r[2] >= 0 and r[2] <= 1
                    and r[3] in (0, 1) and not isinstance(r[3], bool)), key=lambda r: r[0])
    dates = sorted({r[0] for r in valid})
    if len(dates) < 10:
        return {"status": "INSUFFICIENT_DATES", "observations": len(valid), "activationAllowed": False}
    cutoff = dates[max(1, min(len(dates) - 1, int(len(dates) * 0.8)))]
    holdout = [r for r in valid if r[0] >= cutoff]
    if len(holdout) < minimum:
        return {"status": "INSUFFICIENT_HOLDOUT", "observations": len(valid),
                "holdoutObservations": len(holdout), "activationAllowed": False}
    training = [r for r in valid if r[0] < cutoff]
    training_rate = sum(r[3] for r in training) / len(training) if training else None

    def metrics(values, reference_rate=None):
        n = len(values)
        brier = sum((p-y)**2 for p,y in values)/n
        loss = -sum(y*math.log(max(EPSILON,p))+(1-y)*math.log(max(EPSILON,1-p)) for p,y in values)/n
        bins = [[] for _ in range(10)]
        for probability, outcome in values:
            bins[min(9, int(probability * 10))].append((probability, outcome))
        ece = mce = 0.0
        for bucket in bins:
            if not bucket:
                continue
            mean_p = sum(p for p,_ in bucket) / len(bucket)
            observed = sum(y for _,y in bucket) / len(bucket)
            gap = abs(mean_p - observed)
            ece += len(bucket) / n * gap
            mce = max(mce, gap)
        result = {"observations": n, "brier": round(brier, 6), "logLoss": round(loss, 6),
                  "ece10": round(ece, 6), "mce10": round(mce, 6)}
        if reference_rate is not None:
            reference_brier = sum((reference_rate-y)**2 for _,y in values) / n
            result["trainingBaseRate"] = round(reference_rate, 6)
            result["brierSkillVsTrainingBaseRate"] = (
                round(1 - brier / reference_brier, 6) if reference_brier > 0 else None
            )
        return result

    candidate = [(r[1], r[3]) for r in holdout]
    baseline = [(r[2], r[3]) for r in holdout]
    selected = [(r[1], r[2], r[3]) for r in holdout if r[1] >= threshold]
    improvement = (sum((b-y)**2-(p-y)**2 for p,b,y in selected)/len(selected)
                   if len(selected) >= minimum else None)
    cm = metrics(candidate, training_rate)
    bm = metrics(baseline, training_rate)
    skill = cm.get("brierSkillVsTrainingBaseRate")
    passed = (
        cm["brier"] < bm["brier"]
        and cm["logLoss"] < bm["logLoss"]
        and skill is not None and skill > 0
        # A challenger must not buy a lower aggregate loss with worse
        # probability calibration on the same unseen holdout.
        and cm["ece10"] <= bm["ece10"]
        and improvement is not None and improvement > 0
    )
    return {"status": "DIAGNOSTIC_CANDIDATE_SURVIVED_OUTER" if passed else "CANDIDATE_NOT_CONFIRMED_ON_OUTER_HOLDOUT",
            "method": "prior-only league Dixon-Coles low-score dependence correction",
            "observations": len(valid), "trainingObservations": len(training),
            "outerHoldoutObservations": len(holdout),
            "outerHoldoutCutoff": cutoff.isoformat() if hasattr(cutoff, "isoformat") else str(cutoff),
            "candidate": cm, "baseline": bm, "threshold": threshold,
            "thresholdObservations": len(selected),
            "minimumThresholdObservations": minimum,
            "thresholdBrierImprovement": round(improvement, 6) if improvement is not None else None,
            "outerHoldoutUsedForSelection": False, "activationAllowed": False}
