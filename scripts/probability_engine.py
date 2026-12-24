#!/usr/bin/env python3
"""Experimental Poisson estimates with version-matched chronological calibration.

Calibration is fitted only on earlier historical observations. Missing or stale
calibration is reported explicitly; no market activates without human approval.
"""
import json
import math
from datetime import datetime, timezone
from pathlib import Path

try:
    from .market_activation import MODEL_VERSION, load_activation_state, market_is_approved
    from .match_intelligence import team_profile, league_baseline, head_to_head, enrichment_availability, extract_xg, elo_ratings
except ImportError:
    from market_activation import MODEL_VERSION, load_activation_state, market_is_approved
    from match_intelligence import team_profile, league_baseline, head_to_head, enrichment_availability, extract_xg, elo_ratings

THRESHOLDS = {
    "over_1_5": 0.80,
    "over_2_5": 0.75,
    "under_2_5": 0.75,
    "under_3_5": 0.75,
    "under_4_5": 0.80,
    "either_team_to_score": 0.80,
    "home_team_to_score": 0.80,
    "away_team_to_score": 0.80,
    "btts": 0.75,
    "btts_no": 0.75,
    "home_win": 0.75,
    "away_win": 0.75,
    "draw": 0.75,
    "double_chance": 0.80,
    "straight_win": 0.75,
}
MIN_MATCHES = 5
FORM_WINDOW = 8
VENUE_WINDOW = 5
ELO_BLEND_WEIGHT = 0.35
FINISHED_STATUSES = {"FT", "AET", "PEN"}
PREMATCH_STATUSES = {"NS", "TBD"}
POISSON_TAIL_TOLERANCE = 1e-12


def _logit(probability):
    value = min(1 - 1e-9, max(1e-9, float(probability)))
    return math.log(value / (1 - value))


def _sigmoid(value):
    if value >= 0:
        z = math.exp(-value)
        return 1 / (1 + z)
    z = math.exp(value)
    return z / (1 + z)


def _calibration_for_market(calibration_report, market):
    if not isinstance(calibration_report, dict):
        return None, "CALIBRATION_REPORT_MISSING"
    if calibration_report.get("modelVersion") != MODEL_VERSION:
        return None, "CALIBRATION_MODEL_VERSION_MISMATCH"
    row = (
        ((calibration_report.get("recentChronologicalHoldout") or {}).get("markets") or {}).get(market)
        or {}
    )
    method = row.get("calibrationMethod")
    if not isinstance(method, dict):
        return None, str(method or "IDENTITY_CALIBRATION_UNAVAILABLE")
    if method.get("selection") != "CHRONOLOGICALLY_VALIDATED_PLATT":
        return None, str(method.get("selection") or "IDENTITY_CALIBRATION_NOT_SELECTED")
    if not all(isinstance(method.get(k), (int, float)) for k in ("intercept", "slope", "strength")):
        return None, "IDENTITY_CALIBRATION_PARAMETERS_INVALID"
    return method, "CHRONOLOGICALLY_VALIDATED_PLATT"


def _calibrate_probability(probability, scaler):
    if not isinstance(scaler, dict):
        return min(1.0, max(0.0, float(probability))), False
    strength = max(0.0, min(1.0, float(scaler.get("strength", 1.0))))
    raw_logit = _logit(probability)
    calibrated_logit = float(scaler["intercept"]) + float(scaler["slope"]) * raw_logit
    blended_logit = raw_logit + strength * (calibrated_logit - raw_logit)
    return min(1.0, max(0.0, _sigmoid(blended_logit))), strength > 0


def valid_result(match):
    return (
        match.get("status") in FINISHED_STATUSES
        and isinstance(match.get("homeGoals"), int) and not isinstance(match.get("homeGoals"), bool)
        and isinstance(match.get("awayGoals"), int) and not isinstance(match.get("awayGoals"), bool)
        and isinstance(match.get("home"), str)
        and isinstance(match.get("away"), str)
        and match["home"] != match["away"]
        and match["homeGoals"] >= 0
        and match["awayGoals"] >= 0
    )


def _recency_key(match):
    timestamp = match.get("timestamp")
    if isinstance(timestamp, (int, float)) and not isinstance(timestamp, bool):
        return float(timestamp)
    value = match.get("date")
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.timestamp()
        except ValueError:
            pass
    return float("-inf")


def is_upcoming_fixture(fixture, now_timestamp=None):
    """Fail closed for stale NS/TBD fixtures using the provider's kickoff epoch."""
    if not isinstance(fixture, dict) or fixture.get("status") not in PREMATCH_STATUSES:
        return False
    timestamp = fixture.get("timestamp")
    if not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool) or not math.isfinite(timestamp):
        timestamp = _recency_key(fixture)
    if timestamp == float("-inf"):
        return False
    if now_timestamp is None:
        now_timestamp = datetime.now(timezone.utc).timestamp()
    if not isinstance(now_timestamp, (int, float)) or isinstance(now_timestamp, bool) or not math.isfinite(now_timestamp):
        raise ValueError("now_timestamp must be a finite Unix timestamp.")
    return float(timestamp) > float(now_timestamp)


def team_matches(history, team, venue=None, team_id=None):
    found = []
    for match in history:
        if not valid_result(match):
            continue
        home_match = (match.get("homeId") == team_id if team_id is not None and match.get("homeId") is not None else match["home"] == team)
        away_match = (match.get("awayId") == team_id if team_id is not None and match.get("awayId") is not None else match["away"] == team)
        if home_match and venue in (None, "home"):
            found.append((match["homeGoals"], match["awayGoals"], "home", _recency_key(match)))
        elif away_match and venue in (None, "away"):
            found.append((match["awayGoals"], match["homeGoals"], "away", _recency_key(match)))
    return [item[:3] for item in sorted(found, key=lambda item: item[3])]


def smoothed_rate(matches, predicate):
    successes = sum(bool(predicate(item)) for item in matches)
    return (successes + 1) / (len(matches) + 2)


def mean(values):
    return sum(values) / len(values) if values else 0.0


def _shrunk_average(values, prior_mean, prior_matches=4):
    """Shrink small samples toward a competition scoring baseline."""
    if not values:
        return float(prior_mean)
    return (sum(values) + prior_matches * prior_mean) / (len(values) + prior_matches)


def _scoring_probability(poisson_probability, matches, league_rate, prior_matches=4):
    """Blend goal-model probability with a venue-specific, league-shrunk scoring rate."""
    if not matches:
        return max(0.0, min(1.0, poisson_probability))
    league_prior = 0.5 if league_rate is None else max(0.05, min(0.95, league_rate))
    scored = sum(goals_for > 0 for goals_for, _, _ in matches)
    posterior = (scored + prior_matches * league_prior) / (len(matches) + prior_matches)
    return max(0.0, min(1.0, 0.65 * poisson_probability + 0.35 * posterior))


def poisson_probabilities(lam):
    """Return a Poisson distribution with its omitted tail below tolerance.

    A fixed ten-goal cutoff can discard meaningful probability mass for
    high-scoring fixtures and then distort every remaining score probability
    when the truncated values are renormalized.
    """
    if not math.isfinite(lam) or lam < 0:
        raise ValueError("Poisson lambda must be a finite non-negative number.")
    if lam == 0:
        return [1.0]
    probs = [math.exp(-lam)]
    cumulative = probs[0]
    goals = 0
    while 1.0 - cumulative > POISSON_TAIL_TOLERANCE:
        goals += 1
        probs.append(probs[-1] * lam / goals)
        cumulative += probs[-1]
        if goals >= 1000:
            raise ValueError("Poisson tail did not converge within the safety limit.")
    total = sum(probs)
    return [p / total for p in probs]


def _team_goal_observations(history, team, venue=None, team_id=None):
    """Return chronological team goal observations with source timestamps."""
    rows = []
    for match in history:
        if not valid_result(match):
            continue
        is_home = (match.get("homeId") == team_id if team_id is not None and match.get("homeId") is not None else match["home"] == team)
        is_away = (match.get("awayId") == team_id if team_id is not None and match.get("awayId") is not None else match["away"] == team)
        if is_home and venue in (None, "home"):
            rows.append((match["homeGoals"], match["awayGoals"], _recency_key(match)))
        elif is_away and venue in (None, "away"):
            rows.append((match["awayGoals"], match["homeGoals"], _recency_key(match)))
    return sorted(rows, key=lambda item: item[2])


def _recency_weighted_average(observations, prior_mean, prior_matches=4, reference_timestamp=None, half_life_days=120):
    """Shrink recency-weighted goal rates toward a league prior."""
    if not observations:
        return float(prior_mean)
    half_life_seconds = max(1.0, float(half_life_days) * 86400.0)
    weighted_total = 0.0
    weight_total = 0.0
    for value, _opponent, timestamp in observations:
        if reference_timestamp is None or timestamp == float("-inf") or reference_timestamp == float("-inf"):
            weight = 1.0
        else:
            age_seconds = max(0.0, float(reference_timestamp) - float(timestamp))
            weight = 0.5 ** (age_seconds / half_life_seconds)
        weighted_total += float(value) * weight
        weight_total += weight
    prior_weight = max(0.0, float(prior_matches))
    return (weighted_total + prior_weight * float(prior_mean)) / (weight_total + prior_weight)


def _recency_weighted_binary_rate(observations, predicate, prior_rate=0.5, prior_weight=2.0, reference_timestamp=None, half_life_days=120):
    """Estimate a binary rate with exponential time decay and explicit prior."""
    half_life_seconds = max(1.0, float(half_life_days) * 86400.0)
    successes = 0.0
    weight_total = 0.0
    for goals_for, goals_against, timestamp in observations:
        if reference_timestamp is None or timestamp == float("-inf") or reference_timestamp == float("-inf"):
            weight = 1.0
        else:
            age_seconds = max(0.0, float(reference_timestamp) - float(timestamp))
            weight = 0.5 ** (age_seconds / half_life_seconds)
        successes += weight * bool(predicate(goals_for, goals_against))
        weight_total += weight
    prior = max(0.0, float(prior_weight))
    return (successes + prior * float(prior_rate)) / (weight_total + prior) if weight_total + prior else float(prior_rate)

def estimate_fixture(fixture, history, enrichment=None, use_market_priors=True, use_elo=True, activation=None, approval_report=None, calibration_report=None, use_outcome_market_priors=None, use_btts_team_form=False, use_recency_weighting=False):
    # Keep goal/BTTS priors independently configurable from match-result priors.
    # When omitted, preserve the legacy behavior for existing callers.
    if use_outcome_market_priors is None:
        use_outcome_market_priors = use_market_priors
    home, away = fixture.get("home"), fixture.get("away")
    if not home or not away:
        return {"status": "INSUFFICIENT_DATA", "markets": {}}

    # Enforce a fixture-specific information cutoff at the model boundary.
    # Backtests already pass a prior-only window, but every caller (including
    # live prediction generation) must be protected from future-result leakage.
    fixture_time = _recency_key(fixture)
    if fixture_time != float("-inf"):
        history = [
            row for row in history
            if _recency_key(row) < fixture_time
        ]

    home_id, away_id = fixture.get("homeId"), fixture.get("awayId")
    # Use the most recent eight matches overall and the most recent five
    # relevant venue matches, preventing older results from dominating form.
    home_form = team_matches(history, home, team_id=home_id)[-FORM_WINDOW:]
    away_form = team_matches(history, away, team_id=away_id)[-FORM_WINDOW:]
    home_at_home = team_matches(history, home, "home", home_id)[-VENUE_WINDOW:]
    away_away = team_matches(history, away, "away", away_id)[-VENUE_WINDOW:]
    if min(len(home_form), len(away_form)) < MIN_MATCHES:
        return {
            "status": "INSUFFICIENT_DATA",
            "sample": {"home": len(home_form), "away": len(away_form)},
            "markets": {},
        }

    # Model attack and defensive weakness relative to league venue averages.
    # Small venue samples are shrunk toward the relevant league baseline.
    league = league_baseline(history, fixture.get("leagueId"), fixture.get("league"))
    valid_history = [row for row in history if valid_result(row)]
    if league.get("matches", 0):
        league_home_avg = league["homeGoalsPerMatch"]
        league_away_avg = league["awayGoalsPerMatch"]
        league_prior_source = "competition"
    elif valid_history:
        league_home_avg = mean([row["homeGoals"] for row in valid_history])
        league_away_avg = mean([row["awayGoals"] for row in valid_history])
        league_prior_source = "global_history_fallback"
    else:
        return {"status": "INSUFFICIENT_DATA", "markets": {}}

    if league_home_avg <= 0 or league_away_avg <= 0:
        return {"status": "INSUFFICIENT_DATA", "markets": {}}

    home_attack_sample = [x[0] for x in (home_at_home or home_form)]
    away_defence_sample = [x[1] for x in (away_away or away_form)]
    away_attack_sample = [x[0] for x in (away_away or away_form)]
    home_defence_sample = [x[1] for x in (home_at_home or home_form)]

    home_attack = _shrunk_average(home_attack_sample, league_home_avg)
    away_defence = _shrunk_average(away_defence_sample, league_home_avg)
    away_attack = _shrunk_average(away_attack_sample, league_away_avg)
    home_defence = _shrunk_average(home_defence_sample, league_away_avg)
    recency_samples = {}
    if use_recency_weighting:
        home_venue_rows = _team_goal_observations(history, home, "home", home_id)
        away_venue_rows = _team_goal_observations(history, away, "away", away_id)
        home_rows = home_venue_rows[-VENUE_WINDOW:] if home_venue_rows else _team_goal_observations(history, home, None, home_id)[-FORM_WINDOW:]
        away_rows = away_venue_rows[-VENUE_WINDOW:] if away_venue_rows else _team_goal_observations(history, away, None, away_id)[-FORM_WINDOW:]
        home_attack = _recency_weighted_average(home_rows, league_home_avg, reference_timestamp=fixture_time)
        away_defence = _recency_weighted_average(away_rows, league_home_avg, reference_timestamp=fixture_time)
        away_attack = _recency_weighted_average(away_rows, league_away_avg, reference_timestamp=fixture_time)
        home_defence = _recency_weighted_average(home_rows, league_away_avg, reference_timestamp=fixture_time)
        recency_samples = {"home": len(home_rows), "away": len(away_rows), "halfLifeDays": 120}

    home_lambda = max(0.05, min(5.0, home_attack * away_defence / league_home_avg))
    away_lambda = max(0.05, min(5.0, away_attack * home_defence / league_away_avg))
    hp = poisson_probabilities(home_lambda)
    ap = poisson_probabilities(away_lambda)

    raw_home_win = sum(hp[i] * ap[j] for i in range(len(hp)) for j in range(len(ap)) if i > j)
    raw_draw_probability = sum(hp[i] * ap[i] for i in range(min(len(hp), len(ap))))
    raw_away_win = sum(hp[i] * ap[j] for i in range(len(hp)) for j in range(len(ap)) if i < j)

    # Shrink extreme match-outcome and BTTS estimates toward observed league
    # base rates. This is a prior, not a replacement for the team-level model.
    form_evidence = min(len(home_form), len(away_form))
    prior_evidence = min(4.0, float(league.get("matches", 0) or len(valid_history)))
    outcome_prior_evidence = min(8.0, float(league.get("matches", 0) or len(valid_history)))
    if league.get("matches", 0):
        prior_home_win = league["homeWinRate"]
        prior_draw = league["drawRate"]
        prior_away_win = league["awayWinRate"]
        prior_btts = league["bttsRate"]
    else:
        history_count = len(valid_history)
        prior_home_win = sum(row["homeGoals"] > row["awayGoals"] for row in valid_history) / history_count
        prior_draw = sum(row["homeGoals"] == row["awayGoals"] for row in valid_history) / history_count
        prior_away_win = sum(row["homeGoals"] < row["awayGoals"] for row in valid_history) / history_count
        prior_btts = sum(row["homeGoals"] > 0 and row["awayGoals"] > 0 for row in valid_history) / history_count
    denominator = form_evidence + prior_evidence
    outcome_denominator = form_evidence + outcome_prior_evidence
    if use_outcome_market_priors:
        home_win = (raw_home_win * form_evidence + prior_home_win * outcome_prior_evidence) / outcome_denominator
        draw_probability = (raw_draw_probability * form_evidence + prior_draw * outcome_prior_evidence) / outcome_denominator
        away_win = (raw_away_win * form_evidence + prior_away_win * outcome_prior_evidence) / outcome_denominator
    else:
        home_win, draw_probability, away_win = raw_home_win, raw_draw_probability, raw_away_win

    # Score probabilities combine the Poisson goal estimate with each side's
    # actual scoring frequency at the relevant venue, shrunk toward league rates.
    home_scoring_sample = home_at_home or home_form
    away_scoring_sample = away_away or away_form
    poisson_home_score = 1 - hp[0]
    poisson_away_score = 1 - ap[0]
    home_team_to_score = _scoring_probability(
        poisson_home_score, home_scoring_sample, league.get("homeScoringRate")
    )
    away_team_to_score = _scoring_probability(
        poisson_away_score, away_scoring_sample, league.get("awayScoringRate")
    )
    p_home_blank = 1 - home_team_to_score
    p_away_blank = 1 - away_team_to_score
    # Either Team to Score: at least one of the two teams scores one or more goals.
    either_team_to_score = 1 - (p_home_blank * p_away_blank)
    # BTTS must come from the same joint scoreline distribution used by
    # the goal model. Venue-adjusted marginal Team-to-Score probabilities are
    # intentionally not multiplied here: doing so mixes two different models
    # and can distort the joint event probability.
    raw_btts = sum(
        hp[i] * ap[j]
        for i in range(1, len(hp))
        for j in range(1, len(ap))
    )
    home_btts_rate = smoothed_rate(home_form, lambda item: item[0] > 0 and item[1] > 0)
    away_btts_rate = smoothed_rate(away_form, lambda item: item[0] > 0 and item[1] > 0)
    team_btts_form_rate = (home_btts_rate + away_btts_rate) / 2
    if use_recency_weighting:
        home_btts_rows = _team_goal_observations(history, home, None, home_id)[-FORM_WINDOW:]
        away_btts_rows = _team_goal_observations(history, away, None, away_id)[-FORM_WINDOW:]
        home_btts_rate = _recency_weighted_binary_rate(home_btts_rows, lambda gf, ga: gf > 0 and ga > 0, prior_rate=prior_btts, reference_timestamp=fixture_time)
        away_btts_rate = _recency_weighted_binary_rate(away_btts_rows, lambda gf, ga: gf > 0 and ga > 0, prior_rate=prior_btts, reference_timestamp=fixture_time)
        team_btts_form_rate = (home_btts_rate + away_btts_rate) / 2
    if use_btts_team_form and use_market_priors:
        # Modest effective sample weight for each side's recent BTTS frequency.
        btts_weight = float(form_evidence)
        team_form_weight = 4.0
        league_btts_weight = float(prior_evidence)
        btts = (
            raw_btts * btts_weight
            + team_btts_form_rate * team_form_weight
            + prior_btts * league_btts_weight
        ) / (btts_weight + team_form_weight + league_btts_weight)
    else:
        btts = (
            (raw_btts * form_evidence + prior_btts * prior_evidence) / denominator
            if use_market_priors else raw_btts
        )
    total_probs = [
        sum(
            hp[i] * ap[total - i]
            for i in range(max(0, total - len(ap) + 1), min(len(hp) - 1, total) + 1)
            if 0 <= total - i < len(ap)
        )
        for total in range(len(hp) + len(ap) - 1)
    ]
    under15 = total_probs[0] + total_probs[1]
    under25 = sum(total_probs[:3])
    under35 = sum(total_probs[:4])
    under45 = sum(total_probs[:5])
    over15 = 1 - under15
    over25 = 1 - under25

    elo = elo_ratings(history, fixture)
    # Elo expected score is P(win) + 0.5*P(draw). Convert to win probability
    # by allocating half the draw probability to each side.
    elo_home_win = max(0.0, min(1.0, elo["expectedHomeScore"] - 0.5 * draw_probability))
    elo_away_win = max(0.0, min(1.0, (1 - elo["expectedHomeScore"]) - 0.5 * draw_probability))
    if use_elo:
        home_win = (1 - ELO_BLEND_WEIGHT) * home_win + ELO_BLEND_WEIGHT * elo_home_win
        away_win = (1 - ELO_BLEND_WEIGHT) * away_win + ELO_BLEND_WEIGHT * elo_away_win

    # Clipping an extreme Elo component can otherwise leave the 1X2 vector
    # with total mass below one. Renormalize after blending so all three
    # mutually exclusive outcomes remain a coherent probability distribution.
    outcome_total = home_win + draw_probability + away_win
    if not math.isfinite(outcome_total) or outcome_total <= 0:
        return {"status": "INSUFFICIENT_DATA", "markets": {}}
    home_win /= outcome_total
    draw_probability /= outcome_total
    away_win /= outcome_total

    straight_selection = "HOME" if home_win >= away_win else "AWAY"
    straight_probability = max(home_win, away_win)
    double_chance_selection = (
        "HOME_OR_DRAW"
        if home_win + draw_probability >= away_win + draw_probability
        else "AWAY_OR_DRAW"
    )
    double_chance_probability = max(
        home_win + draw_probability,
        away_win + draw_probability,
    )
    values = {
        "over_1_5": over15,
        "over_2_5": over25,
        "under_2_5": under25,
        "under_3_5": under35,
        "under_4_5": under45,
        "either_team_to_score": either_team_to_score,
        "home_team_to_score": home_team_to_score,
        "away_team_to_score": away_team_to_score,
        "btts": btts,
        "btts_no": 1 - btts,
        "home_win": home_win,
        "away_win": away_win,
        "draw": draw_probability,
        "double_chance": double_chance_probability,
        "straight_win": straight_probability,
    }
    markets = {}
    calibration_applied_markets = {}
    for market, raw_probability in values.items():
        threshold = THRESHOLDS[market]
        scaler, calibration_method = _calibration_for_market(calibration_report, market)
        probability, calibration_applied = _calibrate_probability(raw_probability, scaler)
        threshold_met = probability >= threshold
        approval_market = market
        model_validated = market_is_approved(approval_market, fixture.get("leagueId"), activation or {}, approval_report or {})
        qualified = threshold_met and model_validated
        entry = {
            "probability": round(probability, 4),
            "rawProbability": round(raw_probability, 4),
            "calibrationApplied": calibration_applied,
            "calibrationMethod": calibration_method,
            "minimum": threshold,
            "thresholdMet": threshold_met,
            "modelValidated": model_validated,
            "decision": "QUALIFIED" if qualified else "NO BET",
        }
        calibration_applied_markets[market] = calibration_applied
        if market == "double_chance":
            entry["selection"] = double_chance_selection
            entry["homeOrDrawProbability"] = round(home_win + draw_probability, 4)
            entry["awayOrDrawProbability"] = round(away_win + draw_probability, 4)
        if market == "straight_win":
            entry["selection"] = straight_selection
            entry["homeWinProbability"] = round(home_win, 4)
            entry["drawProbability"] = round(draw_probability, 4)
            entry["awayWinProbability"] = round(away_win, 4)
            entry["selectionProbability"] = round(probability, 4)
            entry["rawSelectionProbability"] = round(straight_probability, 4)
        markets[market] = entry

    return {
        "status": "ESTIMATED",
        "calibration": {
            "modelVersion": calibration_report.get("modelVersion") if isinstance(calibration_report, dict) else None,
            "appliedMarkets": [market for market, applied in calibration_applied_markets.items() if applied],
            "uncalibratedMarkets": [market for market, applied in calibration_applied_markets.items() if not applied],
        },
        "sample": {
            "home_all": len(home_form),
            "away_all": len(away_form),
            "home_at_home": len(home_at_home),
            "away_away": len(away_away),
        },
        "expectedGoals": {
            "home": round(home_lambda, 3),
            "away": round(away_lambda, 3),
        },
        "matchOutcomeProbabilities": {
            "homeWin": round(home_win, 6),
            "draw": round(draw_probability, 6),
            "awayWin": round(away_win, 6),
            "sum": round(home_win + draw_probability + away_win, 6),
        },
        "eloModel": {
            **elo,
            "applied": bool(use_elo),
            "affectsMarkets": ["straight_win", "home_win", "away_win", "draw", "double_chance"],
            "blendWeight": ELO_BLEND_WEIGHT if use_elo else 0.0,
            "homeWinComponent": round(elo_home_win, 6),
            "awayWinComponent": round(elo_away_win, 6),
        },
        "marketPriorModel": {
            "method": "team-form Poisson blended with league outcome and BTTS base rates",
            "applied": bool(use_market_priors),
            "outcomePriorsApplied": bool(use_outcome_market_priors),
            "formEvidenceMatches": form_evidence,
            "leaguePriorMatches": prior_evidence,
            "outcomePriorMatches": outcome_prior_evidence,
            "rawBttsProbability": round(raw_btts, 4),
            "adjustedBttsProbability": round(btts, 4),
            "bttsProbabilitySource": "joint_independent_poisson_plus_team_form" if use_btts_team_form else "joint_independent_poisson_scoreline_distribution",
            "teamBttsFormRate": round(team_btts_form_rate, 4),
            "teamBttsFormApplied": bool(use_btts_team_form and use_market_priors),
            "recencyWeightingApplied": bool(use_recency_weighting),
            "recencyHalfLifeDays": 120 if use_recency_weighting else None,
            "leagueBttsRate": round(prior_btts, 4),
            "rawHomeWinProbability": round(raw_home_win, 4),
            "adjustedHomeWinProbability": round(home_win, 4),
            "leagueHomeWinRate": round(prior_home_win, 4),
        },
        "teamScoringModel": {
            "method": "League-relative attack/defence Poisson with four-match venue shrinkage; team scoring blends Poisson and venue rates",
            "leaguePriorSource": league_prior_source,
            "leagueHomeGoalsAverage": round(league_home_avg, 3),
            "leagueAwayGoalsAverage": round(league_away_avg, 3),
            "homePoissonProbability": round(poisson_home_score, 4),
            "awayPoissonProbability": round(poisson_away_score, 4),
            "homeVenueScoringRate": round(mean([1 if x[0] > 0 else 0 for x in home_scoring_sample]), 4) if home_scoring_sample else None,
            "awayVenueScoringRate": round(mean([1 if x[0] > 0 else 0 for x in away_scoring_sample]), 4) if away_scoring_sample else None,
            "priorMatches": 4,
            "recencyWeightedSamples": recency_samples,
        },
        "form": {
            "home": team_profile(history, home, home_id, window=8),
            "away": team_profile(history, away, away_id, window=8),
            "homeAtHome": team_profile(history, home, home_id, venue="home", window=5),
            "awayAway": team_profile(history, away, away_id, venue="away", window=5),
        },
        "leagueBaseline": league,
        "headToHead": head_to_head(history, fixture, window=5),
        "dataAvailability": enrichment_availability(enrichment),
        "advancedStats": extract_xg(enrichment, fixture),
        "markets": markets,
    }


def main():
    fixtures_path = Path("data/fixtures.json")
    history_path = Path("data/history.json")
    if not fixtures_path.exists() or not history_path.exists():
        print("No predictions generated: fixture feed or historical results file is missing.")
        return
    fixtures = json.loads(fixtures_path.read_text(encoding="utf-8")).get("fixtures", [])
    history = json.loads(history_path.read_text(encoding="utf-8")).get("fixtures", [])
    enrichment_path = Path("data/enrichment.json")
    enrichment_rows = json.loads(enrichment_path.read_text(encoding="utf-8")).get("fixtures", []) if enrichment_path.exists() else []
    enrichment_by_id = {str(row.get("fixtureId")): row for row in enrichment_rows if row.get("fixtureId") is not None}
    activation, approval_report = load_activation_state()
    calibration_path = Path("data/backtest.json")
    calibration_report = {}
    if calibration_path.exists():
        try:
            candidate_report = json.loads(calibration_path.read_text(encoding="utf-8"))
            if candidate_report.get("modelVersion") == MODEL_VERSION:
                calibration_report = candidate_report
        except (OSError, json.JSONDecodeError):
            calibration_report = {}
    results = []
    for fixture in fixtures:
        # Provider status can be stale between scheduled refreshes. Also enforce
        # kickoff time so yesterday's NS fixture is never shown as an upcoming pick.
        if is_upcoming_fixture(fixture):
            results.append({
                "fixtureId": fixture.get("id"),
                "timestamp": fixture.get("timestamp"),
                "date": fixture.get("date"),
                "league": fixture.get("league"),
                "country": fixture.get("country"),
                "home": fixture.get("home"),
                "away": fixture.get("away"),
                **estimate_fixture(fixture, history, enrichment_by_id.get(str(fixture.get("id"))), activation=activation, approval_report=approval_report, calibration_report=calibration_report),
            })
    output = {
        "source": "VBI experimental Poisson model",
        "method": "League-relative attack/defence Poisson with four-match venue shrinkage and training-only calibrated market probabilities",
        "warning": "Experimental estimates; no market activates without current league-specific holdout eligibility and explicit version-matched human approval. No bookmaker odds are supplied.",
        "analysisLayers": ["recent_form", "goal_patterns", "league_relative_attack_defence", "venue_sample_shrinkage", "head_to_head_context", "provider_data_availability"],
        "fixtureCount": len(results),
        "historyCount": len(history),
        "calibrationModelVersion": calibration_report.get("modelVersion") if calibration_report else None,
        "predictions": results,
    }
    Path("data").mkdir(exist_ok=True)
    Path("data/predictions.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Evaluated {len(results)} fixtures using {len(history)} historical results.")


if __name__ == "__main__":
    main()
