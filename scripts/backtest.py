#!/usr/bin/env python3
"""Walk-forward historical evaluation for VBI's experimental probability engine.

Each historical fixture is predicted using only earlier results. This report is
diagnostic: it never switches MODEL_VALIDATED on or approves betting selections.
"""
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

try:
    from .probability_engine import FINISHED_STATUSES, estimate_fixture, valid_result
except ImportError:
    from probability_engine import FINISHED_STATUSES, estimate_fixture, valid_result

MARKET_NAMES = (
    "over_1_5", "over_2_5", "under_2_5", "under_3_5",
    "either_team_to_score", "home_team_to_score",
    "away_team_to_score", "btts", "straight_win",
)
MIN_OBSERVATIONS_FOR_REVIEW = 100


def parse_date(match):
    value = match.get("date")
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)
    except (TypeError, ValueError):
        return None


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


def evaluate(history):
    ordered = sorted(
        (m for m in history if valid_result(m) and parse_date(m)),
        key=parse_date,
    )
    samples = defaultdict(list)
    threshold_samples = defaultdict(list)
    league_samples = defaultdict(lambda: defaultdict(list))
    skipped = 0
    for index, actual in enumerate(ordered):
        when = parse_date(actual)
        prior = [
            row for row in ordered[:index]
            if when - timedelta(days=90) <= parse_date(row) < when
        ]
        prediction = estimate_fixture(actual, prior)
        if prediction.get("status") != "ESTIMATED":
            skipped += 1
            continue
        actual_outcomes = outcomes(actual)
        for market in MARKET_NAMES:
            entry = prediction.get("markets", {}).get(market)
            if not entry or entry.get("probability") is None:
                continue
            # Straight-win probability is for the model's selected side; draws lose.
            result = actual_outcomes[market]
            if market == "straight_win" and entry.get("selection") == "AWAY":
                result = int(actual["awayGoals"] > actual["homeGoals"])
            probability = float(entry["probability"])
            pair = (probability, result)
            samples[market].append(pair)
            minimum = float(entry.get("minimum", 0.0))
            if probability >= minimum:
                threshold_samples[market].append(pair)
            league_samples[actual.get("league") or "Unknown"][market].append(pair)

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

    league_report = {}
    for league, markets in sorted(league_samples.items()):
        league_report[league] = {}
        for market, rows in markets.items():
            league_report[league][market] = {
                "observations": len(rows),
                "brierScore": round(sum((p - y) ** 2 for p, y in rows) / len(rows), 4),
                "observedSuccessRate": round(sum(y for _, y in rows) / len(rows), 4),
            }

    return {
        "method": "Chronological walk-forward; each prediction uses only prior 90-day results",
        "historyFixtures": len(ordered),
        "skippedForInsufficientHistory": skipped,
        "minimumObservationsForManualReview": MIN_OBSERVATIONS_FOR_REVIEW,
        "markets": report,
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
    print(json.dumps({
        "historyFixtures": result["historyFixtures"],
        "skippedForInsufficientHistory": result["skippedForInsufficientHistory"],
        "modelValidation": result["modelValidation"],
        "marketObservations": {k: v.get("observations", 0) for k, v in result["markets"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
