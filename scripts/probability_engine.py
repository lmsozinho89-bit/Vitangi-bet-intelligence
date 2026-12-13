#!/usr/bin/env python3
"""Conservative VBI market estimates from completed, verified match history.

Input files:
  data/fixtures.json  upcoming fixtures
  data/history.json   completed fixtures using the same home/away/goals fields

This module deliberately does not invent odds. A selection is only marked
QUALIFIED when both teams have enough relevant historical observations and
the market-specific probability threshold is met.
"""
import json
from pathlib import Path

THRESHOLDS = {
    "over_1_5": 0.80,
    "team_to_score": 0.80,
    "btts": 0.75,
    "straight_win": 0.75,
}
MIN_MATCHES = 5
FINISHED_STATUSES = {"FT", "AET", "PEN"}


def valid_result(match):
    return (
        match.get("status") in FINISHED_STATUSES
        and isinstance(match.get("homeGoals"), int)
        and isinstance(match.get("awayGoals"), int)
        and isinstance(match.get("home"), str)
        and isinstance(match.get("away"), str)
    )


def team_matches(history, team, venue=None):
    found = []
    for match in history:
        if not valid_result(match):
            continue
        if match["home"] == team and venue in (None, "home"):
            found.append((match["homeGoals"], match["awayGoals"], "home"))
        elif match["away"] == team and venue in (None, "away"):
            found.append((match["awayGoals"], match["homeGoals"], "away"))
    return found


def smoothed_rate(matches, predicate):
    # Beta(1,1) smoothing avoids treating a tiny perfect run as certainty.
    successes = sum(bool(predicate(item)) for item in matches)
    return (successes + 1) / (len(matches) + 2)


def estimate_fixture(fixture, history):
    home, away = fixture.get("home"), fixture.get("away")
    if not home or not away:
        return {"status": "INSUFFICIENT_DATA", "markets": {}}

    home_form = team_matches(history, home)
    away_form = team_matches(history, away)
    home_at_home = team_matches(history, home, "home")
    away_away = team_matches(history, away, "away")

    if min(len(home_form), len(away_form)) < MIN_MATCHES:
        return {
            "status": "INSUFFICIENT_DATA",
            "sample": {"home": len(home_form), "away": len(away_form)},
            "markets": {},
        }

    # Pool both teams' match observations for total-goal and BTTS markets.
    all_form = home_form + away_form
    over15 = smoothed_rate(all_form, lambda x: x[0] + x[1] >= 2)
    btts = smoothed_rate(all_form, lambda x: x[0] > 0 and x[1] > 0)
    home_scores = smoothed_rate(home_form, lambda x: x[0] > 0)
    away_scores = smoothed_rate(away_form, lambda x: x[0] > 0)
    # Team-to-score probability is the mean of each side's scoring history.
    team_score = (home_scores + away_scores) / 2

    # Straight-win is venue-specific; if venue samples are too small, do not estimate.
    if len(home_at_home) >= MIN_MATCHES and len(away_away) >= MIN_MATCHES:
        home_win_rate = smoothed_rate(home_at_home, lambda x: x[0] > x[1])
        away_loss_rate = smoothed_rate(away_away, lambda x: x[0] < x[1])
        straight_win = (home_win_rate + away_loss_rate) / 2
    else:
        straight_win = None

    values = {
        "over_1_5": over15,
        "team_to_score": team_score,
        "btts": btts,
        "straight_win": straight_win,
    }
    markets = {}
    for market, probability in values.items():
        threshold = THRESHOLDS[market]
        if probability is None:
            markets[market] = {
                "probability": None,
                "minimum": threshold,
                "decision": "NO BET",
                "reason": "Insufficient home/away venue history",
            }
        else:
            qualified = probability >= threshold
            markets[market] = {
                "probability": round(probability, 4),
                "minimum": threshold,
                "decision": "QUALIFIED" if qualified else "NO BET",
            }
    return {
        "status": "ESTIMATED",
        "sample": {
            "home_all": len(home_form),
            "away_all": len(away_form),
            "home_at_home": len(home_at_home),
            "away_away": len(away_away),
        },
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
    results = []
    for fixture in fixtures:
        if fixture.get("status") not in {"FT", "AET", "PEN"}:
            results.append({
                "fixtureId": fixture.get("id"),
                "home": fixture.get("home"),
                "away": fixture.get("away"),
                **estimate_fixture(fixture, history),
            })
    output = {
        "source": "VBI historical-form estimates",
        "method": "Smoothed empirical frequencies; minimum five completed matches per team",
        "warning": "Experimental estimates, not guarantees. Odds are not supplied or inferred.",
        "fixtureCount": len(results),
        "predictions": results,
    }
    Path("data").mkdir(exist_ok=True)
    Path("data/predictions.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Evaluated {len(results)} fixtures. No odds were invented.")


if __name__ == "__main__":
    main()
