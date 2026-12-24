#!/usr/bin/env python3
"""Transparent match-context metrics derived only from verified Sportmonks results."""
from datetime import datetime, timezone
import math

FINISHED = {"FT", "AET", "PEN"}


def _recency_key(row):
    """Normalize provider timestamps so mixed date formats sort chronologically."""
    timestamp = row.get("timestamp")
    if isinstance(timestamp, (int, float)) and not isinstance(timestamp, bool):
        return float(timestamp)
    value = row.get("date")
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.timestamp()
        except ValueError:
            pass
    return float("-inf")


def _valid(row):
    return (
        row.get("status") in FINISHED
        and isinstance(row.get("homeGoals"), int) and not isinstance(row.get("homeGoals"), bool)
        and isinstance(row.get("awayGoals"), int) and not isinstance(row.get("awayGoals"), bool)
        and row.get("home") and row.get("away") and row.get("home") != row.get("away")
        and row["homeGoals"] >= 0 and row["awayGoals"] >= 0
    )


def _is_team(row, team, team_id, side):
    key = "home" if side == "home" else "away"
    id_key = key + "Id"
    if team_id is not None and row.get(id_key) is not None:
        return row.get(id_key) == team_id
    return row.get(key) == team


def team_profile(history, team, team_id=None, venue=None, window=8):
    rows = []
    for row in history:
        if not _valid(row):
            continue
        if venue in (None, "home") and _is_team(row, team, team_id, "home"):
            rows.append((row, row["homeGoals"], row["awayGoals"]))
        elif venue in (None, "away") and _is_team(row, team, team_id, "away"):
            rows.append((row, row["awayGoals"], row["homeGoals"]))
    rows.sort(key=lambda item: _recency_key(item[0]))
    rows = rows[-window:]
    n = len(rows)
    if not n:
        return {"matches": 0}
    scored = [x[1] for x in rows]
    conceded = [x[2] for x in rows]
    totals = [a + b for a, b in zip(scored, conceded)]
    return {
        "matches": n,
        "goalsForAvg": round(sum(scored) / n, 3),
        "goalsAgainstAvg": round(sum(conceded) / n, 3),
        "over15Rate": round(sum(x >= 2 for x in totals) / n, 3),
        "over25Rate": round(sum(x >= 3 for x in totals) / n, 3),
        "bttsRate": round(sum(a > 0 and b > 0 for a, b in zip(scored, conceded)) / n, 3),
        "cleanSheetRate": round(sum(x == 0 for x in conceded) / n, 3),
        "failedToScoreRate": round(sum(x == 0 for x in scored) / n, 3),
    }


def league_baseline(history, league_id=None, league_name=None, prior_matches=20,
                    competition_type=None):
    """Estimate league rates with shrinkage from comparable competition types.

    A women's, U21, or amateur league must not inherit a scoring prior dominated
    by unrelated men's competitions. When a type is known, only other leagues
    with the same explicit type contribute. When the target type is unknown,
    only legacy rows with no type metadata may contribute; classified rows are
    never silently pooled into an unknown competition.
    """
    def belongs(row):
        if league_id is not None:
            return row.get("leagueId") == league_id
        return bool(league_name) and row.get("league") == league_name

    valid_rows = [row for row in history if _valid(row)]
    rows = [row for row in valid_rows if belongs(row)]
    n = len(rows)
    if not n:
        return {"matches": 0, "status": "INSUFFICIENT_DATA"}

    comparison = [
        row for row in valid_rows
        if not belongs(row)
        and (
            row.get("type") == competition_type
            if competition_type is not None
            else row.get("type") in (None, "")
        )
    ]
    prior_n = len(comparison)
    weight = min(1.0, prior_n / max(1, prior_matches)) if prior_n else 0.0

    def metrics(sample):
        count = len(sample)
        totals = [row["homeGoals"] + row["awayGoals"] for row in sample]
        return {
            "goalsPerMatch": sum(totals) / count,
            "homeGoalsPerMatch": sum(row["homeGoals"] for row in sample) / count,
            "awayGoalsPerMatch": sum(row["awayGoals"] for row in sample) / count,
            "over15Rate": sum(total >= 2 for total in totals) / count,
            "over25Rate": sum(total >= 3 for total in totals) / count,
            "bttsRate": sum(row["homeGoals"] > 0 and row["awayGoals"] > 0 for row in sample) / count,
            "homeScoringRate": sum(row["homeGoals"] > 0 for row in sample) / count,
            "awayScoringRate": sum(row["awayGoals"] > 0 for row in sample) / count,
            "homeWinRate": sum(row["homeGoals"] > row["awayGoals"] for row in sample) / count,
            "drawRate": sum(row["homeGoals"] == row["awayGoals"] for row in sample) / count,
            "awayWinRate": sum(row["homeGoals"] < row["awayGoals"] for row in sample) / count,
        }

    raw = metrics(rows)
    prior = metrics(comparison) if comparison else raw
    effective_prior = prior_matches * weight
    shrunk = {
        key: (raw[key] * n + prior[key] * effective_prior)
             / (n + effective_prior)
        for key in raw
    }
    return {
        "matches": n,
        **{key: round(value, 3) for key, value in shrunk.items()},
        "rawRates": {key: round(value, 3) for key, value in raw.items()},
        "comparisonMatches": prior_n,
        "comparisonType": competition_type,
        "priorMatches": round(effective_prior, 2),
        "shrinkageWeight": round(effective_prior / (n + effective_prior), 4),
        "baselineMethod": (
            "competition rates shrunk toward leave-one-league-out same-type rates"
            if competition_type is not None
            else "competition rates shrunk toward leave-one-league-out legacy untyped rates"
        ),
        "status": "AVAILABLE",
    }



def elo_ratings(history, fixture, k_factor=20, home_advantage=60):
    """Calculate league-scoped Elo ratings using only the supplied prior results."""
    league_id = fixture.get("leagueId")
    league_name = fixture.get("league")

    def in_competition(row):
        if league_id is not None:
            return row.get("leagueId") == league_id
        if league_name:
            return row.get("league") == league_name
        return True

    def team_key(row, side):
        return (str(row.get(side) or "").strip().casefold())

    ratings = {}
    appearances = {}
    rows = sorted(
        (row for row in history if _valid(row) and in_competition(row)),
        key=_recency_key,
    )
    for row in rows:
        home_key, away_key = team_key(row, "home"), team_key(row, "away")
        home_rating = ratings.get(home_key, 1500.0)
        away_rating = ratings.get(away_key, 1500.0)
        expected_home = 1.0 / (
            1.0 + 10.0 ** ((away_rating - home_rating - home_advantage) / 400.0)
        )
        if row["homeGoals"] > row["awayGoals"]:
            actual_home = 1.0
        elif row["homeGoals"] == row["awayGoals"]:
            actual_home = 0.5
        else:
            actual_home = 0.0
        margin = abs(row["homeGoals"] - row["awayGoals"])
        margin_multiplier = min(1.75, 1.0 + 0.25 * math.log(max(1, margin)))
        change = k_factor * margin_multiplier * (actual_home - expected_home)
        ratings[home_key] = home_rating + change
        ratings[away_key] = away_rating - change
        appearances[home_key] = appearances.get(home_key, 0) + 1
        appearances[away_key] = appearances.get(away_key, 0) + 1

    home_key = str(fixture.get("home") or "").strip().casefold()
    away_key = str(fixture.get("away") or "").strip().casefold()
    home_rating = ratings.get(home_key, 1500.0)
    away_rating = ratings.get(away_key, 1500.0)
    expected_home = 1.0 / (
        1.0 + 10.0 ** ((away_rating - home_rating - home_advantage) / 400.0)
    )
    return {
        "homeRating": round(home_rating, 2),
        "awayRating": round(away_rating, 2),
        "ratingDifference": round(home_rating - away_rating, 2),
        "expectedHomeScore": round(expected_home, 6),
        "homeMatches": appearances.get(home_key, 0),
        "awayMatches": appearances.get(away_key, 0),
        "competition": league_id if league_id is not None else league_name,
        "method": "league-scoped chronological Elo; K=20; 60-point home advantage",
    }

def head_to_head(history, fixture, window=5):
    home, away = fixture.get("home"), fixture.get("away")
    home_id, away_id = fixture.get("homeId"), fixture.get("awayId")
    rows = []
    for row in history:
        if not _valid(row):
            continue
        direct = _is_team(row, home, home_id, "home") and _is_team(row, away, away_id, "away")
        reverse = _is_team(row, away, away_id, "home") and _is_team(row, home, home_id, "away")
        if direct or reverse:
            hg, ag = row["homeGoals"], row["awayGoals"]
            home_goals, away_goals = (hg, ag) if direct else (ag, hg)
            rows.append((_recency_key(row), home_goals, away_goals))
    rows.sort(key=lambda item: item[0])
    rows = [(home_goals, away_goals) for _, home_goals, away_goals in rows[-window:]]
    n = len(rows)
    if not n:
        return {"matches": 0, "status": "NO_RECENT_H2H"}
    return {
        "matches": n,
        "homeWins": sum(a > b for a, b in rows),
        "draws": sum(a == b for a, b in rows),
        "awayWins": sum(a < b for a, b in rows),
        "bttsRate": round(sum(a > 0 and b > 0 for a, b in rows) / n, 3),
        "over15Rate": round(sum(a + b >= 2 for a, b in rows) / n, 3),
        "avgGoals": round(sum(a + b for a, b in rows) / n, 3),
        "status": "CONTEXT_ONLY",
    }


def extract_xg(enrichment, fixture):
    """Extract fixture xG/xGoT only when Sportmonks returned typed values."""
    row = enrichment or {}
    records = row.get("xGFixture") or row.get("xgfixture") or []
    output = {"homeXg": None, "awayXg": None, "homeXgot": None, "awayXgot": None}
    for item in records:
        metric_type = item.get("type") or {}
        type_id = item.get("type_id") or metric_type.get("id")
        code = str(metric_type.get("developer_name") or metric_type.get("code") or "").lower()
        metric = "xg" if type_id == 5304 or code in {"expected_goals", "expected-goals"} else (
            "xgot" if type_id == 5305 or code in {"expected_goals_on_target", "expected-goals-on-target"} else None
        )
        if not metric:
            continue
        side = str(item.get("location") or "").lower()
        if side not in {"home", "away"}:
            participant_id = item.get("participant_id")
            if participant_id is not None and participant_id == fixture.get("homeId"):
                side = "home"
            elif participant_id is not None and participant_id == fixture.get("awayId"):
                side = "away"
        value = (item.get("data") or {}).get("value")
        if side in {"home", "away"} and isinstance(value, (int, float)):
            output[f"{side}{'Xg' if metric == 'xg' else 'Xgot'}"] = round(float(value), 3)
    return output


def enrichment_availability(enrichment):
    row = enrichment or {}
    def present(key):
        value = row.get(key)
        return bool(value) and value not in ([], {}, None)
    return {
        "statistics": present("statistics"),
        "statisticsCount": len(row.get("statistics") or []),
        "xg": present("xGFixture") or present("xgfixture"),
        "expectedLineups": present("expectedLineups") or present("expected_lineups"),
        "expectedLineupsCount": len(row.get("expectedLineups") or row.get("expected_lineups") or []),
        "teamNews": present("prematchNews") or present("prematch_news"),
        "sidelined": present("sidelined"),
        "sidelinedCount": len(row.get("sidelined") or []),
        "lineups": present("lineups"),
        "lineupsCount": len(row.get("lineups") or []),
    }
