#!/usr/bin/env python3
"""Transparent match-context metrics derived only from verified Sportmonks results."""
from datetime import datetime, timezone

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


def league_baseline(history, league_id=None, league_name=None):
    rows = [
        r for r in history if _valid(r)
        and ((league_id is not None and r.get("leagueId") == league_id)
             or (league_id is None and league_name and r.get("league") == league_name))
    ]
    n = len(rows)
    if not n:
        return {"matches": 0, "status": "INSUFFICIENT_DATA"}
    totals = [r["homeGoals"] + r["awayGoals"] for r in rows]
    return {
        "matches": n,
        "goalsPerMatch": round(sum(totals) / n, 3),
        "homeGoalsPerMatch": round(sum(r["homeGoals"] for r in rows) / n, 3),
        "awayGoalsPerMatch": round(sum(r["awayGoals"] for r in rows) / n, 3),
        "over15Rate": round(sum(x >= 2 for x in totals) / n, 3),
        "over25Rate": round(sum(x >= 3 for x in totals) / n, 3),
        "bttsRate": round(sum(r["homeGoals"] > 0 and r["awayGoals"] > 0 for r in rows) / n, 3),
        "homeScoringRate": round(sum(r["homeGoals"] > 0 for r in rows) / n, 3),
        "awayScoringRate": round(sum(r["awayGoals"] > 0 for r in rows) / n, 3),
        "status": "AVAILABLE",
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
            rows.append((str(row.get("date") or row.get("timestamp") or ""), home_goals, away_goals))
    rows.sort(key=lambda item: _recency_key({"date": item[0]}))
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
