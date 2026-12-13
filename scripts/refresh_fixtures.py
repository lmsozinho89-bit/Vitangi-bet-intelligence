#!/usr/bin/env python3
"""Refresh a small, verified fixture feed for the VBI static dashboard."""
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

API_KEY = os.environ.get("API_FOOTBALL_KEY", "").strip()
if not API_KEY:
    print("Missing API_FOOTBALL_KEY secret; no fixture data was changed.")
    sys.exit(2)

BASE = "https://v3.football.api-sports.io/fixtures"
HEADERS = {"x-apisports-key": API_KEY}
TZ = "Africa/Johannesburg"
today = datetime.now(ZoneInfo(TZ)).date()
fixtures = []
history = []
errors = []
HISTORY_TEAM_LIMIT = 30

def normalized_name(name):
    return re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).strip()

def is_excluded(name):
    # Match common spellings such as U18, U-18, U 18, Under-19 and Under 19.
    n = normalized_name(name)
    return bool(re.search(r"\b(?:u\s*18|under\s*18|u\s*19|under\s*19)\b", n))

def competition_type(name):
    n = normalized_name(name)
    if any(x in n for x in ("women", "woman", "feminine", "femenina", "femminile", "ladies")):
        return "women"
    if re.search(r"\b(?:u\s*21|under\s*21)\b", n):
        return "u21"
    if any(x in n for x in ("amateur", "regional", "county", "district", "non league")):
        return "amateur"
    return "men"

for offset in range(2):
    day = (today + timedelta(days=offset)).isoformat()
    query = urllib.parse.urlencode({"date": day, "timezone": TZ})
    req = urllib.request.Request(f"{BASE}?{query}", headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if payload.get("errors"):
            errors.append({"date": day, "error": str(payload["errors"])})
            continue
        for item in payload.get("response", []):
            league = item.get("league") or {}
            name = league.get("name") or "Unknown competition"
            if is_excluded(name):
                continue
            fixture = item.get("fixture") or {}
            teams = item.get("teams") or {}
            goals = item.get("goals") or {}
            fixtures.append({
                "id": fixture.get("id"),
                "date": fixture.get("date"),
                "timestamp": fixture.get("timestamp"),
                "status": (fixture.get("status") or {}).get("short"),
                "statusLong": (fixture.get("status") or {}).get("long"),
                "elapsed": (fixture.get("status") or {}).get("elapsed"),
                "leagueId": league.get("id"),
                "league": name,
                "country": league.get("country"),
                "season": league.get("season"),
                "type": competition_type(name),
                "home": (teams.get("home") or {}).get("name"),
                "away": (teams.get("away") or {}).get("name"),
                "homeId": (teams.get("home") or {}).get("id"),
                "awayId": (teams.get("away") or {}).get("id"),
                "homeLogo": (teams.get("home") or {}).get("logo"),
                "awayLogo": (teams.get("away") or {}).get("logo"),
                "homeGoals": goals.get("home"),
                "awayGoals": goals.get("away")
            })
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        errors.append({"date": day, "error": str(exc)})

# The free provider plan blocks the "last" parameter. Instead, request
# season fixtures by league (no country whitelist), then retain completed
# results. A cap keeps the daily request budget predictable.
league_seasons = []
for match in fixtures:
    league_id, season = match.get("leagueId"), match.get("season")
    pair = (league_id, season)
    if league_id and season and pair not in league_seasons:
        league_seasons.append(pair)
    if len(league_seasons) >= 30:
        break

for league_id, season in league_seasons:
    query = urllib.parse.urlencode({
        "league": league_id,
        "season": season,
        "timezone": TZ,
    })
    req = urllib.request.Request(f"{BASE}?{query}", headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if payload.get("errors"):
            errors.append({"leagueId": league_id, "season": season, "error": str(payload["errors"])})
            continue
        for item in payload.get("response", []):
            league = item.get("league") or {}
            name = league.get("name") or "Unknown competition"
            if is_excluded(name):
                continue
            fixture = item.get("fixture") or {}
            status = (fixture.get("status") or {}).get("short")
            teams = item.get("teams") or {}
            goals = item.get("goals") or {}
            home, away = teams.get("home") or {}, teams.get("away") or {}
            hg, ag = goals.get("home"), goals.get("away")
            if status not in {"FT", "AET", "PEN"} or not isinstance(hg, int) or not isinstance(ag, int):
                continue
            history.append({
                "id": fixture.get("id"),
                "date": fixture.get("date"),
                "timestamp": fixture.get("timestamp"),
                "status": status,
                "league": name,
                "country": league.get("country"),
                "home": home.get("name"),
                "away": away.get("name"),
                "homeId": home.get("id"),
                "awayId": away.get("id"),
                "homeGoals": hg,
                "awayGoals": ag,
            })
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        errors.append({"leagueId": league_id, "season": season, "error": str(exc)})

unique_history = {item["id"]: item for item in history if item.get("id") is not None}
history = sorted(unique_history.values(), key=lambda x: x.get("timestamp") or 0)
Path("data").mkdir(exist_ok=True)
Path("data/history.json").write_text(
    json.dumps({
        "updatedAt": datetime.now(timezone.utc).isoformat(),
        "source": "API-Football",
        "leagueSeasonsRequested": len(league_seasons),
        "fixtureCount": len(history),
        "fixtures": history,
    }, ensure_ascii=False, indent=2) + "\\n",
    encoding="utf-8",
)

fixtures.sort(key=lambda x: x.get("timestamp") or 0)
out = {
    "updatedAt": datetime.now(timezone.utc).isoformat(),
    "timezone": TZ,
    "source": "API-Football",
    "fixtureCount": len(fixtures),
    "historyCount": len(history),
    "historyLeagueSeasonsRequested": len(league_seasons),
    "datesRequested": [(today + timedelta(days=i)).isoformat() for i in range(2)],
    "errors": errors,
    "fixtures": fixtures
}
Path("data").mkdir(exist_ok=True)
Path("data/fixtures.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Saved {len(fixtures)} upcoming fixtures and {len(history)} historical results; {len(errors)} request errors.")
