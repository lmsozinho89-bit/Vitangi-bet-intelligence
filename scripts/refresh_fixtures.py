#!/usr/bin/env python3
"""Refresh a small, verified fixture feed for the VBI static dashboard."""
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

API_KEY = os.environ.get("API_FOOTBALL_KEY", "").strip()
if not API_KEY:
    print("Missing API_FOOTBALL_KEY secret; no fixture data was changed.")
    sys.exit(2)

BASE = "https://v3.football.api-sports.io/fixtures"
HEADERS = {"x-apisports-key": API_KEY}
TZ = "Africa/Johannesburg"
today = datetime.now(timezone.utc).date()
fixtures = []
errors = []

def is_excluded(name):
    n = name.lower().replace("-", " ").replace("_", " ")
    tokens = ("under 18", "u18", "under 19", "u19", "youth u18", "youth u19")
    return any(token in n for token in tokens)

def competition_type(name):
    n = name.lower()
    if any(x in n for x in ("women", "woman", "feminine", "femenina", "femminile", "ladies")):
        return "women"
    if any(x in n for x in ("u21", "under 21", "under-21")):
        return "u21"
    if any(x in n for x in ("amateur", "regional", "county", "district", "non league", "non-league")):
        return "amateur"
    return "men"

for offset in range(3):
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
                "homeLogo": (teams.get("home") or {}).get("logo"),
                "awayLogo": (teams.get("away") or {}).get("logo"),
                "homeGoals": goals.get("home"),
                "awayGoals": goals.get("away")
            })
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        errors.append({"date": day, "error": str(exc)})

fixtures.sort(key=lambda x: x.get("timestamp") or 0)
out = {
    "updatedAt": datetime.now(timezone.utc).isoformat(),
    "timezone": TZ,
    "source": "API-Football",
    "fixtureCount": len(fixtures),
    "datesRequested": [(today + timedelta(days=i)).isoformat() for i in range(3)],
    "errors": errors,
    "fixtures": fixtures
}
Path("data").mkdir(exist_ok=True)
Path("data/fixtures.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Saved {len(fixtures)} fixtures; {len(errors)} date request errors.")
