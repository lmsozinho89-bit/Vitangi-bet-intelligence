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
errors = []

def normalized_name(name):
    return re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).strip()

def is_excluded(name):
    # Match common spellings such as U18, U-18, U 18, Under-19 and Under 19.
    n = normalized_name(name)
    return bool(re.search(r"\\b(?:u\\s*18|under\\s*18|u\\s*19|under\\s*19)\\b", n))

def competition_type(name):
    n = normalized_name(name)
    if any(x in n for x in ("women", "woman", "feminine", "femenina", "femminile", "ladies")):
        return "women"
    if re.search(r"\\b(?:u\\s*21|under\\s*21)\\b", n):
        return "u21"
    if any(x in n for x in ("amateur", "regional", "county", "district", "non league")):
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
