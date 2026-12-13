#!/usr/bin/env python3
"""Refresh a small, verified fixture feed for the VBI static dashboard."""
import json
import os
import re
import sys
import time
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
HISTORY_LEAGUE_LIMIT = 10
REQUEST_INTERVAL_SECONDS = 6.5
INITIAL_COOLDOWN_SECONDS = 65
_last_request_at = None

def fetch_payload(request):
    """Respect the provider's 10-requests-per-minute limit."""
    global _last_request_at
    now = time.monotonic()
    if _last_request_at is None:
        time.sleep(INITIAL_COOLDOWN_SECONDS)
    else:
        wait = REQUEST_INTERVAL_SECONDS - (now - _last_request_at)
        if wait > 0:
            time.sleep(wait)
    _last_request_at = time.monotonic()
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def is_blocking_provider_error(errors):
    """Stop refreshes on account or rate-limit blocks before replacing good data."""
    if isinstance(errors, dict):
        keys = {str(key).lower() for key in errors}
    elif isinstance(errors, list):
        keys = {str(key).lower() for item in errors
                for key in (item.keys() if isinstance(item, dict) else [item])}
    else:
        keys = set()
    return bool(keys & {"access", "ratelimit", "rate_limit", "apikey", "api_key"})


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
        payload = fetch_payload(req)
        if payload.get("errors"):
            if is_blocking_provider_error(payload["errors"]):
                print(f"Provider blocked fixture refresh for {day}: {payload['errors']}", file=sys.stderr)
                sys.exit(3)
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

# The free provider plan blocks "last" and current-season history queries,
# but reports access to historical seasons 2022-2024. Request a bounded
# worldwide sample of leagues across those seasons (no country whitelist).
league_ids = []
for match in fixtures:
    league_id = match.get("leagueId")
    if league_id and league_id not in league_ids:
        league_ids.append(league_id)
    if len(league_ids) >= HISTORY_LEAGUE_LIMIT:
        break

seasons_requested = [2024, 2023, 2022]
for league_id in league_ids:
    for season in seasons_requested:
        query = urllib.parse.urlencode({
            "league": league_id,
            "season": season,
            "timezone": TZ,
        })
        req = urllib.request.Request(f"{BASE}?{query}", headers=HEADERS)
        try:
            payload = fetch_payload(req)
            if payload.get("errors"):
                if is_blocking_provider_error(payload["errors"]):
                    print(f"Provider blocked historical refresh for league {league_id}, season {season}: {payload['errors']}", file=sys.stderr)
                    sys.exit(3)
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
        "leagueCount": len(league_ids),
        "seasonsRequested": seasons_requested,
        "fixtureCount": len(history),
        "fixtures": history,
    }, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)

fixtures.sort(key=lambda x: x.get("timestamp") or 0)
out = {
    "updatedAt": datetime.now(timezone.utc).isoformat(),
    "timezone": TZ,
    "source": "API-Football",
    "fixtureCount": len(fixtures),
    "historyCount": len(history),
    "historyLeagueCount": len(league_ids),
    "historySeasonsRequested": seasons_requested,
    "datesRequested": [(today + timedelta(days=i)).isoformat() for i in range(2)],
    "errors": errors,
    "fixtures": fixtures
}
Path("data").mkdir(exist_ok=True)
Path("data/fixtures.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Saved {len(fixtures)} upcoming fixtures and {len(history)} historical results; {len(errors)} request errors.")
