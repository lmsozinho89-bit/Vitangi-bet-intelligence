#!/usr/bin/env python3
"""Import verified fixtures and recent results from Sportmonks Football API v3."""
import json, os, re, sys, time, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from competition_classification import excluded, competition_type
from production_leagues import PRODUCTION_LEAGUE_IDS, audit_production_scope, is_production_league

STATUS_PATH = Path("data/refresh_status.json")
Path("data").mkdir(exist_ok=True)


def write_refresh_status(status, detail=None, success=False, snapshot_updated_at=None, metrics=None):
    previous = {}
    try:
        previous = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    last_success = snapshot_updated_at if success else previous.get("lastSuccessfulRefresh")
    snapshot_time = snapshot_updated_at or previous.get("snapshotUpdatedAt")
    if not snapshot_time:
        try:
            fixture_data = json.loads(Path("data/fixtures.json").read_text(encoding="utf-8"))
            snapshot_time = fixture_data.get("updatedAt")
        except (OSError, json.JSONDecodeError):
            snapshot_time = None
    if not last_success:
        last_success = snapshot_time
    payload = {
        "provider": "Sportmonks",
        "status": status,
        "lastAttemptAt": datetime.now(timezone.utc).isoformat(),
        "lastSuccessfulRefresh": last_success,
        "snapshotUpdatedAt": snapshot_time,
        "detail": detail,
    }
    if success:
        payload["lastSuccessfulRefresh"] = snapshot_updated_at or payload["lastAttemptAt"]
        payload["snapshotUpdatedAt"] = snapshot_updated_at
    if isinstance(metrics, dict):
        payload.update(metrics)
    STATUS_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


# Mark the feed as checking immediately. If the process fails part-way through,
# the workflow persists this non-healthy state and the dashboard fails closed.
write_refresh_status("CHECKING")

TOKEN = os.environ.get("SPORTMONKS_API_TOKEN", "").strip()
# Accept a copied token with an optional Bearer prefix or surrounding quotes.
# Sportmonks expects the raw token in the Authorization header.
if TOKEN[:7].lower() == "bearer ":
    TOKEN = TOKEN[7:].strip()
if len(TOKEN) >= 2 and TOKEN[0] == TOKEN[-1] and TOKEN[0] in ("'", '"'):
    TOKEN = TOKEN[1:-1].strip()
if not TOKEN:
    write_refresh_status("ERROR", "Missing SPORTMONKS_API_TOKEN secret.")
    print("Missing SPORTMONKS_API_TOKEN GitHub Actions secret; no data was changed.")
    sys.exit(2)

TZ = ZoneInfo("Africa/Johannesburg")
today = datetime.now(TZ).date()
DEFAULT_HISTORY_LOOKBACK_DAYS = 1095
FALLBACK_HISTORY_LOOKBACK_DAYS = 730
HISTORY_LOOKBACK_DAYS = int(os.environ.get("HISTORY_LOOKBACK_DAYS", str(DEFAULT_HISTORY_LOOKBACK_DAYS)))
if not FALLBACK_HISTORY_LOOKBACK_DAYS <= HISTORY_LOOKBACK_DAYS <= 1460:
    raise ValueError("HISTORY_LOOKBACK_DAYS must be between 365 and 1460 days.")
start_date, end_date = today - timedelta(days=HISTORY_LOOKBACK_DAYS), today + timedelta(days=14)
BASE = "https://api.sportmonks.com/v3/football/fixtures/between/{start}/{end}"
HEADERS = {"Authorization": TOKEN, "Accept": "application/json"}
FINISHED = {"FT", "AET", "PEN"}

def get_page(page, range_start, range_end):
    query = urllib.parse.urlencode({"include":"participants;league.country;season;state;scores", "per_page":50, "page":page})
    url = BASE.format(start=range_start, end=range_end)
    req = urllib.request.Request(f"{url}?{query}", headers=HEADERS)
    with urllib.request.urlopen(req, timeout=45) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise RuntimeError("Unexpected Sportmonks response; existing data preserved.")
    return payload

def fetch_fixture_window(window_start, window_end):
    """Fetch a complete non-overlapping fixture window in provider-safe chunks."""
    fetched = []
    range_start = window_start
    while range_start <= window_end:
        range_end = min(range_start + timedelta(days=99), window_end)
        page = 1
        while page <= 100:
            payload = get_page(page, range_start, range_end)
            fetched.extend(payload["data"])
            pagination = payload.get("pagination") or (payload.get("meta") or {}).get("pagination") or {}
            total_pages = pagination.get("total_pages")
            has_more = pagination.get("has_more")
            if has_more is False or (total_pages is not None and page >= int(total_pages)):
                break
            if has_more is None and total_pages is None and len(payload["data"]) < 50:
                break
            page += 1
            time.sleep(1.2)
        else:
            raise RuntimeError("Pagination safety limit reached; existing data preserved.")
        range_start = range_end + timedelta(days=1)
    return fetched


def get_my_leagues():
    """Return football competitions enabled for this Sportmonks token.

    Use the football-scoped leagues endpoint. /my/leagues also lists other
    sports (for example cricket), which must not inflate football coverage.
    """
    leagues, page = [], 1
    while page <= 100:
        query = urllib.parse.urlencode({"include":"country", "per_page":50, "page":page})
        req = urllib.request.Request("https://api.sportmonks.com/v3/football/leagues?" + query, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=45) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise RuntimeError("Unexpected Sportmonks football leagues response; existing data preserved.")
        leagues.extend(payload["data"])
        pagination = payload.get("pagination") or (payload.get("meta") or {}).get("pagination") or {}
        total_pages = pagination.get("total_pages")
        has_more = pagination.get("has_more")
        if has_more is False or (total_pages is not None and page >= int(total_pages)): break
        if has_more is None and total_pages is None and len(payload["data"]) < 50: break
        page += 1
        time.sleep(0.5)
    else:
        raise RuntimeError("Sportmonks football league pagination safety limit reached; existing data preserved.")
    result = []
    for league in leagues:
        sport_id = league.get("sport_id")
        if sport_id is not None and sport_id != 1: continue
        result.append({
            "id":league.get("id"), "name":league.get("name"),
            "countryId":league.get("country_id"), "sportId":sport_id,
            "active":league.get("active"), "type":league.get("type"),
            "subType":league.get("sub_type"),
            "country":(league.get("country") or {}).get("name") if isinstance(league.get("country"), dict) else None
        })
    enabled = sorted(
        {x["id"]:x for x in result if x.get("id") is not None}.values(),
        key=lambda x:(x.get("countryId") or 0, x.get("name") or "")
    )
    if not enabled:
        raise RuntimeError(
            "Sportmonks football leagues audit returned no identifiable enabled competitions; "
            "subscription coverage cannot be verified."
        )
    return enabled

def normalize(item):
    participants = item.get("participants") or []
    sides = {}
    for p in participants:
        side = str((p.get("meta") or {}).get("location") or "").lower()
        if side in ("home", "away"): sides[side] = p
    home, away = sides.get("home") or {}, sides.get("away") or {}
    if not home.get("name") or not away.get("name"): return None
    league = item.get("league") or {}
    if not is_production_league(league.get("id")):
        return None
    league_name = league.get("name") or "Unknown competition"
    season = item.get("season")
    season_name = season.get("name") if isinstance(season, dict) else season
    # Age/gender labels may be exposed on either the league or its season.
    if excluded(league_name, season_name): return None
    state = item.get("state") or {}
    raw = str(state.get("short_name") or state.get("developer_name") or state.get("name") or "").upper()
    if raw in ("FINISHED", "FULL TIME", "FULLTIME"): raw = "FT"
    if "AFTER EXTRA TIME" in raw: raw = "AET"
    if "PENALT" in raw: raw = "PEN"
    scores = item.get("scores") or []
    def goals(side):
        for desc in ("CURRENT", "FULLTIME", "FT", "2ND_HALF"):
            for row in scores:
                sc = row.get("score") or {}
                if str(row.get("description") or "").upper() == desc and str(sc.get("participant") or "").lower() == side:
                    if isinstance(sc.get("goals"), int): return sc["goals"]
        vals = [ (r.get("score") or {}).get("goals") for r in scores
                 if str(((r.get("score") or {}).get("participant") or "")).lower() == side
                 and isinstance((r.get("score") or {}).get("goals"), int)]
        return vals[-1] if vals else None
    country = league.get("country")
    if isinstance(country, dict): country = country.get("name")
    return {
        "id":item.get("id"), "date":item.get("starting_at"),
        "timestamp":item.get("starting_at_timestamp"), "status":raw,
        "statusLong":state.get("name"), "leagueId":league.get("id"),
        "league":league_name, "country":country, "season":season_name,
        "type":competition_type(league_name, season_name), "home":home.get("name"), "away":away.get("name"),
        "homeId":home.get("id"), "awayId":away.get("id"),
        "homeLogo":home.get("image_path"), "awayLogo":away.get("image_path"),
        "homeGoals":goals("home"), "awayGoals":goals("away")
    }

from history_window import fetch_history_window

try:
    all_items, effective_history_lookback_days, start_date = fetch_history_window(
        fetch_fixture_window,
        today=today,
        window_end=end_date,
        requested_days=HISTORY_LOOKBACK_DAYS,
        fallback_days=FALLBACK_HISTORY_LOOKBACK_DAYS,
    )
    if effective_history_lookback_days < HISTORY_LOOKBACK_DAYS:
        print(
            "::warning::Sportmonks denied the extended history window (HTTP 403); "
            "the incomplete attempt was discarded and the complete 730-day window was fetched."
        )
except urllib.error.HTTPError as exc:
    # Report provider details without printing request headers or the token.
    try:
        detail = exc.read().decode("utf-8", errors="replace")[:1200]
    except Exception:
        detail = "No response details supplied."
    if exc.code == 429:
        # A provider quota reset is temporary, not a code failure. Tell the
        # workflow to skip downstream generation and keep all existing data.
        write_refresh_status("RATE_LIMITED", f"HTTP 429: {detail}")
        output_path = os.environ.get("GITHUB_OUTPUT")
        if output_path:
            with open(output_path, "a", encoding="utf-8") as output:
                output.write("rate_limited=true\n")
        print(f"::warning::Sportmonks rate limit reached. Existing fixture, history and prediction data preserved; refresh will retry on the next scheduled run. Provider detail: {detail}")
        sys.exit(0)
    write_refresh_status("ERROR", f"HTTP {exc.code}: {detail}")
    print(f"Sportmonks refresh failed: HTTP {exc.code}. Provider response: {detail}. Existing data preserved.", file=sys.stderr)
    sys.exit(3)
except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError, ValueError) as exc:
    write_refresh_status("ERROR", f"{type(exc).__name__}: {exc}")
    print(f"Sportmonks refresh failed: {exc}. Existing data preserved.", file=sys.stderr)
    sys.exit(3)

league_audit_error = None
try:
    available_leagues = get_my_leagues()
except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError, ValueError) as exc:
    # The optional account-league endpoint must never block the main fixture feed.
    available_leagues = []
    league_audit_error = f"{type(exc).__name__}: {exc}"
    print(f"League availability audit unavailable ({league_audit_error}); continuing with leagues returned by fixtures.")
items = [m for raw in all_items if (m := normalize(raw)) and m.get("id") is not None]
items = sorted({m["id"]:m for m in items}.values(), key=lambda m:m.get("timestamp") or 0)
history = [m for m in items if m.get("status") in FINISHED and isinstance(m.get("homeGoals"),int) and isinstance(m.get("awayGoals"),int)]
upcoming = [m for m in items if m.get("date") and start_date.isoformat() <= m["date"][:10] <= end_date.isoformat() and m.get("status") not in FINISHED]
league_count = len({m.get("leagueId") for m in items if m.get("leagueId") is not None})

# Refuse to replace a known-good snapshot with an unexpectedly empty or tiny
# provider response. This guard runs before any refreshed data files are written.
def stored_count(path, key):
    try:
        value = json.loads(path.read_text(encoding="utf-8")).get(key, 0)
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0
    except (OSError, json.JSONDecodeError, AttributeError):
        return 0

previous_history_count = stored_count(Path("data/history.json"), "fixtureCount")
if not items or not history:
    detail = "Sportmonks returned no usable fixtures or completed results; existing snapshots preserved."
    write_refresh_status("ERROR", detail)
    raise RuntimeError(detail)
if previous_history_count >= 100 and len(history) < max(25, int(previous_history_count * 0.10)):
    detail = (
        f"Sportmonks history safety check failed: received {len(history)} completed fixtures "
        f"against {previous_history_count} in the previous snapshot; existing snapshots preserved."
    )
    write_refresh_status("ERROR", detail)
    raise RuntimeError(detail)

# Optional match enrichment is deliberately isolated from the core fixture feed.
# If a data include is unavailable on the account, base fixtures still refresh normally.
ENRICHMENT_GROUPS = {
    "statisticsLineups": "statistics;lineups",
    "xG": "xGFixture",
    "expectedLineups": "expectedLineups",
    "sidelined": "sidelined",
    "prematchNews": "prematchNews"
}
def select_enrichment_fixtures(fixtures, limit=12):
    """Choose upcoming fixtures round-robin across competitions, oldest first."""
    ordered = sorted(
        (x for x in fixtures if isinstance(x, dict)
         and x.get("status") in {"NS", "TBD"} and x.get("id") is not None),
        key=lambda x:x.get("timestamp") or 0,
    )
    by_league = {}
    for fixture in ordered:
        league_key = fixture.get("leagueId") or fixture.get("league") or "unknown"
        by_league.setdefault(league_key, []).append(fixture)

    selected = []
    league_rows = list(by_league.values())
    offset = 0
    while len(selected) < limit:
        added = False
        for rows in league_rows:
            if offset < len(rows) and len(selected) < limit:
                selected.append(rows[offset])
                added = True
        if not added:
            break
        offset += 1
    return selected


# Optional match enrichment is the most expensive part of the refresh.
# Expand beyond the former four-fixture cap while spreading calls across
# competitions; keep a hard limit to protect provider quotas.
ENRICHMENT_FIXTURE_LIMIT = int(os.environ.get("ENRICHMENT_FIXTURE_LIMIT", "12"))
if not 1 <= ENRICHMENT_FIXTURE_LIMIT <= 24:
    raise ValueError("ENRICHMENT_FIXTURE_LIMIT must be between 1 and 24.")

enrichment_rows = []
enrichment_errors = []
denied_enrichment_groups = set()
for fixture in select_enrichment_fixtures(upcoming, ENRICHMENT_FIXTURE_LIMIT):
    record = {
        "fixtureId": fixture["id"],
        "fetchedAt": datetime.now(timezone.utc).isoformat(),
        "status": "unavailable",
        "statistics": [],
        "xGFixture": [],
        "expectedLineups": [],
        "sidelined": [],
        "prematchNews": [],
        "lineups": [],
        "errors": {}
    }
    stop_optional_calls = False
    for group, includes in ENRICHMENT_GROUPS.items():
        if stop_optional_calls:
            break
        if group in denied_enrichment_groups:
            record["errors"][group] = "Previously denied by provider; skipped to protect API quota."
            continue
        try:
            query = urllib.parse.urlencode({"include": includes})
            req = urllib.request.Request(
                f"https://api.sportmonks.com/v3/football/fixtures/{fixture['id']}?{query}",
                headers=HEADERS
            )
            with urllib.request.urlopen(req, timeout=12) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
                raise RuntimeError("Unexpected optional enrichment response.")
            raw = payload["data"]
            if group == "statisticsLineups":
                record["statistics"] = raw.get("statistics") or []
                record["lineups"] = raw.get("lineups") or []
            elif group == "xG":
                record["xGFixture"] = raw.get("xgfixture") or raw.get("xGFixture") or []
            elif group == "expectedLineups":
                record["expectedLineups"] = raw.get("expectedLineups") or raw.get("expected_lineups") or []
            elif group == "sidelined":
                record["sidelined"] = raw.get("sidelined") or []
            elif group == "prematchNews":
                record["prematchNews"] = raw.get("prematchNews") or raw.get("prematch_news") or []
            time.sleep(0.2)
        except urllib.error.HTTPError as exc:
            message = f"HTTP {exc.code}: optional {group} data unavailable"
            record["errors"][group] = message
            enrichment_errors.append({
                "fixtureId": fixture["id"], "group": group,
                "httpStatus": exc.code, "error": message,
            })
            if exc.code == 403:
                # The subscription denied this include: suppress repeated calls
                # for this group, but continue independent optional groups.
                denied_enrichment_groups.add(group)
            elif exc.code == 404:
                # A missing fixture resource makes further include requests
                # for this same fixture redundant. Stop only this fixture's
                # remaining enrichment calls; do not globally disable the
                # group because another fixture may resolve successfully.
                remaining_groups = list(ENRICHMENT_GROUPS)
                record["fixtureLookupStatus"] = "NOT_FOUND"
                record["fixtureLookupHttpStatus"] = 404
                record["skippedGroupsAfterNotFound"] = remaining_groups[
                    remaining_groups.index(group) + 1:
                ]
                stop_optional_calls = True
            # A rate limit or authentication error applies across all optional groups.
            elif exc.code in {401, 429}:
                stop_optional_calls = True
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
            message = f"{type(exc).__name__}: optional {group} data unavailable"
            record["errors"][group] = message
            enrichment_errors.append({"fixtureId": fixture["id"], "group": group, "error": message})
    has_data = any(record.get(k) for k in ("statistics", "xGFixture", "expectedLineups", "sidelined", "prematchNews", "lineups"))
    record["status"] = "available" if has_data else "unavailable"
    enrichment_rows.append(record)

FEATURE_KEYS = {
    "statistics": ("statistics",),
    "xG": ("xGFixture", "xgfixture"),
    "expectedLineups": ("expectedLineups", "expected_lineups"),
    "sidelined": ("sidelined",),
    "prematchNews": ("prematchNews", "prematch_news"),
    "lineups": ("lineups",),
}
def feature_present(record, keys):
    return any(bool(record.get(key)) for key in keys)

enrichment_coverage = {
    "requestedFixtures": len(enrichment_rows),
    "features": {
        name: {
            "availableFixtures": sum(feature_present(row, keys) for row in enrichment_rows),
            "coverageRate": round(sum(feature_present(row, keys) for row in enrichment_rows) / len(enrichment_rows), 3) if enrichment_rows else None,
            "providerErrors": sum(name in row.get("errors", {}) for row in enrichment_rows),
        }
        for name, keys in FEATURE_KEYS.items()
    },
    "note": "Feature availability is measured from returned non-empty data; unavailable optional fields are not treated as zero."
}

updated = datetime.now(timezone.utc).isoformat()
Path("data").mkdir(exist_ok=True)
Path("data/history.json").write_text(json.dumps({"updatedAt":updated,"source":"Sportmonks Football API v3","leagueCount":league_count,"lookbackDays":effective_history_lookback_days,"fixtureCount":len(history),"fixtures":history},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
fixture_league_ids = {m.get("leagueId") for m in items if m.get("leagueId") is not None}
scope_audit = audit_production_scope(
    available_leagues,
    fixture_league_ids,
    audit_available=league_audit_error is None,
)
coverage = {
    **scope_audit,
    "availabilityAuditStatus": "available" if league_audit_error is None else "unavailable",
    "availabilityAuditError": league_audit_error,
    "updatedAt": updated,
    "source": "Sportmonks Football API v3 /football/leagues",
    "availableLeagueCount": len(available_leagues) if league_audit_error is None else None,
    "fixtureLeagueCount": len(fixture_league_ids),
    "availableLeagues": available_leagues,
    "leaguesWithFixtures": sorted(fixture_league_ids),
    "availableLeaguesWithoutFixturesInWindow": [x for x in available_leagues if x["id"] not in fixture_league_ids] if league_audit_error is None else [],
    "lookbackDays": effective_history_lookback_days,
    "upcomingDays": 14,
    "subscriptionCoverageComplete": league_audit_error is None,
    "subscriptionCoverageStatus": "AVAILABLE" if league_audit_error is None else "UNVERIFIED",
    "expansionTargetMinimum": 15,
    "expansionGap": max(0, 15 - len(available_leagues)) if league_audit_error is None else None,
    "enrichmentAuditStatus": ("partial" if enrichment_errors and any(any(x.get(k) for k in ("statistics", "xGFixture", "expectedLineups", "sidelined", "prematchNews", "lineups")) for x in enrichment_rows) else ("available" if any(any(x.get(k) for k in ("statistics", "xGFixture", "expectedLineups", "sidelined", "prematchNews", "lineups")) for x in enrichment_rows) else "unavailable")),
    "enrichmentFixtureCount": sum(x.get("status") == "available" and any(x.get(k) for k in ("statistics", "xGFixture", "expectedLineups", "sidelined", "prematchNews", "lineups")) for x in enrichment_rows),
    "enrichmentRequestedFixtureCount": len(enrichment_rows),
    "enrichmentFeatureCoverage": enrichment_coverage,
    "enrichmentErrors": enrichment_errors[:8]
}
Path("data/league_coverage.json").write_text(json.dumps(coverage,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
Path("data/enrichment.json").write_text(json.dumps({"updatedAt":updated,"source":"Sportmonks Football API v3 optional fixture includes","includeGroups":ENRICHMENT_GROUPS,"fixtureCount":len(enrichment_rows),"coverage":enrichment_coverage,"fixtures":enrichment_rows},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
Path("data/fixtures.json").write_text(json.dumps({"updatedAt":updated,"timezone":"Africa/Johannesburg","source":"Sportmonks Football API v3","fixtureCount":len(upcoming),"historyCount":len(history),"historyLeagueCount":league_count,"datesRequested":[start_date.isoformat(),end_date.isoformat()],"errors":[],"fixtures":upcoming},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
# A successful provider audit proves the full set of competitions enabled on
# this subscription. The 15-league figure is a future expansion target only.
coverage_status = "AVAILABLE" if league_audit_error is None else "UNVERIFIED"
write_refresh_status(
    "HEALTHY", success=True, snapshot_updated_at=updated,
    metrics={
        "coverageStatus": coverage_status,
        "availableLeagueCount": len(available_leagues) if league_audit_error is None else None,
        "fixtureLeagueCount": league_count,
        "upcomingFixtureCount": len(upcoming),
        "historyFixtureCount": len(history),
        "subscriptionCoverageComplete": league_audit_error is None,
        "subscriptionCoverageStatus": "AVAILABLE" if league_audit_error is None else "UNVERIFIED",
        "productionLeagueCount": len(PRODUCTION_LEAGUE_IDS),
        "productionScopeCoverageStatus": scope_audit["productionScopeCoverageStatus"],
        "expansionTargetMinimum": 15,
        "expansionGap": max(0, 15 - len(available_leagues)) if league_audit_error is None else None,
    },
)
print(f"Sportmonks access: {len(available_leagues)} leagues enabled; fixtures found in {league_count} leagues. Coverage: {coverage_status}. Saved {len(upcoming)} upcoming fixtures and {len(history)} completed results.")
