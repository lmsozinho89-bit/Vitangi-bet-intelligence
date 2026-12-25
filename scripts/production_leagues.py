"""Immutable six-league production allowlist for VITANGI.

Sportmonks subscription coverage may grow, but fixture ingestion and production
predictions must remain limited to the six explicitly approved competitions.
"""
PRODUCTION_LEAGUES = {
    8: {"name": "Premier League", "country": "England"},
    82: {"name": "Bundesliga", "country": "Germany"},
    271: {"name": "Superliga", "country": "Denmark"},
    1659: {"name": "Superliga Play-offs", "country": "Denmark"},
    501: {"name": "Premiership", "country": "Scotland"},
    513: {"name": "Premiership Play-Offs", "country": "Scotland"},
}
PRODUCTION_LEAGUE_IDS = frozenset(PRODUCTION_LEAGUES)


def _league_id(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def is_production_league(value):
    """Return true only for an exact ID in the fixed production allowlist."""
    return _league_id(value) in PRODUCTION_LEAGUE_IDS


def audit_production_scope(available_leagues, fixture_league_ids, audit_available=True):
    """Describe subscription coverage without ever expanding the allowlist."""
    available_ids = {
        parsed for row in (available_leagues or [])
        if isinstance(row, dict)
        for parsed in [_league_id(row.get("id"))]
        if parsed is not None
    }
    fixture_ids = {
        parsed for value in (fixture_league_ids or [])
        for parsed in [_league_id(value)]
        if parsed is not None
    }
    scope_ids = set(PRODUCTION_LEAGUE_IDS)
    missing = sorted(scope_ids - available_ids) if audit_available else []
    return {
        "productionLeagueIds": sorted(scope_ids),
        "productionLeagueCount": len(scope_ids),
        "productionLeagues": [
            {"id": league_id, **PRODUCTION_LEAGUES[league_id]}
            for league_id in sorted(scope_ids)
        ],
        "productionScopeCoverageStatus": (
            "UNVERIFIED" if not audit_available else
            "AVAILABLE" if not missing else "INCOMPLETE"
        ),
        "productionScopeMissingFromSubscription": missing,
        "productionLeaguesWithoutFixturesInWindow": sorted(scope_ids - fixture_ids),
        "availableLeaguesOutsideProductionScope": (
            sorted(available_ids - scope_ids) if audit_available else []
        ),
    }
