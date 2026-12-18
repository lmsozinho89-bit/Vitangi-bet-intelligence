"""Fail-closed allowlist for the six registered VITANGI competitions."""

REGISTERED_LEAGUE_IDS = frozenset({82, 271, 1659, 8, 501, 513})


def is_registered_league(league_id):
    """Accept only an exact registered numeric league identifier."""
    try:
        return int(league_id) in REGISTERED_LEAGUE_IDS and str(league_id).strip() not in {"", "None"}
    except (TypeError, ValueError):
        return False


def filter_registered_fixtures(fixtures):
    """Keep only fixtures belonging to the fixed registered league scope."""
    return [
        fixture for fixture in fixtures
        if isinstance(fixture, dict) and is_registered_league(fixture.get("leagueId"))
    ]
