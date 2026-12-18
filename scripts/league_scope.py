"""Fail-closed allowlist for the six registered VITANGI competitions."""

REGISTERED_LEAGUE_IDS = frozenset({82, 271, 1659, 8, 501, 513})


def is_registered_league(league_id):
    """Accept only an exact registered numeric league identifier."""
    if isinstance(league_id, bool):
        return False
    if isinstance(league_id, int):
        return league_id in REGISTERED_LEAGUE_IDS
    if isinstance(league_id, str):
        value = league_id.strip()
        return value.isdecimal() and int(value) in REGISTERED_LEAGUE_IDS
    return False


def filter_registered_fixtures(fixtures):
    """Keep only fixtures belonging to the fixed registered league scope."""
    return [
        fixture for fixture in fixtures
        if isinstance(fixture, dict) and is_registered_league(fixture.get("leagueId"))
    ]
