"""Provider-neutral validation for VITANGI normalized fixture snapshots.

This module deliberately performs no network access and imports no provider SDK.
Provider adapters must normalize their records before calling validate_snapshot().
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable

FINISHED_STATUSES = frozenset({"FT", "AET", "PEN", "FTP", "AWAR"})


def _nonempty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _valid_identifier(value: Any) -> bool:
    return (
        isinstance(value, (str, int))
        and not isinstance(value, bool)
        and bool(str(value).strip())
    )


def _valid_timestamp(value: Any) -> bool:
    """Require a positive Unix timestamp so kickoff identity is timezone-stable."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _valid_kickoff(value: Any) -> bool:
    if not _nonempty_text(value):
        return False
    try:
        # Legacy snapshots retain local display time in date; timestamp is the
        # authoritative absolute instant used for identity and chronology.
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def _valid_score(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def fixture_identity(fixture: dict[str, Any]) -> tuple[str, str, str] | None:
    """Return a provider-independent identity using UTC epoch and normalized teams."""
    timestamp = fixture.get("timestamp")
    home = fixture.get("home")
    away = fixture.get("away")
    if not _valid_timestamp(timestamp) or not all(
        _nonempty_text(x) for x in (home, away)
    ):
        return None
    return (
        str(timestamp),
        " ".join(home.casefold().split()),
        " ".join(away.casefold().split()),
    )


def validate_snapshot(fixtures: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Validate normalized fixtures without changing data or contacting a provider.

    Required fields are provider-neutral: fixture ID, display kickoff, absolute
    Unix kickoff timestamp, league/team IDs and names, and status. Finished
    fixtures must include non-negative integer full-time scores.
    """
    if not isinstance(fixtures, (list, tuple)):
        raise ValueError("fixtures must be a list or tuple of normalized records")

    errors: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_identities: set[tuple[str, str, str]] = set()
    finished_count = 0
    upcoming_count = 0

    for index, fixture in enumerate(fixtures):
        if not isinstance(fixture, dict):
            errors.append({"index": index, "reason": "fixture_record_not_object"})
            continue

        required = {
            "id": _valid_identifier(fixture.get("id")),
            "date": _valid_kickoff(fixture.get("date")),
            "timestamp": _valid_timestamp(fixture.get("timestamp")),
            "leagueId": _valid_identifier(fixture.get("leagueId")),
            "league": _nonempty_text(fixture.get("league")),
            "homeId": _valid_identifier(fixture.get("homeId")),
            "home": _nonempty_text(fixture.get("home")),
            "awayId": _valid_identifier(fixture.get("awayId")),
            "away": _nonempty_text(fixture.get("away")),
            "status": _nonempty_text(fixture.get("status")),
        }
        missing = [field for field, valid in required.items() if not valid]
        if missing:
            errors.append({
                "index": index,
                "fixtureId": fixture.get("id"),
                "reason": "missing_or_invalid_required_fields",
                "fields": missing,
            })
            continue

        if str(fixture["homeId"]).strip() == str(fixture["awayId"]).strip():
            errors.append({
                "index": index,
                "fixtureId": fixture["id"],
                "reason": "home_and_away_team_ids_must_differ",
            })

        fixture_id = str(fixture["id"]).strip()
        if fixture_id in seen_ids:
            errors.append({
                "index": index,
                "fixtureId": fixture_id,
                "reason": "duplicate_fixture_id",
            })
        else:
            seen_ids.add(fixture_id)

        identity = fixture_identity(fixture)
        if identity in seen_identities:
            errors.append({
                "index": index,
                "fixtureId": fixture_id,
                "reason": "duplicate_fixture_identity",
            })
        elif identity is not None:
            seen_identities.add(identity)

        status = fixture["status"].strip().upper()
        if status in FINISHED_STATUSES:
            finished_count += 1
            if not _valid_score(fixture.get("homeGoals")) or not _valid_score(
                fixture.get("awayGoals")
            ):
                errors.append({
                    "index": index,
                    "fixtureId": fixture_id,
                    "reason": "finished_fixture_missing_valid_full_time_score",
                })
        else:
            upcoming_count += 1

    return {
        "valid": not errors,
        "fixtureCount": len(fixtures),
        "finishedFixtureCount": finished_count,
        "nonFinishedFixtureCount": upcoming_count,
        "errors": errors,
        "contractVersion": "1.1.0",
    }
