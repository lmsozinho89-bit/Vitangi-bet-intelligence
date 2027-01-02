import json
import unittest
from pathlib import Path

from scripts.production_leagues import (
    PRODUCTION_LEAGUE_IDS,
    audit_production_scope,
    is_production_league,
)


class ProductionLeagueScopeTests(unittest.TestCase):
    def test_production_scope_is_exactly_the_six_current_competitions(self):
        self.assertEqual(
            PRODUCTION_LEAGUE_IDS,
            frozenset({8, 82, 271, 1659, 501, 513}),
        )
        self.assertEqual(len(PRODUCTION_LEAGUE_IDS), 6)

    def test_allowlist_accepts_only_explicit_ids(self):
        for league_id in PRODUCTION_LEAGUE_IDS:
            with self.subTest(league_id=league_id):
                self.assertTrue(is_production_league(league_id))
                self.assertTrue(is_production_league(str(league_id)))
        for value in (None, True, False, "", "unknown", 7, 999999):
            with self.subTest(value=value):
                self.assertFalse(is_production_league(value))

    def test_subscription_growth_does_not_expand_production_scope(self):
        available = [
            {"id": league_id, "name": name["name"]}
            for league_id, name in {
                league_id: {"name": "allowed"}
                for league_id in PRODUCTION_LEAGUE_IDS
            }.items()
        ] + [{"id": 777, "name": "New subscription league"}]
        audit = audit_production_scope(available, {8, 82, 271, 501, 513, 777})
        self.assertEqual(audit["productionLeagueIds"], sorted(PRODUCTION_LEAGUE_IDS))
        self.assertEqual(audit["productionLeagueCount"], 6)
        self.assertEqual(audit["productionScopeCoverageStatus"], "AVAILABLE")
        self.assertEqual(audit["availableLeaguesOutsideProductionScope"], [777])
        self.assertEqual(audit["productionLeaguesWithoutFixturesInWindow"], [1659])

    def test_missing_subscription_league_is_reported_not_silently_replaced(self):
        available = [{"id": league_id} for league_id in PRODUCTION_LEAGUE_IDS if league_id != 1659]
        audit = audit_production_scope(available, PRODUCTION_LEAGUE_IDS)
        self.assertEqual(audit["productionScopeCoverageStatus"], "INCOMPLETE")
        self.assertEqual(audit["productionScopeMissingFromSubscription"], [1659])
        self.assertEqual(audit["productionLeagueCount"], 6)

    def test_current_sportmonks_history_and_fixtures_stay_inside_allowlist(self):
        history = json.loads(Path("data/history.json").read_text(encoding="utf-8"))
        fixtures = json.loads(Path("data/fixtures.json").read_text(encoding="utf-8"))
        history_ids = {
            int(row["leagueId"]) for row in history.get("fixtures", [])
            if row.get("leagueId") is not None
        }
        fixture_ids = {
            int(row["leagueId"]) for row in fixtures.get("fixtures", [])
            if row.get("leagueId") is not None
        }
        self.assertTrue(history_ids)
        self.assertTrue(fixture_ids)
        self.assertLessEqual(history_ids, PRODUCTION_LEAGUE_IDS)
        self.assertLessEqual(fixture_ids, PRODUCTION_LEAGUE_IDS)


    def test_unavailable_subscription_audit_fails_closed_as_unverified(self):
        audit = audit_production_scope([], [], audit_available=False)
        self.assertEqual(audit["productionScopeCoverageStatus"], "UNVERIFIED")
        self.assertEqual(audit["productionLeagueIds"], sorted(PRODUCTION_LEAGUE_IDS))
        self.assertEqual(audit["availableLeaguesOutsideProductionScope"], [])


if __name__ == "__main__":
    unittest.main()
