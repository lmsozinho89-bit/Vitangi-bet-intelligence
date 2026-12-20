import unittest

from scripts.league_scope import REGISTERED_LEAGUE_IDS, filter_registered_fixtures, is_registered_league


class RegisteredLeagueScopeTests(unittest.TestCase):
    def test_exact_six_registered_leagues_are_preserved(self):
        self.assertEqual(REGISTERED_LEAGUE_IDS, {82, 271, 1659, 8, 501, 513})
        for league_id in REGISTERED_LEAGUE_IDS:
            self.assertTrue(is_registered_league(league_id))
            self.assertTrue(is_registered_league(str(league_id)))

    def test_unregistered_and_missing_leagues_are_rejected(self):
        for league_id in (None, "", "unknown", 999999, "999999", 82.5, True, "82.5"):
            self.assertFalse(is_registered_league(league_id))

    def test_fixture_filter_does_not_admit_unregistered_competitions(self):
        fixtures = [
            {"id": 1, "leagueId": 82},
            {"id": 2, "leagueId": "271"},
            {"id": 3, "leagueId": 999999},
            {"id": 4},
            None,
        ]
        self.assertEqual(
            [row["id"] for row in filter_registered_fixtures(fixtures)],
            [1, 2],
        )

    def test_fixture_filter_preserves_registered_playoff_competition(self):
        result = filter_registered_fixtures([{"id": 9, "leagueId": 1659}])
        self.assertEqual(result, [{"id": 9, "leagueId": 1659}])


if __name__ == "__main__":
    unittest.main()
