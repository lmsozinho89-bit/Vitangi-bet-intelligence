import unittest
from scripts.match_intelligence import team_profile, league_baseline, head_to_head, enrichment_availability


class MatchIntelligenceTests(unittest.TestCase):
    def setUp(self):
        self.history = [
            {"status":"FT","home":"Alpha","away":"Beta","homeId":1,"awayId":2,"homeGoals":2,"awayGoals":1,"leagueId":8,"league":"Premier League"},
            {"status":"FT","home":"Beta","away":"Alpha","homeId":2,"awayId":1,"homeGoals":0,"awayGoals":1,"leagueId":8,"league":"Premier League"},
            {"status":"FT","home":"Alpha","away":"Gamma","homeId":1,"awayId":3,"homeGoals":0,"awayGoals":0,"leagueId":8,"league":"Premier League"},
        ]

    def test_team_profile_goal_patterns(self):
        result = team_profile(self.history, "Alpha", 1)
        self.assertEqual(result["matches"], 3)
        self.assertAlmostEqual(result["goalsForAvg"], 1.0)
        self.assertAlmostEqual(result["cleanSheetRate"], 0.667)
        self.assertAlmostEqual(result["failedToScoreRate"], 0.333)

    def test_league_baseline_uses_only_selected_league(self):
        result = league_baseline(self.history, 8)
        self.assertEqual(result["matches"], 3)
        self.assertEqual(result["status"], "AVAILABLE")
        self.assertEqual(league_baseline(self.history, 999)["matches"], 0)

    def test_head_to_head_respects_home_away_identity(self):
        result = head_to_head(self.history, {"home":"Alpha","away":"Beta","homeId":1,"awayId":2})
        self.assertEqual(result["matches"], 2)
        self.assertEqual(result["homeWins"], 2)
        self.assertEqual(result["awayWins"], 0)

    def test_enrichment_flags_are_explicit(self):
        flags = enrichment_availability({"statistics":[{"type_id":1}],"xGFixture":[],"expectedLineups":[{"team_id":1}]})
        self.assertTrue(flags["statistics"])
        self.assertFalse(flags["xg"])
        self.assertTrue(flags["expectedLineups"])
        self.assertFalse(flags["teamNews"])


if __name__ == "__main__":
    unittest.main()
