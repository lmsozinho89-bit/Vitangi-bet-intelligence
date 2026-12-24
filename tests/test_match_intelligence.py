import unittest
from scripts.match_intelligence import team_profile, league_baseline, head_to_head, enrichment_availability, extract_xg, elo_ratings


class MatchIntelligenceTests(unittest.TestCase):
    def setUp(self):
        self.history = [
            {"status":"FT","home":"Alpha","away":"Beta","homeId":1,"awayId":2,"homeGoals":2,"awayGoals":1,"leagueId":8,"league":"Premier League"},
            {"status":"FT","home":"Beta","away":"Alpha","homeId":2,"awayId":1,"homeGoals":0,"awayGoals":1,"leagueId":8,"league":"Premier League"},
            {"status":"FT","home":"Alpha","away":"Gamma","homeId":1,"awayId":3,"homeGoals":0,"awayGoals":0,"leagueId":8,"league":"Premier League"},
        ]

    def test_invalid_scores_are_excluded_from_profiles_and_league_rates(self):
        dirty = self.history + [
            {"status":"FT","home":"Alpha","away":"Bad","homeGoals":True,"awayGoals":0,"leagueId":8},
            {"status":"FT","home":"Alpha","away":"Negative","homeGoals":-1,"awayGoals":0,"leagueId":8},
            {"status":"FT","home":"Alpha","away":"Alpha","homeGoals":4,"awayGoals":0,"leagueId":8},
        ]
        self.assertEqual(team_profile(dirty, "Alpha", 1)["matches"], 3)
        self.assertEqual(league_baseline(dirty, 8)["matches"], 3)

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
        self.assertAlmostEqual(result["homeScoringRate"], 1 / 3, places=3)
        self.assertAlmostEqual(result["awayScoringRate"], 2 / 3, places=3)
        self.assertAlmostEqual(result["homeWinRate"], 1 / 3, places=3)
        self.assertAlmostEqual(result["drawRate"], 1 / 3, places=3)
        self.assertAlmostEqual(result["awayWinRate"], 1 / 3, places=3)
        self.assertEqual(league_baseline(self.history, 999)["matches"], 0)

    def test_competition_type_priors_do_not_mix_women_with_mens_leagues(self):
        women_target = [
            {"status":"FT","home":"W1","away":"W2","homeGoals":1,"awayGoals":0,"leagueId":20,"league":"Women's League","type":"women"},
            {"status":"FT","home":"W3","away":"W4","homeGoals":1,"awayGoals":1,"leagueId":20,"league":"Women's League","type":"women"},
        ]
        comparable_women = [
            {"status":"FT","home":"X1","away":"X2","homeGoals":0,"awayGoals":0,"leagueId":21,"league":"Other Women's League","type":"women"},
            {"status":"FT","home":"X3","away":"X4","homeGoals":0,"awayGoals":0,"leagueId":21,"league":"Other Women's League","type":"women"},
        ]
        unrelated_men = [
            {"status":"FT","home":f"M{i}","away":f"N{i}","homeGoals":5,"awayGoals":4,"leagueId":22,"league":"Men's League","type":"men"}
            for i in range(20)
        ]
        result = league_baseline(
            women_target + comparable_women + unrelated_men,
            20,
            competition_type="women",
        )
        self.assertEqual(result["comparisonMatches"], 2)
        self.assertEqual(result["comparisonType"], "women")
        self.assertEqual(result["baselineMethod"], "competition rates shrunk toward leave-one-league-out same-type rates")
        self.assertLess(result["goalsPerMatch"], 2.0)

    def test_known_competition_type_does_not_fall_back_to_unrelated_types(self):
        target = [
            {"status":"FT","home":"W1","away":"W2","homeGoals":1,"awayGoals":0,"leagueId":30,"type":"women"},
            {"status":"FT","home":"W3","away":"W4","homeGoals":0,"awayGoals":1,"leagueId":30,"type":"women"},
        ]
        men = [
            {"status":"FT","home":"M1","away":"M2","homeGoals":5,"awayGoals":4,"leagueId":31,"type":"men"}
        ]
        result = league_baseline(target + men, 30, competition_type="women")
        self.assertEqual(result["comparisonMatches"], 0)
        self.assertEqual(result["priorMatches"], 0)
        self.assertEqual(result["bttsRate"], result["rawRates"]["bttsRate"])


    def test_unknown_competition_type_never_borrows_from_classified_leagues(self):
        unknown_target = [
            {"status":"FT","home":"U1","away":"U2","homeGoals":1,"awayGoals":0,"leagueId":40},
            {"status":"FT","home":"U3","away":"U4","homeGoals":0,"awayGoals":1,"leagueId":40},
        ]
        classified_men = [
            {"status":"FT","home":f"M{i}","away":f"N{i}","homeGoals":5,"awayGoals":4,"leagueId":41,"type":"men"}
            for i in range(20)
        ]
        result = league_baseline(unknown_target + classified_men, 40)
        self.assertEqual(result["comparisonMatches"], 0)
        self.assertEqual(result["priorMatches"], 0)
        self.assertEqual(result["goalsPerMatch"], result["rawRates"]["goalsPerMatch"])
        self.assertEqual(
            result["baselineMethod"],
            "competition rates shrunk toward leave-one-league-out legacy untyped rates",
        )

    def test_unknown_competition_type_uses_only_legacy_untyped_comparators(self):
        unknown_target = [
            {"status":"FT","home":"U1","away":"U2","homeGoals":1,"awayGoals":0,"leagueId":42},
            {"status":"FT","home":"U3","away":"U4","homeGoals":0,"awayGoals":1,"leagueId":42},
        ]
        legacy_comparator = [
            {"status":"FT","home":"L1","away":"L2","homeGoals":1,"awayGoals":0,"leagueId":43}
        ]
        classified_men = [
            {"status":"FT","home":f"M{i}","away":f"N{i}","homeGoals":5,"awayGoals":4,"leagueId":44,"type":"men"}
            for i in range(20)
        ]
        result = league_baseline(unknown_target + legacy_comparator + classified_men, 42)
        self.assertEqual(result["comparisonMatches"], 1)
        self.assertEqual(result["priorMatches"], 1.0)
        self.assertAlmostEqual(result["goalsPerMatch"], 1.0, places=3)

    def test_small_league_rates_are_shrunk_toward_other_competitions(self):
        other = [
            {"status":"FT","home":"C","away":"D","homeGoals":2,"awayGoals":1,"leagueId":9,"league":"Other"},
            {"status":"FT","home":"E","away":"F","homeGoals":3,"awayGoals":2,"leagueId":9,"league":"Other"},
            {"status":"FT","home":"G","away":"H","homeGoals":1,"awayGoals":1,"leagueId":9,"league":"Other"},
        ]
        result = league_baseline(self.history + other, 8, prior_matches=20)
        raw_rate = result["rawRates"]["bttsRate"]
        other_rate = 1.0
        self.assertGreater(result["shrinkageWeight"], 0)
        self.assertGreater(result["bttsRate"], raw_rate)
        self.assertLess(result["bttsRate"], other_rate)
        self.assertEqual(result["comparisonMatches"], 3)
        self.assertEqual(result["baselineMethod"], "competition rates shrunk toward leave-one-league-out legacy untyped rates")

    def test_league_baseline_does_not_shrink_when_no_comparison_league_exists(self):
        result = league_baseline(self.history, 8)
        self.assertEqual(result["priorMatches"], 0)
        self.assertEqual(result["shrinkageWeight"], 0)
        self.assertEqual(result["bttsRate"], result["rawRates"]["bttsRate"])

    def test_head_to_head_respects_home_away_identity(self):
        result = head_to_head(self.history, {"home":"Alpha","away":"Beta","homeId":1,"awayId":2})
        self.assertEqual(result["matches"], 2)
        self.assertEqual(result["homeWins"], 2)
        self.assertEqual(result["awayWins"], 0)

    def test_elo_ratings_are_chronological_and_competition_scoped(self):
        history = [
            {"status":"FT","home":"Alpha","away":"Beta","homeGoals":2,"awayGoals":0,"date":"2026-01-01","leagueId":8},
            {"status":"FT","home":"Alpha","away":"Beta","homeGoals":3,"awayGoals":0,"date":"2026-01-08","leagueId":8},
            {"status":"FT","home":"Alpha","away":"Beta","homeGoals":1,"awayGoals":0,"date":"2026-01-15","leagueId":8},
            {"status":"FT","home":"Alpha","away":"Beta","homeGoals":2,"awayGoals":1,"date":"2026-01-22","leagueId":8},
            {"status":"FT","home":"Alpha","away":"Beta","homeGoals":2,"awayGoals":0,"date":"2026-01-29","leagueId":8},
            {"status":"FT","home":"Alpha","away":"Beta","homeGoals":4,"awayGoals":0,"date":"2026-02-05","leagueId":8},
            {"status":"FT","home":"Alpha","away":"Beta","homeGoals":0,"awayGoals":5,"date":"2026-02-06","leagueId":9},
        ]
        result = elo_ratings(history, {"home":"Alpha","away":"Beta","leagueId":8})
        self.assertGreater(result["homeRating"], result["awayRating"])
        self.assertGreater(result["expectedHomeScore"], 0.5)
        self.assertEqual(result["homeMatches"], 6)
        self.assertEqual(result["awayMatches"], 6)

    def test_xg_is_matched_by_home_away_and_metric_type(self):
        fixture = {"homeId": 1, "awayId": 2}
        enrichment = {"xgfixture": [
            {"type_id": 5304, "location": "home", "data": {"value": 1.23456}},
            {"type_id": 5304, "location": "away", "data": {"value": 0.8}},
            {"type_id": 5305, "participant_id": 1, "data": {"value": 1.7}},
        ]}
        result = extract_xg(enrichment, fixture)
        self.assertEqual(result["homeXg"], 1.235)
        self.assertEqual(result["awayXg"], 0.8)
        self.assertEqual(result["homeXgot"], 1.7)
        self.assertIsNone(result["awayXgot"])

    def test_enrichment_flags_are_explicit(self):
        flags = enrichment_availability({"statistics":[{"type_id":1}],"xGFixture":[],"expectedLineups":[{"team_id":1}]})
        self.assertTrue(flags["statistics"])
        self.assertFalse(flags["xg"])
        self.assertTrue(flags["expectedLineups"])
        self.assertFalse(flags["teamNews"])
        self.assertEqual(flags["expectedLineupsCount"], 1)
        self.assertEqual(flags["sidelinedCount"], 0)


if __name__ == "__main__":
    unittest.main()
