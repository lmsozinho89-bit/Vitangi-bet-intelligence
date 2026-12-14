import unittest
from unittest.mock import patch
from scripts.probability_engine import estimate_fixture, team_matches, valid_result, _scoring_probability, poisson_probabilities, _shrunk_average


class ProbabilityEngineTests(unittest.TestCase):
    def setUp(self):
        self.history = []
        for i in range(8):
            self.history.append({"status":"FT","home":"Alpha","away":f"Rival{i}","homeGoals":2,"awayGoals":0})
            self.history.append({"status":"FT","home":f"Opponent{i}","away":"Beta","homeGoals":2,"awayGoals":0})
        for i in range(4):
            self.history.append({"status":"FT","home":f"Neutral{i}","away":"Alpha","homeGoals":1,"awayGoals":2})
            self.history.append({"status":"FT","home":"Beta","away":f"NeutralAway{i}","homeGoals":1,"awayGoals":1})

    def test_finished_match_validation(self):
        self.assertTrue(valid_result(self.history[0]))
        self.assertFalse(valid_result({"status":"NS","homeGoals":None,"awayGoals":None}))
        self.assertFalse(valid_result({"status":"FT","home":"A","away":"A","homeGoals":1,"awayGoals":0}))
        self.assertFalse(valid_result({"status":"FT","home":"A","away":"B","homeGoals":True,"awayGoals":0}))
        self.assertFalse(valid_result({"status":"FT","home":"A","away":"B","homeGoals":-1,"awayGoals":0}))

    def test_venue_samples_and_market_thresholds(self):
        result = estimate_fixture({"home":"Alpha","away":"Beta"}, self.history, use_market_priors=True, use_elo=True)
        self.assertEqual(result["status"], "ESTIMATED")
        self.assertLessEqual(result["sample"]["home_all"], 8)
        self.assertLessEqual(result["sample"]["away_all"], 8)
        self.assertLessEqual(result["sample"]["home_at_home"], 5)
        self.assertLessEqual(result["sample"]["away_away"], 5)
        self.assertEqual(result["markets"]["over_1_5"]["minimum"], 0.80)
        self.assertEqual(result["markets"]["over_2_5"]["minimum"], 0.75)
        self.assertEqual(result["markets"]["under_2_5"]["minimum"], 0.75)
        self.assertEqual(result["markets"]["under_3_5"]["minimum"], 0.75)
        self.assertAlmostEqual(
            result["markets"]["over_2_5"]["probability"] + result["markets"]["under_2_5"]["probability"],
            1.0, places=4
        )
        self.assertEqual(result["markets"]["either_team_to_score"]["minimum"], 0.80)
        self.assertEqual(result["markets"]["home_team_to_score"]["minimum"], 0.80)
        self.assertEqual(result["markets"]["away_team_to_score"]["minimum"], 0.80)
        self.assertEqual(result["markets"]["btts"]["minimum"], 0.75)
        self.assertEqual(result["markets"]["straight_win"]["minimum"], 0.75)
        for market in result["markets"].values():
            self.assertFalse(market["modelValidated"])
            self.assertEqual(market["decision"], "NO BET")
        self.assertIn(result["markets"]["straight_win"]["selection"], {"HOME","AWAY"})
        outcome_probs = result["matchOutcomeProbabilities"]
        self.assertAlmostEqual(
            outcome_probs["homeWin"] + outcome_probs["draw"] + outcome_probs["awayWin"],
            1.0, places=4
        )
        straight = result["markets"]["straight_win"]
        self.assertEqual(straight["selectionProbability"], straight["probability"])
        self.assertEqual(
            straight["probability"],
            straight["homeWinProbability"] if straight["selection"] == "HOME"
            else straight["awayWinProbability"]
        )
        self.assertGreaterEqual(straight["drawProbability"], 0.0)
        self.assertGreater(result["expectedGoals"]["home"], 0)
        self.assertGreater(result["expectedGoals"]["away"], 0)
        self.assertIn("venue rates", result["teamScoringModel"]["method"])
        self.assertEqual(result["teamScoringModel"]["priorMatches"], 4)
        prior_model = result["marketPriorModel"]
        self.assertGreaterEqual(
            prior_model["adjustedBttsProbability"],
            min(prior_model["rawBttsProbability"], prior_model["leagueBttsRate"]),
        )
        self.assertLessEqual(
            prior_model["adjustedBttsProbability"],
            max(prior_model["rawBttsProbability"], prior_model["leagueBttsRate"]),
        )
        self.assertEqual(prior_model["formEvidenceMatches"], 8)
        self.assertEqual(prior_model["leaguePriorMatches"], 4)
        self.assertEqual(prior_model["outcomePriorMatches"], 8)
        self.assertTrue(result["eloModel"]["applied"])
        self.assertEqual(result["eloModel"]["blendWeight"], 0.35)
        legacy = estimate_fixture(
            {"home":"Alpha","away":"Beta"}, self.history,
            use_market_priors=False, use_elo=False,
        )
        self.assertFalse(legacy["eloModel"]["applied"])
        self.assertFalse(legacy["marketPriorModel"]["applied"])
        self.assertAlmostEqual(
            legacy["markets"]["btts"]["probability"],
            legacy["marketPriorModel"]["rawBttsProbability"],
            places=4,
        )
        self.assertAlmostEqual(
            prior_model["adjustedBttsProbability"],
            (prior_model["rawBttsProbability"] * 8 + prior_model["leagueBttsRate"] * 4) / 12,
            places=4,
        )


    def test_experimental_market_priors_and_elo_are_disabled_by_default(self):
        result = estimate_fixture({"home": "Alpha", "away": "Beta"}, self.history)
        self.assertFalse(result["marketPriorModel"]["applied"])
        self.assertFalse(result["eloModel"]["applied"])
        self.assertEqual(result["eloModel"]["blendWeight"], 0.0)


    def test_market_prior_falls_back_when_league_outcome_rates_are_missing(self):
        partial_baseline = {
            "matches": 10,
            "homeGoalsPerMatch": 1.5,
            "awayGoalsPerMatch": 1.2,
            "homeScoringRate": 0.7,
            "awayScoringRate": 0.65,
        }
        with patch("scripts.probability_engine.league_baseline", return_value=partial_baseline):
            result = estimate_fixture(
                {"home": "Alpha", "away": "Beta"}, self.history,
                use_market_priors=True, use_elo=False,
            )
        self.assertEqual(result["status"], "ESTIMATED")
        self.assertTrue(result["marketPriorModel"]["applied"])
        self.assertGreaterEqual(result["marketPriorModel"]["adjustedBttsProbability"], 0.0)
        self.assertLessEqual(result["marketPriorModel"]["adjustedBttsProbability"], 1.0)

    def test_shrinkage_reduces_extreme_small_sample_rates(self):
        self.assertAlmostEqual(_shrunk_average([4.0], 2.0, prior_matches=4), 2.4)
        self.assertEqual(_shrunk_average([], 1.7), 1.7)

    def test_expected_goals_use_league_relative_attack_and_defence(self):
        history = []
        for i in range(5):
            history.append({
                "status": "FT", "home": "Alpha", "away": f"HomeRival{i}",
                "homeId": 1, "awayId": 100 + i, "leagueId": 10,
                "homeGoals": 3, "awayGoals": 0,
            })
            history.append({
                "status": "FT", "home": f"AwayRival{i}", "away": "Beta",
                "homeId": 200 + i, "awayId": 2, "leagueId": 10,
                "homeGoals": 0, "awayGoals": 2,
            })
        result = estimate_fixture(
            {"home": "Alpha", "away": "Beta", "homeId": 1, "awayId": 2, "leagueId": 10},
            history,
        )
        self.assertEqual(result["status"], "ESTIMATED")
        self.assertEqual(result["teamScoringModel"]["leaguePriorSource"], "competition")
        self.assertAlmostEqual(result["expectedGoals"]["home"], 1.037, places=3)
        self.assertAlmostEqual(result["expectedGoals"]["away"], 0.691, places=3)

    def test_poisson_distribution_captures_tail_without_fixed_ten_goal_cutoff(self):
        probabilities = poisson_probabilities(5.0)
        self.assertGreater(len(probabilities), 11)
        self.assertAlmostEqual(sum(probabilities), 1.0, places=10)
        self.assertGreater(probabilities[11], 0.0)

    def test_poisson_distribution_handles_zero_and_rejects_invalid_lambda(self):
        self.assertEqual(poisson_probabilities(0.0), [1.0])
        with self.assertRaises(ValueError):
            poisson_probabilities(-0.1)
        with self.assertRaises(ValueError):
            poisson_probabilities(float("nan"))

    def test_team_scoring_probability_blends_poisson_with_venue_rate(self):
        high_scoring = [(2, 0, "home")] * 5
        low_scoring = [(0, 1, "home")] * 5
        high = _scoring_probability(0.5, high_scoring, 0.55)
        low = _scoring_probability(0.5, low_scoring, 0.55)
        self.assertGreater(high, 0.5)
        self.assertLess(low, 0.5)
        self.assertGreaterEqual(high, 0)
        self.assertLessEqual(high, 1)

    def test_insufficient_history_is_no_bet(self):
        result = estimate_fixture({"home":"New","away":"Team"}, self.history)
        self.assertEqual(result["status"], "INSUFFICIENT_DATA")
        self.assertEqual(result["markets"], {})

    def test_team_matches_selects_latest_results_even_when_feed_is_shuffled(self):
        rows = [
            {"status":"FT","home":"Alpha","away":"Rival","homeGoals":1,"awayGoals":0,"date":"2026-01-01"},
            {"status":"FT","home":"Alpha","away":"Rival","homeGoals":3,"awayGoals":0,"date":"2026-03-01"},
            {"status":"FT","home":"Alpha","away":"Rival","homeGoals":2,"awayGoals":0,"date":"2026-02-01"},
        ]
        selected = team_matches(rows, "Alpha")
        self.assertEqual([item[0] for item in selected], [1, 2, 3])
        self.assertEqual([item[0] for item in selected[-2:]], [2, 3])

    def test_estimate_fixture_excludes_results_after_kickoff(self):
        history = []
        for day in range(1, 6):
            history.append({
                "status": "FT", "home": "Alpha", "away": f"Rival{day}",
                "homeGoals": 2, "awayGoals": 0,
                "date": f"2026-01-{day:02d}T12:00:00Z",
                "leagueId": 77,
            })
            history.append({
                "status": "FT", "home": f"Opponent{day}", "away": "Beta",
                "homeGoals": 1, "awayGoals": 1,
                "date": f"2026-01-{day:02d}T14:00:00Z",
                "leagueId": 77,
            })
        # This result is after the target fixture and must not affect its form
        # or competition baseline, even if it is present in the supplied feed.
        history.append({
            "status": "FT", "home": "Alpha", "away": "FutureRival",
            "homeGoals": 8, "awayGoals": 0,
            "date": "2026-02-02T12:00:00Z", "leagueId": 77,
        })

        result = estimate_fixture({
            "home": "Alpha", "away": "Beta", "leagueId": 77,
            "date": "2026-02-01T12:00:00Z",
        }, history)

        self.assertEqual(result["status"], "ESTIMATED")
        self.assertEqual(result["sample"]["home_all"], 5)
        self.assertEqual(result["sample"]["away_all"], 5)
        self.assertEqual(result["leagueBaseline"]["matches"], 10)


    def test_direct_script_import_exposes_elo_ratings_fallback(self):
        import subprocess
        import sys
        subprocess.run(
            [sys.executable, "-c", "import sys; sys.path.insert(0, 'scripts'); import probability_engine; assert callable(probability_engine.elo_ratings)"],
            check=True,
        )

    def test_team_matches_does_not_count_wrong_venue(self):
        home_only = team_matches(self.history, "Alpha", "home")
        self.assertTrue(all(item[2] == "home" for item in home_only))


if __name__ == "__main__":
    unittest.main()
