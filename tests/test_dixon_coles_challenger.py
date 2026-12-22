import unittest
from datetime import date, timedelta
from scripts.dixon_coles_challenger import (
    fit_league_rho, scoreline_probabilities, evaluate_scoreline_challenger,
)


class DixonColesChallengerTests(unittest.TestCase):
    def test_scoreline_probabilities_are_coherent(self):
        result = scoreline_probabilities(1.55, 1.10, -0.08)
        self.assertAlmostEqual(result["sum"], 1.0, places=10)
        self.assertTrue(0 <= result["btts"] <= 1)
        self.assertTrue(0 <= result["homeWin"] <= 1)
        self.assertTrue(0 <= result["draw"] <= 1)
        self.assertTrue(0 <= result["awayWin"] <= 1)
        high_lambda = scoreline_probabilities(5.0, 5.0, 0.15)
        self.assertTrue(0 <= high_lambda["rhoApplied"] <= 0.15)
        self.assertAlmostEqual(high_lambda["sum"], 1.0, places=10)

    def test_independence_is_recovered_at_zero_rho(self):
        result = scoreline_probabilities(1.4, 1.1, 0.0)
        expected = (1 - __import__("math").exp(-1.4)) * (1 - __import__("math").exp(-1.1))
        self.assertAlmostEqual(result["btts"], expected, places=8)

    def test_rho_uses_only_sufficient_matching_league_history(self):
        rows = [{"status": "FT", "leagueId": 7, "homeGoals": i % 3,
                 "awayGoals": (i + 1) % 3} for i in range(100)]
        result = fit_league_rho(rows, league_id=7)
        self.assertEqual(result["status"], "FITTED")
        self.assertEqual(result["observations"], 100)
        self.assertEqual(fit_league_rho(rows[:20], league_id=7)["rho"], 0.0)
        string_id_result = fit_league_rho(rows, league_id="7")
        self.assertEqual(string_id_result["observations"], 100)
        self.assertEqual(string_id_result["status"], "FITTED")

    def test_holdout_gate_is_diagnostic_only(self):
        start = date(2025, 1, 1)
        rows = [(start + timedelta(days=i), 0.62, 0.60, i % 2) for i in range(200)]
        result = evaluate_scoreline_challenger(rows, minimum=10)
        self.assertFalse(result["outerHoldoutUsedForSelection"])
        self.assertFalse(result["activationAllowed"])
        self.assertEqual(result["outerHoldoutObservations"], 40)
        self.assertIn("brierSkillVsTrainingBaseRate", result["candidate"])
        self.assertIn("ece10", result["candidate"])
        self.assertIn("mce10", result["candidate"])
        self.assertEqual(result["trainingObservations"], 160)


if __name__ == "__main__":
    unittest.main()
