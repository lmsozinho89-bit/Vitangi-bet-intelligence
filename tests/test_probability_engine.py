import unittest
from scripts.probability_engine import estimate_fixture, team_matches, valid_result

class ProbabilityEngineTests(unittest.TestCase):
    def setUp(self):
        self.history = []
        # Five home wins for Alpha at home and five away losses for Beta away.
        for i in range(5):
            self.history.append({"status":"FT","home":"Alpha","away":f"Rival{i}","homeGoals":2,"awayGoals":0})
            self.history.append({"status":"FT","home":f"Opponent{i}","away":"Beta","homeGoals":2,"awayGoals":0})
        # Add enough total matches for both teams without changing venue samples.
        for i in range(5):
            self.history.append({"status":"FT","home":"Alpha","away":f"Other{i}","homeGoals":2,"awayGoals":1})
            self.history.append({"status":"FT","home":f"OtherAway{i}","away":"Beta","homeGoals":1,"awayGoals":1})

    def test_finished_match_validation(self):
        self.assertTrue(valid_result(self.history[0]))
        self.assertFalse(valid_result({"status":"NS","homeGoals":None,"awayGoals":None}))

    def test_market_thresholds_and_sample_counts(self):
        result = estimate_fixture({"home":"Alpha","away":"Beta"}, self.history)
        self.assertEqual(result["status"], "ESTIMATED")
        self.assertEqual(result["markets"]["over_1_5"]["minimum"], 0.80)
        self.assertEqual(result["markets"]["team_to_score"]["minimum"], 0.80)
        self.assertEqual(result["markets"]["btts"]["minimum"], 0.75)
        self.assertEqual(result["markets"]["straight_win"]["minimum"], 0.75)
        self.assertEqual(result["markets"]["straight_win"]["decision"], "QUALIFIED")

    def test_insufficient_history_is_no_prediction(self):
        result = estimate_fixture({"home":"New","away":"Team"}, self.history)
        self.assertEqual(result["status"], "INSUFFICIENT_DATA")
        self.assertEqual(result["markets"], {})

if __name__ == "__main__":
    unittest.main()
