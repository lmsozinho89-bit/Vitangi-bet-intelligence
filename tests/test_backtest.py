import unittest
from scripts.backtest import outcomes


class BacktestTests(unittest.TestCase):
    def test_market_outcomes(self):
        match = {"homeGoals": 2, "awayGoals": 1}
        result = outcomes(match)
        self.assertEqual(result["over_1_5"], 1)
        self.assertEqual(result["over_2_5"], 1)
        self.assertEqual(result["under_2_5"], 0)
        self.assertEqual(result["under_3_5"], 1)
        self.assertEqual(result["either_team_to_score"], 1)
        self.assertEqual(result["home_team_to_score"], 1)
        self.assertEqual(result["away_team_to_score"], 1)
        self.assertEqual(result["btts"], 1)
        self.assertEqual(result["straight_win"], 1)

    def test_draw_is_not_a_straight_win(self):
        result = outcomes({"homeGoals": 1, "awayGoals": 1})
        self.assertEqual(result["straight_win"], 0)
