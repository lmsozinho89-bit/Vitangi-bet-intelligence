import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

from scripts.backtest import evaluate


class BTTSAndStraightWinCalibrationChallengerTests(unittest.TestCase):
    def test_btts_and_straight_win_get_separate_training_only_challengers(self):
        history = []
        start = datetime(2026, 1, 1)
        for day in range(40):
            for index in range(10):
                home_goals = 2 if index < (8 if day % 2 else 6) else 0
                away_goals = 1 if (index + day) % 3 else 0
                history.append({
                    "id": day * 10 + index + 1,
                    "leagueId": 100,
                    "league": "Calibration Test League",
                    "status": "FT",
                    "date": (start + timedelta(days=day)).isoformat() + "Z",
                    "home": f"Home {index}",
                    "away": f"Away {index}",
                    "homeGoals": home_goals,
                    "awayGoals": away_goals,
                })

        def prediction(_fixture, _prior, **_kwargs):
            return {
                "status": "ESTIMATED",
                "markets": {
                    "btts": {"probability": 0.76, "minimum": 0.75},
                    "straight_win": {
                        "probability": 0.78,
                        "minimum": 0.75,
                        "selection": "HOME",
                    },
                },
            }

        with patch("scripts.backtest.estimate_fixture", side_effect=prediction):
            result = evaluate(history)

        markets = result["recentChronologicalHoldout"]["markets"]
        btts = markets["btts"]["calibrationChallenger"]
        straight = markets["straight_win"]["calibrationChallenger"]

        self.assertEqual(btts["market"], "btts")
        self.assertEqual(straight["market"], "straight_win")
        self.assertFalse(btts["outerHoldoutUsedForSelection"])
        self.assertFalse(straight["outerHoldoutUsedForSelection"])
        self.assertEqual(btts["method"], "non_overlapping_rolling_origin_folds")
        self.assertEqual(straight["method"], "non_overlapping_rolling_origin_folds")
        self.assertEqual(btts["foldCount"], 3)
        self.assertEqual(straight["foldCount"], 3)
        expected_strengths = [0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 1.00]
        self.assertEqual(btts["strengthsTested"], expected_strengths)
        self.assertEqual(straight["strengthsTested"], expected_strengths)
        self.assertEqual(
            [row["strength"] for row in btts["candidateStrengths"]],
            expected_strengths,
        )
        self.assertEqual(
            [row["strength"] for row in straight["candidateStrengths"]],
            expected_strengths,
        )
        self.assertNotEqual(
            btts["candidateStrengths"][0]["folds"][0]["rawBrierScore"],
            straight["candidateStrengths"][0]["folds"][0]["rawBrierScore"],
        )


if __name__ == "__main__":
    unittest.main()
