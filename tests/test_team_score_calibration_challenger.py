import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

from scripts.backtest import evaluate


class TeamScoreCalibrationChallengerTests(unittest.TestCase):
    def test_home_and_away_challengers_are_reported_independently(self):
        history = []
        start = datetime(2026, 1, 1)
        for day in range(40):
            for index in range(10):
                home_scores = int(index < (9 if day % 2 else 7))
                away_scores = int(index < (4 if day % 2 else 8))
                history.append({
                    "id": day * 10 + index + 1,
                    "leagueId": 100,
                    "league": "Calibration Test League",
                    "status": "FT",
                    "date": (start + timedelta(days=day)).isoformat() + "Z",
                    "home": f"Home {index}",
                    "away": f"Away {index}",
                    "homeGoals": home_scores,
                    "awayGoals": away_scores,
                })

        def prediction(_fixture, _prior, **_kwargs):
            return {
                "status": "ESTIMATED",
                "markets": {
                    "home_team_to_score": {"probability": 0.82, "minimum": 0.80},
                    "away_team_to_score": {"probability": 0.82, "minimum": 0.80},
                },
            }

        with patch("scripts.backtest.estimate_fixture", side_effect=prediction):
            result = evaluate(history)

        markets = result["recentChronologicalHoldout"]["markets"]
        home = markets["home_team_to_score"]["calibrationChallenger"]
        away = markets["away_team_to_score"]["calibrationChallenger"]
        self.assertEqual(home["market"], "home_team_to_score")
        self.assertEqual(home["side"], "HOME")
        self.assertEqual(away["market"], "away_team_to_score")
        self.assertEqual(away["side"], "AWAY")
        self.assertFalse(home["outerHoldoutUsedForSelection"])
        self.assertFalse(away["outerHoldoutUsedForSelection"])
        self.assertEqual(home["method"], "non_overlapping_rolling_origin_folds")
        self.assertEqual(away["method"], "non_overlapping_rolling_origin_folds")
        self.assertEqual(home["foldCount"], 3)
        self.assertEqual(away["foldCount"], 3)
        expected_strengths = [0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 1.00]
        self.assertEqual(home["strengthsTested"], expected_strengths)
        self.assertEqual(away["strengthsTested"], expected_strengths)
        self.assertEqual([item["strength"] for item in home["candidateStrengths"]], expected_strengths)
        self.assertEqual([item["strength"] for item in away["candidateStrengths"]], expected_strengths)
        self.assertNotEqual(
            home["candidateStrengths"][0]["folds"][0]["rawBrierScore"],
            away["candidateStrengths"][0]["folds"][0]["rawBrierScore"],
        )


if __name__ == "__main__":
    unittest.main()
