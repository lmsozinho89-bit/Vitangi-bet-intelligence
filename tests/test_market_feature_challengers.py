import unittest
from datetime import datetime, timedelta

from scripts.market_feature_challengers import (
    BTTS_KEYS, STRAIGHT_KEYS, extract_btts_features, extract_straight_features,
    evaluate_market_challenger,
)


class MarketFeatureChallengerTests(unittest.TestCase):
    def prediction(self):
        return {
            "status": "ESTIMATED",
            "markets": {
                "btts": {"probability": 0.62, "rawProbability": 0.60},
                "straight_win": {"probability": 0.72},
            },
            "marketPriorModel": {"rawBttsProbability": 0.58, "leagueBttsRate": 0.54},
            "expectedGoals": {"home": 1.7, "away": 1.2},
            "matchOutcomeProbabilities": {"homeWin": 0.55, "draw": 0.25, "awayWin": 0.20},
            "form": {
                "home": {"matches": 8, "bttsRate": 0.6, "goalsForAvg": 1.8, "cleanSheetRate": 0.3, "failedToScoreRate": 0.15},
                "away": {"matches": 8, "bttsRate": 0.5, "goalsForAvg": 1.1, "cleanSheetRate": 0.2, "failedToScoreRate": 0.20},
                "homeAtHome": {"matches": 3, "failedToScoreRate": 0.2, "cleanSheetRate": 0.3},
                "awayAway": {"matches": 2, "failedToScoreRate": 0.4, "cleanSheetRate": 0.2},
            },
            "leagueBaseline": {"homeWinRate": 0.45, "awayWinRate": 0.30},
        }

    def test_extractors_return_fixed_finite_prior_only_vectors(self):
        prediction = self.prediction()
        btts = extract_btts_features(prediction)
        straight = extract_straight_features(prediction)
        self.assertEqual(len(btts), len(BTTS_KEYS))
        self.assertTrue(all(isinstance(x, float) for x in btts))
        self.assertEqual(len(straight[0]), len(STRAIGHT_KEYS))
        self.assertEqual(straight[1], "HOME")

    def test_extractors_fail_closed_for_non_estimated_prediction(self):
        self.assertIsNone(extract_btts_features({"status": "INSUFFICIENT_DATA"}))
        self.assertIsNone(extract_straight_features({"status": "INSUFFICIENT_DATA"}))

    def test_empty_venue_history_falls_back_to_observed_overall_form(self):
        prediction = self.prediction()
        prediction["form"]["homeAtHome"] = {"matches": 0}
        prediction["form"]["awayAway"] = {"matches": 0}
        features = extract_btts_features(prediction)
        self.assertIsNotNone(features)
        self.assertAlmostEqual(features[BTTS_KEYS.index("home_scoring_rate")], 0.85)
        self.assertAlmostEqual(features[BTTS_KEYS.index("away_scoring_rate")], 0.80)

    def test_missing_required_feature_is_rejected_instead_of_imputed(self):
        prediction = self.prediction()
        del prediction["marketPriorModel"]["leagueBttsRate"]
        self.assertIsNone(extract_btts_features(prediction))
        prediction = self.prediction()
        del prediction["form"]["home"]["goalsForAvg"]
        self.assertIsNone(extract_straight_features(prediction))

    def test_incoherent_three_outcome_vector_is_rejected(self):
        prediction = self.prediction()
        prediction["matchOutcomeProbabilities"]["draw"] = 0.35
        self.assertIsNone(extract_straight_features(prediction))

    def test_invalid_probability_and_negative_expected_goals_are_rejected(self):
        prediction = self.prediction()
        prediction["markets"]["btts"]["rawProbability"] = float("nan")
        self.assertIsNone(extract_btts_features(prediction))
        prediction = self.prediction()
        prediction["expectedGoals"]["home"] = -0.1
        self.assertIsNone(extract_straight_features(prediction))

    def test_challenger_does_not_use_outer_holdout_for_selection(self):
        start = datetime(2025, 1, 1)
        rows = [
            (start + timedelta(days=day), [0.0, 1.0], 0.60, day % 2)
            for day in range(200)
        ]
        report = evaluate_market_challenger(
            rows, ("feature_a", "feature_b"),
            minimum_training=10, minimum_validation=5,
        )
        self.assertFalse(report["outerHoldoutUsedForSelection"])
        self.assertFalse(report["activationAllowed"])
        self.assertEqual(report["outerHoldoutObservations"], 40)
        self.assertEqual(report["innerFoldCount"], 3)

    def test_invalid_boolean_and_non_finite_rows_are_rejected(self):
        start = datetime(2025, 1, 1)
        rows = [
            (start + timedelta(days=day), [0.0, 1.0], 0.60, day % 2)
            for day in range(20)
        ]
        rows.extend([
            (start + timedelta(days=21), [True, 1.0], 0.60, 1),
            (start + timedelta(days=22), [float("nan"), 1.0], 0.60, 1),
            (start + timedelta(days=23), [0.0, 1.0], True, 1),
        ])
        report = evaluate_market_challenger(
            rows, ("feature_a", "feature_b"),
            minimum_training=10, minimum_validation=5,
        )
        self.assertEqual(report["observations"], 20)
        self.assertFalse(report["activationAllowed"])


if __name__ == "__main__":
    unittest.main()
