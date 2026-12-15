import unittest
from datetime import datetime, timedelta

from scripts.backtest import _compare_calibration_strengths


class Over15CalibrationChallengerTests(unittest.TestCase):
    def test_compares_all_strengths_on_training_only_rolling_folds(self):
        rows = []
        start = datetime(2026, 1, 1)
        for day in range(40):
            probability = 0.82 if day % 2 else 0.68
            success_count = 8 if day % 2 else 6
            for index in range(10):
                rows.append((
                    start + timedelta(days=day),
                    probability,
                    int(index < success_count),
                ))

        report = _compare_calibration_strengths(rows)
        expected_strengths = [0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 1.00]

        self.assertEqual(report["method"], "non_overlapping_rolling_origin_folds")
        self.assertEqual(report["foldCount"], 3)
        self.assertEqual(report["strengthsTested"], expected_strengths)
        self.assertEqual(
            [candidate["strength"] for candidate in report["candidateStrengths"]],
            expected_strengths,
        )
        self.assertFalse(report["outerHoldoutUsedForSelection"])
        for candidate in report["candidateStrengths"]:
            self.assertEqual(len(candidate["folds"]), 3)
            self.assertIn("eligible", candidate)
            for fold in candidate["folds"]:
                self.assertGreaterEqual(fold["fitObservations"], 100)
                self.assertGreaterEqual(fold["validationObservations"], 30)

    def test_insufficient_history_fails_closed(self):
        rows = [
            (datetime(2026, 1, 1) + timedelta(days=day), 0.8, day % 2)
            for day in range(4)
        ]
        report = _compare_calibration_strengths(rows)
        self.assertEqual(report["status"], "INSUFFICIENT_ROLLING_VALIDATION")
        self.assertEqual(report["candidateStrengths"], [])
        self.assertEqual(
            report["strengthsTested"],
            [0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 1.00],
        )
        self.assertIsNone(report["selectedStrength"])
        self.assertFalse(report["outerHoldoutUsedForSelection"])


if __name__ == "__main__":
    unittest.main()
