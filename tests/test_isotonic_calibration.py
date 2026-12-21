import unittest
from datetime import date, timedelta

from scripts.isotonic_calibration import (
    _fit_bins, _apply, compare_isotonic_calibration,
)


class IsotonicCalibrationTests(unittest.TestCase):
    def test_fit_is_monotone_and_requires_enough_training_data(self):
        rows = [(i / 120, int(i % 5 != 0)) for i in range(120)]
        mapping = _fit_bins(rows, minimum_bin=20)
        self.assertIsNotNone(mapping)
        self.assertTrue(all(mapping[i][1] <= mapping[i+1][1]
                            for i in range(len(mapping)-1)))
        self.assertIsNone(_fit_bins(rows[:50], minimum_bin=20))

    def test_shrinkage_keeps_prediction_between_raw_and_isotonic_value(self):
        mapping = [(0.3, 0.5), (0.7, 0.9)]
        result = _apply([(0.3, 1)], mapping, 0.5)
        self.assertAlmostEqual(result[0][0], 0.4)

    def test_challenger_is_chronological_and_never_activates(self):
        start = date(2025, 1, 1)
        rows = []
        for day in range(240):
            p = 0.52 + (day % 80) / 200
            outcome = int((day % 80) / 80 > 0.25)
            rows.append((start + timedelta(days=day), p, outcome))
        report = compare_isotonic_calibration(
            rows, threshold=0.70,
            outer_holdout_rows=[(0.75, 1)] * 100,
            minimum_training=60, minimum_validation=30,
            minimum_threshold=10,
        )
        self.assertFalse(report["activationAllowed"])
        self.assertTrue(report["diagnosticOnly"])
        self.assertFalse(report["outerHoldoutUsedForSelection"])
        self.assertEqual(report["model"], "shrinkage_monotone_isotonic_v1")

    def test_brier_skill_uses_real_validation_outcomes_for_training_rate_baseline(self):
        from scripts.isotonic_calibration import _metrics

        rows = [(0.8, 1), (0.8, 1), (0.8, 0), (0.8, 0)]
        # Use a non-0.5 training-only reference so this distinguishes the
        # proper observed-outcome Brier denominator from the old p*(1-p) shortcut.
        training_rate = 0.25
        metrics = _metrics(rows, reference_rate=training_rate)
        candidate_brier = sum((p - y) ** 2 for p, y in rows) / len(rows)
        baseline_brier = sum((training_rate - y) ** 2 for _, y in rows) / len(rows)
        self.assertAlmostEqual(
            metrics["brierSkillVsTrainingBaseRate"],
            round(1 - candidate_brier / baseline_brier, 6),
        )
        self.assertNotEqual(
            metrics["brierSkillVsTrainingBaseRate"],
            round(1 - candidate_brier / (training_rate * (1 - training_rate)), 6),
        )

    def test_invalid_training_probability_fails_closed(self):
        self.assertIsNone(_fit_bins([(0.5, 0), (float("nan"), 1)]))

    def test_empty_threshold_and_paired_bands_fail_closed_without_crashing(self):
        from scripts.isotonic_calibration import _metrics

        empty = _metrics([], reference_rate=0.4)
        self.assertEqual(empty["observations"], 0)
        self.assertIsNone(empty["brierSkillVsTrainingBaseRate"])
        self.assertIsNone(empty["equalFrequencyExpectedCalibrationError"])

        start = date(2025, 1, 1)
        rows = [
            (start + timedelta(days=day), 0.30 + (day % 20) / 1000, day % 2)
            for day in range(240)
        ]
        report = compare_isotonic_calibration(
            rows, threshold=0.70, outer_holdout_rows=[(0.75, 1)] * 100,
            minimum_training=60, minimum_validation=30, minimum_threshold=10,
        )
        self.assertEqual(report["status"], "NO_ROBUST_ISOTONIC_CANDIDATE")
        self.assertFalse(report["activationAllowed"])
        self.assertTrue(all(
            strength["pairedObservations"] == 0
            and strength["pairedBrierImprovement"] is None
            and strength["pairedLogLossImprovement"] is None
            for fold in report["folds"] for strength in fold["strengths"]
        ))

    def test_malformed_outer_row_shapes_fail_closed_without_crashing(self):
        from scripts.isotonic_calibration import _valid, _fit_bins

        self.assertFalse(_valid([(0.7, 1, "extra")]))
        self.assertFalse(_valid([0.7, 1]))
        self.assertFalse(_valid(None))
        self.assertIsNone(_fit_bins([(0.7, 1, "extra")]))

    def test_malformed_rows_and_invalid_outer_holdout_fail_closed(self):
        malformed = compare_isotonic_calibration([(1, 0.7, 1)])
        self.assertEqual(malformed["status"], "INVALID_TRAINING_DATA")
        self.assertFalse(malformed["activationAllowed"])

        start = date(2025, 1, 1)
        rows = [
            (start + timedelta(days=day), 0.52 + (day % 80) / 200,
             int((day % 80) / 80 > 0.25))
            for day in range(240)
        ]
        report = compare_isotonic_calibration(
            rows, threshold=0.70, outer_holdout_rows=[(float("nan"), 1)],
            minimum_training=60, minimum_validation=30, minimum_threshold=10,
        )
        self.assertFalse(report["activationAllowed"])
        self.assertNotEqual(report["outerHoldout"]["status"], "OUTER_HOLDOUT_EVALUATED")


if __name__ == "__main__":
    unittest.main()
