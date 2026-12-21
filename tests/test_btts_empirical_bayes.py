import unittest
from datetime import datetime, timedelta
from scripts.btts_empirical_bayes import _fit, _apply, evaluate_btts_empirical_bayes


class EmpiricalBayesBttsTests(unittest.TestCase):
    def test_monotone_probability_map(self):
        training = [(p, int(p > 0.55)) for p in [i / 100 for i in range(5, 100, 5)] for _ in range(3)]
        model = _fit(training)
        mapped = [_apply(model, p / 100) for p in range(1, 100)]
        self.assertEqual(mapped, sorted(mapped))
        self.assertTrue(all(0 < p < 1 for p in mapped))

    def test_evaluator_is_diagnostic_and_keeps_outer_holdout_unselected(self):
        start = datetime(2025, 1, 1)
        rows = [(start + timedelta(days=i), [], 0.45 + (i % 8) * 0.05, int(i % 8 >= 4))
                for i in range(240)]
        report = evaluate_btts_empirical_bayes(rows)
        self.assertFalse(report["outerHoldoutUsedForSelection"])
        self.assertFalse(report["activationAllowed"])
        self.assertEqual(report["observations"], 240)
        self.assertEqual(report["outerHoldoutObservations"], 48)

    def test_validation_cohort_runs_when_all_three_inner_folds_are_populated(self):
        start = datetime(2025, 1, 1)
        rows = [(start + timedelta(days=i), [], 0.50 + (i % 10) * 0.04, int(i % 10 >= 5))
                for i in range(600)]
        report = evaluate_btts_empirical_bayes(rows)
        self.assertEqual(len(report["innerFolds"]), 3)
        self.assertFalse(report["outerHoldoutUsedForSelection"])
        self.assertFalse(report["activationAllowed"])

    def test_invalid_rows_are_rejected(self):
        start = datetime(2025, 1, 1)
        rows = [(start + timedelta(days=i), [], 0.55, i % 2) for i in range(30)]
        rows += [(start + timedelta(days=31), [], float("nan"), 1),
                 (start + timedelta(days=32), [], True, 1)]
        report = evaluate_btts_empirical_bayes(rows)
        self.assertEqual(report["observations"], 30)
        self.assertFalse(report["activationAllowed"])


if __name__ == "__main__":
    unittest.main()
