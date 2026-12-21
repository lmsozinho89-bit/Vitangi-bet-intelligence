import unittest

from scripts.beta_calibration import fit_beta_calibrator, apply_beta_calibrator


class BetaCalibrationTests(unittest.TestCase):
    def test_fits_and_returns_finite_probabilities(self):
        rows = []
        for index in range(300):
            p = 0.05 + 0.90 * ((index * 37) % 300) / 299
            # Deterministic nonlinear distortion gives both outcome classes.
            actual_rate = min(0.98, max(0.02, p ** 0.75 / (p ** 0.75 + (1-p) ** 0.75)))
            outcome = int(((index * 97) % 300) / 300 < actual_rate)
            rows.append((p, outcome))
        model = fit_beta_calibrator(rows)
        self.assertIsNotNone(model)
        result = apply_beta_calibrator([0.1, 0.5, 0.9], model)
        self.assertEqual(len(result), 3)
        self.assertTrue(all(0.0 < value < 1.0 for value in result))
        self.assertLess(result[0], result[1])
        self.assertLess(result[1], result[2])

    def test_insufficient_or_single_class_data_fails_closed(self):
        self.assertIsNone(fit_beta_calibrator([(0.5, 1)] * 99))
        self.assertIsNone(fit_beta_calibrator([(0.5, 1)] * 100))

    def test_invalid_inputs_fail_closed(self):
        rows = [(0.5, index % 2) for index in range(100)]
        self.assertIsNone(fit_beta_calibrator(rows, ridge=-1))
        self.assertIsNone(fit_beta_calibrator([(float("nan"), 0)] + rows[1:]))
        with self.assertRaises(ValueError):
            apply_beta_calibrator([0.5], {"intercept": 0, "lower_shape": -1, "upper_shape": 1})


if __name__ == "__main__":
    unittest.main()
