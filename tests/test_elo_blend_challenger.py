import unittest

from scripts.probability_engine import estimate_fixture


class EloBlendChallengerParameterTests(unittest.TestCase):
    def test_invalid_elo_blend_weights_are_rejected(self):
        for value in (-0.01, 1.01, float("nan"), float("inf"), True, "0.5"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    estimate_fixture({}, [], elo_blend_weight=value)

    def test_invalid_btts_form_weights_are_rejected(self):
        for value in (-0.01, 32.01, float("nan"), float("inf"), True, "2"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    estimate_fixture({}, [], btts_team_form_weight=value)

    def test_boundary_btts_form_weights_are_accepted(self):
        for value in (0.0, 32.0):
            with self.subTest(value=value):
                result = estimate_fixture({}, [], btts_team_form_weight=value)
                self.assertEqual(result["status"], "INSUFFICIENT_DATA")

    def test_boundary_elo_blend_weights_are_accepted(self):
        for value in (0.0, 1.0):
            with self.subTest(value=value):
                result = estimate_fixture({}, [], elo_blend_weight=value)
                self.assertEqual(result["status"], "INSUFFICIENT_DATA")


if __name__ == "__main__":
    unittest.main()
