import unittest

from scripts.model_approval import REQUIRED_MARKETS, assess_market, build_approval_report


def passing_market():
    return {
        "thresholdSelectionHoldout": {
            "trainingObservations": 120,
            "observations": 60,
            "calibrated": {
                "brierSkillScore": 0.02,
                "absoluteCalibrationGap": 0.02,
                "expectedCalibrationError": 0.03,
                "maximumCalibrationError": 0.08,
            },
        }
    }


class ModelApprovalTests(unittest.TestCase):
    def test_market_requires_all_independent_evidence_gates(self):
        result = assess_market(passing_market())
        self.assertEqual(result["status"], "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW")
        self.assertEqual(result["failedChecks"], [])

    def test_small_or_uncalibrated_samples_fail_closed(self):
        result = assess_market({
            "thresholdSelectionHoldout": {
                "trainingObservations": 10,
                "observations": 4,
                "calibrated": None,
            }
        })
        self.assertEqual(result["status"], "NOT_READY")
        self.assertIn("training_sample", result["failedChecks"])
        self.assertIn("holdout_sample", result["failedChecks"])
        self.assertIn("calibrated_holdout_available", result["failedChecks"])

    def test_bad_calibration_or_non_positive_skill_fails(self):
        market = passing_market()
        market["thresholdSelectionHoldout"]["calibrated"].update({
            "brierSkillScore": -0.01,
            "absoluteCalibrationGap": 0.12,
            "expectedCalibrationError": 0.09,
            "maximumCalibrationError": 0.2,
        })
        result = assess_market(market)
        self.assertEqual(result["status"], "NOT_READY")
        self.assertIn("positive_brier_skill", result["failedChecks"])
        self.assertIn("calibration_gap", result["failedChecks"])
        self.assertIn("expected_calibration_error", result["failedChecks"])
        self.assertIn("maximum_calibration_error", result["failedChecks"])

    def test_global_report_never_auto_approves_model(self):
        markets = {name: passing_market() for name in REQUIRED_MARKETS}
        report = build_approval_report({
            "historyFixtures": 1000,
            "recentChronologicalHoldout": {"cutoff": "2026-12-01", "markets": markets},
        })
        self.assertEqual(report["readiness"], "READY_FOR_INDEPENDENT_HUMAN_SIGNOFF")
        self.assertEqual(report["modelApproval"], "NOT_APPROVED")
        self.assertFalse(report["activationAllowed"])

    def test_one_weak_required_market_blocks_global_readiness(self):
        markets = {name: passing_market() for name in REQUIRED_MARKETS}
        markets["btts"] = {}
        report = build_approval_report({
            "historyFixtures": 1000,
            "recentChronologicalHoldout": {"cutoff": "2026-12-01", "markets": markets},
        })
        self.assertEqual(report["readiness"], "NOT_READY")
        self.assertEqual(report["markets"]["btts"]["status"], "NOT_READY")
        self.assertEqual(report["modelApproval"], "NOT_APPROVED")


if __name__ == "__main__":
    unittest.main()
