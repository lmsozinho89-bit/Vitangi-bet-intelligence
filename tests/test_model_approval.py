import unittest

from scripts.model_approval import REQUIRED_MARKETS, assess_market, assess_team_to_score_sides, build_approval_report
from scripts.probability_engine import MODEL_VERSION
from scripts.backtest import _fold_robustness_summary


def passing_market():
    return {
        "thresholdSelectionHoldout": {
            "trainingObservations": 120,
            "observations": 100,
            "calibrated": {
                "brierSkillScore": 0.02,
                "observedSuccessRateCI95": [0.81, 0.90],
                "absoluteCalibrationGap": 0.02,
                "expectedCalibrationError": 0.03,
                "maximumCalibrationError": 0.08,
                "equalFrequencyExpectedCalibrationError": 0.03,
                "equalFrequencyMaximumCalibrationError": 0.08,
            },
        }
    }


class ModelApprovalTests(unittest.TestCase):

    def test_fold_robustness_exposes_temporal_regime_harm(self):
        summary = _fold_robustness_summary([
            {"brierImprovement": -0.004, "logLossImprovement": -0.010},
            {"brierImprovement": 0.006, "logLossImprovement": 0.012},
            {"brierImprovement": 0.008, "logLossImprovement": 0.014},
        ])
        self.assertEqual(summary["worstBrierImprovement"], -0.004)
        self.assertEqual(summary["worstLogLossImprovement"], -0.01)
        self.assertEqual(summary["brierSignConsistency"], 0.6667)
        self.assertEqual(summary["logLossSignConsistency"], 0.6667)
        self.assertEqual(summary["brierImprovementRange"], 0.012)
        self.assertEqual(summary["logLossImprovementRange"], 0.024)

    def test_fold_robustness_handles_no_validation_folds(self):
        summary = _fold_robustness_summary([])
        self.assertIsNone(summary["worstBrierImprovement"])
        self.assertIsNone(summary["brierSignConsistency"])


    def test_team_to_score_sides_are_assessed_independently(self):
        sides = {
            "home_team_to_score": {"thresholdSelectionHoldout": {
                "trainingObservations": 285, "observations": 227,
                "calibrated": {
                    "brierSkillScore": 0.0242, "observedSuccessRateCI95": [0.81, 0.90],
                    "absoluteCalibrationGap": 0.0475,
                    "expectedCalibrationError": 0.0475, "maximumCalibrationError": 0.0656,
                    "equalFrequencyExpectedCalibrationError": 0.0475,
                    "equalFrequencyMaximumCalibrationError": 0.0656,
                },
            }},
            "away_team_to_score": {"thresholdSelectionHoldout": {
                "trainingObservations": 49, "observations": 27,
                "calibrated": {
                    "brierSkillScore": -0.0284, "absoluteCalibrationGap": 0.0709,
                    "expectedCalibrationError": 0.0709, "maximumCalibrationError": 0.0709,
                },
            }},
        }
        result = assess_team_to_score_sides(sides)
        self.assertEqual(result["status"], "PARTIAL_SIDE_EVIDENCE_ONLY")
        self.assertEqual(
            result["sides"]["home_team_to_score"]["status"],
            "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW",
        )
        self.assertEqual(result["sides"]["away_team_to_score"]["status"], "NOT_READY")
        self.assertIn("training_sample", result["sides"]["away_team_to_score"]["failedChecks"])
        self.assertIn("positive_brier_skill", result["sides"]["away_team_to_score"]["failedChecks"])
        self.assertFalse(result["allSidesEligible"])
        self.assertEqual(result["sideSelectionCounts"]["home_team_to_score"]["trainingSelections"], 285)
        self.assertEqual(result["sideSelectionCounts"]["away_team_to_score"]["trainingSelections"], 49)

    def test_missing_team_to_score_side_evidence_fails_closed(self):
        result = assess_team_to_score_sides({"home_team_to_score": {"thresholdSelectionHoldout": {
            "trainingObservations": 200, "observations": 150,
            "calibrated": {
                "brierSkillScore": 0.02, "observedSuccessRateCI95": [0.81, 0.90],
                "absoluteCalibrationGap": 0.02,
                "expectedCalibrationError": 0.02, "maximumCalibrationError": 0.04,
                "equalFrequencyExpectedCalibrationError": 0.02,
                "equalFrequencyMaximumCalibrationError": 0.04,
            },
        }}})
        self.assertEqual(result["status"], "PARTIAL_SIDE_EVIDENCE_ONLY")
        self.assertEqual(result["eligibleSides"], ["home_team_to_score"])
        self.assertIn("holdout_sample", result["sides"]["away_team_to_score"]["failedChecks"])

    def test_team_to_score_sides_are_required_independently(self):
        from scripts.model_approval import REQUIRED_MARKETS
        self.assertIn("team_to_score", REQUIRED_MARKETS)
        self.assertIn("home_team_to_score", REQUIRED_MARKETS)
        self.assertIn("away_team_to_score", REQUIRED_MARKETS)

    def test_market_requires_all_independent_evidence_gates(self):
        result = assess_market(passing_market())
        self.assertEqual(result["status"], "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW")
        self.assertEqual(result["failedChecks"], [])

    def test_market_requires_confidence_lower_bound_to_clear_its_probability_floor(self):
        market = passing_market()
        market["thresholdSelectionHoldout"]["calibrated"]["observedSuccessRateCI95"] = [0.79, 0.86]
        result = assess_market(market, market="over_1_5")
        self.assertEqual(result["status"], "NOT_READY")
        self.assertEqual(result["requiredProbability"], 0.80)
        self.assertEqual(result["holdoutHitRateLowerBound95"], 0.79)
        self.assertIn("hit_rate_confidence_floor", result["failedChecks"])

    def test_missing_or_malformed_hit_rate_interval_fails_closed(self):
        for interval in (None, [0.85], [0.9, 0.8], [True, 0.9], ["0.8", 0.9]):
            with self.subTest(interval=interval):
                market = passing_market()
                market["thresholdSelectionHoldout"]["calibrated"]["observedSuccessRateCI95"] = interval
                result = assess_market(market, market="over_1_5")
                self.assertEqual(result["status"], "NOT_READY")
                self.assertIn("hit_rate_confidence_floor", result["failedChecks"])

    def test_equal_frequency_calibration_can_veto_fixed_width_pass(self):
        market = passing_market()
        market["thresholdSelectionHoldout"]["calibrated"].update({
            "equalFrequencyExpectedCalibrationError": 0.0614,
            "equalFrequencyMaximumCalibrationError": 0.1399,
        })
        result = assess_market(market)
        self.assertEqual(result["status"], "NOT_READY")
        self.assertIn("equal_frequency_expected_calibration_error", result["failedChecks"])
        self.assertIn("equal_frequency_maximum_calibration_error", result["failedChecks"])

    def test_missing_equal_frequency_diagnostics_fail_closed(self):
        market = passing_market()
        calibrated = market["thresholdSelectionHoldout"]["calibrated"]
        calibrated.pop("equalFrequencyExpectedCalibrationError")
        calibrated.pop("equalFrequencyMaximumCalibrationError")
        result = assess_market(market)
        self.assertEqual(result["status"], "NOT_READY")
        self.assertIn("equal_frequency_expected_calibration_error", result["failedChecks"])
        self.assertIn("equal_frequency_maximum_calibration_error", result["failedChecks"])


    def test_ninety_nine_holdout_selections_are_not_enough(self):
        market = passing_market()
        market["thresholdSelectionHoldout"]["observations"] = 99
        result = assess_market(market)
        self.assertEqual(result["status"], "NOT_READY")
        self.assertIn("holdout_sample", result["failedChecks"])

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
            "equalFrequencyExpectedCalibrationError": 0.2,
            "equalFrequencyMaximumCalibrationError": 0.2,
        })
        result = assess_market(market)
        self.assertEqual(result["status"], "NOT_READY")
        self.assertIn("positive_brier_skill", result["failedChecks"])
        self.assertIn("calibration_gap", result["failedChecks"])
        self.assertIn("expected_calibration_error", result["failedChecks"])
        self.assertIn("maximum_calibration_error", result["failedChecks"])

    def test_global_report_never_auto_approves_model(self):
        markets = {name: passing_market() for name in REQUIRED_MARKETS}
        league_markets = {
            name: {"chronologicalHoldout": {
                "thresholdSelectionHoldout": passing_market()["thresholdSelectionHoldout"]
            }} for name in REQUIRED_MARKETS
        }
        for side in ("home_team_to_score", "away_team_to_score"):
            league_markets[side] = {"chronologicalHoldout": {
                "thresholdSelectionHoldout": passing_market()["thresholdSelectionHoldout"]
            }}
        markets.update({
            side: passing_market()
            for side in ("home_team_to_score", "away_team_to_score")
        })
        report = build_approval_report({
            "modelVersion": MODEL_VERSION,
            "historyFixtures": 1000,
            "recentChronologicalHoldout": {"cutoff": "2026-12-01", "markets": markets},
            "leagueBreakdown": {"82::Bundesliga": {
                "leagueId": 82, "league": "Bundesliga", "markets": league_markets
            }},
        })
        self.assertEqual(report["readiness"], "READY_FOR_INDEPENDENT_HUMAN_SIGNOFF")
        self.assertEqual(report["modelApproval"], "NOT_APPROVED")
        self.assertFalse(report["activationAllowed"])

    def test_league_readiness_uses_its_own_threshold_holdout(self):
        league_markets = {}
        for name in REQUIRED_MARKETS:
            league_markets[name] = {
                "chronologicalHoldout": {
                    "thresholdSelectionHoldout": passing_market()["thresholdSelectionHoldout"]
                }
            }
        for side in ("home_team_to_score", "away_team_to_score"):
            league_markets[side] = {
                "chronologicalHoldout": {
                    "thresholdSelectionHoldout": passing_market()["thresholdSelectionHoldout"]
                }
            }
        side_markets = {
            side: passing_market()
            for side in ("home_team_to_score", "away_team_to_score")
        }
        backtest = {
            "modelVersion": MODEL_VERSION,
            "historyFixtures": 1000,
            "recentChronologicalHoldout": {
                "cutoff": "2026-12-01",
                "markets": {
                    **{name: passing_market() for name in REQUIRED_MARKETS},
                    **side_markets,
                },
            },
            "leagueBreakdown": {
                "82::Bundesliga": {
                    "leagueId": 82, "league": "Bundesliga", "markets": league_markets
                }
            },
        }
        report = build_approval_report(backtest)
        league = report["leagueAssessments"]["82::Bundesliga"]
        self.assertEqual(league["status"], "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW")
        self.assertEqual(
            league["marketReviewReadiness"]["over_1_5"]["status"],
            "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW",
        )
        self.assertEqual(report["leagueSummary"]["leaguesReadyForIndependentHumanReview"], 1)

    def test_pooled_market_strength_cannot_rescue_weak_league(self):
        weak_markets = {
            name: {
                "chronologicalHoldout": {
                    "thresholdSelectionHoldout": {
                        "trainingObservations": 12, "observations": 4, "calibrated": None
                    }
                }
            } for name in REQUIRED_MARKETS
        }
        report = build_approval_report({
            "modelVersion": MODEL_VERSION,
            "historyFixtures": 1000,
            "recentChronologicalHoldout": {
                "cutoff": "2026-12-01",
                "markets": {name: passing_market() for name in REQUIRED_MARKETS},
            },
            "leagueBreakdown": {
                "271::Superliga": {
                    "leagueId": 271, "league": "Superliga", "markets": weak_markets
                }
            },
        })
        self.assertEqual(report["readiness"], "NOT_READY")
        self.assertEqual(report["leagueAssessments"]["271::Superliga"]["status"], "NOT_READY")
        self.assertEqual(report["leagueSummary"]["leaguesNotReady"], 1)
        self.assertFalse(report["activationAllowed"])

    def test_weak_team_to_score_side_blocks_global_readiness(self):
        weak_side = passing_market()
        weak_side["thresholdSelectionHoldout"].update({
            "trainingObservations": 49,
            "observations": 27,
            "calibrated": {
                "brierSkillScore": -0.0284,
                "absoluteCalibrationGap": 0.0709,
                "expectedCalibrationError": 0.0709,
                "maximumCalibrationError": 0.0709,
                "equalFrequencyExpectedCalibrationError": 0.0709,
                "equalFrequencyMaximumCalibrationError": 0.0709,
            },
        })
        markets = {name: passing_market() for name in REQUIRED_MARKETS}
        markets["home_team_to_score"] = passing_market()
        markets["away_team_to_score"] = weak_side
        league_markets = {
            name: {"chronologicalHoldout": {
                "thresholdSelectionHoldout": passing_market()["thresholdSelectionHoldout"]
            }} for name in REQUIRED_MARKETS
        }
        league_markets["home_team_to_score"] = {"chronologicalHoldout": {
            "thresholdSelectionHoldout": passing_market()["thresholdSelectionHoldout"]
        }}
        league_markets["away_team_to_score"] = {"chronologicalHoldout": {
            "thresholdSelectionHoldout": weak_side["thresholdSelectionHoldout"]
        }}
        report = build_approval_report({
            "modelVersion": MODEL_VERSION,
            "historyFixtures": 1000,
            "recentChronologicalHoldout": {
                "cutoff": "2026-12-01", "markets": markets
            },
            "leagueBreakdown": {"82::Bundesliga": {
                "leagueId": 82, "league": "Bundesliga", "markets": league_markets
            }},
        })
        self.assertEqual(
            report["teamToScoreSideAssessments"]["status"],
            "PARTIAL_SIDE_EVIDENCE_ONLY",
        )
        self.assertEqual(
            report["markets"]["team_to_score"]["status"],
            "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW",
        )
        self.assertEqual(
            report["markets"]["team_to_score"]["eligibleSides"],
            ["home_team_to_score"],
        )
        self.assertEqual(
            report["markets"]["team_to_score"]["ineligibleSides"],
            ["away_team_to_score"],
        )
        self.assertNotIn("trainingSelections", report["markets"]["team_to_score"])
        self.assertNotIn("holdoutSelections", report["markets"]["team_to_score"])
        # Generic Team-to-Score may select the passing home side only.
        # The weak away-side market and global model remain blocked.
        self.assertEqual(
            report["marketLeagueReviewReadiness"]["team_to_score"]["eligibleLeagueCount"],
            1,
        )
        self.assertEqual(
            report["readiness"], "PARTIALLY_READY_FOR_INDEPENDENT_HUMAN_REVIEW"
        )
        self.assertEqual(report["modelApproval"], "NOT_APPROVED")
        self.assertFalse(report["activationAllowed"])

    def test_market_readiness_is_reported_independently(self):
        markets = {name: passing_market() for name in REQUIRED_MARKETS}
        markets["btts"] = {}
        report = build_approval_report({
            "modelVersion": MODEL_VERSION,
            "historyFixtures": 1000,
            "recentChronologicalHoldout": {
                "cutoff": "2026-12-01",
                "markets": markets,
            },
            "leagueBreakdown": {},
        })
        self.assertEqual(
            report["marketReviewReadiness"]["over_1_5"]["status"],
            "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW",
        )
        self.assertEqual(
            report["marketReviewReadiness"]["btts"]["status"], "NOT_READY"
        )
        self.assertEqual(
            report["marketSummary"]["marketsEligibleForIndependentHumanReview"], len(REQUIRED_MARKETS) - 1
        )
        self.assertEqual(report["readiness"], "NOT_READY")
        self.assertEqual(report["modelApproval"], "NOT_APPROVED")
        self.assertFalse(report["activationAllowed"])

    def test_partial_readiness_exposes_passing_market_league_pairs_without_approving(self):
        weak = {
            "thresholdSelectionHoldout": {
                "trainingObservations": 20,
                "observations": 5,
                "calibrated": {
                    "brierSkillScore": -0.02,
                    "absoluteCalibrationGap": 0.12,
                    "expectedCalibrationError": 0.12,
                    "maximumCalibrationError": 0.2,
                    "equalFrequencyExpectedCalibrationError": 0.2,
                    "equalFrequencyMaximumCalibrationError": 0.2,
                },
            }
        }
        pooled = {name: passing_market() for name in REQUIRED_MARKETS}
        pooled["btts"] = weak
        league_markets = {
            name: {"chronologicalHoldout": {
                "thresholdSelectionHoldout": passing_market()["thresholdSelectionHoldout"]
            }} for name in REQUIRED_MARKETS
        }
        league_markets["btts"] = {"chronologicalHoldout": {
            "thresholdSelectionHoldout": weak["thresholdSelectionHoldout"]
        }}
        for side in ("home_team_to_score", "away_team_to_score"):
            league_markets[side] = {"chronologicalHoldout": {
                "thresholdSelectionHoldout": passing_market()["thresholdSelectionHoldout"]
            }}
        report = build_approval_report({
            "modelVersion": MODEL_VERSION,
            "historyFixtures": 1000,
            "recentChronologicalHoldout": {
                "cutoff": "2026-12-01",
                "markets": {
                    **pooled,
                    "home_team_to_score": passing_market(),
                    "away_team_to_score": passing_market(),
                },
            },
            "leagueBreakdown": {"82::Bundesliga": {
                "leagueId": 82, "league": "Bundesliga", "markets": league_markets
            }},
        })
        self.assertEqual(report["readiness"], "PARTIALLY_READY_FOR_INDEPENDENT_HUMAN_REVIEW")
        self.assertEqual(
            report["marketLeagueReviewReadiness"]["over_1_5"]["eligibleLeagueCount"], 1
        )
        self.assertEqual(
            report["marketLeagueReviewReadiness"]["btts"]["eligibleLeagueCount"], 0
        )
        self.assertEqual(report["modelApproval"], "NOT_APPROVED")
        self.assertFalse(report["activationAllowed"])

    def test_missing_league_evidence_blocks_global_readiness(self):
        markets = {name: passing_market() for name in REQUIRED_MARKETS}
        report = build_approval_report({
            "modelVersion": MODEL_VERSION,
            "historyFixtures": 1000,
            "recentChronologicalHoldout": {"cutoff": "2026-12-01", "markets": markets},
            "leagueBreakdown": {},
        })
        self.assertEqual(report["readiness"], "NOT_READY")
        self.assertFalse(report["activationAllowed"])

    def test_one_weak_required_market_blocks_global_readiness(self):
        markets = {name: passing_market() for name in REQUIRED_MARKETS}
        markets["btts"] = {}
        report = build_approval_report({
            "modelVersion": MODEL_VERSION,
            "historyFixtures": 1000,
            "recentChronologicalHoldout": {"cutoff": "2026-12-01", "markets": markets},
        })
        self.assertEqual(report["readiness"], "NOT_READY")
        self.assertEqual(report["markets"]["btts"]["status"], "NOT_READY")
        self.assertEqual(report["modelApproval"], "NOT_APPROVED")


    def test_malformed_sample_counts_fail_closed(self):
        for value in (True, "120", 120.5, -1, None):
            with self.subTest(value=value):
                market = passing_market()
                market["thresholdSelectionHoldout"]["trainingObservations"] = value
                result = assess_market(market)
                self.assertEqual(result["status"], "NOT_READY")
                self.assertIn("training_sample", result["failedChecks"])

    def test_non_finite_boolean_and_out_of_range_metrics_fail_closed(self):
        invalid_cases = (
            ("brierSkillScore", float("nan")),
            ("brierSkillScore", float("inf")),
            ("brierSkillScore", 1.01),
            ("absoluteCalibrationGap", -0.01),
            ("absoluteCalibrationGap", float("inf")),
            ("expectedCalibrationError", True),
            ("maximumCalibrationError", 1.01),
            ("equalFrequencyExpectedCalibrationError", float("nan")),
            ("equalFrequencyMaximumCalibrationError", -0.01),
        )
        for key, value in invalid_cases:
            with self.subTest(key=key, value=value):
                market = passing_market()
                market["thresholdSelectionHoldout"]["calibrated"][key] = value
                result = assess_market(market)
                self.assertEqual(result["status"], "NOT_READY")

    def test_malformed_outer_diagnostic_shapes_fail_closed_without_crashing(self):
        for value in (None, [], "bad", 7):
            with self.subTest(value=value):
                result = assess_market(value)
                self.assertEqual(result["status"], "NOT_READY")
        market = passing_market()
        market["thresholdSelectionHoldout"]["calibrated"] = []
        self.assertEqual(assess_market(market)["status"], "NOT_READY")


    def test_holdout_sample_counts_reject_non_integer_values(self):
        for value in (True, "100", 100.5, -1, None):
            with self.subTest(value=value):
                market = passing_market()
                market["thresholdSelectionHoldout"]["observations"] = value
                result = assess_market(market)
                self.assertEqual(result["status"], "NOT_READY")
                self.assertIn("holdout_sample", result["failedChecks"])

    def test_malformed_side_and_league_structures_fail_closed(self):
        self.assertEqual(assess_team_to_score_sides([])["status"], "NOT_READY")
        from scripts.model_approval import assess_league
        self.assertEqual(assess_league([])["status"], "NOT_READY")
        self.assertEqual(build_approval_report([])["modelApproval"], "NOT_APPROVED")


    def test_stale_backtest_model_version_blocks_model_readiness(self):
        backtest = {
            "modelVersion": "old-model-version",
            "historyFixtures": 1000,
            "recentChronologicalHoldout": {
                "cutoff": "2026-12-01",
                "markets": {name: passing_market() for name in REQUIRED_MARKETS},
            },
            "leagueBreakdown": {},
        }
        report = build_approval_report(backtest)
        self.assertFalse(report["modelVersionMatchesCurrent"])
        self.assertEqual(report["readiness"], "NOT_READY")
        self.assertFalse(report["activationAllowed"])

    def test_approval_report_has_reproducible_backtest_fingerprint(self):
        backtest = {
            "modelVersion": "test-model",
            "method": "chronological test",
            "historyFixtures": 250,
            "recentChronologicalHoldout": {"cutoff": "2026-01-01", "markets": {}},
            "leagueBreakdown": {},
        }
        first = build_approval_report(backtest)
        second = build_approval_report(backtest)
        provenance = first["reportProvenance"]
        self.assertEqual(first["schemaVersion"], 2)
        self.assertEqual(provenance["sourceArtifact"], "data/backtest.json")
        self.assertEqual(len(provenance["sourceSha256"]), 64)
        self.assertEqual(provenance["sourceSha256"], second["reportProvenance"]["sourceSha256"])
        self.assertEqual(provenance["modelVersion"], "test-model")
        self.assertEqual(first["modelApproval"], "NOT_APPROVED")
        self.assertFalse(first["activationAllowed"])



    def test_core_twelve_market_summary_excludes_internal_diagnostic_markets(self):
        markets = {name: passing_market() for name in REQUIRED_MARKETS}
        league_markets = {
            name: {"chronologicalHoldout": passing_market()["thresholdSelectionHoldout"]}
            for name in REQUIRED_MARKETS
        }
        backtest = {
            "modelVersion": MODEL_VERSION,
            "historyFixtures": 1000,
            "recentChronologicalHoldout": {
                "cutoff": "2026-12-01",
                "markets": markets,
            },
            "leagueBreakdown": {
                "82::Bundesliga": {
                    "leagueId": 82,
                    "league": "Bundesliga",
                    "country": "Germany",
                    "competitionType": "men",
                    "markets": league_markets,
                }
            },
        }
        report = build_approval_report(backtest)
        summary = report["coreTwelveMarketSummary"]
        self.assertEqual(summary["marketsRequired"], 12)
        self.assertEqual(summary["marketsEligibleForIndependentHumanReview"], 12)
        self.assertEqual(summary["marketsNotReady"], 0)
        self.assertEqual(len(summary["markets"]), 12)
        self.assertNotIn("either_team_to_score", summary["markets"])
        self.assertNotIn("team_to_score", summary["markets"])
        self.assertNotIn("straight_win", summary["markets"])
        self.assertEqual(report["modelApproval"], "NOT_APPROVED")
        self.assertFalse(report["activationAllowed"])


    def test_approval_report_preserves_diagnostic_threshold_sensitivity_without_approving(self):
        market_rows = {name: passing_market() for name in REQUIRED_MARKETS}
        calibrated_sensitivity = [{
            "threshold": 0.80,
            "trainingSelections": 390,
            "holdoutSelections": 292,
            "holdoutHitRate": 0.839,
            "holdoutHitRateCI95": [0.7925, 0.8767],
            "holdoutHitRateLowerBound95": 0.7925,
            "sampleStatus": "SUFFICIENT_FOR_REVIEW",
        }]
        raw_sensitivity = [{
            "threshold": 0.80,
            "trainingSelections": 500,
            "holdoutSelections": 400,
            "sampleStatus": "SUFFICIENT_FOR_REVIEW",
        }]
        market_rows["over_1_5"]["thresholdSensitivity"] = calibrated_sensitivity
        market_rows["over_1_5"]["rawThresholdSensitivity"] = raw_sensitivity

        report = build_approval_report({
            "modelVersion": MODEL_VERSION,
            "historyFixtures": 1000,
            "recentChronologicalHoldout": {
                "cutoff": "2026-12-01",
                "markets": market_rows,
            },
            "leagueBreakdown": {},
        })

        self.assertEqual(
            report["markets"]["over_1_5"]["thresholdSensitivity"],
            calibrated_sensitivity,
        )
        self.assertEqual(
            report["markets"]["over_1_5"]["rawThresholdSensitivity"],
            raw_sensitivity,
        )
        self.assertEqual(report["markets"]["btts"]["thresholdSensitivity"], [])
        self.assertEqual(report["modelApproval"], "NOT_APPROVED")
        self.assertFalse(report["activationAllowed"])


    def test_launch_four_market_summary_is_separate_and_does_not_auto_approve(self):
        markets = {name: passing_market() for name in REQUIRED_MARKETS}
        markets["home_team_to_score"] = passing_market()
        markets["away_team_to_score"] = passing_market()
        markets["btts"] = {}
        league_markets = {
            name: {"chronologicalHoldout": {
                "thresholdSelectionHoldout": passing_market()["thresholdSelectionHoldout"]
            }} for name in REQUIRED_MARKETS
        }
        league_markets["home_team_to_score"] = {"chronologicalHoldout": {
            "thresholdSelectionHoldout": passing_market()["thresholdSelectionHoldout"]
        }}
        league_markets["away_team_to_score"] = {"chronologicalHoldout": {
            "thresholdSelectionHoldout": passing_market()["thresholdSelectionHoldout"]
        }}
        report = build_approval_report({
            "modelVersion": MODEL_VERSION,
            "historyFixtures": 1000,
            "recentChronologicalHoldout": {
                "cutoff": "2026-12-01", "markets": markets
            },
            "leagueBreakdown": {"82::Bundesliga": {
                "leagueId": 82, "league": "Bundesliga", "markets": league_markets
            }},
        })
        summary = report["launchFourMarketSummary"]
        self.assertEqual(summary["marketsRequired"], 4)
        self.assertEqual(summary["marketsEligibleForIndependentHumanReview"], 3)
        self.assertEqual(summary["marketsNotReady"], 1)
        self.assertEqual(
            set(summary["markets"]),
            {"team_to_score", "btts", "straight_win", "over_1_5"},
        )
        self.assertEqual(summary["markets"]["btts"]["status"], "NOT_READY")
        self.assertEqual(report["modelApproval"], "NOT_APPROVED")
        self.assertFalse(report["activationAllowed"])


if __name__ == "__main__":
    unittest.main()
