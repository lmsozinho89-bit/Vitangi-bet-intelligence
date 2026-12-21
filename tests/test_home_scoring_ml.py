import unittest
from datetime import date, datetime, timedelta

from scripts.home_scoring_ml import (
    FEATURE_KEYS,
    AWAY_MODEL_ID,
    AWAY_FEATURE_KEYS,
    extract_home_scoring_features,
    extract_away_scoring_features,
    evaluate_home_scoring_feature_challenger,
    _paired_threshold_comparison,
    _metrics,
    _fit,
    _predict,
    new_team_score_evidence_coverage,
    record_team_score_evidence_coverage,
)


class HomeScoringFeatureChallengerTests(unittest.TestCase):
    def test_feature_extraction_uses_prediction_diagnostics_and_fixed_width(self):
        prediction = {
            "status": "ESTIMATED",
            "teamScoringModel": {
                "homeScoringEvidence": {
                    "rawProbability": 0.72, "poissonProbability": 0.68,
                    "venuePosterior": 0.80, "leaguePriorRate": 0.65,
                    "sampleCount": 5, "scoredCount": 4,
                },
            },
            "form": {
                "homeAtHome": {"goalsForAvg": 1.8, "failedToScoreRate": 0.2, "over15Rate": 0.8},
                "awayAway": {"goalsAgainstAvg": 1.5, "cleanSheetRate": 0.2, "over15Rate": 0.7},
                "home": {"goalsForAvg": 1.4, "failedToScoreRate": 0.3, "over15Rate": 0.7},
                "away": {"goalsAgainstAvg": 1.2, "cleanSheetRate": 0.3, "over15Rate": 0.6},
            },
            "expectedGoals": {"home": 1.6},
            "leagueBaseline": {"matches": 120},
        }
        features = extract_home_scoring_features(prediction)
        self.assertEqual(len(features), len(FEATURE_KEYS))
        self.assertTrue(all(isinstance(value, float) for value in features))
        self.assertIsNone(extract_home_scoring_features({"status": "INSUFFICIENT_DATA"}))

    def test_home_feature_extraction_rejects_impossible_source_counts(self):
        prediction = {
            "status": "ESTIMATED",
            "teamScoringModel": {"homeScoringEvidence": {
                "rawProbability": 0.72, "poissonProbability": 0.68,
                "venuePosterior": 0.80, "leaguePriorRate": 0.65,
                "sampleCount": 3, "scoredCount": 4,
            }},
            "form": {
                "homeAtHome": {}, "awayAway": {}, "home": {}, "away": {},
            },
            "expectedGoals": {"home": 1.6},
            "leagueBaseline": {"matches": 120},
        }
        self.assertIsNone(extract_home_scoring_features(prediction))

    def test_away_feature_extraction_uses_away_venue_and_home_defence(self):
        prediction = {
            "status": "ESTIMATED",
            "teamScoringModel": {
                "awayScoringEvidence": {
                    "rawProbability": 0.71, "poissonProbability": 0.66,
                    "venuePosterior": 0.79, "leaguePriorRate": 0.62,
                    "sampleCount": 5, "scoredCount": 4,
                },
            },
            "form": {
                "awayAway": {"goalsForAvg": 1.7, "failedToScoreRate": 0.2, "over15Rate": 0.75},
                "homeAtHome": {"goalsAgainstAvg": 1.4, "cleanSheetRate": 0.25, "over15Rate": 0.65},
                "away": {"goalsForAvg": 1.3, "failedToScoreRate": 0.3, "over15Rate": 0.6},
                "home": {"goalsAgainstAvg": 1.1, "cleanSheetRate": 0.35, "over15Rate": 0.55},
            },
            "expectedGoals": {"away": 1.5},
            "leagueBaseline": {"matches": 120},
        }
        features = extract_away_scoring_features(prediction)
        self.assertEqual(len(features), len(AWAY_FEATURE_KEYS))
        away_values = dict(zip(AWAY_FEATURE_KEYS, features))
        self.assertAlmostEqual(away_values["away_team_goals_for_avg"], 1.7)
        self.assertAlmostEqual(away_values["home_team_goals_against_avg"], 1.4)
        self.assertAlmostEqual(away_values["away_team_failed_to_score_rate"], 0.2)
        self.assertAlmostEqual(away_values["home_team_clean_sheet_rate"], 0.25)
        self.assertAlmostEqual(away_values["away_team_over15_rate"], 0.75)
        self.assertAlmostEqual(away_values["home_team_over15_rate"], 0.65)
        self.assertAlmostEqual(away_values["expected_away_goals"], 1.5)
        self.assertIsNone(extract_away_scoring_features({"status": "INSUFFICIENT_DATA"}))
        self.assertEqual(AWAY_MODEL_ID, "ridge_logistic_away_scoring_v1")

    def test_away_feature_extraction_rejects_impossible_source_evidence(self):
        base = {
            "status": "ESTIMATED",
            "teamScoringModel": {"awayScoringEvidence": {
                "rawProbability": 0.71, "poissonProbability": 0.66,
                "venuePosterior": 0.79, "leaguePriorRate": 0.62,
                "sampleCount": 5, "scoredCount": 4,
            }},
            "form": {
                "awayAway": {"goalsForAvg": 1.7, "failedToScoreRate": 0.2, "over15Rate": 0.75},
                "homeAtHome": {"goalsAgainstAvg": 1.4, "cleanSheetRate": 0.25, "over15Rate": 0.65},
                "away": {"goalsForAvg": 1.3, "failedToScoreRate": 0.3, "over15Rate": 0.6},
                "home": {"goalsAgainstAvg": 1.1, "cleanSheetRate": 0.35, "over15Rate": 0.55},
            },
            "expectedGoals": {"away": 1.5},
            "leagueBaseline": {"matches": 120},
        }
        impossible_count = {
            **base,
            "teamScoringModel": {"awayScoringEvidence": {
                **base["teamScoringModel"]["awayScoringEvidence"],
                "sampleCount": 3, "scoredCount": 4,
            }},
        }
        self.assertIsNone(extract_away_scoring_features(impossible_count))

        no_venue_sample = {
            **base,
            "teamScoringModel": {"awayScoringEvidence": {
                **base["teamScoringModel"]["awayScoringEvidence"],
                "sampleCount": 0, "scoredCount": 0,
            }},
        }
        self.assertIsNone(extract_away_scoring_features(no_venue_sample))

        missing_expected_goals = {**base, "expectedGoals": {}}
        self.assertIsNone(extract_away_scoring_features(missing_expected_goals))

        invalid_rate = {
            **base,
            "form": {
                **base["form"],
                "awayAway": {**base["form"]["awayAway"], "failedToScoreRate": 1.2},
            },
        }
        self.assertIsNone(extract_away_scoring_features(invalid_rate))

        negative_expectation = {
            **base, "expectedGoals": {"away": -0.1},
        }
        self.assertIsNone(extract_away_scoring_features(negative_expectation))

    def test_feature_challenger_uses_inner_folds_then_untouched_outer_holdout(self):
        start = date(2025, 1, 1)
        rows = []
        for day in range(600):
            outcome = day % 2
            features = [0.0] * len(FEATURE_KEYS)
            features[0] = 2.0 if outcome else -2.0
            features[1] = features[0]
            rows.append((start + timedelta(days=day), features, 0.72, outcome))
        cutoff = start + timedelta(days=400)
        report = evaluate_home_scoring_feature_challenger(rows, cutoff)
        self.assertEqual(report["model"], "ridge_logistic_home_scoring_v1")
        self.assertEqual(report["innerFoldCount"], 3)
        self.assertTrue(report["outerHoldoutUsedForSelection"] is False)
        self.assertTrue(report["selected"])
        self.assertIsNotNone(report["innerTrainingOnlyBaseRateReference"]["brierScore"])
        self.assertGreater(report["innerBrierSkillVsTrainingOnlyBaseRate"], 0)
        self.assertGreaterEqual(
            report["innerFoldRobustness"]["positiveTrainingBaseRateBrierFolds"], 2
        )
        self.assertEqual(report["outerHoldout"]["status"], "OUTER_HOLDOUT_CONFIRMED")
        self.assertFalse(report["activationAllowed"])
        self.assertEqual(report["outerHoldout"]["candidate"]["observations"], 200)
        self.assertEqual(report["regularizationGrid"], [0.5, 1.0, 2.0, 4.0, 8.0])
        self.assertEqual(len(report["regularizationCandidates"]), 5)
        self.assertIn(report["regularization"], report["regularizationGrid"])
        self.assertGreaterEqual(report["regularizationCandidates"][0]["innerCandidateThreshold"]["observations"], 100)
        self.assertLessEqual(report["regularizationCandidates"][0]["innerCandidateThreshold"]["equalFrequencyExpectedCalibrationError"], 0.05)
        self.assertLessEqual(report["regularizationCandidates"][0]["innerCandidateThreshold"]["equalFrequencyMaximumCalibrationGap"], 0.10)
        self.assertFalse(report["outerHoldoutUsedForSelection"])


    def test_away_challenger_report_uses_away_model_and_schema(self):
        start = date(2025, 1, 1)
        rows = []
        for day in range(40):
            features = [0.0] * len(AWAY_FEATURE_KEYS)
            features[0] = day / 40
            rows.append((start + timedelta(days=day), features, 0.6, day % 2))
        report = evaluate_home_scoring_feature_challenger(
            rows, start + timedelta(days=32),
            model_id=AWAY_MODEL_ID, feature_keys=AWAY_FEATURE_KEYS,
        )
        self.assertEqual(report["model"], AWAY_MODEL_ID)
        self.assertEqual(report["featureKeys"], list(AWAY_FEATURE_KEYS))
        self.assertEqual(report["status"], "NO_ROBUST_FEATURE_CANDIDATE")
        self.assertFalse(report["activationAllowed"])
        self.assertIsNotNone(report["bestRejectedCandidate"])
        self.assertEqual(len(report["candidateRejectionSummary"]), 5)
        self.assertIn("threshold_equal_frequency_ece_above_0.05",
                      report["bestRejectedCandidate"]["rejectionReasons"])
        self.assertIsNone(report["outerHoldout"])


    def test_metrics_report_equal_frequency_calibration_gaps(self):
        rows = [(0.1, 0)] * 10 + [(0.9, 1)] * 10
        metrics = _metrics(rows)
        self.assertAlmostEqual(metrics["equalFrequencyExpectedCalibrationError"], 0.1, places=6)
        self.assertAlmostEqual(metrics["equalFrequencyMaximumCalibrationGap"], 0.1, places=6)
        empty = _metrics([])
        self.assertIsNone(empty["equalFrequencyExpectedCalibrationError"])
        self.assertIsNone(empty["equalFrequencyMaximumCalibrationGap"])
        uneven_sample = _metrics([(0.5, index % 2) for index in range(23)])
        self.assertEqual(uneven_sample["equalFrequencyBinCount"], 10)
        sizes = uneven_sample["equalFrequencyBinSizes"]
        self.assertEqual(sum(sizes), 23)
        self.assertEqual(max(sizes) - min(sizes), 1)

    def test_threshold_comparison_scores_both_models_on_same_union(self):
        candidate = [(0.95, 1), (0.05, 0), (0.05, 0), (0.95, 1)]
        baseline = [(0.80, 1), (0.80, 0), (0.80, 0), (0.80, 1)]
        result = _paired_threshold_comparison(
            candidate, baseline, minimum_observations=2
        )
        self.assertTrue(result["available"])
        self.assertEqual(result["comparisonObservations"], 4)
        self.assertEqual(result["candidateSelections"], 2)
        self.assertEqual(result["baselineSelections"], 4)
        self.assertGreater(result["brierImprovement"], 0)

    def test_threshold_comparison_fails_closed_on_misaligned_outcomes(self):
        candidate = [(0.95, 1), (0.05, 0)]
        baseline = [(0.80, 0), (0.80, 0)]
        result = _paired_threshold_comparison(
            candidate, baseline, minimum_observations=1
        )
        self.assertFalse(result["available"])
        self.assertEqual(result["reason"], "OUTCOME_ALIGNMENT_MISMATCH")

    def test_threshold_comparison_fails_closed_on_small_selection_cohort(self):
        candidate = [(0.95, 1), (0.05, 0), (0.05, 0), (0.95, 1)]
        baseline = [(0.60, 1), (0.60, 0), (0.60, 0), (0.60, 1)]
        result = _paired_threshold_comparison(
            candidate, baseline, minimum_observations=2
        )
        self.assertFalse(result["available"])
        self.assertEqual(result["reason"], "INSUFFICIENT_THRESHOLD_SAMPLE")

    def test_datetime_rows_are_compared_safely_with_date_cutoff(self):
        start = datetime(2025, 1, 1, 12, 30)
        rows = []
        for day in range(40):
            features = [0.0] * len(FEATURE_KEYS)
            features[0] = day / 40
            rows.append((start + timedelta(days=day), features, 0.6, day % 2))
        report = evaluate_home_scoring_feature_challenger(rows, date(2025, 2, 2))
        self.assertEqual(report["trainingObservations"], 32)
        self.assertEqual(report["outerHoldoutObservations"], 8)
        self.assertFalse(report["activationAllowed"])

    def test_invalid_outer_cutoff_fails_closed(self):
        report = evaluate_home_scoring_feature_challenger([], None)
        self.assertEqual(report["status"], "INVALID_OUTER_CUTOFF")
        self.assertFalse(report["activationAllowed"])

    def test_feature_challenger_fails_closed_when_training_is_too_small(self):
        start = date(2025, 1, 1)
        rows = []
        for day in range(40):
            features = [0.0] * len(FEATURE_KEYS)
            features[0] = day / 40
            rows.append((start + timedelta(days=day), features, 0.6, day % 2))
        report = evaluate_home_scoring_feature_challenger(rows, start + timedelta(days=32))
        self.assertEqual(report["status"], "NO_ROBUST_FEATURE_CANDIDATE")
        self.assertFalse(report["activationAllowed"])


    def test_challenger_fit_uses_declared_feature_width_not_home_constant(self):
        rows = [
            ([float(index % 2), float(index % 3), float(index % 5)], index % 2)
            for index in range(120)
        ]
        model = _fit(rows, feature_count=3)
        self.assertIsNotNone(model)
        self.assertEqual(len(model["means"]), 3)
        self.assertIsNotNone(_predict(model, [1.0, 0.0, 1.0], feature_count=3))
        self.assertIsNone(_predict(model, [1.0, 0.0], feature_count=3))
        self.assertIsNone(_fit(rows, feature_count=2))


    def test_regularization_grid_rejects_invalid_values(self):
        report = evaluate_home_scoring_feature_challenger(
            [], date(2025, 1, 1), regularization_grid=(0, -1, float("nan"), "2")
        )
        self.assertEqual(report["status"], "INVALID_REGULARIZATION_GRID")
        self.assertFalse(report["activationAllowed"])


    def test_team_score_evidence_coverage_counts_missing_and_invalid_rows(self):
        coverage = new_team_score_evidence_coverage()
        record_team_score_evidence_coverage(
            coverage, "home", {"rawProbability": 0.76}, 0.76, [0.1, 0.2]
        )
        record_team_score_evidence_coverage(
            coverage, "home", {}, None, None
        )
        record_team_score_evidence_coverage(
            coverage, "away", {"rawProbability": float("nan")}, float("nan"), [0.1]
        )
        self.assertEqual(coverage["home"]["fixtures"], 2)
        self.assertEqual(coverage["home"]["valid_probability"], 1)
        self.assertEqual(coverage["home"]["valid_features"], 1)
        self.assertEqual(coverage["home"]["missing_evidence"], 1)
        self.assertEqual(coverage["home"]["missing_features"], 1)
        self.assertEqual(coverage["home"]["invalid_features"], 0)
        self.assertEqual(coverage["away"]["fixtures"], 1)
        self.assertEqual(coverage["away"]["invalid_probability"], 1)
        self.assertEqual(coverage["away"]["valid_features"], 1)
        record_team_score_evidence_coverage(
            coverage, "away", {"rawProbability": 0.7}, 0.7, [float("nan")]
        )
        self.assertEqual(coverage["away"]["invalid_features"], 1)
        self.assertEqual(coverage["away"]["missing_features"], 0)


if __name__ == "__main__":
    unittest.main()
