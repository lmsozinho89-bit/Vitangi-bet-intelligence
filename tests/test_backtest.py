import unittest
import json
from pathlib import Path
from datetime import datetime, timedelta
from scripts.backtest import _best_team_score_entry, _team_score_outcome, _calibrated_threshold_evidence, _rolling_oof_calibrated_rows, _deduplicate_history, _straight_win_outcome, outcomes, _summarize_threshold, _wilson_interval, _calibration_diagnostics, _fit_platt_scaler, _apply_platt_scaler, _calibration_review, _chronological_cutoff, _chronological_split, _league_market_holdout, _variant_holdout_summary, evaluate


class BTTSProductionBaselineTests(unittest.TestCase):
    def test_btts_challenger_uses_actual_production_probability(self):
        from scripts.backtest import _btts_comparison_row

        row = _btts_comparison_row(
            datetime(2026, 1, 1),
            {"btts": {"probability": 0.61}},
            {"btts": {"probability": 0.73}},
            1,
        )
        self.assertEqual(row[1], 0.61)
        self.assertEqual(row[2], 0.73)

    def test_btts_comparison_rejects_missing_or_invalid_probability(self):
        from scripts.backtest import _btts_comparison_row

        self.assertIsNone(_btts_comparison_row(
            datetime(2026, 1, 1), {}, {"btts": {"probability": 0.73}}, 1
        ))
        self.assertIsNone(_btts_comparison_row(
            datetime(2026, 1, 1), {"btts": {"probability": True}},
            {"btts": {"probability": 0.73}}, 1
        ))


class BTTSDiagnosticTests(unittest.TestCase):
    def test_btts_diagnostic_challenger_uses_matched_chronological_folds_and_untouched_holdout(self):
        from scripts.backtest import _btts_diagnostic_challenger

        start = datetime(2025, 1, 1)
        rows = [
            (start + timedelta(days=day), 0.50, 0.80, 1)
            for day in range(200)
        ]
        result = _btts_diagnostic_challenger(
            rows, minimum_training=10, minimum_validation=5
        )
        self.assertEqual(result["innerFoldCount"], 3)
        self.assertEqual(result["outerHoldoutObservations"], 40)
        self.assertFalse(result["outerHoldoutUsedForSelection"])
        self.assertFalse(result["activationAllowed"])
        self.assertEqual(result["status"], "DIAGNOSTIC_CANDIDATE_SURVIVED_INNER_AND_OUTER")
        self.assertGreater(result["outerHoldout"]["brierImprovement"], 0)
        self.assertGreater(result["outerHoldout"]["logLossImprovement"], 0)
        self.assertTrue(result["outerHoldout"]["calibrationNonInferior"])
        self.assertEqual(result["outerHoldout"]["threshold"], 0.70)
        self.assertEqual(result["outerHoldout"]["candidateThresholdObservations"], 40)
        self.assertGreater(result["outerHoldout"]["thresholdBrierImprovement"], 0)
        self.assertEqual(result["innerSummary"]["brierImprovingFolds"], 3)
        self.assertEqual(result["innerSummary"]["logLossImprovingFolds"], 3)
        self.assertEqual(result["innerSummary"]["thresholdBrierImprovingFolds"], 3)

    def test_btts_diagnostic_challenger_rejects_candidate_that_loses_outer_holdout(self):
        from scripts.backtest import _btts_diagnostic_challenger

        start = datetime(2025, 1, 1)
        rows = [
            (start + timedelta(days=day), 0.80, 0.30, 1)
            for day in range(200)
        ]
        result = _btts_diagnostic_challenger(
            rows, minimum_training=10, minimum_validation=5
        )
        self.assertEqual(result["status"], "DIAGNOSTIC_CANDIDATE_NOT_CONFIRMED")
        self.assertFalse(result["activationAllowed"])

    def test_btts_diagnostic_rejects_brier_gain_with_outer_log_loss_regression(self):
        from scripts.backtest import _btts_diagnostic_challenger

        start = datetime(2025, 1, 1)
        rows = []
        for day in range(200):
            for index in range(100):
                if day < 160:
                    outcome, challenger = 1, 0.80
                else:
                    outcome, challenger = int(index < 78), 0.95
                rows.append((start + timedelta(days=day), 0.50, challenger, outcome))
        result = _btts_diagnostic_challenger(
            rows, minimum_training=10, minimum_validation=5
        )
        self.assertGreater(result["outerHoldout"]["brierImprovement"], 0)
        self.assertLess(result["outerHoldout"]["logLossImprovement"], 0)
        self.assertEqual(result["status"], "DIAGNOSTIC_CANDIDATE_NOT_CONFIRMED")
        self.assertFalse(result["activationAllowed"])

    def test_btts_diagnostic_rejects_tiny_threshold_cohorts(self):
        from scripts.backtest import _btts_diagnostic_challenger

        start = datetime(2025, 1, 1)
        rows = [
            (start + timedelta(days=day), 0.50, 0.80 if day % 10 == 0 else 0.50, 1)
            for day in range(200)
        ]
        result = _btts_diagnostic_challenger(
            rows, minimum_training=10, minimum_validation=5
        )
        self.assertEqual(result["status"], "DIAGNOSTIC_CANDIDATE_NOT_CONFIRMED")
        self.assertTrue(all(
            fold["candidateThresholdObservations"] < 5
            for fold in result["innerFolds"]
        ))
        self.assertFalse(result["activationAllowed"])

    def test_btts_diagnostic_challenger_fails_closed_on_insufficient_dates(self):
        from scripts.backtest import _btts_diagnostic_challenger

        result = _btts_diagnostic_challenger([
            (datetime(2025, 1, 1), 0.6, 0.7, 1),
            (datetime(2025, 1, 2), 0.6, 0.7, 0),
        ])
        self.assertEqual(result["status"], "INSUFFICIENT_DISTINCT_DATES")
        self.assertFalse(result["activationAllowed"])


class BTTSCalibrationGateTests(unittest.TestCase):
    def test_btts_uses_strict_shared_calibration_validation(self):
        from unittest.mock import patch
        from scripts.backtest import _btts_diagnostic_challenger

        start = datetime(2025, 1, 1)
        rows = [
            (start + timedelta(days=day), 0.50, 0.70, day % 2)
            for day in range(200)
        ]
        malformed = {
            "brierScore": 0.25,
            "logLoss": 0.6931,
            "absoluteCalibrationGap": True,
            "expectedCalibrationError": 0.02,
            "maximumCalibrationError": 0.03,
            "equalFrequencyExpectedCalibrationError": 0.02,
            "equalFrequencyMaximumCalibrationError": 0.03,
        }
        with patch("scripts.backtest._calibration_diagnostics", return_value=malformed):
            result = _btts_diagnostic_challenger(
                rows, minimum_training=10, minimum_validation=5
            )
        self.assertFalse(result["outerHoldout"]["calibrationNonInferior"])
        self.assertEqual(result["status"], "DIAGNOSTIC_CANDIDATE_NOT_CONFIRMED")
        self.assertFalse(result["activationAllowed"])

    def test_calibration_metrics_reject_values_outside_probability_range(self):
        from scripts.backtest import _calibration_metrics_non_inferior

        self.assertFalse(_calibration_metrics_non_inferior(
            {"ece": 1.2}, {"ece": 1.1}, ("ece",)
        ))
        self.assertFalse(_calibration_metrics_non_inferior(
            {"ece": 0.2}, {"ece": float("inf")}, ("ece",)
        ))


class StraightWinCalibrationGateTests(unittest.TestCase):
    def test_equal_frequency_calibration_regression_vetoes_candidate(self):
        from scripts.backtest import _calibration_metrics_non_inferior

        baseline = {
            "absoluteCalibrationGap": 0.01,
            "expectedCalibrationError": 0.03,
            "maximumCalibrationError": 0.08,
            "equalFrequencyExpectedCalibrationError": 0.04,
            "equalFrequencyMaximumCalibrationError": 0.09,
        }
        challenger = {
            "absoluteCalibrationGap": 0.01,
            "expectedCalibrationError": 0.02,
            "maximumCalibrationError": 0.07,
            "equalFrequencyExpectedCalibrationError": 0.07,
            "equalFrequencyMaximumCalibrationError": 0.12,
        }
        fields = tuple(baseline)
        self.assertFalse(_calibration_metrics_non_inferior(baseline, challenger, fields))

    def test_calibration_gate_rejects_non_finite_and_boolean_metrics(self):
        from scripts.backtest import _calibration_metrics_non_inferior

        baseline = {"ece": 0.03}
        self.assertFalse(_calibration_metrics_non_inferior(
            baseline, {"ece": float("nan")}, ("ece",)
        ))
        self.assertFalse(_calibration_metrics_non_inferior(
            baseline, {"ece": True}, ("ece",)
        ))


class StraightWinDiagnosticTests(unittest.TestCase):
    def test_straight_win_challenger_must_improve_probability_and_threshold_cohort(self):
        from scripts.backtest import _straight_win_diagnostic_challengers

        start = datetime(2025, 1, 1)
        rows = [
            (start + timedelta(days=day), 0.50, 0.30, 0.80, 0.20, 2, 0)
            for day in range(200)
        ]
        result = _straight_win_diagnostic_challengers(
            {"poisson_plus_elo": rows}, minimum_training=10, minimum_validation=5
        )
        candidate = result["candidates"]["poisson_plus_elo"]
        self.assertEqual(result["selectedCandidate"], "poisson_plus_elo")
        self.assertEqual(candidate["innerFoldCount"], 3)
        self.assertEqual(candidate["outerHoldoutObservations"], 40)
        self.assertEqual(candidate["status"], "CANDIDATE_SURVIVED_OUTER_HOLDOUT")
        self.assertGreater(candidate["outerHoldout"]["brierImprovement"], 0)
        self.assertGreater(candidate["outerHoldout"]["logLossImprovement"], 0)
        self.assertGreater(candidate["outerHoldout"]["thresholdBrierImprovement"], 0)
        self.assertFalse(candidate["outerHoldoutUsedForSelection"])
        self.assertFalse(candidate["activationAllowed"])

    def test_straight_win_challenger_rejects_side_switch_that_loses_on_holdout(self):
        from scripts.backtest import _straight_win_diagnostic_challengers

        start = datetime(2025, 1, 1)
        rows = [
            (start + timedelta(days=day), 0.80, 0.20, 0.20, 0.80, 2, 0)
            for day in range(200)
        ]
        result = _straight_win_diagnostic_challengers(
            {"poisson_plus_elo": rows}, minimum_training=10, minimum_validation=5
        )
        candidate = result["candidates"]["poisson_plus_elo"]
        self.assertEqual(result["status"], "NO_ROBUST_INNER_CANDIDATE")
        self.assertEqual(candidate["status"], "INNER_CANDIDATE_NOT_CONFIRMED")
        self.assertEqual(candidate["outerHoldout"]["status"], "NOT_EVALUATED_PENDING_INNER_SELECTION")
        self.assertFalse(candidate["activationAllowed"])

    def test_straight_win_outer_holdout_is_used_only_for_inner_selected_candidate(self):
        from scripts.backtest import _straight_win_diagnostic_challengers

        start = datetime(2025, 1, 1)
        inner_winner = []
        holdout_winner = []
        for day in range(200):
            if day < 160:
                inner_winner.append((start + timedelta(days=day), 0.50, 0.30, 0.80, 0.20, 2, 0))
                holdout_winner.append((start + timedelta(days=day), 0.50, 0.30, 0.20, 0.80, 2, 0))
            else:
                inner_winner.append((start + timedelta(days=day), 0.50, 0.30, 0.80, 0.20, 0, 2))
                holdout_winner.append((start + timedelta(days=day), 0.50, 0.30, 0.20, 0.80, 0, 2))
        result = _straight_win_diagnostic_challengers(
            {"inner_winner": inner_winner, "holdout_winner": holdout_winner},
            minimum_training=10, minimum_validation=5
        )
        self.assertEqual(result["selectedCandidate"], "inner_winner")
        self.assertEqual(result["status"], "CANDIDATE_NOT_CONFIRMED_ON_OUTER_HOLDOUT")
        self.assertEqual(
            result["candidates"]["holdout_winner"]["outerHoldout"]["status"],
            "NOT_EVALUATED_NOT_SELECTED_ON_INNER_FOLDS",
        )
        self.assertEqual(
            result["candidates"]["inner_winner"]["outerHoldout"]["status"],
            "OUTER_HOLDOUT_NOT_CONFIRMED",
        )
        self.assertFalse(result["outerHoldoutUsedForSelection"])

    def test_straight_win_rejects_probability_pairs_that_leave_no_draw_mass(self):
        from scripts.backtest import _straight_win_diagnostic_challengers

        start = datetime(2025, 1, 1)
        rows = [
            (start + timedelta(days=day), 0.70, 0.40, 0.75, 0.35, 2, 0)
            for day in range(20)
        ]
        result = _straight_win_diagnostic_challengers(
            {"overfull_candidate": rows}, minimum_training=2, minimum_validation=2
        )
        candidate = result["candidates"]["overfull_candidate"]
        self.assertEqual(candidate["observations"], 0)
        self.assertEqual(candidate["status"], "INSUFFICIENT_DISTINCT_DATES")
        self.assertFalse(result["activationAllowed"])

    def test_straight_win_challenger_fails_closed_on_invalid_probability_and_draws(self):
        from scripts.backtest import _straight_win_diagnostic_challengers

        start = datetime(2025, 1, 1)
        rows = [
            (start + timedelta(days=day), 0.7, 0.3, 0.8, 0.2, 1, 1)
            for day in range(10)
        ]
        rows.append((start + timedelta(days=11), True, 0.3, 0.8, 0.2, 1, 0))
        result = _straight_win_diagnostic_challengers(
            {"candidate": rows}, minimum_training=2, minimum_validation=2
        )
        self.assertEqual(result["candidates"]["candidate"]["observations"], 10)
        self.assertFalse(result["activationAllowed"])




class BacktestTests(unittest.TestCase):

    def test_home_scoring_threshold_challengers_use_identical_comparison_cohort(self):
        from scripts.backtest import _paired_home_scoring_threshold_comparison

        comparison = _paired_home_scoring_threshold_comparison([
            (0.90, 0.60, 1),
            (0.60, 0.90, 0),
            (0.40, 0.50, 1),
        ])
        # The third fixture is excluded because neither model selected it.
        # The first two are both scored by both models on the same cohort.
        self.assertEqual(comparison["observations"], 2)
        self.assertAlmostEqual(comparison["baselineBrierScore"], 0.185)
        self.assertAlmostEqual(comparison["challengerBrierScore"], 0.485)
        self.assertAlmostEqual(comparison["brierImprovement"], -0.3)

    def test_home_scoring_threshold_comparison_is_empty_when_no_model_selects(self):
        from scripts.backtest import _paired_home_scoring_threshold_comparison

        comparison = _paired_home_scoring_threshold_comparison([
            (0.60, 0.69, 1),
            (0.55, 0.65, 0),
        ])
        self.assertEqual(comparison["observations"], 0)
        self.assertIsNone(comparison["brierImprovement"])

    def test_home_scoring_threshold_comparison_rejects_invalid_rows_fail_closed(self):
        from scripts.backtest import _paired_home_scoring_threshold_comparison

        invalid_rows = [
            [(float("nan"), 0.90, 1)],
            [(0.90, float("inf"), 1)],
            [(1.01, 0.90, 1)],
            [(0.90, 0.80, 2)],
            [(0.90, 0.80, True)],
            [(0.90, 0.80)],
        ]
        for rows in invalid_rows:
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):
                    _paired_home_scoring_threshold_comparison(rows)



    def test_league_with_insufficient_history_remains_in_approval_denominator(self):
        from scripts.model_approval import build_approval_report

        sparse_history = [{
            "id": 9001,
            "leagueId": 1659,
            "league": "Superliga Play-offs",
            "status": "FT",
            "date": "2026-05-01T18:00:00Z",
            "home": "Alpha",
            "away": "Beta",
            "homeGoals": 1,
            "awayGoals": 0,
        }]
        backtest = evaluate(sparse_history)
        key = "1659::Superliga Play-offs"

        self.assertIn(key, backtest["leagueBreakdown"])
        self.assertEqual(backtest["leagueBreakdown"][key]["markets"], {})
        approval = build_approval_report(backtest)
        self.assertEqual(approval["leagueAssessments"][key]["status"], "NOT_READY")
        self.assertEqual(
            approval["leagueAssessments"][key]["missingMarkets"],
            ["over_1_5", "team_to_score", "btts", "straight_win"],
        )
        self.assertFalse(approval["activationAllowed"])

    def test_equal_frequency_calibration_uses_balanced_bins(self):
        from scripts.backtest import _equal_frequency_calibration

        rows = [(0.5, index % 2) for index in range(100)]
        result = _equal_frequency_calibration(rows, bins=10)
        self.assertEqual(len(result["bins"]), 10)
        self.assertEqual([item["observations"] for item in result["bins"]], [10] * 10)
        self.assertEqual(result["expectedCalibrationError"], 0.0)
        self.assertEqual(result["maximumCalibrationError"], 0.0)

    def test_equal_frequency_calibration_handles_small_and_empty_samples(self):
        from scripts.backtest import _equal_frequency_calibration

        self.assertEqual(_equal_frequency_calibration([])["bins"], [])
        result = _equal_frequency_calibration([(0.7, 1), (0.6, 0)], bins=10)
        self.assertEqual(len(result["bins"]), 2)
        self.assertEqual(sum(item["observations"] for item in result["bins"]), 2)

    def test_oof_threshold_training_respects_identity_calibration_selection(self):
        start = datetime(2026, 1, 1)
        dated = [
            (
                start + timedelta(days=day),
                0.62 + (day % 7) * 0.035,
                1 if day % 3 else 0,
            )
            for day in range(200)
        ]
        oof_rows, folds = _rolling_oof_calibrated_rows(dated, strength=None)
        self.assertEqual(len(oof_rows), 100)
        self.assertEqual(
            [(date, probability, outcome) for date, probability, outcome in oof_rows],
            [(date, probability, outcome) for date, probability, outcome in dated[100:]],
        )
        self.assertEqual(len(folds), 3)
        self.assertTrue(all(fold["calibrationSelection"] == "IDENTITY_SELECTED" for fold in folds))
        self.assertTrue(all(fold["selectedStrength"] is None for fold in folds))
        self.assertTrue(all(fold["calibratorApplied"] is False for fold in folds))

    def test_oof_threshold_training_excludes_fold_when_selected_platt_fit_unavailable(self):
        from unittest.mock import patch

        start = datetime(2026, 1, 1)
        dated = [
            (
                start + timedelta(days=day),
                0.62 + (day % 7) * 0.035,
                1 if day % 3 else 0,
            )
            for day in range(200)
        ]
        with patch("scripts.backtest._fit_platt_scaler", return_value=None):
            oof_rows, folds = _rolling_oof_calibrated_rows(dated, strength=0.25)
        self.assertEqual(oof_rows, [])
        self.assertEqual(len(folds), 3)
        self.assertTrue(all(
            fold["calibrationSelection"] == "SELECTED_PLATT_FIT_UNAVAILABLE"
            and fold["rowsIncluded"] is False
            and fold["calibratorApplied"] is False
            for fold in folds
        ))

    def test_oof_threshold_training_uses_selected_platt_strength(self):
        start = datetime(2026, 1, 1)
        dated = [
            (
                start + timedelta(days=day),
                0.62 + (day % 7) * 0.035,
                1 if day % 3 else 0,
            )
            for day in range(200)
        ]
        oof_rows, folds = _rolling_oof_calibrated_rows(dated, strength=0.25)
        self.assertEqual(len(oof_rows), 100)
        self.assertEqual(len(folds), 3)
        self.assertTrue(all(
            fold["calibrationSelection"] == "SELECTED_STRENGTH_TRAINING_ONLY_PLATT"
            for fold in folds
        ))
        self.assertTrue(all(fold["selectedStrength"] == 0.25 for fold in folds))
        self.assertTrue(all(fold["calibratorApplied"] is True for fold in folds))

    def test_oof_threshold_training_fails_closed_without_enough_distinct_dates(self):
        start = datetime(2026, 1, 1)
        dated = [
            (start + timedelta(days=day % 4), 0.82, day % 2)
            for day in range(200)
        ]
        oof_rows, folds = _rolling_oof_calibrated_rows(dated, strength=None)
        self.assertEqual(oof_rows, [])
        self.assertEqual(len(folds), 1)
        self.assertEqual(folds[0]["calibrationSelection"], "INSUFFICIENT_DISTINCT_DATES")

    def test_oof_threshold_training_fails_closed_when_folds_are_too_small(self):
        start = datetime(2026, 1, 1)
        dated = [
            (start + timedelta(days=day), 0.82, day % 2)
            for day in range(40)
        ]
        oof_rows, folds = _rolling_oof_calibrated_rows(
            dated, strength=None, minimum_training=100, minimum_validation=30
        )
        self.assertEqual(oof_rows, [])
        self.assertEqual(folds, [{
            "calibrationSelection": "INSUFFICIENT_OUT_OF_FOLD_VALIDATION",
            "calibratorApplied": False,
        }])

    def test_oof_threshold_training_rejects_invalid_calibration_strength(self):
        start = datetime(2026, 1, 1)
        dated = [(start + timedelta(days=day), 0.75, day % 2) for day in range(10)]
        for invalid in (True, 0, -0.1, 1.1, float("nan"), "0.5"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    _rolling_oof_calibrated_rows(dated, strength=invalid)

    def test_market_threshold_is_applied_after_training_only_calibration(self):
        start = datetime(2026, 1, 1)
        dated = [
            (start + timedelta(days=day), 0.82, 1 if day % 4 else 0)
            for day in range(60)
        ]
        raw_threshold_rows = list(dated)
        cutoff = start + timedelta(days=48)
        scaler = {"intercept": -2.0, "slope": 0.5, "strength": 1.0}
        evidence = _calibrated_threshold_evidence(
            dated, raw_threshold_rows, cutoff, "over_1_5", scaler
        )
        self.assertGreater(evidence["rawHoldoutSelections"], 0)
        self.assertEqual(evidence["holdout"], [])
        self.assertEqual(evidence["threshold"], 0.80)

    def test_best_team_score_entry_selects_highest_probability_side(self):
        entry = _best_team_score_entry({
            "home_team_to_score": {"probability": 0.84, "minimum": 0.80},
            "away_team_to_score": {"probability": 0.88, "minimum": 0.80},
        })
        self.assertEqual(entry["selection"], "AWAY")
        self.assertEqual(entry["probability"], 0.88)

    def test_best_team_score_rejects_malformed_probabilities_before_ranking(self):
        from scripts.backtest import _best_team_score_entry

        malformed = [
            "0.99", True, float("nan"), float("inf"), float("-inf"), -0.01, 1.01,
        ]
        for value in malformed:
            with self.subTest(value=value):
                self.assertIsNone(_best_team_score_entry({
                    "home_team_to_score": {"probability": value},
                }))
                selected = _best_team_score_entry({
                    "home_team_to_score": {"probability": value},
                    "away_team_to_score": {"probability": 0.76},
                })
                self.assertEqual(selected["selection"], "AWAY")
                self.assertEqual(selected["probability"], 0.76)

        self.assertIsNone(_best_team_score_entry(None))
        self.assertIsNone(_best_team_score_entry([]))


    def test_best_team_score_tie_breaks_to_home_and_scores_selected_side(self):
        entry = _best_team_score_entry({
            "home_team_to_score": {"probability": 0.85},
            "away_team_to_score": {"probability": 0.85},
        })
        self.assertEqual(entry["selection"], "HOME")
        actual = {"homeGoals": 0, "awayGoals": 2}
        self.assertEqual(_team_score_outcome(actual, "AWAY"), 1)
        self.assertEqual(_team_score_outcome(actual, "HOME"), 0)

    def test_duplicate_fixture_ids_do_not_inflate_backtest_history(self):
        first = {
            "id": 123, "leagueId": 8, "date": "2026-01-01T12:00:00Z",
            "home": "Alpha", "away": "Beta",
        }
        duplicate = dict(first, homeGoals=9, awayGoals=0)
        legacy = {
            "leagueId": 8, "date": "2026-01-02T12:00:00Z",
            "homeId": 1, "awayId": 2, "home": "Alpha", "away": "Beta",
        }
        legacy_duplicate = dict(legacy)
        unique, removed = _deduplicate_history(
            [first, duplicate, legacy, legacy_duplicate]
        )
        self.assertEqual(len(unique), 2)
        self.assertEqual(removed, 2)
        # Keep the first occurrence deterministically; do not silently replace
        # its outcome with a conflicting duplicate later in the feed.
        self.assertNotIn("homeGoals", unique[0])

    def test_parse_date_normalizes_offsets_to_utc_without_shifting_naive_dates(self):
        from scripts.backtest import parse_date

        offset_date = parse_date({"date": "2026-01-01T00:30:00+02:00"})
        utc_date = parse_date({"date": "2025-12-31T22:30:00Z"})
        naive_date = parse_date({"date": "2026-01-01 00:30:00"})
        self.assertEqual(offset_date, datetime(2025, 12, 31, 22, 30))
        self.assertEqual(offset_date, utc_date)
        self.assertEqual(naive_date, datetime(2026, 1, 1, 0, 30))

    def test_chronological_cutoff_uses_distinct_dates_not_fixture_count(self):
        dates = [datetime(2026, 1, day) for day in (1, 2, 3, 4, 5, 5, 5, 6, 7, 8)]
        self.assertEqual(_chronological_cutoff(dates), datetime(2026, 1, 7).date())
        self.assertIsNone(_chronological_cutoff(dates[:4]))

    def test_chronological_split_keeps_same_date_fixtures_together(self):
        dates = [datetime(2026, 1, day) for day in (1, 2, 3, 4, 5, 5, 6, 7, 8, 9)]
        rows = [(date, 0.8, index % 2) for index, date in enumerate(dates)]
        training, holdout, cutoff = _chronological_split(rows)
        self.assertIsNotNone(cutoff)
        self.assertEqual(cutoff, datetime(2026, 1, 8).date())
        self.assertEqual(len(training), 8)
        self.assertEqual(len(holdout), 2)
        self.assertEqual(len(training) + len(holdout), len(rows))

    def test_chronological_split_never_splits_different_kickoff_times_on_same_day(self):
        dates = [
            datetime(2026, 2, 1, 9, 0),
            datetime(2026, 2, 2, 12, 0),
            datetime(2026, 2, 3, 10, 0),
            datetime(2026, 2, 4, 8, 0),
            datetime(2026, 2, 5, 9, 0),
            datetime(2026, 2, 5, 20, 0),
            datetime(2026, 2, 6, 11, 0),
            datetime(2026, 2, 7, 14, 0),
            datetime(2026, 2, 8, 16, 0),
            datetime(2026, 2, 9, 18, 0),
        ]
        rows = [(date, 0.8, index % 2) for index, date in enumerate(dates)]
        training, holdout, cutoff = _chronological_split(rows)
        self.assertEqual(cutoff, datetime(2026, 2, 8).date())
        self.assertEqual(len(training), 8)
        self.assertEqual(len(holdout), 2)
        self.assertTrue(all(date.date() < cutoff for date, _, _ in rows if date.date() < cutoff))
        self.assertEqual(sum(date.date() == cutoff for date, _, _ in rows), 1)

    def test_ablation_holdout_is_date_disjoint_and_uses_training_only_reference_rate(self):
        rows = [
            (datetime(2026, 3, day), 0.7, outcome)
            for day, outcome in enumerate((1, 1, 1, 1, 0, 0, 0, 0, 1, 1), start=1)
        ]
        threshold_rows = [row for row in rows if row[1] >= 0.75]
        result = _variant_holdout_summary(rows, threshold_rows)

        self.assertEqual(result["cutoff"], "2026-03-09")
        self.assertEqual(result["trainingObservations"], 8)
        self.assertEqual(result["holdout"]["observations"], 2)
        self.assertAlmostEqual(result["holdout"]["referenceBrierScore"], 0.25)
        self.assertEqual(result["thresholdHoldout"]["observations"], 0)
        self.assertEqual(result["status"], "EVALUATED")

    def test_league_holdout_is_explicitly_insufficient_without_enough_dates(self):
        rows = [(datetime(2026, 1, day), 0.82, 1) for day in (1, 2, 3, 4)]
        result = _league_market_holdout(rows, rows)
        self.assertEqual(result["observations"], 4)
        self.assertEqual(result["trainingObservations"], 0)
        self.assertEqual(result["status"], "INSUFFICIENT_SAMPLE")
        self.assertEqual(result["calibrationReview"]["status"], "NOT_READY")
        self.assertIsNone(result["cutoff"])

    def test_league_holdout_uses_only_earlier_dates_for_reference(self):
        rows = [(datetime(2026, 1, day), 0.82, int(day < 9)) for day in range(1, 11)]
        result = _league_market_holdout(rows, rows)
        self.assertEqual(result["cutoff"], "2026-01-09")
        self.assertEqual(result["trainingObservations"], 8)
        self.assertEqual(result["observations"], 2)
        self.assertEqual(result["thresholdSelectionHoldout"]["rawTrainingSelections"], 8)
        self.assertEqual(result["thresholdSelectionHoldout"]["rawHoldoutSelections"], 2)
        # Raw threshold counts remain visible, but ten dates cannot satisfy
        # the minimum chronological OOF fold sizes. In-sample rows must not be
        # substituted for independent training threshold evidence.
        self.assertEqual(result["thresholdSelectionHoldout"]["trainingObservations"], 0)
        self.assertEqual(result["thresholdSelectionHoldout"]["observations"], 2)
        self.assertEqual(
            result["thresholdSelectionHoldout"]["calibrationMethod"]["trainingOofFolds"][0]["calibrationSelection"],
            "INSUFFICIENT_OUT_OF_FOLD_VALIDATION",
        )
        sensitivity = result["thresholdSensitivity"]
        self.assertEqual([item["threshold"] for item in sensitivity],
                         [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85])
        # 0.70 and 0.75 are below the fixture probability (0.82), so both
        # retain the same 8/2 chronological split. The 0.85 row is zero-pick.
        self.assertEqual(sensitivity[5]["trainingSelections"], 8)
        self.assertEqual(sensitivity[5]["holdoutSelections"], 2)
        self.assertEqual(sensitivity[6]["trainingSelections"], 8)
        self.assertEqual(sensitivity[6]["holdoutSelections"], 2)
        self.assertEqual(sensitivity[8]["trainingSelections"], 0)
        self.assertEqual(sensitivity[8]["holdoutSelections"], 0)
        self.assertEqual(sensitivity[5]["sampleStatus"], "INSUFFICIENT_SAMPLE")

    def test_threshold_holdout_calibration_is_selected_without_using_outer_holdout(self):
        from scripts.backtest import _select_platt_scaler

        rows = [
            (datetime(2026, 1, 1) + timedelta(days=day - 1), 0.82 if day % 2 == 0 else 0.61, int(day % 4 != 0))
            for day in range(1, 301)
        ]
        threshold_rows = [row for row in rows if row[1] >= 0.80]
        threshold_training, threshold_holdout, cutoff = _chronological_split(threshold_rows)
        dated_training = [row for row in rows if row[0].date() < cutoff]
        expected_scaler, expected_method = _select_platt_scaler(dated_training)

        result = _league_market_holdout(rows, threshold_rows)
        selection = result["thresholdSelectionHoldout"]

        self.assertEqual(selection["rawTrainingSelections"], len(threshold_training))
        self.assertEqual(selection["rawHoldoutSelections"], len(threshold_holdout))
        self.assertIn(expected_method, str(selection["calibrationMethod"]))
        self.assertEqual(selection["calibrationMethod"]["selection"], expected_method)
        self.assertEqual(selection["calibrationReview"]["status"], "NOT_READY")

    def test_calibrator_is_rejected_when_inner_chronological_validation_does_not_improve(self):
        from scripts.backtest import _select_platt_scaler

        rows = [
            (datetime(2026, 1, 1) + timedelta(days=day - 1), 0.8, int(day % 5 != 0))
            for day in range(1, 301)
        ]
        scaler, method = _select_platt_scaler(rows)
        self.assertIsNone(scaler)
        self.assertEqual(method, "IDENTITY_CALIBRATION_DID_NOT_IMPROVE_ROLLING_VALIDATION")

    def test_default_threshold_sensitivity_includes_lower_coverage_diagnostics(self):
        from scripts.backtest import _threshold_sensitivity
        rows = [(datetime(2025, 1, day), 0.51, 1) for day in range(1, 21)]
        result = _threshold_sensitivity(rows, datetime(2025, 1, 17).date())
        self.assertEqual(
            [item["threshold"] for item in result],
            [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85],
        )
        self.assertEqual(result[0]["trainingSelections"], 16)
        self.assertEqual(result[1]["holdoutSelections"], 4)

    def test_threshold_sensitivity_keeps_holdout_separate_and_does_not_change_thresholds(self):
        from scripts.backtest import _threshold_sensitivity

        rows = [
            (datetime(2026, 1, 1) + timedelta(days=day - 1),
             0.82 if day % 2 else 0.68, int(day % 5 != 0))
            for day in range(1, 301)
        ]
        cutoff = (datetime(2026, 1, 1) + timedelta(days=150)).date()
        result = _threshold_sensitivity(rows, cutoff, thresholds=(0.55, 0.80))
        self.assertEqual([item["threshold"] for item in result], [0.55, 0.80])
        self.assertGreater(result[0]["trainingSelections"], result[1]["trainingSelections"])
        self.assertGreater(result[0]["holdoutSelections"], result[1]["holdoutSelections"])
        self.assertEqual(result[0]["sampleStatus"], "SUFFICIENT_FOR_REVIEW")
        self.assertEqual(result[1]["sampleStatus"], "INSUFFICIENT_SAMPLE")



    def test_platt_strength_zero_preserves_raw_probabilities(self):
        from scripts.backtest import _apply_platt_scaler
        rows = [(0.8, 1), (0.4, 0)]
        scaler = {"intercept": -0.5, "slope": 0.6, "strength": 0.0}
        self.assertEqual(_apply_platt_scaler(rows, scaler), rows)

    def test_rolling_calibration_requires_consistent_improvement_across_folds(self):
        from scripts.backtest import _select_platt_scaler

        rows = []
        start = datetime(2026, 1, 1)
        for day in range(20):
            probability = 0.9 if day % 2 else 0.8
            successes = 8 if day % 2 else 7
            for index in range(10):
                rows.append((start + timedelta(days=day), probability, int(index < successes)))
        scaler, method = _select_platt_scaler(rows)
        self.assertIsNotNone(scaler)
        self.assertEqual(method, "CHRONOLOGICALLY_VALIDATED_PLATT")
        self.assertGreaterEqual(scaler["innerValidation"]["positiveFolds"], 2)
        self.assertEqual(scaler["innerValidation"]["foldCount"], 3)
        self.assertEqual(
            scaler["innerValidation"]["strengthsTested"],
            [0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 1.00],
        )
        self.assertIn(
            scaler["innerValidation"]["strength"],
            scaler["innerValidation"]["strengthsTested"],
        )
        self.assertIn(
            scaler["innerValidation"]["strength"],
            scaler["innerValidation"]["eligibleStrengths"],
        )

    def test_prior_history_uses_exact_rolling_window_and_prior_same_day_kickoffs(self):
        from scripts.backtest import _prior_history, BACKTEST_LOOKBACK_DAYS
        kickoff = datetime(2026, 12, 1, 15, 0)
        rows = [
            {"date": "2025-11-30 15:00:00"},
            {"date": "2025-12-01 14:59:00"},
            {"date": "2026-04-01 12:00:00"},
            {"date": "2026-08-01 12:00:00"},
            {"date": "2026-12-01 09:00:00"},
            {"date": "2026-12-01 15:00:00"},
            {"date": "2026-12-01 16:00:00"},
            {"date": "2026-12-02 09:00:00"},
        ]
        selected = _prior_history(rows, len(rows), kickoff)
        self.assertEqual(BACKTEST_LOOKBACK_DAYS, 365)
        self.assertEqual([row["date"] for row in selected], [
            "2026-04-01 12:00:00",
            "2026-08-01 12:00:00",
            "2026-12-01 09:00:00",
        ])

    def test_expanded_lookback_increases_real_history_evaluation_coverage(self):
        history_path = Path("data/history.json")
        if not history_path.exists():
            self.skipTest("Repository historical dataset is unavailable.")
        history = json.loads(history_path.read_text(encoding="utf-8")).get("fixtures", [])
        report = evaluate(history)
        over15 = report["markets"]["over_1_5"]["observations"]
        self.assertGreater(over15, 330, "365-day lookback should evaluate more Over 1.5 cases than the former 90-day baseline.")
        self.assertLess(report["skippedForInsufficientHistory"], 320)
        self.assertIn("prior 365-day", report["method"])
        self.assertEqual(report["modelValidation"], "NOT_APPROVED")
        self.assertTrue(report["leagueBreakdown"])
        evaluated_leagues = [
            league for league in report["leagueBreakdown"].values()
            if league["markets"]
        ]
        self.assertTrue(evaluated_leagues)
        for league in evaluated_leagues:
            self.assertIn("modelVariantComparison", league)
            self.assertIn("btts", league["modelVariantComparison"])
            self.assertIn("straight_win", league["modelVariantComparison"])
            self.assertIn("chronologicalHoldout", league["modelVariantComparison"]["btts"]["poisson_plus_elo"])
        print("REAL_DATA_BACKTEST:", json.dumps({
            "historyFixtures": report["historyFixtures"],
            "skippedForInsufficientHistory": report["skippedForInsufficientHistory"],
            "model_variant_comparison": report["modelVariantComparison"],
            "markets": {
                key: {
                    "all_predictions": value["observations"],
                    "all_brier": value["brierScore"],
                    "all_calibration_gap": value["absoluteCalibrationGap"],
                    "threshold_picks": value["thresholdPerformance"]["observations"],
                    "threshold_hit_rate": value["thresholdPerformance"]["hitRate"],
                    "threshold_brier": value["thresholdPerformance"]["brierScore"],
                    "holdout_train_picks": report["recentChronologicalHoldout"]["markets"][key]["thresholdSelectionHoldout"]["trainingObservations"],
                    "holdout_test_picks": report["recentChronologicalHoldout"]["markets"][key]["thresholdSelectionHoldout"]["observations"],
                    "calibration_method": report["recentChronologicalHoldout"]["markets"][key]["thresholdSelectionHoldout"]["calibrationMethod"],
                    "calibration_review": report["recentChronologicalHoldout"]["markets"][key]["thresholdSelectionHoldout"]["calibrationReview"],
                    "calibrated_brier": (report["recentChronologicalHoldout"]["markets"][key]["thresholdSelectionHoldout"]["calibrated"] or {}).get("brierScore"),
                    "calibrated_gap": (report["recentChronologicalHoldout"]["markets"][key]["thresholdSelectionHoldout"]["calibrated"] or {}).get("absoluteCalibrationGap"),
                    "calibrated_ece": (report["recentChronologicalHoldout"]["markets"][key]["thresholdSelectionHoldout"]["calibrated"] or {}).get("expectedCalibrationError"),
                }
                for key, value in report["markets"].items()
            },
        }, sort_keys=True))


    def test_home_scoring_candidate_probabilities_reconstruct_current_blend(self):
        from scripts.backtest import (
            _home_scoring_candidate_probabilities, HOME_SCORING_BASELINE_ID,
        )

        prediction = {
            "sample": {"home_at_home": 0, "home_all": 8},
            "teamScoringModel": {
                "homeScoringEvidence": {
                    "poissonProbability": 0.8,
                    "sampleCount": 5,
                    "scoredCount": 4,
                    "leaguePriorRate": 0.7,
                    "priorMatches": 4.0,
                    "venuePosterior": (4 + 4 * 0.7) / 9,
                    "rawProbability": 0.65 * 0.8 + 0.35 * ((4 + 4 * 0.7) / 9),
                    "sampleSource": "overall_form_fallback",
                },
                # Rounded legacy fields must never be used to reconstruct evidence.
                "homePoissonProbability": 0.8,
                "homeVenueScoringRate": 0.8,
            },
            "leagueBaseline": {"homeScoringRate": 0.7},
            "markets": {"home_team_to_score": {"rawProbability": 0.7844}},
        }
        probabilities = _home_scoring_candidate_probabilities(prediction)
        exact_baseline = 0.65 * 0.8 + 0.35 * ((4 + 4 * 0.7) / 9)
        self.assertAlmostEqual(probabilities[HOME_SCORING_BASELINE_ID], exact_baseline)
        posterior = (4 + 4 * 0.7) / 9
        expected_logit_pool = 1 / (1 + __import__("math").exp(-0.5 * (
            __import__("math").log(0.8 / 0.2)
            + __import__("math").log(posterior / (1 - posterior))
        )))
        self.assertAlmostEqual(probabilities["logit_pool_50_50_prior4"], expected_logit_pool)
        self.assertTrue(all(0 <= value <= 1 for value in probabilities.values()))
        prediction["teamScoringModel"]["homeScoringEvidence"]["scoredCount"] = 5
        self.assertEqual(_home_scoring_candidate_probabilities(prediction), {})

    def test_home_scoring_challenger_uses_inner_folds_then_one_outer_holdout(self):
        from scripts.backtest import _compare_home_scoring_challengers, _chronological_cutoff

        start = datetime(2026, 1, 1)
        rows = []
        for day in range(60):
            for index in range(100):
                # Two stable risk groups create genuine discrimination:
                # the first 40 fixtures score at 95%, the remaining 60 at 75%.
                # The challenger is calibrated within each group and beats the
                # training-only global base-rate benchmark on every time window.
                high_risk_group = index < 40
                outcome = int(
                    index < 38 if high_risk_group
                    else index - 40 < 45
                )
                poisson_probability = 0.95 if high_risk_group else 0.75
                probabilities = {
                    "current_65_35_prior4": 0.83,
                    "poisson_only": poisson_probability,
                    "poisson_80_20_prior4": 0.83,
                    "poisson_50_50_prior4": 0.83,
                    "poisson_65_35_prior2": 0.83,
                    "poisson_65_35_prior8": 0.83,
                    "venue_posterior_only_prior4": 0.83,
                    "logit_pool_50_50_prior4": 0.83,
                }
                rows.append((start + timedelta(days=day), probabilities, outcome))
        cutoff = _chronological_cutoff(row[0] for row in rows)
        report = _compare_home_scoring_challengers(rows, cutoff)

        self.assertEqual(report["selectedCandidate"], "poisson_only")
        self.assertEqual(report["innerFoldCount"], 3)
        self.assertFalse(report["outerHoldoutUsedForSelection"])
        self.assertEqual(report["outerHoldout"]["status"], "OUTER_HOLDOUT_CONFIRMED")
        self.assertEqual(report["status"], "CANDIDATE_SURVIVED_OUTER_HOLDOUT")
        self.assertGreater(
            report["outerHoldout"]["improvements"]["thresholdBrierImprovement"], 0
        )
        self.assertFalse(report["activationAllowed"])

    def test_home_scoring_challenger_does_not_rescue_candidate_with_bad_outer_holdout(self):
        from scripts.backtest import _compare_home_scoring_challengers, _chronological_cutoff

        start = datetime(2026, 1, 1)
        rows = []
        for day in range(60):
            for index in range(100):
                # The candidate is better throughout inner training but reverses
                # on the untouched final 20%; it must not be accepted.
                outcome = int(index < (75 if day < 48 else 20))
                probabilities = {
                    "current_65_35_prior4": 0.70,
                    "poisson_only": 0.78,
                    "poisson_80_20_prior4": 0.70,
                    "poisson_50_50_prior4": 0.70,
                    "poisson_65_35_prior2": 0.70,
                    "poisson_65_35_prior8": 0.70,
                    "venue_posterior_only_prior4": 0.70,
                    "logit_pool_50_50_prior4": 0.70,
                }
                rows.append((start + timedelta(days=day), probabilities, outcome))
        cutoff = _chronological_cutoff(row[0] for row in rows)
        report = _compare_home_scoring_challengers(rows, cutoff)

        self.assertEqual(report["selectedCandidate"], "poisson_only")
        self.assertEqual(report["outerHoldout"]["status"], "OUTER_HOLDOUT_NOT_CONFIRMED")
        self.assertEqual(report["status"], "CANDIDATE_NOT_CONFIRMED_ON_OUTER_HOLDOUT")
        self.assertLess(
            report["outerHoldout"]["improvements"]["thresholdBrierImprovement"], 0
        )
        self.assertFalse(report["activationAllowed"])

    def test_home_scoring_challenger_fails_closed_when_no_variant_improves(self):
        from scripts.backtest import _compare_home_scoring_challengers, _chronological_cutoff

        start = datetime(2026, 1, 1)
        rows = []
        for day in range(60):
            for index in range(10):
                outcome = int(index < 8)
                probabilities = {
                    "current_65_35_prior4": 0.70,
                    "poisson_only": 0.70,
                    "poisson_80_20_prior4": 0.70,
                    "poisson_50_50_prior4": 0.70,
                    "poisson_65_35_prior2": 0.70,
                    "poisson_65_35_prior8": 0.70,
                    "venue_posterior_only_prior4": 0.70,
                    "logit_pool_50_50_prior4": 0.70,
                }
                rows.append((start + timedelta(days=day), probabilities, outcome))
        cutoff = _chronological_cutoff(row[0] for row in rows)
        report = _compare_home_scoring_challengers(rows, cutoff)

        self.assertEqual(report["status"], "NO_ROBUST_CANDIDATE")
        self.assertIsNone(report["selectedCandidate"])
        self.assertEqual(report["outerHoldout"]["status"], "NOT_EVALUATED_NO_ROBUST_INNER_CANDIDATE")
        self.assertFalse(report["activationAllowed"])

    def test_market_outcomes(self):
        match = {"homeGoals": 2, "awayGoals": 1}
        result = outcomes(match)
        self.assertEqual(result["over_1_5"], 1)
        self.assertEqual(result["over_2_5"], 1)
        self.assertEqual(result["under_2_5"], 0)
        self.assertEqual(result["under_3_5"], 1)
        self.assertEqual(result["either_team_to_score"], 1)
        self.assertEqual(result["home_team_to_score"], 1)
        self.assertEqual(result["away_team_to_score"], 1)
        self.assertEqual(result["btts"], 1)
        self.assertEqual(result["straight_win"], 1)

    def test_threshold_summary_uses_only_qualifying_predictions(self):
        result = _summarize_threshold([(0.82, 1), (0.91, 0), (0.85, 1)])
        self.assertEqual(result["observations"], 3)
        self.assertAlmostEqual(result["hitRate"], 2 / 3, places=4)
        self.assertEqual(result["status"], "INSUFFICIENT_SAMPLE")

    def test_manual_review_requires_one_hundred_qualifying_selections(self):
        result = _summarize_threshold([(0.85, 1)] * 100)
        self.assertEqual(result["observations"], 100)
        self.assertEqual(result["status"], "READY_FOR_MANUAL_REVIEW")

    def test_wilson_interval_reflects_uncertainty_at_small_samples(self):
        interval = _wilson_interval(8, 10)
        self.assertLess(interval[0], 0.8)
        self.assertGreater(interval[1], 0.8)
        self.assertGreater(interval[1] - interval[0], 0.25)
        self.assertIsNone(_wilson_interval(0, 0))

    def test_platt_calibrator_requires_minimum_training_sample(self):
        self.assertIsNone(_fit_platt_scaler([(0.7, 1)] * 99))
        self.assertIsNotNone(_fit_platt_scaler([(0.7, 1), (0.3, 0)] * 50))

    def test_platt_calibrator_is_fitted_and_preserves_probability_order(self):
        rows = []
        for i in range(100):
            rows.append((0.8, 1 if i % 10 < 7 else 0))
            rows.append((0.2, 1 if i % 10 < 3 else 0))
        scaler = _fit_platt_scaler(rows)
        self.assertIsNotNone(scaler)
        calibrated = _apply_platt_scaler([(0.2, 0), (0.8, 1)], scaler)
        self.assertGreater(calibrated[1][0], calibrated[0][0])
        self.assertTrue(all(0 < probability < 1 for probability, _ in calibrated))

    def test_calibration_diagnostics_reports_error_and_skill(self):
        rows = [(0.8, 1), (0.8, 0), (0.6, 1), (0.6, 1)]
        result = _calibration_diagnostics(rows, reference_rate=0.5, bins=5)
        self.assertEqual(result["observations"], 4)
        self.assertAlmostEqual(result["brierScore"], 0.25, places=4)
        self.assertIsNotNone(result["expectedCalibrationError"])
        self.assertIsNotNone(result["brierSkillScore"])

    def test_calibration_review_requires_strong_independent_holdout_evidence(self):
        passing = {
            "observations": 120, "trainingObservations": 300,
            "calibratedHoldout": {
                "brierSkillScore": 0.03, "absoluteCalibrationGap": 0.02,
                "expectedCalibrationError": 0.03, "maximumCalibrationError": 0.08,
                "equalFrequencyExpectedCalibrationError": 0.04,
                "equalFrequencyMaximumCalibrationError": 0.09,
            },
        }
        result = _calibration_review(passing)
        self.assertEqual(result["status"], "PASS_FOR_MANUAL_REVIEW")
        self.assertIn("does not approve", result["note"])

        weak = {
            "observations": 95, "trainingObservations": 218,
            "calibratedHoldout": {
                "brierSkillScore": 0.005, "absoluteCalibrationGap": 0.06,
                "expectedCalibrationError": 0.08, "maximumCalibrationError": 0.15,
                "equalFrequencyExpectedCalibrationError": 0.09,
                "equalFrequencyMaximumCalibrationError": 0.18,
            },
        }
        result = _calibration_review(weak)
        self.assertEqual(result["status"], "NOT_READY")
        self.assertFalse(result["checks"]["holdout_sample"])
        self.assertFalse(result["checks"]["calibration_gap"])

    def test_missing_equal_frequency_diagnostics_fail_closed(self):
        diagnostics = {
            "observations": 120,
            "trainingObservations": 300,
            "calibratedHoldout": {
                "brierSkillScore": 0.03,
                "absoluteCalibrationGap": 0.02,
                "expectedCalibrationError": 0.03,
                "maximumCalibrationError": 0.08,
            },
        }
        result = _calibration_review(diagnostics)
        self.assertEqual(result["status"], "NOT_READY")
        self.assertFalse(result["checks"]["equal_frequency_expected_calibration_error"])
        self.assertFalse(result["checks"]["equal_frequency_maximum_calibration_error"])

    def test_equal_frequency_calibration_can_veto_sparse_fixed_width_pass(self):
        diagnostics = {
            "observations": 287,
            "trainingObservations": 308,
            "calibratedHoldout": {
                "brierSkillScore": 0.02,
                "absoluteCalibrationGap": 0.0162,
                "expectedCalibrationError": 0.0162,
                "maximumCalibrationError": 0.0162,
                "equalFrequencyExpectedCalibrationError": 0.0614,
                "equalFrequencyMaximumCalibrationError": 0.1399,
            },
        }
        result = _calibration_review(diagnostics)
        self.assertEqual(result["status"], "NOT_READY")
        self.assertTrue(result["checks"]["expected_calibration_error"])
        self.assertTrue(result["checks"]["maximum_calibration_error"])
        self.assertFalse(result["checks"]["equal_frequency_expected_calibration_error"])
        self.assertFalse(result["checks"]["equal_frequency_maximum_calibration_error"])

    def test_calibration_review_rejects_malformed_and_non_finite_metrics(self):
        from copy import deepcopy
        from math import inf, nan

        valid = {
            "observations": 120,
            "trainingObservations": 300,
            "calibratedHoldout": {
                "brierSkillScore": 0.03,
                "absoluteCalibrationGap": 0.02,
                "expectedCalibrationError": 0.03,
                "maximumCalibrationError": 0.08,
                "equalFrequencyExpectedCalibrationError": 0.04,
                "equalFrequencyMaximumCalibrationError": 0.09,
            },
        }
        invalid_cases = (
            ("expectedCalibrationError", nan, "expected_calibration_error"),
            ("maximumCalibrationError", inf, "maximum_calibration_error"),
            ("equalFrequencyExpectedCalibrationError", "0.01",
             "equal_frequency_expected_calibration_error"),
            ("equalFrequencyMaximumCalibrationError", True,
             "equal_frequency_maximum_calibration_error"),
            ("absoluteCalibrationGap", -0.01, "calibration_gap"),
            ("brierSkillScore", inf, "positive_brier_skill"),
        )
        for field, value, check in invalid_cases:
            with self.subTest(field=field, value=value):
                diagnostics = deepcopy(valid)
                diagnostics["calibratedHoldout"][field] = value
                result = _calibration_review(diagnostics)
                self.assertEqual(result["status"], "NOT_READY")
                self.assertFalse(result["checks"][check])

    def test_calibration_review_rejects_malformed_sample_counts(self):
        from copy import deepcopy

        valid = {
            "observations": 120,
            "trainingObservations": 300,
            "calibratedHoldout": {
                "brierSkillScore": 0.03,
                "absoluteCalibrationGap": 0.02,
                "expectedCalibrationError": 0.03,
                "maximumCalibrationError": 0.08,
                "equalFrequencyExpectedCalibrationError": 0.04,
                "equalFrequencyMaximumCalibrationError": 0.09,
            },
        }
        for field, value in (("observations", True), ("trainingObservations", "300"),
                             ("observations", 120.5)):
            with self.subTest(field=field, value=value):
                diagnostics = deepcopy(valid)
                diagnostics[field] = value
                result = _calibration_review(diagnostics)
                self.assertEqual(result["status"], "NOT_READY")
                self.assertFalse(result["checks"][
                    "holdout_sample" if field == "observations" else "training_sample"
                ])

    def test_empty_calibration_diagnostics_is_explicit(self):
        result = _calibration_diagnostics([])
        self.assertEqual(result["observations"], 0)
        self.assertIsNone(result["brierScore"])
        self.assertIsNone(result["expectedCalibrationError"])

    def test_empty_threshold_summary_is_explicit(self):
        result = _summarize_threshold([])
        self.assertEqual(result["observations"], 0)
        self.assertIsNone(result["hitRate"])
        self.assertEqual(result["status"], "INSUFFICIENT_SAMPLE")

    def test_straight_win_scores_the_selected_side_not_always_the_home_side(self):
        home_win = {"homeGoals": 2, "awayGoals": 0}
        away_win = {"homeGoals": 0, "awayGoals": 2}
        draw = {"homeGoals": 1, "awayGoals": 1}
        self.assertEqual(_straight_win_outcome(home_win, "HOME"), 1)
        self.assertEqual(_straight_win_outcome(home_win, "AWAY"), 0)
        self.assertEqual(_straight_win_outcome(away_win, "AWAY"), 1)
        self.assertEqual(_straight_win_outcome(away_win, "HOME"), 0)
        self.assertEqual(_straight_win_outcome(draw, "HOME"), 0)
        self.assertEqual(_straight_win_outcome(draw, "AWAY"), 0)

    def test_invalid_straight_win_selection_is_rejected(self):
        with self.assertRaises(ValueError):
            _straight_win_outcome({"homeGoals": 1, "awayGoals": 0}, "DRAW")

    def test_draw_is_not_a_straight_win(self):
        result = outcomes({"homeGoals": 1, "awayGoals": 1})
        self.assertEqual(result["straight_win"], 0)


    def test_binary_log_loss_penalizes_confident_wrong_predictions(self):
        from scripts.backtest import _binary_log_loss

        confident_wrong = _binary_log_loss([(0.99, 0), (0.01, 1)])
        uncertain = _binary_log_loss([(0.50, 0), (0.50, 1)])
        self.assertGreater(confident_wrong, uncertain)
        self.assertAlmostEqual(uncertain, 0.693147, places=5)

    def test_binary_log_loss_rejects_non_binary_outcomes(self):
        from scripts.backtest import _binary_log_loss

        with self.assertRaises(ValueError):
            _binary_log_loss([(0.7, 2)])

    def test_binary_log_loss_rejects_fractional_outcomes(self):
        from scripts.backtest import _binary_log_loss

        with self.assertRaises(ValueError):
            _binary_log_loss([(0.7, 1.2)])

    def test_binary_log_loss_rejects_invalid_probabilities(self):
        from scripts.backtest import _binary_log_loss

        for probability in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(probability=probability):
                with self.assertRaises(ValueError):
                    _binary_log_loss([(probability, 1)])
