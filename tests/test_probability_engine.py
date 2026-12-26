import unittest
from unittest.mock import patch
from scripts.probability_engine import MODEL_VERSION, THRESHOLDS, estimate_fixture as _estimate_fixture, team_matches, valid_result, is_upcoming_fixture, _scoring_probability, _calibrate_probability, poisson_probabilities, _shrunk_average, _calibration_for_market


def estimate_fixture(fixture, history, *args, **kwargs):
    """Give legacy synthetic unit fixtures an explicit chronological cutoff."""
    fixture = dict(fixture)
    history = [dict(row) for row in history]
    if not any(key in fixture for key in ("date", "timestamp")):
        fixture["date"] = "2026-02-01T12:00:00Z"
        for row in history:
            if not any(key in row for key in ("date", "timestamp")):
                row["date"] = "2026-01-01T12:00:00Z"
    fixture.setdefault("leagueId", 999)
    fixture.setdefault("type", "men")
    for row in history:
        row.setdefault("leagueId", fixture["leagueId"])
        row.setdefault("type", fixture["type"])
    return _estimate_fixture(fixture, history, *args, **kwargs)



class ProbabilityEngineTests(unittest.TestCase):

    def test_calibration_requires_matching_competition_type(self):
        method_men = {"intercept": 0.1, "slope": 1.0, "strength": 0.5, "selection": "CHRONOLOGICALLY_VALIDATED_PLATT"}
        method_women = {"intercept": -0.2, "slope": 0.9, "strength": 0.4, "selection": "CHRONOLOGICALLY_VALIDATED_PLATT"}
        report = {
            "modelVersion": MODEL_VERSION,
            "recentChronologicalHoldout": {
                "markets": {"over_1_5": {"calibrationMethod": method_men}},
                "competitionTypes": {
                    "men": {"markets": {"over_1_5": {"calibrationMethod": method_men}}},
                    "women": {"markets": {"over_1_5": {"calibrationMethod": method_women}}},
                },
            },
        }
        men, men_reason = _calibration_for_market(report, "over_1_5", "men")
        women, women_reason = _calibration_for_market(report, "over_1_5", "women")
        self.assertEqual(men_reason, "CHRONOLOGICALLY_VALIDATED_PLATT")
        self.assertEqual(women_reason, "CHRONOLOGICALLY_VALIDATED_PLATT")
        self.assertNotEqual(men["intercept"], women["intercept"])
        self.assertEqual(_calibration_for_market(report, "over_1_5", "unknown"), (None, "COMPETITION_TYPE_UNKNOWN"))
        self.assertEqual(_calibration_for_market(report, "over_1_5", "u21"), (None, "COMPETITION_TYPE_CALIBRATION_MISSING"))

    def test_user_agreed_market_thresholds_are_consistent(self):
        self.assertEqual(THRESHOLDS['btts'], 0.70)
        self.assertEqual(THRESHOLDS['btts_no'], 0.75)
        self.assertEqual(THRESHOLDS['home_win'], 0.75)
        self.assertEqual(THRESHOLDS['away_win'], 0.75)
        self.assertEqual(THRESHOLDS['draw'], 0.75)
        self.assertEqual(THRESHOLDS['double_chance'], 0.80)
        self.assertEqual(THRESHOLDS['home_team_to_score'], 0.70)
        self.assertEqual(THRESHOLDS['away_team_to_score'], 0.70)
        self.assertEqual(THRESHOLDS['straight_win'], 0.70)
        self.assertEqual(THRESHOLDS['under_4_5'], 0.80)
        self.assertEqual(THRESHOLDS['over_2_5'], 0.75)
        self.assertEqual(THRESHOLDS['under_2_5'], 0.75)
        self.assertEqual(THRESHOLDS['under_3_5'], 0.75)

    def setUp(self):
        self.history = []
        for i in range(8):
            self.history.append({"status":"FT","home":"Alpha","away":f"Rival{i}","homeGoals":2,"awayGoals":0})
            self.history.append({"status":"FT","home":f"Opponent{i}","away":"Beta","homeGoals":2,"awayGoals":0})
        for i in range(4):
            self.history.append({"status":"FT","home":f"Neutral{i}","away":"Alpha","homeGoals":1,"awayGoals":2})
            self.history.append({"status":"FT","home":"Beta","away":f"NeutralAway{i}","homeGoals":1,"awayGoals":1})

    def test_upcoming_fixture_filter_rejects_stale_provider_status(self):
        now = 1_800_000_000
        self.assertTrue(is_upcoming_fixture(
            {"status": "NS", "timestamp": now + 3600}, now
        ))
        self.assertFalse(is_upcoming_fixture(
            {"status": "NS", "timestamp": now - 60}, now
        ))
        self.assertFalse(is_upcoming_fixture(
            {"status": "1H", "timestamp": now + 3600}, now
        ))
        self.assertFalse(is_upcoming_fixture(
            {"status": "NS", "date": "not-a-date"}, now
        ))

    def test_calibration_rejects_non_finite_boolean_and_rank_reversing_parameters(self):
        from scripts.probability_engine import _calibration_for_market, _valid_calibration_parameters

        invalid = [
            {"intercept": float("nan"), "slope": 1.0, "strength": 1.0},
            {"intercept": 0.0, "slope": float("inf"), "strength": 1.0},
            {"intercept": 0.0, "slope": -0.1, "strength": 1.0},
            {"intercept": 0.0, "slope": 1.0, "strength": 1.01},
            {"intercept": True, "slope": 1.0, "strength": 1.0},
            {"intercept": 10**1000, "slope": 1.0, "strength": 1.0},
        ]
        for params in invalid:
            with self.subTest(params=params):
                self.assertFalse(_valid_calibration_parameters(params))
                report = {
                    "modelVersion": MODEL_VERSION,
                    "recentChronologicalHoldout": {
                        "competitionTypes": {"men": {"markets": {"over_1_5": {
                            "calibrationMethod": {
                                "selection": "CHRONOLOGICALLY_VALIDATED_PLATT",
                                **params,
                            }
                        }}}},
                    },
                }
                scaler, reason = _calibration_for_market(report, "over_1_5", "men")
                self.assertIsNone(scaler)
                self.assertEqual(reason, "IDENTITY_CALIBRATION_PARAMETERS_INVALID")

    def test_invalid_calibration_falls_back_to_raw_probability_without_activation(self):
        from scripts.probability_engine import _calibrate_probability

        for scaler in (
            {"intercept": 0.0, "slope": -1.0, "strength": 1.0},
            {"intercept": float("nan"), "slope": 1.0, "strength": 1.0},
            {"intercept": 0.0, "slope": 1.0, "strength": 2.0},
            {"intercept": 1e308, "slope": 1e308, "strength": 1.0},
        ):
            with self.subTest(scaler=scaler):
                probability, applied = _calibrate_probability(0.83, scaler)
                self.assertEqual(probability, 0.83)
                self.assertFalse(applied)

    def test_calibration_rejects_invalid_input_probability(self):
        from scripts.probability_engine import _calibrate_probability

        for probability in (float("nan"), float("inf"), -0.01, 1.01, True):
            with self.subTest(probability=probability):
                with self.assertRaises(ValueError):
                    _calibrate_probability(probability, None)

    def test_finished_match_validation(self):
        self.assertTrue(valid_result(self.history[0]))
        self.assertFalse(valid_result({"status":"NS","homeGoals":None,"awayGoals":None}))
        self.assertFalse(valid_result({"status":"FT","home":"A","away":"A","homeGoals":1,"awayGoals":0}))
        self.assertFalse(valid_result({"status":"FT","home":"A","away":"B","homeGoals":True,"awayGoals":0}))
        self.assertFalse(valid_result({"status":"FT","home":"A","away":"B","homeGoals":-1,"awayGoals":0}))

    def test_venue_samples_and_market_thresholds(self):
        result = estimate_fixture({"home":"Alpha","away":"Beta"}, self.history)
        self.assertEqual(result["status"], "ESTIMATED")
        self.assertLessEqual(result["sample"]["home_all"], 8)
        self.assertLessEqual(result["sample"]["away_all"], 8)
        self.assertLessEqual(result["sample"]["home_at_home"], 5)
        self.assertLessEqual(result["sample"]["away_away"], 5)
        self.assertEqual(result["markets"]["over_1_5"]["minimum"], 0.80)
        self.assertEqual(result["markets"]["over_2_5"]["minimum"], 0.75)
        self.assertEqual(result["markets"]["under_2_5"]["minimum"], 0.75)
        self.assertEqual(result["markets"]["under_3_5"]["minimum"], 0.75)
        self.assertEqual(result["markets"]["under_4_5"]["minimum"], 0.80)
        self.assertAlmostEqual(
            result["markets"]["over_2_5"]["probability"] + result["markets"]["under_2_5"]["probability"],
            1.0, places=4
        )
        self.assertEqual(result["markets"]["either_team_to_score"]["minimum"], 0.80)
        self.assertEqual(result["markets"]["home_team_to_score"]["minimum"], 0.80)
        self.assertEqual(result["markets"]["away_team_to_score"]["minimum"], 0.80)
        self.assertEqual(result["markets"]["btts"]["minimum"], 0.75)
        self.assertEqual(result["markets"]["straight_win"]["minimum"], 0.75)
        self.assertEqual(result["markets"]["btts_no"]["minimum"], 0.75)
        self.assertEqual(result["markets"]["home_win"]["minimum"], 0.75)
        self.assertEqual(result["markets"]["away_win"]["minimum"], 0.75)
        self.assertEqual(result["markets"]["draw"]["minimum"], 0.75)
        self.assertEqual(result["markets"]["double_chance"]["minimum"], 0.80)
        self.assertAlmostEqual(
            result["markets"]["btts"]["probability"] + result["markets"]["btts_no"]["probability"],
            1.0, places=4,
        )
        self.assertAlmostEqual(
            result["markets"]["home_win"]["rawProbability"]
            + result["markets"]["away_win"]["rawProbability"]
            + result["markets"]["draw"]["rawProbability"],
            1.0, places=4,
        )
        self.assertIn(
            result["markets"]["double_chance"]["selection"],
            {"HOME_OR_DRAW", "AWAY_OR_DRAW"},
        )
        self.assertGreaterEqual(
            result["markets"]["double_chance"]["rawProbability"],
            result["markets"]["straight_win"]["rawProbability"],
        )
        for market in result["markets"].values():
            self.assertFalse(market["modelValidated"])
            self.assertEqual(market["decision"], "NO BET")
        self.assertIn(result["markets"]["straight_win"]["selection"], {"HOME","AWAY"})
        outcome_probs = result["matchOutcomeProbabilities"]
        self.assertAlmostEqual(
            outcome_probs["homeWin"] + outcome_probs["draw"] + outcome_probs["awayWin"],
            1.0, places=4
        )
        straight = result["markets"]["straight_win"]
        self.assertEqual(straight["selectionProbability"], straight["probability"])
        self.assertEqual(
            straight["probability"],
            straight["homeWinProbability"] if straight["selection"] == "HOME"
            else straight["awayWinProbability"]
        )
        self.assertGreaterEqual(straight["drawProbability"], 0.0)
        self.assertGreater(result["expectedGoals"]["home"], 0)
        self.assertGreater(result["expectedGoals"]["away"], 0)
        self.assertIn("venue rates", result["teamScoringModel"]["method"])
        self.assertEqual(result["teamScoringModel"]["priorMatches"], 4)
        prior_model = result["marketPriorModel"]
        # BTTS is calculated from the joint scoreline distribution, not from
        # venue-adjusted Team-to-Score marginals.
        home_dist = poisson_probabilities(result["expectedGoals"]["home"])
        away_dist = poisson_probabilities(result["expectedGoals"]["away"])
        joint_btts = sum(
            home_dist[i] * away_dist[j]
            for i in range(1, len(home_dist))
            for j in range(1, len(away_dist))
        )
        self.assertAlmostEqual(prior_model["rawBttsProbability"], joint_btts, places=3)
        self.assertEqual(
            prior_model["bttsProbabilitySource"],
            "joint_independent_poisson_scoreline_distribution",
        )
        self.assertGreaterEqual(
            prior_model["adjustedBttsProbability"],
            min(prior_model["rawBttsProbability"], prior_model["leagueBttsRate"]),
        )
        self.assertLessEqual(
            prior_model["adjustedBttsProbability"],
            max(prior_model["rawBttsProbability"], prior_model["leagueBttsRate"]),
        )
        self.assertEqual(prior_model["formEvidenceMatches"], 8)
        self.assertEqual(prior_model["leaguePriorMatches"], 4)
        self.assertEqual(prior_model["outcomePriorMatches"], 8)
        self.assertTrue(result["eloModel"]["applied"])
        self.assertEqual(result["eloModel"]["blendWeight"], 0.35)
        legacy = estimate_fixture(
            {"home":"Alpha","away":"Beta"}, self.history,
            use_market_priors=False, use_elo=False,
        )
        self.assertFalse(legacy["eloModel"]["applied"])
        self.assertFalse(legacy["marketPriorModel"]["applied"])
        self.assertAlmostEqual(
            legacy["markets"]["btts"]["probability"],
            legacy["marketPriorModel"]["rawBttsProbability"],
            places=4,
        )
        self.assertAlmostEqual(
            prior_model["adjustedBttsProbability"],
            (prior_model["rawBttsProbability"] * 8 + prior_model["leagueBttsRate"] * 4) / 12,
            places=4,
        )

    def test_outcome_market_priors_can_be_abated_without_removing_goal_priors(self):
        fixture = {"home": "Alpha", "away": "Beta"}
        hybrid = estimate_fixture(
            fixture, self.history,
            use_market_priors=True,
            use_outcome_market_priors=False,
            use_elo=True,
        )
        no_priors = estimate_fixture(
            fixture, self.history,
            use_market_priors=False,
            use_outcome_market_priors=False,
            use_elo=True,
        )
        self.assertTrue(hybrid["marketPriorModel"]["applied"])
        self.assertFalse(hybrid["marketPriorModel"]["outcomePriorsApplied"])
        self.assertEqual(
            hybrid["markets"]["straight_win"]["probability"],
            no_priors["markets"]["straight_win"]["probability"],
        )
        self.assertNotEqual(
            hybrid["markets"]["btts"]["probability"],
            no_priors["markets"]["btts"]["probability"],
        )

    def test_elo_component_is_isolated_to_match_outcome_markets(self):
        fixture = {"home": "Alpha", "away": "Beta"}
        without_elo = estimate_fixture(
            fixture, self.history, use_market_priors=False, use_elo=False
        )
        with_elo = estimate_fixture(
            fixture, self.history, use_market_priors=False, use_elo=True
        )
        self.assertEqual(with_elo["eloModel"]["affectsMarkets"], ["straight_win", "home_win", "away_win", "draw", "double_chance"])
        for market in (
            "over_1_5", "over_2_5", "under_2_5", "under_3_5",
            "either_team_to_score", "home_team_to_score",
            "away_team_to_score", "btts",
        ):
            self.assertEqual(
                with_elo["markets"][market]["probability"],
                without_elo["markets"][market]["probability"],
                market,
            )
        self.assertNotEqual(
            with_elo["markets"]["straight_win"]["probability"],
            without_elo["markets"]["straight_win"]["probability"],
        )
        self.assertAlmostEqual(
            sum(with_elo["matchOutcomeProbabilities"][key]
                for key in ("homeWin", "draw", "awayWin")),
            1.0, places=5,
        )

    def test_shrinkage_reduces_extreme_small_sample_rates(self):
        self.assertAlmostEqual(_shrunk_average([4.0], 2.0, prior_matches=4), 2.4)
        self.assertEqual(_shrunk_average([], 1.7), 1.7)

    def test_expected_goals_use_league_relative_attack_and_defence(self):
        history = []
        for i in range(5):
            history.append({
                "status": "FT", "home": "Alpha", "away": f"HomeRival{i}",
                "homeId": 1, "awayId": 100 + i, "leagueId": 10,
                "homeGoals": 3, "awayGoals": 0,
            })
            history.append({
                "status": "FT", "home": f"AwayRival{i}", "away": "Beta",
                "homeId": 200 + i, "awayId": 2, "leagueId": 10,
                "homeGoals": 0, "awayGoals": 2,
            })
        result = estimate_fixture(
            {"home": "Alpha", "away": "Beta", "homeId": 1, "awayId": 2, "leagueId": 10},
            history,
        )
        self.assertEqual(result["status"], "ESTIMATED")
        self.assertEqual(result["teamScoringModel"]["leaguePriorSource"], "competition")
        self.assertAlmostEqual(result["expectedGoals"]["home"], 1.037, places=3)
        self.assertAlmostEqual(result["expectedGoals"]["away"], 0.691, places=3)

    def test_poisson_distribution_captures_tail_without_fixed_ten_goal_cutoff(self):
        probabilities = poisson_probabilities(5.0)
        self.assertGreater(len(probabilities), 11)
        self.assertAlmostEqual(sum(probabilities), 1.0, places=10)
        self.assertGreater(probabilities[11], 0.0)

    def test_poisson_distribution_handles_zero_and_rejects_invalid_lambda(self):
        self.assertEqual(poisson_probabilities(0.0), [1.0])
        with self.assertRaises(ValueError):
            poisson_probabilities(-0.1)
        with self.assertRaises(ValueError):
            poisson_probabilities(float("nan"))

    def test_team_scoring_probability_blends_poisson_with_venue_rate(self):
        high_scoring = [(2, 0, "home")] * 5
        low_scoring = [(0, 1, "home")] * 5
        high = _scoring_probability(0.5, high_scoring, 0.55)
        low = _scoring_probability(0.5, low_scoring, 0.55)
        self.assertGreater(high, 0.5)
        self.assertLess(low, 0.5)
        self.assertGreaterEqual(high, 0)
        self.assertLessEqual(high, 1)

    def test_insufficient_history_is_no_bet(self):
        result = estimate_fixture({"home":"New","away":"Team"}, self.history)
        self.assertEqual(result["status"], "INSUFFICIENT_DATA")
        self.assertEqual(result["markets"], {})

    def test_team_matches_selects_latest_results_even_when_feed_is_shuffled(self):
        rows = [
            {"status":"FT","home":"Alpha","away":"Rival","homeGoals":1,"awayGoals":0,"date":"2026-01-01"},
            {"status":"FT","home":"Alpha","away":"Rival","homeGoals":3,"awayGoals":0,"date":"2026-03-01"},
            {"status":"FT","home":"Alpha","away":"Rival","homeGoals":2,"awayGoals":0,"date":"2026-02-01"},
        ]
        selected = team_matches(rows, "Alpha")
        self.assertEqual([item[0] for item in selected], [1, 2, 3])
        self.assertEqual([item[0] for item in selected[-2:]], [2, 3])

    def test_missing_competition_type_fails_closed(self):
        result = _estimate_fixture({
            "home": "Alpha", "away": "Beta", "leagueId": 77,
            "date": "2026-02-01T12:00:00Z",
        }, self.history)
        self.assertEqual(result["status"], "COMPETITION_TYPE_UNKNOWN")
        self.assertEqual(result["markets"], {})

    def test_cross_type_history_cannot_contaminate_team_form_or_league_baseline(self):
        history = []
        for day in range(1, 7):
            history.append({
                "status": "FT", "home": "Alpha", "away": f"MenRival{day}",
                "homeGoals": 2, "awayGoals": 0, "leagueId": 77, "type": "men",
                "date": f"2026-01-{day:02d}T12:00:00Z",
            })
            history.append({
                "status": "FT", "home": f"MenOpponent{day}", "away": "Beta",
                "homeGoals": 1, "awayGoals": 1, "leagueId": 77, "type": "men",
                "date": f"2026-01-{day:02d}T14:00:00Z",
            })
            history.append({
                "status": "FT", "home": "Alpha", "away": f"WomenRival{day}",
                "homeGoals": 9, "awayGoals": 0, "leagueId": 77, "type": "women",
                "date": f"2026-01-{day:02d}T16:00:00Z",
            })
        result = _estimate_fixture({
            "home": "Alpha", "away": "Beta", "leagueId": 77, "type": "men",
            "date": "2026-02-01T12:00:00Z",
        }, history)
        self.assertEqual(result["status"], "ESTIMATED")
        self.assertEqual(result["sample"]["home_all"], 6)
        self.assertEqual(result["leagueBaseline"]["matches"], 12)

    def test_missing_target_league_history_does_not_fall_back_to_global_results(self):
        history = []
        for day in range(1, 7):
            history.append({
                "status": "FT", "home": "Alpha", "away": f"Rival{day}",
                "homeGoals": 2, "awayGoals": 0, "leagueId": 88, "type": "men",
                "date": f"2026-01-{day:02d}T12:00:00Z",
            })
            history.append({
                "status": "FT", "home": f"Opponent{day}", "away": "Beta",
                "homeGoals": 1, "awayGoals": 1, "leagueId": 88, "type": "men",
                "date": f"2026-01-{day:02d}T14:00:00Z",
            })
        result = _estimate_fixture({
            "home": "Alpha", "away": "Beta", "leagueId": 77, "type": "men",
            "date": "2026-02-01T12:00:00Z",
        }, history)
        self.assertEqual(result["status"], "INSUFFICIENT_COMPETITION_HISTORY")
        self.assertEqual(result["markets"], {})

    def test_non_finite_provider_timestamp_cannot_bypass_kickoff_cutoff(self):
        history = []
        for day in range(1, 6):
            history.append({
                "status": "FT", "home": "Alpha", "away": f"Rival{day}",
                "homeGoals": 2, "awayGoals": 0, "leagueId": 77, "type": "men",
                "date": f"2026-01-{day:02d}T12:00:00Z",
            })
            history.append({
                "status": "FT", "home": f"Opponent{day}", "away": "Beta",
                "homeGoals": 1, "awayGoals": 1, "leagueId": 77, "type": "men",
                "date": f"2026-01-{day:02d}T14:00:00Z",
            })
        history.append({
            "status": "FT", "home": "Alpha", "away": "FutureRival",
            "homeGoals": 99, "awayGoals": 0, "leagueId": 77, "type": "men",
            "date": "2026-02-02T12:00:00Z",
        })
        result = _estimate_fixture({
            "home": "Alpha", "away": "Beta", "leagueId": 77, "type": "men",
            "date": "2026-02-01T12:00:00Z",
            "timestamp": float("inf"),
        }, history)
        self.assertEqual(result["status"], "ESTIMATED")
        self.assertEqual(result["sample"]["home_all"], 5)
        self.assertEqual(result["sample"]["away_all"], 5)
        self.assertEqual(result["leagueBaseline"]["matches"], 10)


    def test_estimate_fixture_excludes_results_after_kickoff(self):
        history = []
        for day in range(1, 6):
            history.append({
                "status": "FT", "home": "Alpha", "away": f"Rival{day}",
                "homeGoals": 2, "awayGoals": 0,
                "date": f"2026-01-{day:02d}T12:00:00Z",
                "leagueId": 77,
            })
            history.append({
                "status": "FT", "home": f"Opponent{day}", "away": "Beta",
                "homeGoals": 1, "awayGoals": 1,
                "date": f"2026-01-{day:02d}T14:00:00Z",
                "leagueId": 77,
            })
        # This result is after the target fixture and must not affect its form
        # or competition baseline, even if it is present in the supplied feed.
        history.append({
            "status": "FT", "home": "Alpha", "away": "FutureRival",
            "homeGoals": 8, "awayGoals": 0,
            "date": "2026-02-02T12:00:00Z", "leagueId": 77,
        })

        # Undated records cannot be proven to predate kickoff and must not
        # contaminate either team form or the competition scoring baseline.
        history.extend([
            {
                "status": "FT", "home": "Alpha", "away": "UndatedRival",
                "homeGoals": 9, "awayGoals": 0, "leagueId": 77,
            },
            {
                "status": "FT", "home": "UndatedOpponent", "away": "Beta",
                "homeGoals": 0, "awayGoals": 9, "leagueId": 77,
            },
        ])

        result = estimate_fixture({
            "home": "Alpha", "away": "Beta", "leagueId": 77,
            "date": "2026-02-01T12:00:00Z",
        }, history)

        self.assertEqual(result["status"], "ESTIMATED")
        self.assertEqual(result["sample"]["home_all"], 5)
        self.assertEqual(result["sample"]["away_all"], 5)
        self.assertEqual(result["leagueBaseline"]["matches"], 10)

    def test_live_probabilities_apply_version_matched_calibration_before_thresholds(self):
        calibration_report = {
            "modelVersion": MODEL_VERSION,
            "recentChronologicalHoldout": {
                "competitionTypes": {"men": {"markets": {
                    "over_1_5": {"calibrationMethod": {
                        "intercept": -1.0, "slope": 0.5, "strength": 1.0,
                        "selection": "CHRONOLOGICALLY_VALIDATED_PLATT",
                    }},
                    "home_team_to_score": {"calibrationMethod": {
                        "intercept": -0.5, "slope": 0.8, "strength": 1.0,
                        "selection": "CHRONOLOGICALLY_VALIDATED_PLATT",
                    }},
                    "away_team_to_score": {"calibrationMethod": {
                        "intercept": 0.5, "slope": 1.1, "strength": 1.0,
                        "selection": "CHRONOLOGICALLY_VALIDATED_PLATT",
                    }},
                }}}
            },
        }
        result = estimate_fixture(
            {"home": "Alpha", "away": "Beta", "type": "men"}, self.history,
            calibration_report=calibration_report,
        )
        over = result["markets"]["over_1_5"]
        self.assertTrue(over["calibrationApplied"])
        self.assertLess(over["probability"], over["rawProbability"])
        self.assertEqual(over["thresholdMet"], over["probability"] >= over["minimum"])
        self.assertTrue(result["markets"]["home_team_to_score"]["calibrationApplied"])
        self.assertTrue(result["markets"]["away_team_to_score"]["calibrationApplied"])
        self.assertIn("home_team_to_score", result["calibration"]["appliedMarkets"])
        self.assertIn("away_team_to_score", result["calibration"]["appliedMarkets"])
        self.assertNotIn("team_to_score", result["calibration"]["appliedMarkets"])

    def test_stale_calibration_version_is_not_applied(self):
        report = {
            "modelVersion": "older-model-version",
            "recentChronologicalHoldout": {
                "markets": {
                    "over_1_5": {
                        "calibrationMethod": {
                            "intercept": -2.0, "slope": 0.5, "strength": 1.0,
                            "selection": "CHRONOLOGICALLY_VALIDATED_PLATT",
                        }
                    }
                }
            },
        }
        result = estimate_fixture(
            {"home": "Alpha", "away": "Beta"}, self.history,
            calibration_report=report,
        )
        entry = result["markets"]["over_1_5"]
        self.assertFalse(entry["calibrationApplied"])
        self.assertEqual(entry["probability"], entry["rawProbability"])
        self.assertEqual(entry["calibrationMethod"], "CALIBRATION_MODEL_VERSION_MISMATCH")

    def test_home_and_away_team_score_use_independent_approval_gates(self):
        with patch(
            "scripts.probability_engine.market_is_approved",
            side_effect=lambda market, *args, **kwargs: market == "away_team_to_score",
        ):
            calibration = {
                "modelVersion": MODEL_VERSION,
                "recentChronologicalHoldout": {
                    "competitionTypes": {"men": {"markets": {
                        "home_team_to_score": {"calibrationMethod": {
                            "intercept": 0.0, "slope": 1.0, "strength": 0.5,
                            "selection": "CHRONOLOGICALLY_VALIDATED_PLATT",
                        }},
                        "away_team_to_score": {"calibrationMethod": {
                            "intercept": 0.0, "slope": 1.0, "strength": 0.5,
                            "selection": "CHRONOLOGICALLY_VALIDATED_PLATT",
                        }},
                    }}}
                },
            }
            result = estimate_fixture(
                {"home": "Alpha", "away": "Beta", "type": "men"}, self.history,
                activation={}, approval_report={}, calibration_report=calibration,
            )
        self.assertFalse(result["markets"]["home_team_to_score"]["modelValidated"])
        self.assertTrue(result["markets"]["away_team_to_score"]["modelValidated"])

    def test_team_matches_does_not_count_wrong_venue(self):
        home_only = team_matches(self.history, "Alpha", "home")
        self.assertTrue(all(item[2] == "home" for item in home_only))


    def test_team_btts_form_candidate_uses_both_teams_recent_btts_rates(self):
        fixture = {"home": "Alpha", "away": "Beta"}
        baseline = estimate_fixture(fixture, self.history, use_market_priors=True, use_elo=False)
        candidate = estimate_fixture(
            fixture, self.history, use_market_priors=True, use_elo=False,
            use_btts_team_form=True,
        )
        self.assertTrue(candidate["marketPriorModel"]["teamBttsFormApplied"])
        self.assertEqual(
            candidate["marketPriorModel"]["bttsProbabilitySource"],
            "joint_independent_poisson_plus_team_form",
        )
        self.assertNotEqual(
            candidate["markets"]["btts"]["rawProbability"],
            baseline["markets"]["btts"]["rawProbability"],
        )
        self.assertGreaterEqual(candidate["markets"]["btts"]["probability"], 0.0)
        self.assertLessEqual(candidate["markets"]["btts"]["probability"], 1.0)

    def test_elo_expected_score_conversion_allocates_half_draw_to_each_side(self):
        with patch(
            "scripts.probability_engine.elo_ratings",
            return_value={"expectedHomeScore": 0.7, "homeRating": 1600,
                          "awayRating": 1500, "ratingDifference": 100,
                          "homeMatches": 10, "awayMatches": 10,
                          "competition": 1, "method": "test"},
        ):
            result = estimate_fixture(
                {"home": "Alpha", "away": "Beta"}, self.history,
                use_market_priors=False, use_elo=True,
            )
        outcome = result["matchOutcomeProbabilities"]
        # The Elo component is now a coherent win/draw/loss split.
        elo = result["eloModel"]
        self.assertAlmostEqual(
            elo["homeWinComponent"] + elo["awayWinComponent"]
            + outcome["draw"], 1.0, places=4,
        )
        self.assertAlmostEqual(
            elo["homeWinComponent"], 0.7 - 0.5 * outcome["draw"], places=3,
        )

    def test_extreme_elo_components_are_renormalized_to_one_x_two_distribution(self):
        with patch(
            "scripts.probability_engine.elo_ratings",
            return_value={"expectedHomeScore": 1.0, "homeRating": 2400,
                          "awayRating": 1000, "ratingDifference": 1400,
                          "homeMatches": 20, "awayMatches": 20,
                          "competition": 1, "method": "extreme-test"},
        ):
            result = estimate_fixture(
                {"home": "Alpha", "away": "Beta"}, self.history,
                use_market_priors=False, use_elo=True,
            )
        outcomes = result["matchOutcomeProbabilities"]
        self.assertAlmostEqual(
            outcomes["homeWin"] + outcomes["draw"] + outcomes["awayWin"],
            1.0, places=6,
        )
        self.assertAlmostEqual(outcomes["sum"], 1.0, places=6)
        self.assertGreaterEqual(outcomes["homeWin"], 0.0)
        self.assertGreaterEqual(outcomes["draw"], 0.0)
        self.assertGreaterEqual(outcomes["awayWin"], 0.0)

    def test_dixon_coles_correction_preserves_a_valid_joint_scoreline_distribution(self):
        from scripts.probability_engine import dixon_coles_joint_probabilities
        home = [0.30, 0.40, 0.30]
        away = [0.40, 0.40, 0.20]
        independent = dixon_coles_joint_probabilities(home, away, None)
        corrected = dixon_coles_joint_probabilities(home, away, -0.10)
        self.assertAlmostEqual(sum(sum(row) for row in independent), 1.0, places=12)
        self.assertAlmostEqual(sum(sum(row) for row in corrected), 1.0, places=12)
        self.assertTrue(all(value >= 0 for row in corrected for value in row))
        self.assertNotEqual(corrected, independent)

    def test_dixon_coles_rejects_invalid_probability_distributions(self):
        from scripts.probability_engine import dixon_coles_joint_probabilities

        invalid_distributions = [
            [0.2, 0.2],
            [0.5, -0.5, 1.0],
            [float("nan"), 0.0, 1.0],
            [True, 0.0],
        ]
        for invalid in invalid_distributions:
            with self.subTest(distribution=invalid):
                with self.assertRaises(ValueError):
                    dixon_coles_joint_probabilities(invalid, [0.5, 0.5], 0.0)

        with self.assertRaises(ValueError):
            dixon_coles_joint_probabilities([0.5, 0.5], [0.2, 0.2], 0.0)


    def test_dixon_coles_fit_uses_only_dated_prior_history_at_fixture_cutoff(self):
        history = []
        for i in range(120):
            history.append({
                "status": "FT", "leagueId": 7, "type": "men",
                "home": "Alpha" if i < 5 else f"Home{i}",
                "away": "Beta" if 5 <= i < 10 else f"Away{i}",
                "homeGoals": i % 3, "awayGoals": (i + 1) % 3,
                "date": f"2026-01-{(i % 28) + 1:02d}T12:00:00Z",
            })
        history.extend([
            {
                "status": "FT", "leagueId": 7, "type": "men", "home": "Alpha",
                "away": "Undated", "homeGoals": 9, "awayGoals": 0,
            },
            {
                "status": "FT", "leagueId": 7, "type": "men", "home": "Future",
                "away": "Beta", "homeGoals": 0, "awayGoals": 9,
                "date": "2026-03-01T12:00:00Z",
            },
        ])
        result = estimate_fixture({
            "home": "Alpha", "away": "Beta", "leagueId": 7, "type": "men",
            "date": "2026-02-01T12:00:00Z",
        }, history, use_dixon_coles=True, use_market_priors=False, use_elo=False)

        self.assertEqual(result["status"], "ESTIMATED")
        self.assertEqual(result["scorelineCorrelationModel"]["observations"], 120)
        self.assertEqual(
            result["scorelineCorrelationModel"]["method"],
            "same_league_same_type_prior_history_dixon_coles_mle_shrunk_to_zero",
        )


    def test_dixon_coles_uninformative_low_score_likelihood_keeps_neutral_rho(self):
        from scripts.probability_engine import estimate_dixon_coles_rho
        history = [
            {"status": "FT", "leagueId": 8, "type": "men", "home": f"H{i}", "away": f"A{i}",
             "homeGoals": 2, "awayGoals": 2}
            for i in range(100)
        ]
        result = estimate_dixon_coles_rho(history, 8, "men")
        self.assertEqual(result["status"], "AVAILABLE")
        self.assertEqual(result["rawRho"], 0.0)
        self.assertEqual(result["rho"], 0.0)

    def test_dixon_coles_fit_fails_closed_below_same_league_sample_minimum(self):
        from scripts.probability_engine import estimate_dixon_coles_rho
        history = [
            {"status": "FT", "leagueId": 7, "type": "men", "home": f"H{i}", "away": f"A{i}",
             "homeGoals": i % 3, "awayGoals": (i + 1) % 3}
            for i in range(99)
        ]
        result = estimate_dixon_coles_rho(history, 7, "men")
        self.assertIsNone(result["rho"])
        self.assertEqual(result["observations"], 99)
        self.assertEqual(result["status"], "INSUFFICIENT_LEAGUE_HISTORY")

    def test_unsafe_dixon_coles_fixture_fit_falls_back_without_breaking_estimation(self):
        from scripts.probability_engine import estimate_fixture, dixon_coles_joint_probabilities
        from unittest.mock import patch

        def reject_correction(home, away, rho):
            if rho is not None:
                raise ValueError("fixture-specific low-score factor is non-positive")
            return dixon_coles_joint_probabilities(home, away, None)

        with patch(
            "scripts.probability_engine.estimate_dixon_coles_rho",
            return_value={"rho": 0.10, "rawRho": 0.15, "observations": 200, "status": "AVAILABLE"},
        ), patch(
            "scripts.probability_engine.dixon_coles_joint_probabilities",
            side_effect=reject_correction,
        ):
            dated_history = [
                {**row, "leagueId": 7, "date": "2026-01-01T12:00:00Z", "type": "men"}
                for row in self.history
            ]
            result = estimate_fixture(
                {"home": "Alpha", "away": "Beta", "leagueId": 7, "type": "men",
                 "date": "2026-02-01T12:00:00Z"},
                dated_history,
                use_dixon_coles=True,
            )
        self.assertEqual(result["status"], "ESTIMATED")
        self.assertFalse(result["scorelineCorrelationModel"]["applied"])
        self.assertEqual(
            result["scorelineCorrelationModel"]["status"],
            "UNSAFE_FOR_FIXTURE_LAMBDAS",
        )
        self.assertAlmostEqual(result["matchOutcomeProbabilities"]["sum"], 1.0, places=6)

    def test_dixon_coles_fit_is_shrunk_and_estimation_keeps_market_probabilities_coherent(self):
        from scripts.probability_engine import estimate_dixon_coles_rho, estimate_fixture
        history = []
        scores = [(0, 0)] * 40 + [(1, 1)] * 40 + [(1, 0)] * 10 + [(0, 1)] * 10 + [(2, 1)] * 10 + [(1, 2)] * 10
        for index, (home_goals, away_goals) in enumerate(scores):
            history.append({
                "status": "FT", "leagueId": 7,
                "home": f"Club{index}", "away": f"Opponent{index}", "type": "men",
                "homeGoals": home_goals, "awayGoals": away_goals,
            })
        history.extend({**row, "leagueId": 7} for row in self.history)
        history = [
            {**row, "date": "2026-01-01T12:00:00Z", "type": "men"}
            for row in history
        ]
        fit = estimate_dixon_coles_rho(history, 7, "men")
        self.assertEqual(fit["status"], "AVAILABLE")
        self.assertEqual(fit["observations"], 144)
        self.assertLessEqual(abs(fit["rho"]), abs(fit["rawRho"]))
        result = estimate_fixture(
            {"home": "Alpha", "away": "Beta", "leagueId": 7, "type": "men",
             "date": "2026-02-01T12:00:00Z"},
            history, use_dixon_coles=True,
        )
        self.assertEqual(result["status"], "ESTIMATED")
        self.assertTrue(result["scorelineCorrelationModel"]["applied"])
        self.assertAlmostEqual(result["matchOutcomeProbabilities"]["sum"], 1.0, places=6)
        self.assertAlmostEqual(
            result["markets"]["over_2_5"]["rawProbability"]
            + result["markets"]["under_2_5"]["rawProbability"],
            1.0, places=6,
        )
        self.assertAlmostEqual(
            result["markets"]["btts"]["rawProbability"]
            + result["markets"]["btts_no"]["rawProbability"],
            1.0, places=6,
        )


    def test_dixon_coles_fit_uses_only_the_requested_league_history(self):
        from scripts.probability_engine import estimate_dixon_coles_rho

        target_league = [
            {
                "status": "FT", "leagueId": 7, "type": "men",
                "home": f"TargetHome{i}", "away": f"TargetAway{i}",
                "homeGoals": 0 if i % 2 == 0 else 2,
                "awayGoals": 0 if i % 3 == 0 else 1,
            }
            for i in range(120)
        ]
        other_type_same_league = [
            {
                "status": "FT", "leagueId": 7, "type": "women",
                "home": f"OtherTypeHome{i}", "away": f"OtherTypeAway{i}",
                "homeGoals": 5, "awayGoals": 0,
            }
            for i in range(500)
        ]
        unrelated_league = [
            {
                "status": "FT", "leagueId": 99, "type": "men",
                "home": f"OtherHome{i}", "away": f"OtherAway{i}",
                "homeGoals": 5, "awayGoals": 0,
            }
            for i in range(500)
        ]

        target_only = estimate_dixon_coles_rho(target_league, 7, "men")
        mixed_history = estimate_dixon_coles_rho(
            target_league + other_type_same_league + unrelated_league, 7, "men"
        )

        self.assertEqual(target_only["observations"], 120)
        self.assertEqual(mixed_history["observations"], 120)
        self.assertEqual(target_only["rho"], mixed_history["rho"])
        self.assertEqual(target_only["rawRho"], mixed_history["rawRho"])

    def test_dixon_coles_fit_rejects_missing_league_identity(self):
        from scripts.probability_engine import estimate_dixon_coles_rho

        result = estimate_dixon_coles_rho(self.history, None, "men")

        self.assertIsNone(result["rho"])
        self.assertEqual(result["observations"], 0)
        self.assertEqual(result["status"], "INSUFFICIENT_LEAGUE_HISTORY")



    def test_dixon_coles_fit_fails_closed_when_competition_type_is_missing(self):
        from scripts.probability_engine import estimate_dixon_coles_rho, estimate_fixture

        history = [
            {"status": "FT", "leagueId": 7, "type": "men",
             "home": f"H{i}", "away": f"A{i}",
             "homeGoals": i % 3, "awayGoals": (i + 1) % 3,
             "date": "2026-01-01T12:00:00Z"}
            for i in range(120)
        ]
        direct = estimate_dixon_coles_rho(history, 7)
        self.assertIsNone(direct["rho"])
        self.assertEqual(direct["status"], "COMPETITION_TYPE_UNKNOWN")

        dated_history = [
            {**row, "date": "2026-01-01T12:00:00Z", "type": "men"}
            for row in self.history
        ]
        result = estimate_fixture(
            {"home": "Alpha", "away": "Beta", "leagueId": 7,
             "date": "2026-02-01T12:00:00Z"},
            dated_history, use_dixon_coles=True, use_market_priors=False, use_elo=False,
        )
        self.assertEqual(result["status"], "COMPETITION_TYPE_UNKNOWN")
        self.assertEqual(result["markets"], {})
        self.assertFalse(result["scorelineCorrelationModel"]["applied"])
        self.assertEqual(
            result["scorelineCorrelationModel"]["status"],
            "COMPETITION_TYPE_UNKNOWN",
        )

    def test_dixon_coles_fit_fails_closed_when_fixture_kickoff_is_missing(self):
        from scripts.probability_engine import estimate_fixture
        from unittest.mock import patch

        with patch(
            "scripts.probability_engine.estimate_dixon_coles_rho"
        ) as fit_rho:
            result = _estimate_fixture(
                {"home": "Alpha", "away": "Beta", "leagueId": 7},
                self.history,
                use_dixon_coles=True,
            )

        fit_rho.assert_not_called()
        self.assertEqual(result["status"], "MISSING_FIXTURE_TIME")
        self.assertEqual(result["markets"], {})
        self.assertFalse(result["scorelineCorrelationModel"]["applied"])
        self.assertEqual(
            result["scorelineCorrelationModel"]["status"],
            "MISSING_FIXTURE_TIME",
        )



if __name__ == "__main__":
    unittest.main()
