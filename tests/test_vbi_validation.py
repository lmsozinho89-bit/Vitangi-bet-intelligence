import unittest
from datetime import datetime, timedelta, timezone

from backend.vbi_validation import (
    assign_exclusive_markets, chronological_holdout, eligible_rows,
    league_market_report, score_market,
)


def sample_rows(count=20):
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(count):
        kickoff = base + timedelta(days=i)
        rows.append({
            "fixture_id": str(i), "league": "Test League", "market": "over_1_5",
            "kickoff": kickoff.isoformat(),
            "predicted_at": (kickoff - timedelta(hours=2)).isoformat(),
            "history_end": (kickoff - timedelta(days=1)).isoformat(),
            "probability": 0.85, "outcome": 1 if i % 5 else 0,
        })
    return rows


class ValidationTests(unittest.TestCase):
    def test_rejects_future_information_and_bad_probability(self):
        rows = sample_rows(3)
        rows[0]["history_end"] = rows[0]["kickoff"]
        rows[1]["probability"] = 1.4
        self.assertEqual(len(eligible_rows(rows)), 1)

    def test_holdout_is_chronological_and_disjoint(self):
        split = chronological_holdout(sample_rows(20))
        self.assertEqual(split["status"], "READY")
        self.assertLess(split["train"][-1]["_kickoff"], split["test"][0]["_kickoff"])
        self.assertEqual(len(split["train"]) + len(split["test"]), 20)

    def test_metrics_and_threshold_count(self):
        report = score_market(sample_rows(20), "over_1_5")
        self.assertEqual(report["observations"], 20)
        self.assertEqual(report["qualified"], 20)
        self.assertIsNotNone(report["brier_score"])
        self.assertIsNotNone(report["hit_rate"])

    def test_league_reports_do_not_pool_competitions(self):
        rows = sample_rows(4)
        other = sample_rows(4)
        for row in other:
            row["league"] = "Other League"
        report = league_market_report(rows + other)
        self.assertIn("Test League::over_1_5", report)
        self.assertIn("Other League::over_1_5", report)

    def test_fixture_appears_in_only_one_market(self):
        predictions = [{
            "fixture_id": "abc", "home": "A", "away": "B",
            "markets": {
                "over_1_5": {"probability": 0.91},
                "btts": {"probability": 0.82},
                "straight_win": {"probability": 0.77},
            },
        }]
        result = assign_exclusive_markets(predictions)
        self.assertEqual(sum(map(len, result.values())), 1)
        self.assertEqual(len(result["over_1_5"]), 1)

    def test_duplicate_fixture_input_is_not_repeated(self):
        row = {"fixture_id": "same", "markets": {"over_1_5": {"probability": 0.9}}}
        result = assign_exclusive_markets([row, row])
        self.assertEqual(sum(map(len, result.values())), 1)


if __name__ == "__main__":
    unittest.main()
