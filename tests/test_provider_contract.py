import json
import unittest
from pathlib import Path

from scripts.provider_contract import fixture_identity, validate_snapshot


def fixture(**overrides):
    row = {
        "id": 101,
        "date": "2027-01-03T15:00:00+02:00",
        "timestamp": 1798981200,
        "leagueId": 8,
        "league": "Premier League",
        "homeId": 19,
        "home": "Arsenal",
        "awayId": 18,
        "away": "Chelsea",
        "status": "NS",
    }
    row.update(overrides)
    return row


class ProviderNeutralContractTests(unittest.TestCase):
    def test_accepts_normalized_upcoming_fixture_without_provider_fields(self):
        report = validate_snapshot([fixture()])
        self.assertTrue(report["valid"])
        self.assertEqual(report["fixtureCount"], 1)
        self.assertEqual(report["nonFinishedFixtureCount"], 1)
        self.assertEqual(report["contractVersion"], "1.1.0")

    def test_accepts_finished_fixture_with_non_negative_integer_scores(self):
        report = validate_snapshot([
            fixture(status="FT", homeGoals=2, awayGoals=1)
        ])
        self.assertTrue(report["valid"])
        self.assertEqual(report["finishedFixtureCount"], 1)

    def test_accepts_provider_awarded_and_after_penalties_finished_statuses(self):
        for status in ("AWAR", "FTP"):
            with self.subTest(status=status):
                report = validate_snapshot([
                    fixture(status=status, homeGoals=2, awayGoals=1)
                ])
                self.assertTrue(report["valid"])
                self.assertEqual(report["finishedFixtureCount"], 1)

    def test_rejects_finished_fixture_without_full_time_scores(self):
        report = validate_snapshot([fixture(status="FT")])
        self.assertFalse(report["valid"])
        self.assertIn(
            "finished_fixture_missing_valid_full_time_score",
            {item["reason"] for item in report["errors"]},
        )

    def test_rejects_duplicate_provider_ids(self):
        report = validate_snapshot([
            fixture(),
            fixture(home="Liverpool", away="Everton", homeId=12, awayId=13),
        ])
        self.assertFalse(report["valid"])
        self.assertIn(
            "duplicate_fixture_id",
            {item["reason"] for item in report["errors"]},
        )

    def test_rejects_duplicate_match_identity_even_with_different_ids_and_date_formats(self):
        report = validate_snapshot([
            fixture(id=101, date="2027-01-03T15:00:00+02:00"),
            fixture(id=202, date="2027-01-03 13:00:00", home=" ARSENAL ", away="Chelsea"),
        ])
        self.assertFalse(report["valid"])
        self.assertIn(
            "duplicate_fixture_identity",
            {item["reason"] for item in report["errors"]},
        )

    def test_rejects_missing_normalized_team_ids_and_timestamp(self):
        row = fixture()
        del row["homeId"]
        del row["timestamp"]
        report = validate_snapshot([row])
        self.assertFalse(report["valid"])
        self.assertIn("homeId", report["errors"][0]["fields"])
        self.assertIn("timestamp", report["errors"][0]["fields"])

    def test_rejects_boolean_or_non_positive_timestamp(self):
        for timestamp in (True, 0, -1, "1798981200"):
            with self.subTest(timestamp=timestamp):
                report = validate_snapshot([fixture(timestamp=timestamp)])
                self.assertFalse(report["valid"])

    def test_rejects_identical_home_and_away_team_ids(self):
        report = validate_snapshot([fixture(awayId=19)])
        self.assertFalse(report["valid"])
        self.assertIn(
            "home_and_away_team_ids_must_differ",
            {item["reason"] for item in report["errors"]},
        )

    def test_rejects_missing_normalized_fields(self):
        row = fixture()
        del row["league"]
        report = validate_snapshot([row])
        self.assertFalse(report["valid"])
        self.assertIn("league", report["errors"][0]["fields"])

    def test_rejects_invalid_snapshot_container(self):
        with self.assertRaises(ValueError):
            validate_snapshot({"id": 101})

    def test_saved_offline_fixture_snapshot_passes_the_provider_contract(self):
        payload = json.loads(Path('data/fixtures.json').read_text(encoding='utf-8'))
        report = validate_snapshot(payload['fixtures'])
        self.assertTrue(report['valid'], report['errors'])
        self.assertEqual(report['fixtureCount'], len(payload['fixtures']))

    def test_identity_is_provider_independent_and_uses_absolute_kickoff(self):
        identity = fixture_identity(fixture(home=" Arsenal ", away="CHELSEA"))
        self.assertEqual(
            identity,
            ("1798981200", "arsenal", "chelsea"),
        )


if __name__ == "__main__":
    unittest.main()
