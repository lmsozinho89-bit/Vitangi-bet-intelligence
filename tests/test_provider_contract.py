import unittest

from scripts.provider_contract import fixture_identity, validate_snapshot


def fixture(**overrides):
    row = {
        "id": 101,
        "date": "2027-01-03T15:00:00+02:00",
        "timestamp": 1798981200,
        "leagueId": 8,
        "league": "Premier League",
        "home": "Arsenal",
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

    def test_accepts_finished_fixture_with_non_negative_integer_scores(self):
        report = validate_snapshot([
            fixture(status="FT", homeGoals=2, awayGoals=1)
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
        report = validate_snapshot([fixture(), fixture(home="Liverpool", away="Everton")])
        self.assertFalse(report["valid"])
        self.assertIn(
            "duplicate_fixture_id",
            {item["reason"] for item in report["errors"]},
        )

    def test_rejects_duplicate_match_identity_even_with_different_ids(self):
        report = validate_snapshot([
            fixture(id=101),
            fixture(id=202, home=" ARSENAL ", away="Chelsea"),
        ])
        self.assertFalse(report["valid"])
        self.assertIn(
            "duplicate_fixture_identity",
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

    def test_identity_is_provider_independent_and_case_normalized(self):
        identity = fixture_identity(fixture(home=" Arsenal ", away="CHELSEA"))
        self.assertEqual(
            identity,
            ("2027-01-03T15:00", "arsenal", "chelsea"),
        )


if __name__ == "__main__":
    unittest.main()
