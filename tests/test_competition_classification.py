import unittest

from scripts.competition_classification import competition_type, excluded


class CompetitionClassificationTests(unittest.TestCase):
    def test_excludes_u18_and_u19_when_age_is_in_season_label(self):
        self.assertTrue(excluded("Premier League", "U19 2026/27"))
        self.assertTrue(excluded("Regional Cup", "Under 18"))

    def test_keeps_u21_competitions(self):
        self.assertFalse(excluded("Premier League", "U21"))
        self.assertEqual(competition_type("Premier League", "U21"), "u21")

    def test_detects_women_competitions_from_season_metadata(self):
        self.assertEqual(competition_type("National League", "Women 2026"), "women")
        self.assertEqual(competition_type("Division 1", "Frauen"), "women")

    def test_detects_amateur_competitions(self):
        self.assertEqual(competition_type("Regional Amateur League"), "amateur")

    def test_preserves_senior_men_default(self):
        self.assertEqual(competition_type("Premier League", "2026/27"), "men")


if __name__ == "__main__":
    unittest.main()
