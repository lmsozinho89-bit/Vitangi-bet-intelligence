import unittest
from pathlib import Path


class RefreshWorkflowSafetyTests(unittest.TestCase):
    def test_rate_limit_flag_uses_a_real_line_ending(self):
        source = Path("scripts/refresh_fixtures.py").read_text(encoding="utf-8")
        self.assertIn(r'output.write("rate_limited=true\n")', source)
        self.assertNotIn(r'output.write("rate_limited=true\\n")', source)

    def test_history_lookback_covers_a_full_year(self):
        source = Path("scripts/refresh_fixtures.py").read_text(encoding="utf-8")
        self.assertIn("HISTORY_LOOKBACK_DAYS = 365", source)
        self.assertIn("range_start + timedelta(days=99)", source)

    def test_development_code_pushes_do_not_trigger_provider_requests(self):
        workflow = Path(".github/workflows/refresh-fixtures.yml").read_text(encoding="utf-8")
        push = workflow.split("  push:", 1)[1].split("  workflow_dispatch:", 1)[0]
        self.assertIn(".github/workflows/refresh-fixtures.yml", push)
        self.assertNotIn("scripts/**", push)
        self.assertNotIn("tests/**", push)
        self.assertIn('cron: "17 3 * * *"', workflow)


if __name__ == "__main__":
    unittest.main()
