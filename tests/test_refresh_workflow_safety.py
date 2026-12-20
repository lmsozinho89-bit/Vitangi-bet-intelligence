import unittest
from pathlib import Path


class RefreshWorkflowSafetyTests(unittest.TestCase):
    def test_rate_limit_flag_uses_a_real_line_ending(self):
        source = Path("scripts/refresh_fixtures.py").read_text(encoding="utf-8")
        self.assertIn(r'output.write("rate_limited=true\n")', source)
        self.assertNotIn(r'output.write("rate_limited=true\\n")', source)

    def test_history_lookback_targets_four_years_with_safe_two_year_fallback(self):
        source = Path("scripts/refresh_fixtures.py").read_text(encoding="utf-8")
        workflow = Path(".github/workflows/refresh-fixtures.yml").read_text(encoding="utf-8")
        self.assertIn("DEFAULT_HISTORY_LOOKBACK_DAYS = 1460", source)
        self.assertIn("FALLBACK_HISTORY_LOOKBACK_DAYS = 730", source)
        self.assertIn("fetch_history_with_fallback(", source)
        helper = Path("scripts/history_window.py").read_text(encoding="utf-8")
        self.assertIn("exc.code != 403", helper)
        self.assertIn("fetch_fixture_window,", source)
        self.assertIn('HISTORY_LOOKBACK_DAYS: "1460"', workflow)
        self.assertIn("timedelta(days=99)", source)
        self.assertIn('"requestedLookbackDays": HISTORY_LOOKBACK_DAYS', source)
        self.assertIn('"completedFixturesByLeague":', source)



    def test_enrichment_is_expanded_and_distributed_across_leagues(self):
        source = Path("scripts/refresh_fixtures.py").read_text(encoding="utf-8")
        self.assertIn('ENRICHMENT_FIXTURE_LIMIT = int(os.environ.get("ENRICHMENT_FIXTURE_LIMIT", "12"))', source)
        self.assertIn("def select_enrichment_fixtures(fixtures, limit=12):", source)
        self.assertIn("by_league.setdefault(league_key, []).append(fixture)", source)
        self.assertIn("for fixture in select_enrichment_fixtures(upcoming, ENRICHMENT_FIXTURE_LIMIT):", source)
        self.assertNotIn(')[:4]:', source)

    def test_refresh_pipeline_enforces_the_fixed_registered_league_allowlist(self):
        source = Path("scripts/refresh_fixtures.py").read_text(encoding="utf-8")
        scope = Path("scripts/league_scope.py").read_text(encoding="utf-8")
        self.assertIn("from scripts.league_scope import filter_registered_fixtures", source)
        self.assertIn("items = filter_registered_fixtures(items)", source)
        self.assertIn("REGISTERED_LEAGUE_IDS = frozenset({82, 271, 1659, 8, 501, 513})", scope)
        self.assertIn("items = filter_registered_fixtures(items)", source)

    def test_refresh_script_compiles_without_executing_provider_requests(self):
        source = Path("scripts/refresh_fixtures.py").read_text(encoding="utf-8")
        compile(source, "scripts/refresh_fixtures.py", "exec")

    def test_provider_status_is_written_for_rate_limit_error_and_success(self):
        source = Path("scripts/refresh_fixtures.py").read_text(encoding="utf-8")
        self.assertIn('write_refresh_status("RATE_LIMITED"', source)
        self.assertIn('write_refresh_status("ERROR"', source)
        self.assertIn('write_refresh_status("HEALTHY"', source)

    def test_dashboard_suppresses_predictions_without_a_healthy_refresh(self):
        dashboard = Path("index.html").read_text(encoding="utf-8")
        self.assertIn("refresh_status.json", dashboard)
        self.assertIn("refresh.status!=='HEALTHY'", dashboard)

    def test_refresh_workflow_fits_calibration_before_generating_predictions(self):
        workflow = Path(".github/workflows/refresh-fixtures.yml").read_text(encoding="utf-8")
        self.assertLess(
            workflow.index("Run chronological model backtest and fit calibration"),
            workflow.index("Generate experimental VBI estimates using current calibration"),
        )

    def test_backtest_report_regenerates_predictions_after_calibration(self):
        workflow = Path(".github/workflows/backtest-report.yml").read_text(encoding="utf-8")
        self.assertLess(
            workflow.index("Rebuild chronological reports from stored history"),
            workflow.index("Regenerate upcoming predictions using the current calibration"),
        )
        self.assertIn("data/predictions.json", workflow)

    def test_workflow_persists_provider_status_even_after_refresh_failure(self):
        workflow = Path(".github/workflows/refresh-fixtures.yml").read_text(encoding="utf-8")
        self.assertIn("if: always()", workflow)
        self.assertIn("git add data/refresh_status.json", workflow)

    def test_development_code_pushes_do_not_trigger_provider_requests(self):
        workflow = Path(".github/workflows/refresh-fixtures.yml").read_text(encoding="utf-8")
        push = workflow.split("  push:", 1)[1].split("  workflow_dispatch:", 1)[0]
        self.assertIn(".github/workflows/refresh-fixtures.yml", push)
        self.assertNotIn("scripts/**", push)
        self.assertNotIn("tests/**", push)
        self.assertIn('cron: "0 6 * * *"', workflow)


if __name__ == "__main__":
    unittest.main()
