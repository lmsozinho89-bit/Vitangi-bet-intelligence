import json
import unittest
from pathlib import Path


class RefreshWorkflowSafetyTests(unittest.TestCase):
    def test_rate_limit_flag_uses_a_real_line_ending(self):
        source = Path("scripts/refresh_fixtures.py").read_text(encoding="utf-8")
        self.assertIn(r'output.write("rate_limited=true\n")', source)
        self.assertNotIn(r'output.write("rate_limited=true\\n")', source)

    def test_history_lookback_targets_three_years_with_safe_two_year_fallback(self):
        source = Path("scripts/refresh_fixtures.py").read_text(encoding="utf-8")
        workflow = Path(".github/workflows/refresh-fixtures.yml").read_text(encoding="utf-8")
        self.assertIn("DEFAULT_HISTORY_LOOKBACK_DAYS = 1095", source)
        self.assertIn("FALLBACK_HISTORY_LOOKBACK_DAYS = 730", source)
        helper = Path("scripts/history_window.py").read_text(encoding="utf-8")
        self.assertIn("from history_window import fetch_history_window", source)
        self.assertIn("exc.code != 403", helper)
        self.assertIn("fetch_history_window(", source)
        self.assertIn('HISTORY_LOOKBACK_DAYS: "1095"', workflow)
        self.assertIn("timedelta(days=99)", source)



    def test_enrichment_is_expanded_and_distributed_across_leagues(self):
        source = Path("scripts/refresh_fixtures.py").read_text(encoding="utf-8")
        self.assertIn('ENRICHMENT_FIXTURE_LIMIT = int(os.environ.get("ENRICHMENT_FIXTURE_LIMIT", "12"))', source)
        self.assertIn("def select_enrichment_fixtures(fixtures, limit=12):", source)
        self.assertIn("by_league.setdefault(league_key, []).append(fixture)", source)
        self.assertIn("for fixture in select_enrichment_fixtures(upcoming, ENRICHMENT_FIXTURE_LIMIT):", source)
        self.assertNotIn(')[:4]:', source)

    def test_refresh_script_compiles_without_executing_provider_requests(self):
        source = Path("scripts/refresh_fixtures.py").read_text(encoding="utf-8")
        compile(source, "scripts/refresh_fixtures.py", "exec")

    def test_optional_enrichment_404_stops_only_remaining_calls_for_that_fixture(self):
        source = Path("scripts/refresh_fixtures.py").read_text(encoding="utf-8")
        self.assertIn('elif exc.code == 404:', source)
        self.assertIn('"fixtureLookupStatus"] = "NOT_FOUND"', source)
        self.assertIn('"fixtureLookupHttpStatus"] = 404', source)
        self.assertIn('"skippedGroupsAfterNotFound"]', source)
        self.assertIn("stop_optional_calls = True", source)
        # 404 is fixture-specific; unlike 403, it must not disable the
        # enrichment group globally for other fixtures.
        handler = source[source.index('elif exc.code == 404:'):source.index('# A rate limit or authentication error')]
        self.assertNotIn("denied_enrichment_groups.add(group)", handler)

    def test_provider_status_is_written_for_rate_limit_error_and_success(self):
        source = Path("scripts/refresh_fixtures.py").read_text(encoding="utf-8")
        self.assertIn('write_refresh_status("RATE_LIMITED"', source)
        self.assertIn('write_refresh_status("ERROR"', source)
        self.assertRegex(source, r'write_refresh_status\(\s*"HEALTHY"')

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

    def test_missing_sportmonks_secret_writes_error_status_before_failing(self):
        workflow = Path(".github/workflows/refresh-fixtures.yml").read_text(encoding="utf-8")
        guard = workflow.index("Verify Sportmonks secret is available")
        persist = workflow.index('"status": "ERROR"', guard)
        failure = workflow.index("exit 2", persist)
        always = workflow.index("Persist provider status even when refresh is blocked")
        self.assertLess(guard, persist)
        self.assertLess(persist, failure)
        self.assertLess(failure, always)
        self.assertIn("lastSuccessfulRefresh", workflow[persist:failure])
        self.assertIn("Missing SPORTMONKS_API_TOKEN", workflow[persist:failure])

    def test_workflow_persists_provider_status_even_after_refresh_failure(self):
        workflow = Path(".github/workflows/refresh-fixtures.yml").read_text(encoding="utf-8")
        self.assertIn("if: always()", workflow)
        self.assertIn("git add data/refresh_status.json", workflow)

    def test_provider_refresh_is_only_scheduled_or_manually_dispatched(self):
        workflow = Path(".github/workflows/refresh-fixtures.yml").read_text(encoding="utf-8")
        triggers = workflow.split("jobs:", 1)[0]
        self.assertNotIn("\\n  push:", triggers)
        self.assertIn("workflow_dispatch:", triggers)
        self.assertIn('cron: "0 5 * * *"', triggers)
        self.assertIn("code pushes must not consume quota", triggers)

    def test_refresh_enforces_the_fixed_six_league_production_scope(self):
        source = Path("scripts/refresh_fixtures.py").read_text(encoding="utf-8")
        self.assertIn("from production_leagues import PRODUCTION_LEAGUE_IDS, audit_production_scope, is_production_league", source)
        self.assertIn("if not is_production_league(league.get(\"id\")):", source)
        self.assertIn("scope_audit = audit_production_scope(", source)
        self.assertIn('"productionScopeCoverageStatus": scope_audit["productionScopeCoverageStatus"]', source)


    def test_sportmonks_refresh_requests_country_and_season_metadata(self):
        source = Path("scripts/refresh_fixtures.py").read_text(encoding="utf-8")
        self.assertIn('"include":"participants;league.country;season;state;scores"', source)
        self.assertIn('{"include":"country", "per_page":50, "page":page}', source)
        self.assertIn('"country":(league.get("country") or {}).get("name")', source)
        self.assertIn("excluded(league_name, season_name)", source)
        self.assertIn("competition_type(league_name, season_name)", source)

    def test_refresh_rejects_empty_or_severely_thinned_history_before_writing(self):
        source = Path("scripts/refresh_fixtures.py").read_text(encoding="utf-8")
        guard = source.index("previous_history_count = stored_count")
        first_data_write = source.index('Path("data/history.json").write_text')
        self.assertLess(guard, first_data_write)
        self.assertIn("if not items or not history:", source)
        self.assertIn("len(history) < max(25, int(previous_history_count * 0.10))", source)
        self.assertIn("existing snapshots preserved", source)

    def test_saved_provider_audit_distinguishes_current_plan_from_expansion(self):
        status = json.loads(Path("data/refresh_status.json").read_text(encoding="utf-8"))
        coverage = json.loads(Path("data/league_coverage.json").read_text(encoding="utf-8"))
        if status.get("status") == "HEALTHY" and coverage.get("availabilityAuditStatus") == "available":
            self.assertIs(status.get("subscriptionCoverageComplete"), True)
            self.assertEqual(status.get("subscriptionCoverageStatus"), "AVAILABLE")
            self.assertIs(coverage.get("subscriptionCoverageComplete"), True)
            self.assertEqual(coverage.get("subscriptionCoverageStatus"), "AVAILABLE")
            self.assertEqual(coverage.get("expansionTargetMinimum"), 15)
            self.assertEqual(
                coverage.get("expansionGap"),
                max(0, 15 - coverage.get("availableLeagueCount", 0)),
            )

    def test_provider_health_exposes_subscription_coverage_separately(self):
        source = Path("scripts/refresh_fixtures.py").read_text(encoding="utf-8")
        self.assertIn('"coverageStatus": coverage_status', source)
        self.assertIn('"availableLeagueCount"', source)
        self.assertIn('"expansionGap"', source)
        self.assertIn('"subscriptionCoverageStatus"', source)
        self.assertNotIn('"coverageTargetMinimum"', source)
        self.assertNotIn('"coverageGap"', source)
        self.assertIn('coverage_status = "AVAILABLE" if league_audit_error is None else "UNVERIFIED"', source)
        self.assertIn('"subscriptionCoverageComplete": league_audit_error is None', source)
        self.assertIn('"expansionTargetMinimum": 15', source)
        self.assertNotIn('len(available_leagues) >= 15', source)
        self.assertIn("if not enabled:", source)
        self.assertIn("subscription coverage cannot be verified", source)


if __name__ == "__main__":
    unittest.main()
