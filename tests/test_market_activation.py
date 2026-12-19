import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from scripts.market_activation import MODEL_VERSION, load_json, market_is_approved


def current_backtest():
    return json.loads(Path("data/backtest.json").read_text(encoding="utf-8"))


def fingerprint(data):
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_report(status="ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW", schema_version=2):
    source = current_backtest()
    return {
        "schemaVersion": schema_version,
        "reportProvenance": {
            "generator": "scripts/model_approval.py",
            "sourceArtifact": "data/backtest.json",
            "modelVersion": MODEL_VERSION,
            "sourceSha256": fingerprint(source),
            "method": source["method"],
            "holdoutCutoff": source["recentChronologicalHoldout"]["cutoff"],
            "historyFixtures": source["historyFixtures"],
        },
        "leagueAssessments": {"82::Bundesliga": {
            "leagueId": 82, "markets": {"over_1_5": {"status": status}}}},
    }


def make_activation(**overrides):
    item = {"market": "over_1_5", "leagueId": 82, "approved": True,
            "approvedBy": "repository-owner", "approvedAt": "2026-12-14T12:00:00Z",
            "modelVersion": MODEL_VERSION}
    item.update(overrides)
    return {"schemaVersion": 1, "modelVersion": MODEL_VERSION, "approvedMarkets": [item]}


class MarketActivationTests(unittest.TestCase):
    def test_committed_activation_config_matches_current_model_version_and_stays_closed(self):
        config = json.loads(Path("data/market_activation.json").read_text(encoding="utf-8"))
        self.assertEqual(config["modelVersion"], MODEL_VERSION)
        self.assertEqual(config["approvedMarkets"], [])

    def test_invalid_utf8_activation_artifact_loads_as_closed_empty_state(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "activation.json"
            path.write_bytes(bytes([255, 254]))
            self.assertEqual(load_json(path), {})

    def test_current_report_schema_and_provenance_are_accepted(self):
        self.assertTrue(market_is_approved("over_1_5", 82, make_activation(), make_report()))

    def test_report_hash_must_match_current_backtest_artifact(self):
        report = make_report()
        report["reportProvenance"]["sourceSha256"] = "a" * 64
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(), report))

    def test_missing_or_unreadable_backtest_artifact_fails_closed(self):
        report = make_report()
        self.assertFalse(market_is_approved(
            "over_1_5", 82, make_activation(), report, backtest_path="missing-backtest.json"
        ))

    def test_report_rejects_different_current_artifact(self):
        report = make_report()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "backtest.json"
            altered = current_backtest()
            altered["historyFixtures"] += 1
            path.write_text(json.dumps(altered), encoding="utf-8")
            self.assertFalse(market_is_approved(
                "over_1_5", 82, make_activation(), report, backtest_path=str(path)
            ))

    def test_invalid_utf8_backtest_fails_closed(self):
        report = make_report()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "backtest.json"
            path.write_bytes(bytes([255, 254]))
            self.assertFalse(market_is_approved(
                "over_1_5", 82, make_activation(), report, backtest_path=str(path)
            ))

    def test_report_rejects_wrong_source_identity(self):
        report = make_report()
        report["reportProvenance"]["sourceArtifact"] = "another-file.json"
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(), report))

    def test_report_source_metadata_must_match_backtest(self):
        report = make_report()
        report["reportProvenance"]["historyFixtures"] += 1
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(), report))
        report = make_report()
        report["reportProvenance"]["holdoutCutoff"] = "1900-01-01"
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(), report))

    def test_legacy_report_schema_fails_closed(self):
        self.assertFalse(market_is_approved(
            "over_1_5", 82, make_activation(), make_report(schema_version=1)
        ))

    def test_missing_or_stale_report_provenance_fails_closed(self):
        report = make_report()
        del report["reportProvenance"]["sourceSha256"]
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(), report))
        report = make_report()
        report["reportProvenance"]["modelVersion"] = "old-model"
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(), report))
        report = make_report()
        report["reportProvenance"]["holdoutCutoff"] = None
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(), report))

    def test_aggregate_team_to_score_requires_both_sides(self):
        report = make_report()
        league = report["leagueAssessments"]["82::Bundesliga"]
        league["markets"]["team_to_score"] = {"status": "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"}
        league["teamToScoreSideAssessments"] = {"allSidesEligible": True, "sides": {
            "home_team_to_score": {"status": "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"},
            "away_team_to_score": {"status": "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"},
        }}
        activation = make_activation(market="team_to_score")
        self.assertTrue(market_is_approved("team_to_score", 82, activation, report))
        # Even a contradictory aggregate summary must not override a failed side.
        league["teamToScoreSideAssessments"]["sides"]["away_team_to_score"]["status"] = "NOT_READY"
        self.assertFalse(market_is_approved("team_to_score", 82, activation, report))
        league["markets"]["team_to_score"]["status"] = "NOT_READY"
        league["teamToScoreSideAssessments"]["allSidesEligible"] = False
        self.assertFalse(market_is_approved("team_to_score", 82, activation, report))

    def test_home_and_away_side_approvals_are_independent(self):
        report = make_report()
        league = report["leagueAssessments"]["82::Bundesliga"]
        league["teamToScoreSideAssessments"] = {"sides": {
            "home_team_to_score": {"status": "NOT_READY"},
            "away_team_to_score": {"status": "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"},
        }}
        activation = make_activation(market="away_team_to_score")
        self.assertTrue(market_is_approved("away_team_to_score", 82, activation, report))
        activation["approvedMarkets"][0]["market"] = "home_team_to_score"
        self.assertFalse(market_is_approved("home_team_to_score", 82, activation, report))

    def test_unknown_market_fails_closed(self):
        self.assertFalse(market_is_approved("invented_market", 82, make_activation(market="invented_market"), make_report()))

    def test_unapproved_market_stays_disabled(self):
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(approved=False), make_report()))

    def test_missing_approval_stays_disabled(self):
        empty = {"schemaVersion": 1, "modelVersion": MODEL_VERSION, "approvedMarkets": []}
        self.assertFalse(market_is_approved("over_1_5", 82, empty, make_report()))

    def test_wrong_league_cannot_borrow_approval(self):
        self.assertFalse(market_is_approved("over_1_5", 8, make_activation(), make_report()))

    def test_weak_league_evidence_blocks_activation(self):
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(), make_report("NOT_READY")))

    def test_stale_activation_model_version_blocks_activation(self):
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(modelVersion="old"), make_report()))

    def test_reviewer_and_timestamp_are_required(self):
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(approvedBy=" "), make_report()))
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(approvedAt="bad-date"), make_report()))

    def test_duplicate_approval_records_fail_closed(self):
        data = make_activation()
        data["approvedMarkets"].append(dict(data["approvedMarkets"][0]))
        self.assertFalse(market_is_approved("over_1_5", 82, data, make_report()))


if __name__ == "__main__":
    unittest.main()
