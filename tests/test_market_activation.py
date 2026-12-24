import json
import unittest
from pathlib import Path
from scripts.market_activation import MODEL_VERSION, market_is_approved

def make_report(status="ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"):
    return {"schemaVersion": 2, "reportProvenance": {"sourceSha256": "a" * 64, "modelVersion": MODEL_VERSION}, "leagueAssessments": {"82::Bundesliga": {
        "leagueId": 82, "markets": {"over_1_5": {"status": status}}}}}

def make_activation(**overrides):
    item = {"market": "over_1_5", "leagueId": 82, "approved": True,
            "approvedBy": "repository-owner", "approvedAt": "2026-12-14T12:00:00Z",
            "modelVersion": MODEL_VERSION, "evidenceSha256": "a" * 64}
    item.update(overrides)
    return {"schemaVersion": 2, "modelVersion": MODEL_VERSION, "approvedMarkets": [item]}

class MarketActivationTests(unittest.TestCase):
    def test_committed_activation_config_matches_current_model_version_and_stays_closed(self):
        config = json.loads(Path("data/market_activation.json").read_text(encoding="utf-8"))
        self.assertEqual(config["modelVersion"], MODEL_VERSION)
        self.assertEqual(config["schemaVersion"], 2)
        self.assertEqual(config["approvedMarkets"], [])

    def test_team_to_score_activation_requires_at_least_one_side_evidence(self):
        report = make_report()
        league = report["leagueAssessments"]["82::Bundesliga"]
        league["markets"]["team_to_score"] = {"status": "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"}
        league["teamToScoreSideAssessments"] = {
            "status": "BOTH_SIDES_ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW",
            "sides": {
                "home_team_to_score": {"status": "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"},
                "away_team_to_score": {"status": "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"},
            },
        }
        activation = make_activation(market="team_to_score")
        self.assertTrue(market_is_approved("team_to_score", 82, activation, report))
        league["teamToScoreSideAssessments"]["sides"]["away_team_to_score"]["status"] = "NOT_READY"
        self.assertTrue(market_is_approved("team_to_score", 82, activation, report))
        league["teamToScoreSideAssessments"]["sides"]["home_team_to_score"]["status"] = "NOT_READY"
        self.assertFalse(market_is_approved("team_to_score", 82, activation, report))

    def test_away_team_to_score_can_be_reviewed_without_home_side_passing(self):
        report = make_report()
        league = report["leagueAssessments"]["82::Bundesliga"]
        league["teamToScoreSideAssessments"] = {
            "status": "NOT_READY",
            "sides": {
                "home_team_to_score": {"status": "NOT_READY"},
                "away_team_to_score": {"status": "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"},
            },
        }
        activation = make_activation(market="away_team_to_score")
        self.assertTrue(market_is_approved("away_team_to_score", 82, activation, report))
        self.assertFalse(market_is_approved("home_team_to_score", 82, activation, report))

    def test_side_specific_approval_does_not_borrow_other_side_evidence(self):
        report = make_report()
        league = report["leagueAssessments"]["82::Bundesliga"]
        league["teamToScoreSideAssessments"] = {
            "status": "NOT_READY",
            "sides": {
                "home_team_to_score": {"status": "ELIGIBLE_FOR_INDEPENDENT_HUMAN_REVIEW"},
                "away_team_to_score": {"status": "NOT_READY"},
            },
        }
        activation = make_activation(market="home_team_to_score")
        self.assertTrue(market_is_approved("home_team_to_score", 82, activation, report))
        activation["approvedMarkets"][0]["market"] = "away_team_to_score"
        self.assertFalse(market_is_approved("away_team_to_score", 82, activation, report))

    def test_old_approval_report_schema_fails_closed(self):
        report = make_report()
        report["schemaVersion"] = 1
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(), report))

    def test_requires_explicit_approval_and_current_league_evidence(self):
        self.assertTrue(market_is_approved("over_1_5", 82, make_activation(), make_report()))
    def test_unapproved_market_stays_disabled(self):
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(approved=False), make_report()))
    def test_missing_approval_stays_disabled(self):
        empty = {"schemaVersion": 2, "modelVersion": MODEL_VERSION, "approvedMarkets": []}
        self.assertFalse(market_is_approved("over_1_5", 82, empty, make_report()))
    def test_wrong_league_cannot_borrow_approval(self):
        self.assertFalse(market_is_approved("over_1_5", 8, make_activation(), make_report()))
    def test_weak_league_evidence_blocks_activation(self):
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(), make_report("NOT_READY")))
    def test_stale_model_version_blocks_activation(self):
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(modelVersion="old"), make_report()))
    def test_reviewer_and_timestamp_are_required(self):
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(approvedBy=" "), make_report()))
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(approvedAt="bad-date"), make_report()))
    def test_approval_is_bound_to_exact_backtest_evidence_hash(self):
        report = make_report()
        activation = make_activation()
        self.assertTrue(market_is_approved("over_1_5", 82, activation, report))
        changed_report = make_report()
        changed_report["reportProvenance"]["sourceSha256"] = "b" * 64
        self.assertFalse(market_is_approved("over_1_5", 82, activation, changed_report))
        activation["approvedMarkets"][0]["evidenceSha256"] = "invalid"
        self.assertFalse(market_is_approved("over_1_5", 82, activation, report))

    def test_stale_backtest_model_version_blocks_activation_even_with_current_approval(self):
        report = make_report()
        report["reportProvenance"]["modelVersion"] = "old-model-version"
        self.assertFalse(
            market_is_approved("over_1_5", 82, make_activation(), report)
        )

    def test_missing_or_malformed_evidence_provenance_fails_closed(self):
        report = make_report()
        report["reportProvenance"] = {}
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(), report))
        report["reportProvenance"] = {"sourceSha256": "z" * 64}
        self.assertFalse(market_is_approved("over_1_5", 82, make_activation(), report))

    def test_duplicate_approval_records_fail_closed(self):
        data = make_activation()
        data["approvedMarkets"].append(dict(data["approvedMarkets"][0]))
        self.assertFalse(market_is_approved("over_1_5", 82, data, make_report()))

if __name__ == "__main__":
    unittest.main()
