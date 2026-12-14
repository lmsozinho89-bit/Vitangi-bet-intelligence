"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { allocateMarkets } = require("../scripts/market_allocation");

const config = [
  { key: "over_1_5", label: () => "Over 1.5" },
  { key: "team_score", label: () => "Team to score" },
  { key: "straight_win", label: p => p.home + " to win" },
  { key: "btts", label: () => "BTTS" },
];
const thresholds = { over_1_5: 0.80, team_score: 0.80, straight_win: 0.75, btts: 0.75 };

test("one fixture is assigned only to its strongest qualifying market", () => {
  const rows = allocateMarkets([{
    fixtureId: 101, home: "Alpha", away: "Beta", league: "League A",
    markets: {
      over_1_5: { probability: 0.86 },
      home_team_to_score: { probability: 0.84 },
      straight_win: { probability: 0.78 },
      btts: { probability: 0.77 },
    },
  }], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "over_1_5");
  assert.equal(rows[0].probability, 0.86);
});

test("team-to-score chooses the stronger side before market allocation", () => {
  const rows = allocateMarkets([{
    fixtureId: 102, home: "Alpha", away: "Beta",
    markets: {
      home_team_to_score: { probability: 0.81 },
      away_team_to_score: { probability: 0.89 },
    },
  }], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "team_score");
  assert.equal(rows[0].selection, "Beta to score");
  assert.equal(rows[0].probability, 0.89);
});

test("same team names at different competitions remain separate fixtures", () => {
  const rows = allocateMarkets([
    { date: "2026-12-14T12:00:00Z", leagueId: 1, home: "Alpha", away: "Beta", markets: { btts: { probability: 0.80 } } },
    { date: "2026-12-14T12:00:00Z", leagueId: 2, home: "Alpha", away: "Beta", markets: { btts: { probability: 0.82 } } },
  ], config, thresholds);
  assert.equal(rows.length, 2);
});

test("market-specific and model minimum thresholds are both enforced", () => {
  const rows = allocateMarkets([{
    fixtureId: 103, home: "Alpha", away: "Beta",
    markets: {
      over_1_5: { probability: 0.82, minimum: 0.85 },
      btts: { probability: 0.76, minimum: 0.70 },
    },
  }], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "btts");
});

test("null, non-finite and out-of-range probabilities are rejected", () => {
  const rows = allocateMarkets([{
    fixtureId: 104, home: "Alpha", away: "Beta",
    markets: {
      over_1_5: { probability: null },
      team_score: { probability: 1.2 },
      btts: { probability: "not-a-number" },
    },
  }], config, thresholds);
  assert.equal(rows.length, 0);
});

test("duplicate provider fixture IDs still receive only one market allocation", () => {
  const rows = allocateMarkets([
    { fixtureId: 105, home: "Alpha", away: "Beta", markets: { over_1_5: { probability: 0.83 } } },
    { fixture_id: 105, home: "Alpha", away: "Beta", markets: { btts: { probability: 0.88 } } },
  ], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].fixtureKey, "id:105");
  assert.equal(rows[0].item.key, "btts");
});

test("equal market probabilities use the documented stable market priority", () => {
  const rows = allocateMarkets([{
    fixtureId: 106, home: "Alpha", away: "Beta",
    markets: {
      over_1_5: { probability: 0.85 },
      btts: { probability: 0.85 },
    },
  }], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "over_1_5");
});
