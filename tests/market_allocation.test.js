"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { allocateMarkets, MAX_MARKETS_PER_FIXTURE, MAX_DAILY_FIXTURES, getFixtureKey } = require("../scripts/market_allocation.js");

const config = [
  { key: "over_1_5", label: () => "Over 1.5" },
  { key: "team_score", label: () => "Team to score" },
  { key: "straight_win", label: p => p.selection + " to win" },
  { key: "btts", label: () => "BTTS" },
];
const thresholds = { over_1_5: 0.80, team_score: 0.80, straight_win: 0.75, btts: 0.75 };
const market = (probability, minimum) => ({ probability, minimum, decision: "QUALIFIED", modelValidated: true });
const fixture = (id, markets) => ({
  fixtureId: id, home: "Alpha", away: "Beta", league: "Test League",
  date: "2026-12-14T12:00:00Z", markets,
});

test("limit is exactly one strongest market per fixture", () => {
  assert.equal(MAX_MARKETS_PER_FIXTURE, 1);
});

test("daily dashboard cap is exactly five unique fixtures across all markets", () => {
  assert.equal(MAX_DAILY_FIXTURES, 5);
});

test("selects only the highest-probability qualifying option across all four markets", () => {
  const rows = allocateMarkets([fixture(1, {
    over_1_5: market(0.88, 0.80),
    home_team_to_score: market(0.86, 0.70),
    away_team_to_score: market(0.82, 0.70),
    straight_win: { ...market(0.79, 0.70), selection: "HOME" },
    btts: market(0.77, 0.70),
  })], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "over_1_5");
  assert.equal(rows[0].probability, 0.88);
});

test("uses the highest-probability side for Team to Score", () => {
  const rows = allocateMarkets([fixture(4, {
    home_team_to_score: market(0.83, 0.70),
    away_team_to_score: market(0.87, 0.70),
  })], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "team_score");
  assert.equal(rows[0].selection, "Beta to score at least one goal");
  assert.equal(rows[0].probability, 0.87);
});

test("excludes an unvalidated high-probability side and keeps a validated qualified side", () => {
  const rows = allocateMarkets([fixture(10, {
    home_team_to_score: { ...market(0.88, 0.70), decision: "NO BET", modelValidated: false },
    away_team_to_score: { ...market(0.80, 0.70), decision: "QUALIFIED", modelValidated: true },
  })], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].selection, "Beta to score at least one goal");
  assert.equal(rows[0].probability, 0.80);
  assert.equal(rows[0].modelValidated, true);
});

test("excludes every threshold-crossing experimental market from the dashboard", () => {
  const rows = allocateMarkets([fixture(11, {
    over_1_5: { ...market(0.99, 0.80), modelValidated: false, decision: "NO BET" },
    btts: { ...market(0.99, 0.75), modelValidated: false, decision: "NO BET" },
    straight_win: { ...market(0.99, 0.75), modelValidated: false, decision: "NO BET", selection: "HOME" },
    home_team_to_score: { ...market(0.99, 0.80), modelValidated: false, decision: "NO BET" },
    away_team_to_score: { ...market(0.98, 0.80), modelValidated: false, decision: "NO BET" },
  })], config, thresholds);
  assert.deepEqual(rows, []);
});

test("returns NO selection when neither Team to Score side is independently approved", () => {
  const rows = allocateMarkets([fixture(12, {
    home_team_to_score: { ...market(0.91, 0.80), modelValidated: false, decision: "NO BET" },
    away_team_to_score: { ...market(0.89, 0.80), modelValidated: false, decision: "NO BET" },
  })], config, thresholds);
  assert.deepEqual(rows, []);
});

test("returns one strongest option when duplicate rows exist for the same fixture", () => {
  const rows = allocateMarkets([
    fixture(7, { over_1_5: market(0.84, 0.80) }),
    fixture(7, { btts: market(0.79, 0.70), straight_win: { ...market(0.77, 0.70), selection: "HOME" } }),
  ], config, thresholds);
  assert.equal(rows.length, 1);
  assert.match(rows[0].fixtureKey, /^match:/);
  assert.equal(rows[0].item.key, "over_1_5");
  assert.equal(rows[0].probability, 0.84);
});

test("keeps each fixture's one-market allocation independent", () => {
  const rows = allocateMarkets([
    fixture(5, { over_1_5: market(0.91, 0.80), btts: market(0.80, 0.70) }),
    { ...fixture(6, { straight_win: { ...market(0.78, 0.70), selection: "AWAY" } }), home: "Gamma" },
  ], config, thresholds);
  assert.equal(rows.length, 2);
  assert.equal(rows.filter(x => x.home === "Alpha" && x.away === "Beta").length, 1);
  assert.equal(rows.filter(x => x.home === "Gamma" && x.away === "Beta").length, 1);
});

test("does not select a market below its own threshold", () => {
  const rows = allocateMarkets([fixture(8, {
    over_1_5: market(0.84, 0.80),
    btts: market(0.699, 0.70),
    straight_win: { ...market(0.69, 0.70), selection: "HOME" },
  })], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "over_1_5");
});

test("returns no selection when none of the four markets reaches its threshold", () => {
  const rows = allocateMarkets([fixture(3, {
    over_1_5: market(0.79, 0.80),
    btts: market(0.69, 0.70),
    straight_win: { ...market(0.69, 0.70), selection: "HOME" },
  })], config, thresholds);
  assert.equal(rows.length, 0);
});

test("collapses duplicate records even when provider IDs differ or are missing", () => {
  const first = fixture(101, { over_1_5: market(0.84, 0.80) });
  const second = fixture(202, { btts: market(0.79, 0.70) });
  const third = fixture(null, { straight_win: { ...market(0.76, 0.70), selection: "HOME" } });
  delete third.fixtureId;
  const rows = allocateMarkets([first, second, third], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "over_1_5");
  assert.equal(rows[0].probability, 0.84);
});

test("does not merge different kick-off times or reversed home-away fixtures", () => {
  const first = fixture(301, { over_1_5: market(0.84, 0.80) });
  const later = fixture(302, { btts: market(0.79, 0.70) });
  later.date = "2026-12-14T15:00:00Z";
  const reversed = fixture(303, { straight_win: { ...market(0.76, 0.70), selection: "HOME" } });
  reversed.home = "Beta";
  reversed.away = "Alpha";
  const rows = allocateMarkets([first, later, reversed], config, thresholds);
  assert.equal(rows.length, 3);
});

test("deduplicates rows when both records omit league metadata", () => {
  const first = fixture(401, { over_1_5: market(0.86, 0.80) });
  const second = fixture(402, { btts: market(0.78, 0.70) });
  delete first.league;
  delete second.league;
  const rows = allocateMarkets([first, second], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "over_1_5");
});

test("deduplicates when one duplicate row has league metadata and the other does not", () => {
  const first = fixture(501, { over_1_5: market(0.86, 0.80) });
  const second = fixture(502, { btts: market(0.78, 0.70) });
  delete second.league;
  const rows = allocateMarkets([first, second], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "over_1_5");
});

test("deduplicates when duplicate rows disagree on competition metadata", () => {
  const first = fixture(601, { over_1_5: market(0.86, 0.80) });
  const second = fixture(602, { btts: market(0.78, 0.70) });
  second.league = "Incorrect provider league";
  second.leagueId = 999;
  assert.equal(getFixtureKey(first, 0), getFixtureKey(second, 1));
  const rows = allocateMarkets([first, second], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "over_1_5");
});


test("ignores null, array and primitive provider rows without crashing", () => {
  const rows = allocateMarkets([
    null,
    "not-a-fixture",
    [],
    17,
    fixture(901, { over_1_5: market(0.88, 0.80) }),
  ], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "over_1_5");
});

test("ignores malformed market containers and array-valued market records", () => {
  const rows = allocateMarkets([
    { ...fixture(902, {}), markets: [] },
    fixture(903, {
      over_1_5: [{ probability: 0.99, minimum: 0.80 }],
      home_team_to_score: "0.99",
      away_team_to_score: market(0.80, 0.80),
    }),
  ], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "team_score");
  assert.equal(rows[0].selection, "Beta to score at least one goal");
});

test("handles a non-array prediction or configuration input safely", () => {
  assert.deepEqual(allocateMarkets(null, config, thresholds), []);
  assert.deepEqual(allocateMarkets([fixture(904, {
    over_1_5: market(0.99, 0.80),
  })], null, thresholds), []);
});

test("rejects malformed probabilities without coercing strings or booleans", () => {
  const rows = allocateMarkets([
    fixture(990, {
      over_1_5: market("0.99", 0.80),
      btts: market(true, 0.70),
      straight_win: { ...market(NaN, 0.70), selection: "HOME" },
    }),
    fixture(991, {
      over_1_5: market(1.01, 0.80),
      btts: market(0.75, 0.70),
    }),
  ], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "btts");
  assert.equal(rows[0].probability, 0.75);
});

test("rejects malformed Team to Score side and keeps the valid opposing side", () => {
  const rows = allocateMarkets([fixture(992, {
    home_team_to_score: market("0.99", 0.70),
    away_team_to_score: market(0.80, 0.80),
  })], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].selection, "Beta to score at least one goal");
  assert.equal(rows[0].probability, 0.8);
});

test("rejects malformed market thresholds rather than coercing them", () => {
  const rows = allocateMarkets([fixture(993, {
    over_1_5: market(0.99, "0.80"),
  })], config, thresholds);
  assert.equal(rows.length, 0);
});


test("does not allocate a market when fixture identity cannot be established", () => {
  const rows = allocateMarkets([{
    markets: { over_1_5: market(0.99, 0.80) },
  }], config, thresholds);
  assert.equal(rows.length, 0);
});


test("a malformed higher-probability Team to Score side cannot hide a valid opposing side", () => {
  const rows = allocateMarkets([fixture(994, {
    home_team_to_score: market(0.90, "0.70"),
    away_team_to_score: market(0.80, 0.80),
  })], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].selection, "Beta to score at least one goal");
  assert.equal(rows[0].probability, 0.8);
});

test("does not allocate when a required market threshold is missing", () => {
  const rows = allocateMarkets([fixture(995, {
    over_1_5: market(0.99, 0.80),
  })], config, {});
  assert.equal(rows.length, 0);
});


test("exposes each approved pick's probability margin above its strict market floor", () => {
  const rows = allocateMarkets([fixture(996, {
    over_1_5: market(0.86, 0.80),
  })], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].margin, 0.06);
});
