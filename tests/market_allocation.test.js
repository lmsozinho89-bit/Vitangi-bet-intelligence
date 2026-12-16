"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { allocateMarkets, MAX_MARKETS_PER_FIXTURE, getFixtureKey } = require("../scripts/market_allocation.js");

const config = [
  { key: "over_1_5", label: () => "Over 1.5" },
  { key: "team_score", label: () => "Team to score" },
  { key: "straight_win", label: p => p.selection + " to win" },
  { key: "btts", label: () => "BTTS" },
];
const thresholds = { over_1_5: 0.80, team_score: 0.70, straight_win: 0.70, btts: 0.70 };
const market = (probability, minimum) => ({ probability, minimum, decision: "NO BET" });
const fixture = (id, markets) => ({
  fixtureId: id, home: "Alpha", away: "Beta", league: "Test League",
  date: "2026-12-14T12:00:00Z", markets,
});

test("limit is exactly one strongest market per fixture", () => {
  assert.equal(MAX_MARKETS_PER_FIXTURE, 1);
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
  assert.equal(rows[0].selection, "Beta to score");
  assert.equal(rows[0].probability, 0.87);
});

test("does not replace the strongest probability with a weaker validated side", () => {
  const rows = allocateMarkets([fixture(10, {
    home_team_to_score: { ...market(0.88, 0.70), decision: "NO BET", modelValidated: false },
    away_team_to_score: { ...market(0.80, 0.70), decision: "QUALIFIED", modelValidated: true },
  })], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].selection, "Alpha to score");
  assert.equal(rows[0].probability, 0.88);
  assert.equal(rows[0].modelValidated, false);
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
      away_team_to_score: market(0.75, 0.70),
    }),
  ], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "team_score");
  assert.equal(rows[0].selection, "Beta to score");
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
    away_team_to_score: market(0.76, 0.70),
  })], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].selection, "Beta to score");
  assert.equal(rows[0].probability, 0.76);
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
    away_team_to_score: market(0.76, 0.70),
  })], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].selection, "Beta to score");
  assert.equal(rows[0].probability, 0.76);
});

test("does not allocate when a required market threshold is missing", () => {
  const rows = allocateMarkets([fixture(995, {
    over_1_5: market(0.99, 0.80),
  })], config, {});
  assert.equal(rows.length, 0);
});


test("resolves equal-probability market candidates by configured market priority", () => {
  const rows = allocateMarkets([fixture(1101, {
    btts: market(0.82, 0.70),
    over_1_5: market(0.82, 0.80),
    straight_win: { ...market(0.82, 0.70), selection: "HOME" },
  })], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "over_1_5");
  assert.equal(rows[0].probability, 0.82);
});

test("resolves equal-probability Team to Score sides consistently without pooling", () => {
  const rows = allocateMarkets([fixture(1102, {
    home_team_to_score: market(0.81, 0.70),
    away_team_to_score: market(0.81, 0.70),
  })], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "team_score");
  assert.equal(rows[0].selection, "Alpha to score");
  assert.equal(rows[0].probability, 0.81);
});

test("applies Home and Away Team to Score minimums independently", () => {
  const rows = allocateMarkets([fixture(1103, {
    home_team_to_score: market(0.84, 0.85),
    away_team_to_score: market(0.76, 0.70),
  })], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].selection, "Beta to score");
  assert.equal(rows[0].probability, 0.76);
  assert.equal(rows[0].minimum, 0.70);
});


test("filters each Team to Score side against the shared threshold before choosing the strongest", () => {
  const rows = allocateMarkets([fixture(1104, {
    home_team_to_score: market(0.69, 0.60),
    away_team_to_score: market(0.72, 0.60),
  })], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].selection, "Beta to score");
  assert.equal(rows[0].probability, 0.72);
});


test("canonical dashboard deduplication collapses different provider IDs for the same kickoff and teams", () => {
  const first = fixture(1201, { over_1_5: market(0.86, 0.80) });
  first.date = "2026-12-14T12:00:00+02:00";
  const second = fixture(1202, { btts: market(0.78, 0.70) });
  second.date = "2026-12-14T10:00:00Z";
  const result = require("../scripts/market_allocation.js").deduplicatePredictions([first, second]);
  assert.equal(result.predictions.length, 1);
  assert.equal(result.duplicatesRemoved, 1);
  assert.equal(result.unidentifiedRemoved, 0);
});

test("canonical dashboard deduplication collapses mixed provider-ID and legacy records", () => {
  const first = fixture(1203, { over_1_5: market(0.86, 0.80) });
  const second = fixture(null, { btts: market(0.78, 0.70) });
  delete second.fixtureId;
  const result = require("../scripts/market_allocation.js").deduplicatePredictions([first, second]);
  assert.equal(result.predictions.length, 1);
  assert.equal(result.duplicatesRemoved, 1);
});

test("canonical dashboard deduplication fails closed on unidentified and malformed rows", () => {
  const result = require("../scripts/market_allocation.js").deduplicatePredictions([
    null,
    [],
    { markets: { over_1_5: market(0.99, 0.80) } },
    fixture(1204, { over_1_5: market(0.86, 0.80) }),
  ]);
  assert.equal(result.predictions.length, 1);
  assert.equal(result.unidentifiedRemoved, 3);
});


test("does not trust provider IDs as a substitute for canonical kickoff and team identity", () => {
  const rows = allocateMarkets([{
    fixtureId: "provider-unique-1",
    markets: { over_1_5: market(0.99, 0.80) },
  }], config, thresholds);
  assert.equal(rows.length, 0);
});

test("dashboard fails closed for ID-only rows, even when provider IDs differ", () => {
  const result = require("../scripts/market_allocation.js").deduplicatePredictions([
    { fixtureId: "feed-a-123", markets: { over_1_5: market(0.99, 0.80) } },
    { fixtureId: "feed-b-987", markets: { btts: market(0.99, 0.70) } },
  ]);
  assert.equal(result.predictions.length, 0);
  assert.equal(result.duplicatesRemoved, 0);
  assert.equal(result.unidentifiedRemoved, 2);
});

test("dashboard does not collapse unrelated incomplete rows that reuse a provider ID", () => {
  const result = require("../scripts/market_allocation.js").deduplicatePredictions([
    { fixtureId: "123", home: "Alpha", markets: { over_1_5: market(0.99, 0.80) } },
    { fixtureId: "123", away: "Beta", markets: { btts: market(0.99, 0.70) } },
  ]);
  assert.equal(result.predictions.length, 0);
  assert.equal(result.unidentifiedRemoved, 2);
});


test("uses valid fallback kickoff when the preferred timestamp field is empty", () => {
  const first = fixture(1301, { over_1_5: market(0.86, 0.80) });
  first.timestamp = "";
  first.date = "2026-12-14T12:00:00Z";
  const second = fixture(1302, { btts: market(0.78, 0.70) });
  second.timestamp = null;
  second.date = "2026-12-14T12:00:00+00:00";
  const rows = allocateMarkets([first, second], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "over_1_5");
});

test("fails closed when kickoff is arbitrary non-date provider text", () => {
  const rows = allocateMarkets([{
    home: "Alpha",
    away: "Beta",
    date: "kickoff pending",
    markets: { over_1_5: market(0.99, 0.80) },
  }], config, thresholds);
  assert.equal(rows.length, 0);
});

test("dashboard excludes invalid kickoff text instead of treating it as identity", () => {
  const result = require("../scripts/market_allocation.js").deduplicatePredictions([
    { home: "Alpha", away: "Beta", date: "TBD", markets: { over_1_5: market(0.99, 0.80) } },
    fixture(1303, { btts: market(0.78, 0.70) }),
  ]);
  assert.equal(result.predictions.length, 1);
  assert.equal(result.unidentifiedRemoved, 1);
});

test("canonical identity remains stable for equivalent numeric seconds and milliseconds", () => {
  const seconds = { home: "Alpha", away: "Beta", timestamp: 1797249600 };
  const milliseconds = { home: "Alpha", away: "Beta", timestamp: 1797249600000 };
  assert.equal(getFixtureKey(seconds), getFixtureKey(milliseconds));
});
