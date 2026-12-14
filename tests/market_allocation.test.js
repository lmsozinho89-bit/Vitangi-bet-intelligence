"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { allocateMarkets, MAX_MARKETS_PER_FIXTURE } = require("../scripts/market_allocation.js");

const config = [
  { key: "over_1_5", label: () => "Over 1.5" },
  { key: "team_score", label: () => "Team to score" },
  { key: "straight_win", label: p => p.selection + " to win" },
  { key: "btts", label: () => "BTTS" },
];
const thresholds = { over_1_5: 0.80, team_score: 0.75, straight_win: 0.70, btts: 0.70 };
const market = (probability, minimum) => ({ probability, minimum, decision: "NO BET" });
const fixture = (id, markets) => ({
  fixtureId: id, home: "Alpha", away: "Beta", league: "Test League",
  date: "2026-12-14T12:00:00Z", markets,
});

test("limit is exactly two markets per fixture", () => {
  assert.equal(MAX_MARKETS_PER_FIXTURE, 2);
});

test("keeps the two highest qualifying markets when several qualify", () => {
  const rows = allocateMarkets([fixture(1, {
    over_1_5: market(0.88, 0.80),
    home_team_to_score: market(0.86, 0.75),
    away_team_to_score: market(0.82, 0.75),
    straight_win: { ...market(0.79, 0.70), selection: "HOME" },
    btts: market(0.77, 0.70),
  })], config, thresholds);
  assert.deepEqual(rows.map(x => x.item.key), ["over_1_5", "team_score"]);
  assert.deepEqual(rows.map(x => x.probability), [0.88, 0.86]);
});

test("returns only one market when only one qualifies", () => {
  const rows = allocateMarkets([fixture(2, {
    over_1_5: market(0.81, 0.80),
    btts: market(0.69, 0.70),
    straight_win: { ...market(0.69, 0.70), selection: "HOME" },
  })], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "over_1_5");
});

test("returns no market when none qualifies", () => {
  const rows = allocateMarkets([fixture(3, {
    over_1_5: market(0.79, 0.80),
    btts: market(0.69, 0.70),
  })], config, thresholds);
  assert.equal(rows.length, 0);
});

test("uses the best scoring side as the Team to Score candidate", () => {
  const rows = allocateMarkets([fixture(4, {
    home_team_to_score: market(0.83, 0.75),
    away_team_to_score: market(0.87, 0.75),
  })], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].selection, "Beta to score");
  assert.equal(rows[0].probability, 0.87);
});

test("prefers an approved qualifying scoring side over a higher unapproved side", () => {
  const rows = allocateMarkets([fixture(10, {
    home_team_to_score: {
      ...market(0.88, 0.75),
      decision: "NO BET",
      modelValidated: false,
    },
    away_team_to_score: {
      ...market(0.80, 0.75),
      decision: "QUALIFIED",
      modelValidated: true,
    },
  })], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].selection, "Beta to score");
  assert.equal(rows[0].probability, 0.80);
  assert.equal(rows[0].modelValidated, true);
});

test("duplicate rows for one provider fixture are merged before the two-market limit", () => {
  const rows = allocateMarkets([
    fixture(7, { over_1_5: market(0.84, 0.80) }),
    fixture(7, { btts: market(0.79, 0.70), straight_win: { ...market(0.77, 0.70), selection: "HOME" } }),
  ], config, thresholds);
  assert.equal(rows.length, 2);
  assert.equal(rows[0].fixtureKey, "id:7");
  assert.deepEqual(rows.map(x => x.item.key), ["over_1_5", "btts"]);
});

test("keeps each fixture's allocation independent", () => {
  const rows = allocateMarkets([
    fixture(5, { over_1_5: market(0.91, 0.80), btts: market(0.80, 0.70) }),
    fixture(6, { straight_win: { ...market(0.78, 0.70), selection: "AWAY" } }),
  ], config, thresholds);
  assert.equal(rows.length, 3);
  assert.equal(rows.filter(x => x.fixtureKey === "id:5").length, 2);
  assert.equal(rows.filter(x => x.fixtureKey === "id:6").length, 1);
});

test("never fills the second slot with a below-threshold market", () => {
  const rows = allocateMarkets([fixture(8, {
    over_1_5: market(0.84, 0.80),
    btts: market(0.699, 0.70),
    straight_win: { ...market(0.69, 0.70), selection: "HOME" },
  })], config, thresholds);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].item.key, "over_1_5");
});

test("duplicate rows cannot spend both slots on the same market", () => {
  const rows = allocateMarkets([
    fixture(9, {
      over_1_5: market(0.82, 0.80),
      btts: market(0.76, 0.70),
    }),
    fixture(9, {
      over_1_5: market(0.91, 0.80),
      straight_win: { ...market(0.77, 0.70), selection: "HOME" },
    }),
  ], config, thresholds);
  assert.equal(rows.length, 2);
  assert.deepEqual(rows.map(x => x.item.key), ["over_1_5", "straight_win"]);
  assert.equal(rows[0].probability, 0.91);
});
