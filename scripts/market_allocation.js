"use strict";

const MAX_MARKETS_PER_FIXTURE = 1;

function normalizeFixtureDate(prediction) {
  const raw = prediction.timestamp ?? prediction.date ?? prediction.kickoff ?? "";
  if (raw === "") return "";
  if (typeof raw === "number" || /^\\d+(\\.\\d+)?$/.test(String(raw))) {
    const numeric = Number(raw);
    const milliseconds = numeric < 1e12 ? numeric * 1000 : numeric;
    return Number.isFinite(milliseconds) ? String(Math.floor(milliseconds / 60000)) : "";
  }
  const parsed = Date.parse(String(raw).trim().replace(" ", "T"));
  return Number.isFinite(parsed) ? String(Math.floor(parsed / 60000)) : String(raw).trim().toLowerCase();
}

function normalizeTeam(value) {
  return String(value ?? "").normalize("NFKD").replace(/[\\u0300-\\u036f]/g, "")
    .toLowerCase().replace(/&/g, "and").replace(/[^a-z0-9]+/g, " ").trim();
}

function getFixtureKey(prediction, index) {
  const date = normalizeFixtureDate(prediction);
  const league = prediction.leagueId ?? normalizeTeam(prediction.league);
  const home = normalizeTeam(prediction.home);
  const away = normalizeTeam(prediction.away);

  // Canonical match identity also collapses rows with different or missing provider IDs.
  if (date && league !== "" && home && away) {
    return "match:" + [date, String(league).toLowerCase(), home, away].join("|");
  }

  const providerId = prediction.fixtureId ?? prediction.fixture_id ?? prediction.id;
  if (providerId != null && String(providerId).trim() !== "") return "id:" + String(providerId).trim();
  return "unidentified:" + index;
}

function allocateMarkets(predictions, config, thresholds) {
  const candidates = [];
  (Array.isArray(predictions) ? predictions : []).forEach((prediction, index) => {
    const markets = prediction.markets || {};
    const providerId = prediction.fixtureId ?? prediction.fixture_id ?? prediction.id;
    const fallback = [
      prediction.date,
      prediction.leagueId ?? prediction.league,
      prediction.home,
      prediction.away,
    ].map(value => String(value ?? "").trim().toLowerCase()).join("|");
    const fixtureKey = providerId != null
      ? "id:" + String(providerId)
      : (fallback.replace(/\|/g, "") ? "legacy:" + fallback : "unidentified:" + index);

    config.forEach((item, priority) => {
      let market = null;
      let selection = "";
      if (item.key === "team_score") {
        const choices = [
          markets.home_team_to_score && { ...markets.home_team_to_score, team: prediction.home, side: "HOME" },
          markets.away_team_to_score && { ...markets.away_team_to_score, team: prediction.away, side: "AWAY" },
        ].filter(Boolean);
        choices.sort((a, b) => Number(b.probability) - Number(a.probability));
        market = choices[0] || null;
        if (market) selection = market.team + " to score";
      } else {
        market = markets[item.key] || null;
        if (market) selection = item.label({ ...market, home: prediction.home, away: prediction.away });
      }
      if (!market || market.probability == null || market.probability === "") return;
      const probability = Number(market.probability);
      if (!Number.isFinite(probability) || probability < 0 || probability > 1) return;
      const configuredMinimum = Number(market.minimum);
      const minimum = Math.max(
        Number(thresholds[item.key]) || 0,
        Number.isFinite(configuredMinimum) ? configuredMinimum : 0
      );
      if (probability < minimum) return;
      candidates.push({
        fixtureKey, item, priority,
        home: prediction.home, away: prediction.away,
        league: prediction.league, date: prediction.date,
        probability, minimum, selection,
        decision: market.decision || "NO BET",
        sample: prediction.sample || {},
        dataAvailability: prediction.dataAvailability || {},
        modelValidated: !!market.modelValidated,
      });
    });
  });

  // Deduplicate fixture rows, then assign exactly one highest-probability
  // qualifying market to each fixture. Stable market priority breaks ties.
  // Team to Score competes as one market, using its stronger scoring side.
  const byFixture = new Map();
  candidates.forEach(candidate => {
    const existing = byFixture.get(candidate.fixtureKey);
    if (!existing || candidate.probability > existing.probability ||
        (candidate.probability === existing.probability && candidate.priority < existing.priority)) {
      byFixture.set(candidate.fixtureKey, candidate);
    }
  });

  return [...byFixture.values()];
}

const api = { allocateMarkets, getFixtureKey, MAX_MARKETS_PER_FIXTURE };
if (typeof module !== "undefined" && module.exports) module.exports = api;
if (typeof globalThis !== "undefined") globalThis.VitangiMarketAllocation = api;
