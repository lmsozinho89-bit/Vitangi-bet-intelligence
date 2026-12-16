"use strict";

const MAX_MARKETS_PER_FIXTURE = 1;

function normalizeFixtureDate(prediction) {
  // Ignore empty higher-priority fields so valid fallback kickoff fields can be used.
  const candidates = [prediction.timestamp, prediction.date, prediction.kickoff];
  const raw = candidates.find(value => value !== undefined && value !== null &&
    String(value).trim() !== "");
  if (raw === undefined) return "";

  if (typeof raw === "number" || /^\\d+(\\.\\d+)?$/.test(String(raw).trim())) {
    const numeric = Number(raw);
    const milliseconds = numeric < 1e12 ? numeric * 1000 : numeric;
    return Number.isFinite(milliseconds) && milliseconds > 0
      ? String(Math.floor(milliseconds / 60000)) : "";
  }

  const normalized = String(raw).trim().replace(" ", "T");
  const parsed = Date.parse(normalized);
  // Never use arbitrary provider text as a fixture identity. Invalid timestamps
  // must fail closed instead of creating a false canonical key.
  return Number.isFinite(parsed) && parsed > 0
    ? String(Math.floor(parsed / 60000)) : "";
}

function normalizeTeam(value) {
  return String(value ?? "").normalize("NFKD").replace(/[\u0300-\u036f]/g, "")
    .toLowerCase().replace(/&/g, "and").replace(/[^a-z0-9]+/g, " ").trim();
}

function getFixtureKey(prediction) {
  const date = normalizeFixtureDate(prediction);
  const home = normalizeTeam(prediction.home);
  const away = normalizeTeam(prediction.away);

  // Provider IDs are not globally unique across feeds. Require the same
  // canonical kickoff + home + away identity used for cross-source deduplication.
  // Competition metadata is descriptive and deliberately excluded.
  if (date && home && away) {
    return "match:" + [date, home, away].join("|");
  }
  return "unidentified";
}

function deduplicatePredictions(predictions) {
  const seen = new Set();
  const unique = [];
  let duplicatesRemoved = 0;
  let unidentifiedRemoved = 0;
  (Array.isArray(predictions) ? predictions : []).forEach((prediction, index) => {
    if (!prediction || typeof prediction !== "object" || Array.isArray(prediction)) {
      unidentifiedRemoved += 1;
      return;
    }
    const key = getFixtureKey(prediction, index);
    // The dashboard must use the same canonical identity as market allocation.
    // If identity is insufficient, suppress the row rather than risk duplicates.
    if (key === "unidentified") {
      unidentifiedRemoved += 1;
      return;
    }
    if (seen.has(key)) {
      duplicatesRemoved += 1;
      return;
    }
    seen.add(key);
    unique.push(prediction);
  });
  return { predictions: unique, duplicatesRemoved, unidentifiedRemoved };
}

function isValidProbability(value) {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1;
}

function allocateMarkets(predictions, config, thresholds) {
  const candidates = [];
  (Array.isArray(predictions) ? predictions : []).forEach((prediction, index) => {
    // Provider feeds can contain nulls or malformed rows. Ignore them rather
    // than allowing one bad record to break the entire daily allocation.
    if (!prediction || typeof prediction !== "object" || Array.isArray(prediction)) return;
    const markets = prediction.markets && typeof prediction.markets === "object" &&
      !Array.isArray(prediction.markets) ? prediction.markets : {};
    const fixtureKey = getFixtureKey(prediction, index);
    // Fail closed when fixture identity cannot be established; exclusivity cannot be guaranteed.
    if (fixtureKey === "unidentified") return;

    (Array.isArray(config) ? config : []).forEach((item, priority) => {
      if (!item || typeof item !== "object" || typeof item.key !== "string") return;
      let market = null;
      let selection = "";
      const thresholdMinimum = thresholds && thresholds[item.key];
      if (!isValidProbability(thresholdMinimum)) return;
      if (item.key === "team_score") {
        const choices = [
          markets.home_team_to_score && typeof markets.home_team_to_score === "object" &&
            !Array.isArray(markets.home_team_to_score) &&
            { ...markets.home_team_to_score, team: prediction.home, side: "HOME" },
          markets.away_team_to_score && typeof markets.away_team_to_score === "object" &&
            !Array.isArray(markets.away_team_to_score) &&
            { ...markets.away_team_to_score, team: prediction.away, side: "AWAY" },
        ].filter(choice => choice && isValidProbability(choice.probability) &&
          (choice.minimum === undefined || choice.minimum === null || isValidProbability(choice.minimum)) &&
          choice.probability >= Math.max(thresholdMinimum, choice.minimum ?? 0));
        choices.sort((a, b) => Number(b.probability) - Number(a.probability));
        market = choices[0] || null;
        if (market) selection = market.team + " to score";
      } else {
        market = markets[item.key] && typeof markets[item.key] === "object" &&
          !Array.isArray(markets[item.key]) ? markets[item.key] : null;
        if (market) selection = typeof item.label === "function"
          ? item.label({ ...market, home: prediction.home, away: prediction.away })
          : "";
      }
      if (!market || !isValidProbability(market.probability)) return;
      const configuredMinimum = market.minimum;
      if (configuredMinimum !== undefined && configuredMinimum !== null && !isValidProbability(configuredMinimum)) return;
      if (!isValidProbability(thresholdMinimum)) return;
      const probability = market.probability;
      const minimum = Math.max(thresholdMinimum, configuredMinimum ?? 0);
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

  // One strongest qualifying market per canonical fixture, including duplicate
  // feed rows with different, missing, or inconsistent competition metadata.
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

const api = { allocateMarkets, deduplicatePredictions, getFixtureKey, MAX_MARKETS_PER_FIXTURE };
if (typeof module !== "undefined" && module.exports) module.exports = api;
if (typeof globalThis !== "undefined") globalThis.VitangiMarketAllocation = api;
