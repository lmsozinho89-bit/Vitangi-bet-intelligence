"use strict";

const MAX_MARKETS_PER_FIXTURE = 2;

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
        const approvedChoices = choices.filter(choice => {
          const probability = Number(choice.probability);
          const minimum = Math.max(
            Number(thresholds[item.key]) || 0,
            Number(choice.minimum) || 0
          );
          return choice.modelValidated === true
            && choice.decision === "QUALIFIED"
            && Number.isFinite(probability)
            && probability >= minimum;
        });
        market = approvedChoices[0] || choices[0] || null;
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

  // Merge duplicate fixture rows, then keep the two strongest distinct market
  // candidates. Each candidate must pass its own configured and market minimum.
  // Team to Score contributes only the higher-probability scoring side.
  // Stable market priority breaks exact probability ties.
  const byFixture = new Map();
  candidates.forEach(candidate => {
    if (!byFixture.has(candidate.fixtureKey)) byFixture.set(candidate.fixtureKey, new Map());
    const byMarket = byFixture.get(candidate.fixtureKey);
    const existing = byMarket.get(candidate.item.key);
    if (!existing || candidate.probability > existing.probability) {
      byMarket.set(candidate.item.key, candidate);
    }
  });

  return [...byFixture.values()].flatMap(byMarket =>
    [...byMarket.values()]
      .sort((a, b) => b.probability - a.probability || a.priority - b.priority)
      .slice(0, MAX_MARKETS_PER_FIXTURE)
  );
}

const api = { allocateMarkets, MAX_MARKETS_PER_FIXTURE };
if (typeof module !== "undefined" && module.exports) module.exports = api;
if (typeof globalThis !== "undefined") globalThis.VitangiMarketAllocation = api;
