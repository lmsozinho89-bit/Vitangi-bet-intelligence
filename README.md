# Vitangi Bet Intelligence

Green-and-gold football analysis dashboard for disciplined football research.

## Agreed selection rules

- Daily Safe Bet target: 3–4 combined odds, never forced.
- Over 1.5 Goals: minimum estimated probability 80%.
- Team to Score: minimum estimated probability 80%.
- Both Teams to Score: minimum estimated probability 75%.
- Straight Win: minimum estimated probability 75%.
- Other markets remain NO BET until their individual thresholds are agreed.
- Under-18 and Under-19 competitions are excluded; worldwide men's, women's, amateur and Under-21 competitions are intended.

## Current development status

- Verified upcoming fixture importer: implemented; requires the private `API_FOOTBALL_KEY` GitHub Actions secret.
- Historical-form probability engine: initial experimental version added in `scripts/probability_engine.py`.
- Automated unit tests: added and run in GitHub Actions before fixture refresh.
- Live probability predictions: not enabled yet. The engine needs a verified historical-results feed, back-testing, calibration and bookmaker odds before it can produce a responsible daily accumulator.

## Probability engine safeguards

The initial engine uses smoothed empirical match frequencies and requires at least five completed matches for each team. Straight Win additionally requires five home matches for the home team and five away matches for the away team. Insufficient history returns NO BET. These estimates are experimental, not calibrated forecasts or guarantees. Odds are never invented.

See [API_SETUP.md](API_SETUP.md) for the fixture feed setup.
