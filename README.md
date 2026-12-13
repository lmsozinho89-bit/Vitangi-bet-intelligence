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

## Worldwide competition coverage

VBI is intended to research fixtures from **all around the world**, not only South African or major European leagues. The fixture importer requests all competitions returned by the provider for each date and does not apply a country whitelist. Coverage depends on the data provider's league, season and subscription availability. The intended scope includes men's, women's, amateur and Under-21 football; Under-18 and Under-19 competitions are excluded. A competition missing from the provider feed cannot be analysed, and competition labels are best-effort until verified.

## Current development status

- Verified upcoming fixture importer: implemented; requires the private `API_FOOTBALL_KEY` GitHub Actions secret.
- Historical-results importer: added for up to 30 teams per daily refresh, with completed results saved to `data/history.json`.
- Historical-form probability engine: experimental estimates are generated into `data/predictions.json`.
- Dashboard: now includes a Market Probability Analysis section that reads generated estimates; it keeps NO BET when data is missing.
- Automated unit tests: added and run in GitHub Actions before fixture refresh.
- Daily accumulator: not enabled. The model still needs independent back-testing, calibration, better market-specific modelling and a bookmaker-odds source before it can produce a responsible 3–4 total-odds selection.

## Probability engine safeguards

The initial engine uses smoothed empirical match frequencies and requires at least five completed matches for each team. Straight Win additionally requires five home matches for the home team and five away matches for the away team. Insufficient history returns NO BET. These estimates are experimental, not calibrated forecasts or guarantees. Odds are never invented.

See [API_SETUP.md](API_SETUP.md) for the fixture feed setup.
