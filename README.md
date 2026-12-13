# Vitangi Bet Intelligence

Green-and-gold football analysis dashboard for disciplined football research.

## Agreed selection rules

- Daily Safe Bet target: 4–5 combined odds, never forced.
- Over 1.5 Goals: minimum estimated probability 80%.
- Either Team to Score (at least one goal by either side): minimum estimated probability 80%.
- Team to Score (selected home or away team scores at least once): minimum estimated probability 80%.
- Both Teams to Score: minimum estimated probability 75%.
- Straight Win: minimum estimated probability 75%.
- Other markets remain NO BET until their individual thresholds are agreed.
- Under-18 and Under-19 competitions are excluded; worldwide men's, women's, amateur and Under-21 competitions are intended.

## Worldwide competition coverage

VBI is intended to research fixtures from **all around the world**, not only South African or major European leagues. The fixture importer requests all competitions returned by the provider for each date and does not apply a country whitelist. Coverage depends on the data provider's league, season and subscription availability. The intended scope includes men's, women's, amateur and Under-21 football; Under-18 and Under-19 competitions are excluded. A competition missing from the provider feed cannot be analysed, and competition labels are best-effort until verified.

## Current development status

- Verified upcoming fixture importer: implemented; requires the private `API_FOOTBALL_KEY` GitHub Actions secret.
- Historical-results importer: requests completed results for up to 10 leagues across the 2022–2024 seasons when those leagues are present in the upcoming fixture feed; completed results are saved to `data/history.json`.
- Historical-form probability engine: experimental estimates are generated into `data/predictions.json`.
- Dashboard: now includes a Market Probability Analysis section that reads generated estimates; it keeps NO BET when data is missing.
- Automated unit tests: added and run in GitHub Actions before fixture refresh.
- Daily accumulator: not enabled. The model still needs independent back-testing, calibration, better market-specific modelling and a bookmaker-odds source before it can produce a responsible 4–5 total-odds selection.

## Probability engine safeguards

The initial engine estimates expected goals from venue-aware attack/defence averages, then applies independent Poisson score probabilities. It requires at least five completed matches for each team. The Either Team to Score market means at least one goal is scored by either side. Team to Score is separately estimated for the home team and away team (each must score at least once). Straight Win selects the more likely home or away win and excludes the draw. These are experimental model outputs, not calibrated forecasts. Insufficient history returns NO BET. These estimates are experimental, not calibrated forecasts or guarantees. Odds are never invented.

See [API_SETUP.md](API_SETUP.md) for the fixture feed setup.


## Current provider issue (13 December 2026)

The latest GitHub Actions refresh passed all four probability-engine tests but the fixture-import step stopped because API-Football returned an account-suspension error. The importer now fails safely before replacing existing data when the provider blocks access. Live fixtures and fresh predictions remain unavailable until the provider restores the account or a suitable replacement source is configured. Do not treat the dashboard as live while this status remains unresolved.


## Publish the dashboard (one-time GitHub setting)

The static dashboard build is configured in `.github/workflows/deploy-pages.yml`. The build job succeeds, but the first deployment cannot be created until GitHub Pages is enabled for this repository.

1. Open **Settings → Pages** in this repository.
2. Under **Build and deployment**, set **Source** to **GitHub Actions**.
3. Save the setting. The next push to `main` will run the deployment workflow automatically.
4. When the workflow's deploy job succeeds, the public dashboard URL is `https://lmsozinho89-bit.github.io/Vitangi-bet-intelligence/`.

## Live-data status

The dashboard code and static build are present. Live fixture refresh is currently blocked because the configured API-Football account is returning an account-suspension error. Enabling GitHub Pages publishes the dashboard but does not restore the football feed. Restore the provider account or configure a replacement data source before treating fixtures or model outputs as live. Until then, the app must show NO BET rather than invent fixtures, probabilities or bookmaker odds.
