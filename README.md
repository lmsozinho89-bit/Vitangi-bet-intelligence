# Vitangi Bet Intelligence

Green-and-gold football analysis dashboard for disciplined football research.

## Data provider

Sportmonks Football API v3 is the live-data provider. API-Football has been retired from this project. The importer uses the private GitHub Actions secret SPORTMONKS_API_TOKEN; the token is never stored in the repository.

## Agreed selection rules

- Daily Safe Bet target: 4–5 combined odds, never forced.
- Over 1.5 Goals: minimum estimated probability 80%.
- Either Team to Score: minimum estimated probability 80%.
- Selected Team to Score: minimum estimated probability 80%.
- Both Teams to Score: minimum estimated probability 75%.
- Straight Win: minimum estimated probability 75%.
- Other markets remain NO BET until their individual thresholds are agreed.
- Under-18 and Under-19 competitions are excluded; worldwide men's, women's, amateur and Under-21 competitions are intended.

## Current development status

- Sportmonks v3 fixture and recent-results importer implemented.
- Importer requests participants, league, state and scores and follows pagination.
- GitHub Actions expects the private SPORTMONKS_API_TOKEN repository secret.
- Historical-form probability engine remains experimental and unvalidated.
- Dashboard retains NO BET when data is missing or model validation is incomplete.
- Daily accumulator is not enabled until independent back-testing, calibration and bookmaker-odds integration are complete.

See API_SETUP.md for setup instructions.

## Publish the dashboard

GitHub Pages must be enabled with Settings → Pages → Build and deployment → Source: GitHub Actions. Dashboard URL: https://lmsozinho89-bit.github.io/Vitangi-bet-intelligence/
