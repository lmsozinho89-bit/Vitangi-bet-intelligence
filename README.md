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
- Under-18 and Under-19 competitions are excluded; the currently enabled Sportmonks competitions are used; additional league coverage is reserved for the subscriber stage.

## Current development status

- Sportmonks v3 fixture and recent-results importer implemented.
- Importer requests participants, league, state and scores and follows pagination.
- Fixture horizon is 14 days ahead; historical form uses the latest 85 days.
- A separate, non-blocking enrichment pass samples up to four upcoming fixtures for statistics, xG, expected lineups, sidelined players, pre-match news and confirmed lineups.
- Match analysis now reports recent scoring patterns, clean-sheet/failed-to-score rates, league goal baselines and head-to-head context when the history contains enough matches.
- Current enabled league coverage is retained as-is. Expansion is intentionally postponed until subscriber tiers are introduced; no additional leagues are required for the current development stage.
- GitHub Actions expects the private SPORTMONKS_API_TOKEN repository secret.
- Historical-form probability engine remains experimental and unvalidated; all selections remain NO BET until approved.
- Dashboard shows up to the two highest-probability qualifying selections per fixture across Over 1.5, selected Team to Score, Straight Win and BTTS. A fixture may appear in two market sections, but never more than twice overall.
- Section thresholds remain Over 1.5 80%, selected Team to Score 80%, Straight Win 75% and BTTS 75%; each market's own threshold is applied before the per-fixture top-two ranking.
- If only one market qualifies for a fixture, show one; if none qualify, show NO BET.
- Dashboard retains NO BET when data is missing or model validation is incomplete.
- Daily accumulator is not enabled until independent back-testing, calibration and bookmaker-odds integration are complete.

See API_SETUP.md for setup instructions.

## Publish the dashboard

GitHub Pages must be enabled with Settings → Pages → Build and deployment → Source: GitHub Actions. Dashboard URL: https://lmsozinho89-bit.github.io/Vitangi-bet-intelligence/
