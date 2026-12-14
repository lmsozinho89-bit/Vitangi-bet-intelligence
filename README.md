# Vitangi Bet Intelligence

Green-and-gold football analysis dashboard for disciplined football research.

## Data provider

Sportmonks Football API v3 is the live-data provider. API-Football has been retired from this project. The importer uses the private GitHub Actions secret SPORTMONKS_API_TOKEN; the token is never stored in the repository.

## Agreed selection rules

- Daily Safe Bet target: 4–5 combined odds, never forced.
- Over 1.5 Goals: minimum estimated probability 80%.
- Team to Score (the higher-probability scoring side): minimum estimated probability 70%.
- Both Teams to Score: minimum estimated probability 70%.
- Straight Win: minimum estimated probability 70%.
- Other markets remain NO BET until their individual thresholds are agreed.
- Under-18 and Under-19 competitions are excluded. Currently enabled Sportmonks competitions are retained; league expansion is reserved for the subscriber stage.
- Show at most two distinct qualifying market options per fixture. If only one passes its market threshold, show one; if none pass, show none. Never fill a slot with a weak market.

## Current development status

- Sportmonks v3 fixture and recent-results importer implemented.
- Importer requests participants, league, state and scores and follows pagination.
- Fixture horizon is 14 days ahead. The importer targets 730 days of results for same-league chronological backtesting, falls back safely to 365 days if older Sportmonks history is denied, and keeps recent form limited to the latest 8 matches and 5 venue-specific matches.
- A separate, non-blocking enrichment pass samples up to four upcoming fixtures for statistics, xG, expected lineups, sidelined players, pre-match news and confirmed lineups.
- Match analysis reports recent scoring patterns, clean-sheet/failed-to-score rates, league goal baselines and head-to-head context when the history contains enough matches.
- Current enabled league coverage is retained as-is. Expansion is intentionally postponed until subscriber tiers are introduced.
- GitHub Actions expects the private SPORTMONKS_API_TOKEN repository secret.
- The probability engine applies only version-matched, training-only calibration from the latest chronological backtest before checking market thresholds. Missing or stale calibration is explicitly marked and does not enable a market. The model remains experimental and unvalidated; all selections remain NO BET until model approval.
- The dashboard compares qualifying Over 1.5, Team to Score, Straight Win and BTTS candidates, then allocates the two highest-probability distinct markets to each fixture. Configured market order breaks exact probability ties.
- Duplicate rows for the same provider fixture ID (or the same complete legacy fixture key) are grouped before allocation.
- Section thresholds are Over 1.5 80%, Team to Score 70%, Straight Win 70% and BTTS 70%. Each market's own threshold is applied before fixture-level ranking.
- Team to Score approval evidence is assessed independently for home and away selections; one side cannot borrow sample size or calibration skill from the other.
- If no market qualifies, the fixture produces no selection. Missing data or incomplete model validation keeps the decision at NO BET.
- Daily accumulator generation remains disabled until independent back-testing, calibration and bookmaker-odds integration are complete. The 4–5 combined-odds target is not a reason to force selections.

See API_SETUP.md for setup instructions.

## Publish the dashboard

GitHub Pages must be enabled with Settings → Pages → Build and deployment → Source: GitHub Actions. Dashboard URL: https://lmsozinho89-bit.github.io/Vitangi-bet-intelligence/
