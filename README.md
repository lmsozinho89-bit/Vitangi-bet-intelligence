# Vitangi Bet Intelligence

Green-and-gold football analysis dashboard for disciplined football research.

## Data provider
Sportmonks Football API v3 is the live-data provider. API-Football has been retired from this project. The importer uses the private GitHub Actions secret SPORTMONKS_API_TOKEN; the token is never stored in the repository.

## Agreed selection rules
- Each fixture receives **exactly one** selection: the single strongest qualifying option after comparing all four markets.
- The four competing markets are Over 1.5 Goals, BTTS, Straight Win and Team to Score.
- Over 1.5 Goals minimum estimated probability: 80%.
- Team to Score minimum estimated probability: 70%.
- Both Teams to Score minimum estimated probability: 70%.
- Straight Win minimum estimated probability: 70%.
- Team to Score is one market; choose the higher-probability scoring side for that fixture.
- Each fixture appears in only one market section. Daily selections can be mixed across all four sections when supported by qualifying evidence.
- If no market passes its own threshold, or model approval is missing, the fixture is NO BET. Never force a pick.
- Daily combined-odds target: 4–5, never forced.
- Under-18 and Under-19 competitions are excluded. Current enabled Sportmonks competitions are retained; league expansion is reserved for the subscriber stage.

## Current development status
- Sportmonks v3 fixture and recent-results importer implemented.
- Importer requests participants, league, state and scores and follows pagination.
- Fixture horizon is 14 days ahead. The importer targets 730 days of results for same-league chronological backtesting, falls back safely to 365 days if older Sportmonks history is denied, and keeps recent form limited to the latest 8 matches and 5 venue-specific matches.
- A separate, non-blocking enrichment pass samples up to four upcoming fixtures for statistics, xG, expected lineups, sidelined players, pre-match news and confirmed lineups.
- Match analysis reports recent scoring patterns, clean-sheet/failed-to-score rates, league goal baselines and head-to-head context when the history contains enough matches.
- Current enabled league coverage is retained as-is. Expansion is intentionally postponed until subscriber tiers are introduced.
- GitHub Actions expects the private SPORTMONKS_API_TOKEN repository secret.
- The probability engine applies only version-matched, training-only calibration from the latest chronological backtest before checking market thresholds. Missing or stale calibration is explicitly marked and does not enable a market.
- The model remains experimental and unvalidated until independent holdout approval passes. No market is represented as an approved betting tip before that gate passes.
- The allocator compares all four markets for each fixture and assigns exactly one highest-probability qualifying market. It never duplicates a fixture across market sections.
- Team to Score is treated as one market and chooses the higher-probability home or away scoring side.
- Duplicate rows for the same provider fixture ID (or the same complete legacy fixture key) are grouped before allocation.
- Daily accumulator generation remains disabled until independent back-testing, calibration and bookmaker-odds integration are complete. The 4–5 combined-odds target is not a reason to force selections.

See API_SETUP.md for setup instructions.

## Publish the dashboard
GitHub Pages must be enabled with Settings → Pages → Build and deployment → Source: GitHub Actions. Dashboard URL: https://lmsozinho89-bit.github.io/Vitangi-bet-intelligence/
