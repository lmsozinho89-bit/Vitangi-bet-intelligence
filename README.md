# Vitangi Bet Intelligence

Green-and-gold football analysis dashboard for disciplined football research.

## Data provider
Sportmonks Football API v3 is the live-data provider. API-Football has been retired from this project. The importer uses the private GitHub Actions secret SPORTMONKS_API_TOKEN; the token is never stored in the repository.

## Agreed selection rules
- Each fixture receives **at most one** selection: the single strongest qualifying option after comparing all four markets. If none qualifies, the fixture is NO BET.
- The currently implemented decision engine compares four markets: Over 1.5 Goals, BTTS, Straight Win and Team to Score. The other eight catalogue markets are not yet enabled for automated selection.
- Over 1.5 Goals minimum estimated probability: 80%.
- Team to Score minimum estimated probability: 75%.
- Both Teams to Score minimum estimated probability: 70%.
- Straight Win minimum estimated probability: 70%.
- Team to Score is one market; choose the higher-probability scoring side for that fixture.
- Each fixture appears in only one market section. Daily selections can be mixed across all four sections when supported by qualifying evidence.
- If no market passes its own threshold, or model approval is missing, the fixture is NO BET. Never force a pick.
- Daily Safe Tips mixed-market target: decimal odds 3.00–4.00, never forced.
- Market shortlist guide: aim for 4 distinct Over 1.5 fixtures, 4–5 distinct Team to Score fixtures, 3–4 distinct Straight Win fixtures, and only independently qualifying BTTS fixtures. These are coverage goals, not quotas; no weak match is added to fill a list.
- Include men's and women's competitions and U21 competitions wherever the Sportmonks account exposes the fixtures and usable data. Exclude U18/U19 competitions; never imply worldwide coverage beyond the leagues enabled by the data-provider subscription.
- Under-18 and Under-19 competitions are excluded. Current enabled Sportmonks competitions are retained; league expansion is reserved for the subscriber stage.

## Current development status
- Sportmonks v3 fixture and recent-results importer implemented.
- Importer requests participants, league, state and scores and follows pagination.
- Fixture horizon is 14 days ahead. The importer targets 730 days of results for same-league chronological backtesting, falls back safely to 365 days if older Sportmonks history is denied, and keeps recent form limited to the latest 8 matches and 5 venue-specific matches.
- A separate, non-blocking enrichment pass samples up to four upcoming fixtures for statistics, xG, expected lineups, sidelined players, pre-match news and confirmed lineups.
- Match analysis reports recent scoring patterns, clean-sheet/failed-to-score rates, league goal baselines and head-to-head context when the history contains enough matches.
- The importer reads all competitions returned by the connected Sportmonks account for the fixture window; men's, women's and U21 competitions are categorized where identifiable. Actual worldwide coverage is limited by the account's enabled leagues and the provider's data availability. The coverage audit reports the real number of enabled leagues and fixtures; it does not claim unsupported competitions.
- GitHub Actions expects the private SPORTMONKS_API_TOKEN repository secret.
- The probability engine applies only version-matched, training-only calibration from the latest chronological backtest before checking market thresholds. Missing or stale calibration is explicitly marked and does not enable a market.
- The model remains experimental and unvalidated until independent holdout approval passes. No market is represented as an approved betting tip before that gate passes.
- The allocator compares the four currently implemented markets for each fixture and assigns at most one highest-probability qualifying market; fixtures with no qualifying market remain NO BET. The other eight catalogue markets remain display-only until independently modelled and validated. It never duplicates a fixture across market sections.
- Team to Score is treated as one market and chooses the higher-probability home or away scoring side.
- Duplicate rows are grouped by normalized kickoff + home-team + away-team identity, regardless of missing or conflicting competition metadata or differing provider IDs; provider ID is a fallback only when match identity is incomplete.
- Daily accumulator generation remains disabled until independent back-testing, calibration and bookmaker-odds integration are complete. The 3–4 combined-odds target is not a reason to force selections.

See API_SETUP.md for setup instructions.

## Android daily data updates
The Android package keeps a bundled snapshot for offline fallback, but it fetches the latest model approval, backtest, fixtures, provider status and predictions from the verified GitHub Pages data bundle when online. GitHub Pages rebuilds the chronological evidence and predictions on each deployment; the Android dashboard accepts remote data only when the release manifest hashes and model version match, and falls back to the bundled snapshot if the remote bundle is unavailable. Stale or unverified provider data remains NO BET.

## Publish the dashboard
GitHub Pages must be enabled with Settings → Pages → Build and deployment → Source: GitHub Actions. Dashboard URL: https://lmsozinho89-bit.github.io/Vitangi-bet-intelligence/
