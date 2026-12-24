# VBI live data setup — Sportmonks

VITANGI uses Sportmonks Football API v3. API-Football is retired from the live-data integration.

## One-time secret setup

1. Open this GitHub repository and go to Settings → Secrets and variables → Actions.
2. Create a repository secret named exactly `SPORTMONKS_API_TOKEN`.
3. Paste the raw Football API token into the secret value. Do not paste an API-Football or unrelated RapidAPI key. Never put the token in source code or send it in chat. The importer also accepts a copied value prefixed with `Bearer `, but the raw token is preferred.
4. Open Actions → Refresh VBI football fixtures → Run workflow.
5. If the run reports HTTP 401 or "Invalid token provided", replace the value of the existing `SPORTMONKS_API_TOKEN` secret with a current Football API token from MySportmonks → API → Tokens. Do not create a differently named secret.

If the secret already exists, do not create it again.

## What the importer requests

The importer fetches Sportmonks fixtures from the configured historical lookback (730 days by default) through 14 days ahead. If the extended historical window is denied with HTTP 403, it retries with 365 days so the upcoming feed can still refresh. It requests participants, league/country, season, state and scores, follows pagination, and writes completed results and upcoming fixtures separately.

A successful fixture refresh and a successful subscription-availability audit are distinct checks:
- Fixture-feed health means usable fixtures and completed results were retrieved and safely saved.
- Subscription coverage is verified only when the Football-scoped `/v3/football/leagues` audit succeeds and returns identifiable enabled football leagues.
- Every league returned by that successful account audit counts as current-plan coverage. The six leagues currently returned by the account audit are valid complete coverage of the current subscription; a league with no fixture in the next 14 days is not considered inaccessible.
- Fifteen leagues is an expansion target for a future subscription upgrade, not a minimum for declaring the current subscription audit complete. Code cannot grant access to leagues not enabled by Sportmonks.
- An unavailable or empty league audit must remain UNVERIFIED; it must never be treated as complete coverage.

## Competition eligibility

The importer excludes Under-18 and Under-19 competitions. Under-21, women's and amateur competitions are eligible when returned by Sportmonks and correctly classified. Unknown competition types must fail closed for model calibration; they must not borrow another competition type's calibration.

## Data safety and NO BET behavior

Existing fixture/history snapshots are preserved when provider requests fail, responses are malformed, or the returned history is unexpectedly empty or too small. HTTP 429 is treated as a temporary rate limit and downstream prediction generation is skipped. Missing, stale, or insufficient history means NO BET. The model must not invent fixtures, results, odds, xG, injuries or lineups. A successful provider refresh does not approve a prediction market.

## Optional match enrichment

After the core feed succeeds, the importer makes separate best-effort requests for up to 12 upcoming fixtures, selected round-robin across competitions. It audits statistics/lineups, xG, expected lineups, sidelined players and prematch news separately. Some includes may be unavailable under the current account plan (HTTP 403); those fields remain unavailable rather than being filled with invented values or treated as zero. Enrichment failure must not interrupt the core fixture/history feed. The coverage report records feature-level availability and provider errors.

## Independent market validation

The twelve launch markets are assessed independently using chronological holdout evidence. Each market must meet its own probability threshold, minimum training and holdout sample requirements, positive Brier skill, calibration-error limits and the 95% Wilson lower confidence bound. Evidence for a helper/diagnostic market cannot qualify a launch market. Market eligibility for independent human review is not approval or activation. No market is activated without independent human sign-off, and any market that fails its gates remains NO BET.
