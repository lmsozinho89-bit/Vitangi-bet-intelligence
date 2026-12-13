# VBI live data setup — Sportmonks

VITANGI uses Sportmonks Football API v3. API-Football is retired from the live-data integration.

## One-time secret setup

1. Open this GitHub repository and go to Settings → Secrets and variables → Actions.
2. Create a repository secret named exactly SPORTMONKS_API_TOKEN.
3. Paste the raw token into the secret value and save it. Do not paste a token from API-Football or an unrelated RapidAPI key. Do not add quotation marks. The importer accepts either the raw token or a value prefixed with "Bearer ", but the raw token is preferred. Never put the token in source code or send it in chat.
4. Open Actions → Refresh VBI football fixtures → Run workflow.
5. If the run reports "HTTP 401" or "Invalid token provided", the secret exists but Sportmonks rejects its value. Sign in to MySportmonks, open API → Tokens, create/copy a current Football API token, then replace the value of the existing SPORTMONKS_API_TOKEN secret. Do not create a differently named secret.

If SPORTMONKS_API_TOKEN already exists, do not create it again. The importer requests fixtures from the previous 85 days through 14 days ahead, including participants, league, state and scores, and follows pagination. The core fixture request is unchanged so optional analysis features cannot interrupt the working feed. Completed results and upcoming fixtures are stored separately.

## Coverage and safeguards

Coverage depends on the leagues and historical data in the Sportmonks subscription. VITANGI currently targets a minimum of 15 enabled competitions and keeps a worldwide expansion watchlist in `data/league_expansion_targets.json`. The current account audit is the source of truth for enabled leagues. To add more, select the desired leagues in MySportmonks or change the subscription; a code change cannot grant subscription access. The importer excludes Under-18 and Under-19 competitions. Under-21, women's and amateur competitions are included when returned by Sportmonks. Existing data is preserved if a provider request fails or returns malformed data. Missing history produces NO BET. Predictions remain experimental and unvalidated; odds are never invented.

\n## Advanced match data\n\nAfter the core fixture refresh succeeds, VITANGI makes a separate, best-effort enrichment request for up to four upcoming fixtures using Sportmonks fixture includes: separate best-effort groups for `statistics;lineups`, `xGFixture`, `expectedLineups`, `sidelined`, and `prematchNews`. These are documented fixture includes. If an include is unavailable to the account, rate-limited or returns an error, the core fixtures/history still refresh and the dashboard marks that data as unavailable. The model does not invent xG, injury, lineup or odds data.\n