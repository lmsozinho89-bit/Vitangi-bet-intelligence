# VBI live data setup — Sportmonks

VITANGI uses Sportmonks Football API v3. API-Football is retired from the live-data integration.

## One-time secret setup

1. Open this GitHub repository and go to Settings → Secrets and variables → Actions.
2. Create a repository secret named exactly SPORTMONKS_API_TOKEN.
3. Paste your Sportmonks API token into the secret value and save it. Never put the token in source code or send it in chat.
4. Open Actions → Refresh VBI football fixtures → Run workflow.

If SPORTMONKS_API_TOKEN already exists, do not create it again. The importer requests fixtures from the previous 90 days through tomorrow, including participants, league, state and scores, and follows pagination. Completed results and upcoming fixtures are stored separately.

## Coverage and safeguards

Coverage depends on the leagues and historical data in the Sportmonks subscription. The importer excludes Under-18 and Under-19 competitions. Under-21, women's and amateur competitions are included when returned by Sportmonks. Existing data is preserved if a provider request fails or returns malformed data. Missing history produces NO BET. Predictions remain experimental and unvalidated; odds are never invented.

