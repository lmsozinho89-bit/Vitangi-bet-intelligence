# VBI live data setup

The dashboard is connected to a scheduled API-Football fixture importer.

## One-time setup

1. Create a free API-Football account at https://www.api-football.com/ and copy the API key from your dashboard.
2. In this GitHub repository, open **Settings → Secrets and variables → Actions**.
3. Select **New repository secret**.
4. Set the name to exactly `API_FOOTBALL_KEY`.
5. Paste the API key into the Secret field and save. Do not put the key in a source file or send it in chat.
6. Open **Actions → Refresh VBI football fixtures → Run workflow** to start the first import.

The scheduled workflow checks today's and tomorrow's fixtures (two date requests) and attempts to retrieve completed results for up to 30 upcoming league-season combinations (up to 32 requests total). The free plan blocks the API's `last` parameter, so VBI uses league-season fixture queries instead. Whether the account can access completed season fixtures is verified by the workflow response; unsupported league-season requests are recorded as errors and result in NO BET rather than fabricated history.

## Worldwide coverage

The importer requests fixtures by date without restricting the country or league, so it can include competitions worldwide when API-Football provides them on the account's plan. It is not limited to South Africa. Provider coverage varies by country, competition, season and subscription; worldwide intent does not guarantee complete coverage. The dashboard's competition-type labels are best-effort classifications.

## Data and safety notes

- The importer stores upcoming fixtures and yesterday's completed results separately; it does not invent odds or probabilities.
- Historical depth depends on the provider's access to league-season fixtures. The probability engine returns NO BET when it cannot obtain enough completed matches.
- Under-18 and Under-19 competitions are excluded when their competition names identify those age groups.
- Competition type labels are best-effort labels based on competition names. Confirm each competition's actual coverage before relying on it.
- Provider coverage and statistics vary by league, season and fixture. A listed competition does not guarantee every data field is available.
- VBI uses market-specific minimums: Over 1.5 Goals 80%+, Team to Score 80%+, Both Teams to Score 75%+, and Straight Win 75%+. Other markets remain disabled for selections until their individual thresholds are confirmed.
- These thresholds are selection rules, not guarantees. Probability modelling and validation are a separate development milestone.
