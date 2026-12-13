# VBI live data setup

The dashboard is connected to a scheduled API-Football fixture importer.

## One-time setup

1. Create a free API-Football account at https://www.api-football.com/ and copy the API key from your dashboard.
2. In this GitHub repository, open **Settings → Secrets and variables → Actions**.
3. Select **New repository secret**.
4. Set the name to exactly `API_FOOTBALL_KEY`.
5. Paste the API key into the Secret field and save. Do not put the key in a source file or send it in chat.
6. Open **Actions → Refresh VBI football fixtures → Run workflow** to start the first import.

The scheduled workflow checks today and the next two days once daily (05:17 South African time). It makes up to three date requests plus up to 30 recent-history requests for teams in upcoming fixtures. This bounded daily workload is designed to stay below a 100-request daily allowance; actual provider limits and usage must still be checked in the account.

## Worldwide coverage

The importer requests fixtures by date without restricting the country or league, so it can include competitions worldwide when API-Football provides them on the account's plan. It is not limited to South Africa. Provider coverage varies by country, competition, season and subscription; worldwide intent does not guarantee complete coverage. The dashboard's competition-type labels are best-effort classifications.

## Data and safety notes

- The importer stores fixture metadata only; it does not invent odds or probabilities.
- Under-18 and Under-19 competitions are excluded when their competition names identify those age groups.
- Competition type labels are best-effort labels based on competition names. Confirm each competition's actual coverage before relying on it.
- Provider coverage and statistics vary by league, season and fixture. A listed competition does not guarantee every data field is available.
- VBI uses market-specific minimums: Over 1.5 Goals 80%+, Team to Score 80%+, Both Teams to Score 75%+, and Straight Win 75%+. Other markets remain disabled for selections until their individual thresholds are confirmed.
- These thresholds are selection rules, not guarantees. Probability modelling and validation are a separate development milestone.
