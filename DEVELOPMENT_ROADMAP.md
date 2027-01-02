# VBI corrected engineering roadmap

**Status date:** 24 December 2026  
**Branch:** `engineering/corrected-development-roadmap`  
**Purpose:** Set the correct delivery order for Vitangi Bet Intelligence (VBI). This roadmap does not approve any betting market or change live model behaviour.

## Executive decision

VBI must be engineered in dependency order: trustworthy data and coverage → deterministic data pipeline → correct market definitions and model evidence → independent validation and human approval → bookmaker odds and slip construction → dashboard polish and release.

Do not optimise for the number of picks, the 3.00–4.00 combined-odds target, or the 10-odds product while the model is unapproved. A NO BET result is correct when evidence is missing or a market fails its gate.

## Verified baseline from the repository

The latest inspected committed data snapshot reports:

- Sportmonks refresh status: `HEALTHY`, last successful refresh 23 December 2026.
- 57 upcoming fixtures and 2,215 historical fixtures in the prediction snapshot.
- Six enabled competitions, five with fixtures in the requested window; the configured coverage target is 15 (gap: nine).
- Optional enrichment is partial: sidelined and lineups were available in the sampled set; xG, expected lineups and pre-match news returned HTTP 403 for the sampled fixtures. Missing optional data must remain unavailable, never be converted to zero.
- Model approval is `NOT_APPROVED`; activation configuration has an empty `approvedMarkets` list.
- The approval report shows Over 1.5 failing equal-frequency calibration diagnostics; Team to Score fails the independent away-side evidence gate; BTTS and Straight Win lack the required qualifying sample/evidence.
- The 07:00 South Africa-time scheduled refresh is configured in GitHub Actions.
- The dashboard is a static GitHub Pages/PWA application.

These are snapshot facts, not a guarantee that the provider or workflow is healthy at the time this document is read. Re-check the latest run and refreshed artifacts before each release.

## Priority 0 — reconcile the market contract (release blocker)

There is a real consistency issue to resolve before expanding markets:

- `scripts/model_approval.py` currently requires `under_4_5`.
- The inspected `scripts/backtest.py` market list and outcome calculation do not include `under_4_5`.
- The saved `data/model_approval.json` required-market list does not match the current approval code.
- The README describes four currently automated decision markets, while other code and the approval gate refer to a different market set.

Create one canonical market registry used by the UI, probability engine, backtest, approval report and allocator. For every market define: stable ID, event/outcome, eligible selection side, minimum probability, required input data, sample unit, calibration/validation rules, and UI state.

Do not silently infer a threshold where the owner has not set one. Preserve the owner's stated gates:
- Over 1.5: 80% minimum.
- Team to Score: 80% minimum, with home and away evidence assessed separately.
- BTTS: 75% minimum.
- Straight Win: 75% minimum.
- Under 4.5: 80% minimum.
- Over 2.5: 75% minimum.
- Double Chance: 80% minimum.

For the remaining catalogue markets, record the threshold as awaiting an explicit product decision rather than inventing one. A probability threshold is necessary but never sufficient for approval.

**Acceptance criteria**
- One source of truth for all 12 market definitions and threshold metadata.
- Backtest outcomes, prediction outputs, approval report and dashboard all agree on the same IDs.
- Automated consistency test fails if a market is declared required but has no prediction and outcome implementation.
- Regenerated approval artefacts identify their code/model version and source-data hash.
- No market activates as a side effect of changing the registry.

## Priority 1 — data reliability and competition coverage

1. Keep Sportmonks Football API v3 as the sole fixture/results provider unless a deliberate provider migration is approved.
2. Verify the current scheduled and manual refresh runs; test missing, rejected, expired and rate-limited token paths without printing credentials.
3. Keep the last known-good fixtures/history snapshot when a provider call fails or returns malformed/partial data.
4. Audit fixture identity, kickoff timezone, competition ID, team IDs, score finality, duplicate handling and pagination.
5. Expand from the six currently enabled competitions toward the 15-competition target through the Sportmonks account/subscription. Code cannot unlock provider entitlements.
6. Include men's, women's, amateur and U21 competitions only when exposed by the account and supported by usable data; exclude U18 and U19.
7. Keep enrichment optional and non-blocking. Track availability separately for statistics, xG, lineups, expected lineups, sidelined players and news.

**Acceptance criteria**
- Repeated refreshes are idempotent and preserve historical data.
- Provider errors are visible and do not erase a good snapshot.
- Coverage reports distinguish enabled leagues, leagues with fixtures, leagues with history and markets with enough evidence.
- No claim of worldwide coverage unless the audited feed actually supports it.

## Priority 2 — prediction and calibration validity

1. Freeze a reproducible dataset snapshot and model version for each evaluation.
2. Use chronological walk-forward evaluation with strict prevention of future-data leakage.
3. Keep training, calibration and final holdout data separate; never tune against the final holdout.
4. Evaluate each market independently, including home/away Team-to-Score sides independently.
5. Report Brier score, Brier skill against a suitable baseline, log loss, reliability diagrams, equal-frequency calibration error, calibration gap, sample sizes and confidence intervals.
6. Add league/competition and season breakdowns; do not pool unlike competitions to conceal weak segments.
7. Add drift monitoring and a defined process for model rollback.
8. Do not present raw model estimates as validated probabilities or guarantees.

**Acceptance criteria**
- A reproducible backtest can be regenerated from the recorded source snapshot, code revision and model version.
- Every approval metric comes from untouched chronological holdout observations.
- Market approval fails closed on missing, stale, sparse or malformed evidence.
- Human approval is explicit, version-matched and market-specific.

## Priority 3 — implement and validate all 12 markets

The owner’s catalogue is:
1. Over 1.5 Goals
2. Over 2.5 Goals
3. Under 2.5 Goals
4. Under 3.5 Goals
5. Under 4.5 Goals
6. BTTS Yes
7. BTTS No
8. Home Team to Score
9. Away Team to Score
10. Home Win
11. Away Win
12. Draw
13. Double Chance

**Product clarification:** the current written catalogue contains 13 named outcomes if BTTS Yes/No and home/away Team to Score are counted separately. Engineering must resolve whether Double Chance is one selectable market with three outcomes (1X, X2, 12), and whether the product truly intends 12 or 13 selectable outcomes, before final registry implementation. Do not silently drop or merge an outcome.

Build each market end-to-end: event definition → probability calculation → backtest outcome → calibration → approval evidence → allocator → dashboard presentation. Markets remain disabled until their own evidence and reviewer gates pass.

## Priority 4 — bookmaker odds and disciplined slip builder

- Integrate a lawful, reliable bookmaker-odds source with timestamp, bookmaker, market mapping and freshness checks.
- Never infer or fabricate odds from probability.
- Compare the model probability with implied market probability only after accounting for overround and market mapping.
- Detect stale, missing or mismatched prices and exclude them.
- Keep the Daily Safe Tips 3.00–4.00 combined decimal-odds target as a non-binding target, never a quota.
- Keep the Daily 10-odds product separate and disabled until its own validation and risk controls are ready.
- Do not duplicate a fixture in a slip; explain correlation and combined-risk limitations.

## Priority 5 — dashboard, observability and mobile experience

Keep the green-and-gold identity. Improve the dashboard after the data and model states are truthful.

Required sections:
- Daily Safe Tips (3.00–4.00 target, clearly allowed to return NO BET).
- Over 1.5 / Over 2.5 / Under 4.5.
- Daily 10 Odds (locked until approved).
- Team to Score.
- Best Straight Win.
- Best Double Chance.
- Match search, league/country filters, fixture detail and analysis evidence.
- System Health, Coverage Audit, Model Approval, Odds Feed and Match Testing.

Make status labels unambiguous:
- **Fixtures loaded** = number of provider fixtures fetched.
- **Matches analysed/tested** = number actually evaluated by the model and test suite, with date range and market coverage.
- **Model approval** = approved/not approved, with failed gates.
- **Provider health** = latest successful refresh time and current error.
- **Coverage** = actual enabled competitions, not a target presented as achieved.

**Acceptance criteria**
- Dashboard never shows a green/healthy model status merely because the provider feed is healthy.
- Empty, stale and unavailable states are visibly different from zero.
- Mobile layout, PWA manifest, icons, offline cache and GitHub Pages deployment pass automated checks.

## Priority 6 — release gates and operating routine

Required release gates, in order:
1. Python unit and regression tests pass.
2. JavaScript allocation and dashboard tests pass.
3. Data refresh and schema-integrity checks pass.
4. Backtest and calibration artefacts are current and reproducible.
5. Market-specific holdout evidence passes.
6. Human reviewer approves the exact model version and markets.
7. Odds feed and slip builder pass price freshness and mapping checks.
8. Pages/PWA smoke test passes on desktop and Android.

The 07:00 South Africa-time refresh is configured. It is a data refresh schedule, not proof that a human-reviewed daily betting slip will always exist. If any gate fails, show the reason and return NO BET rather than publishing forced selections.

## Immediate engineering sequence

1. Resolve the market-count and market-registry discrepancy.
2. Add a regression test that catches approval/backtest/prediction market mismatches.
3. Fix Under 4.5 end-to-end in probability, outcomes, backtest and approval evidence.
4. Rebuild and inspect approval artefacts from the current source data; do not activate markets.
5. Diagnose Over 1.5 calibration by probability band and league; improve only on training/calibration data, then re-test on untouched holdout.
6. Improve independent home/away Team-to-Score evidence and build enough valid away-side sample.
7. Repair BTTS and Straight Win evidence/calibration rather than lowering gates to make them pass.
8. Expand the Sportmonks competition entitlement and verify coverage.
9. Complete odds integration, then finish the daily slip workflow.
10. Polish the dashboard status indicators and Android/PWA release after the above gates are reliable.

## Non-negotiable safeguards

- No guaranteed-win language.
- No forced selections to reach odds or pick-count targets.
- No market activation by code change alone.
- No fabricated fixtures, results, xG, injuries, lineups or odds.
- No mixing training and holdout data.
- No U18 or U19 competitions.
- Never expose the Sportmonks token in source code, logs or chat.
