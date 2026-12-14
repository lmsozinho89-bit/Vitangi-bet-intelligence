"""Leakage-safe validation utilities for VITANGI Bet Intelligence.

This module is deliberately provider-agnostic: it consumes already-normalized
historical prediction rows and never makes network calls or changes the live
Sportmonks importer.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from math import isfinite
from typing import Any, Iterable

MARKET_THRESHOLDS = {
    "over_1_5": 0.80,
    "team_score": 0.80,
    "straight_win": 0.75,
    "btts": 0.75,
}
MIN_QUALIFIED_SAMPLES = 100


def _date(value: Any) -> datetime:
    if isinstance(value, datetime):
        result = value
    else:
        text = str(value or "").replace("Z", "+00:00")
        result = datetime.fromisoformat(text)
    if result.tzinfo is None:
        result = result.replace(tzinfo=timezone.utc)
    return result.astimezone(timezone.utc)


def eligible_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reject malformed rows and any prediction/data timestamp at or after kickoff."""
    result = []
    for row in rows:
        try:
            kickoff = _date(row["kickoff"])
            predicted_at = _date(row["predicted_at"])
            history_end = _date(row["history_end"])
            probability = float(row["probability"])
            outcome = int(row["outcome"])
            market = str(row["market"])
            if market not in MARKET_THRESHOLDS:
                continue
            if not isfinite(probability) or not 0 <= probability <= 1:
                continue
            if outcome not in (0, 1):
                continue
            if predicted_at >= kickoff or history_end >= kickoff:
                continue
            result.append({**row, "_kickoff": kickoff, "_probability": probability,
                           "_outcome": outcome})
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    return sorted(result, key=lambda x: x["_kickoff"])


def chronological_holdout(rows: Iterable[dict[str, Any]], train_fraction: float = 0.70
                          ) -> dict[str, Any]:
    """Split valid rows by time, never randomize; test rows are strictly later."""
    if not 0.5 <= train_fraction < 1:
        raise ValueError("train_fraction must be in [0.5, 1)")
    valid = eligible_rows(rows)
    if len(valid) < 2:
        return {"train": [], "test": [], "cutoff": None, "status": "INSUFFICIENT_HISTORY"}
    split = max(1, min(len(valid) - 1, int(len(valid) * train_fraction)))
    cutoff = valid[split - 1]["_kickoff"]
    train = valid[:split]
    test = [r for r in valid[split:] if r["_kickoff"] > cutoff]
    return {"train": train, "test": test, "cutoff": cutoff.isoformat(),
            "status": "READY" if test else "INSUFFICIENT_HOLDOUT"}


def score_market(rows: Iterable[dict[str, Any]], market: str) -> dict[str, Any]:
    """Compute Brier score, calibration gap and threshold hit rate."""
    selected = [r for r in eligible_rows(rows) if r["market"] == market]
    if not selected:
        return {"market": market, "observations": 0, "brier_score": None,
                "calibration_gap": None, "qualified": 0, "hit_rate": None,
                "status": "INSUFFICIENT_HISTORY"}
    probs = [r["_probability"] for r in selected]
    outcomes = [r["_outcome"] for r in selected]
    brier = sum((p-y) ** 2 for p, y in zip(probs, outcomes)) / len(selected)
    # Ten equal-width bins; weighted absolute difference between confidence
    # and observed frequency is the expected calibration error (ECE).
    ece = 0.0
    for index in range(10):
        bucket = [(p, y) for p, y in zip(probs, outcomes)
                  if index / 10 <= p < (index + 1) / 10
                  or (index == 9 and p == 1.0)]
        if bucket:
            confidence = sum(p for p, _ in bucket) / len(bucket)
            accuracy = sum(y for _, y in bucket) / len(bucket)
            ece += len(bucket) / len(selected) * abs(confidence - accuracy)
    threshold = MARKET_THRESHOLDS.get(market)
    qualified = [r for r in selected if r["_probability"] >= threshold] if threshold else []
    hit_rate = (sum(r["_outcome"] for r in qualified) / len(qualified)) if qualified else None
    return {
        "market": market, "observations": len(selected), "brier_score": round(brier, 6),
        "calibration_gap": round(ece, 6), "qualified": len(qualified),
        "hit_rate": round(hit_rate, 6) if hit_rate is not None else None,
        "threshold": threshold,
        "status": "READY_FOR_MANUAL_REVIEW" if len(qualified) >= MIN_QUALIFIED_SAMPLES
                  else "INSUFFICIENT_QUALIFIED_SAMPLES",
    }


def league_market_report(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Report each league/market independently; no cross-league pooling."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in eligible_rows(rows):
        grouped[(str(row.get("league") or "UNKNOWN"), row["market"])].append(row)
    return {
        f"{league}::{market}": score_market(group, market)
        for (league, market), group in sorted(grouped.items())
    }


def assign_exclusive_markets(predictions: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Place each fixture in at most one qualifying market, highest probability wins."""
    assigned: dict[str, list[dict[str, Any]]] = {key: [] for key in MARKET_THRESHOLDS}
    seen: set[str] = set()
    candidates = []
    for prediction in predictions:
        fixture_id = str(prediction.get("fixture_id") or "")
        if not fixture_id or fixture_id in seen:
            continue
        seen.add(fixture_id)
        markets = prediction.get("markets") or {}
        for market, threshold in MARKET_THRESHOLDS.items():
            value = markets.get(market)
            if not isinstance(value, dict):
                continue
            try:
                probability = float(value.get("probability"))
            except (TypeError, ValueError):
                continue
            if isfinite(probability) and threshold <= probability <= 1:
                candidates.append((fixture_id, market, probability, prediction))
    best: dict[str, tuple[str, float, dict[str, Any]]] = {}
    for fixture_id, market, probability, prediction in candidates:
        if fixture_id not in best or probability > best[fixture_id][1]:
            best[fixture_id] = (market, probability, prediction)
    for fixture_id, (market, probability, prediction) in best.items():
        assigned[market].append({**prediction, "assigned_market": market,
                                 "assigned_probability": probability})
    return assigned
