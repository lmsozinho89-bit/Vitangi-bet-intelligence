"""Testable, fail-closed history-window selection for Sportmonks refreshes."""
from datetime import timedelta
import urllib.error


def fetch_history_with_fallback(fetch_window, today, end_date, requested_days, fallback_days):
    """Fetch the requested history window, falling back only on HTTP 403.

    Returns (fixtures, effective_lookback_days). Provider errors other than
    HTTP 403 propagate unchanged, so callers can preserve their last good data.
    """
    if requested_days < fallback_days:
        raise ValueError("requested_days must be at least fallback_days")
    requested_start = today - timedelta(days=requested_days)
    try:
        return fetch_window(requested_start, end_date), requested_days
    except urllib.error.HTTPError as exc:
        if exc.code != 403 or requested_days <= fallback_days:
            raise
    fallback_start = today - timedelta(days=fallback_days)
    return fetch_window(fallback_start, end_date), fallback_days
