"""Safe Sportmonks historical-window fallback helpers."""
from datetime import timedelta
import urllib.error


def fetch_history_window(fetch_window, *, today, window_end, requested_days, fallback_days):
    """Fetch the requested history atomically, retrying a full fallback only on HTTP 403.

    The first attempt's partial pages/chunks are owned by fetch_window and are
    never returned when it raises. The fallback starts at its own full-window
    boundary, so a late 403 cannot silently produce a truncated history set.
    """
    requested_start = today - timedelta(days=requested_days)
    try:
        return fetch_window(requested_start, window_end), requested_days, requested_start
    except urllib.error.HTTPError as exc:
        if exc.code != 403 or requested_days <= fallback_days:
            raise
        fallback_start = today - timedelta(days=fallback_days)
        fallback_items = fetch_window(fallback_start, window_end)
        return fallback_items, fallback_days, fallback_start
