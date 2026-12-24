import sys
import unittest
import urllib.error
from datetime import date

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from history_window import fetch_history_window


class HistoricalWindowFallbackTests(unittest.TestCase):
    def test_late_403_discards_partial_extended_attempt_and_restarts_full_fallback(self):
        today = date(2026, 12, 24)
        end = date(2027, 1, 7)
        calls = []

        def fetch_window(start, finish):
            calls.append((start, finish))
            if len(calls) == 1:
                # Simulate earlier 99-day chunks having returned data before a
                # later chunk is denied. Raising means no partial list escapes.
                partial_extended_rows = [{"id": "partial-extended"}]
                self.assertEqual(partial_extended_rows[0]["id"], "partial-extended")
                raise urllib.error.HTTPError("https://provider.invalid", 403, "Forbidden", {}, None)
            return [{"id": "complete-fallback"}]

        rows, effective_days, effective_start = fetch_history_window(
            fetch_window, today=today, window_end=end,
            requested_days=1095, fallback_days=730,
        )

        self.assertEqual(rows, [{"id": "complete-fallback"}])
        self.assertEqual(effective_days, 730)
        self.assertEqual(effective_start, date(2024, 12, 24))
        self.assertEqual(calls, [
            (date(2023, 12, 25), end),
            (date(2024, 12, 24), end),
        ])

    def test_non_403_provider_error_does_not_trigger_fallback(self):
        today = date(2026, 12, 24)
        calls = []

        def fetch_window(start, finish):
            calls.append((start, finish))
            raise urllib.error.HTTPError("https://provider.invalid", 429, "Rate limited", {}, None)

        with self.assertRaises(urllib.error.HTTPError) as raised:
            fetch_history_window(
                fetch_window, today=today, window_end=today,
                requested_days=1095, fallback_days=730,
            )
        self.assertEqual(raised.exception.code, 429)
        self.assertEqual(len(calls), 1)

    def test_403_when_already_on_fallback_window_is_not_retried(self):
        today = date(2026, 12, 24)
        calls = []

        def fetch_window(start, finish):
            calls.append((start, finish))
            raise urllib.error.HTTPError("https://provider.invalid", 403, "Forbidden", {}, None)

        with self.assertRaises(urllib.error.HTTPError):
            fetch_history_window(
                fetch_window, today=today, window_end=today,
                requested_days=730, fallback_days=730,
            )
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
