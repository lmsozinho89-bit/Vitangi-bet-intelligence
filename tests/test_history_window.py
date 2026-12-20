import unittest
import urllib.error
from datetime import date, timedelta
from unittest.mock import Mock

from scripts.history_window import fetch_history_with_fallback


class HistoryWindowFallbackTests(unittest.TestCase):
    def setUp(self):
        self.today = date(2026, 12, 18)
        self.end = self.today + timedelta(days=14)

    def http_error(self, code):
        return urllib.error.HTTPError(
            "https://api.sportmonks.test/fixtures", code, "provider error", {}, None
        )

    def test_requested_window_smaller_than_fallback_is_rejected_before_fetch(self):
        fetch = Mock(return_value=[])
        with self.assertRaises(ValueError):
            fetch_history_with_fallback(fetch, self.today, self.end, 365, 730)
        fetch.assert_not_called()

    def test_four_year_window_is_used_when_provider_accepts_it(self):
        fetch = Mock(return_value=[{"id": 1}])
        rows, effective = fetch_history_with_fallback(
            fetch, self.today, self.end, 1460, 730
        )
        self.assertEqual(rows, [{"id": 1}])
        self.assertEqual(effective, 1460)
        fetch.assert_called_once_with(self.today - timedelta(days=1460), self.end)

    def test_http_403_retries_exactly_two_year_window(self):
        fetch = Mock(side_effect=[self.http_error(403), [{"id": 2}]])
        rows, effective = fetch_history_with_fallback(
            fetch, self.today, self.end, 1460, 730
        )
        self.assertEqual(rows, [{"id": 2}])
        self.assertEqual(effective, 730)
        self.assertEqual(fetch.call_args_list[0].args, (
            self.today - timedelta(days=1460), self.end
        ))
        self.assertEqual(fetch.call_args_list[1].args, (
            self.today - timedelta(days=730), self.end
        ))

    def test_non_403_provider_error_is_not_hidden_by_fallback(self):
        fetch = Mock(side_effect=self.http_error(429))
        with self.assertRaises(urllib.error.HTTPError) as raised:
            fetch_history_with_fallback(fetch, self.today, self.end, 1460, 730)
        self.assertEqual(raised.exception.code, 429)
        fetch.assert_called_once()

    def test_403_on_fallback_window_propagates_without_another_retry(self):
        fetch = Mock(side_effect=self.http_error(403))
        with self.assertRaises(urllib.error.HTTPError):
            fetch_history_with_fallback(fetch, self.today, self.end, 730, 730)
        fetch.assert_called_once()

    def test_failed_fallback_propagates_and_returns_no_partial_history(self):
        fetch = Mock(side_effect=[self.http_error(403), self.http_error(500)])
        with self.assertRaises(urllib.error.HTTPError) as raised:
            fetch_history_with_fallback(fetch, self.today, self.end, 1460, 730)
        self.assertEqual(raised.exception.code, 500)
        self.assertEqual(fetch.call_count, 2)


if __name__ == "__main__":
    unittest.main()
