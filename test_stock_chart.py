import unittest

import pandas as pd

from stock_chart import detect_pattern_events, normalize_ticker


class StockChartTests(unittest.TestCase):
    def test_normalize_ticker(self):
        self.assertEqual(normalize_ticker(" sonacoms.ns "), "SONACOMS.NS")

    def test_normalize_ticker_rejects_shell_characters(self):
        with self.assertRaises(ValueError):
            normalize_ticker("AAPL; echo bad")

    def test_detect_pattern_events_returns_timestamped_events(self):
        rows = []
        for index in range(160):
            if index < 80:
                low, high, close, volume = 80.0, 120.0, 100.0, 1000
            elif index < 120:
                low, high, close, volume = 90.0, 115.0, 105.0, 900
            else:
                low, high, close, volume = 100.0, 112.0, 110.0, 300
            rows.append((high, low, close, volume))
        prices = pd.DataFrame(
            rows,
            columns=["High", "Low", "Close", "Volume"],
            index=pd.bdate_range("2025-01-01", periods=160),
        )

        events = detect_pattern_events(prices)

        self.assertTrue(any(name == "VCP" for _, name, _ in events))


if __name__ == "__main__":
    unittest.main()

