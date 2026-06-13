import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from stock_screener import (
    _close_frame,
    _statement_values,
    FundamentalResult,
    add_fundamentals_to_results,
    calculate_rs_ranks,
    evaluate_patterns,
    evaluate_technical,
    load_technical_results,
    read_tickers,
)


class StockScreenerTests(unittest.TestCase):
    def test_rs_rank_orders_returns(self):
        index = pd.bdate_range("2025-01-01", periods=260)
        closes = pd.DataFrame(
            {
                "FAST": [100 + i for i in range(260)],
                "FLAT": [100.0] * 260,
                "SLOW": [100 - i * 0.1 for i in range(260)],
            },
            index=index,
        )

        returns, ranks = calculate_rs_ranks(closes)

        self.assertGreater(returns["FAST"], returns["FLAT"])
        self.assertGreater(ranks["FAST"], ranks["FLAT"])
        self.assertGreater(ranks["FLAT"], ranks["SLOW"])
        self.assertEqual(ranks["FAST"], 100.0)

    def test_strong_uptrend_passes_template(self):
        prices = pd.Series(
            [50 + i * 0.5 for i in range(300)],
            index=pd.bdate_range("2025-01-01", periods=300),
            dtype=float,
        )

        result = evaluate_technical(
            ticker="UP",
            prices=prices,
            rs_rank=95,
            return_12m=1.0,
            ma200_lookback=21,
        )

        self.assertIsNotNone(result)
        self.assertTrue(result.technical_pass)
        self.assertEqual(result.failure_reasons, "")

    def test_downtrend_reports_failures(self):
        prices = pd.Series(
            [300 - i * 0.5 for i in range(300)],
            index=pd.bdate_range("2025-01-01", periods=300),
            dtype=float,
        )

        result = evaluate_technical(
            ticker="DOWN",
            prices=prices,
            rs_rank=20,
            return_12m=-0.5,
            ma200_lookback=21,
        )

        self.assertIsNotNone(result)
        self.assertFalse(result.technical_pass)
        self.assertIn("MA200 is not rising", result.failure_reasons)
        self.assertIn("RS proxy is below 70", result.failure_reasons)

    def test_close_frame_handles_single_ticker(self):
        downloaded = pd.DataFrame(
            {"Open": [10.0], "Close": [11.0]},
            index=pd.to_datetime(["2026-01-01"]),
        )
        closes = _close_frame(downloaded, ["ABC"])
        self.assertEqual(list(closes.columns), ["ABC"])
        self.assertEqual(closes.iloc[0, 0], 11.0)

    def test_statement_values_handles_canonical_yfinance_rows(self):
        statement = pd.DataFrame(
            {
                pd.Timestamp("2025-12-31"): [120.0],
                pd.Timestamp("2026-03-31"): [150.0],
                pd.Timestamp("2025-09-30"): [100.0],
            },
            index=["TotalRevenue"],
        )

        values = _statement_values(
            statement, ("TotalRevenue", "Total Revenue"), count=3
        )

        self.assertEqual(values, [150.0, 120.0, 100.0])

    def test_read_tickers_ignores_utf8_bom_and_comments(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tickers.txt"
            path.write_text("\ufeff# universe\nRELIANCE.NS\n", encoding="utf-8")

            self.assertEqual(read_tickers(path), ["RELIANCE.NS"])

    def test_load_technical_results_parses_boolean_strings(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            path.write_text(
                "ticker,technical_pass\nRELIANCE.NS,True\nTCS.NS,False\n",
                encoding="utf-8",
            )

            results = load_technical_results(path)

            self.assertEqual(results["technical_pass"].tolist(), [True, False])

    def test_load_technical_results_requires_technical_columns(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            path.write_text("ticker\nRELIANCE.NS\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "technical_pass"):
                load_technical_results(path)

    @patch("stock_screener.evaluate_fundamentals")
    def test_fundamentals_only_checks_technical_passers(self, evaluate):
        evaluate.return_value = FundamentalResult(
            fundamental_score=3,
            fundamental_checks_available=5,
            fundamental_pass=True,
        )
        frame = pd.DataFrame(
            {
                "ticker": ["PASS.NS", "FAIL.NS"],
                "technical_pass": [True, False],
            }
        )

        results = add_fundamentals_to_results(frame, request_delay=0)

        evaluate.assert_called_once_with("PASS.NS")
        self.assertEqual(results["final_pass"].tolist(), [True, False])

    def test_vcp_detects_contracting_ranges_and_volume(self):
        rows = []
        for index in range(120):
            if index < 40:
                low, high, close, volume = 80.0, 120.0, 100.0, 1000
            elif index < 80:
                low, high, close, volume = 90.0, 115.0, 105.0, 900
            else:
                low, high, close, volume = 100.0, 112.0, 110.0, 800
            if index >= 100:
                volume = 300
            rows.append((high, low, close, volume))
        prices = pd.DataFrame(rows, columns=["High", "Low", "Close", "Volume"])

        result = evaluate_patterns(prices)

        self.assertTrue(result.vcp_candidate)
        self.assertLess(result.vcp_range_3, result.vcp_range_2)
        self.assertLess(result.vcp_volume_ratio, 0.7)

    def test_power_play_detects_doubling_then_tight_flag(self):
        rows = [(55.0, 50.0, 52.0, 1000)] * 60
        for index in range(40):
            low = 50.0 + index * 1.5
            rows.append((low + 5.0, low, low + 4.0, 2000))
        rows.extend([(110.0, 100.0, 106.0, 700)] * 20)
        prices = pd.DataFrame(rows, columns=["High", "Low", "Close", "Volume"])

        result = evaluate_patterns(prices)

        self.assertTrue(result.power_play_candidate)
        self.assertGreaterEqual(result.power_play_gain, 1.0)
        self.assertLessEqual(result.power_play_flag_correction, 0.20)


if __name__ == "__main__":
    unittest.main()
