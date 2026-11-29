"""Unit tests for canslim_scanner. No network access: all data is faked."""

import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import canslim_scanner as cs


def make_history(n=300, start=100.0, end=200.0, volume=1_000_000):
    dates = pd.bdate_range(end="2026-11-27", periods=n)
    close = np.linspace(start, end, n)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(n, volume, dtype=float),
        },
        index=dates,
    )


class FakeTicker:
    def __init__(self, quarterly_eps, annual_eps, history):
        self.quarterly_income_stmt = pd.DataFrame(
            [quarterly_eps], index=["Diluted EPS"]
        )
        self.income_stmt = pd.DataFrame([annual_eps], index=["Diluted EPS"])
        self._history = history
        self.info = {
            "longName": "Fake Corp",
            "sector": "Technology",
            "industry": "Software",
            "heldPercentInstitutions": 0.8,
        }

    def history(self, period="2y"):
        return self._history


class TestPctChange(unittest.TestCase):
    def test_positive_base(self):
        self.assertAlmostEqual(cs._pct_change(125.0, 100.0), 25.0)

    def test_negative_base_not_growth(self):
        self.assertIsNone(cs._pct_change(-0.5, -1.0))

    def test_zero_base(self):
        self.assertIsNone(cs._pct_change(1.0, 0.0))


class TestCheckC(unittest.TestCase):
    def test_config_override_is_honored(self):
        ticker = FakeTicker([1.22, 1.0, 1.0, 1.0, 1.0], [2.0, 1.5, 1.2, 1.0], make_history())
        self.assertFalse(cs.check_C(ticker)["score"])  # 22% < default 25%
        cfg = {**cs.CONFIG, "C_min_eps_growth": 20.0}
        self.assertTrue(cs.check_C(ticker, cfg)["score"])

    def test_improving_from_loss_does_not_pass(self):
        ticker = FakeTicker([-0.5, 0.1, 0.1, 0.1, -1.0], [2.0, 1.5, 1.2, 1.0], make_history())
        result = cs.check_C(ticker)
        self.assertFalse(result["score"])
        self.assertIn("not counted", result["detail"])


class TestCheckA(unittest.TestCase):
    def test_negative_eps_window_fails(self):
        ticker = FakeTicker([1.5, 1.0, 1.0, 1.0, 1.0], [2.0, 1.5, -0.5, 1.0], make_history())
        self.assertFalse(cs.check_A(ticker)["score"])

    def test_steady_growth_passes(self):
        ticker = FakeTicker([1.5, 1.0, 1.0, 1.0, 1.0], [2.197, 1.69, 1.3, 1.0], make_history())
        self.assertTrue(cs.check_A(ticker)["score"])


class TestCheckN(unittest.TestCase):
    def test_uses_intraday_high(self):
        hist = make_history(n=300, start=100.0, end=100.0)
        hist.loc[hist.index[200], "High"] = 120.0  # spike only in High, inside the 252-day window
        result = cs.check_N(hist)
        self.assertFalse(result["score"])  # 16.7% below the 120 high
        self.assertAlmostEqual(result["value"], 16.7, places=1)


class TestCheckS(unittest.TestCase):
    def test_recent_window_only(self):
        n = 200
        dates = pd.bdate_range(end="2026-11-27", periods=n)
        close = np.concatenate([np.linspace(200, 100, 150), np.linspace(101, 150, 50)])
        volume = np.concatenate([np.full(150, 1000.0), np.full(50, 2000.0)])
        hist = pd.DataFrame(
            {"Open": close, "High": close, "Low": close, "Close": close, "Volume": volume},
            index=dates,
        )
        # Full-history ratio would fail (old down-volume dominates);
        # the recent 50 days are all accumulation.
        self.assertTrue(cs.check_S(hist)["score"])


class TestCheckL(unittest.TestCase):
    def test_small_universe_uses_spread_basis(self):
        result = cs.check_L(make_history(), make_history(end=120.0), universe_perfs=[1.0, 2.0, 3.0])
        self.assertIn("spread vs SPY", result["detail"])

    def test_large_universe_uses_percentile(self):
        perfs = list(np.linspace(-20, 20, 25))
        result = cs.check_L(make_history(), make_history(end=120.0), universe_perfs=perfs)
        self.assertIn("percentile", result["detail"])


class TestCheckM(unittest.TestCase):
    def _spy(self, ftd_day=None):
        n = 90
        dates = pd.bdate_range(end="2026-11-27", periods=n)
        close = np.linspace(120, 100, 61).tolist()  # decline to low at idx 60
        close += [100.5, 101.0, 101.5, 102.0, 102.5, 103.0, 103.5, 104.0, 104.5, 105.0]
        close += list(np.linspace(105.5, 115, n - len(close)))
        volume = np.full(n, 1_000_000.0)
        if ftd_day is not None:
            close[ftd_day] = close[ftd_day - 1] * 1.02  # +2% day
            volume[ftd_day] = 2_000_000.0
        return pd.DataFrame(
            {"Open": close, "High": close, "Low": close, "Close": close, "Volume": volume},
            index=dates,
        )

    def test_ftd_on_attempt_day_4(self):
        result = cs.check_M(self._spy(ftd_day=64))
        self.assertTrue(result["ftd"])

    def test_strong_day_before_low_is_not_ftd(self):
        result = cs.check_M(self._spy(ftd_day=10))
        self.assertFalse(result["ftd"])


class TestScannerScoring(unittest.TestCase):
    def test_i_is_not_counted_in_passes(self):
        hist = make_history()
        spy_hist = make_history(end=120.0)
        fake = FakeTicker([1.5, 1.0, 1.0, 1.0, 1.0], [2.197, 1.69, 1.3, 1.0], hist)
        scanner = cs.CANSLIMScanner()
        with mock.patch.object(cs.yf, "Ticker", return_value=fake), mock.patch.object(
            scanner, "_get_spy_data", return_value=(None, spy_hist)
        ):
            out = scanner.scan_one("FAKE")
        self.assertEqual(out["total"], 6)
        self.assertLessEqual(out["passes"], 6)
        self.assertTrue(out["I"]["score"])  # informational, shown but not counted

    def test_empty_results_dataframe_and_csv(self):
        scanner = cs.CANSLIMScanner()
        df = scanner.to_dataframe([])
        self.assertIn("Symbol", df.columns)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "empty.csv")
            scanner.export_csv([], path)
            self.assertTrue(os.path.exists(path))


class TestUniverses(unittest.TestCase):
    def test_normalize_ticker(self):
        self.assertEqual(cs._normalize_ticker("BRK.B"), "BRK-B")
        self.assertEqual(cs._normalize_ticker(" aapl "), "AAPL")

    def test_growth_universe(self):
        universe = cs.get_universe("growth")
        self.assertEqual(universe, cs.GROWTH_MIDCAPS)
        self.assertEqual(len(universe), len(set(universe)))

    def test_sp500_universe_dedupes(self):
        with mock.patch.object(cs, "get_sp500_tickers", return_value=["AAPL", "NVDA", "ZZZZ"]):
            universe = cs.get_universe("sp500")
        self.assertIn("ZZZZ", universe)
        self.assertEqual(universe.count("NVDA"), 1)

    def test_unknown_universe_raises(self):
        with self.assertRaises(ValueError):
            cs.get_universe("nope")


if __name__ == "__main__":
    unittest.main()
