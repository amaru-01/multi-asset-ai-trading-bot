"""Tests for the optional trend filter."""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from execution import gates, trend  # noqa: E402


def asset(ticker):
    return next(a for a in config.ASSETS if a["ticker"] == ticker)


def env(**values):
    base = {k: v for k, v in os.environ.items() if k != trend.TREND_DAYS_ENV}
    base.update(values)
    return mock.patch.dict(os.environ, base, clear=True)


def series(values):
    return pd.Series(values, dtype=float)


class TrendDaysTests(unittest.TestCase):
    def test_off_by_default(self):
        with env():
            self.assertEqual(trend.trend_filter_days(), 0)

    def test_valid_value(self):
        with env(**{trend.TREND_DAYS_ENV: " 50 "}):
            self.assertEqual(trend.trend_filter_days(), 50)

    def test_bad_values_turn_it_off(self):
        for bad in ("abc", "1", "0", "-5", "5000", "50.5"):
            with env(**{trend.TREND_DAYS_ENV: bad}):
                self.assertEqual(trend.trend_filter_days(), 0, bad)


class TrendOkTests(unittest.TestCase):
    def test_above_average_passes(self):
        ok, _ = trend.trend_ok(series([1, 2, 3, 4, 5]), 5)
        self.assertTrue(ok)

    def test_below_average_fails(self):
        ok, detail = trend.trend_ok(series([5, 4, 3, 2, 1]), 5)
        self.assertFalse(ok)
        self.assertIn("5-day average", detail)

    def test_equal_to_average_fails(self):
        ok, _ = trend.trend_ok(series([2, 2, 2, 2]), 4)
        self.assertFalse(ok)

    def test_not_enough_history_fails_closed(self):
        ok, detail = trend.trend_ok(series([1, 2, 3]), 50)
        self.assertFalse(ok)
        self.assertIn("need 50", detail)

    def test_only_the_last_n_closes_count(self):
        ok, _ = trend.trend_ok(series([100, 100, 1, 2, 3]), 3)
        self.assertTrue(ok)


class TrendBlockedTests(unittest.TestCase):
    def test_disabled_never_fetches(self):
        with env(), mock.patch.object(trend, "fetch_closes") as fetch:
            self.assertEqual(trend.trend_blocked(asset("BTC-USD")), (False, ""))
            fetch.assert_not_called()

    def test_stock_is_ignored(self):
        with env(**{trend.TREND_DAYS_ENV: "5"}), mock.patch.object(
            trend, "fetch_closes"
        ) as fetch:
            self.assertEqual(trend.trend_blocked(asset("SPY")), (False, ""))
            fetch.assert_not_called()

    def test_downtrend_blocks(self):
        with env(**{trend.TREND_DAYS_ENV: "5"}), mock.patch.object(
            trend, "fetch_closes", return_value=series([5, 4, 3, 2, 1])
        ):
            blocked, reason = trend.trend_blocked(asset("BTC-USD"))
        self.assertTrue(blocked)
        self.assertIn("downtrend", reason)

    def test_uptrend_allows(self):
        with env(**{trend.TREND_DAYS_ENV: "5"}), mock.patch.object(
            trend, "fetch_closes", return_value=series([1, 2, 3, 4, 5])
        ):
            self.assertEqual(trend.trend_blocked(asset("BTC-USD")), (False, ""))

    def test_data_failure_fails_closed(self):
        with env(**{trend.TREND_DAYS_ENV: "5"}), mock.patch.object(
            trend, "fetch_closes", side_effect=RuntimeError("no data")
        ):
            blocked, reason = trend.trend_blocked(asset("BTC-USD"))
        self.assertTrue(blocked)
        self.assertIn("unavailable", reason)


class EntryGateTests(unittest.TestCase):
    """The trend check runs last and can veto an entry the other gates allowed."""

    def _run(self, blocked):
        with mock.patch.object(gates, "_switches_allow_entry", return_value=True), \
                mock.patch.object(gates, "_order_checks_pass", return_value=True), \
                mock.patch.object(gates, "trend_blocked", return_value=blocked):
            return gates.entry_allowed(asset("BTC-USD"), mock.Mock(), mock.Mock(), {}, None)

    def test_trend_veto(self):
        self.assertFalse(self._run((True, "downtrend")))

    def test_trend_clear(self):
        self.assertTrue(self._run((False, "")))

    def test_earlier_gate_failure_skips_trend_fetch(self):
        with mock.patch.object(gates, "_switches_allow_entry", return_value=False), \
                mock.patch.object(gates, "trend_blocked") as check:
            self.assertFalse(
                gates.entry_allowed(asset("BTC-USD"), mock.Mock(), mock.Mock(), {}, None)
            )
            check.assert_not_called()


if __name__ == "__main__":
    unittest.main()
