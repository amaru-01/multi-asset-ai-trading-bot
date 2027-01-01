"""Tests for the trend strategy (execution/trend_strategy.py) and its replay."""

import os
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import run_execution as rx  # noqa: E402
from alpaca.trading.enums import OrderSide  # noqa: E402
from execution import trend_strategy as ts  # noqa: E402
from research import trend_replay  # noqa: E402

ENV_NAMES = {
    ts.TREND_ASSETS_ENV, ts.TREND_STRATEGY_DAYS_ENV, "ALPACA_PAPER", "BUY_ASSETS",
    "TREND_FILTER_DAYS",
}


def asset(ticker):
    return next(a for a in config.ASSETS if a["ticker"] == ticker)


def env(**values):
    base = {k: v for k, v in os.environ.items() if k not in ENV_NAMES}
    base.update(values)
    return mock.patch.dict(os.environ, base, clear=True)


def dated(values, last_bar=None):
    """Closes on a daily index whose newest bar is `last_bar` (default: yesterday, UTC)."""
    last_bar = last_bar or (datetime.now(timezone.utc).date() - timedelta(days=1))
    index = pd.date_range(end=pd.Timestamp(last_bar), periods=len(values), freq="D")
    return pd.Series(np.asarray(values, dtype=float), index=index)


def rising(n=60):
    return dated(np.linspace(100, 160, n))


def falling(n=60):
    return dated(np.linspace(160, 100, n))


def near_average(offset, n=50):
    """49 closes at 100 then one at 100 * (1 + offset): a close `offset` off a ~100 average."""
    return dated([100.0] * (n - 1) + [100.0 * (1 + offset)])


class EnabledTests(unittest.TestCase):
    def test_off_by_default(self):
        with env():
            self.assertFalse(any(ts.trend_strategy_enabled(a) for a in config.ASSETS))

    def test_listed_crypto_is_enabled(self):
        with env(**{ts.TREND_ASSETS_ENV: " btc-usd , ETH "}):
            self.assertTrue(ts.trend_strategy_enabled(asset("BTC-USD")))
            self.assertTrue(ts.trend_strategy_enabled(asset("ETH-USD")))
            self.assertFalse(ts.trend_strategy_enabled(asset("SPY")))

    def test_spy_is_never_enabled(self):
        with env(**{ts.TREND_ASSETS_ENV: "SPY,BTC-USD"}):
            self.assertFalse(ts.trend_strategy_enabled(asset("SPY")))
            self.assertTrue(ts.trend_strategy_enabled(asset("BTC-USD")))

    def test_live_mode_turns_it_off(self):
        with env(**{ts.TREND_ASSETS_ENV: "BTC-USD", "ALPACA_PAPER": "false"}):
            self.assertFalse(ts.trend_strategy_enabled(asset("BTC-USD")))

    def test_config_warnings(self):
        with env(**{ts.TREND_ASSETS_ENV: "SPY,DOGE,BTC-USD"}), self.assertLogs(
            "multi_asset_trading_bot", level="INFO"
        ) as logs:
            ts.warn_trend_strategy_config(config.ASSETS)
        text = "\n".join(logs.output)
        self.assertIn("DOGE", text)
        self.assertIn("crypto only", text)
        self.assertIn("['BTC-USD']", text)


class DaysTests(unittest.TestCase):
    def test_default_is_50(self):
        with env():
            self.assertEqual(ts.trend_strategy_days(), 50)

    def test_valid_value(self):
        with env(**{ts.TREND_STRATEGY_DAYS_ENV: "100"}):
            self.assertEqual(ts.trend_strategy_days(), 100)

    def test_bad_values_fall_back_to_50(self):
        for bad in ("abc", "1", "0", "5000", "50.5"):
            with env(**{ts.TREND_STRATEGY_DAYS_ENV: bad}):
                self.assertEqual(ts.trend_strategy_days(), 50, bad)


class DecisionTests(unittest.TestCase):
    def test_flat_uptrend_buys(self):
        self.assertEqual(ts.trend_decision(rising(), 50, holding=False)[0], ts.BUY)

    def test_flat_downtrend_waits(self):
        self.assertEqual(ts.trend_decision(falling(), 50, holding=False)[0], ts.WAIT)

    def test_held_uptrend_holds(self):
        self.assertEqual(ts.trend_decision(rising(), 50, holding=True)[0], ts.HOLD)

    def test_held_downtrend_exits(self):
        action, detail = ts.trend_decision(falling(), 50, holding=True)
        self.assertEqual(action, ts.EXIT)
        self.assertIn("50-day average", detail)

    def test_close_equal_to_average_is_inside_the_band(self):
        flat = pd.Series([5.0] * 50)
        self.assertEqual(ts.trend_decision(flat, 50, holding=False)[0], ts.WAIT)
        self.assertEqual(ts.trend_decision(flat, 50, holding=True)[0], ts.HOLD)

    def test_band_default_is_one_percent_from_config(self):
        self.assertEqual(config.TREND_BAND_PCT, 0.01)

    def test_short_history_raises_instead_of_trading(self):
        with self.assertRaises(ValueError):
            ts.trend_decision(rising(10), 50, holding=True)


class BandTests(unittest.TestCase):
    """Buy at >= +1% over the average, sell at <= -1% under it, hold in between."""

    # The last close is part of the average, so its distance from the average is a bit
    # smaller than `offset`; ratio() gives the real distance.
    def ratio(self, closes):
        return closes.iloc[-1] / closes.tail(50).mean() - 1

    def test_buy_just_inside_band_waits(self):
        closes = near_average(0.0100)  # ~ +0.98% over its own mean
        self.assertLess(self.ratio(closes), 0.01)
        self.assertEqual(ts.trend_decision(closes, 50, holding=False)[0], ts.WAIT)

    def test_buy_clearly_outside_band_buys(self):
        closes = near_average(0.0200)
        self.assertGreater(self.ratio(closes), 0.01)
        self.assertEqual(ts.trend_decision(closes, 50, holding=False)[0], ts.BUY)

    def test_the_eth_case_of_015_percent_over_does_not_buy(self):
        closes = near_average(0.0015 * 50 / 49)  # ~ +0.15% over the mean
        self.assertAlmostEqual(self.ratio(closes), 0.0015, places=4)
        self.assertEqual(ts.trend_decision(closes, 50, holding=False)[0], ts.WAIT)

    def test_entry_edge_is_inclusive(self):
        # Average 100, last close 125: exactly 25% over (exact in floating point).
        closes = dated([75.0, 125.0])
        self.assertEqual(ts.trend_decision(closes, 2, holding=False, band=0.25)[0], ts.BUY)

    def test_held_position_inside_band_is_kept(self):
        for offset in (0.0015, 0.0, -0.005):
            closes = near_average(offset)
            self.assertEqual(ts.trend_decision(closes, 50, holding=True)[0], ts.HOLD, offset)

    def test_held_position_exits_only_below_band(self):
        closes = near_average(-0.0300)
        self.assertLess(self.ratio(closes), -0.01)
        self.assertEqual(ts.trend_decision(closes, 50, holding=True)[0], ts.EXIT)
        closes = near_average(-0.0100)  # ~ -0.98% under its mean: still inside
        self.assertGreater(self.ratio(closes), -0.01)
        self.assertEqual(ts.trend_decision(closes, 50, holding=True)[0], ts.HOLD)

    def test_exit_edge_is_inclusive(self):
        closes = dated([125.0, 75.0])
        self.assertEqual(ts.trend_decision(closes, 2, holding=True, band=0.25)[0], ts.EXIT)

    def test_zero_band_is_the_old_rule(self):
        self.assertEqual(ts.trend_decision(near_average(0.0005), 50, False, band=0.0)[0], ts.BUY)
        self.assertEqual(ts.trend_decision(near_average(-0.0005), 50, True, band=0.0)[0], ts.EXIT)
        flat = dated([5.0] * 50)
        self.assertEqual(ts.trend_decision(flat, 50, False, band=0.0)[0], ts.WAIT)
        self.assertEqual(ts.trend_decision(flat, 50, True, band=0.0)[0], ts.EXIT)

    def test_detail_reports_the_band(self):
        self.assertIn("band 1.00%", ts.trend_decision(rising(), 50, holding=False)[1])


class FreshnessTests(unittest.TestCase):
    NOW = datetime(2027, 1, 1, 9, 0, tzinfo=timezone.utc)  # the 9 AM run on Jan 1

    def fresh(self, last_bar, now=None):
        return ts.latest_bar_is_current(dated([1.0] * 5, last_bar), now or self.NOW)[0]

    def test_yesterdays_bar_is_current(self):
        self.assertTrue(self.fresh(datetime(2026, 12, 31).date()))

    def test_two_day_old_bar_is_stale(self):
        # Jan 1, 9 AM UTC, Yahoo has Dec 30 but not Dec 31 yet: the bug that bought ETH.
        self.assertFalse(self.fresh(datetime(2026, 12, 30).date()))

    def test_stale_reason_names_the_missing_day(self):
        _, detail = ts.latest_bar_is_current(dated([1.0] * 5, datetime(2026, 12, 30).date()), self.NOW)
        self.assertIn("2026-12-30", detail)
        self.assertIn("2026-12-31", detail)

    def test_bar_turns_current_once_yahoo_posts_it(self):
        self.assertFalse(self.fresh(datetime(2026, 12, 30).date(), self.NOW))
        self.assertTrue(self.fresh(datetime(2026, 12, 31).date(), self.NOW))

    def test_midnight_utc_rollover(self):
        late = datetime(2026, 12, 31, 23, 59, tzinfo=timezone.utc)
        self.assertTrue(self.fresh(datetime(2026, 12, 30).date(), late))
        just_after = datetime(2027, 1, 1, 0, 1, tzinfo=timezone.utc)
        self.assertFalse(self.fresh(datetime(2026, 12, 30).date(), just_after))

    def test_non_utc_now_is_converted(self):
        eastern = datetime(2026, 12, 31, 20, 0, tzinfo=timezone(timedelta(hours=-5)))  # = Jan 1 01:00 UTC
        self.assertFalse(self.fresh(datetime(2026, 12, 30).date(), eastern))
        self.assertTrue(self.fresh(datetime(2026, 12, 31).date(), eastern))

    def test_undated_series_fails_closed(self):
        self.assertFalse(ts.latest_bar_is_current(pd.Series([1.0, 2.0, 3.0]), self.NOW)[0])

    def test_empty_series_fails_closed(self):
        self.assertFalse(ts.latest_bar_is_current(pd.Series([], dtype=float), self.NOW)[0])


class ExecuteTrendAssetTests(unittest.TestCase):
    """execute_trend_asset with the broker, prices and Telegram mocked."""

    def patch(self, name, **kwargs):
        patcher = mock.patch.object(ts, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def setUp(self):
        env_patch = env()
        env_patch.start()
        self.addCleanup(env_patch.stop)
        self.position = None
        self.recent_sell = None
        self.m = {
            "get_latest_features": self.patch("get_latest_features", return_value=(None, 100.0, 4.0)),
            "close_if_stop_hit": self.patch("close_if_stop_hit", return_value=False),
            "fetch_closes": self.patch("fetch_closes", return_value=rising()),
            "get_open_position": self.patch(
                "get_open_position", side_effect=lambda client, symbol: self.position
            ),
            "get_open_orders": self.patch("get_open_orders", return_value=[]),
            "get_recent_filled_order": self.patch(
                "get_recent_filled_order",
                side_effect=lambda client, symbol, side, hours: (
                    self.recent_sell if side == OrderSide.SELL else None
                ),
            ),
            "cancel_open_orders": self.patch("cancel_open_orders", return_value=False),
            "close_position_if_open": self.patch("close_position_if_open", return_value=True),
            "send_telegram_message": self.patch("send_telegram_message"),
        }
        self.value_patch = mock.patch(
            "execution.sizing.get_position_value", return_value=0.0
        )
        self.value_patch.start()
        self.addCleanup(self.value_patch.stop)
        orders_patch = mock.patch("execution.orders.send_telegram_message")
        self.order_message = orders_patch.start()
        self.addCleanup(orders_patch.stop)
        self.status_patch = mock.patch(
            "execution.gates.buying_blocked", return_value=(True, "model blocked")
        )
        self.blocked = self.status_patch.start()
        self.addCleanup(self.status_patch.stop)
        self.client = mock.Mock()
        self.client.submit_order.return_value = mock.Mock(id="ord-1", status="accepted")
        self.client.get_account.return_value = mock.Mock(buying_power="9000")

    def run_asset(self, ticker="BTC-USD", halt=None, equity=10000.0, buying_power=10000.0):
        ts.execute_trend_asset(asset(ticker), self.client, equity, buying_power, halt)

    def stale(self, values):
        return dated(values, datetime.now(timezone.utc).date() - timedelta(days=2))

    def test_stale_data_blocks_a_buy(self):
        self.m["fetch_closes"].return_value = self.stale(np.linspace(100, 160, 60))
        self.run_asset()
        self.client.submit_order.assert_not_called()

    def test_stale_data_blocks_an_exit(self):
        self.position = mock.Mock()
        self.m["fetch_closes"].return_value = self.stale(np.linspace(160, 100, 60))
        self.run_asset()
        self.m["cancel_open_orders"].assert_not_called()
        self.m["close_position_if_open"].assert_not_called()

    def test_stale_data_still_runs_the_stop_loss_first(self):
        self.m["fetch_closes"].return_value = self.stale(np.linspace(100, 160, 60))
        self.run_asset()
        self.m["close_if_stop_hit"].assert_called_once()

    def test_stale_data_is_not_a_failed_run(self):
        self.m["fetch_closes"].return_value = self.stale(np.linspace(100, 160, 60))
        with self.assertLogs("multi_asset_trading_bot", level="WARNING") as logs:
            self.run_asset()  # must not raise
        self.assertIn("not in yet", "\n".join(logs.output))

    def test_position_inside_band_is_not_force_sold(self):
        # An ETH position opened 0.15% over the average: price is still inside the band.
        self.position = mock.Mock()
        self.m["fetch_closes"].return_value = near_average(0.0015)
        self.run_asset()
        self.m["close_position_if_open"].assert_not_called()
        self.client.submit_order.assert_not_called()

    def test_small_uptrend_inside_band_does_not_buy(self):
        self.m["fetch_closes"].return_value = near_average(0.0015)
        self.run_asset()
        self.client.submit_order.assert_not_called()

    def test_held_position_below_band_exits(self):
        self.position = mock.Mock()
        self.m["fetch_closes"].return_value = near_average(-0.03)
        self.run_asset()
        self.m["close_position_if_open"].assert_called_once()

    def test_uptrend_without_position_buys(self):
        self.run_asset()
        self.client.submit_order.assert_called_once()
        request = self.client.submit_order.call_args.args[0]
        self.assertEqual(request.side, OrderSide.BUY)
        self.assertEqual(request.symbol, "BTC/USD")
        # 1% risk / (ATR 4 / price 100) = $2,500, under the 25% cap of $2,500.
        self.assertAlmostEqual(float(request.notional), 2500.0)
        message = self.order_message.call_args.args[0]
        self.assertIn("Trend rule (50-day)", message)

    def test_size_is_capped_at_quarter_of_equity(self):
        self.m["get_latest_features"].return_value = (None, 100.0, 2.0)
        self.run_asset()
        self.assertAlmostEqual(float(self.client.submit_order.call_args.args[0].notional), 2500.0)

    def test_model_status_block_does_not_apply(self):
        self.run_asset()
        self.client.submit_order.assert_called_once()
        self.blocked.assert_not_called()

    def test_downtrend_without_position_does_nothing(self):
        self.m["fetch_closes"].return_value = falling()
        self.run_asset()
        self.client.submit_order.assert_not_called()
        self.m["close_position_if_open"].assert_not_called()

    def test_held_uptrend_keeps_the_position(self):
        self.position = mock.Mock()
        self.run_asset()
        self.client.submit_order.assert_not_called()
        self.m["close_position_if_open"].assert_not_called()

    def test_held_downtrend_exits(self):
        self.position = mock.Mock()
        self.m["fetch_closes"].return_value = falling()
        self.run_asset()
        self.m["cancel_open_orders"].assert_called_once()
        self.m["close_position_if_open"].assert_called_once()
        self.client.submit_order.assert_not_called()
        self.assertIn("TREND EXIT", self.m["send_telegram_message"].call_args.args[0])

    def test_halt_blocks_entry_but_not_exit(self):
        self.run_asset(halt="kill switch active")
        self.client.submit_order.assert_not_called()
        self.position = mock.Mock()
        self.m["fetch_closes"].return_value = falling()
        self.run_asset(halt="kill switch active")
        self.m["close_position_if_open"].assert_called_once()

    def test_stop_hit_returns_before_the_trend_check(self):
        self.m["close_if_stop_hit"].return_value = True
        self.run_asset()
        self.m["fetch_closes"].assert_not_called()
        self.client.submit_order.assert_not_called()

    def test_cooldown_after_a_sell_blocks_entry(self):
        self.recent_sell = mock.Mock(id="sell-1", filled_at="now")
        self.run_asset()
        self.client.submit_order.assert_not_called()
        hours = [c.args[3] for c in self.m["get_recent_filled_order"].call_args_list]
        self.assertEqual(hours, [ts.TREND_COOLDOWN_HOURS])

    def test_pending_order_blocks_entry(self):
        self.m["get_open_orders"].return_value = [mock.Mock()]
        self.run_asset()
        self.client.submit_order.assert_not_called()

    def test_price_failure_raises_and_trades_nothing(self):
        self.position = mock.Mock()
        self.m["fetch_closes"].side_effect = RuntimeError("no data")
        with self.assertRaises(RuntimeError):
            self.run_asset()
        self.m["close_position_if_open"].assert_not_called()
        self.client.submit_order.assert_not_called()

    def test_short_history_trades_nothing(self):
        self.position = mock.Mock()
        self.m["fetch_closes"].return_value = falling(10)
        with self.assertRaises(ValueError):
            self.run_asset()
        self.m["close_position_if_open"].assert_not_called()


class RoutingTests(unittest.TestCase):
    """run_execution sends listed crypto to the trend rule and the rest to models."""

    def setUp(self):
        self.client = mock.Mock()
        self.client.get_account.return_value = mock.Mock(equity="10000", buying_power="10000")
        patches = {
            "load_trading_model": mock.patch.object(rx, "load_trading_model"),
            "execute_asset": mock.patch.object(rx, "execute_asset"),
            "execute_trend_asset": mock.patch.object(rx, "execute_trend_asset"),
        }
        self.m = {}
        for name, patcher in patches.items():
            self.m[name] = patcher.start()
            self.addCleanup(patcher.stop)

    def model_tickers(self):
        return [c.args[0]["ticker"] for c in self.m["execute_asset"].call_args_list]

    def trend_tickers(self):
        return [c.args[0]["ticker"] for c in self.m["execute_trend_asset"].call_args_list]

    def test_unset_uses_models_for_everything(self):
        with env():
            rx._process_assets(config.ASSETS, self.client, None, None)
        self.assertEqual(self.trend_tickers(), [])
        self.assertEqual(self.model_tickers(), ["SPY", "BTC-USD", "ETH-USD"])

    def test_listed_crypto_skips_the_model(self):
        with env(**{ts.TREND_ASSETS_ENV: "BTC-USD,ETH-USD"}):
            failed = rx._process_assets(config.ASSETS, self.client, None, None)
        self.assertFalse(failed)
        self.assertEqual(self.trend_tickers(), ["BTC-USD", "ETH-USD"])
        self.assertEqual(self.model_tickers(), ["SPY"])
        loaded = [c.args[1] for c in self.m["load_trading_model"].call_args_list]
        self.assertEqual(loaded, ["SPY"])

    def test_halt_reason_reaches_the_trend_rule(self):
        with env(**{ts.TREND_ASSETS_ENV: "BTC-USD"}):
            rx._process_assets([asset("BTC-USD")], self.client, None, "halted")
        self.assertEqual(self.m["execute_trend_asset"].call_args.args[4], "halted")

    def test_live_mode_keeps_models(self):
        with env(**{ts.TREND_ASSETS_ENV: "BTC-USD", "ALPACA_PAPER": "false"}):
            rx._process_assets([asset("BTC-USD")], self.client, None, None)
        self.assertEqual(self.trend_tickers(), [])
        self.assertEqual(self.model_tickers(), ["BTC-USD"])

    def test_trend_failure_is_reported_and_others_still_run(self):
        self.m["execute_trend_asset"].side_effect = RuntimeError("boom")
        with env(**{ts.TREND_ASSETS_ENV: "BTC-USD"}):
            failed = rx._process_assets(config.ASSETS, self.client, None, None)
        self.assertTrue(failed)
        self.assertEqual(self.model_tickers(), ["SPY", "ETH-USD"])


def ohlc(closes, start="2024-01-01"):
    closes = np.asarray(closes, dtype=float)
    index = pd.date_range(start, periods=len(closes), freq="D")
    opens = np.concatenate(([closes[0]], closes[:-1]))
    return pd.DataFrame(
        {
            "open": opens,
            "high": np.maximum(opens, closes) * 1.005,
            "low": np.minimum(opens, closes) * 0.995,
            "close": closes,
        },
        index=index,
    )


class ReplayTests(unittest.TestCase):
    def test_rise_then_fall_is_one_winning_trend_exit(self):
        prices = np.concatenate((np.linspace(100, 200, 120), np.linspace(200, 150, 60)))
        result = trend_replay.replay(ohlc(prices), days=50, cost=0.0)
        self.assertEqual(result["trades"], 1)
        self.assertEqual(result["trend_exits"], 1)
        self.assertEqual(result["stop_exits"], 0)
        self.assertGreater(result["total_return"], 0.3)

    def test_steady_decline_never_trades(self):
        result = trend_replay.replay(ohlc(np.linspace(200, 100, 150)), days=50)
        self.assertEqual(result["trades"], 0)
        self.assertEqual(result["total_return"], 0.0)

    def test_gap_down_hits_the_stop(self):
        prices = np.concatenate((np.linspace(100, 150, 80), [100.0], np.full(5, 100.0)))
        result = trend_replay.replay(ohlc(prices), days=50, cost=0.0)
        self.assertEqual(result["stop_exits"], 1)
        self.assertLess(result["mean_net"], 0.0)

    def test_cost_is_charged_per_round_trip(self):
        prices = np.concatenate((np.linspace(100, 200, 120), np.linspace(200, 150, 60)))
        free = trend_replay.replay(ohlc(prices), days=50, cost=0.0)
        paid = trend_replay.replay(ohlc(prices), days=50, cost=0.01)
        self.assertAlmostEqual(free["mean_net"] - paid["mean_net"], 0.01)


class WorkflowTests(unittest.TestCase):
    def test_trading_workflow_passes_the_variables(self):
        text = (Path(config.PROJECT_ROOT) / ".github/workflows/trading_bot.yml").read_text()
        self.assertIn("TREND_STRATEGY_ASSETS: ${{ vars.TREND_STRATEGY_ASSETS }}", text)
        self.assertIn("TREND_STRATEGY_DAYS: ${{ vars.TREND_STRATEGY_DAYS }}", text)


if __name__ == "__main__":
    unittest.main()
