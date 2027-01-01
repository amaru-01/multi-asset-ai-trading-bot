"""Trend strategy: a full entry and exit rule for crypto that replaces the ML model.

Off by default. Set TREND_STRATEGY_ASSETS (locally, or as a repository variable on
GitHub Actions) to a comma-separated list such as "BTC-USD,ETH-USD". For each listed
asset the bot then ignores its model and trades this rule on completed daily closes:

- Entry: no position, and the latest close is at least TREND_BAND_PCT (config.py,
  1%) above its TREND_STRATEGY_DAYS-day average (default 50).
- Stop: the existing 1.5 ATR stop-loss (execution/risk.py), checked on every trading
  run and by the frequent --risk-only check.
- Exit: the latest close is at least TREND_BAND_PCT below the average. Inside the band
  an open position is simply held, so a position opened before the band existed is not
  force-sold just because price sits between the average and the lower edge.
- Fresh data only: no trend buy or sell unless the newest daily bar is yesterday's
  (UTC). Yahoo posts each day's crypto close hours after midnight UTC, and until it
  does the newest bar is two days old. The run then does nothing (the stop-loss still
  runs) and the next run tries again.

Limits, on purpose:
- Crypto only. A stock such as SPY in the list is ignored with a warning.
- Paper only. With ALPACA_PAPER=false the listed assets fall back to their model.
- For a listed asset this variable is its buy switch: BUY_ASSETS, the config
  "buying_enabled" flag and Model/model_status.json judge the ML model, which this
  rule does not use. Every other asset keeps those gates unchanged.
- TRADING_HALTED and the daily-loss circuit breaker still stop new entries.
- After any sell (stop, trend exit or manual close) the asset is not bought again for
  TREND_COOLDOWN_HOURS, so a stop is not followed by a same-day re-entry.
"""

import logging
import os
from datetime import datetime, timedelta, timezone
from html import escape

import pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide

from config import ASSETS, TREND_BAND_PCT
from notifications.telegram import send_telegram_message

from .broker import (
    cancel_open_orders,
    close_position_if_open,
    get_open_orders,
    get_open_position,
    get_recent_filled_order,
)
from .market_data import get_latest_features
from .mode import is_paper_mode, mode_label
from .orders import build_order, submit_and_notify
from .risk import close_if_stop_hit
from .sizing import size_position
from .trend import MAX_TREND_DAYS, fetch_closes

logger = logging.getLogger("multi_asset_trading_bot")

TREND_ASSETS_ENV = "TREND_STRATEGY_ASSETS"
TREND_STRATEGY_DAYS_ENV = "TREND_STRATEGY_DAYS"
DEFAULT_TREND_STRATEGY_DAYS = 50
TREND_COOLDOWN_HOURS = 24

BUY = "BUY"
EXIT = "EXIT"
HOLD = "HOLD"
WAIT = "WAIT"


def _asset_names(asset: dict) -> set[str]:
    return {
        asset["ticker"].upper(),
        asset["symbol"].upper(),
        asset["alpaca_symbol"].upper(),
    }


def _listed_names() -> set[str]:
    raw = os.getenv(TREND_ASSETS_ENV, "").strip()
    return {item.strip().upper() for item in raw.split(",") if item.strip()}


def trend_strategy_enabled(asset: dict) -> bool:
    """Does the trend rule, not the model, trade this asset on this run?"""
    if asset.get("type") != "crypto" or not is_paper_mode():
        return False
    return bool(_listed_names() & _asset_names(asset))


def trend_strategy_days() -> int:
    """Moving-average length for the trend rule (default 50)."""
    raw = os.getenv(TREND_STRATEGY_DAYS_ENV, "").strip()
    if not raw:
        return DEFAULT_TREND_STRATEGY_DAYS
    try:
        days = int(raw)
    except ValueError:
        days = 0
    if not 2 <= days <= MAX_TREND_DAYS:
        logger.warning(
            "Ignoring %s=%r, must be a whole number 2-%d (using %d)",
            TREND_STRATEGY_DAYS_ENV,
            raw,
            MAX_TREND_DAYS,
            DEFAULT_TREND_STRATEGY_DAYS,
        )
        return DEFAULT_TREND_STRATEGY_DAYS
    return days


def warn_trend_strategy_config(assets: list[dict]) -> None:
    """Log which assets the trend rule trades, and why listed names are ignored."""
    listed = _listed_names()
    if not listed:
        return
    known = set().union(*(_asset_names(asset) for asset in ASSETS))
    unknown = sorted(name for name in listed if name not in known)
    if unknown:
        logger.warning("%s names no configured asset: %s", TREND_ASSETS_ENV, unknown)
    stocks = sorted(
        asset["ticker"] for asset in ASSETS
        if asset.get("type") != "crypto" and listed & _asset_names(asset)
    )
    if stocks:
        logger.warning(
            "%s ignores %s: the trend rule is for crypto only", TREND_ASSETS_ENV, stocks
        )
    if not is_paper_mode():
        logger.warning(
            "%s is set but the bot is in LIVE mode; the trend rule only runs on paper, "
            "so every asset uses its model", TREND_ASSETS_ENV,
        )
        return
    logger.info(
        "Trend rule (%d-day) trades: %s",
        trend_strategy_days(),
        [a["ticker"] for a in assets if trend_strategy_enabled(a)] or "none",
    )


def latest_bar_is_current(
    closes: pd.Series, now: datetime | None = None
) -> tuple[bool, str]:
    """Is the newest close yesterday's (UTC) daily bar, i.e. the last one that is closed?

    Fails closed: an index that is not dates cannot be checked, so it counts as stale.
    """
    now = now or datetime.now(timezone.utc)
    expected = (now.astimezone(timezone.utc) - timedelta(days=1)).date()
    closes = pd.to_numeric(closes, errors="coerce").dropna()
    if closes.empty or not isinstance(closes.index, pd.DatetimeIndex):
        return False, "cannot read the date of the newest close"
    last = closes.index[-1]
    if last.tzinfo is not None:
        last = last.tz_convert("UTC").tz_localize(None)
    newest = last.date()
    if newest >= expected:
        return True, f"newest bar {newest}"
    return False, f"newest bar {newest}, waiting for {expected}"


def trend_decision(
    closes: pd.Series, days: int, holding: bool, band: float | None = None
) -> tuple[str, str]:
    """BUY, EXIT, HOLD or WAIT from completed daily closes.

    The average includes the latest close. BUY needs the close at least `band` above
    the average, EXIT at least `band` below it (`band` defaults to TREND_BAND_PCT);
    anything in between holds an open position and waits when flat. Raises ValueError
    with too little history, so a data problem never opens or closes a position.
    """
    band = TREND_BAND_PCT if band is None else band
    closes = pd.to_numeric(closes, errors="coerce").dropna()
    if len(closes) < days:
        raise ValueError(f"only {len(closes)} closes, need {days} for the trend average")
    last = float(closes.iloc[-1])
    average = float(closes.tail(days).mean())
    detail = (
        f"close {last:,.2f} vs {days}-day average {average:,.2f} "
        f"({last / average - 1:+.2%}, band {band:.2%})"
    )
    if holding:
        return (EXIT if last <= average * (1 - band) else HOLD), detail
    return (BUY if last > average and last >= average * (1 + band) else WAIT), detail


def _trend_entry_allowed(
    asset: dict, trading_client: TradingClient, halt_reason: str | None
) -> bool:
    """Halt, pending-order and post-exit cooldown checks for a trend entry."""
    ticker = asset["ticker"]
    if halt_reason:
        logger.warning("Skipping trend buy: entries halted ticker=%s reason=%s", ticker, halt_reason)
        return False
    if get_open_orders(trading_client, asset["alpaca_symbol"]):
        logger.warning("Skipping trend buy: order already pending ticker=%s", ticker)
        return False
    if TREND_COOLDOWN_HOURS > 0:
        recent_exit = get_recent_filled_order(
            trading_client, asset["alpaca_symbol"], OrderSide.SELL, TREND_COOLDOWN_HOURS
        )
        if recent_exit is not None:
            logger.info(
                "Skipping trend buy during cooldown ticker=%s last_exit_order=%s "
                "filled_at=%s cooldown_hours=%s",
                ticker,
                recent_exit.id,
                recent_exit.filled_at,
                TREND_COOLDOWN_HOURS,
            )
            return False
    return True


def _trend_exit(asset: dict, trading_client: TradingClient, detail: str) -> None:
    alpaca_symbol = asset["alpaca_symbol"]
    cancelled = cancel_open_orders(trading_client, alpaca_symbol)
    closed = close_position_if_open(trading_client, alpaca_symbol)
    logger.info(
        "Trend exit ticker=%s %s cancelled=%s closed=%s",
        asset["ticker"], detail, cancelled, closed,
    )
    if cancelled or closed:
        send_telegram_message(
            f"<b>TREND EXIT</b> [{mode_label()}]\n"
            f"<b>Symbol:</b> {escape(asset['ticker'])}\n"
            f"<b>Reason:</b> {escape(detail)}\n"
            f"<b>Pending orders:</b> {'Cancelled' if cancelled else 'None pending'}\n"
            f"<b>Position:</b> {'Close submitted' if closed else 'No open position'}"
        )


def execute_trend_asset(
    asset: dict,
    trading_client: TradingClient,
    equity: float,
    buying_power: float,
    halt_reason: str | None = None,
) -> None:
    """Stop-loss first, then the trend exit or entry for one crypto asset."""
    _, reference_price, current_atr = get_latest_features(
        asset["ticker"], asset["feature_columns"]
    )
    if close_if_stop_hit(asset, trading_client, reference_price, current_atr):
        return

    days = trend_strategy_days()
    holding = get_open_position(trading_client, asset["alpaca_symbol"]) is not None
    closes = fetch_closes(asset["ticker"])
    current, freshness = latest_bar_is_current(closes)
    if not current:
        logger.warning(
            "Trend rule skipped, daily bar not in yet ticker=%s %s", asset["ticker"], freshness
        )
        return
    action, detail = trend_decision(closes, days, holding)
    logger.info("Trend signal ticker=%s action=%s %s", asset["ticker"], action, detail)

    if action == EXIT:
        _trend_exit(asset, trading_client, detail)
        return
    if action != BUY or not _trend_entry_allowed(asset, trading_client, halt_reason):
        return

    allocation = size_position(
        asset, trading_client, None, {}, equity, buying_power, reference_price, current_atr
    )
    if allocation is None:
        return
    request, order_value, order_size = build_order(
        asset, allocation, reference_price, current_atr
    )
    submit_and_notify(
        asset, trading_client, request, order_value, order_size,
        f"Trend rule ({days}-day)", f"Uptrend: {detail}",
        reference_price, equity, buying_power,
    )
