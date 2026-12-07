"""Optional trend filter: no NEW crypto positions while price is below its moving average.

Off by default. Set the TREND_FILTER_DAYS variable (locally, or as a repository variable
on GitHub Actions) to a moving-average length such as 50 to turn it on. It only affects
opening positions; stop-losses, HOLD cleanups and exits are never touched.

It fails closed: if it is on and the price history cannot be loaded, the buy is skipped.
"""

import logging
import os

import pandas as pd
import yfinance as yf

from features.pipeline import normalize_market_columns

from .market_data import drop_partial_bar

logger = logging.getLogger("multi_asset_trading_bot")

TREND_DAYS_ENV = "TREND_FILTER_DAYS"
MAX_TREND_DAYS = 400


def trend_filter_days() -> int:
    """Moving-average length in days, or 0 when the filter is off or misconfigured."""
    raw = os.getenv(TREND_DAYS_ENV, "").strip()
    if not raw:
        return 0
    try:
        days = int(raw)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r (trend filter off)", TREND_DAYS_ENV, raw)
        return 0
    if not 2 <= days <= MAX_TREND_DAYS:
        logger.warning(
            "Ignoring %s=%d, must be 2-%d (trend filter off)",
            TREND_DAYS_ENV,
            days,
            MAX_TREND_DAYS,
        )
        return 0
    return days


def trend_ok(closes: pd.Series, days: int) -> tuple[bool, str]:
    """Is the latest completed close above its `days`-day average (itself included)?"""
    closes = pd.to_numeric(closes, errors="coerce").dropna()
    if len(closes) < days:
        return False, f"only {len(closes)} closes, need {days} for the trend average"
    last = float(closes.iloc[-1])
    average = float(closes.tail(days).mean())
    detail = f"close {last:,.2f} vs {days}-day average {average:,.2f}"
    return last > average, detail


def fetch_closes(ticker: str) -> pd.Series:
    """Completed daily closes for `ticker` (today's forming bar is dropped)."""
    response = yf.download(
        ticker,
        period="2y",
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if response is None or response.empty:
        raise ValueError(f"yfinance returned no data for {ticker}")
    data = drop_partial_bar(normalize_market_columns(response), f"{ticker}-trend")
    return pd.to_numeric(data["Close"], errors="coerce").dropna()


def trend_blocked(asset: dict) -> tuple[bool, str]:
    """(blocked, reason) for opening a new position in `asset`. Crypto only."""
    days = trend_filter_days()
    if days == 0 or asset.get("type") != "crypto":
        return False, ""
    try:
        ok, detail = trend_ok(fetch_closes(asset["ticker"]), days)
    except Exception:
        logger.exception("Trend filter could not load prices ticker=%s", asset["ticker"])
        return True, "trend data unavailable (filter fails closed)"
    if ok:
        logger.info("Trend filter passed ticker=%s %s", asset["ticker"], detail)
        return False, ""
    return True, f"downtrend: {detail}"
