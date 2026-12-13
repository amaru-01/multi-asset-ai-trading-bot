"""Replay the live trend rule (execution/trend_strategy.py) bar by bar on daily history.

It calls the same decision function the bot uses, so the replay and the live rule
cannot drift apart. Timing mirrors a bot that runs shortly after each daily close:

- At each bar's open, the decision uses completed closes up to the previous bar.
- Held position: exit at the open if it is already through the stop, otherwise exit
  at the open if the trend rule says EXIT.
- No position: enter at the open when the rule says BUY and the cooldown allows it.
- During the bar: exit at the stop price if the low reaches it.
- Stop = entry price - 1.5 x ATR-14 of the completed bars (the live multiple).
- Cooldown: no entry on the bar after an exit at the open, and none for two bars after
  an intraday stop (the live 24-hour cooldown, rounded to whole days).
- Each round trip pays ROUND_TRIP_COST (Alpaca crypto fee ~0.25% a side).

It is fully invested while long. The live bot sizes each position by ATR and caps it
at 25% of equity, so live profits and losses are smaller. Results are historical and
not a prediction.

Usage:
    python -m research.trend_replay BTC-USD ETH-USD --start 2019-01-01
    python -m research.trend_replay BTC-USD --csv btc.csv  # columns date,open,high,low,close
"""

import argparse
import sys

import numpy as np
import pandas as pd
import ta

from execution.risk import STOP_LOSS_ATR_MULTIPLE
from execution.trend_strategy import (
    BUY,
    DEFAULT_TREND_STRATEGY_DAYS,
    EXIT,
    WAIT,
    trend_decision,
)

ROUND_TRIP_COST = 0.005


def replay(
    ohlc: pd.DataFrame,
    days: int = DEFAULT_TREND_STRATEGY_DAYS,
    cost: float = ROUND_TRIP_COST,
    start=None,
) -> dict:
    """Replay the rule on a frame with open/high/low/close columns (lower case)."""
    frame = ohlc[["open", "high", "low", "close"]].astype(float)
    atr = ta.volatility.average_true_range(
        frame["high"], frame["low"], frame["close"], window=14
    ).to_numpy()
    op, lo, cl = (frame[c].to_numpy() for c in ("open", "low", "close"))
    first = max(days, 15, frame.index.searchsorted(start) if start is not None else 0)

    trades, exits = [], {"stop": 0, "trend": 0}
    entry = None
    next_entry = first
    equity, curve, in_market = 1.0, [], 0

    for i in range(first, len(frame)):
        closes = frame["close"].iloc[:i]  # completed bars only
        mark = cl[i - 1]  # equity is valued at the previous close
        # At the open: stop already gapped through, or trend exit.
        if entry is not None:
            stop = entry - STOP_LOSS_ATR_MULTIPLE * atr[i - 1]
            action, _ = trend_decision(closes, days, holding=True)
            reason = "stop" if op[i] <= stop else ("trend" if action == EXIT else None)
            if reason:
                trades.append(op[i] / entry - 1.0 - cost)
                equity *= op[i] / mark * (1.0 - cost)
                exits[reason] += 1
                entry, next_entry = None, i + (2 if reason == "stop" else 1)
                curve.append(equity)
                continue
        # At the open: entry.
        if entry is None:
            action = WAIT
            if i >= next_entry:
                action, _ = trend_decision(closes, days, holding=False)
            if action != BUY:
                curve.append(equity)
                continue
            entry = mark = op[i]
        # During the bar: the stop.
        stop = entry - STOP_LOSS_ATR_MULTIPLE * atr[i - 1]
        if lo[i] <= stop:
            px = min(op[i], stop)
            trades.append(px / entry - 1.0 - cost)
            equity *= px / mark * (1.0 - cost)
            exits["stop"] += 1
            entry, next_entry = None, i + 2
        else:
            equity *= cl[i] / mark
            in_market += 1
        curve.append(equity)

    if entry is not None:  # mark an open trade at the last close, with exit cost
        trades.append(cl[-1] / entry - 1.0 - cost)
    curve = np.asarray(curve) if curve else np.ones(1)
    t = np.asarray(trades)
    hold = cl[first:] / op[first]
    bars = max(len(frame) - first, 1)
    return {
        "from": str(frame.index[min(first, len(frame) - 1)])[:10],
        "to": str(frame.index[-1])[:10],
        "trades": int(len(t)),
        "win_rate": float((t > 0).mean()) if len(t) else float("nan"),
        "mean_net": float(t.mean()) if len(t) else float("nan"),
        "stop_exits": exits["stop"],
        "trend_exits": exits["trend"],
        "total_return": float(curve[-1] - 1.0),
        "max_drawdown": float((curve / np.maximum.accumulate(curve) - 1.0).min()),
        "exposure": in_market / bars,
        "hold_return": float(hold[-1] - 1.0) if len(hold) else float("nan"),
        "hold_max_drawdown": float((hold / np.maximum.accumulate(hold) - 1.0).min())
        if len(hold) else float("nan"),
    }


def download(ticker: str) -> pd.DataFrame:
    import yfinance as yf

    from features.pipeline import normalize_market_columns

    raw = yf.download(
        ticker, period="max", interval="1d", auto_adjust=False, progress=False, threads=False
    )
    if raw is None or raw.empty:
        raise ValueError(f"yfinance returned no data for {ticker}")
    data = normalize_market_columns(raw)
    data = data.rename(columns=str.lower)
    if data.index.tz is not None:
        data.index = data.index.tz_localize(None)
    return data[["open", "high", "low", "close"]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tickers", nargs="*", default=["BTC-USD", "ETH-USD"])
    parser.add_argument("--start", default=None, help="first date to trade, e.g. 2019-01-01")
    parser.add_argument("--days", type=int, default=DEFAULT_TREND_STRATEGY_DAYS)
    parser.add_argument("--csv", default=None, help="CSV with date,open,high,low,close")
    args = parser.parse_args(argv)
    rows = {}
    for ticker in args.tickers:
        if args.csv:
            data = pd.read_csv(args.csv, parse_dates=["date"], index_col="date").sort_index()
        else:
            data = download(ticker)
        # Drop today's still-forming bar, like the live bot.
        data = data[data.index.normalize() < pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()]
        rows[ticker] = replay(data, args.days, start=pd.Timestamp(args.start) if args.start else None)
    pd.options.display.float_format = "{:,.3f}".format
    print(pd.DataFrame(rows).T.to_string())
    print("\nFully invested while long; the live bot sizes by ATR and caps at 25% of equity.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
