"""Does skipping entries while price is below its moving average help the strategy?

Re-uses the saved walk-forward curves in backtest_results/ (equity_<SYMBOL>.csv): the
buy-and-hold column is an open-to-open price index and the position column is when the
model was long. A trade is dropped when the index is not above its N-day average at
entry (decided from data up to the previous bar, so no look-ahead). Costs mirror
research/backtest.py. The first 200 bars are excluded for every variant so they share a
window. Exits are untouched, as in the live bot.

Usage:
    python -m research.trend_filter BTC ETH
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import PROJECT_ROOT

ONE_SIDE_COST = 0.003  # 0.25% fee + 5 bps slippage per side
WARMUP = 200
WINDOWS = (50, 100, 200)


def load(symbol: str):
    path = Path(PROJECT_ROOT) / "backtest_results" / f"equity_{symbol}.csv"
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    index = frame["buy_hold"].to_numpy(float)
    returns = index / np.concatenate(([1.0], index[:-1])) - 1.0
    return frame, returns, index


def strategy_returns(position: np.ndarray, returns: np.ndarray) -> np.ndarray:
    previous = np.concatenate(([0.0], position[:-1]))
    return position * returns - ONE_SIDE_COST * np.abs(position - previous)


def apply_filter(position: np.ndarray, index: np.ndarray, days: int) -> np.ndarray:
    price = pd.Series(index)
    trend_up = (price > price.rolling(days).mean()).shift(1, fill_value=False).to_numpy()
    out = position.copy()
    k = 0
    while k < len(position):
        if position[k] == 1 and (k == 0 or position[k - 1] == 0):
            end = k
            while end < len(position) and position[end] == 1:
                end += 1
            if not trend_up[k]:
                out[k:end] = 0.0
            k = end
        else:
            k += 1
    return out


def summarize(returns: np.ndarray, position: np.ndarray) -> dict:
    equity = np.cumprod(1.0 + returns)
    std = returns.std(ddof=1)
    entries = int(np.sum((position == 1) & (np.concatenate(([0.0], position[:-1])) == 0)))
    return {
        "total_return": equity[-1] - 1.0,
        "sharpe": returns.mean() / std * np.sqrt(365) if std > 0 else float("nan"),
        "max_drawdown": float(np.min(equity / np.maximum.accumulate(equity) - 1.0)),
        "trades": entries,
        "exposure": float(position.mean()),
    }


def main(symbols: list[str]) -> int:
    pd.options.display.float_format = "{:,.3f}".format
    for symbol in symbols:
        frame, returns, index = load(symbol)
        position = frame["position"].to_numpy(float)
        rows = {
            "no filter": summarize(strategy_returns(position, returns)[WARMUP:], position[WARMUP:]),
            "buy & hold": summarize(returns[WARMUP:], np.ones(len(returns) - WARMUP)),
        }
        for days in WINDOWS:
            filtered = apply_filter(position, index, days)
            rows[f"SMA{days} entry filter"] = summarize(
                strategy_returns(filtered, returns)[WARMUP:], filtered[WARMUP:]
            )
        print(f"\n{symbol}  [{frame.index[WARMUP].date()} to {frame.index[-1].date()}]")
        print(pd.DataFrame(rows).T)
    print("\nApproximation from saved curves, not a full re-run. Results are not predictions.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["BTC", "ETH"]))
