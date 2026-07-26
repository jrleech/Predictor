"""Event-driven backtester for the ladder strategy.

Deliberately pessimistic where the daily-bar approximation is uncertain:

* Sizing uses the portfolio value from the *start* of the session, so a rung
  never sizes itself off a price it has not seen yet.
* Buys are capped by cash on hand. There is no margin and no borrowing.
* Slippage is charged on every fill, in the direction that hurts.
* Fractional shares are allowed, which matches Robinhood, but a minimum
  notional stops the engine from reporting thousands of one-cent trades.

The headline number to look at is not total return, it is return *versus
buy-and-hold on the same bars*. A strategy that made money in 2009-2024 while
lagging SPY did not work; it just stood next to something that did.
"""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from .strategy import TRADING_DAYS, LadderConfig, generate_orders

# Below this, a rung is not worth the spread.
MIN_TRADE_NOTIONAL = 1.0


@dataclass
class Trade:
    date: pd.Timestamp
    side: str
    shares: float
    price: float
    notional: float
    trigger_pct: float


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    benchmark_curve: pd.Series
    trades: List[Trade] = field(default_factory=list)
    config: Optional[LadderConfig] = None

    @property
    def total_return_pct(self):
        return (self.equity_curve.iloc[-1] / self.equity_curve.iloc[0] - 1) * 100

    @property
    def benchmark_return_pct(self):
        return (self.benchmark_curve.iloc[-1] / self.benchmark_curve.iloc[0] - 1) * 100

    @property
    def excess_return_pct(self):
        """The only number that matters: did this beat just holding SPY?"""
        return self.total_return_pct - self.benchmark_return_pct

    @property
    def years(self):
        span = self.equity_curve.index[-1] - self.equity_curve.index[0]
        return max(span.days / 365.25, 1e-9)

    @property
    def cagr_pct(self):
        growth = self.equity_curve.iloc[-1] / self.equity_curve.iloc[0]
        if growth <= 0:
            return -100.0
        return (growth ** (1 / self.years) - 1) * 100

    @property
    def max_drawdown_pct(self):
        curve = self.equity_curve
        return ((curve / curve.cummax()) - 1).min() * 100

    @property
    def sharpe(self):
        """Annualized Sharpe at a 0% risk-free rate.

        Zero-return days are kept in the series on purpose. The ladder is flat
        on most days, and dropping those would flatter the ratio badly.
        """
        rets = self.equity_curve.pct_change().dropna()
        if len(rets) < 2 or rets.std() == 0:
            return 0.0
        return float(rets.mean() / rets.std() * np.sqrt(TRADING_DAYS))

    @property
    def n_trades(self):
        return len(self.trades)

    def summary(self):
        return {
            "total_return_pct": round(self.total_return_pct, 2),
            "benchmark_return_pct": round(self.benchmark_return_pct, 2),
            "excess_return_pct": round(self.excess_return_pct, 2),
            "cagr_pct": round(self.cagr_pct, 2),
            "max_drawdown_pct": round(self.max_drawdown_pct, 2),
            "sharpe": round(self.sharpe, 3),
            "n_trades": self.n_trades,
            "years": round(self.years, 2),
        }


def run_backtest(bars, config=None, starting_cash=500.0):
    """Simulate the ladder over a frame of daily bars.

    Args:
        bars: Frame from market_data.add_returns, indexed by date.
        config: LadderConfig; defaults to the user's original -0.3/-1.0 spec.
        starting_cash: Capital at the open of the first session.

    Returns:
        BacktestResult with the equity curve, the buy-and-hold benchmark on the
        same bars, and every fill.
    """
    config = config or LadderConfig()
    if len(bars) < 2:
        raise ValueError("need at least 2 bars to backtest")

    cash = float(starting_cash)
    shares = 0.0
    trades = []
    equity = []

    first_price = float(bars.iloc[0]["Close"])
    benchmark_shares = starting_cash / first_price

    # Seed the core position at the first close. Buying it at the open of a
    # session we are also trading would double-count that day's move.
    if config.base_allocation > 0:
        core_notional = cash * config.base_allocation
        fill = first_price * (1 + config.slippage_pct / 100)
        shares = core_notional / fill
        cash -= core_notional
        trades.append(
            Trade(bars.index[0], "buy", shares, fill, core_notional, trigger_pct=0.0)
        )

    # iterrows() builds a Series per row and dominates runtime once the
    # optimizer starts running thousands of backtests. Zipping raw numpy
    # columns into a plain dict is the same data ~40x cheaper.
    columns = ["Open", "High", "Low", "Close", "prev_close", "close_return",
               "low_return", "high_return"]
    arrays = [bars[c].to_numpy(dtype=float) for c in columns]

    for date, values in zip(bars.index, zip(*arrays)):
        bar = dict(zip(columns, values))
        price = bar["Close"]
        # Value the book before trading, so rung sizing cannot peek at fills.
        portfolio_value = cash + shares * price

        for order in generate_orders(bar, portfolio_value, shares, price, config):
            if order.side == "buy":
                notional = min(order.notional, cash)
                if notional < MIN_TRADE_NOTIONAL:
                    continue
                fill = order.fill_price * (1 + config.slippage_pct / 100)
                bought = notional / fill
                shares += bought
                cash -= notional
                trades.append(
                    Trade(date, "buy", bought, fill, notional, order.trigger_pct)
                )
            else:
                fill = order.fill_price * (1 - config.slippage_pct / 100)
                sellable = min(order.notional / fill, shares)
                notional = sellable * fill
                if notional < MIN_TRADE_NOTIONAL:
                    continue
                shares -= sellable
                cash += notional
                trades.append(
                    Trade(date, "sell", sellable, fill, notional, order.trigger_pct)
                )

        equity.append(cash + shares * price)

    equity_curve = pd.Series(equity, index=bars.index, name="equity")
    benchmark_curve = pd.Series(
        benchmark_shares * bars["Close"].values, index=bars.index, name="benchmark"
    )

    return BacktestResult(
        equity_curve=equity_curve,
        benchmark_curve=benchmark_curve,
        trades=trades,
        config=config,
    )


def trades_to_frame(result):
    """Flatten fills into a frame for inspection or CSV export."""
    if not result.trades:
        return pd.DataFrame(
            columns=["date", "side", "shares", "price", "notional", "trigger_pct"]
        )
    return pd.DataFrame(
        [
            {
                "date": t.date,
                "side": t.side,
                "shares": round(t.shares, 6),
                "price": round(t.price, 4),
                "notional": round(t.notional, 2),
                "trigger_pct": t.trigger_pct,
            }
            for t in result.trades
        ]
    )
