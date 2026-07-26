"""Laddered dip-buy / rally-sell strategy.

The idea in one line: hold a core position, then trade around it. Each day the
session's move against the prior close is measured; if it has fallen past a
buy rung the agent adds, if it has risen past a sell rung it trims.

Two things make this different from a naive grid:

1. The ladder is cash- and inventory-constrained. You cannot buy without cash
   and you cannot sell what you do not hold, so rungs silently no-op rather
   than assuming infinite balance sheet.
2. Buy and sell rungs are specified independently. The S&P drifts upward, so
   the symmetric version of this strategy systematically sells winners too
   early. Letting the optimizer pick asymmetric rungs is most of the edge.
"""

from dataclasses import dataclass, field
from typing import List, Tuple

# Trading days per year, used to annualize.
TRADING_DAYS = 252


@dataclass
class Rung:
    """One rung of the ladder.

    Attributes:
        threshold_pct: Trigger distance from the prior close, always positive.
            A buy rung with 0.3 fires when the market is down 0.3% or more.
        size_pct: Fraction of *current portfolio value* to trade when it fires.
    """

    threshold_pct: float
    size_pct: float

    def __post_init__(self):
        if self.threshold_pct <= 0:
            raise ValueError(f"threshold_pct must be positive, got {self.threshold_pct}")
        if not 0 < self.size_pct <= 1:
            raise ValueError(f"size_pct must be in (0, 1], got {self.size_pct}")


@dataclass
class LadderConfig:
    """Full parameter set for the strategy.

    The defaults are the user's original specification: buy at -0.3% and again
    at -1.0%, sell at +0.3% and +1.0%, with a half-invested core.
    """

    buy_rungs: List[Rung] = field(
        default_factory=lambda: [Rung(0.3, 0.10), Rung(1.0, 0.20)]
    )
    sell_rungs: List[Rung] = field(
        default_factory=lambda: [Rung(0.3, 0.10), Rung(1.0, 0.20)]
    )

    # Fraction of starting capital placed in the core position on day one.
    # Without a core there is nothing to sell into the first rally.
    base_allocation: float = 0.5

    # Never let the ladder push the position outside these bounds, as a
    # fraction of portfolio value. The floor keeps some inventory available to
    # sell; the ceiling stops the agent from going all-in near a top.
    min_exposure: float = 0.0
    max_exposure: float = 1.0

    # "close": measure and fill at the closing price. No lookahead, pessimistic.
    # "intraday": assume the rung is caught when the session touches it.
    fill_mode: str = "close"

    # Per-side cost in percent, covering spread and slippage. Robinhood charges
    # no commission on equities, but you still cross the spread.
    slippage_pct: float = 0.02

    # Cap on how many rungs may fire per side per session.
    max_rungs_per_day: int = 2

    def __post_init__(self):
        if self.fill_mode not in ("close", "intraday"):
            raise ValueError(f"fill_mode must be 'close' or 'intraday', got {self.fill_mode}")
        if not 0 <= self.base_allocation <= 1:
            raise ValueError("base_allocation must be in [0, 1]")
        if self.min_exposure > self.max_exposure:
            raise ValueError("min_exposure cannot exceed max_exposure")
        # Deepest rung first so the ladder fires biggest-dip-first and the
        # per-day cap spends itself on the most extreme move available.
        self.buy_rungs = sorted(self.buy_rungs, key=lambda r: -r.threshold_pct)
        self.sell_rungs = sorted(self.sell_rungs, key=lambda r: -r.threshold_pct)


@dataclass
class Order:
    """A single intended trade, before the broker applies constraints."""

    side: str  # "buy" or "sell"
    notional: float  # dollars, before slippage
    trigger_pct: float  # the rung that produced it
    fill_price: float


def _fill_price(bar, rung, side, config):
    """Price the rung would realistically have filled at.

    In close mode everything fills at the close, which is conservative: the
    agent is assumed to notice the move only at the bell.

    In intraday mode the trigger price itself is used, which assumes a resting
    limit order at the rung. That is optimistic on its own, so slippage is
    applied on top by the caller.
    """
    if config.fill_mode == "close":
        return bar["Close"]

    trigger_price = bar["prev_close"] * (
        1 - rung.threshold_pct / 100 if side == "buy" else 1 + rung.threshold_pct / 100
    )
    # A gap through the rung fills at the open, not at the rung price.
    if side == "buy":
        return min(trigger_price, bar["Open"])
    return max(trigger_price, bar["Open"])


def _rung_fired(bar, rung, side, config):
    """Whether this rung triggered during the session."""
    if config.fill_mode == "close":
        move = bar["close_return"]
    else:
        # Intraday: the extreme of the session decides whether we were touched.
        move = bar["low_return"] if side == "buy" else bar["high_return"]

    return move <= -rung.threshold_pct if side == "buy" else move >= rung.threshold_pct


def generate_orders(bar, portfolio_value, shares, price, config):
    """Decide what to trade for one session.

    Args:
        bar: A row from the frame produced by market_data.add_returns.
        portfolio_value: Cash plus position value at the start of the session.
        shares: Shares currently held.
        price: Current mark for the held shares.
        config: LadderConfig.

    Returns:
        A list of Order objects, already clipped to the exposure bounds but not
        yet checked against cash. The backtester applies the cash constraint,
        since only it knows the true settled balance.
    """
    if portfolio_value <= 0:
        return []

    orders = []

    # Buy and sell rungs are evaluated independently. A wide-range session can
    # legitimately trigger both sides -- it fell 1% and rallied 1% -- and in
    # intraday mode that is a real round trip, not a contradiction.
    for side, rungs in (("buy", config.buy_rungs), ("sell", config.sell_rungs)):
        fired = 0
        for rung in rungs:
            if fired >= config.max_rungs_per_day:
                break
            if not _rung_fired(bar, rung, side, config):
                continue

            fill = _fill_price(bar, rung, side, config)
            if fill <= 0:
                continue

            notional = portfolio_value * rung.size_pct

            # Clip against the exposure bounds using the value of what is held.
            position_value = shares * price
            if side == "buy":
                headroom = config.max_exposure * portfolio_value - position_value
                notional = min(notional, max(0.0, headroom))
            else:
                floor = config.min_exposure * portfolio_value
                notional = min(notional, max(0.0, position_value - floor))

            if notional <= 0.01:
                continue

            orders.append(
                Order(side=side, notional=notional, trigger_pct=rung.threshold_pct, fill_price=fill)
            )
            fired += 1

    return orders


def symmetric_config(buy_tiers, sell_tiers=None, **kwargs):
    """Build a LadderConfig from (threshold, size) tuples.

    Convenience for the optimizer, which works in plain tuples.

    Args:
        buy_tiers: Iterable of (threshold_pct, size_pct).
        sell_tiers: Same for the sell side; mirrors buy_tiers when omitted.
    """
    buys = [Rung(t, s) for t, s in buy_tiers]
    sells = [Rung(t, s) for t, s in (sell_tiers if sell_tiers is not None else buy_tiers)]
    return LadderConfig(buy_rungs=buys, sell_rungs=sells, **kwargs)
