"""Risk controls and circuit breakers.

The strategy decides what it *wants* to do. This module decides what it is
*allowed* to do, and it always wins the argument.

Sleeves are kept strictly separate. The equity ladder cannot borrow from the
options bucket, and a blown options bucket cannot touch the equity ladder.
That separation is the single most useful control here: it turns "I lost the
options money" into a bounded, survivable event instead of a drawdown that
eats the whole account.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional


@dataclass
class RiskLimits:
    """Hard limits. Breaching one halts trading for that sleeve.

    Defaults are calibrated for a small, deliberately aggressive account
    where a total loss is acceptable but an *uncontrolled* loss is not.
    """

    # Halt the sleeve if it falls this far below its high-water mark.
    max_drawdown_pct: float = 25.0

    # Halt for the rest of the day after losing this much of sleeve value.
    daily_loss_limit_pct: float = 8.0

    # Cap on trades per day, so a bug cannot churn the account into fees.
    max_trades_per_day: int = 6

    # Never let a single order exceed this share of sleeve value.
    max_order_pct: float = 0.35

    # Options only: never risk more than this share of the sleeve on one
    # position, and treat the whole sleeve as capital you can lose.
    max_option_position_pct: float = 0.5

    # Stop entirely if the sleeve drops below this dollar value; below it,
    # position sizes are too small to overcome spreads.
    min_sleeve_value: float = 25.0


@dataclass
class SleeveState:
    """Running risk state for one bucket of money."""

    name: str
    starting_value: float
    high_water_mark: float = 0.0
    day_start_value: float = 0.0
    current_day: Optional[date] = None
    trades_today: int = 0
    halted: bool = False
    halt_reason: str = ""

    def __post_init__(self):
        if self.high_water_mark == 0.0:
            self.high_water_mark = self.starting_value
        if self.day_start_value == 0.0:
            self.day_start_value = self.starting_value


class RiskManager:
    """Gatekeeper between the strategy and the broker."""

    def __init__(self, limits=None):
        self.limits = limits or RiskLimits()
        self.sleeves: Dict[str, SleeveState] = {}
        self.log: List[str] = []

    def register_sleeve(self, name, starting_value):
        self.sleeves[name] = SleeveState(name=name, starting_value=starting_value)
        return self.sleeves[name]

    def start_day(self, name, current_value, today=None):
        """Roll the daily counters. Call once per session before trading."""
        sleeve = self.sleeves[name]
        today = today or date.today()
        if sleeve.current_day != today:
            sleeve.current_day = today
            sleeve.day_start_value = current_value
            sleeve.trades_today = 0
        return sleeve

    def update(self, name, current_value):
        """Mark the sleeve to market and trip any breached circuit breaker."""
        sleeve = self.sleeves[name]
        sleeve.high_water_mark = max(sleeve.high_water_mark, current_value)

        if current_value < self.limits.min_sleeve_value:
            self._halt(sleeve, f"value ${current_value:.2f} below floor "
                               f"${self.limits.min_sleeve_value:.2f}")
            return sleeve

        drawdown = (current_value / sleeve.high_water_mark - 1) * 100
        if drawdown <= -self.limits.max_drawdown_pct:
            self._halt(sleeve, f"drawdown {drawdown:.1f}% breached "
                               f"{-self.limits.max_drawdown_pct:.1f}% limit")
            return sleeve

        if sleeve.day_start_value > 0:
            daily = (current_value / sleeve.day_start_value - 1) * 100
            if daily <= -self.limits.daily_loss_limit_pct:
                self._halt(sleeve, f"daily loss {daily:.1f}% breached "
                                   f"{-self.limits.daily_loss_limit_pct:.1f}% limit")
        return sleeve

    def _halt(self, sleeve, reason):
        if not sleeve.halted:
            sleeve.halted = True
            sleeve.halt_reason = reason
            msg = f"[HALT] {sleeve.name}: {reason}"
            self.log.append(msg)
            print(msg)

    def check_order(self, name, notional, sleeve_value):
        """Approve or veto one order.

        Returns:
            (allowed, reason). `reason` explains the veto, or confirms the
            approval, so every decision leaves an audit trail.
        """
        sleeve = self.sleeves.get(name)
        if sleeve is None:
            return False, f"unknown sleeve '{name}'"
        if sleeve.halted:
            return False, f"sleeve halted: {sleeve.halt_reason}"
        if sleeve.trades_today >= self.limits.max_trades_per_day:
            return False, (
                f"daily trade cap reached "
                f"({sleeve.trades_today}/{self.limits.max_trades_per_day})"
            )
        if sleeve_value <= 0:
            return False, "sleeve has no value"

        cap = sleeve_value * self.limits.max_order_pct
        if notional > cap:
            return False, (
                f"order ${notional:.2f} exceeds "
                f"{self.limits.max_order_pct:.0%} cap (${cap:.2f})"
            )
        return True, "ok"

    def record_trade(self, name):
        sleeve = self.sleeves.get(name)
        if sleeve:
            sleeve.trades_today += 1

    def reset_halt(self, name):
        """Manual re-arm. Deliberately not automatic.

        A tripped breaker means an assumption broke. Look at why before you
        turn it back on.
        """
        sleeve = self.sleeves.get(name)
        if sleeve:
            sleeve.halted = False
            sleeve.halt_reason = ""
            self.log.append(f"[RESET] {name} halt cleared manually")

    def status(self):
        return {
            name: {
                "halted": s.halted,
                "reason": s.halt_reason,
                "high_water_mark": round(s.high_water_mark, 2),
                "trades_today": s.trades_today,
            }
            for name, s in self.sleeves.items()
        }
