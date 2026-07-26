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

    def __init__(self, limits=None, state_file=None):
        self.limits = limits or RiskLimits()
        self.sleeves: Dict[str, SleeveState] = {}
        self.log: List[str] = []
        self.state_file = state_file
        if state_file:
            self._load()

    def register_sleeve(self, name, starting_value):
        """Register a sleeve, or return the existing one untouched.

        Deliberately idempotent. An earlier version reconstructed the state on
        every call, which silently cleared a tripped breaker and reset the
        high-water mark the moment anything re-registered -- defeating the
        whole point of requiring a manual reset.
        """
        if name not in self.sleeves:
            self.sleeves[name] = SleeveState(name=name, starting_value=starting_value)
            self._save()
        return self.sleeves[name]

    def _load(self):
        """Restore persisted sleeve state.

        Without this, every process invocation starts with a clean risk slate,
        so a drawdown halt would last exactly as long as one CLI command --
        which is to say, it would not be a halt at all.
        """
        import json
        import os

        if not os.path.exists(self.state_file):
            return
        try:
            with open(self.state_file) as fh:
                raw = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            # Fail closed: an unreadable risk file means unknown halt state.
            raise RuntimeError(
                f"Risk state at {self.state_file} is unreadable ({exc}). "
                f"Inspect it before trading -- it may record an active halt."
            )

        for name, data in raw.get("sleeves", {}).items():
            if data.get("current_day"):
                data["current_day"] = date.fromisoformat(data["current_day"])
            self.sleeves[name] = SleeveState(**data)
        self.log = raw.get("log", [])

    def _save(self):
        if not self.state_file:
            return
        import json
        import os
        from dataclasses import asdict

        os.makedirs(os.path.dirname(self.state_file), exist_ok=True)
        payload = {"sleeves": {}, "log": self.log[-200:]}
        for name, sleeve in self.sleeves.items():
            data = asdict(sleeve)
            if data["current_day"]:
                data["current_day"] = data["current_day"].isoformat()
            payload["sleeves"][name] = data

        tmp = f"{self.state_file}.tmp"
        with open(tmp, "w") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp, self.state_file)

    def start_day(self, name, current_value, today=None):
        """Roll the daily counters. Call once per session before trading."""
        sleeve = self.sleeves[name]
        today = today or date.today()
        if sleeve.current_day != today:
            sleeve.current_day = today
            sleeve.day_start_value = current_value
            sleeve.trades_today = 0
            self._save()
        return sleeve

    def update(self, name, current_value):
        """Mark the sleeve to market and trip any breached circuit breaker."""
        sleeve = self.sleeves[name]
        previous_hwm = sleeve.high_water_mark
        sleeve.high_water_mark = max(sleeve.high_water_mark, current_value)
        if sleeve.high_water_mark != previous_hwm:
            self._save()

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
            self._save()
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
            self._save()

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
            self._save()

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
