"""The $100 options sleeve.

Read this before using it, because the constraint is severe and pretending
otherwise would cost you the money faster.

**$100 does not buy a normal SPY option.** A near-the-money SPY call 30 days
out runs roughly $600-$1,200 in premium. What $100 actually reaches is:

* far out-of-the-money weeklies -- the lottery tickets, which is exactly the
  bucket with the worst measured expectancy in the whole options market, or
* a defined-risk vertical spread on a cheaper underlying, or
* a single contract on a low-priced ETF.

This module therefore does two jobs. It sizes defined-risk positions with a
hard per-trade cap, and it tells you honestly when the sleeve cannot afford a
sane structure instead of nudging you into a lottery ticket.

Nothing here prices options or predicts direction. Position sizing is the part
that is actually solvable; edge is not, and a module that claimed otherwise
would be lying.
"""

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional

# Standard equity option multiplier: one contract controls 100 shares.
CONTRACT_MULTIPLIER = 100


class Structure(Enum):
    """Supported structures, all defined-risk.

    Naked short options are deliberately absent. Their loss is unbounded, and
    on a $100 sleeve a single assignment would exceed the entire account.
    """

    LONG_CALL = "long_call"
    LONG_PUT = "long_put"
    CALL_DEBIT_SPREAD = "call_debit_spread"
    PUT_DEBIT_SPREAD = "put_debit_spread"


@dataclass
class OptionPlan:
    """A proposed options trade, fully specified and risk-checked."""

    structure: Structure
    symbol: str
    expiry: str
    long_strike: float
    short_strike: Optional[float]
    contracts: int
    debit_per_contract: float
    rationale: str

    @property
    def total_cost(self):
        """Maximum possible loss. For debit structures, cost is the risk."""
        return self.debit_per_contract * CONTRACT_MULTIPLIER * self.contracts

    @property
    def max_profit(self):
        """Upside cap. Unbounded for a long single option."""
        if self.short_strike is None:
            return float("inf")
        width = abs(self.short_strike - self.long_strike)
        return (width - self.debit_per_contract) * CONTRACT_MULTIPLIER * self.contracts

    @property
    def risk_reward(self):
        if self.total_cost <= 0:
            return 0.0
        if self.max_profit == float("inf"):
            return float("inf")
        return self.max_profit / self.total_cost

    def describe(self):
        legs = f"{self.long_strike:g}"
        if self.short_strike is not None:
            legs += f"/{self.short_strike:g}"
        payoff = "unbounded" if self.max_profit == float("inf") else f"${self.max_profit:.2f}"
        return (
            f"{self.structure.value} {self.symbol} {self.expiry} {legs} "
            f"x{self.contracts} | risk ${self.total_cost:.2f} | max profit {payoff}"
        )


class OptionsSleeve:
    """Sizes and vets option trades against a small, isolated bucket.

    Args:
        capital: Dollars allocated. Treat this as money you can lose entirely.
        max_position_pct: Most of the sleeve one position may risk.
        min_risk_reward: Reject debit spreads paying worse than this. A spread
            costing more than ~40% of its width needs an uncomfortably high
            hit rate to break even.
    """

    def __init__(self, capital=100.0, max_position_pct=0.5, min_risk_reward=1.5):
        self.capital = float(capital)
        self.starting_capital = float(capital)
        self.max_position_pct = max_position_pct
        self.min_risk_reward = min_risk_reward
        self.open_plans: List[OptionPlan] = []
        self.closed_pnl = 0.0

    @property
    def deployed(self):
        return sum(p.total_cost for p in self.open_plans)

    @property
    def available(self):
        return max(0.0, self.capital - self.deployed)

    def max_risk_per_trade(self):
        return self.capital * self.max_position_pct

    def can_afford(self, debit_per_contract):
        """How many contracts the sleeve can take, if any.

        Returns:
            (contracts, explanation). Zero contracts means the structure is
            out of reach -- which for a $100 sleeve is the common answer, and
            saying so plainly is the point.
        """
        cost_each = debit_per_contract * CONTRACT_MULTIPLIER
        if cost_each <= 0:
            return 0, "invalid debit"

        budget = min(self.max_risk_per_trade(), self.available)
        contracts = int(budget // cost_each)

        if contracts < 1:
            return 0, (
                f"one contract costs ${cost_each:.2f}, but this sleeve can "
                f"risk only ${budget:.2f} per trade. Either widen the spread, "
                f"pick a cheaper underlying, or skip the trade."
            )
        return contracts, f"can afford {contracts} contract(s) at ${cost_each:.2f} each"

    def propose(
        self,
        structure,
        symbol,
        expiry,
        long_strike,
        debit_per_contract,
        short_strike=None,
        rationale="",
    ):
        """Build a risk-checked plan, or explain why the trade is refused.

        Returns:
            (plan_or_None, explanation).
        """
        if isinstance(structure, str):
            structure = Structure(structure)

        if structure in (Structure.CALL_DEBIT_SPREAD, Structure.PUT_DEBIT_SPREAD):
            if short_strike is None:
                return None, "a debit spread needs a short strike"
            width = abs(short_strike - long_strike)
            if debit_per_contract >= width:
                return None, (
                    f"debit ${debit_per_contract:.2f} is not below the "
                    f"${width:.2f} width -- the structure cannot profit"
                )

        contracts, why = self.can_afford(debit_per_contract)
        if contracts < 1:
            return None, why

        plan = OptionPlan(
            structure=structure,
            symbol=symbol,
            expiry=expiry,
            long_strike=long_strike,
            short_strike=short_strike,
            contracts=contracts,
            debit_per_contract=debit_per_contract,
            rationale=rationale,
        )

        if plan.risk_reward < self.min_risk_reward:
            return None, (
                f"risk/reward {plan.risk_reward:.2f} is below the "
                f"{self.min_risk_reward:.2f} minimum -- you would need a "
                f"{1 / (1 + plan.risk_reward):.0%} hit rate just to break even"
            )

        return plan, "approved"

    def open(self, plan):
        if plan.total_cost > self.available:
            raise ValueError(
                f"cannot open: costs ${plan.total_cost:.2f}, "
                f"${self.available:.2f} available"
            )
        self.open_plans.append(plan)
        return plan

    def close(self, plan, proceeds):
        """Close a position and book the P&L.

        Args:
            proceeds: Total dollars received. Zero means it expired worthless.
        """
        if plan not in self.open_plans:
            raise ValueError("position is not open in this sleeve")
        self.open_plans.remove(plan)
        pnl = proceeds - plan.total_cost
        self.capital += pnl
        self.closed_pnl += pnl
        return pnl

    def status(self):
        return {
            "capital": round(self.capital, 2),
            "starting_capital": round(self.starting_capital, 2),
            "total_pnl": round(self.capital - self.starting_capital, 2),
            "deployed": round(self.deployed, 2),
            "available": round(self.available, 2),
            "open_positions": len(self.open_plans),
            "max_risk_per_trade": round(self.max_risk_per_trade(), 2),
        }
