"""Broker abstraction: paper trading, and a Robinhood MCP adapter.

Design rule that everything here follows: **this module never places a live
order on its own.** It produces `OrderIntent` objects and persists them. Live
submission requires an explicit, per-session opt-in plus a confirmation
callback, because an agent that can silently move real money is a bug waiting
to cost you money.

The Robinhood MCP tools are registered in *your* Claude Code session, not in
this library. So `RobinhoodMCPBroker` deliberately does not import or call
them. It renders the exact tool call the agent should make, and refuses to
mark an order filled until the caller reports back the real result. That keeps
the simulated book and the real book from silently diverging.
"""

import json
import os
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

STATE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "state"
)


@dataclass
class OrderIntent:
    """An order the strategy wants to place, before anything is submitted."""

    symbol: str
    side: str  # "buy" or "sell"
    notional: float
    reason: str  # which rung fired, for the audit trail
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    status: str = "pending"  # pending | submitted | filled | rejected | blocked
    broker_order_id: Optional[str] = None
    filled_price: Optional[float] = None
    filled_shares: Optional[float] = None
    note: str = ""


@dataclass
class Position:
    symbol: str
    shares: float = 0.0
    avg_cost: float = 0.0

    def market_value(self, price):
        return self.shares * price


class Broker(ABC):
    """Minimal interface the agent needs."""

    @abstractmethod
    def get_cash(self):
        ...

    @abstractmethod
    def get_position(self, symbol):
        ...

    @abstractmethod
    def submit(self, intent, price):
        """Attempt an order. Returns the intent with an updated status."""


class PaperBroker(Broker):
    """Simulated broker with state persisted to JSON.

    Use this until the strategy has run unattended for a few weeks and the
    logged fills look like what you expected.
    """

    def __init__(self, starting_cash=500.0, state_file=None, slippage_pct=0.02):
        self.state_file = state_file or os.path.join(STATE_DIR, "paper_account.json")
        self.slippage_pct = slippage_pct
        self.cash = float(starting_cash)
        self.positions: Dict[str, Position] = {}
        self.history: List[dict] = []
        self._load()

    def _load(self):
        if not os.path.exists(self.state_file):
            return
        try:
            with open(self.state_file) as fh:
                state = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Could not read paper state ({exc}); starting fresh")
            return

        self.cash = state.get("cash", self.cash)
        self.positions = {
            sym: Position(**p) for sym, p in state.get("positions", {}).items()
        }
        self.history = state.get("history", [])

    def save(self):
        os.makedirs(os.path.dirname(self.state_file), exist_ok=True)
        with open(self.state_file, "w") as fh:
            json.dump(
                {
                    "cash": self.cash,
                    "positions": {s: asdict(p) for s, p in self.positions.items()},
                    "history": self.history,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
                fh,
                indent=2,
            )

    def get_cash(self):
        return self.cash

    def get_position(self, symbol):
        return self.positions.setdefault(symbol, Position(symbol))

    def equity(self, prices):
        """Cash plus marked positions. `prices` maps symbol to last price."""
        return self.cash + sum(
            p.market_value(prices.get(sym, 0.0)) for sym, p in self.positions.items()
        )

    def submit(self, intent, price):
        pos = self.get_position(intent.symbol)

        if intent.side == "buy":
            fill = price * (1 + self.slippage_pct / 100)
            notional = min(intent.notional, self.cash)
            if notional < 1.0:
                intent.status = "rejected"
                intent.note = f"insufficient cash (have ${self.cash:.2f})"
                return intent
            shares = notional / fill
            # Weighted average cost, so P&L reporting stays honest across adds.
            total_cost = pos.avg_cost * pos.shares + notional
            pos.shares += shares
            pos.avg_cost = total_cost / pos.shares if pos.shares else 0.0
            self.cash -= notional
        else:
            fill = price * (1 - self.slippage_pct / 100)
            shares = min(intent.notional / fill, pos.shares)
            if shares * fill < 1.0:
                intent.status = "rejected"
                intent.note = f"nothing to sell (hold {pos.shares:.4f} shares)"
                return intent
            notional = shares * fill
            pos.shares -= shares
            if pos.shares < 1e-9:
                pos.shares = 0.0
                pos.avg_cost = 0.0
            self.cash += notional

        intent.status = "filled"
        intent.filled_price = fill
        intent.filled_shares = shares
        self.history.append(asdict(intent))
        self.save()
        return intent


class RobinhoodMCPBroker(Broker):
    """Adapter for the Robinhood MCP trading server.

    This class does not call MCP tools itself -- those live in the Claude Code
    session, not in this process. Instead it builds the request payload and
    hands it to `executor`, a callback you supply that actually performs the
    tool call. That keeps the trading logic unit-testable and keeps live
    execution an explicit, visible decision.

    Args:
        executor: Callable taking (tool_name, arguments) and returning the MCP
            response dict. Leave as None to stay in dry-run.
        confirm: Callable taking an OrderIntent and returning True to proceed.
            Defaults to refusing everything, so forgetting to wire this up
            fails closed rather than trading.
        live: Must be explicitly True. Any other value keeps orders as
            "blocked" no matter what else is configured.
    """

    # Tool names exposed by https://agent.robinhood.com/mcp/trading. Verify
    # against `/mcp` output in your session -- if the server renames a tool,
    # change it here rather than anywhere else.
    TOOL_GET_ACCOUNT = "get_account"
    TOOL_GET_POSITIONS = "get_positions"
    TOOL_PLACE_ORDER = "place_order"

    def __init__(self, executor=None, confirm=None, live=False, symbol="SPY"):
        self.executor = executor
        self.confirm: Callable[[OrderIntent], bool] = confirm or (lambda intent: False)
        self.live = live is True
        self.symbol = symbol
        self._cash = 0.0
        self._positions: Dict[str, Position] = {}
        self.pending: List[OrderIntent] = []

    def _call(self, tool, arguments):
        if self.executor is None:
            raise RuntimeError(
                "No MCP executor wired up. Pass executor=<callable> that "
                "forwards to the robinhood-trading MCP tools."
            )
        return self.executor(tool, arguments)

    def refresh(self):
        """Pull live cash and positions from Robinhood."""
        account = self._call(self.TOOL_GET_ACCOUNT, {})
        self._cash = float(
            account.get("buying_power", account.get("cash", 0.0)) or 0.0
        )

        self._positions = {}
        for row in self._call(self.TOOL_GET_POSITIONS, {}).get("positions", []):
            sym = row.get("symbol")
            if not sym:
                continue
            self._positions[sym] = Position(
                symbol=sym,
                shares=float(row.get("quantity", 0.0) or 0.0),
                avg_cost=float(row.get("average_buy_price", 0.0) or 0.0),
            )
        return self._cash, self._positions

    def get_cash(self):
        return self._cash

    def get_position(self, symbol):
        return self._positions.setdefault(symbol, Position(symbol))

    def submit(self, intent, price):
        """Stage an order; only submit if live AND confirmed.

        Three gates have to open: `live` must be True, `confirm` must return
        True for this specific order, and the executor must be wired. Any one
        of them shut leaves the order unsent with the reason recorded.
        """
        if not self.live:
            intent.status = "blocked"
            intent.note = "dry-run: broker not in live mode"
            self.pending.append(intent)
            return intent

        if not self.confirm(intent):
            intent.status = "blocked"
            intent.note = "not confirmed by operator"
            self.pending.append(intent)
            return intent

        payload = {
            "symbol": intent.symbol,
            "side": intent.side,
            # Notional orders let $500 buy fractional SPY instead of being
            # stuck at whole shares near $600 apiece.
            "amount_in_dollars": round(intent.notional, 2),
            "type": "market",
            "time_in_force": "gfd",
        }

        try:
            response = self._call(self.TOOL_PLACE_ORDER, payload)
        except Exception as exc:
            intent.status = "rejected"
            intent.note = f"MCP call failed: {exc}"
            return intent

        intent.status = "submitted"
        intent.broker_order_id = response.get("id") or response.get("order_id")
        intent.note = json.dumps(response)[:500]
        return intent

    def describe_pending(self):
        """Human-readable list of what the agent wanted to do but did not."""
        if not self.pending:
            return "No blocked orders."
        lines = ["Blocked orders (dry-run or unconfirmed):"]
        for i in self.pending:
            lines.append(
                f"  {i.side.upper():4} ${i.notional:8.2f} {i.symbol}  "
                f"[{i.reason}]  -- {i.note}"
            )
        return "\n".join(lines)
