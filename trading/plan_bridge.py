"""Bridge between this Python package and the Robinhood MCP tools.

The MCP tools are registered in your Claude Code *session*, not in this
process. Python here cannot call `place_order` any more than it can click a
button in your browser. So execution is split in two:

    1. This package decides what to trade and writes an **order plan** --
       a JSON file containing the exact MCP tool calls to make.
    2. The Claude session reads that plan, makes the calls, and writes a
       **results file**.
    3. This package reads the results and reconciles the journal.

That indirection is not a workaround, it is the useful shape. It puts a
readable artifact between "the algorithm decided" and "money moved," which
means you can inspect exactly what is about to happen before it happens, and
you have a durable record of what did happen afterward. It also makes the
whole live path testable without a broker.

A plan is single-use and carries an expiry. A plan built on a 10:05 quote is
not valid at 15:50, and executing a stale plan is exactly the kind of thing
that looks fine in a log and is wrong in the account.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from .live import STATE_DIR, JournalEntry, TradingJournal

PLAN_PATH = os.path.join(STATE_DIR, "pending_plan.json")
RESULTS_PATH = os.path.join(STATE_DIR, "plan_results.json")

# Plans go stale fast. Past this, prices have moved and the sizing that
# produced the plan no longer reflects the market.
PLAN_TTL_MINUTES = 15

# Tool names on https://agent.robinhood.com/mcp/trading. If the server renames
# one, change it here and nowhere else.
TOOL_GET_ACCOUNT = "get_account"
TOOL_GET_POSITIONS = "get_positions"
TOOL_GET_QUOTE = "get_quote"
TOOL_PLACE_ORDER = "place_order"
TOOL_GET_ORDER = "get_order"


class PlanError(RuntimeError):
    """Raised when a plan is malformed, expired, or already consumed."""


@dataclass
class PlannedCall:
    """One MCP tool call, fully specified."""

    journal_key: str
    tool: str
    arguments: dict
    description: str


@dataclass
class OrderPlan:
    """A set of MCP calls to execute, with provenance and an expiry."""

    plan_id: str
    created_at: str
    expires_at: str
    symbol: str
    price_at_planning: float
    account_equity: float
    calls: List[PlannedCall] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def is_expired(self, now=None):
        now = now or datetime.now(timezone.utc)
        return now > datetime.fromisoformat(self.expires_at)

    def total_notional(self):
        return sum(c.arguments.get("amount_in_dollars", 0) for c in self.calls)


def build_plan(intents, symbol, price, equity, notes=None, ttl_minutes=PLAN_TTL_MINUTES):
    """Render vetted order intents into an executable plan.

    Args:
        intents: OrderIntent objects from LiveSession.build_plan, each
            carrying a `journal_key`.
        symbol: Ticker being traded.
        price: Mark used for sizing, recorded so drift is auditable.
        equity: Account equity at planning time.
        notes: Human-readable context to carry alongside the calls.

    Returns:
        OrderPlan, or None when there is nothing to do.
    """
    if not intents:
        return None

    now = datetime.now(timezone.utc)
    plan = OrderPlan(
        plan_id=now.strftime("%Y%m%dT%H%M%SZ"),
        created_at=now.isoformat(),
        expires_at=(now + timedelta(minutes=ttl_minutes)).isoformat(),
        symbol=symbol,
        price_at_planning=round(price, 4),
        account_equity=round(equity, 2),
        notes=list(notes or []),
    )

    for intent in intents:
        key = getattr(intent, "journal_key", None)
        if key is None:
            raise PlanError(
                f"intent {intent.side} ${intent.notional} has no journal_key; "
                f"it did not come from LiveSession.build_plan"
            )
        plan.calls.append(
            PlannedCall(
                journal_key=key,
                tool=TOOL_PLACE_ORDER,
                arguments={
                    "symbol": intent.symbol,
                    "side": intent.side,
                    # Notional orders let a small balance buy fractional SPY
                    # instead of being stuck at whole shares.
                    "amount_in_dollars": round(intent.notional, 2),
                    "type": "market",
                    "time_in_force": "gfd",
                },
                description=f"{intent.side.upper()} ${intent.notional:.2f} "
                            f"{intent.symbol} ({intent.reason})",
            )
        )
    return plan


def write_plan(plan, path=None, journal=None):
    """Persist a plan and mark its orders as in-flight.

    The journal entries are written *before* the plan file exists, so a crash
    at any point leaves the affected rungs blocked rather than free to retry.
    Preflight refuses to run again while anything is stuck in "submitting".
    """
    path = path or PLAN_PATH
    journal = journal or TradingJournal()

    for call in plan.calls:
        journal.record(
            JournalEntry(
                key=call.journal_key,
                date=datetime.now().strftime("%Y-%m-%d"),
                symbol=call.arguments["symbol"],
                side=call.arguments["side"],
                rung=_rung_from_key(call.journal_key),
                notional=call.arguments["amount_in_dollars"],
                status="submitting",
                note=f"plan {plan.plan_id}",
            )
        )

    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = asdict(plan)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)
    return path


def read_plan(path=None, now=None):
    """Load a pending plan, refusing expired ones."""
    path = path or PLAN_PATH
    if not os.path.exists(path):
        return None
    try:
        with open(path) as fh:
            raw = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise PlanError(f"plan at {path} is unreadable: {exc}")

    plan = OrderPlan(
        **{**raw, "calls": [PlannedCall(**c) for c in raw.get("calls", [])]}
    )
    if plan.is_expired(now):
        raise PlanError(
            f"plan {plan.plan_id} expired at {plan.expires_at}. Prices have "
            f"moved; discard it and re-run to build a fresh one."
        )
    return plan


def clear_plan(path=None):
    path = path or PLAN_PATH
    if os.path.exists(path):
        os.unlink(path)


def apply_results(results, journal=None, plan_path=None):
    """Reconcile MCP execution results back into the journal.

    Args:
        results: List of dicts, one per executed call:
            {"journal_key": str, "status": "filled"|"submitted"|"rejected",
             "order_id": str|None, "filled_price": float|None,
             "filled_shares": float|None, "error": str|None}

    Returns:
        (applied, problems). Anything left in "submitting" afterwards is
        reported as a problem, because an unaccounted order is the one case
        that genuinely needs a human looking at the brokerage account.
    """
    journal = journal or TradingJournal()
    applied, problems = [], []

    for row in results:
        key = row.get("journal_key")
        if not key:
            problems.append(f"result with no journal_key: {row}")
            continue
        if key not in journal.entries:
            problems.append(f"result for unknown journal key {key}")
            continue

        status = row.get("status", "rejected")
        if status not in ("filled", "submitted", "rejected"):
            problems.append(f"{key}: unrecognized status {status!r}")
            status = "rejected"

        journal.update(
            key,
            status=status,
            broker_order_id=row.get("order_id"),
            filled_price=row.get("filled_price"),
            filled_shares=row.get("filled_shares"),
            note=row.get("error") or row.get("note", ""),
        )
        applied.append(key)

    for entry in journal.open_submissions():
        problems.append(
            f"{entry.key} still marked 'submitting' -- no result was reported. "
            f"Check the Robinhood account directly before trading again."
        )

    clear_plan(plan_path)
    return applied, problems


SNAPSHOT_PATH = os.path.join(STATE_DIR, "account_snapshot.json")

# An account snapshot older than this cannot be trusted for sizing.
SNAPSHOT_TTL_MINUTES = 10


def read_account_snapshot(path=None, now=None, ttl_minutes=SNAPSHOT_TTL_MINUTES):
    """Load broker cash/shares/price captured by the Claude session.

    Live sizing must never come from local paper state -- that is the drift
    failure this whole module exists to avoid. The snapshot is the only
    sanctioned source, and it expires, because sizing off a half-hour-old
    balance is its own kind of wrong.

    Expected shape:
        {"captured_at": ISO8601, "cash": float, "symbol": "SPY",
         "shares": float, "price": float}

    Raises:
        PlanError: missing, malformed, or stale. All mean: do not trade.
    """
    path = path or SNAPSHOT_PATH
    if not os.path.exists(path):
        raise PlanError(
            f"No account snapshot at {path}. Run `python run_agent.py live "
            f"--arm` and follow the printed instructions to capture one."
        )

    try:
        with open(path) as fh:
            snap = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise PlanError(f"account snapshot is unreadable: {exc}")

    required = ("captured_at", "cash", "shares", "price")
    missing = [f for f in required if f not in snap]
    if missing:
        raise PlanError(f"account snapshot missing field(s): {', '.join(missing)}")

    try:
        captured = datetime.fromisoformat(snap["captured_at"])
    except ValueError as exc:
        raise PlanError(f"snapshot captured_at is not valid ISO8601: {exc}")

    if captured.tzinfo is None:
        captured = captured.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)

    age = (now - captured).total_seconds() / 60
    if age > ttl_minutes:
        raise PlanError(
            f"account snapshot is {age:.0f} minutes old (limit {ttl_minutes}). "
            f"Capture a fresh one -- sizing off a stale balance is unsafe."
        )
    if age < -2:
        raise PlanError("snapshot captured_at is in the future; check the clock")

    for numeric in ("cash", "shares", "price"):
        try:
            snap[numeric] = float(snap[numeric])
        except (TypeError, ValueError):
            raise PlanError(f"snapshot field {numeric!r} is not a number")

    if snap["price"] <= 0:
        raise PlanError("snapshot price must be positive")
    if snap["cash"] < 0 or snap["shares"] < 0:
        raise PlanError("snapshot cash and shares cannot be negative")

    return snap


def render_snapshot_instructions(symbol="SPY", path=None):
    """Instructions for capturing an account snapshot via the MCP tools."""
    path = path or SNAPSHOT_PATH
    return "\n".join([
        "=" * 68,
        "ARM: capture a live account snapshot",
        "=" * 68,
        "",
        "  In a Claude Code session with robinhood-trading connected, run:",
        "",
        f"    1. {TOOL_GET_ACCOUNT}   {{}}",
        f"    2. {TOOL_GET_POSITIONS} {{}}",
        f"    3. {TOOL_GET_QUOTE}     {{\"symbol\": \"{symbol}\"}}",
        "",
        f"  Then write {path}:",
        "",
        "    {",
        '      "captured_at": "<ISO8601 UTC, e.g. 2026-07-27T14:32:00+00:00>",',
        '      "cash":   <buying_power from get_account>,',
        f'      "symbol": "{symbol}",',
        f'      "shares": <quantity held in {symbol}, or 0>,',
        '      "price":  <last price from get_quote>',
        "    }",
        "",
        f"  The snapshot expires after {SNAPSHOT_TTL_MINUTES} minutes.",
        "  Then run: python run_agent.py live --live --confirm",
        "=" * 68,
    ])


def _rung_from_key(key):
    """Recover the rung from an idempotency key, tolerating malformed input."""
    try:
        return float(key.rsplit("|", 1)[1])
    except (IndexError, ValueError):
        return 0.0


def render_instructions(plan):
    """Human- and agent-readable execution instructions for a plan.

    Printed by `run_agent.py live`. Paste into a Claude Code session that has
    the robinhood-trading MCP server connected.
    """
    lines = [
        "=" * 68,
        f"ORDER PLAN {plan.plan_id}",
        "=" * 68,
        f"  symbol            {plan.symbol}",
        f"  price at planning ${plan.price_at_planning:.2f}",
        f"  account equity    ${plan.account_equity:.2f}",
        f"  total notional    ${plan.total_notional():.2f}",
        f"  expires           {plan.expires_at} (UTC)",
        "",
    ]
    for note in plan.notes:
        lines.append(f"  note: {note}")
    if plan.notes:
        lines.append("")

    lines.append(f"  {len(plan.calls)} call(s) to execute:")
    for i, call in enumerate(plan.calls, 1):
        lines.append(f"    {i}. {call.description}")
        lines.append(f"       tool: {call.tool}")
        lines.append(f"       args: {json.dumps(call.arguments)}")
    lines += [
        "",
        "  To execute, in a Claude Code session with robinhood-trading connected:",
        "",
        "    Read state/pending_plan.json, make each MCP call listed in it,",
        "    then write state/plan_results.json as a JSON list of",
        "    {journal_key, status, order_id, filled_price, filled_shares, error}",
        "    and run: python run_agent.py reconcile",
        "",
        "  Nothing has been sent yet. Deleting state/pending_plan.json cancels",
        "  the plan -- then run `python run_agent.py reconcile --abandon` to",
        "  release the journal entries.",
        "=" * 68,
    ]
    return "\n".join(lines)
