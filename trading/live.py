"""Live execution path.

The backtester can be wrong and cost you nothing. This module can be wrong and
cost you money, so it is built around a different assumption: **every failure
mode is assumed to happen, and the safe outcome is "no order sent."**

The specific failures this guards against, in rough order of how likely they
are to bite:

* **Double submission.** Running the agent twice in one day -- a cron overlap,
  a manual re-run, a retried MCP call -- must not buy twice. Every order is
  keyed by (date, symbol, side, rung) in a journal that is written *before*
  submission, so a crash mid-flight leaves evidence rather than ambiguity.
* **Stale data.** Acting on yesterday's bar because the feed did not update is
  worse than not trading. Bars older than a threshold refuse to trade.
* **Closed market.** Orders queued outside regular hours fill at the next
  open, at a price nobody evaluated. Blocked by default.
* **Local/broker divergence.** The paper book drifting from the real account
  turns every later decision into fiction. Live sizing always reads positions
  from the broker, never from local state.
* **Runaway agent.** A kill switch file halts everything, checked on every
  cycle, and it fails closed if it cannot be read.

Execution itself goes through the order-plan bridge rather than calling MCP
tools directly. See `plan_bridge.py` for why.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, time, timedelta, timezone
from typing import Dict, List, Optional

from .broker import OrderIntent
from .risk import RiskManager
from .strategy import generate_orders

STATE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "state"
)
KILL_SWITCH = os.path.join(STATE_DIR, "HALT")
RISK_STATE = os.path.join(STATE_DIR, "risk_state.json")

# US equity regular trading hours, in US/Eastern.
MARKET_OPEN = time(9, 30)
MARKET_CLOSE = time(16, 0)

# Refuse to trade on a bar older than this many calendar days. Three days
# covers a normal weekend; anything more means the feed is broken.
MAX_BAR_AGE_DAYS = 3


class PreflightFailure(RuntimeError):
    """Raised when a safety check fails. Always means: do not trade."""


@dataclass
class JournalEntry:
    """One recorded order attempt.

    Written before submission, updated after. An entry stuck in "submitting"
    means the process died mid-flight and the account needs manual inspection
    before the agent is allowed to trade that key again.
    """

    key: str  # date|symbol|side|rung -- the idempotency key
    date: str
    symbol: str
    side: str
    rung: float
    notional: float
    status: str  # submitting | submitted | filled | rejected | vetoed
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    broker_order_id: Optional[str] = None
    filled_price: Optional[float] = None
    filled_shares: Optional[float] = None
    note: str = ""


class TradingJournal:
    """Append-only record of every order the live path attempted.

    This is the idempotency backbone. It is deliberately simple and stored as
    plain JSON so you can read it, audit it, and repair it by hand at 3am
    without needing this code to be working.
    """

    def __init__(self, path=None):
        self.path = path or os.path.join(STATE_DIR, "journal.json")
        self.entries: Dict[str, JournalEntry] = {}
        self._load()

    def _load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path) as fh:
                raw = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            # A corrupt journal must not be silently discarded -- that would
            # re-enable double submission. Fail loudly instead.
            raise PreflightFailure(
                f"Journal at {self.path} is unreadable ({exc}). Inspect it by "
                f"hand before trading; deleting it risks duplicate orders."
            )
        self.entries = {k: JournalEntry(**v) for k, v in raw.items()}

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = f"{self.path}.tmp"
        # Write-then-rename, so a crash cannot leave a half-written journal.
        with open(tmp, "w") as fh:
            json.dump({k: asdict(v) for k, v in self.entries.items()}, fh, indent=2)
        os.replace(tmp, self.path)

    @staticmethod
    def make_key(date, symbol, side, rung):
        return f"{date}|{symbol}|{side}|{rung}"

    def already_attempted(self, key):
        """True if this exact rung already fired today, in any terminal state.

        Rejected orders count as attempted. If a rung was rejected once, the
        cause (no cash, halted sleeve) will almost certainly still hold, and
        retrying in a loop is how you generate a hundred rejected orders.
        """
        return key in self.entries

    def open_submissions(self):
        """Entries that never reached a terminal state."""
        return [e for e in self.entries.values() if e.status == "submitting"]

    def record(self, entry):
        self.entries[entry.key] = entry
        self.save()
        return entry

    def update(self, key, **changes):
        entry = self.entries.get(key)
        if entry is None:
            raise KeyError(f"no journal entry for {key}")
        for field_name, value in changes.items():
            setattr(entry, field_name, value)
        self.save()
        return entry

    def for_date(self, date):
        return [e for e in self.entries.values() if e.date == date]


def kill_switch_engaged(path=None):
    """Check the halt file. Fails closed.

    If the file cannot be read for any reason, that counts as engaged. An
    unreadable kill switch is not a working kill switch.
    """
    path = path or KILL_SWITCH
    try:
        if not os.path.exists(path):
            return False, ""
        with open(path) as fh:
            return True, fh.read().strip() or "kill switch file present"
    except OSError as exc:
        return True, f"kill switch unreadable ({exc}) -- treating as engaged"


def engage_kill_switch(reason, path=None):
    path = path or KILL_SWITCH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(f"{datetime.now(timezone.utc).isoformat()} {reason}\n")
    return path


def market_is_open(now=None):
    """Whether US equities are in regular hours.

    Weekends and the clock only. Holidays are handled by the data feed: on a
    holiday no new bar appears, and the staleness check refuses to trade.
    """
    try:
        from zoneinfo import ZoneInfo

        now = now or datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        now = now or datetime.now()

    if now.weekday() >= 5:
        return False, f"{now:%A} -- market closed"
    if not MARKET_OPEN <= now.time() <= MARKET_CLOSE:
        return False, f"{now:%H:%M} ET is outside 09:30-16:00"
    return True, "open"


def check_bar_freshness(bar_date, now=None, max_age_days=MAX_BAR_AGE_DAYS):
    """Refuse to act on a stale bar."""
    now = now or datetime.now()
    if hasattr(bar_date, "to_pydatetime"):
        bar_date = bar_date.to_pydatetime()
    age = (now.date() - bar_date.date()).days
    if age > max_age_days:
        return False, f"latest bar is {age} days old -- data feed is stale"
    return True, f"bar is {age} day(s) old"


@dataclass
class LiveConfig:
    """Runtime gates for live trading. All default to the safe value."""

    # Master switch. Must be exactly True.
    enabled: bool = False

    # Permit trading outside regular hours. Almost always wrong.
    allow_closed_market: bool = False

    # Cap on total dollars the agent may send in one session, independent of
    # the risk manager. A backstop against a sizing bug.
    max_session_notional: float = 200.0

    # Refuse any single order above this, regardless of sleeve percentages.
    max_order_notional: float = 100.0

    symbol: str = "SPY"
    sleeve: str = "equity_ladder"


class LiveSession:
    """Runs one live trading cycle: preflight, signal, risk, plan.

    This class produces an *order plan*. It does not submit anything itself --
    submission is the plan bridge's job, and keeping the two apart means the
    decision logic here is fully testable without any broker in the loop.
    """

    def __init__(self, config, ladder_config, risk_manager=None, journal=None):
        self.config = config
        self.ladder = ladder_config
        self.risk = risk_manager or RiskManager()
        self.journal = journal or TradingJournal()
        self.notes: List[str] = []

    def preflight(self, bar_date, now=None):
        """Every check that must pass before any order is considered.

        Raises:
            PreflightFailure: on the first failure, with the reason. Callers
                should treat any failure as "do nothing today."
        """
        if self.config.enabled is not True:
            raise PreflightFailure(
                "live trading not enabled (LiveConfig.enabled must be exactly True)"
            )

        engaged, reason = kill_switch_engaged()
        if engaged:
            raise PreflightFailure(f"kill switch engaged: {reason}")

        stranded = self.journal.open_submissions()
        if stranded:
            keys = ", ".join(e.key for e in stranded)
            raise PreflightFailure(
                f"{len(stranded)} order(s) stuck mid-submission ({keys}). "
                f"Check the account by hand, reconcile the journal, then rerun."
            )

        fresh, why = check_bar_freshness(bar_date, now)
        if not fresh:
            raise PreflightFailure(why)
        self.notes.append(why)

        is_open, why = market_is_open(now)
        if not is_open and not self.config.allow_closed_market:
            raise PreflightFailure(f"market closed: {why}")
        if not is_open:
            self.notes.append(f"WARNING: trading with market closed ({why})")

        return True

    def build_plan(self, bar, broker_cash, broker_shares, price, today=None):
        """Turn today's signal into a vetted list of order intents.

        Sizing reads `broker_cash` and `broker_shares`, which must come from
        the *broker*, not from local state. Live sizing off a drifted local
        book is how small errors compound into large ones.

        Returns:
            (intents, skipped) where `skipped` explains every rung that fired
            but produced no order, so nothing is silently dropped.
        """
        today = today or datetime.now().strftime("%Y-%m-%d")
        equity = broker_cash + broker_shares * price

        self.risk.register_sleeve(self.config.sleeve, equity)
        self.risk.start_day(self.config.sleeve, equity)
        sleeve = self.risk.update(self.config.sleeve, equity)

        # Defense in depth. The risk manager's own state is persisted, but the
        # kill switch is the one gate preflight checks unconditionally, so a
        # tripped breaker escalates to it. Releasing requires `halt --release`,
        # which forces a human to look at why it tripped.
        if sleeve.halted:
            engaged, _ = kill_switch_engaged()
            if not engaged:
                engage_kill_switch(
                    f"{self.config.sleeve} halted: {sleeve.halt_reason}"
                )
                self.notes.append(
                    f"kill switch engaged automatically ({sleeve.halt_reason})"
                )

        intents, skipped = [], []
        session_notional = sum(
            e.notional for e in self.journal.for_date(today)
            if e.status in ("submitted", "filled", "submitting")
        )

        for order in generate_orders(bar, equity, broker_shares, price, self.ladder):
            key = self.journal.make_key(
                today, self.config.symbol, order.side, order.trigger_pct
            )

            if self.journal.already_attempted(key):
                skipped.append((key, "already attempted today"))
                continue

            allowed, why = self.risk.check_order(
                self.config.sleeve, order.notional, equity
            )
            if not allowed:
                self._journal_veto(key, today, order, why)
                skipped.append((key, f"risk veto: {why}"))
                continue

            if order.notional > self.config.max_order_notional:
                why = (
                    f"${order.notional:.2f} exceeds max_order_notional "
                    f"${self.config.max_order_notional:.2f}"
                )
                self._journal_veto(key, today, order, why)
                skipped.append((key, why))
                continue

            if session_notional + order.notional > self.config.max_session_notional:
                why = (
                    f"would take session total to "
                    f"${session_notional + order.notional:.2f}, over the "
                    f"${self.config.max_session_notional:.2f} cap"
                )
                self._journal_veto(key, today, order, why)
                skipped.append((key, why))
                continue

            # Reserve the notional before submission so a later rung in the
            # same cycle cannot spend the same headroom twice.
            session_notional += order.notional

            intent = OrderIntent(
                symbol=self.config.symbol,
                side=order.side,
                notional=round(order.notional, 2),
                reason=f"{order.side} rung at {order.trigger_pct}%",
            )
            intent.journal_key = key
            intents.append(intent)

        return intents, skipped

    def _journal_veto(self, key, today, order, why):
        """Record a veto so the same rung does not retry all session."""
        self.journal.record(
            JournalEntry(
                key=key,
                date=today,
                symbol=self.config.symbol,
                side=order.side,
                rung=order.trigger_pct,
                notional=round(order.notional, 2),
                status="vetoed",
                note=why,
            )
        )
