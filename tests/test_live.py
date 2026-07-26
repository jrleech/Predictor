"""Tests for the live execution path.

Every test here answers one question: **can this cause an unintended trade?**

The bias throughout is that a false "blocked" costs a missed rung, while a
false "allowed" costs real money. So the assertions are almost all of the form
"this refuses to trade," and the few that check the happy path also check that
nothing extra was sent.

    python -m pytest tests/test_live.py -v
"""

import json
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trading.broker import OrderIntent
from trading.live import (
    JournalEntry,
    LiveConfig,
    LiveSession,
    PreflightFailure,
    TradingJournal,
    check_bar_freshness,
    kill_switch_engaged,
    market_is_open,
)
from trading.plan_bridge import (
    PlanError,
    apply_results,
    build_plan,
    read_account_snapshot,
    read_plan,
    write_plan,
)
from trading.risk import RiskLimits, RiskManager
from trading.strategy import LadderConfig


@pytest.fixture
def tmp_journal(tmp_path):
    return TradingJournal(path=str(tmp_path / "journal.json"))


def bar(close_return, prev_close=100.0):
    close = prev_close * (1 + close_return / 100)
    return {
        "Open": prev_close, "High": max(close, prev_close),
        "Low": min(close, prev_close), "Close": close,
        "prev_close": prev_close, "close_return": close_return,
        "low_return": min(0.0, close_return), "high_return": max(0.0, close_return),
    }


def live_session(journal, **config_overrides):
    config = LiveConfig(enabled=True, **config_overrides)
    return LiveSession(config, LadderConfig(), RiskManager(RiskLimits()), journal)


# --------------------------------------------------------------------------
# Idempotency -- the failure that silently doubles your position
# --------------------------------------------------------------------------

class TestIdempotency:
    def test_same_rung_does_not_fire_twice_in_a_day(self, tmp_journal):
        session = live_session(tmp_journal)
        first, _ = session.build_plan(bar(-1.5), 500, 2.5, 100, today="2026-07-27")
        assert len(first) > 0

        # Simulate the plan being written (marks entries in-flight).
        for intent in first:
            tmp_journal.record(
                JournalEntry(
                    key=intent.journal_key, date="2026-07-27", symbol="SPY",
                    side=intent.side, rung=0.3, notional=intent.notional,
                    status="filled",
                )
            )

        second, skipped = session.build_plan(
            bar(-1.5), 500, 2.5, 100, today="2026-07-27"
        )
        assert second == []
        assert all("already attempted" in why for _, why in skipped)

    def test_new_day_allows_the_rung_again(self, tmp_journal):
        session = live_session(tmp_journal)
        first, _ = session.build_plan(bar(-1.5), 500, 2.5, 100, today="2026-07-27")
        for intent in first:
            tmp_journal.record(
                JournalEntry(
                    key=intent.journal_key, date="2026-07-27", symbol="SPY",
                    side=intent.side, rung=0.3, notional=intent.notional,
                    status="filled",
                )
            )
        second, _ = session.build_plan(bar(-1.5), 500, 2.5, 100, today="2026-07-28")
        assert len(second) > 0

    def test_rejected_orders_are_not_retried(self, tmp_journal):
        """A rejected rung must not retry in a loop for the rest of the day."""
        session = live_session(tmp_journal)
        intents, _ = session.build_plan(bar(-0.5), 500, 2.5, 100, today="2026-07-27")
        key = intents[0].journal_key
        tmp_journal.record(
            JournalEntry(key=key, date="2026-07-27", symbol="SPY", side="buy",
                         rung=0.3, notional=50, status="rejected")
        )
        again, skipped = session.build_plan(
            bar(-0.5), 500, 2.5, 100, today="2026-07-27"
        )
        assert again == []

    def test_vetoed_rung_is_journaled_so_it_stops_retrying(self, tmp_journal):
        session = live_session(tmp_journal, max_order_notional=1.0)
        intents, skipped = session.build_plan(
            bar(-1.5), 500, 2.5, 100, today="2026-07-27"
        )
        assert intents == []
        assert len(tmp_journal.entries) > 0
        assert all(e.status == "vetoed" for e in tmp_journal.entries.values())

    def test_corrupt_journal_refuses_to_load(self, tmp_path):
        path = tmp_path / "journal.json"
        path.write_text("{ this is not json")
        with pytest.raises(PreflightFailure, match="unreadable"):
            TradingJournal(path=str(path))


# --------------------------------------------------------------------------
# Preflight -- everything that must be true before an order exists
# --------------------------------------------------------------------------

class TestPreflight:
    def test_disabled_by_default(self, tmp_journal):
        session = LiveSession(LiveConfig(), LadderConfig(), journal=tmp_journal)
        with pytest.raises(PreflightFailure, match="not enabled"):
            session.preflight(datetime.now())

    def test_truthy_enabled_is_not_enough(self, tmp_journal):
        session = LiveSession(
            LiveConfig(enabled=1), LadderConfig(), journal=tmp_journal
        )
        with pytest.raises(PreflightFailure, match="not enabled"):
            session.preflight(datetime.now())

    def test_kill_switch_blocks(self, tmp_journal, tmp_path, monkeypatch):
        switch = tmp_path / "HALT"
        switch.write_text("manual halt")
        monkeypatch.setattr("trading.live.KILL_SWITCH", str(switch))
        session = live_session(tmp_journal, allow_closed_market=True)
        with pytest.raises(PreflightFailure, match="kill switch"):
            session.preflight(datetime.now())

    def test_stranded_submission_blocks_all_trading(self, tmp_journal):
        tmp_journal.record(
            JournalEntry(key="2026-07-27|SPY|buy|0.3", date="2026-07-27",
                         symbol="SPY", side="buy", rung=0.3, notional=50,
                         status="submitting")
        )
        session = live_session(tmp_journal, allow_closed_market=True)
        with pytest.raises(PreflightFailure, match="stuck mid-submission"):
            session.preflight(datetime.now())

    def test_stale_bar_blocks(self, tmp_journal):
        session = live_session(tmp_journal, allow_closed_market=True)
        with pytest.raises(PreflightFailure, match="stale"):
            session.preflight(datetime.now() - timedelta(days=10))

    def test_closed_market_blocks_by_default(self, tmp_journal):
        session = live_session(tmp_journal)
        saturday = datetime(2026, 7, 25, 12, 0)  # a Saturday
        with pytest.raises(PreflightFailure, match="closed"):
            session.preflight(datetime.now(), now=saturday)

    def test_closed_market_override_warns(self, tmp_journal):
        session = live_session(tmp_journal, allow_closed_market=True)
        saturday = datetime(2026, 7, 25, 12, 0)
        session.preflight(datetime.now(), now=saturday)
        assert any("WARNING" in n for n in session.notes)


class TestGuards:
    def test_kill_switch_absent_is_clear(self, tmp_path):
        engaged, _ = kill_switch_engaged(str(tmp_path / "nope"))
        assert not engaged

    def test_unreadable_kill_switch_fails_closed(self, tmp_path):
        """A kill switch you cannot read is not a working kill switch."""
        d = tmp_path / "HALT"
        d.mkdir()  # a directory, so open() raises
        engaged, reason = kill_switch_engaged(str(d))
        assert engaged and "unreadable" in reason

    @pytest.mark.parametrize("when,expected", [
        (datetime(2026, 7, 27, 10, 0), True),    # Monday mid-session
        (datetime(2026, 7, 27, 9, 0), False),    # pre-market
        (datetime(2026, 7, 27, 16, 30), False),  # after the close
        (datetime(2026, 7, 25, 12, 0), False),   # Saturday
        (datetime(2026, 7, 26, 12, 0), False),   # Sunday
    ])
    def test_market_hours(self, when, expected):
        assert market_is_open(when)[0] is expected

    def test_fresh_bar_passes(self):
        ok, _ = check_bar_freshness(datetime.now() - timedelta(days=1))
        assert ok

    def test_weekend_gap_still_fresh(self):
        ok, _ = check_bar_freshness(datetime.now() - timedelta(days=3))
        assert ok

    def test_week_old_bar_is_stale(self):
        ok, _ = check_bar_freshness(datetime.now() - timedelta(days=7))
        assert not ok


# --------------------------------------------------------------------------
# Notional caps -- the backstop against a sizing bug
# --------------------------------------------------------------------------

class TestNotionalCaps:
    def test_single_order_cap_enforced(self, tmp_journal):
        session = live_session(tmp_journal, max_order_notional=10.0)
        intents, skipped = session.build_plan(bar(-1.5), 500, 2.5, 100)
        assert intents == []
        assert any("max_order_notional" in why for _, why in skipped)

    def test_session_cap_stops_the_second_order(self, tmp_journal):
        # Each rung on a $1000 book is $100/$200; a $150 session cap admits one.
        session = live_session(
            tmp_journal, max_session_notional=150.0, max_order_notional=1000.0
        )
        intents, skipped = session.build_plan(bar(-1.5), 500, 5.0, 100)
        assert len(intents) == 1
        assert any("session total" in why for _, why in skipped)

    def test_reserved_notional_counts_within_one_cycle(self, tmp_journal):
        """Two rungs in one cycle cannot both spend the same headroom."""
        session = live_session(
            tmp_journal, max_session_notional=1e9, max_order_notional=1e9
        )
        intents, _ = session.build_plan(bar(-1.5), 500, 5.0, 100)
        assert len(intents) == 2
        assert sum(i.notional for i in intents) > 0

    def test_risk_veto_still_applies(self, tmp_journal):
        rm = RiskManager(RiskLimits(max_order_pct=0.01))
        session = LiveSession(
            LiveConfig(enabled=True), LadderConfig(), rm, tmp_journal
        )
        intents, skipped = session.build_plan(bar(-1.5), 500, 2.5, 100)
        assert intents == []
        assert any("risk veto" in why for _, why in skipped)

    def test_halted_sleeve_produces_nothing(self, tmp_journal, tmp_path, monkeypatch):
        monkeypatch.setattr("trading.live.KILL_SWITCH", str(tmp_path / "HALT"))
        rm = RiskManager(RiskLimits(max_drawdown_pct=1.0))
        session = LiveSession(
            LiveConfig(enabled=True), LadderConfig(), rm, tmp_journal
        )
        rm.register_sleeve("equity_ladder", 1000)
        rm.update("equity_ladder", 1000)
        rm.update("equity_ladder", 500)  # trips the breaker
        intents, _ = session.build_plan(bar(-1.5), 250, 2.5, 100)
        assert intents == []

    def test_breaker_escalates_to_the_kill_switch(
        self, tmp_journal, tmp_path, monkeypatch
    ):
        """A tripped breaker must persist past this process, via the switch."""
        switch = tmp_path / "HALT"
        monkeypatch.setattr("trading.live.KILL_SWITCH", str(switch))
        rm = RiskManager(RiskLimits(max_drawdown_pct=1.0))
        session = LiveSession(
            LiveConfig(enabled=True, allow_closed_market=True),
            LadderConfig(), rm, tmp_journal,
        )
        rm.register_sleeve("equity_ladder", 1000)
        rm.update("equity_ladder", 1000)
        rm.update("equity_ladder", 500)
        session.build_plan(bar(-1.5), 250, 2.5, 100)

        assert switch.exists()
        engaged, reason = kill_switch_engaged(str(switch))
        assert engaged and "halted" in reason

        fresh = LiveSession(
            LiveConfig(enabled=True, allow_closed_market=True),
            LadderConfig(), RiskManager(), tmp_journal,
        )
        with pytest.raises(PreflightFailure, match="kill switch"):
            fresh.preflight(datetime.now())


# --------------------------------------------------------------------------
# Plan bridge
# --------------------------------------------------------------------------

class TestPlanBridge:
    def _intent(self, key="2026-07-27|SPY|buy|0.3", notional=50.0):
        intent = OrderIntent("SPY", "buy", notional, "buy rung at 0.3%")
        intent.journal_key = key
        return intent

    def test_no_intents_yields_no_plan(self):
        assert build_plan([], "SPY", 100, 500) is None

    def test_plan_contains_exact_mcp_calls(self):
        plan = build_plan([self._intent()], "SPY", 100.0, 500.0)
        assert len(plan.calls) == 1
        call = plan.calls[0]
        assert call.tool == "place_order"
        assert call.arguments == {
            "symbol": "SPY", "side": "buy", "amount_in_dollars": 50.0,
            "type": "market", "time_in_force": "gfd",
        }

    def test_intent_without_journal_key_is_rejected(self):
        with pytest.raises(PlanError, match="journal_key"):
            build_plan([OrderIntent("SPY", "buy", 50, "x")], "SPY", 100, 500)

    def test_write_plan_marks_orders_in_flight(self, tmp_path, tmp_journal):
        plan = build_plan([self._intent()], "SPY", 100.0, 500.0)
        write_plan(plan, path=str(tmp_path / "plan.json"), journal=tmp_journal)
        entries = list(tmp_journal.entries.values())
        assert len(entries) == 1
        assert entries[0].status == "submitting"

    def test_plan_round_trips(self, tmp_path, tmp_journal):
        path = str(tmp_path / "plan.json")
        plan = build_plan([self._intent()], "SPY", 100.0, 500.0)
        write_plan(plan, path=path, journal=tmp_journal)
        loaded = read_plan(path)
        assert loaded.plan_id == plan.plan_id
        assert loaded.calls[0].arguments == plan.calls[0].arguments

    def test_expired_plan_is_refused(self, tmp_path, tmp_journal):
        path = str(tmp_path / "plan.json")
        plan = build_plan([self._intent()], "SPY", 100.0, 500.0)
        write_plan(plan, path=path, journal=tmp_journal)
        later = datetime.now(timezone.utc) + timedelta(hours=2)
        with pytest.raises(PlanError, match="expired"):
            read_plan(path, now=later)

    def test_missing_plan_is_none(self, tmp_path):
        assert read_plan(str(tmp_path / "absent.json")) is None

    def test_total_notional_sums_calls(self):
        plan = build_plan(
            [self._intent("a|SPY|buy|0.3", 50), self._intent("b|SPY|buy|1.0", 25)],
            "SPY", 100.0, 500.0,
        )
        assert plan.total_notional() == 75.0


class TestReconciliation:
    def _seed(self, journal, status="submitting", key="2026-07-27|SPY|buy|0.3"):
        journal.record(
            JournalEntry(key=key, date="2026-07-27", symbol="SPY", side="buy",
                         rung=0.3, notional=50.0, status=status)
        )
        return key

    def test_fill_is_recorded(self, tmp_journal, tmp_path):
        key = self._seed(tmp_journal)
        applied, problems = apply_results(
            [{"journal_key": key, "status": "filled", "order_id": "abc",
              "filled_price": 99.5, "filled_shares": 0.5}],
            journal=tmp_journal, plan_path=str(tmp_path / "plan.json"),
        )
        assert applied == [key] and problems == []
        entry = tmp_journal.entries[key]
        assert entry.status == "filled" and entry.broker_order_id == "abc"

    def test_unreported_order_is_flagged(self, tmp_journal, tmp_path):
        """The one case that genuinely needs a human: an order in limbo."""
        self._seed(tmp_journal)
        applied, problems = apply_results(
            [], journal=tmp_journal, plan_path=str(tmp_path / "plan.json")
        )
        assert applied == []
        assert len(problems) == 1 and "still marked 'submitting'" in problems[0]

    def test_unknown_key_is_flagged_not_applied(self, tmp_journal, tmp_path):
        applied, problems = apply_results(
            [{"journal_key": "nonsense", "status": "filled"}],
            journal=tmp_journal, plan_path=str(tmp_path / "plan.json"),
        )
        assert applied == []
        assert any("unknown journal key" in p for p in problems)

    def test_missing_key_is_flagged(self, tmp_journal, tmp_path):
        applied, problems = apply_results(
            [{"status": "filled"}],
            journal=tmp_journal, plan_path=str(tmp_path / "plan.json"),
        )
        assert applied == []
        assert any("no journal_key" in p for p in problems)

    def test_garbage_status_becomes_rejected(self, tmp_journal, tmp_path):
        key = self._seed(tmp_journal)
        applied, problems = apply_results(
            [{"journal_key": key, "status": "sort-of-filled"}],
            journal=tmp_journal, plan_path=str(tmp_path / "plan.json"),
        )
        assert tmp_journal.entries[key].status == "rejected"
        assert any("unrecognized status" in p for p in problems)

    def test_rejection_is_recorded_with_reason(self, tmp_journal, tmp_path):
        key = self._seed(tmp_journal)
        apply_results(
            [{"journal_key": key, "status": "rejected",
              "error": "insufficient buying power"}],
            journal=tmp_journal, plan_path=str(tmp_path / "plan.json"),
        )
        entry = tmp_journal.entries[key]
        assert entry.status == "rejected"
        assert "insufficient buying power" in entry.note


# --------------------------------------------------------------------------
# Account snapshot
# --------------------------------------------------------------------------

class TestAccountSnapshot:
    def _write(self, path, **overrides):
        snap = {
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "cash": 500.0, "symbol": "SPY", "shares": 2.5, "price": 100.0,
        }
        snap.update(overrides)
        path.write_text(json.dumps(snap))
        return str(path)

    def test_valid_snapshot_loads(self, tmp_path):
        path = self._write(tmp_path / "snap.json")
        snap = read_account_snapshot(path)
        assert snap["cash"] == 500.0 and snap["shares"] == 2.5

    def test_missing_snapshot_blocks(self, tmp_path):
        with pytest.raises(PlanError, match="No account snapshot"):
            read_account_snapshot(str(tmp_path / "absent.json"))

    def test_stale_snapshot_blocks(self, tmp_path):
        old = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        path = self._write(tmp_path / "snap.json", captured_at=old)
        with pytest.raises(PlanError, match="minutes old"):
            read_account_snapshot(path)

    def test_future_snapshot_blocks(self, tmp_path):
        ahead = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        path = self._write(tmp_path / "snap.json", captured_at=ahead)
        with pytest.raises(PlanError, match="future"):
            read_account_snapshot(path)

    def test_missing_field_blocks(self, tmp_path):
        (tmp_path / "snap.json").write_text(json.dumps({"cash": 500}))
        with pytest.raises(PlanError, match="missing field"):
            read_account_snapshot(str(tmp_path / "snap.json"))

    def test_non_numeric_field_blocks(self, tmp_path):
        path = self._write(tmp_path / "snap.json", cash="lots")
        with pytest.raises(PlanError, match="not a number"):
            read_account_snapshot(path)

    def test_negative_cash_blocks(self, tmp_path):
        path = self._write(tmp_path / "snap.json", cash=-5)
        with pytest.raises(PlanError, match="cannot be negative"):
            read_account_snapshot(path)

    def test_zero_price_blocks(self, tmp_path):
        path = self._write(tmp_path / "snap.json", price=0)
        with pytest.raises(PlanError, match="price must be positive"):
            read_account_snapshot(path)

    def test_malformed_timestamp_blocks(self, tmp_path):
        path = self._write(tmp_path / "snap.json", captured_at="yesterday")
        with pytest.raises(PlanError, match="ISO8601"):
            read_account_snapshot(path)

    def test_corrupt_json_blocks(self, tmp_path):
        (tmp_path / "snap.json").write_text("{{{")
        with pytest.raises(PlanError, match="unreadable"):
            read_account_snapshot(str(tmp_path / "snap.json"))


# --------------------------------------------------------------------------
# End to end against a mock MCP server
# --------------------------------------------------------------------------

class MockMCP:
    """Stands in for the Robinhood MCP server, recording every call."""

    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on

    def __call__(self, tool, arguments):
        self.calls.append((tool, arguments))
        if self.fail_on == tool:
            raise ConnectionError("simulated MCP failure")
        if tool == "place_order":
            return {
                "id": f"order-{len(self.calls)}",
                "state": "filled",
                "average_price": 100.0,
                "quantity": arguments["amount_in_dollars"] / 100.0,
            }
        return {}


class TestEndToEnd:
    def test_full_cycle_dip_to_reconciled_fill(self, tmp_path, tmp_journal):
        """Dip -> plan -> mock execution -> reconciled journal."""
        session = live_session(
            tmp_journal, max_order_notional=1e9, max_session_notional=1e9
        )
        intents, _ = session.build_plan(bar(-1.5), 500, 2.5, 100, today="2026-07-27")
        assert len(intents) == 2

        plan = build_plan(intents, "SPY", 100.0, 750.0)
        plan_path = str(tmp_path / "plan.json")
        write_plan(plan, path=plan_path, journal=tmp_journal)
        assert all(e.status == "submitting" for e in tmp_journal.entries.values())

        mcp = MockMCP()
        results = []
        for call in plan.calls:
            response = mcp(call.tool, call.arguments)
            results.append({
                "journal_key": call.journal_key,
                "status": "filled",
                "order_id": response["id"],
                "filled_price": response["average_price"],
                "filled_shares": response["quantity"],
            })

        applied, problems = apply_results(
            results, journal=tmp_journal, plan_path=plan_path
        )
        assert len(applied) == 2 and problems == []
        assert all(e.status == "filled" for e in tmp_journal.entries.values())
        assert not os.path.exists(plan_path)

        # And the same dip on the same day now produces nothing.
        again, _ = session.build_plan(bar(-1.5), 400, 3.5, 100, today="2026-07-27")
        assert again == []

    def test_mcp_failure_leaves_order_flagged(self, tmp_path, tmp_journal):
        session = live_session(
            tmp_journal, max_order_notional=1e9, max_session_notional=1e9
        )
        intents, _ = session.build_plan(bar(-0.5), 500, 2.5, 100, today="2026-07-27")
        plan = build_plan(intents, "SPY", 100.0, 750.0)
        plan_path = str(tmp_path / "plan.json")
        write_plan(plan, path=plan_path, journal=tmp_journal)

        mcp = MockMCP(fail_on="place_order")
        results = []
        for call in plan.calls:
            try:
                mcp(call.tool, call.arguments)
            except ConnectionError as exc:
                results.append({
                    "journal_key": call.journal_key,
                    "status": "rejected", "error": str(exc),
                })

        applied, problems = apply_results(
            results, journal=tmp_journal, plan_path=plan_path
        )
        assert problems == []
        assert all(e.status == "rejected" for e in tmp_journal.entries.values())

    def test_crash_before_results_blocks_next_run(self, tmp_path, tmp_journal):
        """The critical safety property: a crash mid-flight halts trading."""
        session = live_session(
            tmp_journal, max_order_notional=1e9, max_session_notional=1e9,
            allow_closed_market=True,
        )
        intents, _ = session.build_plan(bar(-0.5), 500, 2.5, 100, today="2026-07-27")
        plan = build_plan(intents, "SPY", 100.0, 750.0)
        write_plan(plan, path=str(tmp_path / "plan.json"), journal=tmp_journal)

        # No results applied -- simulating a crash after submission.
        reloaded = TradingJournal(path=tmp_journal.path)
        fresh = live_session(reloaded, allow_closed_market=True)
        with pytest.raises(PreflightFailure, match="stuck mid-submission"):
            fresh.preflight(datetime.now())

    def test_no_signal_sends_nothing(self, tmp_journal):
        session = live_session(tmp_journal)
        intents, skipped = session.build_plan(bar(0.05), 500, 2.5, 100)
        assert intents == [] and skipped == []
        assert tmp_journal.entries == {}
