"""Tests for the ladder trading agent.

Weighted toward the invariants that protect real money -- no leverage, no
selling what you do not own, risk vetoes that actually veto, and a live broker
that stays shut unless every gate is deliberately opened.

    python -m pytest tests/test_trading.py -v
"""

import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trading.backtest import run_backtest, trades_to_frame
from trading.broker import OrderIntent, PaperBroker, RobinhoodMCPBroker
from trading.market_data import add_returns
from trading.optimize import grid_search, score_result
from trading.options import OptionsSleeve, Structure
from trading.risk import RiskLimits, RiskManager
from trading.strategy import LadderConfig, Rung, generate_orders, symmetric_config


def make_bars(n=500, seed=0, drift=0.0003, vol=0.011, mean_reversion=0.0):
    """Synthetic OHLC with optional mean reversion, for deterministic tests."""
    rng = np.random.default_rng(seed)
    rets = np.zeros(n)
    prev = 0.0
    for i in range(n):
        r = rng.normal(drift, vol) - mean_reversion * prev
        rets[i] = r
        prev = r
    close = 100 * np.exp(np.cumsum(rets))
    idx = pd.bdate_range("2015-01-02", periods=n)
    noise = np.abs(rng.normal(0, 0.004, n))
    return add_returns(
        pd.DataFrame(
            {
                "Open": close * (1 + rng.normal(0, 0.002, n)),
                "High": close * (1 + noise),
                "Low": close * (1 - noise),
                "Close": close,
                "Volume": 1e6,
            },
            index=idx,
        )
    )


def one_bar(close_return, prev_close=100.0):
    """A single synthetic session that moved a known amount."""
    close = prev_close * (1 + close_return / 100)
    return {
        "Open": prev_close,
        "High": max(close, prev_close),
        "Low": min(close, prev_close),
        "Close": close,
        "prev_close": prev_close,
        "close_return": close_return,
        "low_return": min(0.0, close_return),
        "high_return": max(0.0, close_return),
    }


# --------------------------------------------------------------------------
# Strategy
# --------------------------------------------------------------------------

class TestStrategy:
    def test_rung_rejects_bad_parameters(self):
        with pytest.raises(ValueError):
            Rung(-0.3, 0.1)
        with pytest.raises(ValueError):
            Rung(0.3, 1.5)

    def test_quiet_day_triggers_nothing(self):
        orders = generate_orders(one_bar(0.1), 1000, 5, 100, LadderConfig())
        assert orders == []

    def test_small_dip_fires_only_first_rung(self):
        orders = generate_orders(one_bar(-0.5), 1000, 5, 100, LadderConfig())
        assert [o.side for o in orders] == ["buy"]
        assert orders[0].trigger_pct == 0.3

    def test_large_dip_fires_both_rungs(self):
        orders = generate_orders(one_bar(-1.5), 1000, 5, 100, LadderConfig())
        assert len(orders) == 2
        assert all(o.side == "buy" for o in orders)
        # Deepest rung first, so the per-day cap spends on the biggest move.
        assert orders[0].trigger_pct == 1.0

    def test_rally_sells(self):
        orders = generate_orders(one_bar(1.5), 1000, 5, 100, LadderConfig())
        assert all(o.side == "sell" for o in orders)

    def test_max_exposure_blocks_further_buying(self):
        # Fully invested already: a dip must not produce a buy.
        config = LadderConfig(max_exposure=1.0)
        orders = generate_orders(one_bar(-1.5), 1000, 10, 100, config)
        assert [o for o in orders if o.side == "buy"] == []

    def test_min_exposure_blocks_further_selling(self):
        config = LadderConfig(min_exposure=0.5)
        # Position is exactly at the floor, so no sell may be generated.
        orders = generate_orders(one_bar(1.5), 1000, 5, 100, config)
        assert [o for o in orders if o.side == "sell"] == []

    def test_zero_portfolio_is_inert(self):
        assert generate_orders(one_bar(-2.0), 0, 0, 100, LadderConfig()) == []

    def test_max_rungs_per_day_caps_fills(self):
        config = symmetric_config(
            [(0.2, 0.05), (0.5, 0.05), (1.0, 0.05)], max_rungs_per_day=2
        )
        orders = generate_orders(one_bar(-2.0), 1000, 5, 100, config)
        assert len(orders) == 2

    def test_intraday_mode_uses_session_extremes(self):
        config = LadderConfig(fill_mode="intraday")
        # Closed flat, but traded down 1.2% during the session.
        bar = one_bar(0.0)
        bar["low_return"] = -1.2
        assert len(generate_orders(bar, 1000, 5, 100, config)) == 2

    def test_bad_fill_mode_rejected(self):
        with pytest.raises(ValueError):
            LadderConfig(fill_mode="magic")


# --------------------------------------------------------------------------
# Backtest invariants
# --------------------------------------------------------------------------

class TestBacktest:
    def test_equity_never_negative(self):
        result = run_backtest(make_bars(800, seed=1), LadderConfig(), 500)
        assert (result.equity_curve > 0).all()

    def test_never_uses_leverage(self):
        """Position value must never exceed portfolio value -- no margin."""
        bars = make_bars(800, seed=2)
        result = run_backtest(bars, LadderConfig(), 500)
        cash, shares = 500.0, 0.0
        for t in result.trades:
            if t.side == "buy":
                cash -= t.notional
                shares += t.shares
            else:
                cash += t.notional
                shares -= t.shares
            assert cash >= -0.01, f"went short on cash: {cash}"
            assert shares >= -1e-9, f"went short shares: {shares}"

    def test_never_sells_more_than_held(self):
        bars = make_bars(600, seed=3)
        result = run_backtest(bars, LadderConfig(), 500)
        shares = 0.0
        for t in result.trades:
            shares += t.shares if t.side == "buy" else -t.shares
            assert shares >= -1e-9

    def test_no_trading_reproduces_benchmark(self):
        """Fully invested core with unreachable rungs must track buy-and-hold."""
        bars = make_bars(500, seed=4)
        config = symmetric_config(
            [(50.0, 0.1), (60.0, 0.2)], base_allocation=1.0, slippage_pct=0.0
        )
        result = run_backtest(bars, config, 500)
        assert result.total_return_pct == pytest.approx(
            result.benchmark_return_pct, abs=0.5
        )

    def test_all_cash_config_stays_flat(self):
        bars = make_bars(400, seed=5)
        config = LadderConfig(base_allocation=0.0, max_exposure=0.0)
        result = run_backtest(bars, config, 500)
        assert np.allclose(result.equity_curve.values, 500.0)

    def test_slippage_reduces_returns(self):
        bars = make_bars(700, seed=6)
        cheap = run_backtest(bars, symmetric_config([(0.3, 0.1), (1.0, 0.2)],
                                                    slippage_pct=0.0), 500)
        pricey = run_backtest(bars, symmetric_config([(0.3, 0.1), (1.0, 0.2)],
                                                     slippage_pct=0.25), 500)
        assert pricey.total_return_pct < cheap.total_return_pct

    def test_beats_benchmark_when_mean_reversion_is_real(self):
        """Sanity check on the premise: the ladder is a mean-reversion bet.

        With strong reversion built into the data it must win. If this fails,
        the strategy logic is wrong rather than merely unprofitable.
        """
        bars = make_bars(1200, seed=7, mean_reversion=0.30)
        result = run_backtest(bars, LadderConfig(), 500)
        assert result.excess_return_pct > 0

    def test_loses_to_benchmark_on_a_pure_random_walk(self):
        """The honest converse: with no reversion, costs make it lose."""
        bars = make_bars(1200, seed=8, drift=0.0005, mean_reversion=0.0)
        result = run_backtest(bars, LadderConfig(), 500)
        assert result.excess_return_pct < 0

    def test_requires_two_bars(self):
        with pytest.raises(ValueError):
            run_backtest(make_bars(60).iloc[:1], LadderConfig(), 500)

    def test_trades_frame_shape(self):
        result = run_backtest(make_bars(300, seed=9), LadderConfig(), 500)
        df = trades_to_frame(result)
        assert len(df) == result.n_trades
        assert set(df.columns) == {
            "date", "side", "shares", "price", "notional", "trigger_pct"
        }


# --------------------------------------------------------------------------
# Optimizer
# --------------------------------------------------------------------------

class TestOptimize:
    def test_grid_search_returns_sorted_candidates(self):
        bars = make_bars(700, seed=10, mean_reversion=0.2)
        top = grid_search(bars, tier1_grid=[0.3, 0.5], tier2_grid=[1.0, 1.5],
                          size_grid=[(0.1, 0.2)], base_grid=[0.5],
                          sell_multiples=(1.0, 2.0), top_n=4, verbose=False)
        assert len(top) > 0
        assert top == sorted(top, key=lambda c: c.score, reverse=True)

    def test_grid_skips_invalid_combinations(self):
        bars = make_bars(400, seed=11)
        # tier2 <= tier1 everywhere, so nothing is valid.
        top = grid_search(bars, tier1_grid=[1.0], tier2_grid=[0.5],
                          size_grid=[(0.1, 0.2)], base_grid=[0.5],
                          sell_multiples=(1.0,), verbose=False)
        assert top == []

    def test_calmar_penalizes_drawdown(self):
        bars = make_bars(600, seed=12, mean_reversion=0.2)
        result = run_backtest(bars, LadderConfig(), 500)
        calmar = score_result(result, "calmar")
        excess = score_result(result, "excess_return")
        assert abs(calmar) <= abs(excess) or abs(result.max_drawdown_pct) < 1.0

    def test_unknown_objective_rejected(self):
        result = run_backtest(make_bars(200, seed=13), LadderConfig(), 500)
        with pytest.raises(ValueError):
            score_result(result, "vibes")


# --------------------------------------------------------------------------
# Broker
# --------------------------------------------------------------------------

class TestPaperBroker:
    def _broker(self, cash=500.0):
        tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        tmp.close()
        os.unlink(tmp.name)
        return PaperBroker(starting_cash=cash, state_file=tmp.name)

    def test_buy_reduces_cash_and_adds_shares(self):
        broker = self._broker()
        intent = OrderIntent("SPY", "buy", 100.0, "test")
        filled = broker.submit(intent, 50.0)
        assert filled.status == "filled"
        assert broker.get_cash() == pytest.approx(400.0)
        assert broker.get_position("SPY").shares > 0

    def test_cannot_buy_beyond_cash(self):
        broker = self._broker(cash=10.0)
        filled = broker.submit(OrderIntent("SPY", "buy", 1000.0, "test"), 50.0)
        # Clipped to available cash rather than going negative.
        assert filled.status == "filled"
        assert broker.get_cash() == pytest.approx(0.0, abs=0.01)
        assert broker.get_position("SPY").shares == pytest.approx(10.0 / 50.01, rel=1e-3)

    def test_cannot_sell_what_is_not_held(self):
        broker = self._broker()
        filled = broker.submit(OrderIntent("SPY", "sell", 100.0, "test"), 50.0)
        assert filled.status == "rejected"
        assert broker.get_position("SPY").shares == 0

    def test_average_cost_tracks_multiple_buys(self):
        broker = self._broker(cash=1000.0)
        broker.submit(OrderIntent("SPY", "buy", 100.0, "a"), 50.0)
        broker.submit(OrderIntent("SPY", "buy", 100.0, "b"), 100.0)
        pos = broker.get_position("SPY")
        # Bought at 50 and at 100, more shares at the lower price.
        assert 50 < pos.avg_cost < 100

    def test_state_round_trips_to_disk(self):
        broker = self._broker()
        broker.submit(OrderIntent("SPY", "buy", 100.0, "test"), 50.0)
        reloaded = PaperBroker(starting_cash=500.0, state_file=broker.state_file)
        assert reloaded.get_cash() == pytest.approx(broker.get_cash())
        assert reloaded.get_position("SPY").shares == pytest.approx(
            broker.get_position("SPY").shares
        )
        os.unlink(broker.state_file)


class TestRobinhoodBrokerSafety:
    """The live path must fail closed. These are the most important tests here."""

    def test_dry_run_by_default(self):
        broker = RobinhoodMCPBroker()
        intent = broker.submit(OrderIntent("SPY", "buy", 100.0, "test"), 500.0)
        assert intent.status == "blocked"
        assert "dry-run" in intent.note

    def test_live_without_confirm_still_blocks(self):
        """live=True alone is not enough -- confirmation defaults to refusing."""
        called = []
        broker = RobinhoodMCPBroker(executor=lambda t, a: called.append(t), live=True)
        intent = broker.submit(OrderIntent("SPY", "buy", 100.0, "test"), 500.0)
        assert intent.status == "blocked"
        assert called == []

    def test_live_truthy_but_not_true_is_rejected(self):
        broker = RobinhoodMCPBroker(live=1, confirm=lambda i: True)
        intent = broker.submit(OrderIntent("SPY", "buy", 100.0, "test"), 500.0)
        assert intent.status == "blocked"

    def test_all_gates_open_submits(self):
        sent = {}

        def executor(tool, args):
            sent["tool"] = tool
            sent["args"] = args
            return {"id": "order-123"}

        broker = RobinhoodMCPBroker(executor=executor, confirm=lambda i: True, live=True)
        intent = broker.submit(OrderIntent("SPY", "buy", 100.0, "test"), 500.0)
        assert intent.status == "submitted"
        assert intent.broker_order_id == "order-123"
        assert sent["args"]["amount_in_dollars"] == 100.0

    def test_executor_failure_is_reported_not_raised(self):
        def boom(tool, args):
            raise ConnectionError("network down")

        broker = RobinhoodMCPBroker(executor=boom, confirm=lambda i: True, live=True)
        intent = broker.submit(OrderIntent("SPY", "buy", 100.0, "test"), 500.0)
        assert intent.status == "rejected"
        assert "network down" in intent.note

    def test_missing_executor_raises_clearly(self):
        broker = RobinhoodMCPBroker(live=True, confirm=lambda i: True)
        with pytest.raises(RuntimeError, match="executor"):
            broker.refresh()


# --------------------------------------------------------------------------
# Risk
# --------------------------------------------------------------------------

class TestRiskManager:
    def test_approves_normal_order(self):
        rm = RiskManager()
        rm.register_sleeve("eq", 500)
        allowed, _ = rm.check_order("eq", 50, 500)
        assert allowed

    def test_vetoes_oversized_order(self):
        rm = RiskManager(RiskLimits(max_order_pct=0.2))
        rm.register_sleeve("eq", 500)
        allowed, reason = rm.check_order("eq", 400, 500)
        assert not allowed and "cap" in reason

    def test_drawdown_breaker_halts(self):
        rm = RiskManager(RiskLimits(max_drawdown_pct=20))
        rm.register_sleeve("eq", 500)
        rm.update("eq", 500)
        rm.update("eq", 350)  # -30% from the high-water mark
        allowed, reason = rm.check_order("eq", 10, 350)
        assert not allowed and "halted" in reason

    def test_daily_loss_breaker_halts(self):
        rm = RiskManager(RiskLimits(daily_loss_limit_pct=5))
        rm.register_sleeve("eq", 500)
        rm.start_day("eq", 500)
        rm.update("eq", 460)  # -8% on the day
        assert rm.sleeves["eq"].halted

    def test_trade_cap_enforced(self):
        rm = RiskManager(RiskLimits(max_trades_per_day=2))
        rm.register_sleeve("eq", 500)
        rm.start_day("eq", 500)
        for _ in range(2):
            assert rm.check_order("eq", 10, 500)[0]
            rm.record_trade("eq")
        allowed, reason = rm.check_order("eq", 10, 500)
        assert not allowed and "cap" in reason

    def test_sleeve_floor_halts(self):
        rm = RiskManager(RiskLimits(min_sleeve_value=100))
        rm.register_sleeve("eq", 500)
        rm.update("eq", 50)
        assert rm.sleeves["eq"].halted

    def test_halt_requires_manual_reset(self):
        rm = RiskManager(RiskLimits(max_drawdown_pct=10))
        rm.register_sleeve("eq", 500)
        rm.update("eq", 500)
        rm.update("eq", 400)
        assert rm.sleeves["eq"].halted
        rm.update("eq", 500)  # recovery alone must not re-arm
        assert rm.sleeves["eq"].halted
        rm.reset_halt("eq")
        assert not rm.sleeves["eq"].halted

    def test_reregistering_does_not_clear_a_halt(self):
        """Regression: register_sleeve used to rebuild the state from scratch.

        Because the live path re-registers on every cycle, that silently
        cleared tripped breakers and reset the high-water mark -- the breaker
        looked armed while being unable to stay tripped.
        """
        rm = RiskManager(RiskLimits(max_drawdown_pct=10))
        rm.register_sleeve("eq", 500)
        rm.update("eq", 500)
        rm.update("eq", 400)
        assert rm.sleeves["eq"].halted

        rm.register_sleeve("eq", 500)  # the live path does this every cycle
        assert rm.sleeves["eq"].halted
        assert rm.sleeves["eq"].high_water_mark == 500
        assert not rm.check_order("eq", 10, 400)[0]

    def test_halt_survives_a_new_process(self, tmp_path):
        """Regression: risk state was memory-only, so halts died with the CLI."""
        state = str(tmp_path / "risk.json")
        rm = RiskManager(RiskLimits(max_drawdown_pct=10), state_file=state)
        rm.register_sleeve("eq", 500)
        rm.update("eq", 500)
        rm.update("eq", 400)
        assert rm.sleeves["eq"].halted

        reloaded = RiskManager(RiskLimits(max_drawdown_pct=10), state_file=state)
        assert reloaded.sleeves["eq"].halted
        allowed, reason = reloaded.check_order("eq", 10, 400)
        assert not allowed and "halted" in reason

    def test_persisted_reset_also_survives(self, tmp_path):
        state = str(tmp_path / "risk.json")
        rm = RiskManager(RiskLimits(max_drawdown_pct=10), state_file=state)
        rm.register_sleeve("eq", 500)
        rm.update("eq", 500)
        rm.update("eq", 400)
        rm.reset_halt("eq")
        assert not RiskManager(RiskLimits(), state_file=state).sleeves["eq"].halted

    def test_corrupt_risk_state_fails_closed(self, tmp_path):
        state = tmp_path / "risk.json"
        state.write_text("{ broken")
        with pytest.raises(RuntimeError, match="unreadable"):
            RiskManager(RiskLimits(), state_file=str(state))

    def test_unknown_sleeve_denied(self):
        allowed, reason = RiskManager().check_order("nope", 10, 500)
        assert not allowed and "unknown" in reason

    def test_new_day_resets_trade_count(self):
        from datetime import date, timedelta
        rm = RiskManager()
        rm.register_sleeve("eq", 500)
        today = date(2026, 1, 5)
        rm.start_day("eq", 500, today)
        rm.record_trade("eq")
        rm.start_day("eq", 500, today + timedelta(days=1))
        assert rm.sleeves["eq"].trades_today == 0


# --------------------------------------------------------------------------
# Options sleeve
# --------------------------------------------------------------------------

class TestOptionsSleeve:
    def test_hundred_dollars_cannot_buy_a_real_spy_option(self):
        """The core honesty check this sleeve exists to enforce."""
        contracts, why = OptionsSleeve(100).can_afford(6.00)
        assert contracts == 0
        assert "cheaper underlying" in why

    def test_affordable_cheap_spread_is_sized(self):
        contracts, _ = OptionsSleeve(100).can_afford(0.30)
        assert contracts >= 1

    def test_spread_costing_more_than_width_is_refused(self):
        plan, why = OptionsSleeve(100).propose(
            Structure.CALL_DEBIT_SPREAD, "SPY", "2026-08-21",
            long_strike=500, short_strike=501, debit_per_contract=1.20,
        )
        assert plan is None and "cannot profit" in why

    def test_poor_risk_reward_is_refused(self):
        # $0.40 debit on a $0.50-wide spread pays 0.25:1.
        plan, why = OptionsSleeve(100, min_risk_reward=1.5).propose(
            Structure.CALL_DEBIT_SPREAD, "SPY", "2026-08-21",
            long_strike=500, short_strike=500.5, debit_per_contract=0.40,
        )
        assert plan is None and "risk/reward" in why

    def test_good_spread_is_approved(self):
        plan, why = OptionsSleeve(100).propose(
            Structure.CALL_DEBIT_SPREAD, "XYZ", "2026-08-21",
            long_strike=10, short_strike=11, debit_per_contract=0.30,
        )
        assert plan is not None and why == "approved"
        assert plan.risk_reward == pytest.approx(0.70 / 0.30, rel=1e-6)

    def test_max_loss_is_the_debit(self):
        plan, _ = OptionsSleeve(100).propose(
            Structure.CALL_DEBIT_SPREAD, "XYZ", "2026-08-21",
            long_strike=10, short_strike=11, debit_per_contract=0.30,
        )
        # $0.30 debit x 100 shares per contract.
        assert plan.total_cost == pytest.approx(30.0 * plan.contracts)
        assert plan.total_cost <= OptionsSleeve(100).max_risk_per_trade()

    def test_debit_spread_needs_short_strike(self):
        plan, why = OptionsSleeve(100).propose(
            Structure.PUT_DEBIT_SPREAD, "XYZ", "2026-08-21",
            long_strike=10, debit_per_contract=0.30,
        )
        assert plan is None and "short strike" in why

    def test_long_option_upside_is_unbounded(self):
        plan, _ = OptionsSleeve(500).propose(
            Structure.LONG_CALL, "XYZ", "2026-08-21",
            long_strike=10, debit_per_contract=0.40,
        )
        assert plan.max_profit == float("inf")

    def test_close_books_pnl_and_frees_capital(self):
        sleeve = OptionsSleeve(100)
        plan, _ = sleeve.propose(
            Structure.CALL_DEBIT_SPREAD, "XYZ", "2026-08-21",
            long_strike=10, short_strike=11, debit_per_contract=0.30,
        )
        sleeve.open(plan)
        assert sleeve.available < 100
        pnl = sleeve.close(plan, proceeds=plan.total_cost * 2)
        assert pnl == pytest.approx(plan.total_cost)
        assert sleeve.available == sleeve.capital

    def test_total_loss_is_bounded_by_the_sleeve(self):
        """A wiped-out sleeve must not go negative -- the isolation guarantee."""
        sleeve = OptionsSleeve(100)
        plan, _ = sleeve.propose(
            Structure.CALL_DEBIT_SPREAD, "XYZ", "2026-08-21",
            long_strike=10, short_strike=11, debit_per_contract=0.30,
        )
        sleeve.open(plan)
        sleeve.close(plan, proceeds=0.0)  # expired worthless
        assert sleeve.capital >= 0
        assert sleeve.capital == pytest.approx(100 - plan.total_cost)

    def test_cannot_open_beyond_available_capital(self):
        sleeve = OptionsSleeve(100)
        plan, _ = sleeve.propose(
            Structure.CALL_DEBIT_SPREAD, "XYZ", "2026-08-21",
            long_strike=10, short_strike=11, debit_per_contract=0.30,
        )
        sleeve.open(plan)
        sleeve.capital = 1.0  # simulate a drawdown
        with pytest.raises(ValueError):
            sleeve.open(plan)
