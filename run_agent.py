#!/usr/bin/env python3
"""Command line entry point for the S&P 500 ladder trading agent.

    python run_agent.py optimize          # find the best rungs, honestly
    python run_agent.py backtest          # test one configuration
    python run_agent.py check             # today's signal, no orders placed
    python run_agent.py status            # paper account and risk state

Nothing here places a live order. `check` prints the orders the strategy wants
and, in paper mode, applies them to the simulated account. Live execution
requires wiring an MCP executor into RobinhoodMCPBroker yourself.
"""

import argparse
import json
import os
import sys

import pandas as pd

from trading.backtest import run_backtest, trades_to_frame
from trading.broker import OrderIntent, PaperBroker
from trading.live import (
    RISK_STATE,
    LiveConfig,
    LiveSession,
    PreflightFailure,
    TradingJournal,
    engage_kill_switch,
    kill_switch_engaged,
)
from trading.market_data import DataUnavailable, add_returns, load_daily_bars
from trading.optimize import grid_search, sensitivity_table, walk_forward
from trading.options import OptionsSleeve
from trading.plan_bridge import (
    RESULTS_PATH,
    PlanError,
    apply_results,
    build_plan,
    clear_plan,
    read_account_snapshot,
    read_plan,
    render_instructions,
    render_snapshot_instructions,
    write_plan,
)
from trading.risk import RiskLimits, RiskManager
from trading.strategy import LadderConfig, Rung, generate_orders

EQUITY_SLEEVE = "equity_ladder"


def _load(args):
    try:
        return add_returns(load_daily_bars(args.symbol, start=args.start, refresh=args.refresh))
    except DataUnavailable as exc:
        print(f"\nERROR: {exc}\n")
        sys.exit(1)


def _config_from_args(args):
    return LadderConfig(
        buy_rungs=[Rung(args.tier1, args.size1), Rung(args.tier2, args.size2)],
        sell_rungs=[
            Rung(args.tier1 * args.sell_multiple, args.size1),
            Rung(args.tier2 * args.sell_multiple, args.size2),
        ],
        base_allocation=args.base,
        fill_mode=args.fill_mode,
        slippage_pct=args.slippage,
    )


def cmd_backtest(args):
    bars = _load(args)
    config = _config_from_args(args)
    result = run_backtest(bars, config, starting_cash=args.cash)

    print(f"\n{'=' * 62}")
    print(f"BACKTEST  {bars.index[0].date()} to {bars.index[-1].date()}")
    print(f"{'=' * 62}")
    print(f"  buy rungs   -{args.tier1}% / -{args.tier2}%")
    print(f"  sell rungs  +{args.tier1 * args.sell_multiple:g}% / "
          f"+{args.tier2 * args.sell_multiple:g}%")
    print(f"  sizes       {args.size1:.0%} / {args.size2:.0%}   core {args.base:.0%}")
    print(f"  fill mode   {args.fill_mode}   slippage {args.slippage}%/side\n")

    for key, value in result.summary().items():
        print(f"  {key:24} {value}")

    verdict = "BEAT" if result.excess_return_pct > 0 else "LOST TO"
    print(f"\n  This strategy {verdict} buy-and-hold by "
          f"{abs(result.excess_return_pct):.2f} percentage points.")

    if args.export:
        trades_to_frame(result).to_csv(args.export, index=False)
        print(f"\n  Trades written to {args.export}")


def cmd_optimize(args):
    bars = _load(args)

    print(f"\n{'=' * 62}")
    print(f"IN-SAMPLE GRID SEARCH  ({bars.index[0].date()} to {bars.index[-1].date()})")
    print(f"{'=' * 62}")
    top = grid_search(
        bars, objective=args.objective, fill_mode=args.fill_mode,
        starting_cash=args.cash, top_n=args.top_n,
    )

    print(f"\nTop {len(top)} by {args.objective}:")
    for i, c in enumerate(top, 1):
        s = c.summary
        print(f"{i:2}. {c.describe()}")
        print(f"      return {s['total_return_pct']:+8.2f}%  "
              f"bench {s['benchmark_return_pct']:+8.2f}%  "
              f"excess {s['excess_return_pct']:+8.2f}%  "
              f"maxDD {s['max_drawdown_pct']:+7.2f}%  "
              f"sharpe {s['sharpe']:.2f}  trades {s['n_trades']}")

    print("\n--- Sensitivity (is the peak a plateau or a spike?) ---")
    print(sensitivity_table(bars, top, fill_mode=args.fill_mode,
                            starting_cash=args.cash).to_string(index=False))

    if args.skip_walk_forward:
        return

    print(f"\n{'=' * 62}")
    print("WALK-FORWARD (out-of-sample -- this is the number to trust)")
    print(f"{'=' * 62}")
    try:
        wf = walk_forward(
            bars, train_years=args.train_years, test_years=args.test_years,
            objective=args.objective, fill_mode=args.fill_mode, starting_cash=args.cash,
        )
    except ValueError as exc:
        print(f"  Skipped: {exc}")
        return

    print(f"\n  Out-of-sample total   {wf['oos_total_return_pct']:+.2f}%")
    print(f"  Buy-and-hold          {wf['benchmark_return_pct']:+.2f}%")
    print(f"  Excess                {wf['oos_excess_pct']:+.2f}%")
    print(f"  ${args.cash:,.0f} would have become ${wf['final_capital']:,.2f}")
    print(f"  Folds                 {wf['n_folds']}")
    print(f"  Modal tier-1 rung     -{wf['modal_tier1']}%")
    print(f"  Modal sell multiple   {wf['modal_sell_multiple']}x")
    print(f"  Tier-1 instability    {wf['tier1_instability']:.2f}  "
          f"(0 = the optimum is stable, 1 = it is noise)")

    if wf["oos_excess_pct"] <= 0:
        print("\n  READ THIS: out of sample, the ladder did not beat simply")
        print("  holding the index. The in-sample winner above is curve-fit.")


def cmd_check(args):
    """Evaluate today's signal. Places no live orders."""
    bars = _load(args)
    config = _config_from_args(args)
    bar = bars.iloc[-1]
    date = bars.index[-1].date()
    price = float(bar["Close"])

    broker = PaperBroker(starting_cash=args.cash)
    risk = RiskManager(RiskLimits())
    position = broker.get_position(args.symbol)
    equity = broker.equity({args.symbol: price})

    risk.register_sleeve(EQUITY_SLEEVE, equity)
    risk.start_day(EQUITY_SLEEVE, equity)
    risk.update(EQUITY_SLEEVE, equity)

    print(f"\n{'=' * 62}")
    print(f"SIGNAL CHECK  {date}  {args.symbol} @ ${price:.2f}")
    print(f"{'=' * 62}")
    print(f"  session move   {bar['close_return']:+.2f}% vs prior close "
          f"${bar['prev_close']:.2f}")
    print(f"  intraday range {bar['low_return']:+.2f}% to {bar['high_return']:+.2f}%")
    print(f"  account        ${equity:.2f}  "
          f"(cash ${broker.get_cash():.2f}, {position.shares:.4f} shares)")

    orders = generate_orders(bar, equity, position.shares, price, config)
    if not orders:
        print("\n  No rung triggered. Hold.")
        return

    print(f"\n  {len(orders)} rung(s) triggered:")
    for order in orders:
        intent = OrderIntent(
            symbol=args.symbol, side=order.side, notional=order.notional,
            reason=f"{order.side} rung at {order.trigger_pct}%",
        )
        allowed, why = risk.check_order(EQUITY_SLEEVE, order.notional, equity)
        if not allowed:
            print(f"    VETOED {order.side.upper():4} ${order.notional:7.2f} -- {why}")
            continue

        if args.paper:
            filled = broker.submit(intent, price)
            risk.record_trade(EQUITY_SLEEVE)
            print(f"    {filled.status.upper():8} {order.side.upper():4} "
                  f"${order.notional:7.2f} @ ${filled.filled_price or price:.2f} "
                  f"({intent.reason}) {filled.note}")
        else:
            print(f"    WOULD {order.side.upper():4} ${order.notional:7.2f} "
                  f"({intent.reason})")

    if args.paper:
        print(f"\n  Paper account now ${broker.equity({args.symbol: price}):.2f}")
    else:
        print("\n  Dry run -- nothing was recorded. Add --paper to simulate fills.")


def cmd_live(args):
    """Build a live order plan. Sends nothing -- writes a plan for execution."""
    if args.arm:
        print(render_snapshot_instructions(args.symbol))
        return

    # Three independent gates, all required. Any missing flag means no trading.
    if not (args.live and args.confirm):
        print("\nRefusing to build a live plan: both --live and --confirm are")
        print("required. Run with --arm first to capture an account snapshot.\n")
        sys.exit(2)

    bars = _load(args)
    bar = bars.iloc[-1]

    try:
        snap = read_account_snapshot()
    except PlanError as exc:
        print(f"\nBLOCKED: {exc}\n")
        sys.exit(1)

    if snap.get("symbol", args.symbol) != args.symbol:
        print(f"\nBLOCKED: snapshot is for {snap.get('symbol')}, "
              f"but --symbol is {args.symbol}\n")
        sys.exit(1)

    price = snap["price"]
    live_config = LiveConfig(
        enabled=True,
        symbol=args.symbol,
        max_order_notional=args.max_order,
        max_session_notional=args.max_session,
        allow_closed_market=args.allow_closed_market,
    )
    # Risk state must persist across invocations -- each CLI run is a new
    # process, and an in-memory halt would evaporate between them.
    session = LiveSession(
        live_config,
        _config_from_args(args),
        RiskManager(RiskLimits(), state_file=RISK_STATE),
    )

    try:
        session.preflight(bars.index[-1])
    except PreflightFailure as exc:
        print(f"\nBLOCKED: {exc}\n")
        sys.exit(1)

    equity = snap["cash"] + snap["shares"] * price
    print(f"\n{'=' * 68}")
    print(f"LIVE PLANNING  {bars.index[-1].date()}  {args.symbol} @ ${price:.2f}")
    print(f"{'=' * 68}")
    print(f"  broker cash    ${snap['cash']:.2f}")
    print(f"  broker shares  {snap['shares']:.4f}")
    print(f"  equity         ${equity:.2f}")
    print(f"  session move   {bar['close_return']:+.2f}%")
    for note in session.notes:
        print(f"  {note}")

    intents, skipped = session.build_plan(
        bar, snap["cash"], snap["shares"], price
    )

    for key, why in skipped:
        print(f"\n  SKIPPED {key}\n          {why}")

    if not intents:
        print("\n  No orders to place.\n")
        return

    plan = build_plan(intents, args.symbol, price, equity, notes=session.notes)
    write_plan(plan)
    print()
    print(render_instructions(plan))


def cmd_reconcile(args):
    """Apply MCP execution results, or abandon a plan that was never sent."""
    journal = TradingJournal()

    if args.abandon:
        stranded = journal.open_submissions()
        for entry in stranded:
            journal.update(
                entry.key, status="rejected", note="abandoned by operator"
            )
        clear_plan()
        print(f"\nAbandoned {len(stranded)} in-flight order(s). "
              f"Verify none of them actually reached the broker.\n")
        return

    if not os.path.exists(args.results):
        print(f"\nNo results file at {args.results}.")
        print("Execute the plan's MCP calls and write the results there, or")
        print("run with --abandon if nothing was sent.\n")
        sys.exit(1)

    try:
        with open(args.results) as fh:
            results = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"\nCould not read results: {exc}\n")
        sys.exit(1)

    if not isinstance(results, list):
        print("\nResults file must be a JSON list of result objects.\n")
        sys.exit(1)

    applied, problems = apply_results(results, journal=journal)
    print(f"\nReconciled {len(applied)} order(s).")
    for key in applied:
        entry = journal.entries[key]
        detail = ""
        if entry.filled_price:
            detail = f" @ ${entry.filled_price:.2f} x {entry.filled_shares:.4f}"
        print(f"  {entry.status.upper():10} {entry.side.upper():4} "
              f"${entry.notional:7.2f}{detail}")

    if problems:
        print(f"\n{len(problems)} PROBLEM(S) -- these need your attention:")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)

    os.unlink(args.results)
    print()


def cmd_halt(args):
    """Engage or release the kill switch."""
    if args.release:
        engaged, reason = kill_switch_engaged()
        if not engaged:
            print("\nKill switch is not engaged.\n")
            return
        from trading.live import KILL_SWITCH
        os.unlink(KILL_SWITCH)
        print(f"\nKill switch released (was: {reason}).\n")
        return

    path = engage_kill_switch(args.reason or "engaged manually")
    print(f"\nKill switch engaged at {path}.")
    print("All live trading is blocked until released with --release.\n")


def cmd_journal(args):
    """Show the live trading journal."""
    journal = TradingJournal()
    entries = sorted(journal.entries.values(), key=lambda e: e.created_at)
    if args.date:
        entries = [e for e in entries if e.date == args.date]

    if not entries:
        print("\nNo journal entries.\n")
        return

    print(f"\n{'=' * 68}")
    print(f"TRADING JOURNAL ({len(entries)} entries)")
    print(f"{'=' * 68}")
    for e in entries:
        detail = ""
        if e.filled_price:
            detail = f" @ ${e.filled_price:.2f} x {e.filled_shares:.4f}"
        print(f"  {e.date}  {e.status.upper():11} {e.side.upper():4} "
              f"${e.notional:7.2f} rung {e.rung}%{detail}")
        if e.note:
            print(f"             {e.note}")

    stranded = journal.open_submissions()
    if stranded:
        print(f"\n  WARNING: {len(stranded)} order(s) stuck in 'submitting'.")
        print("  Live trading is blocked until these are reconciled.")
    print()


def cmd_status(args):
    broker = PaperBroker(starting_cash=args.cash)
    sleeve = OptionsSleeve(capital=args.options_capital)

    print(f"\n{'=' * 62}")
    print("ACCOUNT STATUS")
    print(f"{'=' * 62}")
    print(f"\n  Equity ladder cash   ${broker.get_cash():.2f}")
    for symbol, pos in broker.positions.items():
        if pos.shares > 0:
            print(f"  {symbol:20} {pos.shares:.4f} shares @ ${pos.avg_cost:.2f} avg")
    print(f"  Fills recorded       {len(broker.history)}")

    print("\n  Options sleeve:")
    for key, value in sleeve.status().items():
        print(f"    {key:22} {value}")

    contracts, why = sleeve.can_afford(6.00)
    print(f"\n  Reality check -- a $6.00 SPY option: {why}")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbol", default="SPY", help="tradable S&P 500 proxy")
    p.add_argument("--start", default="2005-01-01")
    p.add_argument("--cash", type=float, default=500.0)
    p.add_argument("--refresh", action="store_true", help="ignore cached bars")
    p.add_argument("--fill-mode", choices=["close", "intraday"], default="close")
    p.add_argument("--slippage", type=float, default=0.02, help="percent per side")
    p.add_argument("--tier1", type=float, default=0.3)
    p.add_argument("--tier2", type=float, default=1.0)
    p.add_argument("--size1", type=float, default=0.10)
    p.add_argument("--size2", type=float, default=0.20)
    p.add_argument("--sell-multiple", type=float, default=1.0,
                   help="sell rungs = buy rungs x this; >1 trims less eagerly")
    p.add_argument("--base", type=float, default=0.5, help="core allocation")
    p.add_argument("--options-capital", type=float, default=100.0)

    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("backtest", help="test one configuration")
    b.add_argument("--export", help="write fills to this CSV")
    b.set_defaults(func=cmd_backtest)

    o = sub.add_parser("optimize", help="search for the best rungs")
    o.add_argument("--objective", choices=["calmar", "excess_return", "sharpe"],
                   default="calmar")
    o.add_argument("--top-n", type=int, default=10)
    o.add_argument("--train-years", type=float, default=4)
    o.add_argument("--test-years", type=float, default=1)
    o.add_argument("--skip-walk-forward", action="store_true")
    o.set_defaults(func=cmd_optimize)

    c = sub.add_parser("check", help="evaluate today's signal")
    c.add_argument("--paper", action="store_true", help="record fills to the paper account")
    c.set_defaults(func=cmd_check)

    s = sub.add_parser("status", help="show account and sleeve state")
    s.set_defaults(func=cmd_status)

    live = sub.add_parser("live", help="build a live order plan (sends nothing)")
    live.add_argument("--arm", action="store_true",
                      help="print instructions for capturing an account snapshot")
    live.add_argument("--live", action="store_true", help="required gate 1")
    live.add_argument("--confirm", action="store_true", help="required gate 2")
    live.add_argument("--max-order", type=float, default=100.0,
                      help="hard cap on a single order, in dollars")
    live.add_argument("--max-session", type=float, default=200.0,
                      help="hard cap on total dollars planned per session")
    live.add_argument("--allow-closed-market", action="store_true",
                      help="permit planning outside regular hours")
    live.set_defaults(func=cmd_live)

    rec = sub.add_parser("reconcile", help="apply MCP execution results")
    rec.add_argument("--results", default=RESULTS_PATH)
    rec.add_argument("--abandon", action="store_true",
                     help="release in-flight entries for a plan never sent")
    rec.set_defaults(func=cmd_reconcile)

    halt = sub.add_parser("halt", help="engage or release the kill switch")
    halt.add_argument("--reason", help="why trading is being halted")
    halt.add_argument("--release", action="store_true")
    halt.set_defaults(func=cmd_halt)

    jrn = sub.add_parser("journal", help="show the live trading journal")
    jrn.add_argument("--date", help="filter to YYYY-MM-DD")
    jrn.set_defaults(func=cmd_journal)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
