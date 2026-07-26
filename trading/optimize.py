"""Threshold search for the ladder strategy.

Finding "the optimum point" on a full price history is the easy half and the
misleading half. Any grid search over 15 years will hand back a set of rungs
that fit that particular history, and those numbers rarely survive contact
with the next year.

So this module reports two different things and keeps them clearly separated:

* `grid_search` -- the in-sample best. Useful for seeing the shape of the
  parameter surface, useless as a forecast.
* `walk_forward` -- repeatedly fit on a trailing window and trade the window
  that follows, never letting the fit see its own test data. The aggregate of
  those out-of-sample stretches is the honest estimate of what the rungs are
  worth going forward.

If the two disagree sharply, believe the walk-forward.
"""

import itertools
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from .backtest import run_backtest
from .strategy import LadderConfig, Rung

# Defaults chosen to bracket the user's -0.3% / -1.0% specification on both
# sides, so the search can tell them whether their instinct was right.
DEFAULT_TIER1_GRID = [0.2, 0.3, 0.4, 0.5, 0.75]
DEFAULT_TIER2_GRID = [1.0, 1.25, 1.5, 2.0, 2.5]
DEFAULT_SIZE_GRID = [(0.10, 0.20), (0.15, 0.30), (0.20, 0.40)]
DEFAULT_BASE_GRID = [0.3, 0.5, 0.7]


@dataclass
class Candidate:
    """One evaluated point on the parameter grid."""

    tier1: float
    tier2: float
    size1: float
    size2: float
    base_allocation: float
    sell_multiple: float
    score: float
    summary: dict

    def to_config(self, **overrides):
        """Rebuild the LadderConfig this candidate describes."""
        params = dict(
            buy_rungs=[Rung(self.tier1, self.size1), Rung(self.tier2, self.size2)],
            sell_rungs=[
                Rung(self.tier1 * self.sell_multiple, self.size1),
                Rung(self.tier2 * self.sell_multiple, self.size2),
            ],
            base_allocation=self.base_allocation,
        )
        params.update(overrides)
        return LadderConfig(**params)

    def describe(self):
        return (
            f"buy -{self.tier1:.2f}%/-{self.tier2:.2f}% "
            f"sell +{self.tier1 * self.sell_multiple:.2f}%/+{self.tier2 * self.sell_multiple:.2f}% "
            f"size {self.size1:.0%}/{self.size2:.0%} core {self.base_allocation:.0%}"
        )


def score_result(result, objective="excess_return"):
    """Reduce a backtest to the single number the search maximizes.

    Args:
        result: BacktestResult.
        objective: One of
            "excess_return" -- beat buy-and-hold, drawdown ignored.
            "sharpe"        -- risk-adjusted, ignores the benchmark.
            "calmar"        -- excess return per unit of max drawdown. The
                               default for real money: it refuses to reward a
                               strategy that wins by taking bigger losses.
    """
    if objective == "excess_return":
        return result.excess_return_pct
    if objective == "sharpe":
        return result.sharpe
    if objective == "calmar":
        dd = abs(result.max_drawdown_pct)
        return result.excess_return_pct / max(dd, 1.0)
    raise ValueError(f"unknown objective: {objective}")


def _iter_grid(tier1_grid, tier2_grid, size_grid, base_grid, sell_multiples):
    for t1, t2, (s1, s2), base, mult in itertools.product(
        tier1_grid, tier2_grid, size_grid, base_grid, sell_multiples
    ):
        # A second rung shallower than the first is the same ladder twice.
        if t2 <= t1:
            continue
        # Both rungs firing must not try to deploy more than the book.
        if s1 + s2 > 1.0:
            continue
        yield t1, t2, s1, s2, base, mult


def grid_search(
    bars,
    objective="calmar",
    tier1_grid=None,
    tier2_grid=None,
    size_grid=None,
    base_grid=None,
    sell_multiples=(1.0, 1.5, 2.0),
    fill_mode="close",
    starting_cash=500.0,
    top_n=10,
    verbose=True,
):
    """Evaluate the full parameter grid on one span of bars.

    `sell_multiples` controls asymmetry: 1.0 mirrors the buy rungs exactly,
    2.0 means the agent demands twice as large a rally to trim as it does a
    dip to add. Because the index drifts upward, values above 1.0 usually win.

    Returns:
        Candidates sorted best-first, truncated to top_n.
    """
    tier1_grid = tier1_grid or DEFAULT_TIER1_GRID
    tier2_grid = tier2_grid or DEFAULT_TIER2_GRID
    size_grid = size_grid or DEFAULT_SIZE_GRID
    base_grid = base_grid or DEFAULT_BASE_GRID

    combos = list(_iter_grid(tier1_grid, tier2_grid, size_grid, base_grid, sell_multiples))
    if verbose:
        print(f"Evaluating {len(combos)} parameter sets on {len(bars)} bars...")

    results = []
    for i, (t1, t2, s1, s2, base, mult) in enumerate(combos):
        config = LadderConfig(
            buy_rungs=[Rung(t1, s1), Rung(t2, s2)],
            sell_rungs=[Rung(t1 * mult, s1), Rung(t2 * mult, s2)],
            base_allocation=base,
            fill_mode=fill_mode,
        )
        try:
            result = run_backtest(bars, config, starting_cash=starting_cash)
        except (ValueError, ZeroDivisionError):
            continue

        results.append(
            Candidate(
                tier1=t1,
                tier2=t2,
                size1=s1,
                size2=s2,
                base_allocation=base,
                sell_multiple=mult,
                score=score_result(result, objective),
                summary=result.summary(),
            )
        )

        if verbose and (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(combos)}")

    results.sort(key=lambda c: c.score, reverse=True)
    return results[:top_n]


def walk_forward(
    bars,
    train_years=4,
    test_years=1,
    objective="calmar",
    fill_mode="close",
    starting_cash=500.0,
    verbose=True,
    **grid_kwargs,
):
    """Out-of-sample evaluation by rolling refit.

    Fit the grid on `train_years` of history, trade the next `test_years` with
    the winner, roll forward, repeat. Each test slice is scored with capital
    that carries over from the previous slice, so the reported total is what an
    account actually following this process would have done.

    Returns:
        dict with the per-fold records, the compounded out-of-sample return,
        the buy-and-hold return over the same span, and how often the refit
        picked a materially different ladder (parameter instability -- high
        churn means the "optimum" is noise).
    """
    train_days = int(train_years * 252)
    test_days = int(test_years * 252)

    if len(bars) < train_days + test_days:
        raise ValueError(
            f"need at least {train_days + test_days} bars for "
            f"{train_years}y train + {test_years}y test, got {len(bars)}"
        )

    folds = []
    capital = starting_cash
    equity_pieces = []
    start = 0

    while start + train_days + test_days <= len(bars):
        train = bars.iloc[start : start + train_days]
        test = bars.iloc[start + train_days : start + train_days + test_days]

        best = grid_search(
            train,
            objective=objective,
            fill_mode=fill_mode,
            starting_cash=starting_cash,
            top_n=1,
            verbose=False,
            **grid_kwargs,
        )
        if not best:
            start += test_days
            continue

        winner = best[0]
        oos = run_backtest(
            test, winner.to_config(fill_mode=fill_mode), starting_cash=capital
        )

        folds.append(
            {
                "train_start": train.index[0].date(),
                "train_end": train.index[-1].date(),
                "test_start": test.index[0].date(),
                "test_end": test.index[-1].date(),
                "params": winner.describe(),
                "tier1": winner.tier1,
                "tier2": winner.tier2,
                "sell_multiple": winner.sell_multiple,
                "in_sample_score": round(winner.score, 3),
                "oos_return_pct": round(oos.total_return_pct, 2),
                "oos_benchmark_pct": round(oos.benchmark_return_pct, 2),
                "oos_excess_pct": round(oos.excess_return_pct, 2),
                "oos_max_dd_pct": round(oos.max_drawdown_pct, 2),
            }
        )

        equity_pieces.append(oos.equity_curve)
        capital = float(oos.equity_curve.iloc[-1])

        if verbose:
            f = folds[-1]
            print(
                f"  {f['test_start']} to {f['test_end']}: "
                f"{f['oos_return_pct']:+.2f}% vs bench {f['oos_benchmark_pct']:+.2f}% "
                f"({f['oos_excess_pct']:+.2f}%) | {f['params']}"
            )

        start += test_days

    if not folds:
        raise ValueError("no complete walk-forward folds could be built")

    oos_equity = pd.concat(equity_pieces)
    span = bars.loc[oos_equity.index[0] : oos_equity.index[-1]]
    bench_return = (span["Close"].iloc[-1] / span["Close"].iloc[0] - 1) * 100

    # How stable is the "optimum"? If the refit keeps jumping to a different
    # tier1, the parameter surface is flat and the peak is noise.
    tier1_choices = [f["tier1"] for f in folds]
    instability = len(set(tier1_choices)) / len(tier1_choices)

    return {
        "folds": folds,
        "oos_total_return_pct": round(
            (oos_equity.iloc[-1] / starting_cash - 1) * 100, 2
        ),
        "benchmark_return_pct": round(bench_return, 2),
        "oos_excess_pct": round((oos_equity.iloc[-1] / starting_cash - 1) * 100 - bench_return, 2),
        "final_capital": round(float(oos_equity.iloc[-1]), 2),
        "n_folds": len(folds),
        "tier1_instability": round(instability, 2),
        "modal_tier1": max(set(tier1_choices), key=tier1_choices.count),
        "modal_sell_multiple": max(
            set(f["sell_multiple"] for f in folds),
            key=[f["sell_multiple"] for f in folds].count,
        ),
        "equity_curve": oos_equity,
    }


def sensitivity_table(bars, candidates, fill_mode="close", starting_cash=500.0):
    """Re-score the top candidates so you can see how flat the peak is.

    A genuine edge shows a broad plateau -- neighbours of the winner score
    almost as well. A single spiking cell surrounded by mediocrity is a
    curve-fit, and you should not trade it.
    """
    rows = []
    for c in candidates:
        result = run_backtest(bars, c.to_config(fill_mode=fill_mode), starting_cash)
        rows.append(
            {
                "params": c.describe(),
                "tier1": c.tier1,
                "tier2": c.tier2,
                "sell_mult": c.sell_multiple,
                "base": c.base_allocation,
                **result.summary(),
            }
        )
    return pd.DataFrame(rows)
