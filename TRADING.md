# S&P 500 Ladder Trading Agent

A laddered dip-buy / rally-sell agent for SPY, plus an isolated options sleeve,
a backtester, and a threshold optimizer that reports out-of-sample results
rather than flattering in-sample ones.

**Nothing in this repository places a live order.** Live execution requires
wiring an MCP executor into `RobinhoodMCPBroker` and flipping three separate
gates. That is deliberate.

---

## Read this before you fund anything

### 1. The $2,500 → $10,000 by December target is not reachable this way

Four months of runway from late July means roughly **32% per month, compounded**
— about **2,700% annualized**. For scale, the best discretionary macro traders
alive compound at 20–40% *per year*. A dip-buying ladder on the S&P is a
low-volatility strategy; its realistic ceiling is a few points above or below
buy-and-hold, not 4x.

There is exactly one way to get 4x in four months: enormous leverage, usually
short-dated options. That path's most likely outcome is not $10,000, it is $0,
and it gets there faster than most people expect. The code will not stop you
from trying, but it will not pretend the odds are something they are not.

What the ladder is actually good for: a modest edge over buy-and-hold **if**
short-horizon mean reversion is real in the period you trade, plus a systematic
rule that stops you from panic-selling. That is worth having. It is not 4x.

### 2. The strategy is a pure bet on mean reversion

This is the single most important thing the backtester revealed, and it is
worth internalizing before you look at any optimizer output.

Running the ladder against synthetic markets with known statistical properties:

| Market character | Strategy vs. buy-and-hold |
|---|---|
| Pure random walk (no reversion) | **−91.8 pts** |
| Mild mean reversion | **+26.0 pts** |
| Strong mean reversion | **+195.2 pts** |

Buying dips and selling rallies wins if and only if today's move tends to
partially reverse tomorrow. If prices follow a random walk, the ladder is a
machine that sells winners early and pays the spread thousands of times — it
loses to buy-and-hold by a wide margin, and it loses *more* the more often it
trades.

So the real question is not "what are the optimal thresholds." It is **"does
SPY mean-revert at the daily horizon right now?"** The optimizer answers that
for the period you point it at. Run it before you fund anything.

### 3. The amounts in the request don't add up

The request describes $500 for the ladder and $100 for options — $600 total —
but sets a $2,500 → $10,000 goal. The code defaults to $500/$100 and takes
`--cash` and `--options-capital` overrides. Tell me the intended split and I'll
set the defaults to match.

---

## Setup

```bash
pip install -r requirements.txt
```

### Connect Robinhood (you have to do this part yourself)

These are interactive and browser-based, so they can only run on your machine:

```bash
claude mcp add robinhood-trading --transport http https://agent.robinhood.com/mcp/trading
```

Then in Claude Code, run `/mcp`, select `robinhood-trading`, and complete the
OAuth flow. Once `/mcp` shows it connected, the trading tools are available in
your session.

I cannot do this step for you — the OAuth handshake needs your browser and your
credentials, and neither reaches this environment.

---

## Usage

### Find the optimal thresholds

```bash
python run_agent.py optimize
```

Prints three things, in increasing order of trustworthiness:

1. **In-sample grid winners** — the best rungs over the whole history. Useful
   for seeing the shape of the surface, useless as a forecast.
2. **A sensitivity table** — neighbours of the winner. A real edge is a broad
   plateau; if the winner scores 3x its neighbours, you found noise.
3. **Walk-forward results** — fit on 4 years, trade the next 1, roll, repeat.
   No fit ever sees its own test data. **This is the number to trust.**

The `tier_1 instability` metric reports how often the refit jumped to different
thresholds. Near 0 means a stable optimum. Near 1 means "the optimum" is noise
and you should not trade the specific numbers.

Useful flags:

```bash
python run_agent.py optimize --objective calmar        # default: excess return per unit drawdown
python run_agent.py optimize --objective excess_return # ignores drawdown
python run_agent.py optimize --fill-mode intraday      # assume resting limit orders
python run_agent.py optimize --start 2015-01-01        # recent regimes only
```

### Test a specific configuration

```bash
# The original spec: buy -0.3% / -1.0%, sell symmetrically
python run_agent.py backtest --tier1 0.3 --tier2 1.0

# Asymmetric: same buys, but demand a 2x larger rally to trim
python run_agent.py backtest --tier1 0.3 --tier2 1.0 --sell-multiple 2.0

python run_agent.py backtest --export trades.csv
```

`--sell-multiple` is usually where the improvement lives. The index drifts
upward, so symmetric rungs systematically sell winners too early.

### Daily signal

```bash
python run_agent.py check           # print what it wants to do, record nothing
python run_agent.py check --paper   # simulate the fills against a paper account
python run_agent.py status          # paper account and sleeve state
```

---

## Live trading

Live execution is split into **plan → execute → reconcile**. This package
decides and records; the Claude session with the MCP tools connected performs
the calls. Python here cannot call `place_order` any more than it can click a
button in your browser, so the seam is explicit rather than hidden.

That indirection is the useful part: a readable JSON artifact sits between
"the algorithm decided" and "money moved," so you can inspect exactly what is
about to happen, and you have a durable record of what did.

### The cycle

```bash
# 1. ARM -- print instructions for capturing a live account snapshot
python run_agent.py live --arm
```

Follow the printed steps in a session with `robinhood-trading` connected: call
`get_account`, `get_positions`, `get_quote`, and write
`state/account_snapshot.json`. The snapshot expires after **10 minutes** —
sizing off a stale balance is unsafe, so it refuses rather than guesses.

```bash
# 2. PLAN -- reads the snapshot, applies risk, writes state/pending_plan.json
python run_agent.py live --live --confirm
```

Both `--live` and `--confirm` are required, and **nothing is sent**. The plan
lists the exact MCP calls. Read it before proceeding — that is what it's for.

```bash
# 3. EXECUTE -- in the Claude session: make each call in the plan,
#    then write state/plan_results.json

# 4. RECONCILE -- apply results to the journal
python run_agent.py reconcile
```

Other commands:

```bash
python run_agent.py journal              # every order ever attempted
python run_agent.py halt --reason "..."  # kill switch: blocks all live trading
python run_agent.py halt --release       # release it
python run_agent.py reconcile --abandon  # release a plan that was never sent
```

### What stops an unintended trade

| Guard | Behavior |
|---|---|
| Three gates | `--live` **and** `--confirm` **and** a fresh snapshot |
| Idempotency journal | Each `(date, symbol, side, rung)` fires at most once |
| In-flight lock | Journal written *before* submission; a crash blocks the next run |
| Kill switch | File checked every cycle; **fails closed** if unreadable |
| Market hours | Blocked outside 09:30–16:00 ET and on weekends |
| Bar staleness | Refuses to act on a bar older than 3 days |
| Snapshot TTL | Sizing reads broker state, never local paper state |
| Notional caps | `--max-order` ($100) and `--max-session` ($200) backstops |
| Breaker escalation | A tripped risk breaker engages the kill switch |
| Plan TTL | Plans expire after 15 minutes |

The design bias throughout: a false "blocked" costs you a missed rung, a false
"allowed" costs real money. Everything fails toward "no order sent."

**Two bugs this caught during development**, both of which would have mattered:

1. `register_sleeve()` rebuilt sleeve state on every call, so the live path —
   which re-registers each cycle — silently cleared tripped circuit breakers
   and reset the high-water mark. The breaker looked armed while being unable
   to stay tripped.
2. Risk state was memory-only. Since each CLI invocation is a new process, a
   drawdown halt lasted exactly one command. Now persisted to
   `state/risk_state.json`, and halts additionally escalate to the kill switch.

Both have regression tests.

### State files

Everything lives in `state/`, which is gitignored — it holds real order
history and account balances.

| File | Purpose |
|---|---|
| `journal.json` | Every order attempted. The idempotency backbone. |
| `risk_state.json` | Persisted breakers and high-water marks. |
| `HALT` | Kill switch. Present = all live trading blocked. |
| `pending_plan.json` | Plan awaiting execution. |
| `account_snapshot.json` | Broker cash/shares/price, expires in 10 min. |

If a run ever reports orders stuck in `submitting`, **check the Robinhood
account directly** before doing anything else. That state means the agent does
not know whether an order reached the broker, and it will refuse to trade
until you resolve it.

---

## How the strategy works

Hold a core position, trade around it:

- Session falls past a **buy rung** → add.
- Session rises past a **sell rung** → trim.
- Two rungs per side, deepest first.

Constraints enforced everywhere, and tested:

- **No leverage.** Buys are capped by settled cash.
- **No shorting.** You cannot sell what you do not hold.
- **Exposure bounds.** `min_exposure` keeps inventory available to sell into
  rallies; `max_exposure` stops the ladder going all-in near a top.
- **Slippage** charged on every fill, in the direction that hurts.

### Why the backtest is deliberately pessimistic

- Rung sizing uses portfolio value from the **start** of the session, so no
  fill is sized off a price it hasn't seen.
- `--fill-mode close` (the default) assumes you only notice the move at the
  bell. It cannot benefit from intraday timing it wouldn't have had.
- `--fill-mode intraday` assumes a resting limit order at the rung, and fills
  gaps at the open rather than the rung price. It's more optimistic — treat
  the gap between the two modes as your uncertainty band.

---

## Risk controls

`trading/risk.py` sits between the strategy and the broker and always wins:

| Control | Default | Effect |
|---|---|---|
| Max drawdown | 25% | Halts the sleeve below its high-water mark |
| Daily loss limit | 8% | Halts for the rest of the session |
| Max trades/day | 6 | A bug can't churn the account |
| Max order size | 35% of sleeve | No single all-in order |
| Sleeve floor | $25 | Below this, spreads eat everything |

A tripped breaker **requires a manual reset**. Recovery doesn't silently
re-arm it, because a tripped breaker means an assumption broke and you should
find out which one first.

**Sleeves are strictly isolated.** The ladder cannot borrow from the options
bucket and a blown options bucket cannot touch the ladder. That turns "I lost
the options money" into a bounded $100 event rather than an account-wide one.

---

## The options sleeve

`trading/options.py` sizes defined-risk positions. Naked short options are
deliberately not supported — unbounded loss on a $100 sleeve means one
assignment exceeds the entire account.

**$100 does not buy a normal SPY option.** A near-the-money SPY call 30 days
out is roughly $600–$1,200 in premium. Run `python run_agent.py status` and
the sleeve will tell you so directly. What $100 actually reaches:

- Far-OTM weeklies — the lottery tickets, and the worst-expectancy corner of
  the options market.
- A narrow debit spread on a cheaper underlying.
- One contract on a low-priced ETF.

The sleeve refuses trades whose risk/reward is below 1.5:1, and refuses debit
spreads that cost more than their width. It does not predict direction and
does not price options — position sizing is the solvable part; edge is not,
and a module claiming otherwise would be lying to you.

---

## Testing

```bash
python -m pytest tests/test_trading.py -v   # 56 tests
```

The suite covers the no-leverage and no-shorting invariants, risk vetoes, the
three-gate live-broker lockout, and the options loss bound. It also asserts
both directions of the mean-reversion result above — the strategy must beat
buy-and-hold when reversion is real, and must lose to it on a random walk. If
that second test ever starts passing for the wrong reason, the cost model has
broken.

---

## Data

`trading/market_data.py` tries the local CSV cache, then yfinance, then Stooq,
and falls back to a stale cache rather than dying. Everything downloaded is
cached to `data/`, so backtests are reproducible and runnable offline.

Some networks block market-data hosts. If all sources fail, drop a CSV with
`Date,Open,High,Low,Close,Volume` columns at `data/SPY_daily.csv`.

---

## Suggested order of operations

1. `python run_agent.py optimize` on your machine, with real data.
2. **Look at the walk-forward excess return.** If it's negative, this strategy
   does not currently beat holding SPY, and the honest move is to not trade it.
3. If positive, check `tier1_instability`. Above ~0.5, the thresholds are noise
   — trade the modal value, not the in-sample winner, and size down.
4. Run `check --paper` daily for a few weeks. Compare logged fills to what you
   expected.
5. Only then consider live, with the risk limits on.
