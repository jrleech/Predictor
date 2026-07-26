"""Daily OHLC loading for the trading agent.

Backtests need to be reproducible, so every download is cached to CSV and the
cache is preferred on later runs. Two sources are supported because network
egress rules differ between machines: yfinance where it is reachable, and
Stooq's plain CSV endpoint as a fallback that needs no API key.
"""

import io
import os
from datetime import datetime

import pandas as pd

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# Stooq uses its own symbol suffixes for US listings.
STOOQ_SYMBOLS = {
    "SPY": "spy.us",
    "^GSPC": "^spx",
    "VOO": "voo.us",
    "UPRO": "upro.us",
    "SSO": "sso.us",
    "QQQ": "qqq.us",
}

REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


class DataUnavailable(RuntimeError):
    """Raised when no source could supply usable bars."""


def _cache_path(symbol):
    safe = symbol.replace("^", "_").replace("/", "_")
    return os.path.join(CACHE_DIR, f"{safe}_daily.csv")


def _normalize(df):
    """Coerce a source frame into a DatetimeIndex + OHLCV float frame."""
    if df is None or len(df) == 0:
        return None

    df = df.copy()

    # yfinance returns a MultiIndex when given a list of tickers, and
    # sometimes even for a single one depending on version.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    if not isinstance(df.index, pd.DatetimeIndex):
        date_col = next((c for c in df.columns if c.lower() == "date"), None)
        if date_col is None:
            return None
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.set_index(date_col)

    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"

    rename = {c: c.title() for c in df.columns}
    df = df.rename(columns=rename)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        # Stooq omits Volume on some index symbols; synthesize it rather than fail.
        if missing == ["Volume"]:
            df["Volume"] = 0.0
        else:
            return None

    df = df[REQUIRED_COLUMNS].astype(float)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    return df if len(df) else None


def _from_yfinance(symbol, start, end):
    try:
        import yfinance as yf
    except ImportError:
        return None

    try:
        raw = yf.download(
            symbol, start=start, end=end, auto_adjust=True, progress=False, threads=False
        )
    except Exception as exc:  # network, rate limit, schema drift
        print(f"  yfinance failed for {symbol}: {exc}")
        return None

    return _normalize(raw)


def _from_stooq(symbol, start, end):
    stooq_symbol = STOOQ_SYMBOLS.get(symbol, f"{symbol.lower()}.us")
    url = f"https://stooq.com/q/d/l/?s={stooq_symbol}&i=d"

    try:
        import urllib.request

        with urllib.request.urlopen(url, timeout=30) as resp:
            payload = resp.read().decode("utf-8")
    except Exception as exc:
        print(f"  stooq failed for {symbol}: {exc}")
        return None

    # Stooq answers with a bare "No data" body rather than an HTTP error.
    if "Date" not in payload.split("\n")[0]:
        print(f"  stooq returned no data for {symbol}")
        return None

    df = _normalize(pd.read_csv(io.StringIO(payload)))
    if df is None:
        return None
    return df.loc[str(start) : str(end)]


def load_daily_bars(symbol="SPY", start="2005-01-01", end=None, use_cache=True, refresh=False):
    """Return a daily OHLCV frame indexed by date.

    Tries the on-disk cache first, then yfinance, then Stooq. Whatever comes
    back from the network is written to the cache so that later backtests are
    reproducible and runnable offline.

    Args:
        symbol: Ticker to load. "SPY" is the tradable S&P 500 proxy.
        start: ISO date string for the first bar.
        end: ISO date string for the last bar, or None for today.
        use_cache: Read from the cached CSV when it covers the request.
        refresh: Ignore the cache and force a network fetch.

    Raises:
        DataUnavailable: when neither the cache nor any source produced bars.
    """
    end = end or datetime.now().strftime("%Y-%m-%d")
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = _cache_path(symbol)

    if use_cache and not refresh and os.path.exists(path):
        cached = _normalize(pd.read_csv(path))
        if cached is not None:
            window = cached.loc[str(start) : str(end)]
            # Only trust the cache if it actually reaches the requested end.
            if len(window) and window.index.max() >= pd.Timestamp(end) - pd.Timedelta(days=5):
                print(f"Loaded {len(window)} cached bars for {symbol}")
                return window

    for name, fetch in (("yfinance", _from_yfinance), ("stooq", _from_stooq)):
        print(f"Fetching {symbol} from {name}...")
        df = fetch(symbol, start, end)
        if df is not None and len(df):
            df.to_csv(path)
            print(f"  got {len(df)} bars ({df.index.min().date()} to {df.index.max().date()})")
            return df.loc[str(start) : str(end)]

    # Network is gone but a stale cache is far better than nothing.
    if os.path.exists(path):
        cached = _normalize(pd.read_csv(path))
        if cached is not None:
            window = cached.loc[str(start) : str(end)]
            if len(window):
                print(f"All sources failed; using stale cache ({len(window)} bars)")
                return window

    raise DataUnavailable(
        f"Could not load {symbol} from any source. If this machine blocks "
        f"market data hosts, copy a cached CSV to {path}."
    )


def add_returns(df):
    """Attach the return columns the strategy triggers on.

    prev_close is the anchor the agent compares against during the session, so
    every trigger column is expressed relative to it.
    """
    df = df.copy()
    df["prev_close"] = df["Close"].shift(1)
    df["close_return"] = (df["Close"] / df["prev_close"] - 1) * 100
    df["open_return"] = (df["Open"] / df["prev_close"] - 1) * 100
    # How far the session travelled against/with the prior close. These bound
    # what an intraday trigger could possibly have caught.
    df["low_return"] = (df["Low"] / df["prev_close"] - 1) * 100
    df["high_return"] = (df["High"] / df["prev_close"] - 1) * 100
    return df.dropna(subset=["prev_close"])
