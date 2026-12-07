"""Market data + screener. Two upgrades folded in here (they benefit
every system, not just the new engine) versus the original version:
  - prefetch() now retries failed downloads (yf.download, then a
    Ticker.history() fallback) with backoff and robust column/index
    cleaning, instead of a single unguarded yf.download call — lifted
    from your "fair portbench" script's _download_ticker/_clean_download,
    generalized to keep both Open and Close (engine.py's T+1-open
    execution needs Open; engine_monthly.py's same-close execution only
    needs Close, but both are cheap to keep).
  - get_market_screener() now includes 20d/50d SMA alongside the
    existing 200d-SMA/1M-Mom/6M-Mom/1M-Vol, matching that script's
    richer build_market_snapshot().
"""
import bisect
import os
import re
import time
import numpy as np
import pandas as pd
import yfinance as yf

from ace_harness import price_cache

os.environ.setdefault("YFINANCE_CACHE_DIR", "/tmp/yf_cache")
yf.set_tz_cache_location("/tmp/yf_tz_cache")


def _clean_download(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Normalize a yfinance download into a DatetimeIndex frame with
    Open and Close columns, handling MultiIndex output, tz-aware
    indexes, duplicate dates, and empty/malformed data."""
    if df is None or df.empty:
        raise ValueError(f"{ticker}: yfinance returned no rows.")

    if isinstance(df.columns, pd.MultiIndex):
        cols = {}
        for wanted in ("Open", "Close"):
            series = None
            if wanted in df.columns.get_level_values(0):
                candidate = df[wanted]
                series = candidate.iloc[:, 0] if isinstance(candidate, pd.DataFrame) else candidate
            elif wanted in df.columns.get_level_values(-1):
                candidate = df.xs(wanted, axis=1, level=-1)
                series = candidate.iloc[:, 0] if isinstance(candidate, pd.DataFrame) else candidate
            if series is not None:
                cols[wanted] = series
        if not cols:
            raise ValueError(f"{ticker}: MultiIndex download has no usable Open/Close.")
        df = pd.DataFrame(cols)
    else:
        keep = [c for c in ("Open", "Close") if c in df.columns]
        if not keep:
            raise ValueError(f"{ticker}: downloaded data is missing Open/Close.")
        df = df[keep].copy()

    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, errors="coerce")
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df = df[~df.index.isna()].sort_index()
    df = df[~df.index.duplicated(keep="last")]

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[c for c in ("Close",) if c in df.columns])
    df = df.ffill()

    if df.empty:
        raise ValueError(f"{ticker}: no usable prices after cleaning.")
    return df


def _download_ticker(ticker: str, start_date: str, end_date: str, attempts: int = 4) -> pd.DataFrame:
    last_error = None
    for attempt in range(attempts):
        try:
            df = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True,
                              actions=False, progress=False, threads=False, timeout=30)
            return _clean_download(df, ticker)
        except Exception as exc:
            last_error = exc
            if attempt < attempts - 1:
                time.sleep(2 ** attempt)

    for attempt in range(2):
        try:
            df = yf.Ticker(ticker).history(start=start_date, end=end_date, auto_adjust=True, actions=False)
            return _clean_download(df, ticker)
        except Exception as exc:
            last_error = exc
            if attempt == 0:
                time.sleep(3)

    raise ValueError(f"{ticker}: unable to obtain usable market data after all attempts. Last error: {last_error}")


def anon_label(i: int) -> str:
    """Bijective base-26: 0..25 -> A..Z, 26 -> AA, 27 -> AB, ... The first 26
    labels are identical to the old chr(65 + i) scheme; past 26 that scheme
    produced 'ASSET_[', 'ASSET_]', ... which the Solver's allocation parser
    cannot read and whose ']' truncates the whole Target_Allocations action."""
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


_LABEL_RE = re.compile(r"^ASSET_[A-Z]+$")


class MarketUniverse:
    """info_lag (default 0 = the original protocol, byte-identical): how many
    common trading days the information used for a decision on day t lags
    behind t. With info_lag=1 the screener, the risk harness and the
    Reflector's realized prices read closes through the previous trading day,
    while trades still execute at day t's close (engine_monthly), so a
    decision never uses the close it trades at."""

    def __init__(self, tickers, info_lag: int = 0):
        info_lag = int(info_lag)
        if info_lag < 0:
            raise ValueError(f"info_lag must be >= 0, got {info_lag}")
        self.info_lag = info_lag
        self._calendar = None
        self._calendar_key = None
        self.raw_universe = [t.upper() for t in tickers]
        self.anon_map = {t: f"ASSET_{anon_label(i)}" for i, t in enumerate(self.raw_universe)}
        if len(set(self.anon_map.values())) != len(self.anon_map) or not all(
                _LABEL_RE.match(v) for v in self.anon_map.values()):
            raise ValueError("Anonymized asset labels must be unique and alphabetic.")
        self.reverse_map = {v: k for k, v in self.anon_map.items()}
        self.anon_universe = list(self.anon_map.values())
        self.data_cache = {}

    def prefetch(self, start_date: str, end_date: str):
        lookback_start = (pd.to_datetime(start_date) - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
        download_end = (pd.to_datetime(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        failures = []
        for ticker in self.raw_universe:
            try:
                self.data_cache[self.anon_map[ticker]] = price_cache.fetch(
                    "ace", ticker, lookback_start, download_end,
                    lambda: _download_ticker(ticker, lookback_start, download_end))
            except Exception as exc:
                failures.append(f"{ticker}: {exc}")
        self._calendar = self._calendar_key = None  # rebuilt from the new frames on first use
        if failures:
            raise RuntimeError("Failed to load required assets:\n" + "\n".join(f"  - {f}" for f in failures))

    def all_dates(self):
        return [d.strftime("%Y-%m-%d") for d in self.data_cache[self.anon_universe[0]].index]

    def common_trading_days(self, start_date: str = None, end_date: str = None) -> list:
        """Dates present in EVERY asset's calendar, not just the first
        one — different tickers can have slightly different available
        dates (holidays, halts, late IPOs), and indexing into another
        asset's frame on a date it doesn't have raises a KeyError. Both
        engines use this instead of all_dates() for exactly that reason."""
        sets = []
        for asset in self.anon_universe:
            dates = {d.strftime("%Y-%m-%d") for d in self.data_cache[asset].index}
            if start_date:
                dates = {d for d in dates if d >= start_date}
            if end_date:
                dates = {d for d in dates if d <= end_date}
            if not dates:
                raise ValueError(f"{self.reverse_map.get(asset, asset)}: no usable trading dates in requested period.")
            sets.append(dates)
        days = sorted(set.intersection(*sets))
        if not days:
            raise ValueError("No common trading days across the universe.")
        return days

    def _info_calendar(self) -> list:
        """Common trading days over everything in data_cache (lookback
        included), cached. The key notices frames replaced or extended after
        first use, since tests fill data_cache directly."""
        key = tuple((a, id(self.data_cache.get(a)), len(self.data_cache[a].index) if a in self.data_cache else -1)
                    for a in self.anon_universe)
        if self._calendar is None or self._calendar_key != key:
            self._calendar = self.common_trading_days()
            self._calendar_key = key
        return self._calendar

    def info_date(self, current_date: str) -> str:
        """The last date whose data a decision on current_date may use:
        current_date itself when info_lag == 0, otherwise the info_lag-th
        common trading day strictly before current_date.

        At info_lag > 0 the date is always parsed and reduced to its calendar
        day first: the calendar holds 'YYYY-MM-DD' strings, and an unparsed
        '2024-06-03 00:00:00' would sort after '2024-06-03' and map to the
        decision day itself (look-ahead)."""
        if not self.info_lag:
            return current_date
        try:
            day = pd.Timestamp(current_date).strftime("%Y-%m-%d")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"info_date: cannot parse date {current_date!r}") from exc
        calendar = self._info_calendar()
        pos = bisect.bisect_left(calendar, day) - self.info_lag
        if pos < 0:
            first = calendar[0] if calendar else None
            raise ValueError(f"info_lag={self.info_lag}: no common trading day {self.info_lag} day(s) before "
                             f"{day} (data starts {first}); extend the lookback period.")
        return calendar[pos]

    def info_close_prices(self, current_date: str) -> dict:
        """Closes a decision on current_date may know: close_prices(info_date)."""
        return self.close_prices(self.info_date(current_date))

    def get_market_screener(self, current_date: str) -> str:
        asof = self.info_date(current_date)
        lines = []
        for asset in self.anon_universe:
            closes = self.data_cache[asset].loc[:asof]["Close"]
            if closes.empty:
                raise ValueError(f"{self.reverse_map.get(asset, asset)}: no prices available through {asof}.")
            cp = float(closes.iloc[-1])
            sma20 = float(closes.tail(20).mean()) if len(closes) >= 20 else cp
            sma50 = float(closes.tail(50).mean()) if len(closes) >= 50 else cp
            sma200 = float(closes.tail(200).mean()) if len(closes) >= 200 else cp
            mom21 = ((cp - float(closes.iloc[-21])) / float(closes.iloc[-21])) * 100.0 if len(closes) >= 21 else 0.0
            mom126 = ((cp - float(closes.iloc[-126])) / float(closes.iloc[-126])) * 100.0 if len(closes) >= 126 else 0.0
            vol21 = float(closes.tail(21).pct_change().std() * np.sqrt(252) * 100.0) if len(closes) >= 21 else 0.0
            lines.append(
                f"{asset}: Price=${cp:.2f} | 20d-SMA=${sma20:.2f} | 50d-SMA=${sma50:.2f} | 200d-SMA=${sma200:.2f} | "
                f"1M-Mom={mom21:.2f}% | 6M-Mom={mom126:.2f}% | 1M-Vol={vol21:.2f}%"
            )
        return "\n".join(lines)

    def close_prices(self, current_date: str) -> dict:
        return {t: float(self.data_cache[t].loc[current_date]["Close"]) for t in self.anon_universe}

    def open_prices(self, current_date: str) -> dict:
        return {t: float(self.data_cache[t].loc[current_date]["Open"]) for t in self.anon_universe}

