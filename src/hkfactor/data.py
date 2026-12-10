"""Load the raw vendor files, clean the trading calendar and build daily total returns.

Pipeline
--------
1. Read the Yahoo Finance file (84 constituents plus reference series) and the
   Eastmoney file (Hang Seng Bank, plus HSBC and Tencent for cross-checks).
2. Detect exchange closures that the vendor still prints (typhoon days) and drop them.
3. Flag vendor zero-volume days, pre-listing placeholder rows and stock-specific
   suspensions. Flags are reported; only placeholder rows are removed.
4. Turn dividend- and split-adjusted closes into daily total returns.
5. Rebuild Hang Seng Bank's total returns from Eastmoney, whose backward-adjusted
   price is an affine map of the raw close, and validate the method on HSBC.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C


# --------------------------------------------------------------------------- loading
def load_yahoo(path=C.YAHOO_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"], dtype={"ticker": str})
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def load_eastmoney(path=C.EASTMONEY_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"], dtype={"ticker": str})
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def load_constituents(path=C.CONSTITUENTS_FILE) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"code": str})


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_checksums(checksum_file=C.CHECKSUMS_FILE, folder=C.RAW) -> dict:
    """Compare the raw files with the SHA-256 values recorded in data/SHA256SUMS."""
    out = {}
    for line in open(checksum_file, encoding="utf-8").read().split("\n"):
        if not line.strip():
            continue
        digest, name = line.split()
        path = folder / name
        out[name] = path.exists() and sha256(path) == digest
    return out


def wide(df: pd.DataFrame, column: str) -> pd.DataFrame:
    return df.pivot(index="date", columns="ticker", values=column).sort_index()


# --------------------------------------------------------------------------- calendar
def find_closures(volume: pd.DataFrame, close: pd.DataFrame, share=C.CLOSURE_SHARE) -> pd.DatetimeIndex:
    """Dates the vendor prints although the exchange was shut.

    On such days (almost) every listed stock has zero volume and an unchanged close.
    """
    listed = close.notna()
    n = listed.sum(axis=1)
    zero = ((volume.fillna(0) == 0) & listed).sum(axis=1)
    unchanged = ((close.diff() == 0) & listed).sum(axis=1)
    return close.index[(zero >= share * n) & (unchanged >= share * n) & (n > 0)]


def find_vendor_zero_volume_days(volume: pd.DataFrame, close: pd.DataFrame,
                                 share=C.VENDOR_ZERO_SHARE) -> pd.DatetimeIndex:
    """Trading days on which most stocks report zero volume although prices moved.

    These are mostly half-day sessions (Christmas Eve, New Year's Eve, Lunar New Year's
    Eve). Prices on these days are kept; the zero volumes are a vendor artefact.
    """
    listed = close.notna()
    frac = ((volume.fillna(0) == 0) & listed).sum(axis=1) / listed.sum(axis=1)
    return close.index[frac >= share]


# --------------------------------------------------------------------------- Eastmoney
def rebuild_total_returns(em: pd.DataFrame, tol=C.DIVIDEND_TOL):
    """Recover cash dividends and daily total returns from Eastmoney prices.

    Eastmoney's backward-adjusted close is an affine map of the raw close,
    ``hfq_t = a * close_t + b_t``: the scale ``a`` changes only on share-capital
    events and ``b`` steps up by ``a * D`` on each ex-dividend date. The dividend on
    date t is therefore ``D_t = diff(hfq)_t / a - diff(close)_t``; outside ex-dates
    this residual is rounding noise.

    Returns (total_returns, dividends, scale) indexed by date.
    """
    s = em.set_index("date").sort_index()
    d_close = s["close"].diff()
    d_hfq = s["adj_close_hfq"].diff()
    moved = d_close.abs() > 0
    slope = (d_hfq[moved] / d_close[moved]).round(3)
    # a rolling median keeps the scale piecewise constant and ignores ex-date jumps
    scale = slope.reindex(s.index).ffill().bfill().rolling(21, center=True, min_periods=1).median()
    resid = d_hfq / scale - d_close
    dividend = resid.where(resid > tol, 0.0).fillna(0.0)
    total_return = (s["close"] + dividend) / s["close"].shift() - 1
    return total_return, dividend[dividend > 0], scale


def validate_eastmoney(yahoo: pd.DataFrame, em: pd.DataFrame, ticker=C.VALIDATION_STOCK) -> dict:
    """Apply the Eastmoney method to a stock both vendors carry and compare with Yahoo."""
    tr, div, _ = rebuild_total_returns(em[em.ticker == ticker])
    y = yahoo[yahoo.ticker == ticker].set_index("date").sort_index()
    y_div = y["dividend"].dropna()
    y_div = y_div[y_div > 0]
    y_ret = y["adj_close"].pct_change(fill_method=None)
    both = pd.concat([tr.rename("eastmoney"), y_ret.rename("yahoo")], axis=1, sort=True).dropna()
    return {
        "ticker": ticker,
        "dividends_recovered": int(len(div)),
        "dividends_in_yahoo": int(len(y_div)),
        "ex_dates_matched": int(div.index.isin(y_div.index).sum()),
        "daily_return_correlation": float(both["eastmoney"].corr(both["yahoo"])),
        "days_compared": int(len(both)),
    }


# --------------------------------------------------------------------------- panel
@dataclass
class Panel:
    calendar: pd.DatetimeIndex
    returns: pd.DataFrame          # daily total returns, 85 constituents
    benchmark: pd.Series           # daily total return of 2800.HK
    constituents: pd.DataFrame
    closures: pd.DatetimeIndex
    vendor_zero_days: pd.DatetimeIndex
    quality: pd.DataFrame          # one row per stock
    dividends_0011: pd.Series
    validation: dict


def build_panel() -> Panel:
    yahoo = load_yahoo()
    em = load_eastmoney()
    constituents = load_constituents()

    stocks = yahoo[~yahoo.ticker.isin(C.NON_STOCKS)]
    close, volume, adj = wide(stocks, "close"), wide(stocks, "volume"), wide(stocks, "adj_close")

    closures = find_closures(volume, close)
    calendar = close.index.difference(closures)
    close, volume, adj = close.reindex(calendar), volume.reindex(calendar), adj.reindex(calendar)
    vendor_days = find_vendor_zero_volume_days(volume, close)

    # pre-listing placeholder rows: everything before the first day with positive volume
    first_trade = (volume.fillna(0) > 0).idxmax()
    before_first = pd.DataFrame(calendar.values[:, None] < first_trade.values[None, :],
                                index=calendar, columns=adj.columns)
    vendor_rows = stocks.groupby("ticker")["date"].agg(["min", "count"])
    adj = adj.mask(before_first)

    traded = adj.notna()
    zero = (volume.fillna(0) == 0) & traded
    on_vendor_day = pd.DataFrame(np.repeat(calendar.isin(vendor_days)[:, None], adj.shape[1], axis=1),
                                 index=calendar, columns=adj.columns)
    suspended = zero & ~on_vendor_day

    returns = adj.pct_change(fill_method=None)
    tr_0011, div_0011, _ = rebuild_total_returns(em[em.ticker == C.EASTMONEY_STOCK])
    returns[C.EASTMONEY_STOCK] = tr_0011.reindex(calendar)
    returns = returns.sort_index(axis=1)

    bench = yahoo[yahoo.ticker == C.BENCHMARK].set_index("date")["adj_close"]
    benchmark = bench.reindex(calendar).ffill().pct_change(fill_method=None).rename(C.BENCHMARK)

    rows = []
    for t in returns.columns:
        r = returns[t].dropna()
        is_em = t == C.EASTMONEY_STOCK
        rows.append({
            "ticker": t,
            "source": "Eastmoney" if is_em else "Yahoo Finance",
            "first_trading_day": r.index.min().date() if len(r) else None,
            "last_trading_day": r.index.max().date() if len(r) else None,
            "return_days": int(len(r)),
            "pre_listing_rows_removed": 0 if is_em else int((stocks.ticker.eq(t) & (stocks.date < first_trade[t])).sum()),
            "suspension_days_flagged": 0 if is_em else int(suspended[t].sum()),
            "largest_abs_daily_return": round(float(r.abs().max()), 4) if len(r) else None,
            "largest_move_date": r.abs().idxmax().date() if len(r) else None,
        })
    quality = pd.DataFrame(rows).merge(
        constituents[["ticker", "name_en", "sector_en"]], on="ticker", how="left")

    return Panel(
        calendar=calendar, returns=returns, benchmark=benchmark, constituents=constituents,
        closures=closures, vendor_zero_days=vendor_days, quality=quality,
        dividends_0011=div_0011, validation=validate_eastmoney(yahoo, em),
    )
