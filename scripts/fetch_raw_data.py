"""Download the two raw price files from their vendors into data/raw/.

    python scripts/fetch_raw_data.py [--end 2026-10-22]

The published files were built from the same two sources, in the same format:

* Yahoo Finance chart API: daily bars with dividends and splits, 2 January 2015 to the end date, for the
  84 constituents other than Hang Seng Bank, the Tracker Fund (2800.HK), the Hang Seng Index (^HSI) and the
  US 13-week T-bill yield (^IRX).
* Eastmoney k-line API: unadjusted and backward-adjusted (hfq) daily bars for Hang Seng Bank (0011, delisted
  in January 2026), HSBC (0005) and Tencent (0700).

Vendors revise their history (adjusted closes are recomputed after every new dividend), so a fresh download will
not match data/SHA256SUMS byte for byte. scripts/run_all.py then says so and rebuilds every result from the new
files; tests/test_results.py shows which published numbers moved. Requests are spaced out; please keep it that way.
Needs `requests` (python -m pip install requests).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hkfactor import config as C  # noqa: E402

YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
EASTMONEY_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
YAHOO_COLUMNS = ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume", "dividend", "split_ratio"]
EASTMONEY_COLUMNS = ["ticker", "date", "open", "high", "low", "close", "adj_close_hfq", "volume", "amount", "source"]
EXTRA_YAHOO = ["2800.HK", "^HSI", "^IRX"]
EASTMONEY_SECIDS = {"0011.HK": "116.00011", "0005.HK": "116.00005", "0700.HK": "116.00700"}
START = "2015-01-01"
HEADERS = {"User-Agent": "Mozilla/5.0 (research script; hk-equity-factor-structure)"}


def num(x, digits: int) -> str:
    """Rounded, without trailing zeros: 103.0 -> '103', 0.70 -> '0.7' (the format of the published files)."""
    if x is None:
        return ""
    s = f"{x:.{digits}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _local_date(ts: int, gmtoffset: int) -> str:
    return (datetime.fromtimestamp(ts, tz=timezone.utc) + timedelta(seconds=gmtoffset)).strftime("%Y-%m-%d")


def yahoo_rows(symbol: str, payload: dict) -> list[list[str]]:
    """Rows of the Yahoo file from one chart-API answer. Days without a close are left out."""
    res = payload["chart"]["result"][0]
    off = int(res["meta"].get("gmtoffset", 0))
    quote = res["indicators"]["quote"][0]
    adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose", [None] * len(res["timestamp"]))
    events = res.get("events", {})
    div = {_local_date(int(v["date"]), off): v["amount"] for v in events.get("dividends", {}).values()}
    split = {_local_date(int(v["date"]), off): v["numerator"] / v["denominator"] for v in events.get("splits", {}).values()}
    rows = []
    for i, ts in enumerate(res["timestamp"]):
        if quote["close"][i] is None:
            continue
        day = _local_date(int(ts), off)
        vol = quote["volume"][i]
        rows.append([symbol, day, num(quote["open"][i], 4), num(quote["high"][i], 4), num(quote["low"][i], 4),
                     num(quote["close"][i], 4), num(adj[i], 6), "" if vol is None else str(int(vol)),
                     num(div.get(day), 6), num(split.get(day), 6)])
    return rows


def eastmoney_rows(ticker: str, raw: dict, hfq: dict) -> list[list[str]]:
    """Rows of the Eastmoney file from the unadjusted (fqt=0) and backward-adjusted (fqt=2) k-lines.

    A k-line reads 'date,open,close,high,low,volume,amount' (fields f51 to f57).
    """
    hfq_close = {k.split(",")[0]: k.split(",")[2] for k in hfq["data"]["klines"]}
    rows = []
    for k in raw["data"]["klines"]:
        f = k.split(",")
        rows.append([ticker, f[0], f[1], f[3], f[4], f[2], hfq_close.get(f[0], ""), f[5], f[6], "eastmoney"])
    return rows


def write_gz_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as fh:
        fh.write(buf.getvalue().encode("utf-8"))      # no name or time in the gzip header: same input, same bytes


def _get(session, url: str, params: dict, tries: int = 4) -> dict:
    for attempt in range(tries):
        r = session.get(url, params=params, headers=HEADERS, timeout=30)
        if r.status_code == 200:
            return r.json()
        time.sleep(2 ** attempt)
    r.raise_for_status()
    raise RuntimeError(f"{url} answered {r.status_code}")


def fetch_yahoo(session, symbol: str, start: str, end: str) -> dict:
    p1 = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp())
    p2 = int((datetime.fromisoformat(end) + timedelta(days=1)).replace(tzinfo=timezone.utc).timestamp())
    return _get(session, YAHOO_URL.format(symbol=symbol),
                {"period1": p1, "period2": p2, "interval": "1d", "events": "div,splits", "includeAdjustedClose": "true"})


def fetch_eastmoney(session, secid: str, fqt: int, start: str, end: str) -> dict:
    return _get(session, EASTMONEY_URL, {"secid": secid, "fields1": "f1,f2,f3,f4,f5,f6",
                                         "fields2": "f51,f52,f53,f54,f55,f56,f57", "klt": 101, "fqt": fqt,
                                         "beg": start.replace("-", ""), "end": end.replace("-", ""), "lmt": 100000})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--end", default="2026-10-22", help="last day to download (the published files end on 2026-10-22)")
    ap.add_argument("--pause", type=float, default=0.5, help="seconds between requests")
    args = ap.parse_args()
    import requests

    with open(ROOT / "data" / "constituents_2025-06-30.csv", encoding="utf-8") as fh:
        cons = [row["ticker"] for row in csv.DictReader(fh)]
    symbols = [t for t in cons if t != "0011.HK"] + EXTRA_YAHOO      # Hang Seng Bank comes from Eastmoney
    with requests.Session() as s:
        rows = []
        for sym in symbols:
            got = yahoo_rows(sym, fetch_yahoo(s, sym, START, args.end))
            rows += [r for r in got if r[1] <= args.end]
            print(f"Yahoo {sym}: {len(got)} days")
            time.sleep(args.pause)
        write_gz_csv(C.YAHOO_FILE, YAHOO_COLUMNS, rows)
        rows = []
        for ticker, secid in EASTMONEY_SECIDS.items():
            raw = fetch_eastmoney(s, secid, 0, START, args.end)
            time.sleep(args.pause)
            hfq = fetch_eastmoney(s, secid, 2, START, args.end)
            time.sleep(args.pause)
            got = eastmoney_rows(ticker, raw, hfq)
            rows += [r for r in got if r[1] <= args.end]
            print(f"Eastmoney {ticker}: {len(got)} days")
        write_gz_csv(C.EASTMONEY_FILE, EASTMONEY_COLUMNS, rows)
    print(f"wrote {C.YAHOO_FILE.name} and {C.EASTMONEY_FILE.name} in {C.YAHOO_FILE.parent}")


if __name__ == "__main__":
    main()
