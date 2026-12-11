# Data

## What is in this folder

| File | Committed | Contents |
| --- | --- | --- |
| `constituents_2025-06-30.csv` | yes | The 85 Hang Seng Index constituents at 30 June 2025 with English and Chinese names and industry labels, taken from the holdings in the [semi-annual report of an HSI tracking fund](https://group2.ccb.com/chn/attachDir/2025/09/2025092216270820344.pdf) |
| `SHA256SUMS` | yes | Checksums of the two raw files used for every number in the report |
| `raw/hk85_daily_yahoo_20150102_20261022.csv.gz` | **no** | Yahoo Finance daily bars, 2 Jan 2015 to 22 Oct 2026: 84 constituents, the Tracker Fund of Hong Kong (`2800.HK`), the Hang Seng Index (`^HSI`) and the US 13-week T-bill yield (`^IRX`) |
| `raw/hk0011_eastmoney_20150102_20260114.csv.gz` | **no** | Eastmoney daily bars: Hang Seng Bank (`0011.HK`, delisted January 2026), plus HSBC (`0005.HK`) and Tencent (`0700.HK`) for cross-source checks |

The raw price files are not redistributed because the vendors' terms do not allow it.
`python scripts/fetch_raw_data.py` downloads them again from the same two APIs (Yahoo Finance's chart API with
dividends and splits; Eastmoney's k-line API, unadjusted and backward-adjusted) and writes them in the same
format under the same names. `scripts/run_all.py` compares the files with `SHA256SUMS` before it starts. Vendors
revise history, so a fresh download will usually not match the checksums exactly; the pipeline then says so and
runs on the new files.

## Raw file columns

**Yahoo Finance**: `ticker, date, open, high, low, close, adj_close, volume, dividend, split_ratio`.
`adj_close` is adjusted for dividends and splits, so its percentage change is the daily total return.

**Eastmoney**: `ticker, date, open, high, low, close, adj_close_hfq, volume, amount, source`.
`adj_close_hfq` is Eastmoney's backward-adjusted close. It is an affine map of the raw close,
`hfq = a × close + b`, in which cash dividends enter additively through `b`.
`hkfactor.data.rebuild_total_returns` recovers each dividend as `Δhfq / a − Δclose` and
rebuilds total returns from the raw close.

## Data-quality issues found and how they are handled

| Issue | What was found | Treatment |
| --- | --- | --- |
| Exchange closures printed by the vendor | 3 typhoon days (2016-08-02, 2016-10-21, 2017-08-23) with zero volume and unchanged prices for every stock | Removed, leaving 2,904 trading days |
| Zero volume on trading days | 12 days on which most stocks show zero volume although prices moved; 11 are half-day sessions before Christmas, New Year and Lunar New Year | Flagged; prices kept |
| Pre-listing placeholder rows | 66 rows before the first trade: Midea (`0300`) 60, Wharf REIC (`1997`) 6 | Removed |
| Stock-specific zero-volume days | 400 stock-days (trading suspensions or missing volume), led by China Hongqiao (155) and OOIL (88); 309 of them show an unchanged price | Flagged; prices kept as reported |
| Delisted constituent | Hang Seng Bank (`0011`) is missing from Yahoo Finance | Rebuilt from Eastmoney: 44 cash dividends recovered |
| Method check | HSBC (`0005`) is in both sources | 39 of 39 dividends recovered on Yahoo's ex-dates; daily total returns correlate 0.9999 |
| Benchmark gap | `2800.HK` has no row for 2025-10-24 | Price carried forward so the move is counted on the next day |
| Late vendor history | Midea listed on 17 September 2024, but Yahoo prices start on 2 October 2024 | Midea falls outside the base window either way |

Per-stock flags are in [`results/tables/data_quality.csv`](../results/tables/data_quality.csv)
and the recovered Hang Seng Bank dividends in
[`results/tables/dividends_0011_recovered.csv`](../results/tables/dividends_0011_recovered.csv).
