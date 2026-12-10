"""Paths, sample windows and constants used across the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

# Raw vendor files (not redistributed; see data/README.md)
YAHOO_FILE = RAW / "hk85_daily_yahoo_20150102_20261022.csv.gz"
EASTMONEY_FILE = RAW / "hk0011_eastmoney_20150102_20260114.csv.gz"
CHECKSUMS_FILE = DATA / "SHA256SUMS"
CONSTITUENTS_FILE = DATA / "constituents_2025-06-30.csv"

# Reference series inside the Yahoo file that are not index constituents
BENCHMARK = "2800.HK"          # Tracker Fund of Hong Kong: total-return proxy for the HSI
NON_STOCKS = ("2800.HK", "^HSI", "^IRX")

EASTMONEY_STOCK = "0011.HK"    # Hang Seng Bank, delisted January 2026, missing from Yahoo
VALIDATION_STOCK = "0005.HK"   # HSBC, available from both vendors

# Sample windows
BASE_START, BASE_END = "2021-09-01", "2025-12-31"   # longest window with 84 complete series
LONG_START, LONG_END = "2016-01-01", "2025-12-31"   # robustness: 63 stocks listed throughout

TRADING_DAYS = 252

# Cleaning thresholds
CLOSURE_SHARE = 0.95          # share of stocks with zero volume AND unchanged close on a closure day
VENDOR_ZERO_SHARE = 0.50      # share of stocks with zero volume on a vendor zero-volume day
DIVIDEND_TOL = 0.02           # HKD; smaller residuals in the Eastmoney decomposition are rounding

# Display order of sectors in figures
SECTOR_ORDER = [
    "Information Technology", "Consumer Discretionary", "Healthcare", "Industrials",
    "Consumer Staples", "Materials", "Energy", "Telecommunications", "Utilities",
    "Properties & Construction", "Financials", "Conglomerates",
]
SECTOR_SHORT = {
    "Information Technology": "IT", "Consumer Discretionary": "Cons. discretionary",
    "Healthcare": "Healthcare", "Industrials": "Industrials", "Consumer Staples": "Cons. staples",
    "Materials": "Materials", "Energy": "Energy", "Telecommunications": "Telecom",
    "Utilities": "Utilities", "Properties & Construction": "Property & constr.",
    "Financials": "Financials", "Conglomerates": "Conglomerates",
}
