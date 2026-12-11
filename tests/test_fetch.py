"""The download script's parsers rebuild rows of the published raw files from vendor answers (no network here)."""
import gzip
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import pytest

from hkfactor import config as C

spec = importlib.util.spec_from_file_location("fetch_raw_data", Path(__file__).resolve().parents[1] / "scripts" / "fetch_raw_data.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


def ts(day: str) -> int:                       # 09:30 in Hong Kong, as Yahoo stamps a daily bar
    return int(datetime.fromisoformat(day + "T01:30:00").replace(tzinfo=timezone.utc).timestamp())


def test_yahoo_answer_gives_published_rows():
    payload = {"chart": {"result": [{
        "meta": {"gmtoffset": 28800},
        "timestamp": [ts("2015-06-02"), ts("2015-06-03"), ts("2015-06-04")],
        "indicators": {"quote": [{"open": [10.0, 10.4078, None], "high": [10.5, 10.445, None],
                                  "low": [9.9, 10.3087, None], "close": [10.2, 10.383, None],
                                  "volume": [1000, 44082453, None]}],
                       "adjclose": [{"adjclose": [6.8, 6.947639, None]}]},
        "events": {"dividends": {str(ts("2015-06-03")): {"amount": 0.129535, "date": ts("2015-06-03")}},
                   "splits": {str(ts("2015-06-03")): {"date": ts("2015-06-03"), "numerator": 11, "denominator": 10}}},
    }]}}
    rows = fetch.yahoo_rows("0003.HK", payload)
    assert len(rows) == 2                                      # the day without a close is left out
    assert ",".join(rows[1]) == "0003.HK,2015-06-03,10.4078,10.445,10.3087,10.383,6.947639,44082453,0.129535,1.1"
    assert ",".join(rows[0]) == "0003.HK,2015-06-02,10,10.5,9.9,10.2,6.8,1000,,"


def test_eastmoney_answers_give_published_row():
    raw = {"data": {"klines": ["2015-01-02,129.100,129.500,129.500,128.700,443653,57280324.000"]}}
    hfq = {"data": {"klines": ["2015-01-02,551.900,552.428,552.428,550.000,443653,57280324.000"]}}
    row = fetch.eastmoney_rows("0011.HK", raw, hfq)[0]
    assert ",".join(row) == "0011.HK,2015-01-02,129.100,129.500,128.700,129.500,552.428,443653,57280324.000,eastmoney"


@pytest.mark.parametrize("path,columns", [(C.YAHOO_FILE, fetch.YAHOO_COLUMNS), (C.EASTMONEY_FILE, fetch.EASTMONEY_COLUMNS)])
def test_headers_match_published_files(path, columns):
    if not path.exists():
        pytest.skip("raw file not present")
    with gzip.open(path, "rt") as fh:
        assert fh.readline().strip().split(",") == columns


def test_written_file_is_reproducible(tmp_path):
    rows = [["0003.HK", "2015-06-03", "1", "1", "1", "1", "1", "5", "", ""]]
    fetch.write_gz_csv(tmp_path / "a.csv.gz", fetch.YAHOO_COLUMNS, rows)
    fetch.write_gz_csv(tmp_path / "b.csv.gz", fetch.YAHOO_COLUMNS, rows)
    assert (tmp_path / "a.csv.gz").read_bytes() == (tmp_path / "b.csv.gz").read_bytes()
