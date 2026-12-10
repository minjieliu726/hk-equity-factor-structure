"""The dividend recovery must undo Eastmoney's affine backward adjustment exactly."""
import numpy as np
import pandas as pd

from hkfactor.data import rebuild_total_returns


def make_series(scale=2.34, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=400)
    close = np.round(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates)))), 2)
    dividends = pd.Series(0.0, index=dates)
    for d, amount in [(50, 1.30), (130, 0.85), (260, 1.10), (390, 0.70)]:
        dividends.iloc[d] = amount
    hfq = np.round(scale * close + scale * dividends.cumsum().values + 400.0, 3)
    em = pd.DataFrame({"date": dates, "close": close, "adj_close_hfq": hfq})
    return em, dividends, close


def test_recovers_every_dividend():
    em, dividends, _ = make_series()
    _, recovered, scale = rebuild_total_returns(em)
    expected = dividends[dividends > 0]
    assert list(recovered.index) == list(expected.index)
    assert np.allclose(recovered.values, expected.values, atol=0.005)
    assert np.allclose(scale.values, 2.34, atol=1e-3)


def test_total_returns_add_back_the_dividend():
    em, dividends, close = make_series(scale=1.5584, seed=1)
    tr, _, _ = rebuild_total_returns(em)
    close = pd.Series(close, index=dividends.index)
    expected = (close + dividends) / close.shift() - 1
    assert np.allclose(tr.dropna().values, expected.dropna().values, atol=1e-4)


def test_no_dividend_no_detection():
    em, _, _ = make_series()
    em["adj_close_hfq"] = np.round(2.34 * em["close"] + 400.0, 3)
    _, recovered, _ = rebuild_total_returns(em)
    assert recovered.empty
