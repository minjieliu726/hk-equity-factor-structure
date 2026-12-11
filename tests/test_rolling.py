"""Unit tests for the rolling-window PCA."""
import numpy as np
import pandas as pd
import pytest

from hkfactor import factors as F
from hkfactor import rolling as RL


def returns(n_stocks=20, n_days=504, seed=0, market_scale=0.012):
    rng = np.random.default_rng(seed)
    market = rng.normal(0, market_scale, n_days)
    X = market[:, None] * rng.uniform(0.6, 1.4, n_stocks) + rng.normal(0, 0.015, (n_days, n_stocks))
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    return pd.DataFrame(X, index=idx, columns=[f"S{i:02d}" for i in range(n_stocks)]), pd.Series(market, index=idx)


def test_single_full_window_equals_full_sample_pca():
    X, m = returns()
    roll = RL.rolling_pca(X, m, window=len(X), step=len(X))
    assert len(roll) == 1 and roll.index[0] == X.index[-1]
    assert roll["pc1_share"].iloc[0] == pytest.approx(F.pca(X).share.iloc[0])
    assert roll["noise_bound"].iloc[0] == pytest.approx(F.mp_upper_bound(X.shape[1], len(X)))


def test_windows_end_on_the_right_days():
    X, m = returns()
    roll = RL.rolling_pca(X, m, window=252, step=21)
    assert roll.index[0] == X.index[251]
    assert len(roll) == 1 + (len(X) - 252) // 21


def test_stronger_market_factor_raises_pc1_share():
    X1, m1 = returns(market_scale=0.005)
    X2, m2 = returns(market_scale=0.02)
    s1 = RL.rolling_pca(X1, m1)["pc1_share"].mean()
    s2 = RL.rolling_pca(X2, m2)["pc1_share"].mean()
    assert s2 > s1


def test_pure_noise_has_no_factor_above_the_bound():
    rng = np.random.default_rng(5)
    X = pd.DataFrame(rng.normal(0, 0.01, (504, 20)), index=pd.bdate_range("2020-01-01", periods=504))
    roll = RL.rolling_pca(X, X.mean(axis=1))
    assert roll["eigenvalues_above_noise_bound"].max() <= 1


def test_stock_without_price_change_is_left_out_of_its_window():
    X, m = returns()
    X.iloc[:252, 0] = 0.0
    roll = RL.rolling_pca(X, m)
    assert roll["stocks"].iloc[0] == X.shape[1] - 1
    assert roll["stocks"].iloc[-1] == X.shape[1]


def test_block_bootstrap_correlation_interval():
    rng = np.random.default_rng(8)
    x = pd.Series(np.cumsum(rng.normal(size=120)))
    r, lo, hi = RL.block_bootstrap_corr(x, 2 * x + 1)
    assert r == pytest.approx(1.0) and lo == pytest.approx(1.0) and hi == pytest.approx(1.0)
    # unrelated series: the 95% interval should cover zero in most samples. With only ten blocks of 12 the
    # percentile interval runs a little narrow (about 90% coverage in simulation), so the bound is loose.
    cover = [lo < 0 < hi for i in range(300)
             for _, lo, hi in [RL.block_bootstrap_corr(rng.normal(size=120), rng.normal(size=120), reps=500, seed=i)]]
    assert 0.83 < np.mean(cover) < 0.99
