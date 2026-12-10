"""Unit tests for the PCA helpers on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from hkfactor import factors as F


def one_factor_returns(n_stocks=30, n_days=1000, seed=0):
    rng = np.random.default_rng(seed)
    market = rng.normal(0, 0.012, n_days)
    beta = rng.uniform(0.6, 1.4, n_stocks)
    noise = rng.normal(0, 0.015, (n_days, n_stocks))
    X = market[:, None] * beta[None, :] + noise
    idx = pd.bdate_range("2021-01-01", periods=n_days)
    return pd.DataFrame(X, index=idx, columns=[f"S{i:02d}" for i in range(n_stocks)]), pd.Series(market, index=idx)


def test_noise_bound_matches_report():
    assert F.mp_upper_bound(84, 1064) == pytest.approx(1.6409, abs=1e-4)


def test_correlation_eigenvalues_sum_to_n():
    X, _ = one_factor_returns()
    res = F.pca(X)
    assert res.eigenvalues.sum() == pytest.approx(X.shape[1])
    assert res.cumulative.iloc[-1] == pytest.approx(1.0)
    assert (np.diff(res.eigenvalues.values) <= 1e-12).all()


def test_market_factor_is_found():
    X, market = one_factor_returns()
    res = F.pca(X)
    assert (res.loadings["PC1"] > 0).all()
    assert res.scores["PC1"].corr(market) > 0.95
    assert int((res.eigenvalues > F.mp_upper_bound(X.shape[1], len(X))).sum()) == 1


def test_n_components():
    cum = pd.Series([0.40, 0.55, 0.80, 0.90, 1.0])
    assert F.n_components(cum, 0.5) == 2
    assert F.n_components(cum, 0.8) == 3
    assert F.n_components(cum, 0.9) == 4


def test_tucker_congruence():
    a = np.array([1.0, 2.0, 3.0])
    assert F.tucker_congruence(a, 2 * a) == pytest.approx(1.0)
    assert F.tucker_congruence(a, -a) == pytest.approx(-1.0)
    assert F.tucker_congruence([1, 0], [0, 1]) == pytest.approx(0.0)


def test_pc1_portfolio_is_fully_invested():
    X, _ = one_factor_returns()
    w = F.pc1_portfolio_weights(F.pca(X), X)
    assert w.sum() == pytest.approx(1.0)
    assert (w > 0).all()


def test_orient_flips_scores_with_loadings():
    X, _ = one_factor_returns()
    res = F.pca(X)
    before = res.scores["PC2"].copy()
    ref = [res.loadings["PC2"].idxmin()]
    res = F.orient(res, ref, components=("PC2",))
    assert res.loadings.loc[ref, "PC2"].mean() > 0
    assert np.allclose(res.scores["PC2"].values, -before.values)


def test_weekly_compounding():
    idx = pd.bdate_range("2024-01-01", periods=10)
    r = pd.Series(0.01, index=idx)
    w = F.to_weekly(r)
    assert w.iloc[0] == pytest.approx(1.01 ** 5 - 1)
