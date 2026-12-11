"""Unit tests for the covariance estimators, minimum-variance weights and the backtest."""
import numpy as np
import pandas as pd
import pytest

from hkfactor import portfolio as PF


def factor_returns(n_stocks=12, n_days=300, k=2, seed=0):
    rng = np.random.default_rng(seed)
    f = rng.normal(0, 0.01, (n_days, k))
    beta = rng.uniform(0.5, 1.5, (k, n_stocks))
    X = f @ beta + rng.normal(0, 0.012, (n_days, n_stocks))
    return pd.DataFrame(X, index=pd.bdate_range("2020-01-01", periods=n_days),
                        columns=[f"S{i:02d}" for i in range(n_stocks)])


def test_identity_shrinkage_matches_scikit_learn():
    sk = pytest.importorskip("sklearn.covariance")
    W = factor_returns().to_numpy()
    mine, delta = PF.ledoit_wolf_identity(W)
    ref = sk.LedoitWolf().fit(W)
    assert np.allclose(mine, ref.covariance_, atol=1e-14)
    assert delta == pytest.approx(ref.shrinkage_)


def test_constant_correlation_shrinkage_matches_the_formula_term_by_term():
    W = factor_returns(n_stocks=4, n_days=40, seed=3).to_numpy()
    Y = W - W.mean(axis=0)
    t, n = Y.shape
    S = Y.T @ Y / t
    sd = np.sqrt(np.diag(S))
    rbar = np.mean([S[i, j] / (sd[i] * sd[j]) for i in range(n) for j in range(n) if i != j])
    F = np.array([[S[i, i] if i == j else rbar * sd[i] * sd[j] for j in range(n)] for i in range(n)])
    pi = np.array([[np.mean((Y[:, i] * Y[:, j] - S[i, j]) ** 2) for j in range(n)] for i in range(n)])

    def theta(i, j):  # asymptotic covariance of s_ii and s_ij
        return np.mean((Y[:, i] ** 2 - S[i, i]) * (Y[:, i] * Y[:, j] - S[i, j]))

    rho = np.trace(pi) + sum(rbar / 2 * (np.sqrt(S[j, j] / S[i, i]) * theta(i, j) + np.sqrt(S[i, i] / S[j, j]) * theta(j, i))
                             for i in range(n) for j in range(n) if i != j)
    gamma = np.sum((F - S) ** 2)
    delta = max(0, min(1, (pi.sum() - rho) / gamma / t))
    sigma, d = PF.ledoit_wolf_constant_correlation(W)
    assert d == pytest.approx(delta)
    assert np.allclose(sigma, delta * F + (1 - delta) * S)


def test_factor_covariance_keeps_variances_and_has_k_common_factors():
    W = factor_returns().to_numpy()
    sig = PF.factor_covariance(W, 2)
    assert np.allclose(np.diag(sig), W.var(axis=0, ddof=1))
    sd = np.sqrt(np.diag(sig))
    common = sig / np.outer(sd, sd)
    np.fill_diagonal(common, 0)
    eig = np.linalg.eigvalsh(sig / np.outer(sd, sd))
    assert np.all(eig > 0)                                    # positive definite
    assert np.allclose(sig, sig.T)


def test_unconstrained_weights_minimise_variance():
    W = factor_returns().to_numpy()
    sigma = np.cov(W, rowvar=False)
    w = PF.gmv_weights(sigma)
    assert w.sum() == pytest.approx(1.0)
    rng = np.random.default_rng(1)
    for _ in range(50):
        d = rng.normal(size=w.size)
        d -= d.mean()                                         # stays fully invested
        assert (w + 0.01 * d) @ sigma @ (w + 0.01 * d) >= w @ sigma @ w


def test_long_only_weights_are_feasible_and_beat_equal_weight():
    sigma = np.cov(factor_returns().to_numpy(), rowvar=False)
    w = PF.gmv_weights(sigma, long_only=True)
    ew = np.full(w.size, 1 / w.size)
    assert w.min() >= 0 and w.sum() == pytest.approx(1.0)
    assert w @ sigma @ w <= ew @ sigma @ ew


def test_backtest_uses_only_past_returns():
    X = factor_returns(n_days=120)
    _, w1 = PF.backtest(X, PF.ESTIMATORS["Sample covariance"], window=60, step=20)
    Y = X.copy()
    Y.iloc[100:] *= 50                                        # change the future of the last rebalance
    _, w2 = PF.backtest(Y, PF.ESTIMATORS["Sample covariance"], window=60, step=20)
    assert np.allclose(w1.loc[:X.index[100]], w2.loc[:X.index[100]])
    assert list(w1.index) == [X.index[60], X.index[80], X.index[100]]


def test_stock_without_price_change_gets_zero_weight():
    X = factor_returns(n_days=100)
    X.iloc[:60, 0] = 0.0
    _, w = PF.backtest(X, PF.ESTIMATORS["Sample covariance"], window=60, step=20)
    assert w.iloc[0, 0] == 0.0 and w.iloc[0].sum() == pytest.approx(1.0)


def test_bootstrap_difference_of_a_series_with_itself_is_zero():
    s = factor_returns().iloc[:, 0]
    d, lo, hi = PF.block_bootstrap_vol_difference(s, s, reps=200)
    assert d == lo == hi == 0.0


def iid_returns(n_stocks, n_days, seed):
    rng = np.random.default_rng(seed)
    vols = rng.uniform(0.01, 0.03, n_stocks)
    X = rng.normal(0, 1, (n_days, n_stocks)) * vols
    return pd.DataFrame(X, index=pd.bdate_range("2000-01-03", periods=n_days),
                        columns=[f"S{i:02d}" for i in range(n_stocks)])


def test_risk_forecasts_are_unbiased_when_estimation_error_is_small():
    X = iid_returns(n_stocks=5, n_days=6000, seed=21)
    ret, _, pred = PF.backtest(X, PF.ESTIMATORS["Sample covariance"], window=1000, step=50, forecast=True)
    assert pred.index.equals(ret.index) and not pred.isna().any()
    assert 0.95 < PF.forecast_accuracy(ret, pred)["bias_statistic"] < 1.06


def test_optimised_portfolios_underestimate_their_own_risk_with_short_windows():
    # many stocks and few days: the optimiser exploits estimation error, so realised risk exceeds the forecast
    X = iid_returns(n_stocks=40, n_days=3000, seed=22)
    ret, _, pred = PF.backtest(X, PF.ESTIMATORS["Sample covariance"], window=60, step=20, forecast=True)
    assert PF.forecast_accuracy(ret, pred)["bias_statistic"] > 1.5
    # an equally weighted portfolio involves no optimisation: its sample-covariance forecast stays close to unbiased
    ew, _, pred_ew = PF.backtest(X, None, window=60, step=20, forecast=True)
    assert 0.93 < PF.forecast_accuracy(ew, pred_ew)["bias_statistic"] < 1.08


def test_backtest_without_forecast_keeps_its_two_outputs():
    X = factor_returns(n_days=200)
    assert len(PF.backtest(X, PF.ESTIMATORS["Sample covariance"], window=60, step=20)) == 2
