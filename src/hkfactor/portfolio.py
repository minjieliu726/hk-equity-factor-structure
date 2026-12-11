"""Out-of-sample test: global minimum-variance portfolios from different covariance estimators."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import config as C


# ------------------------------------------------------------------ covariance estimators
def factor_covariance(W: np.ndarray, k: int) -> np.ndarray:
    """k-factor model of the correlation matrix (principal components), rescaled to covariances.

    The diagonal is kept exact: each stock's variance not explained by the k factors is its specific variance.
    """
    sd = W.std(axis=0, ddof=1)
    corr = np.corrcoef(W, rowvar=False)
    vals, vecs = np.linalg.eigh(corr)
    top = np.argsort(vals)[::-1][:k]
    loadings = vecs[:, top] * np.sqrt(vals[top])
    model = loadings @ loadings.T
    np.fill_diagonal(model, 1.0)
    return model * np.outer(sd, sd)


def factors_above_bound(W: np.ndarray) -> int:
    t, n = W.shape
    eig = np.linalg.eigvalsh(np.corrcoef(W, rowvar=False))
    return max(1, int((eig > (1 + np.sqrt(n / t)) ** 2).sum()))


def ledoit_wolf_identity(W: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit and Wolf (2004, J. Multivariate Analysis): shrinkage toward a scaled identity.

    Used in the tests as a check against scikit-learn's LedoitWolf.
    """
    Y = W - W.mean(axis=0)
    t, n = Y.shape
    S = Y.T @ Y / t
    target = np.trace(S) / n * np.eye(n)
    d2 = np.sum((S - target) ** 2)
    b2 = min(sum(np.sum((np.outer(y, y) - S) ** 2) for y in Y) / t ** 2, d2)
    delta = b2 / d2
    return delta * target + (1 - delta) * S, float(delta)


def ledoit_wolf_constant_correlation(W: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit and Wolf (2004, 'Honey, I shrunk the sample covariance matrix'): shrinkage toward
    a constant-correlation matrix, with the intensity estimated in closed form."""
    Y = W - W.mean(axis=0)
    t, n = Y.shape
    S = Y.T @ Y / t
    var = np.diag(S).copy()
    sd = np.sqrt(var)
    rbar = ((S / np.outer(sd, sd)).sum() - n) / (n * (n - 1))
    target = rbar * np.outer(sd, sd)
    np.fill_diagonal(target, var)
    Y2 = Y ** 2
    pi_mat = (Y2.T @ Y2) / t - S ** 2
    pi_hat = pi_mat.sum()
    theta = ((Y ** 3).T @ Y) / t - var[:, None] * S
    np.fill_diagonal(theta, 0.0)
    rho_hat = np.trace(pi_mat) + rbar * np.sum(np.outer(1 / sd, sd) * theta)
    gamma_hat = np.sum((target - S) ** 2)
    delta = max(0.0, min(1.0, (pi_hat - rho_hat) / gamma_hat / t))
    return delta * target + (1 - delta) * S, float(delta)


ESTIMATORS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "Sample covariance": lambda W: np.cov(W, rowvar=False),
    "PCA, 1 factor": lambda W: factor_covariance(W, 1),
    "PCA, 3 factors": lambda W: factor_covariance(W, 3),
    "PCA, 5 factors": lambda W: factor_covariance(W, 5),
    "PCA, factors above noise bound": lambda W: factor_covariance(W, factors_above_bound(W)),
    "Ledoit-Wolf shrinkage": lambda W: ledoit_wolf_constant_correlation(W)[0],
}


# ------------------------------------------------------------------ portfolios
def gmv_weights(sigma: np.ndarray, long_only: bool = False, w0: np.ndarray | None = None) -> np.ndarray:
    """Global minimum-variance weights (fully invested); long_only adds 0 <= w <= 1."""
    n = sigma.shape[0]
    ones = np.ones(n)
    if not long_only:
        x = np.linalg.solve(sigma, ones)
        return x / x.sum()
    start = np.full(n, 1 / n) if w0 is None or w0.sum() <= 0 else w0 / w0.sum()
    res = minimize(lambda w: w @ sigma @ w, start, jac=lambda w: 2 * sigma @ w, method="SLSQP",
                   bounds=[(0.0, 1.0)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: ones}],
                   options={"ftol": 1e-12, "maxiter": 500})
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


def backtest(X: pd.DataFrame, estimator: Callable | None, window: int = C.TRADING_DAYS, step: int = 21,
             long_only: bool = False, forecast: bool = False):
    """Re-estimate on the trailing `window` days every `step` days and hold the weights for the next `step` days.

    Weights at a rebalance use only returns before that day. Stocks with no price change in a window get zero
    weight. estimator=None gives the equal-weight portfolio. Returns daily out-of-sample returns and the weights;
    with forecast=True also the daily volatility that the estimator predicted for the portfolio it chose
    (sqrt(w' S w), constant within each holding period). Equal weight, which uses no estimator, is predicted with
    the sample covariance: a baseline for forecast errors that do not come from optimisation.
    """
    R = X.to_numpy()
    T, N = R.shape
    out, weights, dates, predicted = [], [], [], []
    for start in range(window, T, step):
        W = R[start - window:start]
        w = np.full(N, 1.0 / N)
        pred = float(np.sqrt(w @ np.cov(W, rowvar=False) @ w)) if forecast else np.nan
        if estimator is not None:
            keep = W.std(axis=0) > 0
            prev = weights[-1][keep] if weights else None
            S = estimator(W[:, keep])
            w = np.zeros(N)
            w[keep] = gmv_weights(S, long_only=long_only, w0=prev)
            pred = float(np.sqrt(w[keep] @ S @ w[keep]))
        weights.append(w)
        dates.append(X.index[start])
        days = X.index[start:start + step]
        out.append(pd.Series(R[start:start + step] @ w, index=days))
        predicted.append(pd.Series(pred, index=days))
    result = (pd.concat(out), pd.DataFrame(weights, index=pd.Index(dates, name="rebalance"), columns=X.columns))
    return (*result, pd.concat(predicted)) if forecast else result


def forecast_accuracy(returns: pd.Series, predicted: pd.Series) -> dict:
    """How well the predicted volatility matched the realised one, out of sample.

    bias_statistic is the standard deviation of returns divided by their predicted volatility: 1 for unbiased
    forecasts, above 1 when risk was underestimated (Barra's bias test). predicted_vol is the annualised
    root-mean-square of the daily forecasts, comparable with the realised annual volatility.
    """
    z = returns / predicted
    return {"predicted_vol": float(np.sqrt((predicted ** 2).mean() * C.TRADING_DAYS)),
            "bias_statistic": float(z.std(ddof=1))}


def summarize(returns: pd.Series, weights: pd.DataFrame) -> dict:
    W = weights.to_numpy()
    return {"annual_vol": returns.std(ddof=1) * np.sqrt(C.TRADING_DAYS),
            "annual_return": (1 + returns).prod() ** (C.TRADING_DAYS / len(returns)) - 1,
            "turnover": np.abs(np.diff(W, axis=0)).sum(axis=1).mean(),
            "gross_exposure": np.abs(W).sum(axis=1).mean(),
            "max_weight": W.max(axis=1).mean(),
            "rebalances": len(W), "days": len(returns)}


def block_bootstrap_vol_difference(a: pd.Series, b: pd.Series, block: int = 21, reps: int = 2000,
                                   seed: int = 11) -> tuple[float, float, float]:
    """Annualised volatility of a minus that of b on the same days, with a circular block-bootstrap 95% interval."""
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(reps, int(np.ceil(n / block))))
    idx = ((starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]) % n
    scale = np.sqrt(C.TRADING_DAYS)
    diffs = a[idx].std(axis=1, ddof=1) * scale - b[idx].std(axis=1, ddof=1) * scale
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(a.std(ddof=1) * scale - b.std(ddof=1) * scale), float(lo), float(hi)
