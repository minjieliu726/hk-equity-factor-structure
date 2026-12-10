"""Principal component analysis of daily returns and the statistics built on it."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C


def complete_window(returns: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Returns in [start, end] for the stocks with no missing day in that window."""
    window = returns.loc[start:end]
    return window.loc[:, window.notna().all()]


@dataclass
class PCAResult:
    eigenvalues: pd.Series
    loadings: pd.DataFrame        # stocks x components (unit-length columns)
    scores: pd.DataFrame          # dates x components
    share: pd.Series              # share of total variance
    cumulative: pd.Series
    kind: str


def pca(X: pd.DataFrame, kind: str = "correlation") -> PCAResult:
    """Eigen-decomposition of the correlation (standardised returns) or covariance matrix.

    The sign of each component is arbitrary; PC1 is oriented so that its loadings sum to
    a positive number. Use :func:`orient` to fix the signs of later components.
    """
    centred = X - X.mean()
    M = centred / X.std(ddof=1) if kind == "correlation" else centred
    S = (M.T @ M) / (len(M) - 1)
    eigval, eigvec = np.linalg.eigh(S.values)
    order = np.argsort(eigval)[::-1]
    eigval, eigvec = eigval[order], eigvec[:, order]
    eigvec[:, 0] *= np.sign(eigvec[:, 0].sum())
    names = [f"PC{k + 1}" for k in range(len(eigval))]
    loadings = pd.DataFrame(eigvec, index=X.columns, columns=names)
    scores = pd.DataFrame(M.values @ eigvec, index=X.index, columns=names)
    share = pd.Series(eigval / eigval.sum(), index=names)
    return PCAResult(pd.Series(eigval, index=names), loadings, scores, share, share.cumsum(), kind)


def orient(res: PCAResult, reference: list, components=("PC2", "PC3", "PC4")) -> PCAResult:
    """Flip components so that the average loading of ``reference`` stocks is positive."""
    for pc in components:
        if res.loadings.loc[reference, pc].mean() < 0:
            res.loadings[pc] *= -1
            res.scores[pc] *= -1
    return res


def mp_upper_bound(n_series: int, n_obs: int) -> float:
    """Largest eigenvalue of a correlation matrix of pure noise (Marchenko-Pastur)."""
    return (1 + np.sqrt(n_series / n_obs)) ** 2


def n_components(cumulative: pd.Series, threshold: float) -> int:
    """Smallest number of components whose cumulative share reaches ``threshold``."""
    return int(np.searchsorted(cumulative.values, threshold) + 1)


def tucker_congruence(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def split_half_congruence(X: pd.DataFrame, k: int = 4) -> list:
    """Absolute Tucker congruence of loadings estimated on the two halves of the sample."""
    half = len(X) // 2
    first, second = pca(X.iloc[:half]).loadings, pca(X.iloc[half:]).loadings
    return [abs(tucker_congruence(first.iloc[:, j], second.iloc[:, j])) for j in range(k)]


def pc1_portfolio_weights(res: PCAResult, X: pd.DataFrame) -> pd.Series:
    """Fully invested weights proportional to PC1 loading divided by volatility."""
    raw = res.loadings["PC1"] / X.std(ddof=1)
    return raw / raw.sum()


def to_weekly(daily: pd.DataFrame | pd.Series):
    """Compound daily returns into Friday-ending weeks."""
    return (1 + daily).resample("W-FRI").prod() - 1


def annualised(returns: pd.Series, periods: int = C.TRADING_DAYS) -> tuple:
    """Geometric annualised return and annualised volatility."""
    growth = float((1 + returns).prod())
    return growth ** (periods / len(returns)) - 1, float(returns.std(ddof=1) * np.sqrt(periods))


def specification(X: pd.DataFrame, benchmark: pd.Series, kind: str = "correlation") -> dict:
    """One row of the robustness table."""
    res = pca(X, kind)
    n_obs, n_series = X.shape
    above = int((res.eigenvalues > mp_upper_bound(n_series, n_obs)).sum()) if kind == "correlation" else None
    return {
        "observations": n_obs,
        "stocks": n_series,
        "pc1_share": float(res.share.iloc[0]),
        "components_for_90pct": n_components(res.cumulative, 0.90),
        "eigenvalues_above_noise_bound": above,
        "corr_pc1_with_hsi": float(abs(res.scores["PC1"].corr(benchmark.reindex(X.index)))),
    }


def correlation_summary(X: pd.DataFrame, sectors: pd.Series) -> dict:
    """Average pairwise correlation overall, within sectors and across sectors."""
    corr = X.corr().values
    sec = sectors.reindex(X.columns).to_numpy(dtype=object)
    off = ~np.eye(len(sec), dtype=bool)
    same = sec[:, None] == sec[None, :]
    within = {}
    for s in pd.unique(sec):
        m = sec == s
        if m.sum() > 1:
            block = corr[np.ix_(m, m)]
            within[s] = float(block[~np.eye(m.sum(), dtype=bool)].mean())
    return {
        "mean_all": float(corr[off].mean()),
        "mean_within_sector": float(corr[same & off].mean()),
        "mean_across_sectors": float(corr[~same].mean()),
        "min": float(corr[off].min()),
        "max": float(corr[off].max()),
        "within_by_sector": within,
    }


def sector_average_loadings(res: PCAResult, sectors: pd.Series, components=("PC2", "PC3", "PC4")) -> pd.DataFrame:
    L = res.loadings[list(components)]
    return L.groupby(sectors.reindex(L.index)).mean()


def extreme_loadings(res: PCAResult, names: pd.Series, components=("PC2", "PC3", "PC4"), k: int = 5) -> pd.DataFrame:
    rows = []
    for pc in components:
        s = res.loadings[pc].sort_values()
        rows.append({
            "component": pc,
            "most_negative": ", ".join(names.reindex(s.index[:k])),
            "most_positive": ", ".join(names.reindex(s.index[::-1][:k])),
        })
    return pd.DataFrame(rows)
