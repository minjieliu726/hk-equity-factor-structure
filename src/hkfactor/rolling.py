"""Rolling-window principal component analysis: how the factor structure changes over time."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def _window_stats(W: np.ndarray, window: int) -> dict:
    keep = W.std(axis=0) > 0                     # a stock suspended for the whole window has no variance
    W = W[:, keep]
    corr = np.corrcoef(W, rowvar=False)
    n = corr.shape[0]
    eig = np.sort(np.linalg.eigvalsh(corr))[::-1]
    bound = (1 + np.sqrt(n / window)) ** 2
    return {"stocks": n, "pc1_share": eig[0] / n, "pc2_share": eig[1] / n,
            "eigenvalues_above_noise_bound": int((eig > bound).sum()), "noise_bound": bound,
            "average_correlation": corr[np.triu_indices(n, 1)].mean()}


def rolling_pca(X: pd.DataFrame, benchmark: pd.Series, window: int = C.TRADING_DAYS, step: int = 21) -> pd.DataFrame:
    """Correlation PCA on trailing windows of `window` days, moved forward `step` days at a time.

    The index is the last day of each window. The benchmark's annualised volatility over the same
    window is reported alongside.
    """
    vals = X.to_numpy()
    bench = benchmark.reindex(X.index).to_numpy()
    rows = []
    for end in range(window, len(X) + 1, step):
        row = _window_stats(vals[end - window:end], window)
        row["benchmark_vol"] = np.std(bench[end - window:end], ddof=1) * np.sqrt(C.TRADING_DAYS)
        row["end"] = X.index[end - 1]
        rows.append(row)
    return pd.DataFrame(rows).set_index("end")


def rolling_pca_all_stocks(returns: pd.DataFrame, window: int = C.TRADING_DAYS, step: int = 21,
                           start: str = C.LONG_START, end: str = C.LONG_END) -> pd.DataFrame:
    """Same, but each window keeps every stock with complete data inside it (the universe varies)."""
    R = returns.loc[start:end]
    rows = []
    for e in range(window, len(R) + 1, step):
        W = R.iloc[e - window:e].dropna(axis=1, how="any")
        row = _window_stats(W.to_numpy(), window)
        row["end"] = R.index[e - 1]
        rows.append(row)
    return pd.DataFrame(rows).set_index("end")
