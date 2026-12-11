"""Figures for the README and the research note."""
from __future__ import annotations

import functools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import config as C  # noqa: E402

ACCENT = "#2a78d6"
ACCENT_DARK = "#184f95"
MUTED = "#c3c2b7"
INK = "#1d1d1b"
INK2 = "#55544f"
GRID = "#e8e7e1"
REF = "#8a8983"
BLUE_RAMP = ["#f7fafe", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]

_available = {f.name for f in font_manager.fontManager.ttflist}
# The style is applied inside each plotting function, on top of Matplotlib's defaults, so a figure comes out
# the same however this module is called (pipeline, tests or a notebook with its own settings).
STYLE = {
    "font.family": "Inter" if "Inter" in _available else "DejaVu Sans",
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.05, "figure.dpi": 100,
    "svg.hashsalt": "hkfactor",
}


def _styled(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with plt.rc_context():
            plt.rcdefaults()
            plt.rcParams.update(STYLE)
            return func(*args, **kwargs)
    return wrapper


NOTE_WIDTH = 487.3 / 72  # text width of the research note in inches (A4 with 54 pt side margins)


def _save(fig, name):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    path = C.FIGURES / f"{name}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def fit_width(fig, width: float = NOTE_WIDTH, tries: int = 5):
    """Resize the figure so that the saved (tight) file is `width` inches wide; text keeps its size."""
    pad = 2 * plt.rcParams["savefig.pad_inches"]
    for _ in range(tries):
        fig.canvas.draw()
        tight = fig.get_tightbbox(fig.canvas.get_renderer()).width + pad
        if abs(tight - width) < 0.005:
            break
        w, h = fig.get_size_inches()
        fig.set_size_inches(w + width - tight, h)
    return fig


def _save_note(fig, name):
    """Vector version for the research note: no figure title (the note sets it), as wide as the note's text."""
    fit_width(fig)
    out = C.FIGURES / "note"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.svg"
    with plt.rc_context({"svg.hashsalt": name}):
        fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)
    return path


@_styled
def correlation_heatmap(X: pd.DataFrame, sectors: pd.Series, pc1: pd.Series):
    order = []
    for s in C.SECTOR_ORDER:
        members = sectors[sectors == s].index.intersection(X.columns)
        order += list(pc1.loc[members].sort_values(ascending=False).index)
    corr = X[order].corr().values
    cmap = LinearSegmentedColormap.from_list("blues", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(corr, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    ax.grid(False)
    sec = sectors.reindex(order).tolist()
    ticks, labels, start = [], [], 0
    for i in range(1, len(sec) + 1):
        if i == len(sec) or sec[i] != sec[start]:
            ticks.append((start + i - 1) / 2)
            labels.append(C.SECTOR_SHORT[sec[start]])
            if i < len(sec):
                ax.axhline(i - 0.5, color="white", lw=0.8)
                ax.axvline(i - 0.5, color="white", lw=0.8)
            start = i
    ax.set_xticks(ticks, labels, rotation=90)
    ax.set_yticks(ticks, labels)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("Correlation of daily returns", color=INK2)
    ax.set_title("Correlations are highest within sectors", loc="left", color=INK)
    return _save(fig, "fig1_correlation_heatmap")


@_styled
def eigenvalue_plot(eigenvalues: pd.Series, cumulative: pd.Series, bound: float):
    k = np.arange(1, len(eigenvalues) + 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    colors = [ACCENT if v > bound else MUTED for v in eigenvalues.values]
    a.bar(k, eigenvalues.values, color=colors, width=0.8)
    a.set_yscale("log")
    a.axhline(bound, color=INK2, lw=0.8, ls="--")
    a.text(len(k), bound * 1.15, f"noise bound {bound:.2f}", ha="right", va="bottom", fontsize=7, color=INK2)
    a.set_xlabel("Component")
    a.set_ylabel("Eigenvalue (log scale)")
    a.set_title("A. Five eigenvalues exceed the noise bound", loc="left")
    b.plot(k, cumulative.values * 100, color=ACCENT, lw=1.4)
    for q in (0.5, 0.8, 0.9):
        n = int(np.searchsorted(cumulative.values, q) + 1)
        b.scatter([n], [cumulative.values[n - 1] * 100], color=ACCENT_DARK, s=14, zorder=3)
        b.annotate(f"{int(q * 100)}%: {n}", (n, cumulative.values[n - 1] * 100),
                   xytext=(6, -10), textcoords="offset points", fontsize=7, color=INK2)
    b.set_xlabel("Number of components")
    b.set_ylabel("Cumulative share of variance (%)")
    b.set_ylim(0, 102)
    b.set_title("B. 49 of 84 components keep 90%", loc="left")
    fig.tight_layout()
    return _save(fig, "fig2_eigenvalues")


@_styled
def pc1_vs_hsi(pc1_returns: pd.Series, hsi_returns: pd.Series):
    growth = pd.DataFrame({"PC1 portfolio": (1 + pc1_returns).cumprod() * 100,
                           "HSI (Tracker Fund 2800.HK)": (1 + hsi_returns).cumprod() * 100})
    start = growth.index[0] - pd.Timedelta(days=1)
    growth.loc[start] = 100.0
    growth = growth.sort_index()
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.plot(growth.index, growth.iloc[:, 0], color=ACCENT, lw=1.3, label=growth.columns[0])
    ax.plot(growth.index, growth.iloc[:, 1], color=INK2, lw=1.0, label=growth.columns[1])
    ax.axhline(100, color=REF, lw=0.6)
    ax.set_ylabel("Growth of 100, total return")
    ax.legend(loc="upper left")
    corr = pc1_returns.corr(hsi_returns)
    ax.set_title(f"The PC1 portfolio tracks the HSI (daily correlation {corr:.2f})", loc="left")
    return _save(fig, "fig3_pc1_vs_hsi")


@_styled
def sector_loadings_plot(avg: pd.DataFrame):
    avg = avg.sort_values("PC2", ascending=True)
    labels = [C.SECTOR_SHORT.get(s, s) for s in avg.index]
    titles = {"PC2": "PC2\ngrowth (−) vs defensive (+)",
              "PC3": "PC3\ncommodity SOEs (−) vs Hong Kong (+)",
              "PC4": "PC4\nChina property (−) vs utilities (+)"}
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.4), sharey=True)
    y = np.arange(len(avg))
    for ax, pc in zip(axes, ["PC2", "PC3", "PC4"]):
        v = avg[pc].values
        order = np.argsort(v)
        hi = set(order[:2]) | set(order[-2:])
        ax.barh(y, v, color=[ACCENT if i in hi else MUTED for i in range(len(v))], height=0.7)
        for i in hi:
            ax.text(v[i] + (0.01 if v[i] >= 0 else -0.01), i, f"{v[i]:.2f}", va="center",
                    ha="left" if v[i] >= 0 else "right", fontsize=6.5, color=INK)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-0.36, 0.36)
        ax.set_title(titles[pc], loc="left", fontsize=7.5)
    axes[0].set_yticks(y, labels)
    fig.suptitle("Beyond the market: average loadings by sector", x=0.02, ha="left", fontsize=9)
    fig.tight_layout()
    return _save(fig, "fig4_sector_loadings")


@_styled
def rolling_pca_plot(roll: pd.DataFrame, roll_short: pd.DataFrame, note: bool = False):
    """Market-factor share of variance and index volatility on trailing windows.

    note=True draws the research-note version: panel titles instead of a figure title, vector output.
    """
    fig, (a, b) = plt.subplots(2, 1, figsize=(NOTE_WIDTH, 3.8) if note else (7.2, 3.9), sharex=True,
                               gridspec_kw={"height_ratios": [1.6, 1], "hspace": 0.32 if note else 0.12})
    a.plot(roll_short.index, roll_short["pc1_share"] * 100, color=MUTED, lw=0.9, label="Six-month windows")
    a.plot(roll.index, roll["pc1_share"] * 100, color=ACCENT, lw=1.5, label="One-year windows")
    hi = roll["pc1_share"].idxmax()
    a.scatter([hi], [roll.loc[hi, "pc1_share"] * 100], color=ACCENT_DARK, s=14, zorder=3)
    a.annotate(f"{roll.loc[hi, 'pc1_share']:.1%} (window to {hi:%b %Y})", (hi, roll.loc[hi, "pc1_share"] * 100),
               xytext=(16, 5), textcoords="offset points", fontsize=8, color=INK)
    lo21 = roll.loc["2021", "pc1_share"].idxmin()
    a.scatter([lo21], [roll.loc[lo21, "pc1_share"] * 100], color=ACCENT_DARK, s=14, zorder=3)
    a.annotate(f"{roll.loc[lo21, 'pc1_share']:.1%} (window to {lo21:%b %Y})", (lo21, roll.loc[lo21, "pc1_share"] * 100),
               xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color=INK)
    a.set_ylim(10, 70)
    a.legend(loc="upper left", ncol=2)
    b.plot(roll.index, roll["benchmark_vol"] * 100, color=INK2, lw=1.2)
    b.set_ylim(0, 40)
    corr = roll["pc1_share"].corr(roll["benchmark_vol"])
    b.text(0.01, 0.08, f"Correlation with the PC1 share across windows: {corr:.2f}", transform=b.transAxes,
           fontsize=8, color=INK2)
    if note:
        a.set_title("A. Share of variance explained by the first component", loc="left")
        a.set_ylabel("Share of variance (%)")
        b.set_title("B. Annualised volatility of the Tracker Fund (2800.HK), same one-year windows", loc="left")
        b.set_ylabel("Volatility (%)")
        return _save_note(fig, "fig5_rolling_pca")
    a.set_ylabel("PC1 share of\nvariance (%)")
    a.set_title("The market factor's share of variance peaked in 2020, fell in 2021 and rose again from 2022", loc="left")
    b.set_ylabel("HSI volatility,\none-year window (%)")
    return _save(fig, "fig5_rolling_pca")


@_styled
def min_variance_plot(table: pd.DataFrame, note: bool = False):
    """Out-of-sample volatility of minimum-variance portfolios by covariance estimator.

    note=True draws the research-note version: no figure title, vector output.
    """
    methods = ["Sample covariance", "PCA, 1 factor", "PCA, 3 factors", "PCA, 5 factors",
               "PCA, factors above noise bound", "Ledoit-Wolf shrinkage"]
    labels = ["Sample covariance", "PCA, 1 factor", "PCA, 3 factors", "PCA, 5 factors",
              "PCA, factors above noise bound", "Ledoit–Wolf shrinkage"]
    fig, axes = plt.subplots(1, 2, figsize=(NOTE_WIDTH, 2.6) if note else (7.2, 2.7), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    y = np.arange(len(methods))[::-1]
    panels = [(252, "A. One-year estimation window"), (126, "B. Six-month estimation window")]
    for ax, (win, title) in zip(axes, panels):
        t = table[table["window_days"] == win].set_index(["weights", "method"])
        base = t.loc[("unconstrained", "Sample covariance"), "annual_vol"] * 100
        ax.axvline(base, color=REF, lw=0.7, ls="--")
        for yi, m in zip(y, methods):
            v = t.loc[("unconstrained", m), "annual_vol"] * 100
            ax.scatter([v], [yi], color=ACCENT if m != "Sample covariance" else INK2, s=26, zorder=3)
            if ("long-only", m) in t.index:
                v2 = t.loc[("long-only", m), "annual_vol"] * 100
                ax.scatter([v2], [yi], facecolor="white", edgecolor=ACCENT if m != "Sample covariance" else INK2,
                           s=26, lw=1.1, zorder=3)
        ax.set_xlim(11.5, 15.5)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, labels)
    axes[0].scatter([], [], color=ACCENT, s=26, label="Unconstrained")
    axes[0].scatter([], [], facecolor="white", edgecolor=ACCENT, s=26, lw=1.1, label="Long-only")
    axes[0].legend(loc="lower right", handlelength=1.0, handletextpad=0.4)
    fig.supxlabel("Out-of-sample annualised volatility (%)", fontsize=8, y=-0.02)
    if note:
        return _save_note(fig, "fig6_min_variance")
    fig.subplots_adjust(top=0.80)
    fig.suptitle("Factor models and shrinkage keep risk low when the estimation window is short",
                 x=0.02, ha="left", fontsize=9, y=0.99)
    return _save(fig, "fig6_min_variance")
