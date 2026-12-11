"""Run the full pipeline: clean the data, estimate the factor model, write results/.

Usage:  python scripts/run_all.py
Needs the two raw files in data/raw/ (see data/README.md).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from hkfactor import config as C  # noqa: E402
from hkfactor import data, factors as F, figures  # noqa: E402
from hkfactor import portfolio as PF, rolling as RL  # noqa: E402


def r(x, n=4):
    return round(float(x), n)


def main():
    checks = data.verify_checksums()
    for name, ok in checks.items():
        print(f"[checksum] {name}: {'OK' if ok else 'MISMATCH or missing'}")
    if not all(checks.values()):
        print("Raw files differ from the ones used in the report; results may not match.")

    p = data.build_panel()
    cons = p.constituents.set_index("ticker")
    sectors, names = cons["sector_en"], cons["name_en"]

    # ------------------------------------------------------------------ base estimation
    X = F.complete_window(p.returns, C.BASE_START, C.BASE_END)
    excluded = sorted(set(p.returns.columns) - set(X.columns))
    res = F.pca(X)
    utilities = [t for t in X.columns if sectors.get(t) == "Utilities"]
    res = F.orient(res, utilities)
    n_obs, n_series = X.shape
    bound = F.mp_upper_bound(n_series, n_obs)
    hsi = p.benchmark.reindex(X.index)

    weights = F.pc1_portfolio_weights(res, X)
    pc1_port = X @ weights
    pc1_ann, pc1_vol = F.annualised(pc1_port)
    hsi_ann, hsi_vol = F.annualised(hsi)
    r2 = X.apply(lambda c: c.corr(hsi) ** 2)
    corr = F.correlation_summary(X, sectors)

    # ------------------------------------------------------------------ robustness
    X_long = F.complete_window(p.returns, C.LONG_START, C.LONG_END)
    weekly_X, weekly_hsi = F.to_weekly(X), F.to_weekly(hsi)
    specs = {
        "Base: correlation matrix, daily, Sep 2021-Dec 2025": F.specification(X, p.benchmark),
        "Covariance matrix, daily, Sep 2021-Dec 2025": F.specification(X, p.benchmark, kind="covariance"),
        "Correlation matrix, weekly, Sep 2021-Dec 2025": F.specification(weekly_X, weekly_hsi),
        "Correlation matrix, daily, Jan 2016-Dec 2025": F.specification(X_long, p.benchmark),
    }
    robustness = pd.DataFrame(specs).T
    robustness.index.name = "specification"

    # ------------------------------------------------------------------ time variation (rolling windows)
    bench_long = p.benchmark.reindex(X_long.index)
    roll = RL.rolling_pca(X_long, bench_long, window=252, step=21)
    roll_short = RL.rolling_pca(X_long, bench_long, window=126, step=21)
    roll_all = RL.rolling_pca_all_stocks(p.returns, window=252, step=21)
    yearly = roll["pc1_share"].groupby(roll.index.year).mean()
    _, corr_lo, corr_hi = RL.block_bootstrap_corr(roll["pc1_share"], roll["benchmark_vol"], block=12)

    # ------------------------------------------------------------------ out-of-sample minimum-variance test
    gmv_rows, oos = [], {}
    for window, constraints in ((252, (False, True)), (126, (False,))):
        for long_only in constraints:
            for name, est in {**PF.ESTIMATORS, "Equal weight": None}.items():
                ret, w, pred = PF.backtest(X_long, est, window=window, step=21, long_only=long_only, forecast=True)
                oos[(window, long_only, name)] = ret
                fc = PF.forecast_accuracy(ret, pred)
                gmv_rows.append({"window_days": window, "weights": "long-only" if long_only else "unconstrained",
                                 "method": name, **PF.summarize(ret, w), **fc})
    gmv = pd.DataFrame(gmv_rows)
    diff_rows = []
    for window in (252, 126):
        base_ret = oos[(window, False, "Sample covariance")]
        for name in list(PF.ESTIMATORS)[1:] + ["Equal weight"]:
            d, lo, hi = PF.block_bootstrap_vol_difference(oos[(window, False, name)], base_ret)
            diff_rows.append({"window_days": window, "method": name, "vol_minus_sample": d, "ci_low": lo, "ci_high": hi})
    vol_diff = pd.DataFrame(diff_rows)
    oos_days = oos[(252, False, "Sample covariance")].index
    tracker_vol = float(p.benchmark.reindex(oos_days).std(ddof=1) * (C.TRADING_DAYS ** 0.5))

    def g(window, weights, method, col):
        row = gmv[(gmv.window_days == window) & (gmv.weights == weights) & (gmv.method == method)].iloc[0]
        return r(row[col])

    def dv(window, method):
        row = vol_diff[(vol_diff.window_days == window) & (vol_diff.method == method)].iloc[0]
        return [r(row["vol_minus_sample"]), r(row["ci_low"]), r(row["ci_high"])]

    metrics = {
        "data": {
            "constituents": int(len(p.constituents)),
            "trading_days_after_cleaning": int(len(p.calendar)),
            "first_day": str(p.calendar.min().date()),
            "last_day": str(p.calendar.max().date()),
            "exchange_closures_removed": [str(d.date()) for d in p.closures],
            "vendor_zero_volume_days_flagged": [str(d.date()) for d in p.vendor_zero_days],
            "pre_listing_rows_removed": int(p.quality["pre_listing_rows_removed"].sum()),
            "suspension_days_flagged": int(p.quality["suspension_days_flagged"].sum()),
            "hang_seng_bank_dividends_recovered": int(len(p.dividends_0011)),
            "hsbc_validation": {k: (r(v, 6) if isinstance(v, float) else v) for k, v in p.validation.items()},
        },
        "base_window": {
            "start": C.BASE_START, "end": C.BASE_END,
            "trading_days": n_obs, "stocks": n_series, "excluded": excluded,
            "covariance_parameters_sample": n_series * (n_series + 1) // 2,
            "covariance_parameters_five_factor": n_series * 5 + n_series + 5,
        },
        "pca": {
            "eigenvalue_pc1": r(res.eigenvalues.iloc[0], 3),
            "share_pc1_to_pc5": [r(x) for x in res.share.iloc[:5]],
            "noise_bound": r(bound),
            "eigenvalues_above_noise_bound": int((res.eigenvalues > bound).sum()),
            "components_for_50_80_90pct": [F.n_components(res.cumulative, q) for q in (0.5, 0.8, 0.9)],
            "pc1_loading_min": r(res.loadings["PC1"].min(), 3),
            "pc1_loading_max": r(res.loadings["PC1"].max(), 3),
            "corr_pc1_score_with_hsi": r(res.scores["PC1"].corr(hsi)),
            "average_r2_on_hsi": r(r2.mean()),
            "pc1_portfolio_annual_return": r(pc1_ann), "pc1_portfolio_annual_vol": r(pc1_vol),
            "hsi_annual_return": r(hsi_ann), "hsi_annual_vol": r(hsi_vol),
            "split_half_congruence_base": [r(x, 2) for x in F.split_half_congruence(X)],
            "split_half_congruence_2016_2025": [r(x, 2) for x in F.split_half_congruence(X_long)],
        },
        "correlations": {k: (r(v, 3) if not isinstance(v, dict) else {s: r(x, 3) for s, x in v.items()})
                         for k, v in corr.items()},
        "robustness": {k: {kk: (r(vv) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                       for k, v in specs.items()},
        "time_variation": {
            "universe": "63 stocks with complete data, 2016-2025", "window_days": 252, "step_days": 21,
            "windows": int(len(roll)), "first_window_end": str(roll.index[0].date()), "last_window_end": str(roll.index[-1].date()),
            "pc1_share_mean": r(roll["pc1_share"].mean()),
            "pc1_share_max": [str(roll["pc1_share"].idxmax().date()), r(roll["pc1_share"].max())],
            "pc1_share_min": [str(roll["pc1_share"].idxmin().date()), r(roll["pc1_share"].min())],
            "pc1_share_min_2021": [str(roll.loc["2021", "pc1_share"].idxmin().date()), r(roll.loc["2021", "pc1_share"].min())],
            "pc1_share_window_to_end_2022": [str(roll.loc["2022", "pc1_share"].index[-1].date()), r(roll.loc["2022", "pc1_share"].iloc[-1])],
            "pc1_share_yearly_mean": {int(k): r(v) for k, v in yearly.items()},
            "corr_pc1_share_with_hsi_vol": r(roll["pc1_share"].corr(roll["benchmark_vol"])),
            "corr_pc1_share_with_hsi_vol_95ci_block_bootstrap": [r(corr_lo), r(corr_hi)],
            "eigenvalues_above_bound_counts": {int(k): int(v) for k, v in roll["eigenvalues_above_noise_bound"].value_counts().sort_index().items()},
            "noise_bound_252d": r(roll["noise_bound"].iloc[0]),
            "six_month_windows": {"windows": int(len(roll_short)),
                                  "pc1_share_max": [str(roll_short["pc1_share"].idxmax().date()), r(roll_short["pc1_share"].max())],
                                  "corr_pc1_share_with_hsi_vol": r(roll_short["pc1_share"].corr(roll_short["benchmark_vol"]))},
            "all_stocks_windows": {"stocks_min": int(roll_all["stocks"].min()), "stocks_max": int(roll_all["stocks"].max()),
                                   "corr_with_fixed_universe": r(roll_all["pc1_share"].corr(roll["pc1_share"].reindex(roll_all.index)))},
        },
        "out_of_sample": {
            "universe": "63 stocks with complete data, 2016-2025", "rebalance_every_days": 21,
            "first_rebalance": str(oos_days[0].date()), "last_day": str(oos_days[-1].date()),
            "days": int(len(oos_days)), "rebalances": int(gmv.loc[gmv.window_days == 252, "rebalances"].iloc[0]),
            "annual_vol": {f"{w}d_{wt}": {m: g(w, wt, m, "annual_vol") for m in list(PF.ESTIMATORS) + ["Equal weight"]}
                           for w, wt in ((252, "unconstrained"), (252, "long-only"), (126, "unconstrained"))},
            "turnover": {f"{w}d_{wt}": {m: g(w, wt, m, "turnover") for m in PF.ESTIMATORS}
                         for w, wt in ((252, "unconstrained"), (252, "long-only"), (126, "unconstrained"))},
            "gross_exposure_252d_unconstrained": {m: g(252, "unconstrained", m, "gross_exposure") for m in PF.ESTIMATORS},
            "vol_minus_sample_with_95ci": {f"{w}d": {m: dv(w, m) for m in list(PF.ESTIMATORS)[1:] + ["Equal weight"]}
                                           for w in (252, 126)},
            "tracker_fund_vol_same_days": r(tracker_vol),
            "risk_forecast": {f"{w}d_{wt}": {m: {"predicted_vol": g(w, wt, m, "predicted_vol"),
                                                 "realised_vol": g(w, wt, m, "annual_vol"),
                                                 "bias_statistic": g(w, wt, m, "bias_statistic")}
                                             for m in list(PF.ESTIMATORS) + ["Equal weight"]}
                              for w, wt in ((252, "unconstrained"), (252, "long-only"), (126, "unconstrained"))},
        },
    }

    C.TABLES.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    pd.DataFrame({"eigenvalue": res.eigenvalues, "share": res.share, "cumulative": res.cumulative}).round(6) \
        .to_csv(C.TABLES / "eigenvalues.csv", index_label="component")
    load = res.loadings[["PC1", "PC2", "PC3", "PC4"]].round(4)
    load.insert(0, "name", names.reindex(load.index))
    load.insert(1, "sector", sectors.reindex(load.index))
    load.to_csv(C.TABLES / "loadings_pc1_pc4.csv", index_label="ticker")
    avg = F.sector_average_loadings(res, sectors)
    avg.insert(0, "stocks", sectors.reindex(X.columns).value_counts())
    avg.round(4).to_csv(C.TABLES / "sector_average_loadings.csv", index_label="sector")
    F.extreme_loadings(res, names).to_csv(C.TABLES / "extreme_loadings.csv", index=False)
    robustness.to_csv(C.TABLES / "robustness.csv")
    p.quality.to_csv(C.TABLES / "data_quality.csv", index=False)
    p.dividends_0011.round(4).rename("dividend_hkd").to_csv(C.TABLES / "dividends_0011_recovered.csv", index_label="ex_date")

    figures.correlation_heatmap(X, sectors, res.loadings["PC1"])
    figures.eigenvalue_plot(res.eigenvalues, res.cumulative, bound)
    figures.pc1_vs_hsi(pc1_port, hsi)
    figures.sector_loadings_plot(avg[["PC2", "PC3", "PC4"]])
    roll.round(6).to_csv(C.TABLES / "rolling_pca_1y.csv", index_label="window_end")
    roll_short.round(6).to_csv(C.TABLES / "rolling_pca_6m.csv", index_label="window_end")
    roll_all.round(6).to_csv(C.TABLES / "rolling_pca_1y_all_stocks.csv", index_label="window_end")
    gmv.round(6).to_csv(C.TABLES / "min_variance_out_of_sample.csv", index=False)
    vol_diff.round(6).to_csv(C.TABLES / "min_variance_vol_differences.csv", index=False)
    figures.rolling_pca_plot(roll, roll_short)
    figures.min_variance_plot(gmv)
    figures.rolling_pca_plot(roll, roll_short, note=True)
    figures.min_variance_plot(gmv, note=True)

    pc = metrics["pca"]
    print(f"Calendar: {len(p.calendar)} trading days; closures removed: {len(p.closures)}; "
          f"vendor zero-volume days: {len(p.vendor_zero_days)}")
    print(f"Hang Seng Bank dividends recovered: {len(p.dividends_0011)}; HSBC check: {p.validation}")
    print(f"Base window: {n_obs} days x {n_series} stocks (excluded: {excluded})")
    print(f"PC1 eigenvalue {pc['eigenvalue_pc1']}, share {pc['share_pc1_to_pc5'][0]:.1%}; "
          f"noise bound {pc['noise_bound']:.2f}; above bound: {pc['eigenvalues_above_noise_bound']}; "
          f"components for 50/80/90%: {pc['components_for_50_80_90pct']}")
    print(f"corr(PC1, HSI) {pc['corr_pc1_score_with_hsi']:.2f}; avg R2 on HSI {pc['average_r2_on_hsi']:.1%}")
    print(robustness.round(3).to_string())
    print(f"Results written to {C.RESULTS}")


if __name__ == "__main__":
    main()
