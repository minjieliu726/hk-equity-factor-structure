"""The published results must match the numbers in the research note.

The first test reads results/metrics.json and always runs (it is what CI checks).
The second rebuilds everything from the raw files and is skipped when they are absent.
"""
import json

import pytest

from hkfactor import config as C

EXPECTED = {
    "trading_days_after_cleaning": 2904,
    "closures": 3,
    "vendor_days": 12,
    "dividends_0011": 44,
    "hsbc_dividends": 39,
    "window_days": 1064,
    "stocks": 84,
    "pc1_eigenvalue": 33.2,
    "pc1_share": 0.395,
    "above_bound": 5,
    "components": [4, 31, 49],
    "corr_hsi": 0.97,
    "avg_r2": 0.37,
    "pc1_port": (0.066, 0.232),
    "hsi": (0.034, 0.256),
}


def check(m):
    d, b, p = m["data"], m["base_window"], m["pca"]
    assert d["trading_days_after_cleaning"] == EXPECTED["trading_days_after_cleaning"]
    assert len(d["exchange_closures_removed"]) == EXPECTED["closures"]
    assert len(d["vendor_zero_volume_days_flagged"]) == EXPECTED["vendor_days"]
    assert d["hang_seng_bank_dividends_recovered"] == EXPECTED["dividends_0011"]
    assert d["hsbc_validation"]["dividends_recovered"] == EXPECTED["hsbc_dividends"]
    assert d["hsbc_validation"]["ex_dates_matched"] == EXPECTED["hsbc_dividends"]
    assert round(d["hsbc_validation"]["daily_return_correlation"], 4) == 0.9999
    assert b["trading_days"] == EXPECTED["window_days"] and b["stocks"] == EXPECTED["stocks"]
    assert b["covariance_parameters_sample"] == 3570 and b["covariance_parameters_five_factor"] == 509
    assert round(p["eigenvalue_pc1"], 1) == EXPECTED["pc1_eigenvalue"]
    assert round(p["share_pc1_to_pc5"][0], 3) == EXPECTED["pc1_share"]
    assert p["eigenvalues_above_noise_bound"] == EXPECTED["above_bound"]
    assert p["components_for_50_80_90pct"] == EXPECTED["components"]
    assert round(p["corr_pc1_score_with_hsi"], 2) == EXPECTED["corr_hsi"]
    assert round(p["average_r2_on_hsi"], 2) == EXPECTED["avg_r2"]
    assert (round(p["pc1_portfolio_annual_return"], 3), round(p["pc1_portfolio_annual_vol"], 3)) == EXPECTED["pc1_port"]
    assert (round(p["hsi_annual_return"], 3), round(p["hsi_annual_vol"], 3)) == EXPECTED["hsi"]
    assert p["split_half_congruence_base"] == [0.99, 0.85, 0.8, 0.53]
    rob = m["robustness"]
    rows = [(v["observations"], v["stocks"], round(v["pc1_share"], 3), v["components_for_90pct"],
             v["eigenvalues_above_noise_bound"], round(v["corr_pc1_with_hsi"], 2)) for v in rob.values()]
    assert rows == [(1064, 84, 0.395, 49, 5, 0.97), (1064, 84, 0.437, 41, None, 0.96),
                    (227, 84, 0.371, 40, 4, 0.97), (2459, 63, 0.36, 41, 5, 0.93)]


def check_extensions(m):
    t, o = m["time_variation"], m["out_of_sample"]
    assert t["windows"] == 106 and t["noise_bound_252d"] == 2.25
    assert t["pc1_share_max"] == ["2020-06-10", 0.5047]
    assert t["pc1_share_min_2021"] == ["2021-11-19", 0.2111]
    assert t["pc1_share_window_to_end_2022"] == ["2022-12-28", 0.404]
    assert round(t["corr_pc1_share_with_hsi_vol"], 2) == 0.62
    assert {k: round(v, 3) for k, v in t["pc1_share_yearly_mean"].items()} == {
        "2017": 0.282, "2018": 0.298, "2019": 0.386, "2020": 0.455, "2021": 0.276,
        "2022": 0.317, "2023": 0.409, "2024": 0.436, "2025": 0.425}
    assert t["all_stocks_windows"]["corr_with_fixed_universe"] == 0.9908
    assert (o["days"], o["rebalances"], o["first_rebalance"]) == (2207, 106, "2017-01-12")
    v1, v6 = o["annual_vol"]["252d_unconstrained"], o["annual_vol"]["126d_unconstrained"]
    assert (v1["Sample covariance"], v1["PCA, factors above noise bound"], v1["PCA, 5 factors"],
            v1["Ledoit-Wolf shrinkage"], v1["Equal weight"]) == (0.1283, 0.1271, 0.125, 0.1215, 0.2061)
    assert (v6["Sample covariance"], v6["PCA, factors above noise bound"], v6["PCA, 5 factors"],
            v6["Ledoit-Wolf shrinkage"]) == (0.1477, 0.1262, 0.1228, 0.124)
    tu1, tu6 = o["turnover"]["252d_unconstrained"], o["turnover"]["126d_unconstrained"]
    assert (round(tu1["Sample covariance"], 2), round(tu1["PCA, factors above noise bound"], 2)) == (1.02, 0.51)
    assert (round(tu6["Sample covariance"], 2), round(tu6["PCA, factors above noise bound"], 2)) == (2.54, 0.77)
    d1, d6 = o["vol_minus_sample_with_95ci"]["252d"], o["vol_minus_sample_with_95ci"]["126d"]
    assert d1["PCA, factors above noise bound"] == [-0.0013, -0.0048, 0.0022]
    assert d1["Ledoit-Wolf shrinkage"] == [-0.0068, -0.0092, -0.0045]
    assert d6["PCA, factors above noise bound"] == [-0.0215, -0.027, -0.0157]
    assert o["tracker_fund_vol_same_days"] == 0.222
    assert t["corr_pc1_share_with_hsi_vol_95ci_block_bootstrap"] == [0.2767, 0.8711]
    f1, f6 = o["risk_forecast"]["252d_unconstrained"], o["risk_forecast"]["126d_unconstrained"]
    assert (f1["Sample covariance"]["predicted_vol"], f1["Sample covariance"]["bias_statistic"]) == (0.082, 1.6432)
    assert (f1["Ledoit-Wolf shrinkage"]["bias_statistic"], f1["Equal weight"]["bias_statistic"]) == (1.4023, 1.0712)
    assert (f6["Sample covariance"]["predicted_vol"], f6["Sample covariance"]["bias_statistic"]) == (0.062, 2.4324)
    assert (f6["PCA, factors above noise bound"]["bias_statistic"], f6["Ledoit-Wolf shrinkage"]["bias_statistic"]) == (1.7735, 1.5531)


def test_published_metrics_match_report():
    m = json.loads((C.RESULTS / "metrics.json").read_text())
    check(m)
    check_extensions(m)


@pytest.mark.skipif(not (C.YAHOO_FILE.exists() and C.EASTMONEY_FILE.exists()),
                    reason="raw vendor files not present (see data/README.md)")
def test_full_rebuild_matches(tmp_path, monkeypatch):
    import importlib.util
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    monkeypatch.setattr(C, "TABLES", tmp_path / "tables")
    monkeypatch.setattr(C, "FIGURES", tmp_path / "figures")
    spec = importlib.util.spec_from_file_location("run_all", C.ROOT / "scripts" / "run_all.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()
    rebuilt = json.loads((tmp_path / "metrics.json").read_text())
    check(rebuilt)
    check_extensions(rebuilt)
