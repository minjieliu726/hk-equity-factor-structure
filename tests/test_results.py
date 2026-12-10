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


def test_published_metrics_match_report():
    m = json.loads((C.RESULTS / "metrics.json").read_text())
    check(m)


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
    check(json.loads((tmp_path / "metrics.json").read_text()))
