"""Build the research note (PDF): a one-page project overview followed by the note.

    python report/build_note.py --fonts DIR [--out PATH]

Second edition (December 2026). The text, tables and figures 1-4 of sections 1-5 are those of the first
edition (kept on the branch v1.0-original); figures 1-4 are its vector figures, cut from that PDF into
report/figures/ by extract_v1_figures.py. Sections 6 and 7, Table 5 and figures 5 and 6 are new: their numbers
are read from results/ (run scripts/run_all.py first), and claims() stops the build if a sentence of the
text no longer matches them. tests/test_results.py checks the first edition's numbers against
results/metrics.json.

Needs Playwright with Chrome or Chromium, and pypdf. --fonts points to the fontsource packages of
Source Serif 4 and Inter (searched recursively for their .woff2 files); without it, system fonts are used.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
from pathlib import Path
from string import Template

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TAB = RES / "tables"
V1_FIGS = ROOT / "report" / "figures"
NOTE_FIGS = RES / "figures" / "note"
OUT = ROOT / "report" / "LIU_Minjie_Research_Note_HK_Equity_Factor_Structure.pdf"
REPO = "github.com/minjieliu726/hk-equity-factor-structure"
FUND_REPORT = "https://group2.ccb.com/chn/attachDir/2025/09/2025092216270820344.pdf"
BLUE = "#1f4e8c"
FACTOR_MODELS = ["PCA, 3 factors", "PCA, 5 factors", "PCA, factors above noise bound"]
ESTIMATORS = ["Sample covariance", "PCA, 1 factor", *FACTOR_MODELS, "Ledoit-Wolf shrinkage", "Equal weight"]


# ----------------------------------------------------------------------------- numbers

def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}%"


def pts(x: float, nd: int = 2, sign: bool = True) -> str:
    return (f"{100 * x:+.{nd}f}" if sign else f"{100 * x:.{nd}f}").replace("-", "−")


def span(lo: float, hi: float, fmt=pct, sep: str = " to ") -> str:
    a, b = fmt(lo), fmt(hi)
    return a if a == b else f"{a}{sep}{b}"


def prange(lo: float, hi: float) -> str:
    """12.3–12.6%"""
    return span(lo, hi, sep="–").replace("%–", "–")


class Results:
    """The numbers the new sections quote, read from results/."""

    def __init__(self) -> None:
        self.M = json.loads((RES / "metrics.json").read_text())
        self.tv, self.oo = self.M["time_variation"], self.M["out_of_sample"]
        self.gmv = pd.read_csv(TAB / "min_variance_out_of_sample.csv")
        self.dif = pd.read_csv(TAB / "min_variance_vol_differences.csv")

    def row(self, window: int, weights: str, method: str) -> pd.Series:
        g = self.gmv
        return g[(g.window_days == window) & (g.weights == weights) & (g.method == method)].iloc[0]

    def vol(self, window: int, method: str, weights: str = "unconstrained") -> float:
        return float(self.row(window, weights, method).annual_vol)

    def bias(self, window: int, method: str) -> float:
        return float(self.row(window, "unconstrained", method).bias_statistic)

    def forecast(self, window: int, method: str) -> float:
        return float(self.row(window, "unconstrained", method).predicted_vol)

    def diff(self, window: int, method: str) -> pd.Series:
        d = self.dif
        return d[(d.window_days == window) & (d.method == method)].iloc[0]


def claims(R: Results) -> dict:
    """Values used in the text, with the checks that keep each sentence true."""
    tv, oo = R.tv, R.oo
    c = {}
    c["fm1"] = [R.vol(252, m) for m in FACTOR_MODELS]
    c["fm6"] = [R.vol(126, m) for m in FACTOR_MODELS]
    c["fm6_lw"] = c["fm6"] + [R.vol(126, "Ledoit-Wolf shrinkage")]
    c["d6"] = [float(R.diff(126, m).vol_minus_sample) for m in FACTOR_MODELS + ["Ledoit-Wolf shrinkage"]]
    c["turn1"] = [float(R.row(252, "unconstrained", m).turnover) for m in FACTOR_MODELS]
    c["turn_ratio"] = [t / float(R.row(252, "unconstrained", "Sample covariance").turnover) for t in c["turn1"]]
    c["longs"] = [R.vol(252, m, "long-only") for m in ESTIMATORS[:-1]]
    c["gross"] = oo["gross_exposure_252d_unconstrained"]
    c["counts"] = {int(k): v for k, v in tv["eigenvalues_above_bound_counts"].items()}
    c["two_to_four"] = sum(v for k, v in c["counts"].items() if 2 <= k <= 4)
    s1, s6 = R.vol(252, "Sample covariance"), R.vol(126, "Sample covariance")
    c["s1"], c["s6"] = s1, s6
    lw1 = R.vol(252, "Ledoit-Wolf shrinkage")
    one = R.diff(252, "PCA, 1 factor")
    checks = {
        "factor models (3+) match the sample covariance with one year: every 95% interval contains zero":
            all(R.diff(252, m).ci_low < 0 < R.diff(252, m).ci_high for m in FACTOR_MODELS),
        "about half the turnover": all(0.4 < r < 0.65 for r in c["turn_ratio"]),
        "one factor raises volatility, interval above zero": one.ci_low > 0,
        "shrinkage gives the lowest one-year volatility": lw1 == min(R.vol(252, m) for m in ESTIMATORS),
        "six months: factor models and shrinkage lower, intervals below zero":
            all(R.diff(126, m).ci_high < 0 for m in FACTOR_MODELS + ["Ledoit-Wolf shrinkage"]),
        "six months: the sample covariance has more turnover than with one year":
            R.row(126, "unconstrained", "Sample covariance").turnover > R.row(252, "unconstrained", "Sample covariance").turnover,
        "long-only estimators differ by less than half a point": max(c["longs"]) - min(c["longs"]) < 0.005,
        "2022 window above the 2021 low and below the 2020 peak":
            tv["pc1_share_min_2021"][1] < tv["pc1_share_window_to_end_2022"][1] < tv["pc1_share_max"][1],
        "peak in the window to June 2020": tv["pc1_share_max"][0].startswith("2020-06"),
        "2021 low in November 2021": tv["pc1_share_min_2021"][0].startswith("2021-11"),
        "overall low in January 2018": tv["pc1_share_min"][0].startswith("2018-01"),
        "equal weight and Tracker Fund riskier than every estimator":
            min(R.vol(252, "Equal weight"), oo["tracker_fund_vol_same_days"]) > max(R.vol(252, m) for m in ESTIMATORS[:-1]),
        "correlation interval excludes zero": tv["corr_pc1_share_with_hsi_vol_95ci_block_bootstrap"][0] > 0,
        "every estimator understates its own portfolio's risk":
            all(R.bias(w, m) > 1 for w in (252, 126) for m in ESTIMATORS[:-1]),
        "the equal-weight forecast is close to unbiased": all(R.bias(w, "Equal weight") < 1.1 for w in (252, 126)),
        "shrinkage is least biased in both windows":
            all(R.bias(w, "Ledoit-Wolf shrinkage") == min(R.bias(w, m) for m in ESTIMATORS[:-1]) for w in (252, 126)),
        "with six months the sample covariance is the most biased":
            R.bias(126, "Sample covariance") == max(R.bias(126, m) for m in ESTIMATORS[:-1]),
        "with a year the one-factor model is more biased than the sample covariance":
            R.bias(252, "PCA, 1 factor") > R.bias(252, "Sample covariance"),
        "factor models (3+) less biased than the sample covariance in both windows":
            all(R.bias(w, m) < R.bias(w, "Sample covariance") for w in (252, 126) for m in FACTOR_MODELS),
        "least biased estimator: realised about 1.4 times the forecast":
            1.35 <= min(R.bias(w, "Ledoit-Wolf shrinkage") for w in (252, 126)) < 1.45,
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise SystemExit("The text no longer matches results/: " + "; ".join(failed))
    return c


# ----------------------------------------------------------------------------- page parts

def font_faces(fonts: Path | None) -> str:
    if not fonts:
        return ""
    found = {f.name: f for f in fonts.rglob("*.woff2")}
    faces = []
    for family, stem, styles in (("Source Serif 4", "source-serif-4", [(400, "normal"), (400, "italic"), (600, "normal"), (600, "italic")]),
                                 ("Inter", "inter", [(400, "normal"), (500, "normal"), (600, "normal"), (700, "normal")])):
        for weight, style in styles:
            f = found.get(f"{stem}-latin-{weight}-{style}.woff2")
            if f:
                faces.append(f"@font-face {{ font-family: '{family}'; font-weight: {weight}; font-style: {style}; "
                             f"src: url('{f.as_uri()}') format('woff2'); }}")
    return "\n".join(faces)


CSS = f"""
@page {{ size: A4; margin: 57pt 54pt 57pt 54pt; }}
* {{ box-sizing: border-box; }}
html {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
body {{ margin: 0; font-family: 'Source Serif 4', Georgia, serif; font-size: 9.8pt; line-height: 1.52; color: #1d1d1b;
       font-kerning: normal; }}
.sans, h2, h3, .kicker, .byline, .abstract .lab, .tile .lab, .samp, .ftitle, .cap, .tcap, table, .tnote, .eq .n
  {{ font-family: Inter, Arial, sans-serif; }}
a {{ color: {BLUE}; text-decoration: none; }}
math {{ font-family: 'Latin Modern Math', 'STIX Two Math', serif; }}
.toprule {{ height: 3pt; background: {BLUE}; }}
.kicker {{ font-size: 7.4pt; font-weight: 600; letter-spacing: .16em; color: {BLUE}; text-transform: uppercase;
          margin-top: 12pt; line-height: 1.25; }}
h1 {{ font-weight: 600; font-size: 24pt; line-height: 27pt; margin: 9pt 0 0 0; letter-spacing: -0.003em; }}
.sub {{ font-style: italic; font-size: 12pt; line-height: 1.35; color: #55544f; margin-top: 7pt; }}
.byline {{ font-size: 8.4pt; color: #55544f; margin-top: 8pt; line-height: 1.4; }}
.byline b {{ color: #1d1d1b; font-weight: 600; }}
.abstract {{ background: #f6f5f0; border-left: 2.2pt solid {BLUE}; padding: 9pt 12pt 10pt 12pt; margin-top: 13pt;
            font-size: 9pt; line-height: 1.5; text-align: justify; hyphens: auto; }}
.abstract .lab {{ display: block; font-size: 7pt; font-weight: 600; letter-spacing: .16em; color: {BLUE};
                 margin-bottom: 4pt; line-height: 1.5; }}
.tiles {{ display: flex; gap: 10.5pt; margin-top: 12pt; }}
.tile {{ flex: 1; border-top: 0.8pt solid {BLUE}; padding-top: 8pt; }}
.tile .num {{ font-weight: 600; font-size: 21pt; line-height: 1.1; color: {BLUE}; white-space: nowrap; }}
.tile .num small {{ font-size: 11pt; font-weight: 400; color: #55544f; }}
.tile .lab {{ font-size: 7.1pt; line-height: 1.37; color: #55544f; margin-top: 4pt; }}
.samp {{ font-size: 7pt; line-height: 1.45; color: #8a8983; margin-top: 10pt; }}
h2 {{ font-size: 11pt; font-weight: 600; line-height: 1.3; border-top: 0.8pt solid #dcdbd3; padding-top: 9.5pt;
     margin: 21pt 0 7pt 0; break-after: avoid; }}
h2 .no {{ color: {BLUE}; margin-right: 8pt; }}
h2.back {{ font-size: 9pt; margin-top: 18pt; }}
h3 {{ font-size: 9.2pt; font-weight: 600; line-height: 1.3; margin: 13pt 0 6pt 0; break-after: avoid; }}
p {{ margin: 0 0 6pt 0; text-align: justify; hyphens: auto; }}
i.v {{ font-style: italic; }}
.fig {{ margin: 15pt 0 10pt 0; break-inside: avoid; }}
.ftitle {{ font-size: 8.4pt; font-weight: 600; line-height: 1.3; padding-bottom: 4.5pt;
          border-bottom: 0.8pt solid #dcdbd3; margin-bottom: 5pt; }}
.ftitle b, .tcap b {{ font-weight: 700; color: {BLUE}; margin-right: 5pt; }}
.fig img {{ display: block; }}
.cap {{ font-size: 6.9pt; line-height: 1.52; color: #8a8983; margin-top: 5pt; }}
.tcap {{ font-size: 8.4pt; font-weight: 600; line-height: 1.3; margin: 15pt 0 7pt 0; break-after: avoid; }}
table {{ width: 100%; border-collapse: collapse; table-layout: fixed; font-size: 7.5pt; line-height: 1.4;
        break-inside: avoid; }}
th {{ font-weight: 600; text-align: left; vertical-align: bottom; padding: 5pt 6pt;
     border-top: 0.75pt solid #1d1d1b; border-bottom: 0.75pt solid #1d1d1b; }}
thead tr.group th {{ border-bottom: 0.6pt solid #1d1d1b; text-align: center; padding-bottom: 3pt; }}
thead tr.group th.blank {{ border-bottom: none; }}
thead tr.group + tr th {{ border-top: none; }}
td {{ padding: 5pt 6pt; vertical-align: top; border-bottom: 0.75pt solid #dcdbd3; }}
td:first-child {{ font-weight: 500; }}
tbody tr:last-child td {{ border-bottom-color: #1d1d1b; }}
th.r, td.r {{ text-align: right; }}
tr.new td {{ background: #eef3f9; }}
td .ci {{ color: #8a8983; font-size: 6.9pt; }}
.tnote {{ font-size: 6.9pt; line-height: 1.5; color: #8a8983; margin: 5pt 0 10pt 0; }}
.eq {{ position: relative; margin: 8pt 0 9pt 0; break-inside: avoid; }}
.keep {{ break-inside: avoid; }}  /* an equation stays on the page of the sentence that introduces it */
.eq math {{ font-size: 10.6pt; }}  /* display stays 'block math': a plain 'block' breaks MathML layout */
.eq .n {{ position: absolute; right: 0; top: 50%; transform: translateY(-50%); font-size: 8pt; color: #8a8983; }}
ul.dl {{ list-style: none; margin: 0 0 6pt 0; padding-left: 13pt; }}
ul.dl li {{ margin: 0 0 5pt 0; text-align: justify; hyphens: auto; }}
ul.dl li b {{ font-weight: 600; }}
.avail {{ font-size: 8.6pt; line-height: 1.57; text-align: justify; }}
.refs p {{ font-size: 7.9pt; line-height: 1.42; padding-left: 14pt; text-indent: -14pt; margin: 0 0 3pt 0;
          text-align: left; hyphens: none; }}
.mono {{ font-family: Inter, Arial, sans-serif; font-size: 8pt; }}
"""


def mi(x: str) -> str:
    """An inline symbol set in the math font, as in the equations."""
    return f"<math>{x}</math>"


def eq(mathml: str, number: int) -> str:
    return f'<div class="eq"><math display="block">{mathml}</math><span class="n">({number})</span></div>'


EQ1 = eq("<msub><mi>z</mi><mrow><mi>t</mi><mi>i</mi></mrow></msub><mo>=</mo><mfrac><mrow><msub><mi>r</mi><mrow><mi>t</mi><mi>i</mi></mrow></msub><mo>−</mo><msub><mover><mi>r</mi><mo>‾</mo></mover><mi>i</mi></msub></mrow><msub><mi>s</mi><mi>i</mi></msub></mfrac><mo>,</mo><mspace width='2em'/><mi>R</mi><mo>=</mo><mfrac><mn>1</mn><mrow><mi>T</mi><mo>−</mo><mn>1</mn></mrow></mfrac><msup><mi>Z</mi><mo>⊤</mo></msup><mi>Z</mi>", 1)
EQ2 = eq("<mi>R</mi><mo>=</mo><mi>V</mi><mi mathvariant='normal'>Λ</mi><msup><mi>V</mi><mo>⊤</mo></msup><mo>,</mo><mspace width='2em'/><msub><mtext>share</mtext><mi>k</mi></msub><mo>=</mo><mfrac><msub><mi>λ</mi><mi>k</mi></msub><mrow><msubsup><mo>∑</mo><mrow><mi>j</mi><mo>=</mo><mn>1</mn></mrow><mi>N</mi></msubsup><msub><mi>λ</mi><mi>j</mi></msub></mrow></mfrac><mo>=</mo><mfrac><msub><mi>λ</mi><mi>k</mi></msub><mi>N</mi></mfrac>", 2)
EQ3 = eq("<msub><mi>λ</mi><mo>+</mo></msub><mo>=</mo><msup><mrow><mo>(</mo><mn>1</mn><mo>+</mo><msqrt><mi>N</mi><mo>/</mo><mi>T</mi></msqrt><mo>)</mo></mrow><mn>2</mn></msup><mo>=</mo><msup><mrow><mo>(</mo><mn>1</mn><mo>+</mo><msqrt><mn>84</mn><mo>/</mo><mn>1064</mn></msqrt><mo>)</mo></mrow><mn>2</mn></msup><mo>=</mo><mn>1.64</mn>", 3)
EQ4 = eq("<msub><mi>w</mi><mi>i</mi></msub><mo>=</mo><mfrac><mrow><msub><mi>v</mi><mrow><mi>i</mi><mn>1</mn></mrow></msub><mo>/</mo><msub><mi>s</mi><mi>i</mi></msub></mrow><mrow><msubsup><mo>∑</mo><mrow><mi>j</mi><mo>=</mo><mn>1</mn></mrow><mi>N</mi></msubsup><msub><mi>v</mi><mrow><mi>j</mi><mn>1</mn></mrow></msub><mo>/</mo><msub><mi>s</mi><mi>j</mi></msub></mrow></mfrac>", 4)
EQ5 = eq("<mi>ϕ</mi><mo stretchy='false'>(</mo><mi>a</mi><mo>,</mo><mi>b</mi><mo stretchy='false'>)</mo><mo>=</mo><mfrac><mrow><msub><mo>∑</mo><mi>i</mi></msub><msub><mi>a</mi><mi>i</mi></msub><msub><mi>b</mi><mi>i</mi></msub></mrow><msqrt><msub><mo>∑</mo><mi>i</mi></msub><msubsup><mi>a</mi><mi>i</mi><mn>2</mn></msubsup><msub><mo>∑</mo><mi>i</mi></msub><msubsup><mi>b</mi><mi>i</mi><mn>2</mn></msubsup></msqrt></mfrac>", 5)
EQ6 = eq("<msub><mover><mi mathvariant='normal'>Σ</mi><mo>^</mo></mover><mi>k</mi></msub><mo>=</mo><mi>D</mi><mo stretchy='false'>(</mo><msub><mi>L</mi><mi>k</mi></msub><msubsup><mi>L</mi><mi>k</mi><mo>⊤</mo></msubsup><mo>+</mo><msub><mi mathvariant='normal'>Ψ</mi><mi>k</mi></msub><mo stretchy='false'>)</mo><mi>D</mi><mo>,</mo><mspace width='1.5em'/><msub><mi>L</mi><mi>k</mi></msub><mo>=</mo><msub><mi>V</mi><mi>k</mi></msub><msubsup><mi mathvariant='normal'>Λ</mi><mi>k</mi><mrow><mn>1</mn><mo>/</mo><mn>2</mn></mrow></msubsup><mo>,</mo><mspace width='1.5em'/><msub><mi mathvariant='normal'>Ψ</mi><mi>k</mi></msub><mo>=</mo><mi>I</mi><mo>−</mo><mtext>diag</mtext><mo stretchy='false'>(</mo><msub><mi>L</mi><mi>k</mi></msub><msubsup><mi>L</mi><mi>k</mi><mo>⊤</mo></msubsup><mo stretchy='false'>)</mo>", 6)
EQ7 = eq("<mi>𝐰</mi><mo>=</mo><mfrac><mrow><msup><mover><mi mathvariant='normal'>Σ</mi><mo>^</mo></mover><mrow><mo>−</mo><mn>1</mn></mrow></msup><mn>𝟏</mn></mrow><mrow><msup><mn>𝟏</mn><mo>⊤</mo></msup><msup><mover><mi mathvariant='normal'>Σ</mi><mo>^</mo></mover><mrow><mo>−</mo><mn>1</mn></mrow></msup><mn>𝟏</mn></mrow></mfrac>", 7)


def table(header, rows, widths, right=(), new_rows=(), group=None) -> str:
    cols = "".join(f'<col style="width:{w}%">' for w in widths)
    head = ""
    if group:
        head += '<tr class="group">' + "".join(
            f'<th colspan="{n}" class="{"blank" if not label else ""}">{label}</th>' for label, n in group) + "</tr>"
    head += "<tr>" + "".join(f'<th class="{"r" if i in right else ""}">{h}</th>' for i, h in enumerate(header)) + "</tr>"
    body = "".join(
        f'<tr class="{"new" if k in new_rows else ""}">'
        + "".join(f'<td class="{"r" if i in right else ""}">{c}</td>' for i, c in enumerate(row)) + "</tr>"
        for k, row in enumerate(rows))
    return f"<table><colgroup>{cols}</colgroup><thead>{head}</thead><tbody>{body}</tbody></table>"


def svg_width_pt(path: Path) -> float:
    m = re.search(r'<svg[^>]*\swidth="([0-9.]+)(pt)?"', path.read_text(encoding="utf-8")[:2000])
    return float(m.group(1))


def figure(number: int, title: str, path: Path, caption: str) -> str:
    w = svg_width_pt(path)
    return (f'<div class="fig"><div class="ftitle"><b>Figure {number}</b> {title}</div>'
            f'<img src="{path.as_uri()}" style="width:{w:.2f}pt; margin-left: calc((100% - {w:.2f}pt) / 2)">'
            f'<div class="cap">{caption}</div></div>')


# ----------------------------------------------------------------------------- the note

def note_html(R: Results, c: dict, fonts: Path | None) -> str:
    tv, oo = R.tv, R.oo
    roll_lo, roll_hi = tv["pc1_share_min"][1], tv["pc1_share_max"][1]
    roll_range = f"{100 * roll_lo:.0f}–{100 * roll_hi:.0f}%"
    fm6 = prange(min(c["fm6"]), max(c["fm6"]))
    fm6_lw = prange(min(c["fm6_lw"]), max(c["fm6_lw"]))
    gain6 = span(-max(c["d6"]), -min(c["d6"]), fmt=lambda x: f"{100 * x:.1f}", sep="–")
    p5_6 = R.vol(126, "PCA, 5 factors")
    six = tv["six_month_windows"]
    ci_lo, ci_hi = tv["corr_pc1_share_with_hsi_vol_95ci_block_bootstrap"]
    alls = tv["all_stocks_windows"]

    # Table 5
    rows5 = []
    for m in ESTIMATORS:
        label = {"Ledoit-Wolf shrinkage": "Ledoit–Wolf shrinkage (constant correlation)"}.get(m, m)
        one, six_row = R.row(252, "unconstrained", m), R.row(126, "unconstrained", m)

        def vs(window):
            if m == "Sample covariance":
                return "–"
            d = R.diff(window, m)
            return f"{pts(d.vol_minus_sample)} <span class='ci'>[{pts(d.ci_low)}, {pts(d.ci_high)}]</span>"

        ew = m == "Equal weight"
        rows5.append([label, pct(one.annual_vol), vs(252), "–" if ew else f"{one.turnover:.2f}",
                      "–" if ew else pct(R.vol(252, m, "long-only")), pct(six_row.annual_vol), vs(126)])
    t5 = table(["Estimator", "Volatility", "vs sample [95% CI]", "Turnover", "Long-only",
                "Volatility", "vs sample [95% CI]"], rows5, widths=[25, 9, 20, 8.5, 9.5, 8.5, 19.5],
               right=(1, 2, 3, 4, 5, 6),
               group=[("", 1), ("One-year estimation window", 4), ("Six-month estimation window", 2)])

    rows6 = []
    for m in ESTIMATORS:
        label = {"Ledoit-Wolf shrinkage": "Ledoit–Wolf shrinkage (constant correlation)",
                 "Equal weight": "Equal weight (sample-covariance forecast)"}.get(m, m)
        rows6.append([label] + [x for w in (252, 126) for x in (pct(R.forecast(w, m)), pct(R.vol(w, m)), f"{R.bias(w, m):.2f}")])
    t6 = table(["Estimator", "Forecast", "Realised", "Bias statistic", "Forecast", "Realised", "Bias statistic"], rows6,
               widths=[31, 11.5, 11.5, 11.5, 11.5, 11.5, 11], right=(1, 2, 3, 4, 5, 6),
               group=[("", 1), ("One-year estimation window", 3), ("Six-month estimation window", 3)])
    prange_x = lambda lo, hi: f"{lo:.2f}–{hi:.2f}"  # noqa: E731
    f = {n: V1_FIGS / f"{n}.svg" for n in ("fig1_correlation_heatmap", "fig2_eigenvalues", "fig3_pc1_vs_hsi",
                                           "fig4_sector_loadings")}
    f.update({n: NOTE_FIGS / f"{n}.svg" for n in ("fig5_rolling_pca", "fig6_min_variance")})
    first = pd.Timestamp(oo["first_rebalance"])
    Lk, Vk, Lamk, D, k = (mi("<msub><mi>L</mi><mi>k</mi></msub>"), mi("<msub><mi>V</mi><mi>k</mi></msub>"),
                          mi("<msub><mi mathvariant='normal'>Λ</mi><mi>k</mi></msub>"), mi("<mi>D</mi>"), mi("<mi>k</mi>"))
    Psi = mi("<msub><mi mathvariant='normal'>Ψ</mi><mi>k</mi></msub>")

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Factor Structure of Hong Kong Large-Cap Equities</title><style>{font_faces(fonts)}{CSS}</style></head><body>
<div class="toprule"></div>
<div class="kicker">Independent research note · December 2026 · Second edition</div>
<h1>Factor Structure of Hong Kong Large-Cap Equities</h1>
<div class="sub">A principal component analysis of Hang Seng Index constituents, with rolling-window and out-of-sample tests</div>
<div class="byline"><b>LIU Minjie</b> · MFin 2026–27, The University of Hong Kong · Code: <a href="https://{REPO}">{REPO}</a></div>

<div class="abstract"><span class="lab">ABSTRACT</span>
This note studies the co-movement of the 84 Hang Seng Index constituents with complete daily data between September
2021 and December 2025. A principal component analysis of the return correlation matrix shows that one market factor
explains 39.5% of total variance and tracks the HSI with a correlation of 0.97, consistent with the single-index
model. Five eigenvalues exceed the Marchenko–Pastur bound for a random matrix, pointing to a small set of additional
sector and style factors: China internet growth versus defensives, mainland commodity SOEs versus Hong Kong
rate-sensitive assets, and mainland property. Retaining 90% of variance requires 49 of 84 components, so most of the
remaining risk is firm-specific. Two extensions follow the 63 constituents with complete data from 2016 to 2025. On
rolling one-year windows the market factor's share of variance ranges from {pct(roll_lo)} to {pct(roll_hi)} and rises
with index volatility. In minimum-variance portfolios re-estimated every month, covariance matrices from factor models
with three or more factors match the out-of-sample risk of the sample covariance matrix at about half the turnover
when a year of data is available, and cut volatility from {pct(c['s6'])} to {fm6} when only six months are. All of
them understate the risk of the portfolios they optimise, most of all the sample covariance on six months of data. The
results bear on diversification, index hedging and the estimation of covariance matrices for mean–variance
optimisation.
</div>

<div class="tiles">
 <div class="tile"><div class="num">39.5%</div><div class="lab">of total variance explained by the first component, the market factor</div></div>
 <div class="tile"><div class="num">5</div><div class="lab">common factors above the random-matrix noise bound</div></div>
 <div class="tile"><div class="num">{roll_range}</div><div class="lab">range of the market factor's share of variance on rolling one-year windows</div></div>
 <div class="tile"><div class="num">{pct(p5_6)} <small>vs {pct(c['s6'])}</small></div><div class="lab">out-of-sample volatility, five-factor model vs sample covariance, six-month window</div></div>
</div>
<div class="samp">Sample: 84 Hang Seng Index constituents · 1,064 trading days, 1 September 2021 to 31 December 2025 · daily total
returns. Extensions (sections 6 and 7): the 63 constituents with complete data, January 2016 to December 2025</div>

<h2><span class="no">1</span>Motivation and link to portfolio theory</h2>
<p>Portfolio theory summarises the covariance of many assets with a handful of common factors. Sharpe's (1963)
single-index model assumes one market factor; the arbitrage pricing theory of Ross (1976) allows several; and Connor and
Korajczyk (1986) show that such factors can be estimated statistically with principal components. This note measures how
many factors drive Hong Kong large caps, what they represent, and what the answers imply for portfolio construction. Two
extensions, added in this edition, ask whether the structure is stable over time (section 6) and whether it improves
covariance estimates out of sample (section 7). Table 1 maps each result to the question it tests.</p>
<div class="tcap"><b>Table 1</b> Questions from portfolio theory answered in this note</div>
{table(["Topic", "Question tested", "Result"], [
    ["Single-index model", "How much of a stock's risk does the market explain?", "PC1 explains 39.5% of variance and correlates 0.97 with the HSI; the HSI explains 37% of the average stock's daily variance"],
    ["Multifactor models and APT", "How many common factors drive co-movement?", "Five eigenvalues exceed the noise bound; PC2 to PC4 capture growth vs defensive, commodity SOE vs Hong Kong and China property exposures"],
    ["Diversification", "How much risk is firm-specific?", "63% of the average stock's daily variance is not explained by the HSI"],
    ["Mean-variance optimisation", "How should the covariance matrix be estimated?", "A sample covariance matrix for 84 stocks has 3,570 parameters; a five-factor model needs 509"],
    ["Hedging", "Does an index hedge neutralise a long portfolio?", "It removes most of PC1, but sector and style exposures on PC2 to PC4 remain"],
    ["Time variation", "Is the weight of the market factor stable?", f"No: on rolling one-year windows its share ranges from {pct(roll_lo)} to {pct(roll_hi)} and moves with index volatility (correlation {tv['corr_pc1_share_with_hsi_vol']:.2f})"],
    ["Covariance estimation out of sample", "Do factor models give lower-risk portfolios?", f"With three or more factors: the same risk as the sample covariance at about half the turnover on a year of data; {gain6} points less volatility on six months. Every estimator understates its own portfolio's risk"],
], widths=[21, 30, 49], new_rows=(5, 6))}
<div class="tnote">Shaded rows: added in this edition.</div>

<h2><span class="no">2</span>Data</h2>
<p>The universe is the 85 constituents of the Hang Seng Index at 30 June 2025. Daily prices were cleaned and converted to
total returns as summarised in Table 2; Figure 1 shows the correlation structure of the resulting sample.</p>
<div class="tcap"><b>Table 2</b> Data sources and cleaning</div>
{table(["Item", "Treatment"], [
    ["Universe", f'The 85 Hang Seng Index constituents at 30 June 2025, from the holdings of an HSI tracking fund (<a href="{FUND_REPORT}">semi-annual report</a>)'],
    ["Prices and dividends", "Yahoo Finance daily data, 2 January 2015 to 22 October 2026; total returns from dividend- and split-adjusted closes"],
    ["Benchmark", "Tracker Fund of Hong Kong (2800.HK), a total-return proxy for the HSI"],
    ["Hang Seng Bank (0011)", "Delisted in January 2026 and absent from Yahoo Finance. Prices come from Eastmoney, whose adjustment is additive; the 44 cash dividends were recovered and total returns rebuilt. Applied to HSBC (0005), held in both sources, the method recovers all 39 dividends and matches Yahoo daily returns with a correlation of 0.9999"],
    ["Calendar and cleaning", "Three typhoon closures removed, leaving 2,904 trading days; pre-listing placeholder rows, 12 vendor days with spurious zero volume and stock-specific suspensions flagged"],
    ["Estimation window", "1 September 2021 to 31 December 2025 (1,064 trading days), the longest window in which 84 constituents have complete data. Midea (0300), listed in September 2024, is the only exclusion"],
    ["Extension window", "January 2016 to December 2025 (2,459 trading days): the 63 constituents with complete data throughout, used for the 2016–2025 robustness check and in sections 6 and 7"],
], widths=[22, 78], new_rows=(6,))}
<div class="tnote">Shaded row: added in this edition.</div>
{figure(1, "Correlations are highest within sectors", f["fig1_correlation_heatmap"],
        "Pairwise correlations of daily total returns, 1 September 2021 to 31 December 2025, grouped by Hang Seng Industry Classification sector and ordered within each sector by PC1 loading. Average pairwise correlation: 0.38 overall, 0.49 within sectors and 0.36 across sectors.")}
<p>Every pair of stocks is positively correlated (minimum 0.05, maximum 0.91), the signature of a common market factor.
Correlations are highest within energy (0.65), materials (0.65) and telecom (0.64), groups driven by common commodity
prices or state ownership, and lowest within utilities (0.35), which mix Hong Kong regulated utilities with mainland
power and gas companies.</p>

<h2><span class="no">3</span>Methodology</h2>
<div class="keep"><p>Each return series is standardised, so the analysis decomposes the correlation matrix rather than the covariance
matrix and high-volatility stocks do not dominate the factors. With <i class="v">T</i> daily observations of
<i class="v">N</i> stocks:</p>
{EQ1}</div>
<div class="keep"><p>The eigen-decomposition of <i class="v">R</i> gives the loadings (the columns of <i class="v">V</i>) and the share of
total variance each component explains:</p>
{EQ2}</div>
<div class="keep"><p>Not every eigenvalue reflects a genuine factor: correlation matrices estimated from pure noise also have eigenvalues
above one. Random matrix theory gives the largest eigenvalue expected from noise for <i class="v">N</i> series and
<i class="v">T</i> observations (Marchenko and Pastur, 1967; Laloux et al., 1999; Plerou et al., 2002):</p>
{EQ3}</div>
<div class="keep"><p>The first component is mapped back to a tradable, fully invested portfolio by scaling each loading by the stock's
volatility:</p>
{EQ4}</div>
<div class="keep"><p>Components are interpreted through sector-average loadings and the stocks with the most extreme loadings. Their
stability is measured by Tucker's congruence coefficient between loading vectors estimated on the two halves of the
sample; values of 0.95 or more indicate the same factor (Lorenzo-Seva and ten Berge, 2006):</p>
{EQ5}</div>
<p>Robustness checks repeat the analysis with the covariance matrix, with weekly returns and over a longer 2016–2025
window. Sections 6 and 7 describe the methods of the two extensions.</p>

<h2><span class="no">4</span>Results</h2>
<h3>4.1 How many common factors?</h3>
<p>The first eigenvalue, 33.2, is twenty times the noise bound of 1.64, and four more components clear it (Figure 2A).
From the sixth component onwards the eigenvalues fall within the range a random matrix of this size would produce. The
cumulative curve flattens quickly: 4 components explain half of the variance, 31 explain 80% and 49 are needed for 90%
(Figure 2B). The last 35 components still carry about 10% of variance, most of it stock-specific.</p>
{figure(2, "Five factors stand out from noise; retaining 90% of variance needs 49 components", f["fig2_eigenvalues"],
        "Panel A: eigenvalues of the correlation matrix on a log scale, with components above the Marchenko–Pastur bound in blue. Panel B: cumulative share of variance explained. 84 stocks, daily total returns, 1 September 2021 to 31 December 2025.")}
<h3>4.2 The first component is the market factor</h3>
{figure(3, "The PC1 portfolio tracks the HSI with a daily correlation of 0.97", f["fig3_pc1_vs_hsi"],
        "Growth of 100 invested on 31 August 2021, daily total returns. PC1 portfolio weights follow equation (4); the HSI total return is proxied by the Tracker Fund of Hong Kong (2800.HK).")}
<p>All 84 stocks load positively on the first component, with loadings between 0.05 and 0.15, so the component moves
every stock in the same direction. Its daily scores correlate 0.97 with the HSI total return. The HSI alone explains 37%
of the average stock's daily variance, close to the 39.5% explained by the first component, so the index is a good but
slightly incomplete proxy for the market factor. The level gap in Figure 3 reflects weighting rather than a different
factor: the PC1 portfolio spreads weight across all 84 stocks (annualised return 6.6%, volatility 23.2%), whereas the
HSI weights by market capitalisation (3.4% and 25.6%).</p>
<h3>4.3 Sector and style factors</h3>
{figure(4, "Beyond the market: growth vs defensives, commodities vs Hong Kong, China property", f["fig4_sector_loadings"],
        "Average loadings by sector (number of stocks in brackets) on the second to fourth components; the two lowest and two highest sectors in each panel are highlighted. A component's sign is arbitrary: only the contrast between its two ends carries meaning.")}
<p>The second component (6.1% of variance) separates China internet and healthcare growth stocks from utilities and
large state-owned banks, a growth-versus-defensive factor that cuts across sectors. The third (3.5%) sets mainland
commodity and telecom SOEs against Hong Kong rate-sensitive assets such as utilities, REITs and property. The fourth
(2.6%) is a mainland property factor, with China Overseas Land, China Resources Land and Longfor at one end (Table 3).</p>
<div class="tcap"><b>Table 3</b> Stocks at each end of the second to fourth components</div>
{table(["Component", "Most negative loadings", "Most positive loadings", "Interpretation"], [
    ["PC2", "Alibaba Health, Meituan, JD.com, Kuaishou, Tencent", "Power Assets, CK Infrastructure, CLP, ICBC, China Construction Bank", "China internet and healthcare growth vs utilities and state-owned banks"],
    ["PC3", "PetroChina, CNOOC, China Shenhua, Sinopec, China Mobile", "CK Infrastructure, Power Assets, Link REIT, MTR, Sun Hung Kai Properties", "Mainland commodity and telecom SOEs vs Hong Kong rate-sensitive assets"],
    ["PC4", "China Overseas Land, China Resources Land, Longfor, CR Mixc Lifestyle, China Mengniu", "CK Infrastructure, Power Assets, Techtronic, HSBC, BYD Electronic", "Mainland property and domestic demand vs companies with overseas earnings"],
], widths=[11, 29, 29, 31])}
<div class="tnote">Five stocks with the most negative and most positive loadings on each component, base estimation.</div>

<h2><span class="no">5</span>Robustness</h2>
<p>The market factor and the number of common factors hold across specifications (Table 4). Only the number of
components needed for 90% of variance moves, between 40 and 49: weekly returns average out part of the daily noise, and
the covariance matrix gives more weight to volatile, highly correlated stocks.</p>
<div class="tcap"><b>Table 4</b> Robustness of the factor structure</div>
{table(["Specification", "Observations", "Stocks", "PC1 share", "Components for 90%", "Above noise bound", "Corr. with HSI"], [
    ["Base: correlation matrix, daily, Sep 2021 to Dec 2025", "1,064 days", "84", "39.5%", "49", "5", "0.97"],
    ["Covariance matrix, daily, Sep 2021 to Dec 2025", "1,064 days", "84", "43.7%", "41", "–", "0.96"],
    ["Correlation matrix, weekly, Sep 2021 to Dec 2025", "227 weeks", "84", "37.1%", "40", "4", "0.97"],
    ["Correlation matrix, daily, Jan 2016 to Dec 2025", "2,459 days", "63", "36.0%", "41", "5", "0.93"],
], widths=[34, 12, 8.2, 10, 12, 12, 11.8], right=(1, 2, 3, 4, 5, 6))}
<div class="tnote">The noise bound applies to correlation matrices only. The 2016 to 2025 window keeps the 63 stocks listed throughout.</div>
<p>Loadings estimated separately on each half of the base window have congruence coefficients of 0.99 for PC1, 0.85 for
PC2 and 0.80 for PC3, falling to 0.53 for PC4; over 2016–2025 the first three reach 0.98, 0.89 and 0.87. The market
factor is essentially fixed, the next two are persistent, and PC4 largely reflects the 2021–2022 property downturn.</p>

<h2><span class="no">6</span>How the factor structure changes over time</h2>
<p>The base window treats September 2021 to December 2025 as one regime. To see how the structure moves, the correlation
PCA is re-estimated on trailing one-year windows of 252 trading days, moved forward 21 days at a time, for the 63
stocks with complete data from 2016 to 2025: {tv['windows']} windows ending between January 2017 and December 2025. With
63 stocks and 252 days the noise bound of equation (3) rises to {tv['noise_bound_252d']:.2f}, so fewer components clear
it than in the base estimation.</p>
{figure(5, "The market factor's share of variance moves with market volatility", f["fig5_rolling_pca"],
        "Panel A: share of variance explained by the first component of the correlation matrix on trailing one-year windows (blue) and six-month windows (grey) of the 63 stocks, moved forward 21 trading days at a time; each point is dated at the end of its window. Panel B: annualised volatility of the Tracker Fund (2800.HK) over the same one-year windows.")}
<p>The market factor's share of variance averaged {pct(tv['pc1_share_mean'])} across windows but ranged from
{pct(roll_lo)} (window ending January 2018) to {pct(roll_hi)} (window ending June 2020, which spans the COVID-19
sell-off of March 2020). It fell to {pct(tv['pc1_share_min_2021'][1])} in the window ending November 2021, a year of
sector-specific shocks, from regulatory tightening on China internet platforms to the debt problems of mainland property
developers, rather than market-wide ones. Through the 2022 sell-off it rose again, to
{pct(tv['pc1_share_window_to_end_2022'][1])} for the window covering that year: well above the 2021 low, but below the
2020 peak. Across windows the share moves with the index's volatility (correlation
{tv['corr_pc1_share_with_hsi_vol']:.2f}; 95% interval {ci_lo:.2f} to {ci_hi:.2f} from a bootstrap that resamples one-year blocks of
windows, since overlapping windows are far from independent): stocks move together most when markets are turbulent, which is when
diversification across them is worth least. The number of common factors is steadier than their weight: two to four
eigenvalues exceed the noise bound in {c['two_to_four']} of the {tv['windows']} windows. The pattern holds with
six-month windows (peak {pct(six['pc1_share_max'][1])}, correlation with volatility
{six['corr_pc1_share_with_hsi_vol']:.2f}) and when each window keeps every constituent with complete data in that window
({alls['stocks_min']} to {alls['stocks_max']} stocks; correlation with the fixed-universe series
{alls['corr_with_fixed_universe']:.2f}).</p>

<h2><span class="no">7</span>Does the factor structure help out of sample?</h2>
<div class="keep"><p>A factor model replaces the <i class="v">N</i>(<i class="v">N</i>&#8202;+&#8202;1)/2 free parameters of a sample
covariance matrix with {k} factors and <i class="v">N</i> specific variances. Built from the principal components of the
correlation matrix, with {D} the diagonal matrix of volatilities and {Vk}, {Lamk} the first {k} eigenvectors and
eigenvalues:</p>
{EQ6}</div>
<div class="keep"><p>The specific variances in {Psi} keep each stock's variance exact, so only the covariances are restricted. Whether the
restriction pays off is an empirical question. It is tested on the global minimum-variance portfolio, whose weights
depend only on the covariance matrix, so differences in realised risk measure the quality of the estimate:</p>
{EQ7}</div>
<p>Every 21 trading days from {first.day} {first:%B %Y}, six estimators are fitted to the past year (252 trading days)
of returns of the 63 stocks: the sample covariance; factor models with one, three or five factors, or with as many
factors as eigenvalues above the noise bound in that window; and shrinkage toward a constant-correlation matrix (Ledoit
and Wolf, 2004). Each fully invested portfolio is held for the next 21 days: {oo['rebalances']} rebalances and
{oo['days']:,} out-of-sample days to 31 December 2025. The test is repeated with long-only weights and with a six-month
(126-day) estimation window, which starts six rebalances earlier. Differences in volatility against the sample
covariance are tested with a circular block bootstrap (21-day blocks, 2,000 draws).</p>
<div class="tcap"><b>Table 5</b> Out-of-sample risk of minimum-variance portfolios</div>
{t5}
<div class="tnote">Annualised volatility of daily out-of-sample returns. vs sample: difference in percentage points against the
unconstrained sample-covariance portfolio with the same window, with a 95% block-bootstrap interval. Turnover: average sum
of absolute weight changes per rebalance, unconstrained weights. Long-only: volatility with long-only weights. One-year window: {first.day} {first:%B %Y} to 31 December 2025;
six-month window: from six rebalances earlier. Tracker Fund (2800.HK) over the one-year window's days:
{pct(oo['tracker_fund_vol_same_days'])}.</div>
{figure(6, "Factor models and shrinkage keep risk low when the estimation window is short", f["fig6_min_variance"],
        f"Out-of-sample annualised volatility of minimum-variance portfolios by covariance estimator; filled circles: unconstrained weights; open circles: long-only weights (one-year window only); dashed line: unconstrained sample covariance. Equal weight ({pct(R.vol(252, 'Equal weight'))} and {pct(R.vol(126, 'Equal weight'))}) lies off the scale.")}
<p>Every estimator cuts risk sharply relative to the equally weighted portfolio ({pct(R.vol(252, 'Equal weight'))}) and
the Tracker Fund ({pct(oo['tracker_fund_vol_same_days'])}). With a one-year window, factor models with three or more
factors match the sample covariance ({span(min(c['fm1']), max(c['fm1']))} against {pct(c['s1'])}; none of the
differences is significant at the 5% level) while trading about half as much (turnover
{span(min(c['turn1']), max(c['turn1']), fmt=lambda x: f'{x:.2f}')} against
{R.row(252, 'unconstrained', 'Sample covariance').turnover:.2f}) and with less leverage (gross exposure
{span(min(c['gross'][m] for m in FACTOR_MODELS), max(c['gross'][m] for m in FACTOR_MODELS), fmt=lambda x: f'{x:.1f}')} against {c['gross']['Sample covariance']:.1f}). One factor is too
few: it raises volatility by {100 * R.diff(252, 'PCA, 1 factor').vol_minus_sample:.1f} point. Shrinkage gives the
lowest risk, {pct(R.vol(252, 'Ledoit-Wolf shrinkage'))}. With a six-month window, where the covariances of 63 stocks
must be estimated from 126 days, the sample covariance breaks down ({pct(c['s6'])}, turnover
{R.row(126, 'unconstrained', 'Sample covariance').turnover:.2f}), while the factor models with three or more factors
and shrinkage stay at {fm6_lw}, {gain6} points lower. Long-only weights already limit estimation error, and the
estimators then differ little ({span(min(c['longs']), max(c['longs']))}), as Jagannathan and Ma (2003) found. The
dimension reduction of section 4 therefore pays off in portfolio construction mainly when data are short relative to the
number of stocks; with a full year of daily data its benefit shows in stability rather than in lower risk.</p>
<p>A covariance estimate is also a risk forecast: {mi("<msqrt><msup><mi>𝐰</mi><mo>⊤</mo></msup><mover><mi mathvariant='normal'>Σ</mi><mo>^</mo></mover><mi>𝐰</mi></msqrt>")}
predicts the volatility of the portfolio built from it, and risk budgets rest on that number. Table 6 compares the
forecast with the realised volatility and reports the bias statistic, the standard deviation of daily returns divided
by their predicted volatility, which is 1 when forecasts are unbiased and above 1 when risk was underestimated. Every
estimator understates the risk of its own minimum-variance portfolio. With a one-year window the sample covariance
forecasts {pct(R.forecast(252, 'Sample covariance'))} and delivers {pct(c['s1'])} (bias statistic
{R.bias(252, 'Sample covariance'):.2f}); with six months it forecasts {pct(R.forecast(126, 'Sample covariance'))} against
{pct(c['s6'])} ({R.bias(126, 'Sample covariance'):.2f}). The same sample covariance forecasts the equally weighted
portfolio, which is not optimised, almost without bias ({R.bias(252, 'Equal weight'):.2f} and
{R.bias(126, 'Equal weight'):.2f}), so most of the error comes from the optimiser loading on directions in which the
estimate understates risk (Michaud, 1989). Factor models with three or more factors reduce the bias mainly on short
windows ({prange_x(min(R.bias(126, m) for m in FACTOR_MODELS), max(R.bias(126, m) for m in FACTOR_MODELS))} against
{R.bias(126, 'Sample covariance'):.2f}), the one-factor model increases it with a year of data, and shrinkage reduces it
most ({R.bias(252, 'Ledoit-Wolf shrinkage'):.2f} and {R.bias(126, 'Ledoit-Wolf shrinkage'):.2f}). Even then realised
volatility is about {R.bias(252, 'Ledoit-Wolf shrinkage'):.1f} times the forecast, so a forecast from any of these
estimators needs a correction before it sets a risk limit.</p>
<div class="tcap"><b>Table 6</b> Forecast and realised risk of minimum-variance portfolios</div>
{t6}
<div class="tnote">Unconstrained weights. Forecast: annualised root mean square of the daily volatility predicted at each
rebalance; realised: annualised volatility of the daily out-of-sample returns; bias statistic: standard deviation of daily
returns divided by their predicted volatility. The equally weighted portfolio uses no estimator; its forecast comes from
the sample covariance.</div>

<h2><span class="no">8</span>Implications for portfolio management</h2>
<ul class="dl">
<li><b>Diversification has a floor.</b> The HSI explains 37% of the average stock's daily variance, so 63% is
firm-specific and can be diversified away; the market component cannot be diversified within this universe.</li>
<li><b>The floor moves with the market.</b> The market factor's share of variance rises with volatility (section 6), so
diversification across these stocks protects least in sell-offs. Stress tests should use correlations from turbulent
windows, not full-sample averages.</li>
<li><b>An index hedge removes most common risk, not all.</b> Short HSI futures neutralise most of the first component,
but a portfolio tilted towards internet names or commodity SOEs keeps its exposure to the second or third.</li>
<li><b>Sector balance is not factor balance.</b> The second component cuts across sectors, so a growth-versus-defensive
bet can sit inside a sector-neutral portfolio. Factor exposures should be measured directly.</li>
<li><b>Covariance inputs need structure.</b> A sample covariance matrix for 84 stocks has 3,570 parameters estimated from
1,064 days. A five-factor model needs 509 (420 loadings, 84 residual variances and 5 factor variances), which reduces the
estimation error that makes unconstrained mean–variance weights unstable (Markowitz, 1952; Michaud, 1989). Shrinkage
estimators address the same problem (Ledoit and Wolf, 2004). Section 7 tests both out of sample: with a year of data
they match the sample covariance's risk at about half the turnover; with six months they cut volatility by {gain6}
points. Neither makes the optimiser's own risk forecast reliable: realised volatility exceeded it by
{100 * (min(R.bias(w, m) for w in (252, 126) for m in ESTIMATORS[:-1]) - 1):.0f}% or more for every estimator.</li>
</ul>

<h2><span class="no">9</span>Limitations</h2>
<ul class="dl">
<li><b>Survivorship.</b> The universe is the June 2025 constituent list, so stocks that left the index earlier are
excluded. A point-in-time membership history would remove this bias. The out-of-sample test of section 7 inherits
it.</li>
<li><b>Statistical factors.</b> Principal components describe co-movement. Their economic labels are interpretations of
the loadings, not tests of priced risk premia.</li>
<li><b>One regime.</b> The 2021–2022 drawdowns in China internet and property stocks shape PC2 and PC4, which is why PC4
is the least stable component.</li>
<li><b>Cross-listings.</b> Some constituents also trade in New York, so their Hong Kong prices absorb overnight US moves.
Weekly returns, which smooth this out, give similar results.</li>
<li><b>Backtest simplifications.</b> The out-of-sample test ignores transaction costs and holds weights fixed between
monthly rebalances; it compares covariance estimators, not tradable strategies.</li>
</ul>

<h2 class="back">Data and code availability</h2>
<p class="avail">Daily prices from Yahoo Finance and Eastmoney; constituent list from the 30 June 2025 holdings of an HSI
tracking fund (<a href="{FUND_REPORT}">semi-annual report</a>). The code (Python: pandas, NumPy, SciPy) that cleans the
data and produces every number and table in this note, with tests that check them, is at
<a href="https://{REPO}">{REPO}</a>; the raw vendor files are not redistributed, but <span class="mono">scripts/fetch_raw_data.py</span>
downloads them again from the same sources, and their checksums are listed there.
The first edition of this note is kept on the repository's <span class="mono">v1.0-original</span> branch.</p>

<h2 class="back">References</h2>
<div class="refs">
<p>Connor, G., &amp; Korajczyk, R. A. (1986). Performance measurement with the arbitrage pricing theory: A new framework for analysis. <i>Journal of Financial Economics, 15</i>(3), 373–394.</p>
<p>Jagannathan, R., &amp; Ma, T. (2003). Risk reduction in large portfolios: Why imposing the wrong constraints helps. <i>Journal of Finance, 58</i>(4), 1651–1683.</p>
<p>Laloux, L., Cizeau, P., Bouchaud, J.-P., &amp; Potters, M. (1999). Noise dressing of financial correlation matrices. <i>Physical Review Letters, 83</i>(7), 1467–1470.</p>
<p>Ledoit, O., &amp; Wolf, M. (2004). Honey, I shrunk the sample covariance matrix. <i>Journal of Portfolio Management, 30</i>(4), 110–119.</p>
<p>Lorenzo-Seva, U., &amp; ten Berge, J. M. F. (2006). Tucker's congruence coefficient as a meaningful index of factor similarity. <i>Methodology, 2</i>(2), 57–64.</p>
<p>Marchenko, V. A., &amp; Pastur, L. A. (1967). Distribution of eigenvalues for some sets of random matrices. <i>Mathematics of the USSR-Sbornik, 1</i>(4), 457–483.</p>
<p>Markowitz, H. (1952). Portfolio selection. <i>Journal of Finance, 7</i>(1), 77–91.</p>
<p>Michaud, R. O. (1989). The Markowitz optimization enigma: Is ‘optimized’ optimal? <i>Financial Analysts Journal, 45</i>(1), 31–42.</p>
<p>Plerou, V., Gopikrishnan, P., Rosenow, B., Amaral, L. A. N., Guhr, T., &amp; Stanley, H. E. (2002). Random matrix approach to cross correlations in financial data. <i>Physical Review E, 65</i>(6), 066126.</p>
<p>Ross, S. A. (1976). The arbitrage theory of capital asset pricing. <i>Journal of Economic Theory, 13</i>(3), 341–360.</p>
<p>Sharpe, W. F. (1963). A simplified model for portfolio analysis. <i>Management Science, 9</i>(2), 277–293.</p>
</div>
</body></html>"""


def overview_html(R: Results, c: dict, last_page: int, fonts: Path | None) -> str:
    tv = R.tv
    found = {f.name: f.as_uri() for f in fonts.rglob("*.woff2")} if fonts else {}
    font = lambda name: found.get(name, "")  # noqa: E731
    values = {
        "FONT_SS4_400": font("source-serif-4-latin-400-normal.woff2"),
        "FONT_SS4_400I": font("source-serif-4-latin-400-italic.woff2"),
        "FONT_SS4_600": font("source-serif-4-latin-600-normal.woff2"),
        "FONT_INTER_400": font("inter-latin-400-normal.woff2"),
        "FONT_INTER_500": font("inter-latin-500-normal.woff2"),
        "FONT_INTER_600": font("inter-latin-600-normal.woff2"),
        "LAST_PAGE": str(last_page),
        "WINDOWS": str(tv["windows"]), "REBAL": str(R.oo["rebalances"]), "OOS_DAYS": f"{R.oo['days']:,}",
        "ROLL_RANGE": f"{100 * tv['pc1_share_min'][1]:.0f}–{100 * tv['pc1_share_max'][1]:.0f}%",
        "ROLL_MIN1": pct(tv["pc1_share_min"][1]), "ROLL_MAX1": pct(tv["pc1_share_max"][1]),
        "ROLL_CORR": f"{tv['corr_pc1_share_with_hsi_vol']:.2f}",
        "ROLL_2021": pct(tv["pc1_share_min_2021"][1]), "ROLL_2022": pct(tv["pc1_share_window_to_end_2022"][1]),
        "P5_6M": pct(R.vol(126, "PCA, 5 factors")), "S6": pct(c["s6"]),
        "SIX_FM": prange(min(c["fm6"]), max(c["fm6"])),
    }
    return Template((ROOT / "report" / "overview_template.html").read_text(encoding="utf-8")).substitute(values)


# ----------------------------------------------------------------------------- rendering

FOOTER = ("<div style='box-sizing:border-box;width:100%;padding:0 54pt;margin-bottom:6.5pt;font-family:Inter,Arial,sans-serif;"
          "font-size:7pt;color:#8a8983;display:flex;justify-content:space-between'>"
          "<span>LIU Minjie · Factor Structure of Hong Kong Large-Cap Equities</span>"
          "<span><span class='pageNumber'></span> / <span class='totalPages'></span></span></div>")


async def render(html: str, out: Path, footer: bool) -> dict:
    from playwright.async_api import async_playwright
    tmp = out.with_suffix(".tmp.html")
    tmp.write_text(html, encoding="utf-8")
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    async with async_playwright() as p:
        browser = await (p.chromium.launch(executable_path=chrome) if chrome else p.chromium.launch())
        page = await browser.new_page()
        await page.goto(tmp.as_uri())
        await page.evaluate("document.fonts.ready")
        await page.wait_for_load_state("networkidle")
        info = await page.evaluate("""() => {
            const foot = document.querySelector('.foot'), last = document.querySelector('ul.f');
            const imgs = [...document.images].filter(i => !i.complete || i.naturalWidth === 0).map(i => i.src);
            return {overlap: foot && last ? last.getBoundingClientRect().bottom - foot.getBoundingClientRect().top : null,
                    broken: imgs};
        }""")
        if info["broken"]:
            raise SystemExit(f"images did not load: {info['broken']}")
        if info["overlap"] is not None and info["overlap"] > -4:
            raise SystemExit(f"overview content runs into its footer by {info['overlap']:.1f}px")
        if footer:
            await page.pdf(path=str(out), format="A4", print_background=True, display_header_footer=True,
                           header_template="<div></div>", footer_template=FOOTER,
                           margin={"top": "76px", "bottom": "76px", "left": "72px", "right": "72px"})  # 57 pt and 54 pt
        else:
            await page.pdf(path=str(out), format="A4", print_background=True,
                           margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
        await browser.close()
    tmp.unlink()
    from pypdf import PdfReader
    info["pages"] = len(PdfReader(out).pages)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--fonts", type=Path, default=None)
    args = ap.parse_args()
    args.out = args.out.resolve()  # relative paths work too (the browser needs absolute file URIs)
    args.fonts = args.fonts.resolve() if args.fonts else None
    R = Results()
    c = claims(R)
    note_pdf, overview_pdf = args.out.with_name("_note.pdf"), args.out.with_name("_overview.pdf")
    n_note = asyncio.run(render(note_html(R, c, args.fonts), note_pdf, footer=True))["pages"]
    asyncio.run(render(overview_html(R, c, n_note + 1, args.fonts), overview_pdf, footer=False))
    from pypdf import PdfReader, PdfWriter
    w = PdfWriter()
    for part in (overview_pdf, note_pdf):
        for pg in PdfReader(part).pages:
            w.add_page(pg)
    w.add_metadata({"/Title": "Factor Structure of Hong Kong Large-Cap Equities (second edition)",
                    "/Author": "LIU Minjie", "/Subject": "Independent research note with data-workflow overview"})
    with open(args.out, "wb") as fh:
        w.write(fh)
    note_pdf.unlink()
    overview_pdf.unlink()
    print(f"wrote {args.out}: 1 overview page + {n_note} note pages")


if __name__ == "__main__":
    main()
