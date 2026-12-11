# Factor Structure of Hong Kong Large-Cap Equities

[![tests](https://github.com/minjieliu726/hk-equity-factor-structure/actions/workflows/tests.yml/badge.svg)](https://github.com/minjieliu726/hk-equity-factor-structure/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

How many independent risk factors drive the Hang Seng Index constituents, and what are they?
This project cleans nearly twelve years of daily prices for the 85 constituents from two vendors,
rebuilds the total returns of a delisted bank, and runs a principal component analysis with a
random-matrix noise test and four robustness checks. Two extensions follow the factor structure through
time on rolling windows and test it out of sample, by building minimum-variance portfolios from factor-model
covariance matrices. One script reproduces every number in the research note, and the test suite checks the
headline figures.

📄 **Research note (second edition, 11 pages including a one-page project overview):** [`report/LIU_Minjie_Research_Note_HK_Equity_Factor_Structure.pdf`](report/LIU_Minjie_Research_Note_HK_Equity_Factor_Structure.pdf)

## Key results

| Question | Result |
| --- | --- |
| How much does the market explain? | The first component explains **39.5%** of variance and correlates **0.97** with the HSI |
| How many common factors? | **5** eigenvalues exceed the Marchenko–Pastur noise bound of 1.64 |
| How much risk is firm-specific? | The HSI explains **37%** of the average stock's daily variance, so 63% can be diversified away |
| How many dimensions? | **49 of 84** components are needed to keep 90% of variance |
| What does it mean for covariance estimation? | A five-factor model needs **509** parameters instead of 3,570 |
| Is it robust? | First-component share stays between **36.0% and 43.7%** across four specifications |
| Does the market factor's weight change over time? | On one-year rolling windows (63 stocks, 2016–2025) its share ranges from **19.8% to 50.5%** (peak: window to June 2020); it fell to 21.1% in late 2021 and rose to 40.4% over 2022, and it moves with index volatility (correlation **0.62**) |
| Does the factor structure help out of sample? | Minimum-variance portfolios re-estimated monthly: with one year of data, PCA factor models match the sample covariance's risk (**12.7%** vs 12.8% volatility) at **half the turnover**; with six months of data they cut it from **14.8% to 12.3–12.6%**. Shrinkage toward constant correlation does as well or slightly better |

Sample: 84 constituents with complete data, 1,064 trading days from 1 September 2021 to 31 December 2025.

![Eigenvalues and cumulative variance](results/figures/fig2_eigenvalues.png)

![PC1 portfolio vs HSI](results/figures/fig3_pc1_vs_hsi.png)

Beyond the market factor, the second component (6.1% of variance) separates China internet and
healthcare growth stocks from utilities and state-owned banks; the third (3.5%) sets mainland
commodity and telecom SOEs against Hong Kong rate-sensitive assets; the fourth (2.6%) is a
mainland property factor.

![Sector loadings](results/figures/fig4_sector_loadings.png)

![Correlation heatmap](results/figures/fig1_correlation_heatmap.png)

![Rolling-window PCA](results/figures/fig5_rolling_pca.png)

![Out-of-sample minimum-variance portfolios](results/figures/fig6_min_variance.png)

## Data pipeline

```mermaid
flowchart LR
    A["Yahoo Finance<br/>84 constituents + Tracker Fund"] --> C["Clean calendar<br/>3 closures removed<br/>12 vendor days flagged"]
    B["Eastmoney<br/>Hang Seng Bank + HSBC"] --> D["Rebuild 0011 total returns<br/>44 dividends recovered"]
    D -.->|validate on HSBC| V["39 of 39 dividends<br/>return corr 0.9999"]
    C --> E["Daily total returns<br/>85 stocks, 2,904 days"]
    D --> E
    E --> F["Base window<br/>84 stocks x 1,064 days"]
    F --> G["Correlation PCA<br/>noise bound 1.64"]
    G --> H["Robustness<br/>covariance, weekly,<br/>2016-2025, split halves"]
    G --> R["results/<br/>tables + figures"]
    H --> R
    E --> L["2016-2025 panel<br/>63 stocks x 2,459 days"]
    L --> T["Rolling PCA<br/>one-year and six-month windows"]
    L --> O["Out-of-sample test<br/>monthly minimum-variance<br/>portfolios, 6 estimators"]
    T --> R
    O --> R
```

| Data issue | What was found | Treatment |
| --- | --- | --- |
| Exchange closures printed by the vendor | 3 typhoon days with zero volume and unchanged prices | Removed: 2,904 trading days remain |
| Zero volume on trading days | 12 days, 11 of them half-day sessions before Christmas, New Year and Lunar New Year | Flagged, prices kept |
| Pre-listing placeholder rows | 66 rows (Midea 60, Wharf REIC 6) | Removed |
| Stock-specific zero-volume days | 400 stock-days, led by China Hongqiao and OOIL | Flagged, prices kept |
| Delisted constituent | Hang Seng Bank is missing from Yahoo Finance | Rebuilt from Eastmoney's adjusted series: 44 cash dividends recovered |
| Cross-source check | HSBC is in both sources | 39 of 39 dividends recovered on the right ex-dates; daily returns correlate 0.9999 |
| Benchmark gap | Tracker Fund (2800.HK) has no row for 2025-10-24 | Price carried forward so the move is not lost |

Details, file formats and checksums: [`data/README.md`](data/README.md).
Per-stock flags: [`results/tables/data_quality.csv`](results/tables/data_quality.csv).

## Method

Returns are standardised, so the analysis decomposes the correlation matrix and volatile stocks do
not dominate the factors:

$$z_{ti} = \frac{r_{ti} - \bar r_i}{s_i}, \qquad R = \frac{1}{T-1} Z^\top Z = V \Lambda V^\top, \qquad \text{share}_k = \frac{\lambda_k}{N}.$$

An eigenvalue counts as a factor only if it exceeds the largest eigenvalue that pure noise would
produce for N series and T observations (Marchenko–Pastur):
$\lambda_+ = (1 + \sqrt{N/T})^2 = 1.64$ for N = 84 and T = 1,064.

The first component is mapped to a fully invested portfolio with weights proportional to loading
divided by volatility, $w_i \propto v_{i1}/s_i$. Stability is measured with Tucker's congruence
coefficient between loadings estimated on the two halves of the sample.

## Robustness

| Specification | Observations | Stocks | PC1 share | Components for 90% | Above noise bound | Corr. with HSI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base: correlation matrix, daily, Sep 2021–Dec 2025 | 1,064 days | 84 | 39.5% | 49 | 5 | 0.97 |
| Covariance matrix, daily, Sep 2021–Dec 2025 | 1,064 days | 84 | 43.7% | 41 | – | 0.96 |
| Correlation matrix, weekly, Sep 2021–Dec 2025 | 227 weeks | 84 | 37.1% | 40 | 4 | 0.97 |
| Correlation matrix, daily, Jan 2016–Dec 2025 | 2,459 days | 63 | 36.0% | 41 | 5 | 0.93 |

Split-half congruence of the loadings: 0.99 for PC1, 0.85 for PC2, 0.80 for PC3 and 0.53 for PC4.
The market factor is essentially fixed, the next two are persistent, and PC4 largely reflects the
2021–2022 property downturn.

## Time variation and out-of-sample test

**Rolling windows.** The correlation PCA is re-estimated on every trailing window of 252 trading days (and 126
days as a check), moved forward 21 days at a time, for the 63 stocks with complete data from 2016 to 2025. The
noise bound for a one-year window is 2.25. Between two and four eigenvalues exceed it in 104 of 106 windows.
Letting the universe vary to every stock with complete data in each window (63 to 85 stocks) gives a series
that correlates 0.99 with the fixed-universe one.

**Out-of-sample test.** Every 21 trading days, each estimator below is fitted to the trailing window and the
fully invested global minimum-variance portfolio is held for the next 21 days. Out-of-sample period:
12 January 2017 to 31 December 2025 (2,207 days, 106 rebalances).

| Estimator | Volatility, 1-year window | vs sample [95% CI] | Turnover | Volatility, 6-month window | vs sample [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sample covariance | 12.8% | – | 1.02 | 14.8% | – |
| PCA, 1 factor | 13.8% | +1.0 [+0.1, +1.9] | 0.29 | 13.5% | −1.3 [−2.0, −0.3] |
| PCA, 3 factors | 12.7% | −0.1 [−0.5, +0.2] | 0.51 | 12.4% | −2.4 [−2.9, −1.9] |
| PCA, 5 factors | 12.5% | −0.3 [−0.7, +0.0] | 0.59 | 12.3% | −2.5 [−3.0, −2.0] |
| PCA, factors above noise bound | 12.7% | −0.1 [−0.5, +0.2] | 0.51 | 12.6% | −2.2 [−2.7, −1.6] |
| Ledoit–Wolf shrinkage (constant correlation) | 12.2% | −0.7 [−0.9, −0.5] | 0.58 | 12.4% | −2.4 [−2.8, −1.9] |
| Equal weight | 20.6% | +7.8 [+6.1, +9.5] | – | 20.3% | +5.5 [+4.0, +7.2] |

Unconstrained weights; annualised volatility of daily out-of-sample returns. Differences are in percentage points,
with 95% intervals from a circular block bootstrap (21-day blocks, 2,000 draws). Turnover is the average sum of
absolute weight changes per rebalance, one-year window. The Tracker Fund's volatility over the same days was 22.2%.
Long-only weights narrow the differences (13.0% to 13.5% for all estimators), and all results are in
[`results/tables/min_variance_out_of_sample.csv`](results/tables/min_variance_out_of_sample.csv).

## Reproduce

```bash
git clone https://github.com/minjieliu726/hk-equity-factor-structure.git
cd hk-equity-factor-structure
python -m pip install -r requirements.txt

# place the two raw files in data/raw/ (see data/README.md), then:
python scripts/run_all.py     # checks SHA-256, rebuilds results/ in about 90 seconds
python -m pytest -q           # unit tests + a full rebuild when the raw files are present
python report/build_note.py --fonts PATH/TO/FONTS   # optional: rebuilds the PDF note (Playwright + Chrome)
```

Without the raw files the unit tests still run, and `tests/test_results.py` checks the published
`results/metrics.json` against the numbers in the report; that is what the CI badge shows.

## Repository layout

```
├── src/hkfactor/
│   ├── config.py          paths, sample windows, thresholds
│   ├── data.py            loading, calendar cleaning, flags, Eastmoney dividend recovery
│   ├── factors.py         PCA, noise bound, congruence, robustness statistics
│   ├── rolling.py         rolling-window PCA
│   ├── portfolio.py       covariance estimators, minimum-variance backtest, block bootstrap
│   └── figures.py         figures used in this README and the note
├── scripts/run_all.py     end-to-end pipeline → results/
├── results/
│   ├── metrics.json       every headline number
│   ├── tables/            eigenvalues, loadings, sector averages, robustness, data quality,
│   │                      rolling-window PCA, out-of-sample portfolios
│   └── figures/
├── tests/                 unit tests on synthetic data + reproduction tests
├── data/                  constituent list, checksums, data notes (raw files not committed)
└── report/                research note (PDF), build_note.py, and figures/ with figures 1–4 of the first edition
```

## Limitations

- **Survivorship:** the universe is the June 2025 constituent list, so stocks that left the index earlier are excluded.
- **Statistical factors:** principal components describe co-movement; their economic labels are interpretations, not tests of priced risk premia.
- **One regime:** the 2021–2022 drawdowns in China internet and property stocks shape PC2 and PC4.
- **Cross-listings:** some constituents also trade in New York; weekly returns, which smooth overnight moves, give similar results.
- **Backtest simplifications:** no transaction costs, weights held fixed within each month, and the same June 2025 universe, so the out-of-sample test inherits its survivorship bias.

## Versions

The first version (December 2026: base PCA, robustness checks and the 8-page note) is kept unchanged on the
[`v1.0-original`](https://github.com/minjieliu726/hk-equity-factor-structure/tree/v1.0-original) branch. The main
branch adds the rolling-window PCA and the out-of-sample test; every number from the first version is unchanged. The
note's second edition keeps the text, tables and figures of sections 1–5 and adds sections 6 and 7.

## Data sources and licence

Daily prices from Yahoo Finance and Eastmoney; the constituent list from the 30 June 2025 holdings
of an HSI tracking fund. The raw price files are not redistributed (see `data/README.md`).
Code is released under the MIT licence.

## Author

**LIU Minjie** · MFin candidate, The University of Hong Kong · BS in Accountancy + Data Science, University of Illinois Urbana-Champaign

Built with the help of AI coding tools (Claude by Anthropic). All results can be regenerated from
the code and checked with the tests in this repository.

---

## 中文简介

**港股大盘股因子结构研究**：用主成分分析（PCA）研究恒生指数成份股的风险因子结构。

- **数据处理**：整合 Yahoo Finance 与东方财富两个数据源，覆盖 2015–2026 年日线数据。剔除 3 个台风休市日和上市前占位数据，标记 12 个零成交量异常日和个股零成交量日；已退市的恒生银行从东方财富的复权价格中还原 44 次派息、重建总收益，并用汇丰做双源交叉验证（39 次派息全部对上，日收益相关系数 0.9999）。
- **主要结论**：84 只股票、1,064 个交易日的样本中，第一主成分（市场因子）解释 39.5% 的方差，与恒指相关系数 0.97；5 个特征值高于随机矩阵噪声边界；保留 90% 方差需要 49 个主成分。换用协方差矩阵、周频数据和 2016–2025 年窗口后结论稳健。
- **时间变化（滚动窗口）**：对 2016–2025 年数据完整的 63 只股票，用一年滚动窗口重做 PCA。市场因子解释的方差在 19.8% 到 50.5% 之间变化，最高出现在截至 2020 年 6 月的窗口；2021 年末降到 21.1%，2022 年回升到 40.4%，与恒指波动率的相关系数为 0.62。
- **样本外检验**：每月用过去的数据估计协方差矩阵，构建最小方差组合并持有一个月。用一年数据时，PCA 因子模型的样本外波动率与样本协方差相当（12.7% 对 12.8%），换手率减半；用半年数据时，PCA 把波动率从 14.8% 降到 12.3%–12.6%。收缩估计的效果与 PCA 相当或略好。
- **复现**：`python scripts/run_all.py` 一条命令重建全部表格和图；`pytest` 自动核对报告中的数字。
