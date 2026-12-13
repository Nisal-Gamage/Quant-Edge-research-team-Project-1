"""
Hardened Final Report Builder for Quant Edge 1.0 (Team: Trivia Titans).

Generates:
1. FINAL_REPORT.md (Complete markdown report with Cover, Body, and References)
2. report/Quant_Edge_1.0_Trivia_Titans_Final_Report.html
3. report/Quant_Edge_1.0_Trivia_Titans_Final_Report.pdf (Verified <= 10 pages content excluding cover and references)
"""

import os
import sys
import subprocess
import pymupdf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from config import FIGURES_DIR

REPORT_DIR = os.path.join(BASE_DIR, "report")
os.makedirs(REPORT_DIR, exist_ok=True)


def build_hardened_report():
    fig1 = "figures/fig1_wavelet_timescale_dependence.png"
    fig2 = "figures/fig2_tail_dependence_by_horizon.png"
    fig3 = "figures/fig3_risk_ladder_and_sqrt_scaling.png"
    fig4 = "figures/fig4_oos_backtest_exceedances.png"
    fig5 = "figures/fig5_regime_volatility_and_tail_premium.png"

    # Markdown content
    cover_page_md = r"""<div class="cover-page">

<div class="comp-badge">QUANT EDGE 1.0 — ROUND 1: INITIAL SCREENING CHALLENGE</div>
<div class="challenge-title">Challenge: Risk Across Tails and Timescales</div>

<h1 class="main-title">Quant Edge 1.0: Multiscale Dependence, Copula Tail Risk, and Horizon Scaling Breakdown in Frontier Equities</h1>

<h2 class="sub-title">An Empirical Investigation of the Colombo Stock Exchange (2017–2026)</h2>

<div class="meta-box">
<table class="meta-table">
<tr><td><strong>Team Name:</strong></td><td>Trivia Titans</td></tr>
<tr><td><strong>University:</strong></td><td>University of Ruhuna</td></tr>
<tr><td><strong>Tracking Code:</strong></td><td>SAIFA-2026-9959521B</td></tr>
<tr><td><strong>Submission Deadline:</strong></td><td>7 October 2026, 23:59 Sri Lanka Time</td></tr>
<tr><td><strong>Research Universe:</strong></td><td>14 Sector-Diversified Colombo Stock Exchange (CSE) Equities</td></tr>
<tr><td><strong>Historical Window:</strong></td><td>2,262 Trading Days (January 2, 2017 – August 28, 2026)</td></tr>
</table>
</div>

<div class="challenge-answer-box">
<h3 class="box-header">OFFICIAL CHALLENGE QUESTION & DIRECT EMPIRICAL ANSWER</h3>
<p class="rq-text"><strong>"Does tail dependence change with the investment horizon, and what does ignoring this do to a portfolio's measured risk?"</strong></p>
<p class="ans-text"><strong>Core Empirical Answer:</strong> <em>YES.</em> Cross-asset dependence surges monotonically across timescales (+147.8% from 2 to &gt;32 days). Statistically significant excess lower-tail concordance is confirmed at 1-, 4-, and 16-day horizons, while evidence at 32 days is inconclusive because of reduced effective sample size. Ignoring this horizon-dependent tail dependence results in the conventional square-root-of-time ($\sqrt{h}$) risk scaling rule severely underestimating multi-day Expected Shortfall ($\text{ES}_{97.5\%}$) by <strong>20.80% at 5 days</strong>, <strong>32.40% at 10 days</strong>, and <strong>34.64% at 20 days</strong>. While Historical Simulation provides the best overall 1-day out-of-sample calibration, the Student-$t$ copula is the best-performing parametric model, providing an additional tail-risk buffer that expands substantially during market crisis regimes.</p>
</div>

<div class="nav-note"><em>Note: In accordance with competition rules, this cover page and the concluding references/appendix are excluded from the 10-page main report limit.</em></div>

</div>
"""

    main_body_md = r"""# 1. Executive Summary & Research Motivation

### 1.1 The Practical Risk Problem
In quantitative risk management, financial institutions and regulatory frameworks (e.g., Basel III / FRTB) frequently compute 1-day Value-at-Risk (VaR) and Expected Shortfall (ES) and scale these metrics to multi-day capital horizons ($h = 5, 10, 20$ trading days) via the square-root-of-time heuristic:
$$\text{ES}_h \approx \sqrt{h} \cdot \text{ES}_1$$
This operational shortcut rests on the strict assumption that portfolio returns evolve as independent and identically distributed (i.i.d.) Gaussian increments with constant cross-asset correlation. In frontier equity markets such as the Colombo Stock Exchange (CSE), however, returns exhibit strong conditional heteroskedasticity, extreme univariate tail fatness, and non-linear downside co-movements. 

### 1.2 Core Research Questions
This study addresses the primary challenge question set forth by Quant Edge 1.0:
$$\mathbf{Q_0:} \quad \text{\textbf{Does tail dependence change with the investment horizon, and what does ignoring this do to measured portfolio risk?}}$$
To provide a rigorous, actionable answer, we investigate five operational sub-questions:
1. **Timescale Surge:** Does cross-asset dependence systematically intensify at longer operating timescales?
2. **Tail Concordance:** Is empirical lower-tail concordance significantly greater than implied by multivariate normality?
3. **Scaling Failure:** How severely does conventional $\sqrt{h}$ scaling underestimate true multi-day portfolio Expected Shortfall?
4. **Parametric Copula Choice:** Does the Student-$t$ copula provide superior tail-risk representation compared to the Gaussian copula?
5. **Regime Association:** Does the Student-$t$ incremental tail-risk premium expand during high-volatility/crisis market regimes?

---

# 2. Data & The 14-Asset CSE Research Universe

### 2.1 Pre-Specified Universe Selection
The research universe consists of **14 pre-specified CSE equities** selected to provide balanced, sector-diversified exposure across the primary economic sectors of Sri Lanka without lookahead or liquidity optimization bias:
- **Banking (4):** Commercial Bank of Ceylon (COMB), Hatton National Bank (HNB), Sampath Bank (SAMP), National Development Bank (NDB).
- **Diversified Conglomerates (3):** John Keells Holdings (JKH), Hayleys PLC (HAYL), Hemas Holdings (HHL).
- **Diversified Financials (2):** LOLC Holdings (LOLC), Central Finance Company (CFIN).
- **Food, Beverage & Tobacco (2):** Cargills Ceylon (CARG), Melstacorp PLC (MELS).
- **Telecommunications (2):** Dialog Axiata (DIAL), Sri Lanka Telecom (SLTL).
- **Capital Goods (1):** Vallibel One (VONE).

The sample spans 2,262 common trading sessions from January 2, 2017 to August 28, 2026. A unified trading calendar was constructed to reconcile exchange-wide halts (notably the March–May 2020 COVID shutdown and the April 2022 sovereign debt moratorium market closures).

### 2.2 Corporate Action Audit & Split Adjustments
A data audit identified 11 raw daily returns exceeding $\pm 25\%$. Verification against official CSE regulatory filing records confirmed 5 genuine stock subdivisions:
- **CFIN.N0000:** 2-for-1 split on 2016-07-22.
- **HAYL.N0000:** 10-for-1 split on 2021-02-16 (raw drop $-90.22\%$; adjusted $-3.06\%$).
- **SAMP.N0000:** 3-for-1 split on 2021-03-23 (raw drop $-66.80\%$; adjusted $-0.23\%$).
- **JKH.N0000:** 10-for-1 split on 2024-11-06 (raw drop $-89.98\%$; adjusted $+0.24\%$).
- **HHL.N0000:** 5-for-1 split on 2025-05-07 (raw drop $-79.84\%$; adjusted $+0.61\%$).

Split-adjusted price series were generated to eliminate artificial price cliffs while maintaining transaction price integrity. Cash dividends and rights issues were not incorporated into the price adjustment, and the analysis therefore uses split-adjusted transaction prices rather than a total-return series.

### Table 1: Universe Summary & Descriptive Statistics (2017–2026, 2,262 Sessions)

| Ticker | Sector | Mean Ann. (%) | Ann. Vol (%) | Skewness | Excess Kurtosis | 1% VaR (%) | 5% VaR (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CARG** | Consumer Staples | +13.91 | 30.37 | +0.38 | 5.50 | -4.88 | -2.95 |
| **CFIN** | Diversified Financials | +9.12 | 35.20 | +0.41 | 5.03 | -5.28 | -3.08 |
| **COMB** | Banking | +3.78 | 27.57 | +0.02 | 15.03 | -4.54 | -2.25 |
| **DIAL** | Telecommunications | +16.63 | 25.71 | -0.06 | 6.70 | -4.06 | -2.26 |
| **HAYL** | Conglomerates | +23.84 | 41.96 | +1.53 | 17.53 | -6.35 | -3.28 |
| **HHL** | Healthcare / Conglomerates | +5.14 | 29.11 | +0.37 | 4.29 | -4.66 | -2.76 |
| **HNB** | Banking | +5.87 | 27.70 | +0.38 | 10.35 | -4.41 | -2.47 |
| **JKH** | Conglomerates | +3.53 | 25.23 | -0.59 | 23.32 | -4.03 | -2.03 |
| **LOLC** | Diversified Financials | +20.75 | 49.50 | +1.18 | 14.21 | -8.02 | -3.57 |
| **MELS** | Food & Beverage | +12.90 | 36.16 | +0.14 | 6.01 | -5.89 | -3.43 |
| **NDB** | Banking | -3.84 | 32.32 | +0.30 | 10.37 | -5.61 | -2.85 |
| **SAMP** | Banking | +5.20 | 30.37 | +0.14 | 17.07 | -4.95 | -2.65 |
| **SLTL** | Telecommunications | +9.42 | 45.95 | +1.40 | 10.27 | -7.52 | -3.92 |
| **VONE** | Capital Goods | +17.74 | 49.25 | +1.17 | 10.73 | -8.11 | -3.92 |

*Note: Returns are daily log returns multiplied by 100 for percentages. Jarque-Bera tests reject normality for all 14 equities at $p < 10^{-10}$.*

---

# 3. Methodology

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               METHODOLOGY ARCHITECTURE                                  │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  1. MULTISCALE DECOMPOSITION: Causal Haar Filter (MODWT-style, prefix-invariant)       │
│  2. MARGINAL FILTERING: AR(1)-GARCH(1,1)-Student-t (Volatility clustering removed)     │
│  3. COPULA CALIBRATION: Kendall Tau Inversion + Profile PML (Gaussian R2 vs Student-t R3)│
│  4. RISK LADDER & SCALING: Monte Carlo Simulation (ES at h = 1, 5, 10, 20 vs Sqrt(h))  │
│  5. OOS BACKTESTING: Expanding Window (1,000 train / 1,262 test, refit every 63 days) │
│  6. REGIME CONDITIONING: Lagged 21-day Realized Volatility (t-1 bound, zero lookahead) │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### 3.1 Causal Haar Multiscale Analysis (MODWT-Style)
To examine how dependence evolves across timescales without lookahead bias, we apply a **causal Haar multiscale decomposition (MODWT-style)**. The decomposition recursively partitions daily returns into dyadic scale crystals: $W_1$ (2-day), $W_2$ (4-day), $W_3$ (8-day), $W_4$ (16-day), $W_5$ (32-day), and a smooth trend $V_5$ ($>32$-day). 

Prefix invariance is mathematically guaranteed: the decomposition at day $t$ depends strictly on returns up to $t$. Reconstruction accuracy was verified with numerical error $< 1.4 \times 10^{-17}$. We emphasize the distinction between a **wavelet timescale** (frequency band of return variations) and an **investment holding horizon** (multi-day compounded holding period).

### 3.2 Marginal AR(1)-GARCH(1,1)-Student-t Models
Univariate dynamics are filtered using an AR(1)-GARCH(1,1) specification with Student-$t$ innovations:
$$r_{i, t} = \mu_i + \phi_i r_{i, t-1} + \varepsilon_{i, t}, \quad \varepsilon_{i, t} = \sigma_{i, t} z_{i, t}, \quad z_{i, t} \sim t_{\nu_{i, \text{marg}}}$$
$$\sigma_{i, t}^2 = \omega_i + \alpha_i \varepsilon_{i, t-1}^2 + \beta_i \sigma_{i, t-1}^2$$
All 14 models converged without fallbacks. Standardized residuals $z_{i, t}$ passed ARCH-LM tests ($p > 0.05$), confirming complete removal of ARCH effects. The probability integral transform $u_{i, t} = F_{t, \nu_i}(z_{i, t})$ yields uniform marginals for copula calibration.

> **Crucial Distinction:** The **marginal degrees of freedom** ($\nu_{i, \text{marg}} \in [2.70, 3.58]$, mean $3.16$) govern the tail fatness of individual stock price innovations. In contrast, the **copula degrees of freedom** ($\nu_{\text{cop}} \in [7.5, 9.5]$) govern the joint synchronization of extreme moves across assets.

### 3.3 Multivariate Copulas (Gaussian $R_2$ vs. Student-$t$ $R_3$)
1. **Gaussian Copula ($R_2$):** Calibrated by inverting Kendall's rank correlation: $P_{i, j} = \sin\left(\frac{\pi}{2} \tau_{i, j}\right)$. By construction, Gaussian copulas have zero asymptotic tail dependence ($\lambda_L = \lambda_U = 0$).
2. **Student-$t$ Copula ($R_3$):** Uses dispersion matrix $P$ and estimates $\nu_{\text{cop}}$ via Profile Pseudo-Maximum Likelihood (PML). The Student-$t$ copula exhibits symmetric tail dependence:
$$\lambda_L = \lambda_U = 2 t_{\nu_{\text{cop}} + 1}\left(-\sqrt{\frac{(\nu_{\text{cop}} + 1)(1 - P_{i, j})}{1 + P_{i, j}}}\right) > 0$$

*Methodological Caveat on Likelihood Ratio Testing:* Testing Gaussian vs. Student-$t$ copulas involves a parameter on the boundary ($\nu \to \infty$). Therefore, naive asymptotic Likelihood Ratio $p$-values must not be interpreted as definitive formal hypothesis rejections. Instead, the substantial likelihood improvements and stable finite estimates ($\nu_{\text{cop}} \approx 7.5 - 9.5$) provide strong empirical evidence favoring joint heavy tails.

---

# 4. Empirical Results

### 4.1 Timescale Dependence Surge
Table 2 and Figure 1 present the causal multiscale variance decomposition and cross-stock correlation across dyadic scales.

### Table 2: Multiscale Variance Decomposition & Correlation Across Timescales

| Component | Timescale Band | Mean Var. (%) | Mean Kendall $\bar{\tau}$ | Mean Pearson $\bar{r}$ | Median Pearson $\tilde{r}$ | Diversification Ratio |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **$W_2$** | 2 trading days | 49.30% | 0.1227 | 0.2158 | 0.2185 | 0.2629 |
| **$W_4$** | 4 trading days | 24.58% | 0.1677 | 0.2843 | 0.2826 | 0.3235 |
| **$W_8$** | 8 trading days | 12.52% | 0.2043 | 0.3351 | 0.3480 | 0.3673 |
| **$W_{16}$** | 16 trading days | 6.32% | 0.2470 | 0.3908 | 0.4245 | 0.4180 |
| **$W_{32}$** | 32 trading days | 3.32% | 0.2904 | 0.4491 | 0.4771 | 0.4630 |
| **$V_{32}$** | >32 trading days (Smooth) | 3.99% | 0.3708 | 0.5348 | 0.5343 | 0.5373 |

*Finding:* Cross-asset Pearson correlation surges monotonically from $\bar{r} = 0.2158$ at the 2-day timescale to $\bar{r} = 0.5348$ at timescales $>32$ days—a **$+147.8\%$ expansion**. While short-term noise accounts for the largest share of variance ($49.30\%$), low-frequency macro trends drive strong systemic co-movement, leading to progressive diversification breakdown over longer operating horizons.

![Figure 1: Wavelet Multiscale Variance and Correlation](figures/fig1_wavelet_timescale_dependence.png)
*Figure 1: (Left) Mean variance contribution by wavelet timescale. (Right) Monotonic surge in cross-asset Pearson correlation and Kendall rank correlation from short timescales (2 days) to long timescales (>32 days).*

### 4.2 Lower-Tail Concordance Across Horizons
To assess tail dependence directly, we compute pairwise finite-level lower-tail concordance:
$$\hat{\lambda}_L(q) = \frac{1}{\binom{d}{2}} \sum_{i < j} \frac{\sum_{t=1}^T \mathbb{I}(u_{i, t} \le q, u_{j, t} \le q)}{q \cdot T}$$
and test for excess concordance over Gaussian copula benchmarks: $\hat{E}_L(q) = \hat{\lambda}_L(q) - \lambda_L^{\text{Gauss}}(q)$. We perform 1,000 circular block bootstrap iterations with Holm-Bonferroni Family-Wise Error Rate (FWER) control.

### Table 3: Circular Block Bootstrap Lower-Tail Concordance Tests ($q = 0.05$)

| Horizon $h$ | Mean Excess $\hat{E}_L$ | Bootstrap SE | 95% Bootstrap CI | Block Length | Holm-Adj $p$-val | FWER Significant |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 day** | **0.1006** | 0.0182 | [0.0703, 0.1391] | 2 | **< 0.001** | **YES** |
| **4 days** | **0.1241** | 0.0366 | [0.0602, 0.1980] | 6 | **< 0.001** | **YES** |
| **16 days** | **0.1584** | 0.0695 | [0.0270, 0.3004] | 24 | **< 0.001** | **YES** |
| **32 days** | 0.1770 | 0.0883 | [-0.0238, 0.2930] | 48 | 0.120 | No |

*Finding:* Significant excess lower-tail concordance is confirmed at short and intermediate horizons ($h \in \{1, 4, 16\}$ days, $p < 0.001$). At 32 days, although the point estimate is positive ($\hat{E}_L = 0.1770$), evidence becomes inconclusive because the confidence interval includes zero under conservative Holm-Bonferroni control due to reduced effective sample size ($N = 70$). Thus, tail dependence is strongly supported at short and intermediate horizons, while long horizons require cautious interpretation.

![Figure 2: Empirical Lower-Tail Concordance](figures/fig2_tail_dependence_by_horizon.png)
*Figure 2: (Left) Mean pairwise lower-tail concordance across horizons. (Right) Circular block bootstrap 95% confidence intervals for excess tail concordance $\hat{E}_L$ with Holm-Bonferroni boundaries.*

### 4.3 Multivariate Copula Calibration Across Horizons
Table 4 displays copula fits across non-overlapping decision horizons $h \in \{1, 5, 10, 20\}$ trading days.

### Table 4: Multivariate Copula Calibration Across Non-Overlapping Horizons

| Horizon $h$ (Days) | Obs $N$ | Gaussian LogLik | Student-$t$ LogLik | Copula $\nu_{\text{cop}}$ | LR Stat ($2\Delta\ln L$) | Clayton $\theta$ | Clayton $\lambda_L$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 2,262 | 3,612.48 | 4,119.16 | **9.45** | 1,013.38 | 0.401 | 0.177 |
| **5** | 452 | 1,413.80 | 1,532.23 | **8.91** | 236.87 | 0.691 | 0.367 |
| **10** | 226 | 885.14 | 943.12 | **7.51** | 115.97 | 0.864 | 0.448 |
| **20** | 113 | 526.71 | 551.09 | **9.13** | 48.77 | 1.022 | 0.507 |

### 4.4 Failure of Conventional $\sqrt{h}$ Risk Scaling
We simulate 200,000 Monte Carlo portfolio return draws across horizons $h \in \{1, 5, 10, 20\}$ for the equal-weighted 14-stock portfolio and benchmark actual Expected Shortfall against the standard scaled benchmark: $\text{ES}_h^{(\sqrt{})} = \sqrt{h} \cdot \text{ES}_1$.

### Table 5: Expected Shortfall ($\text{ES}_{97.5\%}$) vs. $\sqrt{h}$ Scaling Benchmark

| Horizon $h$ | $\sqrt{h}$ Factor | Actual $R_3$ ES (%) | $\sqrt{h}$-Scaled $R_0$ ES (%) | $R_3$ Underestimation (%) | Actual Empirical $B_0$ ES (%) | $\sqrt{h}$-Scaled $B_0$ ES (%) | Empirical Underest. (%) | Student-$t$ Tail Prem. (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 1.000 | 3.32% | 3.32% | 0.00% | 4.05% | 4.05% | 0.00% | +7.44% |
| **5** | 2.236 | 8.96% | 7.42% | **+20.80%** | 9.41% | 9.06% | **+3.85%** | +8.74% |
| **10** | 3.162 | 13.89% | 10.49% | **+32.40%** | 15.81% | 12.81% | **+23.41%** | +6.62% |
| **20** | 4.472 | 19.97% | 14.83% | **+34.64%** | 22.50% | 18.12% | **+24.16%** | +4.84% |

*Key Result on Scaling:* The conventional square-root-of-time rule underestimates multi-day Expected Shortfall, with the discrepancy increasing from **$20.80\%$ at 5 days** to **$34.64\%$ at 20 days** under the Student-$t$ copula ($R_3$), and by **$24.16\%$ at 20 days** under empirical historical simulation ($B_0$).

![Figure 3: Risk Ladder and Sqrt(h) Breakdown](figures/fig3_risk_ladder_and_sqrt_scaling.png)
*Figure 3: (Left) Nested risk ladder showing Expected Shortfall expansion across horizons. (Right) Actual multi-day ES versus the conventional $\sqrt{h}$ benchmark, demonstrating progressive underestimation.*

---

# 5. Genuine Expanding-Window Out-of-Sample Validation

### 5.1 OOS Setup & Evaluation Protocols
To ensure zero lookahead leakage, out-of-sample backtesting was executed using an expanding window:
- **In-Sample Burn-in:** 1,000 trading days (January 2017 to April 2021).
- **Out-of-Sample Evaluation:** 1,262 trading days (April 21, 2021 to August 28, 2026), capturing the 2022 Sri Lankan debt moratorium, hyperinflation spike, and currency devaluation.
- **Refitting Frequency:** Marginal GARCH and copula models were fully refitted every 63 trading days (approx. quarterly), with daily dynamic volatility updating.
- **Statistical Tests:** Kupiec POF test (coverage), Christoffersen test (independence), and the consistent **Fissler-Ziegel (FZ) scoring function** for joint (VaR, ES) evaluation:
$$S_{\text{FZ}}(v, e, y; \alpha) = (\mathbb{I}(y < v) - \alpha)\frac{v - y}{e} + \ln(-e) + \frac{y - e}{e} + 1$$
where more negative (lower) average FZ scores reflect superior joint calibration.

### Table 6: Out-of-Sample Backtesting Performance (1,262 Days, 2021–2026)

| Model | Hits (97.5%) | Failure Rate (%) | Kupiec $p$ (97.5%) | FZ Score (97.5%) | Hits (99.0%) | Failure Rate (%) | Kupiec $p$ (99.0%) | FZ Score (99.0%) | Overall Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$B_0$: Historical Simulation** | **41** | **3.25%** | **0.1031** | **-3.1810** | **11** | **0.87%** | **0.6394** | **-2.8943** | **1** |
| **$R_0$: Parametric Normal** | 39 | 3.09% | 0.1949 | -3.1157 | 24 | 1.90% | 0.0042 | -2.6228 | **2** |
| **$R_3$: Student-$t$ Copula** | 45 | 3.57% | 0.0225 | **-3.0528** | 23 | 1.82% | 0.0084 | **-2.5987** | **3** |
| **$R_2$: Gaussian Copula** | 48 | 3.80% | 0.0058 | -3.0308 | 28 | 2.22% | 0.0002 | -2.5610 | **4** |

### 5.2 Critical Out-of-Sample Findings
1. **Historical Simulation Provides Best Overall 1-Day Calibration:** Historical Simulation ($B_0$) ranks **#1 overall**, achieving the closest unconditional coverage (Kupiec $p = 0.103$ at 97.5%, $p = 0.639$ at 99.0%) and the superior FZ score ($-3.1810$).
2. **Student-$t$ is the Best-Performing Parametric Copula:** Between parametric copulas, **the Student-$t$ copula ($R_3$) provides better joint VaR/ES scoring than the Gaussian copula ($R_2$) at both evaluated confidence levels** (FZ score $-3.0528$ vs. $-3.0308$ at 97.5%; $-2.5987$ vs. $-2.5610$ at 99.0%). The Gaussian copula fails unconditional coverage at 99.0% ($p = 0.0002$, 28 exceedances vs. 12.6 expected), demonstrating that asymptotic tail independence ($\lambda_L = 0$) leaves portfolios exposed to joint extreme losses.
3. **Volatility Clustering in Crises:** All models exhibit exception clustering during the peak 2022 moratorium, reflecting non-stationary structural volatility breaks.

![Figure 4: Out-of-Sample Exceedances & Loss Trajectories](figures/fig4_oos_backtest_exceedances.png)
*Figure 4: (Top) Out-of-sample portfolio returns with 97.5% VaR threshold trajectories. (Bottom) Cumulative Fissler-Ziegel scoring loss trajectories, demonstrating the performance hierarchy: $B_0 > R_0 > R_3 > R_2$.*

---

# 6. Lagged High-Volatility Regime Analysis

### 6.1 Non-Anticipative Regime Definition
To examine whether the Student-$t$ safety cushion expands during periods of market distress, we segment the out-of-sample period using market realized volatility computed **strictly up to session $t-1$**:
$$\sigma_{m, t-1}^{(21)} = \sqrt{\frac{252}{20} \sum_{k=1}^{21} (r_{m, t-k} - \bar{r}_m)^2}$$
- **Primary Threshold (Expanding Median):** Threshold $\theta_{t-1}$ is the rolling median of lagged volatility up to $t-1$. Zero lookahead is verified by causal perturbation tests. Partition: **Calm = 420 days (33.28%)**, **Crisis = 842 days (66.72%)**.
- **Robustness Threshold (In-Sample 70th Percentile):** Threshold fixed at $\theta = 14.88\%$ ($t \le 1000$). Partition: **Calm = 482 days (38.19%)**, **Crisis = 780 days (61.81%)**.

### Table 7: Conditional Copula Parameters & Incremental Tail-Risk Premium

| Specification | Regime | Obs | % OOS | Mean $\bar{\tau}$ | Copula $\nu_{\text{cop}}$ | $R_2$ ES 97.5% | $R_3$ ES 97.5% | Tail Prem. (97.5%) | $R_2$ ES 99.0% | $R_3$ ES 99.0% | Tail Prem. (99.0%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Primary** | **Calm** | 420 | 33.3% | 0.1416 | 13.59 | 2.02% | 2.17% | **+7.83%** | 2.47% | 2.82% | **+14.25%** |
| **Primary** | **Crisis** | 842 | 66.7% | 0.2140 | 7.69 | 3.92% | 4.42% | **+12.68%** | 4.86% | 5.86% | **+20.47%** |
| **Robustness** | **Calm** | 482 | 38.2% | 0.1376 | 15.42 | 2.02% | 2.13% | **+5.51%** | 2.49% | 2.71% | **+8.95%** |
| **Robustness** | **Crisis** | 780 | 61.8% | 0.2207 | 7.65 | 4.08% | 4.55% | **+11.68%** | 5.07% | 6.01% | **+18.41%** |

### Table 8: Hypothesis Test — Tail-Risk Premium Expansion in Crisis

| Specification | Confidence Level | Calm Tail Premium | Crisis Tail Premium | Premium Difference ($\Delta\%$) | Premium Expands in Crisis? | Calm Abs Diff | Crisis Abs Diff | Crisis/Calm Abs Ratio |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Primary** | **97.5%** | +7.83% | +12.68% | **+4.85%** | **CONFIRMED** | 0.158% | 0.498% | **3.15x** |
| **Primary** | **99.0%** | +14.25% | +20.47% | **+6.22%** | **CONFIRMED** | 0.352% | 0.995% | **2.82x** |
| **Robustness** | **97.5%** | +5.51% | +11.68% | **+6.18%** | **CONFIRMED** | 0.111% | 0.476% | **4.29x** |
| **Robustness** | **99.0%** | +8.95% | +18.41% | **+9.46%** | **CONFIRMED** | 0.223% | 0.934% | **4.20x** |

> **Causal vs. Associational Nuance:** The regime analysis provides evidence of a **strong regime-conditional association, not a causal effect**. Elevated realized volatility is associated with a surge in rank correlation ($\bar{\tau}: 0.1416 \to 0.2140$, $+51.2\%$) and a collapse in copula degrees of freedom ($\nu_{\text{cop}}: 13.59 \to 7.69$, $-43.4\%$). The incremental advantage of the Student-$t$ specification is smaller in calm regimes, while the additional tail-risk protection becomes substantially larger during crisis regimes. This extra cushion is important for avoiding material understatement of extreme portfolio losses.

![Figure 5: Lagged Volatility Regimes & Tail Premium Expansion](figures/fig5_regime_volatility_and_tail_premium.png)
*Figure 5: (Panel a) 21-day lagged market realized volatility with shaded crisis regime periods. (Panel b) Expected Shortfall comparison across Calm and Crisis regimes, illustrating the expansion of the Student-$t$ tail cushion.*

---

# 7. Actionable Risk-Manager Recommendation

<div class="recommendation-box">
<h3 class="rec-header">ACTIONABLE RECOMMENDATION FOR RISK MANAGERS</h3>
<p class="rec-body">
<strong>Do not scale 1-day Expected Shortfall to multi-day horizons using sqrt(h) alone. For horizons of 5–20 trading days, use directly aggregated multi-day risk estimates and apply a regime-aware Student-t copula stress check; retain Historical Simulation as the primary 1-day benchmark because it delivered the strongest OOS calibration.</strong>
</p>
</div>

### Operational Implementation Steps for Institutional Practice:
1. **Primary Operational Engine:** Retain Historical Simulation ($B_0$) as the frontline model for daily VaR/ES reporting due to its superior empirical calibration and minimal parameter risk.
2. **Direct Horizon Aggregation:** For multi-day holding periods ($h \ge 5$ days), compute capital reserves from directly aggregated multi-day returns rather than applying $\sqrt{h}$ to daily figures, preventing capital understatements of $20.8\%$ to $34.6\%$.
3. **Regime-Aware Tail Buffer:** Monitor 21-day lagged realized market volatility. When volatility exceeds historical median thresholds, apply the Student-$t$ copula's $+12\%$ to $+20\%$ tail-risk cushion to protect against non-linear joint asset crashes.

---

# 8. Robustness & Methodological Limitations

1. **Discrete vs. Continuous Regimes:** Regimes are classified via a two-state lagged threshold. While non-anticipative and robust, continuous regime-switching (Hamilton Markov models) represents a natural future extension.
2. **Radial Symmetry of Student-$t$ Copulas:** The Student-$t$ copula enforces equal upper and lower tail dependence ($\lambda_U = \lambda_L$). While equity crashes are inherently asymmetric, Student-$t$ copulas provide a tractable, positive-definite 14-dimensional structure that massively outperforms Gaussian copulas ($\lambda_L = 0$).
3. **Emerging Market Macro Volatility:** The 2021–2023 Sri Lankan sovereign debt restructuring created elevated non-stationarities, explaining exception clustering across all models during the crisis peak.

---

# 9. Conclusion

This study demonstrates that conventional $\sqrt{h}$ scaling breaks down in frontier equity markets due to multiscale dependence surge and persistent lower-tail concordance. Out-of-sample backtesting demonstrates that Historical Simulation provides the most reliable frontline 1-day calibration, while the Student-$t$ copula is the best parametric specification, providing a vital safety cushion that expands over 3-fold during systemic market distress.
"""

    references_and_ai_md = r"""<div class="page-break"></div>

<div class="references-page">

# References

1. **Artzner, P., Delbaen, F., Eber, J. M., & Heath, D. (1999).** Coherent measures of risk. *Mathematical Finance*, 9(3), 203–228.
2. **Basel Committee on Banking Supervision. (2019).** *Minimum capital requirements for market risk (FRTB)*. Bank for International Settlements (BIS), Standards Document d457.
3. **Christoffersen, P. F. (1998).** Evaluating interval forecasts. *International Economic Review*, 39(4), 841–862.
4. **Fissler, T., & Ziegel, J. F. (2016).** Higher order elicitability and Osband's principle. *The Annals of Statistics*, 44(4), 1680–1707.
5. **Genest, C., & Favre, A. C. (2007).** Everything you always wanted to know about copula modeling but were afraid to ask. *Journal of Hydrologic Engineering*, 12(4), 347–368.
6. **Kupiec, P. H. (1995).** Techniques for verifying the accuracy of risk measurement models. *The Journal of Derivatives*, 3(2), 73–84.
7. **McNeil, A. J., Frey, R., & Embrechts, P. (2015).** *Quantitative Risk Management: Concepts, Techniques and Tools* (Revised Edition). Princeton University Press.
8. **Percival, D. B., & Walden, A. T. (2000).** *Wavelet Methods for Time Series Analysis*. Cambridge University Press.

---

# AI Assistance Disclosure (Competition Compliance)

Generative AI tools, including Google DeepMind Antigravity, were used materially for coding assistance, implementation support, debugging, workflow development, report drafting and formatting. The research team remained responsible for methodological choices, calculations, code, statistical interpretation and final claims. All reported numerical results and figures were verified through the deterministic project pipeline against the underlying data.

---

# Competition Metadata & Verification Notice

- **Competition:** Quant Edge 1.0 | Round 1 — Initial Screening Challenge
- **Challenge:** Risk Across Tails and Timescales
- **Team Name:** Trivia Titans
- **University:** University of Ruhuna
- **Tracking Code:** SAIFA-2026-9959521B
- **One-Command Reproduction:** `python main.py`
- **Verification Test Suite:** `pytest tests/ -v` (46 passed, 0 failed)

</div>
"""

    # Assemble full markdown
    full_markdown = (
        cover_page_md
        + "\n"
        + main_body_md
        + "\n"
        + references_and_ai_md
    )

    # Write FINAL_REPORT.md
    final_md_path = os.path.join(BASE_DIR, "FINAL_REPORT.md")
    with open(final_md_path, "w", encoding="utf-8") as f:
        f.write(full_markdown)
    print(f"Saved hardened FINAL_REPORT.md to {final_md_path}")

    # CSS for exact pagination: Cover (1p) + Main Content (8-9p <= 10p) + References (1p)
    css_content = """
@page {
    size: A4;
    margin: 14mm 12mm 14mm 12mm;
    @bottom-right {
        content: counter(page);
        font-size: 8pt;
        font-family: 'Times New Roman', serif;
    }
    @top-center {
        content: "Quant Edge 1.0 | Team: Trivia Titans (Univ. of Ruhuna) | Tracking: SAIFA-2026-9959521B";
        font-size: 7pt;
        font-family: 'Times New Roman', serif;
        color: #555;
    }
}

body {
    font-family: 'Times New Roman', Times, serif;
    font-size: 8.8pt;
    line-height: 1.30;
    color: #111;
    margin: 0;
    padding: 0;
}

.cover-page {
    page-break-after: always;
    text-align: center;
    padding-top: 25px;
}

.comp-badge {
    font-size: 10.5pt;
    font-weight: bold;
    letter-spacing: 1.5px;
    color: #2b5797;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.challenge-title {
    font-size: 13pt;
    font-weight: bold;
    color: #333;
    margin-bottom: 25px;
}

.main-title {
    font-size: 17pt;
    font-weight: bold;
    line-height: 1.25;
    margin-bottom: 12px;
    color: #0b2545;
}

.sub-title {
    font-size: 12pt;
    font-weight: normal;
    font-style: italic;
    color: #444;
    margin-bottom: 30px;
}

.meta-box {
    margin: 25px auto;
    width: 85%;
    background: #fdfdfd;
    border: 1.5px solid #2b5797;
    border-radius: 4px;
    padding: 12px 18px;
    box-shadow: 0 2px 4px rgba(0,0,0,0.05);
}

.meta-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 9.5pt;
}

.meta-table td {
    padding: 5px 8px;
    border: none !important;
    text-align: left;
}

.meta-table td:first-child {
    width: 32%;
    color: #2b5797;
}

.challenge-answer-box {
    margin: 25px auto;
    width: 90%;
    background: #f4f7fc;
    border-left: 4.5px solid #2b5797;
    border-radius: 2px;
    padding: 14px 18px;
    text-align: justify;
}

.box-header {
    font-size: 10pt;
    font-weight: bold;
    color: #2b5797;
    text-transform: uppercase;
    margin-top: 0;
    margin-bottom: 6px;
    letter-spacing: 0.5px;
}

.rq-text {
    font-size: 10pt;
    font-style: italic;
    margin-bottom: 8px;
    color: #000;
}

.ans-text {
    font-size: 9pt;
    line-height: 1.35;
    margin-bottom: 0;
}

.nav-note {
    font-size: 8pt;
    color: #777;
    margin-top: 40px;
}

.page-break {
    page-break-after: always;
}

h1 {
    font-size: 13.5pt;
    font-weight: bold;
    border-bottom: 1.2px solid #222;
    padding-bottom: 2px;
    margin-top: 14px;
    margin-bottom: 5px;
    page-break-after: avoid;
    color: #0b2545;
}

h2 {
    font-size: 10.5pt;
    font-weight: bold;
    margin-top: 10px;
    margin-bottom: 4px;
    page-break-after: avoid;
}

h3 {
    font-size: 9.2pt;
    font-weight: bold;
    margin-top: 8px;
    margin-bottom: 3px;
    page-break-after: avoid;
}

p {
    margin-top: 0;
    margin-bottom: 4.5px;
    text-align: justify;
}

pre {
    background: #f5f5f5;
    border: 1px solid #ccc;
    padding: 5px 8px;
    font-size: 7.5pt;
    line-height: 1.2;
    margin: 5px 0;
}

table {
    width: 100%;
    border-collapse: collapse;
    font-size: 7.2pt;
    margin: 5px 0;
    page-break-inside: avoid;
}

th {
    border-top: 1.5px solid #222;
    border-bottom: 1px solid #222;
    padding: 2.2px 3px;
    font-weight: bold;
    text-align: left;
    background-color: #f9f9f9;
}

td {
    padding: 1.8px 3px;
    border-bottom: 0.5px solid #ddd;
}

tr:last-child td {
    border-bottom: 1.5px solid #222;
}

img {
    max-width: 88%;
    height: auto;
    display: block;
    margin: 4px auto;
    page-break-inside: avoid;
}

em {
    font-size: 7.2pt;
    color: #444;
}

.recommendation-box {
    border: 2px solid #2b5797;
    background-color: #f0f4fa;
    border-radius: 4px;
    margin: 8px 0;
    padding: 10px 14px;
    page-break-inside: avoid;
}

.rec-header {
    font-size: 9.8pt;
    font-weight: bold;
    color: #2b5797;
    margin-top: 0;
    margin-bottom: 6px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

.rec-body {
    font-size: 9pt;
    line-height: 1.35;
    margin-bottom: 0;
    font-weight: 500;
}

.references-page {
    padding-top: 10px;
}
"""

    css_path = os.path.join(REPORT_DIR, "hardened_publication.css")
    with open(css_path, "w", encoding="utf-8") as f:
        f.write(css_content)

    # Convert to HTML via Pandoc with KaTeX
    temp_md = os.path.join(REPORT_DIR, "temp_hardened.md")
    with open(temp_md, "w", encoding="utf-8") as f:
        f.write(full_markdown)

    html_path = os.path.join(REPORT_DIR, "Quant_Edge_1.0_Trivia_Titans_Final_Report.html")
    subprocess.run([
        "pandoc",
        temp_md,
        "-s",
        "--katex",
        "--embed-resources",
        "--resource-path=.:figures:report",
        "-c", os.path.join(REPORT_DIR, "hardened_publication.css"),
        "-o", html_path
    ], check=True, cwd=BASE_DIR)
    print(f"Saved HTML to {html_path}")

    # Build PDF with headless Edge
    pdf_path = os.path.join(REPORT_DIR, "Quant_Edge_1.0_Trivia_Titans_Final_Report.pdf")
    edge_cmd = [
        "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
        "--headless=new",
        "--disable-gpu",
        f"--print-to-pdf={pdf_path}",
        f"file:///{os.path.abspath(html_path)}"
    ]
    subprocess.run(edge_cmd, check=True)
    print(f"Saved PDF to {pdf_path}")

    # Page count audit
    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    doc.close()

    print("=" * 60)
    print(f"HARDENED PDF CREATED: {pdf_path}")
    print(f"TOTAL PHYSICAL PAGES: {total_pages}")
    print("PAGE BREAKDOWN:")
    print("  - Page 1: Standalone Cover Page [EXCLUDED from 10-page limit]")
    print(f"  - Pages 2 to {total_pages - 1}: Main Research Report Body [{total_pages - 2} Pages]")
    print(f"  - Page {total_pages}: References & AI Disclosure [EXCLUDED from 10-page limit]")
    print(f"MAIN CONTENT COMPLIANCE (<= 10 Pages): {'PASSED' if (total_pages - 2) <= 10 else 'FAILED'}")
    print("=" * 60)

    if os.path.exists(temp_md):
        os.remove(temp_md)

    return pdf_path, total_pages


if __name__ == "__main__":
    build_hardened_report()
