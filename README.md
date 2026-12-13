# Quant Edge 1.0: Multiscale Dependence, Copula Tail Risk, and Horizon Scaling Breakdown in Frontier Equities

**An Empirical Investigation of the Colombo Stock Exchange (2017–2026)**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Tests Passing](https://img.shields.io/badge/pytest-46%20passed-brightgreen.svg)](tests/)
[![Reproducibility](https://img.shields.io/badge/reproducible-100%25-success.svg)](FINAL_REPRODUCIBILITY_REPORT.md)
[![Report Length](https://img.shields.io/badge/pages-8%20pages%20(max%2010)-blueviolet.svg)](report/Quant_Edge_1.0_Trivia_Titans_Final_Report.pdf)

---

## 1. Project Overview & Official Competition Metadata

This repository contains the complete, production-grade, deterministic implementation for **Quant Edge 1.0 — Round 1: Initial Screening Challenge**, investigating the breakdown of conventional square-root-of-time ($\sqrt{h}$) risk scaling across multiple tails, timescales, and volatility regimes for the 14 core equities of the Colombo Stock Exchange (CSE) from 2017 to 2026 (2,262 trading days).

### Official Competition Details:
- **Competition:** Quant Edge 1.0 | Round 1 — Initial Screening Challenge
- **Challenge:** Risk Across Tails and Timescales
- **Team Name:** Trivia Titans
- **University:** University of Ruhuna
- **Tracking Code:** SAIFA-2026-9959521B
- **Submission Deadline:** 7 October 2026, 23:59 Sri Lanka Time
- **Final Report:** [Quant_Edge_1.0_Trivia_Titans_Final_Report.pdf](report/Quant_Edge_1.0_Trivia_Titans_Final_Report.pdf) (8 physical pages: 1 cover + 6 main body + 1 references; strictly compliant with $\le 10$ pages)

---

## 2. Official Challenge Question & Direct Empirical Answer

> **Challenge Question:**
> *"Does tail dependence change with the investment horizon, and what does ignoring this do to a portfolio's measured risk?"*

### Direct Empirical Findings:
1. **Timescale Surge:** Cross-asset dependence surges monotonically across timescales. Mean cross-stock Pearson correlation expands from $\bar{r} = 0.2158$ at the 2-day timescale ($W_2$) to $\bar{r} = 0.5348$ at timescales $>32$ days ($V_{32}$)—a **$+147.8\%$ expansion**—eroding multi-asset diversification over longer operating horizons.
2. **Lower-Tail Concordance Across Horizons:** Statistically significant excess lower-tail concordance over Gaussian copula benchmarks is confirmed at 1-, 4-, and 16-day horizons ($p < 0.001$, circular block bootstrap with Holm-Bonferroni FWER control), while evidence at 32 days is inconclusive ($p = 0.120$, CI $[-0.0238, 0.2930]$) because of reduced effective sample size ($N = 70$).
3. **Severe $\sqrt{h}$ Underestimation:** The conventional square-root-of-time scaling heuristic severely underestimates multi-day Expected Shortfall ($\text{ES}_{97.5\%}$), with the underestimation expanding from **$20.80\%$ at 5 days** to **$32.40\%$ at 10 days** and **$34.64\%$ at 20 days** under the Student-$t$ copula ($R_3$), and by **$24.16\%$ at 20 days** under empirical historical simulation ($B_0$).
4. **Out-of-Sample Model Calibration Hierarchy (1,262-day expanding window, 2021–2026):**
   - **Historical Simulation ($B_0$)** delivered the **best overall 1-day OOS calibration** (Rank 1, Kupiec $p = 0.1031$ at 97.5%, $p = 0.6394$ at 99.0%, Fissler-Ziegel score $-3.1810$).
   - The **Student-$t$ Copula ($R_3$)** was the **best-performing parametric copula model** (Rank 3, FZ score $-3.0528$), providing better joint VaR/ES scoring than the Gaussian copula ($R_2$, Rank 4, FZ score $-3.0308$) at both evaluated confidence levels (97.5% and 99.0%). The Gaussian copula failed unconditional coverage at 99.0% ($p = 0.0002$, 28 exceedances vs. 12.6 expected).
5. **Lagged High-Volatility Regime Association:** Segmenting the out-of-sample period using market realized volatility up to $t-1$ (strictly zero lookahead) demonstrates that the Student-$t$ copula's incremental tail-risk premium expands from $+7.83\%$ in Calm regimes to $+12.68\%$ in Crisis regimes at 97.5% ($3.15\times$ larger absolute cushion) and from $+14.25\%$ in Calm to $+20.47\%$ in Crisis at 99.0% ($2.82\times$ larger absolute cushion). This reflects a strong regime-conditional association, not a causal claim.

---

## 3. Actionable Recommendation for Institutional Risk Managers

```
========================================================================================
ACTIONABLE RECOMMENDATION FOR RISK MANAGERS:
Do not scale 1-day Expected Shortfall to multi-day horizons using sqrt(h) alone.
For horizons of 5–20 trading days, use directly aggregated multi-day risk estimates
and apply a regime-aware Student-t copula stress check; retain Historical Simulation
as the primary 1-day benchmark because it delivered the strongest OOS calibration.
========================================================================================
```

### Operational Protocol:
1. **Daily Operational Reporting:** Retain Historical Simulation ($B_0$) as the frontline engine for daily VaR/ES regulatory monitoring due to its superior empirical calibration and minimal parameter risk.
2. **Multi-Day Horizon Sizing:** For multi-day holding periods ($h \ge 5$ days), compute capital reserves from directly aggregated multi-day returns rather than scaling 1-day figures by $\sqrt{h}$, avoiding systematic risk understatements of $20.8\%$ to $34.6\%$.
3. **Crisis Regime Stress Check:** Track 21-day lagged market realized volatility. When volatility exceeds historical median thresholds, apply the Student-$t$ copula's $+12\%$ to $+20\%$ tail-risk buffer to guard against extreme synchronized cross-asset drawdowns.

---

## 4. Fixed CSE Research Universe & Data Provenance

The universe comprises **14 pre-specified Colombo Stock Exchange (CSE) equities** selected to reflect the primary economic sectors of Sri Lanka without liquidity or lookahead selection bias:

| Ticker | Company Name | Sector | Common Sessions |
| :--- | :--- | :--- | :---: |
| **COMB.N0000** | Commercial Bank of Ceylon PLC | Banking | 2,262 |
| **HNB.N0000** | Hatton National Bank PLC | Banking | 2,262 |
| **SAMP.N0000** | Sampath Bank PLC | Banking | 2,262 |
| **NDB.N0000** | National Development Bank PLC | Banking | 2,262 |
| **JKH.N0000** | John Keells Holdings PLC | Diversified Conglomerates | 2,262 |
| **HAYL.N0000** | Hayleys PLC | Diversified Conglomerates | 2,262 |
| **HHL.N0000** | Hemas Holdings PLC | Diversified Conglomerates | 2,262 |
| **LOLC.N0000** | LOLC Holdings PLC | Diversified Financials | 2,262 |
| **CFIN.N0000** | Central Finance Company PLC | Diversified Financials | 2,262 |
| **CARG.N0000** | Cargills (Ceylon) PLC | Food, Beverage & Tobacco | 2,262 |
| **MELS.N0000** | Melstacorp PLC | Food, Beverage & Tobacco | 2,262 |
| **DIAL.N0000** | Dialog Axiata PLC | Telecommunications | 2,262 |
| **SLTL.N0000** | Sri Lanka Telecom PLC | Telecommunications | 2,262 |
| **VONE.N0000** | Vallibel One PLC | Capital Goods | 2,262 |

### Corporate Action Adjustments:
A forensic data audit identified 11 raw returns exceeding $\pm 25\%$. Verification against official CSE regulatory filing records confirmed 5 genuine stock subdivisions:
- **CFIN.N0000:** 2-for-1 split on 2016-07-22
- **HAYL.N0000:** 10-for-1 split on 2021-02-16 (raw drop $-90.22\%$; adjusted $-3.06\%$)
- **SAMP.N0000:** 3-for-1 split on 2021-03-23 (raw drop $-66.80\%$; adjusted $-0.23\%$)
- **JKH.N0000:** 10-for-1 split on 2024-11-06 (raw drop $-89.98\%$; adjusted $+0.24\%$)
- **HHL.N0000:** 5-for-1 split on 2025-05-07 (raw drop $-79.84\%$; adjusted $+0.61\%$)

Dual clean price series are maintained in `data/clean/` without price cliff distortion.

---

## 5. Installation & Environment Setup

### Prerequisites:
- Python 3.10, 3.11, 3.12, or 3.13
- Standard C compiler (only if compiling packages from source; wheels available for all dependencies)
- Pandoc (optional, only required if rebuilding HTML/PDF reports)
- Microsoft Edge or Chromium (optional, only required if rebuilding PDF via headless browser)

### Setup:
```bash
# Clone or unpack the repository
git clone <repo-url>
cd potfolio

# Create and activate a clean virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux / macOS:
source venv/bin/activate

# Install frozen dependencies
pip install -r requirements.txt
```

---

## 6. One-Command Master Reproduction

To execute the entire research pipeline end-to-end, regenerate all 15 authoritative result tables, and produce all 5 publication-grade figures:

```bash
python main.py
```

### Execution Details:
- **Stages Executed:** Stages 1 through 18 deterministically.
- **Monte Carlo Draws:** 200,000 portfolio return simulations per model and horizon.
- **OOS Window:** 1,262 trading days (April 2021 to August 2026), refitted every 63 days.
- **Bootstrap Iterations:** 1,000 circular block bootstrap draws with Holm-Bonferroni FWER control.
- **Runtime:** ~120–150 seconds on standard multi-core hardware.
- **Random Seed:** Deterministically seeded at `42` (configured in `config.py`).

---

## 7. Automated Test Suite Execution

Run the comprehensive 46-test verification suite covering causality, corporate actions, wavelet identities, copula stability, risk scaling, and zero-lookahead regime partitioning:

```bash
pytest tests/ -v
```

All 46 tests pass deterministically (`46 passed in ~35s`).

---

## 8. Repository Directory Structure

```
.
├── config.py                                 # Project parameters, universe, horizons, seeds
├── main.py                                   # Master execution script (Stages 1-18)
├── requirements.txt                          # Frozen dependency list
├── README.md                                 # Judge-portable documentation
├── FINAL_REPORT.md                           # Complete markdown report
├── FINAL_REPRODUCIBILITY_REPORT.md           # Reproducibility certificate and checksums
├── FINAL_HOSTILE_JUDGE_AUDIT.md              # 20-question hostile reviewer defense audit
├── AI_DISCLOSURE.md                          # Formal competition AI disclosure
│
├── data/
│   ├── raw/                                  # 14 raw CSE transaction CSV files
│   └── clean/                                # Split-adjusted prices and daily returns
│
├── src/
│   ├── data.py                               # Data audit, calendar alignment, jump detection
│   ├── corporate_actions.py                  # Stock split identification & adjustment
│   ├── returns.py                            # Multi-horizon returns & Kendall/Pearson matrices
│   ├── wavelet.py                            # Causal Haar multiscale MODWT decomposition
│   ├── horizons.py                           # Non-overlapping aggregation & effective sample sizes
│   ├── marginals.py                          # AR(1)-GARCH(1,1)-Student-t marginal modeling
│   ├── dependence.py                         # Pairwise tail concordance & circular block bootstrap
│   ├── copula.py                             # Kendall tau inversion & Profile PML Student-t
│   ├── simulation.py                         # Monte Carlo simulation, risk ladder, VaR/ES
│   ├── backtest.py                           # 1,262-day expanding OOS backtest & FZ scoring
│   ├── regime.py                             # Lagged realized volatility & zero-lookahead partitioning
│   ├── visualization.py                      # Publication figures 1 through 5
│   └── utils.py                              # Seed setting, logging, system info
│
├── tests/
│   ├── test_data.py                          # Data audit & missingness tests
│   ├── test_corporate_actions.py             # Split adjustment validation tests
│   ├── test_returns.py                       # Return panel properties tests
│   ├── test_wavelet.py                       # Wavelet reconstruction identity tests
│   ├── test_causality.py                     # Prefix invariance & zero-lookahead tests
│   ├── test_horizons.py                      # Multi-horizon non-overlapping aggregation tests
│   ├── test_marginals.py                     # GARCH convergence & residual tests
│   ├── test_tail_dependence.py               # Tail concordance & bootstrap CI tests
│   ├── test_copula.py                        # Copula positive-definiteness & PML tests
│   ├── test_simulation.py                    # Monte Carlo convergence & risk ladder tests
│   ├── test_backtest.py                      # Expanding OOS coverage & FZ scoring tests
│   └── test_regime.py                        # Lagged volatility & regime partition tests
│
├── figures/
│   ├── fig1_wavelet_timescale_dependence.png # Multiscale variance & correlation surge
│   ├── fig2_tail_dependence_by_horizon.png   # Lower-tail concordance & bootstrap CIs
│   ├── fig3_risk_ladder_and_sqrt_scaling.png # Nested risk ladder & sqrt(h) breakdown
│   ├── fig4_oos_backtest_exceedances.png     # OOS VaR exceedances & cumulative FZ loss
│   └── fig5_regime_volatility_and_tail_premium.png # Lagged volatility & regime cushion expansion
│
├── results/
│   ├── audit/                                # Audit CSVs (data_audit, jumps, corporate_actions)
│   └── tables/                               # 15 published result CSV and Markdown tables
│
├── scripts/
│   ├── build_hardened_report.py              # Compiles FINAL_REPORT.md, HTML, and 8-page PDF
│   ├── verify_and_generate_number_audit.py   # Verifies exact numerical consistency
│   └── package_release.py                    # Validates and builds submission ZIP
│
└── report/
    ├── hardened_publication.css              # Academic styling rules
    ├── Quant_Edge_1.0_Trivia_Titans_Final_Report.html # Standalone HTML with embedded resources
    └── Quant_Edge_1.0_Trivia_Titans_Final_Report.pdf  # Final 8-page competition report
```

---

## 9. Data Provenance & Public Availability

- **Source:** Historical daily transaction records from the Colombo Stock Exchange (CSE), Sri Lanka.
- **Timeframe:** January 2, 2017 to August 28, 2026 (2,262 common trading sessions).
- **Format:** CSV files in `data/raw/` containing Date, Open, High, Low, Close, Volume.
- **Corporate Action Filing Records:** CSE Official Regulatory Announcements (2016–2025) confirming stock subdivisions for CFIN (2016), HAYL (2021), SAMP (2021), JKH (2024), and HHL (2025).
- **Public Availability:** All raw data files are bundled directly in the repository under `data/raw/` to ensure immediate, offline, fully reproducible execution without third-party API dependencies or network requirements.

---

## 10. Expected Outputs & Authoritative Benchmark Results

Running `python main.py` populates `results/tables/` with the following key benchmarks:

### Key Empirical Results Summary:

| Analysis | Metric / Horizon | Primary Value | Benchmark / Comparison |
| :--- | :--- | :---: | :---: |
| **Multiscale Wavelet** | $W_2$ (2-day) vs. $V_{32}$ (>32-day) Pearson Correlation | $\bar{r} = 0.2158 \to 0.5348$ | $+147.8\%$ expansion |
| **Multiscale Wavelet** | Short-term noise variance share ($W_2$) | 49.30% | Largest variance share |
| **Tail Concordance** | Excess concordance $\hat{E}_L$ at 1, 4, 16 days | $0.1006, 0.1241, 0.1584$ | All Holm-adj $p < 0.001$ |
| **Tail Concordance** | Excess concordance $\hat{E}_L$ at 32 days | $0.1770$ | Holm-adj $p = 0.120$ (Inconclusive) |
| **Scaling Breakdown** | $R_3$ ES underestimation: 5d, 10d, 20d | **20.80%, 32.40%, 34.64%** | Baseline: $\sqrt{h} \cdot \text{ES}_1$ |
| **Scaling Breakdown** | $B_0$ ES underestimation: 5d, 10d, 20d | **3.85%, 23.41%, 24.16%** | Baseline: $\sqrt{h} \cdot \text{ES}_1$ |
| **OOS Backtest (1-Day)** | Rank 1: Historical Simulation ($B_0$) | FZ: $-3.1810$, Hits: 41 (97.5%) / 11 (99.0%) | Kupiec $p = 0.1031$ / $0.6394$ |
| **OOS Backtest (1-Day)** | Rank 2: Parametric Normal ($R_0$) | FZ: $-3.1157$, Hits: 39 (97.5%) / 24 (99.0%) | Kupiec $p = 0.1949$ / $0.0042$ |
| **OOS Backtest (1-Day)** | Rank 3: Student-$t$ Copula ($R_3$) | FZ: $-3.0528$, Hits: 45 (97.5%) / 23 (99.0%) | Best parametric copula |
| **OOS Backtest (1-Day)** | Rank 4: Gaussian Copula ($R_2$) | FZ: $-3.0308$, Hits: 48 (97.5%) / 28 (99.0%) | Fails at 99% ($p = 0.0002$) |
| **Regime Analysis** | Calm vs. Crisis Tail Premium (97.5%) | $+7.83\%$ vs. $+12.68\%$ | $\Delta = +4.85$ pp ($3.15\times$ cushion) |
| **Regime Analysis** | Calm vs. Crisis Tail Premium (99.0%) | $+14.25\%$ vs. $+20.47\%$ | $\Delta = +6.22$ pp ($2.82\times$ cushion) |

---

## 11. Reproduction Notes & Platform Support

- **Cross-Platform Compatibility:** Fully tested on Windows 11, Ubuntu Linux, and macOS. All path operations in code use `os.path.join` and portable forward-slash normalization.
- **Portability:** No machine-specific or absolute paths exist in code, configuration, or documentation.
- **Execution Time:** ~2 minutes for full pipeline execution. A fast smoke-test mode is available via `python main.py --fast` (~10 seconds).
- **Report Regeneration:** The official 8-page PDF report can be regenerated by running `python scripts/build_hardened_report.py`.

---

## 12. AI Assistance Disclosure (Competition Compliance)

Generative AI tools, including Google DeepMind Antigravity, were used materially for coding assistance, implementation support, debugging, workflow development, report drafting and formatting. The research team remained responsible for methodological choices, calculations, code, statistical interpretation and final claims. All reported numerical results and figures were verified through the deterministic project pipeline against the underlying data.

---

## 13. Verification Checklist

- [x] Maximum 10-page main report limit strictly adhered to (8 physical pages total: 1 cover + 6 main body + 1 references).
- [x] Complete Python code, ready to run out-of-the-box.
- [x] Exactly ONE command reproduces all numbers and figures: `python main.py`.
- [x] Dependency list provided (`requirements.txt`).
- [x] Bundled data provided with provenance documentation (`data/raw/`).
- [x] AI assistance formally disclosed (`AI_DISCLOSURE.md` and report back page).
- [x] 46/46 automated tests pass (`pytest tests/ -v`).
- [x] Submission ZIP $\le 25$ MB.
