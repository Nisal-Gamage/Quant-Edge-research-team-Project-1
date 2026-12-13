"""
Publication-Quality Visualization Module for Multiscale and Tail Dependence Results.
"""

import os
from typing import Optional
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns

from config import FIGURES_DIR
from src.utils import setup_logger

logger = setup_logger("visualization")

# Set publication style
plt.rcParams.update({
    "font.sans-serif": "Arial",
    "font.family": "sans-serif",
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight"
})


def plot_wavelet_timescale_dependence(
    var_df: pd.DataFrame,
    dep_df: pd.DataFrame,
    out_path: Optional[str] = None
) -> str:
    """
    Generate Figure 1: Wavelet Timescale Variance Contribution & Dependence Persistence.
    """
    if out_path is None:
        out_path = os.path.join(FIGURES_DIR, "fig1_wavelet_timescale_dependence.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)

    # Panel A: Average Multiscale Variance Contribution
    scales = ["W_2", "W_4", "W_8", "W_16", "W_32", "V_32"]
    scale_labels = ["2d Detail\n(W2)", "4d Detail\n(W4)", "8d Detail\n(W8)", "16d Detail\n(W16)", "32d Detail\n(W32)", ">32d Trend\n(V32)"]

    mean_row = var_df[var_df["Ticker"] == "UNIVERSE_MEAN"].iloc[0]
    pct_vars = [mean_row[f"Pct_{s}"] for s in scales]

    colors = ["#1f77b4", "#3887be", "#5197c8", "#6aa7d2", "#83b7dc", "#2ca02c"]
    bars = axes[0].bar(scale_labels, pct_vars, color=colors, edgecolor="black", linewidth=0.8, alpha=0.9)
    axes[0].set_ylabel("Variance Contribution (% of Total Return Variance)")
    axes[0].set_title("(a) Causal Multiscale Variance Decomposition (14 CSE Assets)", fontweight="bold")
    axes[0].set_ylim(0, 60)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    for bar, val in zip(bars, pct_vars):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold"
        )

    # Panel B: Dependence Persistence across Timescales
    timescale_nums = [2, 4, 8, 16, 32, 64]
    tau_vals = dep_df["Mean_Kendall_Tau"].tolist()
    pearson_vals = dep_df["Mean_Pearson_R"].tolist()
    div_ratios = dep_df["Portfolio_Diversification_Ratio"].tolist()

    line1 = axes[1].plot(timescale_nums, tau_vals, marker="o", color="#d62728", linewidth=2.0, label="Mean Kendall's Tau (Rank Concordance)")
    line2 = axes[1].plot(timescale_nums, pearson_vals, marker="s", color="#ff7f0e", linewidth=2.0, linestyle="--", label="Mean Pearson Correlation (Linear)")

    # Twin axis for diversification ratio
    ax_twin = axes[1].twinx()
    line3 = ax_twin.plot(timescale_nums, div_ratios, marker="^", color="#1f77b4", linewidth=2.0, linestyle=":", label="Equal-Weight Diversification Ratio (Var_p / Var_i)")
    ax_twin.set_ylabel("Portfolio Diversification Ratio (Higher = Lower Diversification)", color="#1f77b4")
    ax_twin.tick_params(axis="y", labelcolor="#1f77b4")
    ax_twin.set_ylim(0.1, 0.6)

    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(timescale_nums)
    axes[1].get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    axes[1].set_xlabel("Timescale Component Horizon (Trading Days)")
    axes[1].set_ylabel("Average Pairwise Dependence")
    axes[1].set_title("(b) Cross-Asset Dependence Persistence Across Timescales", fontweight="bold")
    axes[1].set_ylim(0.05, 0.65)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    # Combine legends
    lines = line1 + line2 + line3
    labels = [l.get_label() for l in lines]
    axes[1].legend(lines, labels, loc="upper left", frameon=True, framealpha=0.9)

    fig.suptitle("Quant Edge 1.0: Causal Haar Multiscale Structure of the Colombo Stock Exchange (CSE)", fontsize=13, fontweight="bold", y=1.02)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved Figure 1 to {out_path}")
    return out_path


def plot_tail_dependence_by_horizon(
    ci_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    out_path: Optional[str] = None
) -> str:
    """
    Generate Figure 2: Finite-Level Excess Lower-Tail Dependence across Investment Horizons.
    """
    if out_path is None:
        out_path = os.path.join(FIGURES_DIR, "fig2_tail_dependence_by_horizon.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)

    # Panel A: Universe-Average Excess Tail Dependence E_L(q; h) with 95% Bootstrap CIs
    q05_ci = ci_df[ci_df["Quantile_q"] == 0.05].sort_values("Horizon_Days")
    q10_ci = ci_df[ci_df["Quantile_q"] == 0.10].sort_values("Horizon_Days")

    horizons = q05_ci["Horizon_Days"].to_numpy()
    x = np.arange(len(horizons))
    width = 0.35

    # Bar with error bars
    err_05 = [
        q05_ci["Mean_Excess_E_L"] - q05_ci["CI_95_Lower"],
        q05_ci["CI_95_Upper"] - q05_ci["Mean_Excess_E_L"]
    ]
    err_10 = [
        q10_ci["Mean_Excess_E_L"] - q10_ci["CI_95_Lower"],
        q10_ci["CI_95_Upper"] - q10_ci["Mean_Excess_E_L"]
    ]

    rects1 = axes[0].bar(
        x - width / 2,
        q05_ci["Mean_Excess_E_L"],
        width,
        yerr=err_05,
        capsize=4,
        label="q = 0.05 (Primary Tail Focus)",
        color="#d62728",
        edgecolor="black",
        alpha=0.85
    )
    rects2 = axes[0].bar(
        x + width / 2,
        q10_ci["Mean_Excess_E_L"],
        width,
        yerr=err_10,
        capsize=4,
        label="q = 0.10 (Robustness Check)",
        color="#1f77b4",
        edgecolor="black",
        alpha=0.85
    )

    axes[0].axhline(0, color="black", linestyle="-", linewidth=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{h}d" for h in horizons])
    axes[0].set_xlabel("Investment Horizon (Trading Days)")
    axes[0].set_ylabel(r"Finite-Level Excess Lower-Tail Concordance $E_L(q; h)$")
    axes[0].set_title(r"(a) Average Excess Lower-Tail Dependence with 95% Bootstrap CIs", fontweight="bold")
    axes[0].set_ylim(-0.02, 0.25)
    axes[0].legend(loc="upper right", frameon=True)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    # Panel B: Boxplot of Pairwise E_L(0.05; h) for Primary Horizons h = 1, 4, 16 (and 32)
    target_horizons = [1, 2, 4, 8, 16, 32]
    box_data = [pairs_df[(pairs_df["Horizon_Days"] == h) & (pairs_df["Quantile_q"] == 0.05)]["Excess_Tail_E_L"].to_numpy() for h in target_horizons]

    box_labels = [f"{h}d" for h in target_horizons]
    boxplot_kwargs = {
        "patch_artist": True,
        "showmeans": True,
        "meanprops": {"marker": "D", "markerfacecolor": "yellow", "markeredgecolor": "black", "markersize": 5}
    }
    try:
        bp = axes[1].boxplot(box_data, tick_labels=box_labels, **boxplot_kwargs)
    except TypeError:
        bp = axes[1].boxplot(box_data, labels=box_labels, **boxplot_kwargs)

    for patch in bp["boxes"]:
        patch.set_facecolor("#ff9999")
        patch.set_alpha(0.8)

    axes[1].axhline(0, color="black", linestyle="--", linewidth=1.2, label="Gaussian Benchmark (E_L = 0)")
    axes[1].set_xlabel("Investment Horizon (Trading Days)")
    axes[1].set_ylabel(r"Pairwise Excess Lower-Tail Concordance $E_L(0.05; h)$")
    axes[1].set_title(r"(b) Cross-Sectional Distribution Across 91 CSE Asset Pairs (q = 0.05)", fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    axes[1].legend(loc="upper right", frameon=True)

    fig.suptitle("Quant Edge 1.0: Empirical Tail Dependence vs. Calibrated Gaussian Copula on CSE Universe", fontsize=13, fontweight="bold", y=1.02)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved Figure 2 to {out_path}")
    return out_path


def plot_risk_ladder_and_scaling(
    ladder_df: pd.DataFrame,
    sqrt_df: pd.DataFrame,
    out_path: Optional[str] = None
) -> str:
    """
    Generate Figure 3: Nested Risk Ladder and Evaluation of the Square-Root-of-Time Rule.
    Panel A: Expected Shortfall (ES_97.5%) across Risk Ladder Levels (B0, R1, R2, R3).
    Panel B: Model-Implied & Empirical ES vs. Conventional Sqrt(h) Scaled Benchmark.
    """
    if out_path is None:
        out_path = os.path.join(FIGURES_DIR, "fig3_risk_ladder_and_sqrt_scaling.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)

    # Filter to primary Equal-Weighted portfolio
    ew_ladder = ladder_df[ladder_df["Portfolio"] == "Equal_Weighted_14"].sort_values("Horizon_Days")
    ew_sqrt = sqrt_df[sqrt_df["Portfolio"] == "Equal_Weighted_14"].sort_values("Horizon_Days")

    horizons = ew_ladder["Horizon_Days"].to_numpy()
    x = np.arange(len(horizons))
    width = 0.18

    # Panel A: Risk Ladder ES 97.5%
    b0_es = ew_ladder["B0_Empirical_ES_975"].to_numpy() * 100.0
    r1_es = ew_ladder["R1_Indep_ES_975"].to_numpy() * 100.0
    r2_es = ew_ladder["R2_GaussCop_ES_975"].to_numpy() * 100.0
    r3_es = ew_ladder["R3_StudentTCop_ES_975"].to_numpy() * 100.0

    axes[0].bar(x - 1.5 * width, b0_es, width, label="B0: Empirical Historical", color="#7f7f7f", edgecolor="black", alpha=0.85)
    axes[0].bar(x - 0.5 * width, r1_es, width, label="R1: Independent Marginals", color="#2ca02c", edgecolor="black", alpha=0.85)
    axes[0].bar(x + 0.5 * width, r2_es, width, label="R2: Gaussian Copula", color="#1f77b4", edgecolor="black", alpha=0.85)
    axes[0].bar(x + 1.5 * width, r3_es, width, label="R3: Student-t Copula (Primary)", color="#d62728", edgecolor="black", alpha=0.85)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{h}d" for h in horizons])
    axes[0].set_xlabel("Investment Horizon (Trading Days)")
    axes[0].set_ylabel("Expected Shortfall (ES 97.5%, %)")
    axes[0].set_title("(a) Nested Risk Ladder: Portfolio ES Across Model Specifications", fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper left", frameon=True)

    # Panel B: Sqrt(h) Benchmark vs Model ES
    actual_r3 = ew_sqrt["ES975_Actual_R3"].to_numpy() * 100.0
    scaled_r0 = ew_sqrt["ES975_SqrtH_Scaled_R0"].to_numpy() * 100.0
    actual_emp = ew_sqrt["ES975_Actual_Empirical_B0"].to_numpy() * 100.0
    scaled_emp = ew_sqrt["ES975_SqrtH_Scaled_Empirical"].to_numpy() * 100.0

    axes[1].plot(horizons, actual_r3, "o-", color="#d62728", linewidth=2.0, markersize=7, label="R3: Student-t Copula ES")
    axes[1].plot(horizons, scaled_r0, "s--", color="#1f77b4", linewidth=1.8, markersize=6, label=r"R0: $\sqrt{h}$ Scaled Model Benchmark")
    axes[1].plot(horizons, actual_emp, "^-", color="#2ca02c", linewidth=2.0, markersize=7, label="B0: Actual Empirical ES")
    axes[1].plot(horizons, scaled_emp, "d--", color="#7f7f7f", linewidth=1.8, markersize=6, label=r"$\sqrt{h}$ Scaled Empirical Benchmark")

    axes[1].set_xticks(horizons)
    axes[1].set_xticklabels([f"{h}d" for h in horizons])
    axes[1].set_xlabel("Investment Horizon (Trading Days)")
    axes[1].set_ylabel("Expected Shortfall (ES 97.5%, %)")
    axes[1].set_title(r"(b) Model & Empirical Risk vs. Conventional $\sqrt{h}$ Scaling", fontweight="bold")
    axes[1].grid(linestyle="--", alpha=0.5)
    axes[1].legend(loc="upper left", frameon=True)

    fig.suptitle("Quant Edge 1.0: Multi-Horizon Portfolio Risk Ladder & Failure of Square-Root Scaling", fontsize=13, fontweight="bold", y=1.02)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved Figure 3 to {out_path}")
    return out_path


def plot_oos_backtest_exceedances(
    daily_forecasts_df: pd.DataFrame,
    out_path: Optional[str] = None
) -> str:
    """
    Generate Figure 4: Out-of-Sample VaR and Expected Shortfall Exceedance Trajectories (2021-2026).
    Panel A: Daily realized portfolio losses vs. Out-of-Sample VaR_97.5% boundaries (B0, R2, R3).
    Panel B: Cumulative VaR exceedances over time, showing crisis timing and model separation.
    """
    if out_path is None:
        out_path = os.path.join(FIGURES_DIR, "fig4_oos_backtest_exceedances.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True, constrained_layout=True)

    dates = daily_forecasts_df.index
    losses = daily_forecasts_df["Realized_Loss"] * 100.0
    var_b0 = daily_forecasts_df["VaR975_B0"] * 100.0
    var_r2 = daily_forecasts_df["VaR975_R2"] * 100.0
    var_r3 = daily_forecasts_df["VaR975_R3"] * 100.0

    # Panel A: Realized Losses vs VaR lines
    axes[0].plot(dates, losses, color="#555555", linewidth=0.7, alpha=0.6, label="Realized Daily Loss (%)")
    axes[0].plot(dates, var_b0, color="#2ca02c", linewidth=1.5, linestyle="--", label="B0: Historical VaR (97.5%)")
    axes[0].plot(dates, var_r2, color="#1f77b4", linewidth=1.5, linestyle="-.", label="R2: Gaussian Copula VaR (97.5%)")
    axes[0].plot(dates, var_r3, color="#d62728", linewidth=1.8, linestyle="-", label="R3: Student-t Copula VaR (97.5%)")

    # Highlight exceedances for R3
    hits_r3 = losses > var_r3
    if hits_r3.any():
        axes[0].scatter(dates[hits_r3], losses[hits_r3], color="black", edgecolors="red", s=25, zorder=5, label="R3 Exceedance Event")

    axes[0].set_ylabel("Daily Portfolio Loss (%)")
    axes[0].set_title("(a) Out-of-Sample Portfolio Realized Losses vs. Dynamic 97.5% VaR Boundaries (2021-2026)", fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper left", frameon=True, ncol=2)

    # Panel B: Cumulative Exceedances
    cum_b0 = np.cumsum((losses > var_b0).astype(int))
    cum_r2 = np.cumsum((losses > var_r2).astype(int))
    cum_r3 = np.cumsum((losses > var_r3).astype(int))

    # Expected trajectory: 2.5% * t
    t_steps = np.arange(1, len(dates) + 1)
    cum_expected = 0.025 * t_steps

    axes[1].plot(dates, cum_expected, "k--", linewidth=1.5, label="Theoretical Expected (2.5%)")
    axes[1].plot(dates, cum_b0, color="#2ca02c", linewidth=1.8, label=f"B0: Historical ({cum_b0.iloc[-1]} hits)")
    axes[1].plot(dates, cum_r2, color="#1f77b4", linewidth=1.8, label=f"R2: Gaussian Copula ({cum_r2.iloc[-1]} hits)")
    axes[1].plot(dates, cum_r3, color="#d62728", linewidth=2.0, label=f"R3: Student-t Copula ({cum_r3.iloc[-1]} hits)")

    axes[1].set_ylabel("Cumulative Number of Exceedances")
    axes[1].set_xlabel("Date (Out-of-Sample Evaluation Period)")
    axes[1].set_title("(b) Cumulative Exceedance Trajectories Across Competing Models", fontweight="bold")
    axes[1].grid(linestyle="--", alpha=0.5)
    axes[1].legend(loc="upper left", frameon=True)

    fig.suptitle("Quant Edge 1.0: Genuine Out-of-Sample VaR Validation & Crisis Stress Testing", fontsize=13, fontweight="bold", y=1.02)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved Figure 4 to {out_path}")
    return out_path


def plot_regime_volatility_and_tail_premium(
    daily_returns: pd.DataFrame,
    regimes_series: pd.Series,
    regime_metrics_df: pd.DataFrame,
    initial_window: int = 1000,
    out_path: Optional[str] = None
) -> str:
    """
    Generate Figure 5: Lagged High-Volatility Regime Dynamics and Tail-Risk Premium Expansion.
    Panel A: Lagged market realized volatility (t-1) with regime partition shading (Calm vs Crisis).
    Panel B: Comparison of Gaussian vs Student-t Expected Shortfall and Tail Premium in Calm vs Crisis.
    """
    if out_path is None:
        out_path = os.path.join(FIGURES_DIR, "fig5_regime_volatility_and_tail_premium.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    from src.regime import compute_lagged_market_realized_volatility
    vol_lagged, _ = compute_lagged_market_realized_volatility(daily_returns, window=21)

    oos_dates = daily_returns.index[initial_window:]
    oos_vol = vol_lagged.iloc[initial_window:] * 100.0  # Percentage
    oos_regimes = regimes_series.iloc[initial_window:]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)

    # Panel A: Time series of lagged realized volatility with Crisis shading
    axes[0].plot(oos_dates, oos_vol, color="#1f77b4", linewidth=1.2, label="Lagged Realized Volatility (21d, t-1)")
    
    # Shade Crisis periods
    is_crisis = (oos_regimes == "Crisis").to_numpy()
    axes[0].fill_between(
        oos_dates,
        0,
        oos_vol.max() * 1.05,
        where=is_crisis,
        color="#ff7f0e",
        alpha=0.25,
        label="High-Volatility / Crisis Regime"
    )

    axes[0].set_ylabel("Annualized Realized Volatility (%)")
    axes[0].set_xlabel("Date (Out-of-Sample Period 2021-2026)")
    axes[0].set_title(r"(a) Lagged Market Volatility $\sigma_{m, t-1}$ and Crisis Classification", fontweight="bold")
    axes[0].set_ylim(0, oos_vol.max() * 1.05)
    axes[0].grid(linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper left", frameon=True)

    # Panel B: Tail Risk Comparison in Calm vs Crisis
    prim_metrics = regime_metrics_df[regime_metrics_df["Specification"] == "Primary (Expanding Median)"]
    calm_row = prim_metrics[prim_metrics["Regime"] == "Calm"].iloc[0]
    crisis_row = prim_metrics[prim_metrics["Regime"] == "Crisis"].iloc[0]

    categories = ["Calm (ES 97.5%)", "Crisis (ES 97.5%)", "Calm (ES 99.0%)", "Crisis (ES 99.0%)"]
    x = np.arange(len(categories))
    width = 0.35

    es_gauss = [
        calm_row["R2_GaussCop_ES_975"] * 100.0,
        crisis_row["R2_GaussCop_ES_975"] * 100.0,
        calm_row["R2_GaussCop_ES_990"] * 100.0,
        crisis_row["R2_GaussCop_ES_990"] * 100.0
    ]
    es_t = [
        calm_row["R3_StudentTCop_ES_975"] * 100.0,
        crisis_row["R3_StudentTCop_ES_975"] * 100.0,
        calm_row["R3_StudentTCop_ES_990"] * 100.0,
        crisis_row["R3_StudentTCop_ES_990"] * 100.0
    ]

    rects1 = axes[1].bar(x - width / 2, es_gauss, width, label="R2: Gaussian Copula", color="#1f77b4", edgecolor="black", alpha=0.85)
    rects2 = axes[1].bar(x + width / 2, es_t, width, label="R3: Student-t Copula (Primary)", color="#d62728", edgecolor="black", alpha=0.85)

    # Annotate Tail Premiums above bars
    premiums = [
        calm_row["Tail_Premium_ES975_Pct"],
        crisis_row["Tail_Premium_ES975_Pct"],
        calm_row["Tail_Premium_ES990_Pct"],
        crisis_row["Tail_Premium_ES990_Pct"]
    ]
    for i, p in enumerate(premiums):
        max_h = max(es_gauss[i], es_t[i])
        axes[1].text(x[i], max_h + 0.12, f"+{p:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#d62728")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(categories, rotation=15, ha="right")
    axes[1].set_ylabel("Expected Shortfall (ES, %)")
    axes[1].set_title("(b) Expected Shortfall & Tail-Risk Premium Expansion in Crisis", fontweight="bold")
    axes[1].set_ylim(0, max(es_t) * 1.20)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    axes[1].legend(loc="upper left", frameon=True)

    fig.suptitle("Quant Edge 1.0: Stage 18 Lagged High-Volatility Regime Analysis & Tail-Risk Premium", fontsize=13, fontweight="bold", y=1.02)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved Figure 5 to {out_path}")
    return out_path
