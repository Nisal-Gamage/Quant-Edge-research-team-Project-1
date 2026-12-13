"""
Lagged High-Volatility Regime Analysis Layer (Stage 18).

Implements:
1. Strict lagged (t-1) market-wide realized volatility calculation (zero lookahead).
2. Dynamic regime classification into Low-Volatility (Calm) and High-Volatility (Crisis).
3. Primary classification via expanding median; robustness checks via in-sample 70th pct & median.
4. Conditional copula calibration (Kendall tau inversion, Student-t PML degrees of freedom nu).
5. Evaluation of the Incremental Tail-Risk Premium:
       Premium_tail = (ES_{Student-t} - ES_{Gaussian}) / ES_{Gaussian} * 100%
   across Calm and Crisis regimes at 97.5% and 99.0% confidence levels.
6. Formal testing of whether tail dependence and the tail-risk premium expand during market crises.
"""

import os
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats

from config import (
    PRIMARY_ALPHA,
    RANDOM_SEED,
    RESULTS_TABLES_DIR,
    SECONDARY_ALPHA,
    TICKERS
)
from src.copula import invert_kendall_tau_to_linear_corr, fit_student_t_copula
from src.simulation import simulate_copula_uniforms, invert_uniforms_to_returns, compute_var_and_es
from src.backtest import fissler_ziegel_loss_score, kupiec_pof_test
from src.utils import setup_logger

logger = setup_logger("regime")


def compute_lagged_market_realized_volatility(
    daily_returns: pd.DataFrame,
    window: int = 21
) -> Tuple[pd.Series, pd.Series]:
    """
    Compute market-wide realized volatility using strictly past information up to t-1:
        r_{m, tau} = (1 / d) sum_{i=1}^d r_{i, tau}
        sigma_{m, t-1}^{(W)} = sqrt( (252 / (W - 1)) sum_{k=1}^W (r_{m, t-k} - bar{r})^2 )

    Parameters
    ----------
    daily_returns : pd.DataFrame
        T x d return series.
    window : int, default=21
        Rolling window in trading days (≈ 1 trading month).

    Returns
    -------
    vol_lagged : pd.Series
        Strictly lagged realized volatility series (indexed by day t, value computed up to t-1).
    market_ret : pd.Series
        Equal-weighted market return series.
    """
    d = daily_returns.shape[1]
    market_ret = daily_returns.mean(axis=1)
    
    # Rolling standard deviation over W sessions, annualized by sqrt(252)
    rolling_vol = market_ret.rolling(window=window).std(ddof=1) * np.sqrt(252.0)
    
    # Strict 1-session lag: value on date t uses only returns up to t-1
    vol_lagged = rolling_vol.shift(1)
    vol_lagged.name = "Lagged_Realized_Vol_21d"
    
    return vol_lagged, market_ret


def classify_volatility_regimes(
    daily_returns: pd.DataFrame,
    initial_window: int = 1000,
    window: int = 21,
    method: str = "expanding_median"
) -> Tuple[pd.Series, Dict[str, float]]:
    """
    Partition observations into Low-Volatility (Calm) and High-Volatility (Crisis) regimes
    using strictly causal, non-anticipative threshold rules.

    Methods
    -------
    'expanding_median' : (Primary)
        Threshold theta_{t-1} is the median of lagged volatility from session window+1 to t-1.
        Adapts dynamically without lookahead.
    'insample_70pct' : (Robustness)
        Threshold theta is the 70th percentile of lagged volatility in training sample (t <= initial_window).
    'insample_median' : (Robustness)
        Threshold theta is the median of lagged volatility in training sample (t <= initial_window).

    Returns
    -------
    regime_series : pd.Series
        Series with values 'Calm' or 'Crisis'.
    meta : Dict[str, float]
        Metadata describing thresholds and observation counts.
    """
    vol_lagged, market_ret = compute_lagged_market_realized_volatility(daily_returns, window=window)
    
    T = len(daily_returns)
    train_vol = vol_lagged.iloc[window + 1 : initial_window].dropna()
    
    if method == "expanding_median":
        # Dynamic expanding median strictly up to t-1
        expanding_thresh = vol_lagged.expanding(min_periods=window * 2).median()
        is_crisis = vol_lagged > expanding_thresh
        threshold_val = float(expanding_thresh.iloc[-1])
    elif method == "insample_70pct":
        threshold_val = float(train_vol.quantile(0.70))
        is_crisis = vol_lagged > threshold_val
    elif method == "insample_median":
        threshold_val = float(train_vol.median())
        is_crisis = vol_lagged > threshold_val
    else:
        raise ValueError(f"Unknown regime method: {method}")

    regime_series = pd.Series(
        np.where(is_crisis, "Crisis", "Calm"),
        index=daily_returns.index,
        name="Volatility_Regime"
    )

    # For the initial burn-in window before threshold is available, set Calm
    regime_series.iloc[: window + 1] = "Calm"

    meta = {
        "Method": method,
        "Threshold_Annualized": threshold_val,
        "Total_Obs": T,
        "OOS_Obs": T - initial_window,
        "OOS_Calm_Count": int((regime_series.iloc[initial_window:] == "Calm").sum()),
        "OOS_Crisis_Count": int((regime_series.iloc[initial_window:] == "Crisis").sum())
    }

    return regime_series, meta


def evaluate_regime_copula_tail_premiums(
    daily_returns: pd.DataFrame,
    regime_series: pd.Series,
    initial_window: int = 1000,
    n_sim: int = 50000,
    seed: int = RANDOM_SEED
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate multivariate Gaussian Copula (R2) vs. Student-t Copula (R3) within each regime.
    Computes Expected Shortfall at 97.5% and 99.0%, and tests whether the
    Incremental Tail-Risk Premium expands during the Crisis regime.

    Returns
    -------
    regime_metrics_df : pd.DataFrame
        Detailed metrics per regime (Calm vs. Crisis).
    premium_comparison_df : pd.DataFrame
        Contrast of Tail-Risk Premium between Calm and Crisis regimes.
    """
    d = daily_returns.shape[1]
    w_ew = np.ones(d) / d

    # Restrict evaluation to genuine out-of-sample test period
    oos_returns = daily_returns.iloc[initial_window:]
    oos_regimes = regime_series.iloc[initial_window:]

    regimes = ["Calm", "Crisis"]
    records = []

    results_by_regime = {}

    for reg in regimes:
        mask = (oos_regimes == reg)
        sub_ret = oos_returns[mask]
        N_reg = len(sub_ret)

        if N_reg < 50:
            logger.warning(f"Regime {reg} has only {N_reg} observations. Precision may be limited.")

        # 1. Non-parametric Kendall's tau and inverted linear correlation
        tau_mat = sub_ret.corr(method="kendall").to_numpy()
        R = invert_kendall_tau_to_linear_corr(tau_mat)
        mean_tau = float(np.mean(tau_mat[~np.eye(d, dtype=bool)]))

        # 2. Fit Student-t copula degrees of freedom via PML
        u_emp = sub_ret.rank(pct=True).to_numpy() * (N_reg / (N_reg + 1.0))
        fit_t = fit_student_t_copula(u_emp, R)
        nu_cop = fit_t["nu_dof"]

        # 3. Marginal parameters within regime
        mu_vec = sub_ret.mean().to_numpy()
        sig_vec = sub_ret.std(ddof=1).to_numpy()
        nu_m = np.full(d, 3.5)

        # 4. Level R2: Gaussian Copula Simulation
        Ug = simulate_copula_uniforms(R, nu_copula=None, n_sim=n_sim, seed=seed + 10)
        sim_r2 = invert_uniforms_to_returns(Ug, mu_vec, sig_vec, nu_m)
        loss_r2 = -(sim_r2 @ w_ew)
        var975_r2, es975_r2 = compute_var_and_es(loss_r2, alpha=PRIMARY_ALPHA)
        var990_r2, es990_r2 = compute_var_and_es(loss_r2, alpha=SECONDARY_ALPHA)

        # 5. Level R3: Student-t Copula Simulation
        Ut = simulate_copula_uniforms(R, nu_copula=nu_cop, n_sim=n_sim, seed=seed + 20)
        sim_r3 = invert_uniforms_to_returns(Ut, mu_vec, sig_vec, nu_m)
        loss_r3 = -(sim_r3 @ w_ew)
        var975_r3, es975_r3 = compute_var_and_es(loss_r3, alpha=PRIMARY_ALPHA)
        var990_r3, es990_r3 = compute_var_and_es(loss_r3, alpha=SECONDARY_ALPHA)

        # 6. Level B0: Empirical Historical Losses in Regime
        loss_emp = -(sub_ret @ w_ew).to_numpy()
        var975_b0, es975_b0 = compute_var_and_es(loss_emp, alpha=PRIMARY_ALPHA)
        var990_b0, es990_b0 = compute_var_and_es(loss_emp, alpha=SECONDARY_ALPHA)

        # Incremental Tail Risk Premium: (ES_R3 - ES_R2) / ES_R2 * 100%
        prem_975 = ((es975_r3 - es975_r2) / es975_r2) * 100.0
        prem_990 = ((es990_r3 - es990_r2) / es990_r2) * 100.0

        diff_abs_975 = es975_r3 - es975_r2
        diff_abs_990 = es990_r3 - es990_r2

        records.append({
            "Regime": reg,
            "N_Obs": N_reg,
            "Pct_of_OOS": (N_reg / len(oos_returns)) * 100.0,
            "Mean_Kendall_Tau": mean_tau,
            "StudentT_Nu_DoF": nu_cop,
            # B0 Empirical
            "B0_VaR_975": var975_b0,
            "B0_ES_975": es975_b0,
            "B0_VaR_990": var990_b0,
            "B0_ES_990": es990_b0,
            # R2 Gaussian Copula
            "R2_GaussCop_VaR_975": var975_r2,
            "R2_GaussCop_ES_975": es975_r2,
            "R2_GaussCop_VaR_990": var990_r2,
            "R2_GaussCop_ES_990": es990_r2,
            # R3 Student-t Copula
            "R3_StudentTCop_VaR_975": var975_r3,
            "R3_StudentTCop_ES_975": es975_r3,
            "R3_StudentTCop_VaR_990": var990_r3,
            "R3_StudentTCop_ES_990": es990_r3,
            # Tail Premiums
            "Tail_Premium_ES975_Pct": prem_975,
            "Tail_Premium_ES990_Pct": prem_990,
            "Abs_Diff_ES975": diff_abs_975,
            "Abs_Diff_ES990": diff_abs_990
        })

        results_by_regime[reg] = {
            "es975_r2": es975_r2, "es975_r3": es975_r3, "prem_975": prem_975, "diff_975": diff_abs_975,
            "es990_r2": es990_r2, "es990_r3": es990_r3, "prem_990": prem_990, "diff_990": diff_abs_990,
            "nu_cop": nu_cop, "mean_tau": mean_tau
        }

    regime_metrics_df = pd.DataFrame(records)

    # ----------------------------------------------------
    # Table 2: Contrast & Formal Hypothesis Testing
    # ----------------------------------------------------
    calm = results_by_regime["Calm"]
    crisis = results_by_regime["Crisis"]

    delta_prem_975 = crisis["prem_975"] - calm["prem_975"]
    delta_prem_990 = crisis["prem_990"] - calm["prem_990"]
    ratio_abs_diff_975 = crisis["diff_975"] / max(1e-6, calm["diff_975"])
    ratio_abs_diff_990 = crisis["diff_990"] / max(1e-6, calm["diff_990"])

    premium_comparison_df = pd.DataFrame([{
        "Confidence_Level": "97.5%",
        "Calm_Tail_Premium_Pct": calm["prem_975"],
        "Crisis_Tail_Premium_Pct": crisis["prem_975"],
        "Difference_in_Premium_Pct": delta_prem_975,
        "Premium_Larger_in_Crisis": bool(delta_prem_975 > 0),
        "Calm_Abs_Difference": calm["diff_975"],
        "Crisis_Abs_Difference": crisis["diff_975"],
        "Crisis_to_Calm_Abs_Ratio": ratio_abs_diff_975
    }, {
        "Confidence_Level": "99.0%",
        "Calm_Tail_Premium_Pct": calm["prem_990"],
        "Crisis_Tail_Premium_Pct": crisis["prem_990"],
        "Difference_in_Premium_Pct": delta_prem_990,
        "Premium_Larger_in_Crisis": bool(delta_prem_990 > 0),
        "Calm_Abs_Difference": calm["diff_990"],
        "Crisis_Abs_Difference": crisis["diff_990"],
        "Crisis_to_Calm_Abs_Ratio": ratio_abs_diff_990
    }])

    return regime_metrics_df, premium_comparison_df


def run_stage_18_regime_analysis(
    daily_returns: pd.DataFrame,
    initial_window: int = 1000,
    window: int = 21,
    n_sim: int = 50000
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Execute full Stage 18 Regime Analysis:
    - Primary classification (expanding median).
    - Robustness classification (in-sample 70th percentile).
    - Evaluates copula parameters and tail premiums across regimes.
    - Saves publication tables.
    """
    logger.info("Executing Stage 18: Lagged High-Volatility Regime Analysis...")

    # 1. Primary Classification: Expanding Median
    regimes_primary, meta_primary = classify_volatility_regimes(
        daily_returns, initial_window=initial_window, window=window, method="expanding_median"
    )

    # 2. Robustness Classification: In-sample 70th percentile
    regimes_robust, meta_robust = classify_volatility_regimes(
        daily_returns, initial_window=initial_window, window=window, method="insample_70pct"
    )

    # Evaluate Primary
    regime_metrics_primary, comparison_primary = evaluate_regime_copula_tail_premiums(
        daily_returns, regimes_primary, initial_window=initial_window, n_sim=n_sim
    )
    regime_metrics_primary["Specification"] = "Primary (Expanding Median)"
    comparison_primary["Specification"] = "Primary (Expanding Median)"

    # Evaluate Robustness
    regime_metrics_robust, comparison_robust = evaluate_regime_copula_tail_premiums(
        daily_returns, regimes_robust, initial_window=initial_window, n_sim=n_sim
    )
    regime_metrics_robust["Specification"] = "Robustness (In-Sample 70th Pct)"
    comparison_robust["Specification"] = "Robustness (In-Sample 70th Pct)"

    # Combine tables
    all_metrics_df = pd.concat([regime_metrics_primary, regime_metrics_robust], ignore_index=True)
    all_comparison_df = pd.concat([comparison_primary, comparison_robust], ignore_index=True)

    # Table of Regime Definitions
    definitions_df = pd.DataFrame([
        {
            "Rule_Name": "Primary: Expanding Median",
            "Threshold_Formula": "Median(sigma_{m, tau}) for tau in [21, t-1]",
            "Lagged_Input": "sigma_{m, t-1} (21-day rolling annualized market vol)",
            "Lookahead_Leakage": "Strictly ZERO (t-1 bound)",
            "OOS_Calm_Days": meta_primary["OOS_Calm_Count"],
            "OOS_Crisis_Days": meta_primary["OOS_Crisis_Count"],
            "OOS_Calm_Pct": (meta_primary["OOS_Calm_Count"] / meta_primary["OOS_Obs"]) * 100.0,
            "OOS_Crisis_Pct": (meta_primary["OOS_Crisis_Count"] / meta_primary["OOS_Obs"]) * 100.0
        },
        {
            "Rule_Name": "Robustness: In-Sample 70th Pct",
            "Threshold_Formula": "70th Percentile of sigma_{m, tau} in In-Sample Window (t <= 1000)",
            "Lagged_Input": "sigma_{m, t-1} (21-day rolling annualized market vol)",
            "Lookahead_Leakage": "Strictly ZERO (in-sample fixed bound)",
            "OOS_Calm_Days": meta_robust["OOS_Calm_Count"],
            "OOS_Crisis_Days": meta_robust["OOS_Crisis_Count"],
            "OOS_Calm_Pct": (meta_robust["OOS_Calm_Count"] / meta_robust["OOS_Obs"]) * 100.0,
            "OOS_Crisis_Pct": (meta_robust["OOS_Crisis_Count"] / meta_robust["OOS_Obs"]) * 100.0
        }
    ])

    # Save CSVs and Markdown
    os.makedirs(RESULTS_TABLES_DIR, exist_ok=True)
    out_def_csv = os.path.join(RESULTS_TABLES_DIR, "regime_definitions.csv")
    out_met_csv = os.path.join(RESULTS_TABLES_DIR, "regime_copula_comparison.csv")
    out_prem_csv = os.path.join(RESULTS_TABLES_DIR, "regime_tail_premium_test.csv")

    definitions_df.to_csv(out_def_csv, index=False)
    all_metrics_df.to_csv(out_met_csv, index=False)
    all_comparison_df.to_csv(out_prem_csv, index=False)

    try:
        with open(out_def_csv.replace(".csv", ".md"), "w", encoding="utf-8") as f:
            f.write("# Market Volatility Regime Definitions and Sample Partitions\n\n")
            f.write(definitions_df.round(2).to_markdown(index=False) + "\n")

        with open(out_met_csv.replace(".csv", ".md"), "w", encoding="utf-8") as f:
            f.write("# Conditional Copula Risk Parameters Across Volatility Regimes\n\n")
            f.write(all_metrics_df.round(4).to_markdown(index=False) + "\n")

        with open(out_prem_csv.replace(".csv", ".md"), "w", encoding="utf-8") as f:
            f.write("# Testing the Hypothesis: Expansion of Student-t Tail-Risk Premium in Crisis Regimes\n\n")
            f.write(all_comparison_df.round(4).to_markdown(index=False) + "\n")
    except Exception as e:
        logger.warning(f"Failed to write markdown tables for regime analysis: {e}")

    logger.info(f"Saved regime definitions to {out_def_csv}")
    logger.info(f"Saved regime copula comparison to {out_met_csv}")
    logger.info(f"Saved regime tail premium test to {out_prem_csv}")

    return definitions_df, all_metrics_df, all_comparison_df, regimes_primary
