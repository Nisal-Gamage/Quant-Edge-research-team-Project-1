"""
Marginal Volatility Modeling Layer: AR(1)-GARCH(1,1) with Student-t Innovations.

Implements parsimonious marginal models for the 14 CSE assets:
    Mean equation:       r_t = mu + phi * r_{t-1} + eps_t
    Variance equation:   sigma_t^2 = omega + alpha * eps_{t-1}^2 + beta * sigma_{t-1}^2
    Innovation distrib:  z_t = eps_t / sigma_t ~ Standardized Student-t(nu)

Includes comprehensive diagnostics, fallback hierarchy, uniform probability
integral transforms for copula inputs, and expanding-window estimation.
"""

import os
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

from config import RANDOM_SEED, RESULTS_TABLES_DIR, TICKERS, SECTOR_MAP
from src.utils import setup_logger

logger = setup_logger("marginals")


def fit_marginal_garch(
    returns_series: pd.Series,
    mean_model: str = "AR",
    lags: int = 1,
    dist: str = "StudentsT"
) -> Dict:
    """
    Fit a univariate GARCH model to a return series with multi-tier fallback hierarchy.

    Fallback Hierarchy:
        1. Primary: AR(1)-GARCH(1,1) with Student-t innovations
        2. Fallback 1: Constant-Mean-GARCH(1,1) with Student-t innovations
        3. Fallback 2: Constant-Mean-GARCH(1,1) with Normal innovations
        4. Fallback 3: Exponentially Weighted Moving Average (EWMA, lambda=0.94)

    Parameters
    ----------
    returns_series : pd.Series
        Series of daily log returns (in decimal form).
    mean_model : str, default='AR'
        Mean specification ('AR' or 'Constant').
    lags : int, default=1
        Number of AR lags.
    dist : str, default='StudentsT'
        Error distribution ('StudentsT' or 'Normal').

    Returns
    -------
    dict with model result, fitted values, parameters, standardized residuals, and fallback log.
    """
    ticker = returns_series.name or "Asset"
    # Scale to percentage returns for numerical stability in arch package optimization
    r_pct = returns_series.dropna() * 100.0
    n = len(r_pct)

    fallback_info = {
        "Ticker": ticker,
        "Used_Fallback": False,
        "Fallback_Tier": 0,
        "Model_Type": f"{mean_model}({lags})-GARCH(1,1)-{dist}",
        "Reason": "Primary model converged successfully"
    }

    # Tier 1: Primary specification
    try:
        am = arch_model(r_pct, mean=mean_model, lags=lags, vol="GARCH", p=1, q=1, dist=dist)
        res = am.fit(disp="off", show_warning=False)
        p = res.params
        alpha = p.get("alpha[1]", 0.0)
        beta = p.get("beta[1]", 0.0)
        omega = p.get("omega", 0.0)
        nu = p.get("nu", 30.0) if dist == "StudentsT" else float("inf")

        # Validate convergence and parameter bounds
        is_valid = (
            res.convergence_flag == 0 and
            omega > 0 and
            alpha >= 0 and
            beta >= 0 and
            (alpha + beta) < 1.05 and
            nu > 2.0
        )
        if is_valid:
            return _format_garch_result(res, returns_series, fallback_info, dist)
        else:
            fallback_info["Reason"] = f"Primary failed validation (conv={res.convergence_flag}, pers={alpha+beta:.3f}, nu={nu:.2f})"
    except Exception as e:
        fallback_info["Reason"] = f"Primary optimization error: {str(e)}"

    # Tier 2: Constant Mean GARCH(1,1)-t
    logger.warning(f"[{ticker}] Tier 1 failed. Attempting Tier 2: Constant-GARCH(1,1)-t. ({fallback_info['Reason']})")
    fallback_info["Used_Fallback"] = True
    fallback_info["Fallback_Tier"] = 1
    fallback_info["Model_Type"] = "Constant-GARCH(1,1)-StudentsT"

    try:
        am2 = arch_model(r_pct, mean="Constant", vol="GARCH", p=1, q=1, dist="StudentsT")
        res2 = am2.fit(disp="off", show_warning=False)
        p2 = res2.params
        alpha2 = p2.get("alpha[1]", 0.0)
        beta2 = p2.get("beta[1]", 0.0)
        omega2 = p2.get("omega", 0.0)
        nu2 = p2.get("nu", 30.0)

        if res2.convergence_flag == 0 and omega2 > 0 and (alpha2 + beta2) < 1.05 and nu2 > 2.0:
            return _format_garch_result(res2, returns_series, fallback_info, "StudentsT")
    except Exception as e:
        fallback_info["Reason"] += f" | Tier 2 error: {str(e)}"

    # Tier 3: Constant Mean GARCH(1,1)-Normal
    logger.warning(f"[{ticker}] Tier 2 failed. Attempting Tier 3: Constant-GARCH(1,1)-Normal.")
    fallback_info["Fallback_Tier"] = 2
    fallback_info["Model_Type"] = "Constant-GARCH(1,1)-Normal"

    try:
        am3 = arch_model(r_pct, mean="Constant", vol="GARCH", p=1, q=1, dist="Normal")
        res3 = am3.fit(disp="off", show_warning=False)
        if res3.convergence_flag == 0:
            return _format_garch_result(res3, returns_series, fallback_info, "Normal")
    except Exception as e:
        fallback_info["Reason"] += f" | Tier 3 error: {str(e)}"

    # Tier 4: EWMA Fallback (lambda=0.94)
    logger.warning(f"[{ticker}] Tier 3 failed. Applying Tier 4: RiskMetrics EWMA (lambda=0.94).")
    fallback_info["Fallback_Tier"] = 3
    fallback_info["Model_Type"] = "EWMA(0.94)"
    return _format_ewma_result(returns_series, fallback_info)


def _format_garch_result(
    arch_res,
    orig_returns: pd.Series,
    fallback_info: Dict,
    dist: str
) -> Dict:
    """Format arch_model fit result into standard dictionary."""
    p = arch_res.params
    # Extract parameters
    mu = float(p.get("Const", p.get("mu", 0.0))) / 100.0  # Convert back to decimal
    phi = float(p.get(f"{orig_returns.name}[1]", p.get("phi[1]", 0.0)))
    omega = float(p.get("omega", 0.0)) / 10000.0  # Scale back variance
    alpha = float(p.get("alpha[1]", 0.0))
    beta = float(p.get("beta[1]", 0.0))
    persistence = alpha + beta
    nu = float(p.get("nu", float("nan"))) if dist == "StudentsT" else float("inf")

    # Conditional volatility (convert back from percentage to decimal)
    cond_vol = arch_res.conditional_volatility / 100.0
    cond_vol.name = orig_returns.name

    # Standardized residuals: z_t = (r_t - mu_t) / sigma_t
    std_resid = arch_res.std_resid.dropna()
    std_resid.name = orig_returns.name

    # Compute probability integral transform (PIT / uniform pseudo-observations)
    if dist == "StudentsT" and np.isfinite(nu) and nu > 2:
        # arch standardizes Student-t to unit variance: z_t has Var=1,
        # so z_t = t_scaled / sqrt(nu / (nu - 2))
        scale_factor = np.sqrt(nu / (nu - 2.0))
        t_var = std_resid * scale_factor
        u = stats.t.cdf(t_var, df=nu)
    else:
        u = stats.norm.cdf(std_resid)

    # Clamp u to (1e-6, 1 - 1e-6)
    u = np.clip(u, 1e-6, 1.0 - 1e-6)
    u_series = pd.Series(u, index=std_resid.index, name=orig_returns.name)

    return {
        "arch_res": arch_res,
        "converged": bool(arch_res.convergence_flag == 0),
        "mu": mu,
        "phi": phi,
        "omega": omega,
        "alpha": alpha,
        "beta": beta,
        "persistence": persistence,
        "nu": nu,
        "log_likelihood": float(arch_res.loglikelihood),
        "aic": float(arch_res.aic),
        "bic": float(arch_res.bic),
        "conditional_volatility": cond_vol,
        "standardized_residuals": std_resid,
        "uniform_pseudo_obs": u_series,
        "fallback_info": fallback_info,
        "dist": dist
    }


def _format_ewma_result(
    orig_returns: pd.Series,
    fallback_info: Dict,
    lam: float = 0.94
) -> Dict:
    """Format EWMA fallback model."""
    r = orig_returns.dropna()
    n = len(r)
    var = np.zeros(n)
    var[0] = r.var()
    for t in range(1, n):
        var[t] = lam * var[t - 1] + (1 - lam) * (r.iloc[t - 1] ** 2)

    # Ensure volatility is positive
    cond_vol = pd.Series(np.maximum(np.sqrt(var), 1e-6), index=r.index, name=r.name)
    std_resid = r / cond_vol
    std_resid.name = r.name

    # Fit empirical Student-t to standardized residuals if finite
    valid_z = std_resid.dropna()
    if len(valid_z) > 10 and np.isfinite(valid_z).all() and valid_z.std() > 1e-6:
        try:
            params_t = stats.t.fit(valid_z)
            nu = max(2.1, min(30.0, float(params_t[0])))
        except Exception:
            nu = 5.0
    else:
        nu = 5.0

    u = stats.t.cdf(std_resid.fillna(0.0), df=nu)
    u = np.clip(u, 1e-6, 1.0 - 1e-6)
    u_series = pd.Series(u, index=r.index, name=r.name)


    return {
        "arch_res": None,
        "converged": True,
        "mu": float(r.mean()),
        "phi": 0.0,
        "omega": 0.0,
        "alpha": 1.0 - lam,
        "beta": lam,
        "persistence": 1.0,
        "nu": nu,
        "log_likelihood": float("nan"),
        "aic": float("nan"),
        "bic": float("nan"),
        "conditional_volatility": cond_vol,
        "standardized_residuals": std_resid,
        "uniform_pseudo_obs": u_series,
        "fallback_info": fallback_info,
        "dist": "EWMA-StudentsT"
    }


def compute_standardized_residuals_diagnostics(
    std_resid: pd.Series,
    u_series: pd.Series,
    lags: int = 10
) -> Dict:
    """
    Compute rigorous statistical diagnostics on standardized residuals:
    - Moments (Mean, Std, Skewness, Kurtosis)
    - Ljung-Box test on z (serial correlation)
    - Ljung-Box test on z^2 (remaining ARCH effects)
    - Engle's ARCH-LM test
    - Kolmogorov-Smirnov test for Uniformity of u
    """
    z = std_resid.dropna()
    u = u_series.dropna()
    n = len(z)

    z_mean = float(z.mean())
    z_std = float(z.std(ddof=1))
    z_skew = float(stats.skew(z))
    z_kurt = float(stats.kurtosis(z))  # Excess kurtosis

    # 1. Ljung-Box test for autocorrelation in standardized residuals
    lb_z = acorr_ljungbox(z, lags=[lags], return_df=True)
    lb_z_pval = float(lb_z["lb_pvalue"].iloc[0])
    lb_z_stat = float(lb_z["lb_stat"].iloc[0])

    # 2. Ljung-Box test on squared standardized residuals (volatility clustering)
    lb_z2 = acorr_ljungbox(z ** 2, lags=[lags], return_df=True)
    lb_z2_pval = float(lb_z2["lb_pvalue"].iloc[0])
    lb_z2_stat = float(lb_z2["lb_stat"].iloc[0])

    # 3. Engle ARCH-LM test
    try:
        arch_lm = het_arch(z, nlags=lags)
        arch_lm_pval = float(arch_lm[1])
    except Exception:
        arch_lm_pval = lb_z2_pval

    # 4. Kolmogorov-Smirnov test for uniform distribution U[0, 1]
    ks_stat, ks_pval = stats.kstest(u, "uniform")

    return {
        "N_Obs": n,
        "Residual_Mean": z_mean,
        "Residual_Std": z_std,
        "Residual_Skewness": z_skew,
        "Residual_Excess_Kurtosis": z_kurt,
        "LjungBox_z_stat": lb_z_stat,
        "LjungBox_z_pval": lb_z_pval,
        "LjungBox_z2_stat": lb_z2_stat,
        "LjungBox_z2_pval": lb_z2_pval,
        "ARCH_LM_pval": arch_lm_pval,
        "KS_Uniform_stat": float(ks_stat),
        "KS_Uniform_pval": float(ks_pval),
        "No_Remaining_ARCH": bool(lb_z2_pval > 0.05)
    }


def fit_all_marginals(
    returns_df: pd.DataFrame,
    mean_model: str = "AR",
    lags: int = 1,
    dist: str = "StudentsT",
    out_params_csv: Optional[str] = None,
    out_diag_csv: Optional[str] = None,
    out_fallbacks_csv: Optional[str] = None
) -> Tuple[Dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Fit GARCH marginal models across all 14 CSE equities.

    Returns
    -------
    models_dict : Dict
        Dictionary mapping ticker to fitted model dictionary.
    params_df : pd.DataFrame
        Table of parameter estimates per ticker.
    diag_df : pd.DataFrame
        Table of residual diagnostics per ticker.
    z_df : pd.DataFrame
        DataFrame of standardized residuals (N x 14).
    u_df : pd.DataFrame
        DataFrame of uniform pseudo-observations (N x 14).
    """
    if out_params_csv is None:
        out_params_csv = os.path.join(RESULTS_TABLES_DIR, "garch_parameters.csv")
    if out_diag_csv is None:
        out_diag_csv = os.path.join(RESULTS_TABLES_DIR, "garch_diagnostics.csv")
    if out_fallbacks_csv is None:
        out_fallbacks_csv = os.path.join(RESULTS_TABLES_DIR, "garch_fallbacks.csv")

    tickers = list(returns_df.columns)
    models_dict = {}
    param_records = []
    diag_records = []
    fallback_records = []
    z_series = {}
    u_series = {}

    for col in tickers:
        r = returns_df[col]
        fit_res = fit_marginal_garch(r, mean_model=mean_model, lags=lags, dist=dist)
        models_dict[col] = fit_res

        # Parameters
        param_records.append({
            "Ticker": col,
            "Sector": SECTOR_MAP.get(col, "Unknown"),
            "Model": fit_res["fallback_info"]["Model_Type"],
            "Converged": fit_res["converged"],
            "Mu_Pct": fit_res["mu"] * 100.0,
            "Phi_AR1": fit_res["phi"],
            "Omega_Variance": fit_res["omega"],
            "Alpha_ARCH": fit_res["alpha"],
            "Beta_GARCH": fit_res["beta"],
            "Persistence": fit_res["persistence"],
            "Nu_DoF": fit_res["nu"],
            "Log_Likelihood": fit_res["log_likelihood"],
            "AIC": fit_res["aic"],
            "BIC": fit_res["bic"]
        })

        # Diagnostics
        diag = compute_standardized_residuals_diagnostics(
            fit_res["standardized_residuals"],
            fit_res["uniform_pseudo_obs"],
            lags=10
        )
        diag_records.append({
            "Ticker": col,
            "Sector": SECTOR_MAP.get(col, "Unknown"),
            **diag
        })

        # Fallback log
        fallback_records.append(fit_res["fallback_info"])

        z_series[col] = fit_res["standardized_residuals"]
        u_series[col] = fit_res["uniform_pseudo_obs"]

    params_df = pd.DataFrame(param_records)
    diag_df = pd.DataFrame(diag_records)
    fallbacks_df = pd.DataFrame(fallback_records)
    z_df = pd.DataFrame(z_series)
    u_df = pd.DataFrame(u_series)

    # Align dates
    common_idx = z_df.dropna().index
    z_df = z_df.loc[common_idx]
    u_df = u_df.loc[common_idx]

    os.makedirs(os.path.dirname(out_params_csv), exist_ok=True)
    params_df.to_csv(out_params_csv, index=False)
    diag_df.to_csv(out_diag_csv, index=False)
    fallbacks_df.to_csv(out_fallbacks_csv, index=False)

    # Save markdown formatted tables for presentation and reporting
    try:
        with open(out_params_csv.replace(".csv", ".md"), "w", encoding="utf-8") as f:
            f.write("# GARCH(1,1) Marginal Model Parameters (14 CSE Stocks)\n\n")
            f.write(params_df.round(6).to_markdown(index=False) + "\n")
        with open(out_diag_csv.replace(".csv", ".md"), "w", encoding="utf-8") as f:
            f.write("# GARCH(1,1) Standardized Residual Diagnostics\n\n")
            f.write(diag_df.round(6).to_markdown(index=False) + "\n")
        with open(out_fallbacks_csv.replace(".csv", ".md"), "w", encoding="utf-8") as f:
            f.write("# GARCH Fallback Hierarchy Audit Log\n\n")
            f.write(fallbacks_df.to_markdown(index=False) + "\n")
    except Exception as e:
        logger.warning(f"Failed to write markdown tables for GARCH: {e}")

    logger.info(f"Saved GARCH parameter estimates to {out_params_csv}")
    logger.info(f"Saved GARCH residual diagnostics to {out_diag_csv}")
    logger.info(f"Saved GARCH fallback audit trail to {out_fallbacks_csv}")

    return models_dict, params_df, diag_df, z_df, u_df


def fit_expanding_window_volatility_forecast(
    returns_df: pd.DataFrame,
    initial_window: int = 500,
    refit_frequency: int = 63,
    mean_model: str = "AR",
    lags: int = 1,
    dist: str = "StudentsT"
) -> pd.DataFrame:
    """
    Generate out-of-sample 1-step-ahead conditional volatility forecasts sigma_{t+1|t}
    using an expanding estimation window with quarterly refitting (63 trading days).

    Guarantees strict causality and zero future lookahead:
    At each forecast origin t, only returns r_{1:t} are used.
    """
    t_len, d = returns_df.shape
    tickers = list(returns_df.columns)
    # Output forecasts DataFrame
    vol_forecasts = pd.DataFrame(index=returns_df.index, columns=tickers, dtype=np.float64)

    logger.info(f"Starting expanding-window GARCH forecasting (initial={initial_window}, refit={refit_frequency}d)...")

    # For each asset, estimate expanding window volatility
    for col in tickers:
        r = returns_df[col] * 100.0  # percentage
        last_model = None

        for t in range(initial_window, t_len):
            # Quarterly refitting schedule or first origin
            if (t == initial_window) or ((t - initial_window) % refit_frequency == 0):
                train_sub = r.iloc[:t]
                am = arch_model(train_sub, mean=mean_model, lags=lags, vol="GARCH", p=1, q=1, dist=dist)
                try:
                    last_model = am.fit(disp="off", show_warning=False)
                except Exception:
                    # Robust fallback to constant mean
                    am_fb = arch_model(train_sub, mean="Constant", vol="GARCH", p=1, q=1, dist=dist)
                    last_model = am_fb.fit(disp="off", show_warning=False)

            # 1-step ahead forecast from current fitted model parameters
            # sigma_{t+1}^2 = omega + alpha * eps_t^2 + beta * sigma_t^2
            f = last_model.forecast(horizon=1, reindex=False)
            sigma_next = np.sqrt(f.variance.iloc[-1, 0]) / 100.0  # back to decimal
            vol_forecasts.loc[returns_df.index[t], col] = sigma_next

    return vol_forecasts
