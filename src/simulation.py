"""
Nested Risk Ladder, Monte Carlo Portfolio Simulation, and Square-Root-of-Time Scaling Evaluation.

Implements Stages 11-14:
1. Monte Carlo simulation of multivariate portfolio losses under Gaussian Copula (R2)
   and Student-t Copula (R3) with fitted Student-t marginal distributions.
2. Value-at-Risk (VaR) and Expected Shortfall (ES) at 97.5% and 99.0% confidence levels.
3. Nested Risk Ladder:
   - Level B0: Empirical Historical Losses
   - Level R0: Conventional sqrt(h) Gaussian / Empirical Scaling
   - Level R1: Independent Marginals Model (Zero Cross-Asset Dependence)
   - Level R2: Gaussian Copula Model (Linear Dependence, Zero Asymptotic Tail Dependence)
   - Level R3: Student-t Copula Model (Primary Proposed Model with Joint Tail Dependence)
4. Primary portfolio: Equal-Weighted (EW) 14-asset portfolio.
   Robustness portfolios: 6-asset Core portfolio (medoids) and Inverse-Volatility weighted portfolio.
5. Direct quantitative comparison against conventional sqrt(h) benchmark (Stage 14).
"""

import os
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats

from config import (
    MC_DRAWS_FULL,
    MC_DRAWS_FAST,
    PRIMARY_ALPHA,
    RANDOM_SEED,
    RESULTS_TABLES_DIR,
    RISK_HORIZONS,
    SECONDARY_ALPHA,
    SECTOR_MAP,
    TICKERS
)
from src.horizons import construct_non_overlapping_horizon_returns
from src.copula import (
    invert_kendall_tau_to_linear_corr,
    fit_student_t_copula,
    hierarchical_kendall_clustering
)
from src.utils import setup_logger

logger = setup_logger("simulation")


def compute_var_and_es(
    losses: np.ndarray,
    alpha: float = PRIMARY_ALPHA
) -> Tuple[float, float]:
    """
    Compute Value-at-Risk (VaR) and Expected Shortfall (ES) for a loss distribution.

    Parameters
    ----------
    losses : np.ndarray
        1D array of portfolio losses (Loss = - Return).
    alpha : float, default=0.975
        Confidence level.

    Returns
    -------
    (var_alpha, es_alpha)
    """
    losses_clean = losses[np.isfinite(losses)]
    if len(losses_clean) == 0:
        return float("nan"), float("nan")

    # Quantile definition: VaR_alpha = q_alpha(Loss)
    var = float(np.percentile(losses_clean, 100.0 * alpha))
    tail_losses = losses_clean[losses_clean >= var]
    es = float(np.mean(tail_losses)) if len(tail_losses) > 0 else var
    return var, es


def simulate_copula_uniforms(
    R: np.ndarray,
    nu_copula: Optional[float],
    n_sim: int = 50000,
    seed: int = RANDOM_SEED
) -> np.ndarray:
    """
    Generate uniform pseudo-observations U in (0, 1)^{n_sim x d} from a copula.

    Parameters
    ----------
    R : np.ndarray
        d x d dispersion/correlation matrix.
    nu_copula : float or None
        Degrees of freedom for Student-t copula. If None, generates from Gaussian copula.
    n_sim : int
        Number of Monte Carlo draws.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    U : np.ndarray of shape (n_sim, d)
    """
    rng = np.random.default_rng(seed)
    d = R.shape[0]

    # Multivariate normal draws
    Z = rng.multivariate_normal(np.zeros(d), R, size=n_sim)

    if nu_copula is None:
        # Gaussian Copula: U = Phi(Z)
        U = stats.norm.cdf(Z)
    else:
        # Student-t Copula: Y = Z * sqrt(nu / W), W ~ Chi2(nu)
        chi2_draws = rng.chisquare(df=nu_copula, size=n_sim)
        scale = np.sqrt(nu_copula / chi2_draws[:, np.newaxis])
        Y = Z * scale
        U = stats.t.cdf(Y, df=nu_copula)

    # Clamp away from strict 0 and 1 for numerical stability
    U = np.clip(U, 1e-6, 1.0 - 1e-6)
    return U


def invert_uniforms_to_returns(
    U: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    nu_marginals: np.ndarray
) -> np.ndarray:
    """
    Transform uniform pseudo-observations to asset returns via marginal Student-t quantiles.

    r_{i}^{(m)} = mu_i + sigma_i * t_{nu_i}^{-1}(U_{i}^{(m)}) * sqrt((nu_i - 2) / nu_i)
    """
    n_sim, d = U.shape
    sim_returns = np.zeros_like(U)

    for j in range(d):
        nu_j = max(2.05, float(nu_marginals[j]))
        scale_adj = np.sqrt((nu_j - 2.0) / nu_j) if nu_j > 2.0 else 1.0
        # Standardized t quantile
        z_t = stats.t.ppf(U[:, j], df=nu_j)
        sim_returns[:, j] = mu[j] + sigma[j] * z_t * scale_adj

    return sim_returns


def construct_portfolio_weights(
    tickers: List[str],
    core_medoids: List[str],
    daily_returns: pd.DataFrame
) -> Dict[str, np.ndarray]:
    """
    Construct weight vectors for primary and robustness portfolios:
    1. Equal-Weighted (EW-14): w_i = 1/14 across all 14 assets (Primary benchmark).
    2. Core Portfolio (Core-6): w_i = 1/6 for core medoids, 0 elsewhere (Robustness).
    3. Inverse-Volatility (InvVol-14): w_i proportional to 1 / std_i (Robustness).
    """
    d = len(tickers)
    
    # 1. Equal-Weighted 14-Asset
    w_ew = np.ones(d) / d

    # 2. 6-Asset Core Portfolio
    w_core = np.zeros(d)
    core_set = set(core_medoids)
    core_indices = [i for i, t in enumerate(tickers) if t in core_set]
    w_core[core_indices] = 1.0 / len(core_indices)

    # 3. Inverse-Volatility 14-Asset
    stds = daily_returns.std().to_numpy()
    inv_std = 1.0 / np.maximum(stds, 1e-6)
    w_inv_vol = inv_std / np.sum(inv_std)

    return {
        "Equal_Weighted_14": w_ew,
        "Core_Portfolio_6": w_core,
        "Inverse_Volatility_14": w_inv_vol
    }


def fit_marginal_moments_at_horizon(
    ret_df: pd.DataFrame,
    stage8_params_df: Optional[pd.DataFrame] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract marginal mean, standard deviation, and degrees of freedom for each asset.
    """
    d = ret_df.shape[1]
    mu = ret_df.mean().to_numpy()
    sigma = ret_df.std(ddof=1).to_numpy()

    nu_list = []
    # If Stage 8 GARCH parameters are provided, leverage asset-specific fat-tail DoF
    if stage8_params_df is not None and "Nu_DoF" in stage8_params_df.columns:
        param_map = dict(zip(stage8_params_df["Ticker"], stage8_params_df["Nu_DoF"]))
        for col in ret_df.columns:
            nu_list.append(param_map.get(col, 3.5))
    else:
        # Fit empirical Student-t to returns
        for col in ret_df.columns:
            try:
                p_t = stats.t.fit(ret_df[col].dropna())
                nu_val = max(2.1, min(30.0, float(p_t[0])))
            except Exception:
                nu_val = 3.5
            nu_list.append(nu_val)

    return mu, sigma, np.array(nu_list)


def run_full_risk_ladder_simulation(
    daily_returns: pd.DataFrame,
    horizons: List[int] = RISK_HORIZONS,
    n_sim: int = MC_DRAWS_FULL,
    stage8_params_path: Optional[str] = None,
    save_tables: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Execute Stages 11-14:
    - Multi-Horizon Monte Carlo simulation under B0, R0, R1, R2, R3.
    - VaR and ES estimation at alpha = 0.975 and 0.99.
    - Direct comparison against conventional sqrt(h) scaling benchmark.

    Returns
    -------
    risk_ladder_df : pd.DataFrame
        Complete table of VaR and ES across horizons and ladder levels.
    sqrt_comp_df : pd.DataFrame
        Stage 14 comparison table showing sqrt(h) underestimation percentages.
    weights_df : pd.DataFrame
        Table documenting portfolio weight vectors.
    """
    tickers = list(daily_returns.columns)
    d = len(tickers)

    # Load Stage 8 marginal parameters if available
    stage8_params_df = None
    if stage8_params_path is None:
        stage8_params_path = os.path.join(RESULTS_TABLES_DIR, "garch_parameters.csv")
    if os.path.exists(stage8_params_path):
        stage8_params_df = pd.read_csv(stage8_params_path)

    # Identify core medoids from Stage 10 clustering
    tau_daily = daily_returns.corr(method="kendall")
    _, core_medoids = hierarchical_kendall_clustering(tau_daily, n_clusters=6, linkage_method="ward")

    # Build portfolio weights
    weights_dict = construct_portfolio_weights(tickers, core_medoids, daily_returns)
    weights_records = []
    for i, t in enumerate(tickers):
        weights_records.append({
            "Ticker": t,
            "Sector": SECTOR_MAP.get(t, "Unknown"),
            "Is_Core_Medoid": bool(t in core_medoids),
            "Equal_Weighted_14": weights_dict["Equal_Weighted_14"][i],
            "Core_Portfolio_6": weights_dict["Core_Portfolio_6"][i],
            "Inverse_Volatility_14": weights_dict["Inverse_Volatility_14"][i]
        })
    weights_df = pd.DataFrame(weights_records)

    risk_records = []
    # Dictionary to store baseline 1-day ES for sqrt(h) scaling: {port_name: {level: ES_1}}
    baseline_1d_es = {}

    logger.info(f"Starting Monte Carlo risk ladder simulation (M={n_sim:,} draws, horizons={horizons})...")

    for h in horizons:
        # Non-overlapping multi-day returns
        ret_h = construct_non_overlapping_horizon_returns(daily_returns, horizon=h)
        N_h = len(ret_h)

        # Marginal parameters
        mu_h, sigma_h, nu_h = fit_marginal_moments_at_horizon(ret_h, stage8_params_df)

        # Copula parameters
        tau_mat = ret_h.corr(method="kendall").to_numpy()
        R_h = invert_kendall_tau_to_linear_corr(tau_mat)
        u_emp = ret_h.rank(pct=True).to_numpy() * (N_h / (N_h + 1.0))
        t_cop_fit = fit_student_t_copula(u_emp, R_h)
        nu_cop_h = t_cop_fit["nu_dof"]

        # 1. Level R1: Independent Marginals Simulation (R_ind = I_d)
        U_ind = np.random.default_rng(RANDOM_SEED + h * 10 + 1).uniform(1e-6, 1.0 - 1e-6, size=(n_sim, d))
        sim_ret_r1 = invert_uniforms_to_returns(U_ind, mu_h, sigma_h, nu_h)

        # 2. Level R2: Gaussian Copula Simulation
        U_gauss = simulate_copula_uniforms(R_h, nu_copula=None, n_sim=n_sim, seed=RANDOM_SEED + h * 10 + 2)
        sim_ret_r2 = invert_uniforms_to_returns(U_gauss, mu_h, sigma_h, nu_h)

        # 3. Level R3: Student-t Copula Simulation (Primary Model)
        U_t = simulate_copula_uniforms(R_h, nu_copula=nu_cop_h, n_sim=n_sim, seed=RANDOM_SEED + h * 10 + 3)
        sim_ret_r3 = invert_uniforms_to_returns(U_t, mu_h, sigma_h, nu_h)

        for port_name, w in weights_dict.items():
            if port_name not in baseline_1d_es:
                baseline_1d_es[port_name] = {}

            # Portfolio losses
            # Level B0: Empirical Historical Losses
            p_ret_b0 = (ret_h @ w).to_numpy()
            loss_b0 = -p_ret_b0
            var_975_b0, es_975_b0 = compute_var_and_es(loss_b0, alpha=PRIMARY_ALPHA)
            var_990_b0, es_990_b0 = compute_var_and_es(loss_b0, alpha=SECONDARY_ALPHA)

            # Level R1: Independent Marginals Losses
            loss_r1 = -(sim_ret_r1 @ w)
            var_975_r1, es_975_r1 = compute_var_and_es(loss_r1, alpha=PRIMARY_ALPHA)
            var_990_r1, es_990_r1 = compute_var_and_es(loss_r1, alpha=SECONDARY_ALPHA)

            # Level R2: Gaussian Copula Losses
            loss_r2 = -(sim_ret_r2 @ w)
            var_975_r2, es_975_r2 = compute_var_and_es(loss_r2, alpha=PRIMARY_ALPHA)
            var_990_r2, es_990_r2 = compute_var_and_es(loss_r2, alpha=SECONDARY_ALPHA)

            # Level R3: Student-t Copula Losses (Primary Model)
            loss_r3 = -(sim_ret_r3 @ w)
            var_975_r3, es_975_r3 = compute_var_and_es(loss_r3, alpha=PRIMARY_ALPHA)
            var_990_r3, es_990_r3 = compute_var_and_es(loss_r3, alpha=SECONDARY_ALPHA)

            # Store 1-day baselines for sqrt(h) scaling
            if h == 1:
                baseline_1d_es[port_name]["B0_975"] = es_975_b0
                baseline_1d_es[port_name]["B0_990"] = es_990_b0
                baseline_1d_es[port_name]["R2_975"] = es_975_r2
                baseline_1d_es[port_name]["R2_990"] = es_990_r2
                baseline_1d_es[port_name]["R3_975"] = es_975_r3
                baseline_1d_es[port_name]["R3_990"] = es_990_r3

            # Level R0: Conventional sqrt(h) Scaled ES (from 1-day empirical B0 and model R3)
            sqrt_factor = np.sqrt(h)
            es_975_r0_emp = baseline_1d_es[port_name]["B0_975"] * sqrt_factor
            es_990_r0_emp = baseline_1d_es[port_name]["B0_990"] * sqrt_factor
            es_975_r0_model = baseline_1d_es[port_name]["R3_975"] * sqrt_factor
            es_990_r0_model = baseline_1d_es[port_name]["R3_990"] * sqrt_factor

            risk_records.append({
                "Horizon_Days": h,
                "Portfolio": port_name,
                "N_Obs": N_h,
                "Sqrt_Factor": sqrt_factor,
                # B0: Empirical Historical
                "B0_Empirical_VaR_975": var_975_b0,
                "B0_Empirical_ES_975": es_975_b0,
                "B0_Empirical_VaR_990": var_990_b0,
                "B0_Empirical_ES_990": es_990_b0,
                # R0: Conventional sqrt(h) Scaled Benchmark
                "R0_SqrtH_Emp_ES_975": es_975_r0_emp,
                "R0_SqrtH_Model_ES_975": es_975_r0_model,
                # R1: Independent Marginals
                "R1_Indep_VaR_975": var_975_r1,
                "R1_Indep_ES_975": es_975_r1,
                "R1_Indep_VaR_990": var_990_r1,
                "R1_Indep_ES_990": es_990_r1,
                # R2: Gaussian Copula
                "R2_GaussCop_VaR_975": var_975_r2,
                "R2_GaussCop_ES_975": es_975_r2,
                "R2_GaussCop_VaR_990": var_990_r2,
                "R2_GaussCop_ES_990": es_990_r2,
                # R3: Student-t Copula (Primary)
                "R3_StudentTCop_VaR_975": var_975_r3,
                "R3_StudentTCop_ES_975": es_975_r3,
                "R3_StudentTCop_VaR_990": var_990_r3,
                "R3_StudentTCop_ES_990": es_990_r3,
                # Incremental Tail Risk Premium: (R3 - R2) / R2
                "Tail_Risk_Premium_ES975_Pct": ((es_975_r3 - es_975_r2) / es_975_r2) * 100.0,
                "Tail_Risk_Premium_ES990_Pct": ((es_990_r3 - es_990_r2) / es_990_r2) * 100.0
            })

    risk_ladder_df = pd.DataFrame(risk_records)

    # ----------------------------------------------------
    # Stage 14: Direct Square-Root-of-Time Scaling Comparison
    # ----------------------------------------------------
    comp_records = []
    for port_name in weights_dict.keys():
        sub = risk_ladder_df[risk_ladder_df["Portfolio"] == port_name]
        for _, row in sub.iterrows():
            h = int(row["Horizon_Days"])
            sqrt_h = row["Sqrt_Factor"]
            
            # Model-implied scaling ratio: ES_h(R3) / (sqrt(h) * ES_1(R3))
            es_r3 = row["R3_StudentTCop_ES_975"]
            es_r3_1d = baseline_1d_es[port_name]["R3_975"]
            ratio_model = es_r3 / (sqrt_h * es_r3_1d)
            underest_model_pct = (ratio_model - 1.0) * 100.0

            # Empirical scaling ratio: ES_h(B0) / (sqrt(h) * ES_1(B0))
            es_b0 = row["B0_Empirical_ES_975"]
            es_b0_1d = baseline_1d_es[port_name]["B0_975"]
            ratio_emp = es_b0 / (sqrt_h * es_b0_1d)
            underest_emp_pct = (ratio_emp - 1.0) * 100.0

            # Tail risk premium: (ES_R3 - ES_R2) / ES_R2
            es_r2 = row["R2_GaussCop_ES_975"]
            tail_premium_pct = ((es_r3 - es_r2) / es_r2) * 100.0

            comp_records.append({
                "Portfolio": port_name,
                "Horizon_Days": h,
                "Sqrt_Factor": sqrt_h,
                "ES975_Actual_R3": es_r3,
                "ES975_SqrtH_Scaled_R0": row["R0_SqrtH_Model_ES_975"],
                "Model_Scaling_Ratio": ratio_model,
                "Model_SqrtH_Underestimation_Pct": underest_model_pct,
                "ES975_Actual_Empirical_B0": es_b0,
                "ES975_SqrtH_Scaled_Empirical": row["R0_SqrtH_Emp_ES_975"],
                "Empirical_Scaling_Ratio": ratio_emp,
                "Empirical_SqrtH_Underestimation_Pct": underest_emp_pct,
                "Tail_Risk_Premium_Pct": tail_premium_pct,
                "SqrtH_Rule_Reliable": bool(abs(underest_model_pct) < 10.0 and abs(underest_emp_pct) < 10.0)
            })

    sqrt_comp_df = pd.DataFrame(comp_records)

    if save_tables:
        # Save CSV and Markdown tables
        os.makedirs(RESULTS_TABLES_DIR, exist_ok=True)
        ladder_csv = os.path.join(RESULTS_TABLES_DIR, "nested_risk_ladder.csv")
        sqrt_csv = os.path.join(RESULTS_TABLES_DIR, "sqrt_h_benchmark_comparison.csv")
        weights_csv = os.path.join(RESULTS_TABLES_DIR, "portfolio_weights.csv")

        risk_ladder_df.to_csv(ladder_csv, index=False)
        sqrt_comp_df.to_csv(sqrt_csv, index=False)
        weights_df.to_csv(weights_csv, index=False)

        try:
            with open(ladder_csv.replace(".csv", ".md"), "w", encoding="utf-8") as f:
                f.write("# Nested Risk Ladder: Multi-Horizon Portfolio VaR and Expected Shortfall\n\n")
                f.write(risk_ladder_df.round(5).to_markdown(index=False) + "\n")

            with open(sqrt_csv.replace(".csv", ".md"), "w", encoding="utf-8") as f:
                f.write("# Stage 14: Direct Evaluation of the Square-Root-of-Time Scaling Rule\n\n")
                f.write(sqrt_comp_df.round(4).to_markdown(index=False) + "\n")

            with open(weights_csv.replace(".csv", ".md"), "w", encoding="utf-8") as f:
                f.write("# Portfolio Weights: Primary Equal-Weighted and Robustness Specifications\n\n")
                f.write(weights_df.round(4).to_markdown(index=False) + "\n")
        except Exception as e:
            logger.warning(f"Failed to write markdown tables for simulation: {e}")

        logger.info(f"Saved nested risk ladder to {ladder_csv}")
        logger.info(f"Saved sqrt(h) benchmark comparison to {sqrt_csv}")
        logger.info(f"Saved portfolio weights to {weights_csv}")

    return risk_ladder_df, sqrt_comp_df, weights_df
