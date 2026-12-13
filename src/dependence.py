"""
Finite-Level Lower-Tail Concordance and Excess Tail Dependence Framework.

Implements non-parametric lower-tail copula concordance C_hat(q,q),
calibrated Gaussian benchmark C_Gaussian(q,q; rho = sin(pi * tau / 2)),
excess lower-tail statistic E_L(q; h) = [C_hat(q,q) - C_Gaussian(q,q)] / q,
block bootstrap confidence intervals, and Holm-Bonferroni multiple testing control.
"""

import os
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm, multivariate_normal

from config import (
    INVESTIGATION_HORIZONS,
    LOWER_TAIL_QUANTILES,
    RANDOM_SEED,
    RESULTS_TABLES_DIR,
    TICKERS
)
from src.horizons import construct_overlapping_horizon_returns
from src.utils import setup_logger

logger = setup_logger("dependence")


def empirical_tail_concordance(
    u_i: np.ndarray,
    u_j: np.ndarray,
    q: float
) -> float:
    """
    Compute non-parametric empirical copula lower-tail concordance:
        C_hat(q, q) = (1 / N) sum_{t=1}^N 1{U_{i,t} <= q and U_{j,t} <= q}
    """
    valid = np.isfinite(u_i) & np.isfinite(u_j)
    if not np.any(valid):
        return float("nan")
    n = np.sum(valid)
    joint_crash = (u_i[valid] <= q) & (u_j[valid] <= q)
    return float(np.sum(joint_crash) / n)


def gaussian_copula_concordance(
    tau: float,
    q: float
) -> Tuple[float, float]:
    """
    Compute bivariate Gaussian copula concordance at (q, q) calibrated
    via Kendall's tau inversion:
        rho_hat = sin(pi * tau_hat / 2)
        C_Gaussian(q, q; rho) = Phi_2(Phi^{-1}(q), Phi^{-1}(q); rho)

    Uses Owen's T function (Owen 1956) for exact deterministic calculation
    to floating-point machine precision without numerical integration variance:
        Phi_2(z, z; rho) = Phi(z) - 2 * T(z, sqrt((1 - rho) / (1 + rho))) for z <= 0.

    Returns
    -------
    (c_gauss, rho_calibrated)
    """
    from scipy.special import owens_t

    # Invert Kendall tau to Gaussian linear correlation
    rho = float(np.sin(np.pi * tau / 2.0))
    # Clamp to avoid numerical singularity at +/- 1
    rho = float(np.clip(rho, -0.9999, 0.9999))

    z_q = float(norm.ppf(q))
    if z_q <= 0:
        a = float(np.sqrt((1.0 - rho) / (1.0 + rho)))
        c_gauss = float(q - 2.0 * owens_t(z_q, a))
    else:
        # Symmetry for upper tail if q > 0.5
        a = float(np.sqrt((1.0 - rho) / (1.0 + rho)))
        c_gauss = float(2.0 * q - 1.0 + (1.0 - q - 2.0 * owens_t(-z_q, a)))

    c_gauss = max(0.0, min(float(q), c_gauss))
    return c_gauss, rho



def excess_lower_tail_dependence(
    r_i: np.ndarray,
    r_j: np.ndarray,
    q: float
) -> Dict[str, float]:
    """
    Calculate finite-level excess lower-tail dependence statistic:
        E_L(q) = [C_hat(q, q) - C_Gaussian(q, q; rho)] / q
    """
    valid = np.isfinite(r_i) & np.isfinite(r_j)
    x = r_i[valid]
    y = r_j[valid]
    n = len(x)

    if n < 10:
        return {"c_hat": float("nan"), "c_gauss": float("nan"), "e_l": float("nan"), "tau": float("nan"), "rho": float("nan")}

    # Uniform pseudo-observations (empirical probability integral transform)
    # Using rank / (N + 1) to strictly avoid boundary 1.0
    u_i = stats.rankdata(x) / (n + 1.0)
    u_j = stats.rankdata(y) / (n + 1.0)

    c_hat = empirical_tail_concordance(u_i, u_j, q)
    tau, _ = stats.kendalltau(x, y)
    if np.isnan(tau):
        tau = 0.0

    c_gauss, rho = gaussian_copula_concordance(tau, q)
    e_l = (c_hat - c_gauss) / q

    return {
        "c_hat": c_hat,
        "c_gauss": c_gauss,
        "e_l": e_l,
        "tau": tau,
        "rho": rho,
        "n_obs": n
    }


def compute_tail_dependence_panel(
    returns_df: pd.DataFrame,
    horizons: List[int] = [1, 2, 4, 8, 16, 32],
    q_levels: List[float] = [0.05, 0.10],
    overlapping: bool = True
) -> pd.DataFrame:
    """
    Compute finite-level tail dependence across all 91 asset pairs,
    horizons, and tail quantiles.
    """
    tickers = list(returns_df.columns)
    d = len(tickers)
    records = []

    for h in horizons:
        if overlapping:
            h_rets = construct_overlapping_horizon_returns(returns_df, horizon=h)
        else:
            from src.horizons import construct_non_overlapping_horizon_returns
            h_rets = construct_non_overlapping_horizon_returns(returns_df, horizon=h)

        n_samples = len(h_rets)

        for q in q_levels:
            for i in range(d):
                for j in range(i + 1, d):
                    t_i = tickers[i]
                    t_j = tickers[j]
                    res = excess_lower_tail_dependence(
                        h_rets[t_i].to_numpy(),
                        h_rets[t_j].to_numpy(),
                        q=q
                    )

                    records.append({
                        "Horizon_Days": h,
                        "Quantile_q": q,
                        "Ticker_1": t_i,
                        "Ticker_2": t_j,
                        "Pair": f"{t_i} - {t_j}",
                        "N_Obs": n_samples,
                        "Kendall_Tau": res["tau"],
                        "Calibrated_Rho": res["rho"],
                        "C_Empirical": res["c_hat"],
                        "C_Gaussian": res["c_gauss"],
                        "Excess_Tail_E_L": res["e_l"],
                        "Excess_Probability_Ratio": res["c_hat"] / res["c_gauss"] if res["c_gauss"] > 0 else float("nan")
                    })

    df = pd.DataFrame(records)
    return df


def circular_block_bootstrap_tail_stat(
    returns_matrix: np.ndarray,
    q: float,
    block_length: int,
    n_boot: int = 1000,
    seed: int = RANDOM_SEED
) -> Tuple[float, float, float, float, float]:
    """
    Perform circular block bootstrap for average universe excess tail dependence E_bar_L(q).

    Returns
    -------
    (point_est, std_err, ci_lower_95, ci_upper_95, p_value_greater_zero)
    """
    rng = np.random.default_rng(seed)
    n, d = returns_matrix.shape
    triu_idx = np.triu_indices(d, k=1)
    num_pairs = len(triu_idx[0])

    # 1. Point estimate on original sample
    ranks = stats.rankdata(returns_matrix, axis=0) / (n + 1.0)
    tau_mat = pd.DataFrame(returns_matrix).corr(method="kendall").to_numpy()
    c_gauss_orig = np.zeros(num_pairs)
    for idx in range(num_pairs):
        i = triu_idx[0][idx]
        j = triu_idx[1][idx]
        c_gauss_orig[idx], _ = gaussian_copula_concordance(tau_mat[i, j], q)

    I_q_orig = (ranks <= q).astype(float)
    c_hat_mat = (I_q_orig.T @ I_q_orig) / n
    e_l_orig = (c_hat_mat[triu_idx] - c_gauss_orig) / q
    point_est = float(np.mean(e_l_orig))

    # 2. Circular block bootstrap replications
    n_blocks = int(np.ceil(n / block_length))
    boot_means = np.zeros(n_boot)

    for b_idx in range(n_boot):
        start_indices = rng.integers(0, n, size=n_blocks)
        sampled_indices = []
        for s in start_indices:
            block = [(s + k) % n for k in range(block_length)]
            sampled_indices.extend(block)
        boot_idx = np.array(sampled_indices[:n])
        boot_sample = returns_matrix[boot_idx, :]

        boot_ranks = stats.rankdata(boot_sample, axis=0) / (n + 1.0)
        I_q_b = (boot_ranks <= q).astype(float)
        c_hat_b_mat = (I_q_b.T @ I_q_b) / n
        boot_el = (c_hat_b_mat[triu_idx] - c_gauss_orig) / q
        boot_means[b_idx] = np.mean(boot_el)

    std_err = float(np.std(boot_means, ddof=1))
    ci_lower = float(np.percentile(boot_means, 2.5))
    ci_upper = float(np.percentile(boot_means, 97.5))
    p_val = float(np.mean(boot_means <= 0.0))

    return point_est, std_err, ci_lower, ci_upper, p_val


def holm_bonferroni_correction(
    p_values: List[float],
    alpha: float = 0.05
) -> Tuple[List[float], List[bool]]:
    """
    Apply Holm-Bonferroni step-down procedure to control Family-Wise Error Rate (FWER).

    Returns
    -------
    (adjusted_p_values, significant_flags)
    """
    m = len(p_values)
    # Sort indices
    sorted_indices = np.argsort(p_values)
    adj_p = np.zeros(m)
    significant = np.zeros(m, dtype=bool)

    running_max = 0.0
    for rank, idx in enumerate(sorted_indices):
        p = p_values[idx]
        adj = p * (m - rank)
        running_max = max(running_max, adj)
        adj_p[idx] = min(running_max, 1.0)

    significant = adj_p <= alpha
    return adj_p.tolist(), significant.tolist()


def run_full_tail_dependence_analysis(
    returns_df: pd.DataFrame,
    horizons: List[int] = [1, 2, 4, 8, 16, 32],
    q_levels: List[float] = [0.05, 0.10],
    n_boot: int = 500,
    out_tail_csv: Optional[str] = None,
    out_ci_csv: Optional[str] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run full tail dependence suite across pairs and calculate bootstrap CIs and multiple testing corrections.
    """
    if out_tail_csv is None:
        out_tail_csv = os.path.join(RESULTS_TABLES_DIR, "tail_dependence.csv")
    if out_ci_csv is None:
        out_ci_csv = os.path.join(RESULTS_TABLES_DIR, "tail_dependence_ci.csv")

    logger.info("Computing pairwise finite-level tail dependence across horizons...")
    pairs_df = compute_tail_dependence_panel(returns_df, horizons=horizons, q_levels=q_levels)

    # Compute Universe-Average Bootstrap CIs for pre-specified primary and exploratory comparisons
    logger.info(f"Computing circular block bootstrap CIs (n_boot={n_boot})...")
    ci_records = []
    p_vals_primary = []
    indices_primary = []

    for h in horizons:
        h_rets = construct_overlapping_horizon_returns(returns_df, horizon=h)
        r_mat = h_rets.to_numpy()
        block_len = max(2, int(h * 1.5))

        for q in q_levels:
            pt, se, ci_low, ci_high, p_val = circular_block_bootstrap_tail_stat(
                r_mat, q=q, block_length=block_len, n_boot=n_boot, seed=RANDOM_SEED
            )
            is_primary = (q == 0.05 and h in [1, 4, 16])

            record = {
                "Horizon_Days": h,
                "Quantile_q": q,
                "Is_Primary_Hypothesis": is_primary,
                "Mean_Excess_E_L": pt,
                "Bootstrap_StdError": se,
                "CI_95_Lower": ci_low,
                "CI_95_Upper": ci_high,
                "P_Value_Raw": p_val,
                "Block_Length": block_len
            }
            ci_records.append(record)

    ci_df = pd.DataFrame(ci_records)

    # Apply Holm-Bonferroni correction to primary hypotheses (q=0.05, h in [1, 4, 16])
    primary_mask = ci_df["Is_Primary_Hypothesis"]
    primary_p = ci_df.loc[primary_mask, "P_Value_Raw"].tolist()
    adj_p, sig_flags = holm_bonferroni_correction(primary_p, alpha=0.05)

    ci_df["P_Value_Holm_Adj"] = float("nan")
    ci_df["Significant_FWER_05"] = False
    ci_df.loc[primary_mask, "P_Value_Holm_Adj"] = adj_p
    ci_df.loc[primary_mask, "Significant_FWER_05"] = sig_flags

    os.makedirs(os.path.dirname(out_tail_csv), exist_ok=True)
    pairs_df.to_csv(out_tail_csv, index=False)
    ci_df.to_csv(out_ci_csv, index=False)

    logger.info(f"Saved tail dependence pairs to {out_tail_csv}")
    logger.info(f"Saved bootstrap confidence intervals and Holm correction to {out_ci_csv}")

    return pairs_df, ci_df
