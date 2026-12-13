"""
Multivariate Copula Modeling Layer: Gaussian vs. Student-t Copulas across Investment Horizons.

Implements:
1. Stability evaluation of the 14-dimensional dependence structure via Kendall's tau inversion.
2. Transparent, data-driven hierarchical Kendall-tau clustering for core portfolio dimension reduction.
3. Multivariate Gaussian Copula calibration (benchmark).
4. Multivariate Student-t Copula calibration via Pseudo-Maximum Likelihood (primary tail model).
5. Exchangeable Clayton Copula lower-tail robustness checks.
6. Multi-horizon non-overlapping evaluation across decision-relevant horizons (1, 5, 10, 20 trading days).
"""

import os
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster

from config import (
    RANDOM_SEED,
    RESULTS_TABLES_DIR,
    RISK_HORIZONS,
    SECTOR_MAP,
    TICKERS
)
from src.horizons import construct_non_overlapping_horizon_returns
from src.utils import setup_logger

logger = setup_logger("copula")


def evaluate_dispersion_matrix_stability(
    R: np.ndarray,
    min_eig_threshold: float = 1e-4,
    cond_threshold: float = 500.0
) -> Dict[str, Union[float, bool]]:
    """
    Evaluate the numerical stability and spectral properties of a correlation/dispersion matrix.

    Parameters
    ----------
    R : np.ndarray
        d x d symmetric correlation matrix.
    min_eig_threshold : float, default=1e-4
        Threshold below which the matrix is considered near-singular.
    cond_threshold : float, default=500.0
        Threshold above which the matrix is considered ill-conditioned.

    Returns
    -------
    dict with spectral metrics: min_eig, max_eig, condition_number, determinant,
    is_positive_definite, is_numerically_stable.
    """
    eigvals = np.linalg.eigvalsh(R)
    min_eig = float(np.min(eigvals))
    max_eig = float(np.max(eigvals))
    
    # 2-norm condition number: ratio of largest to smallest eigenvalue
    cond_num = float(max_eig / max(min_eig, 1e-14)) if min_eig > 0 else float("inf")
    
    # Determinant via slogdet for numerical safety
    sign, logdet = np.linalg.slogdet(R)
    det = float(sign * np.exp(logdet)) if sign > 0 else 0.0

    is_pd = bool(min_eig > 0)
    is_stable = bool(is_pd and min_eig >= min_eig_threshold and cond_num <= cond_threshold)

    return {
        "min_eigenvalue": min_eig,
        "max_eigenvalue": max_eig,
        "condition_number": cond_num,
        "determinant": det,
        "is_positive_definite": is_pd,
        "is_numerically_stable": is_stable
    }


def invert_kendall_tau_to_linear_corr(tau_matrix: np.ndarray) -> np.ndarray:
    """
    Invert Kendall's tau rank correlation matrix to linear correlation:
        R_{ij} = sin(pi * tau_{ij} / 2)
    Ensures exact 1.0 on the diagonal and symmetric bounds in [-1, 1].
    """
    R = np.sin(np.pi * tau_matrix / 2.0)
    np.fill_diagonal(R, 1.0)
    # Ensure exact symmetry
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    return R


def hierarchical_kendall_clustering(
    tau_df: pd.DataFrame,
    n_clusters: int = 6,
    linkage_method: str = "ward"
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Transparent, data-driven dependence clustering using Kendall's tau distance:
        D_{ij} = sqrt(2 * (1 - tau_{ij}))

    Representative asset per cluster is selected strictly as the cluster medoid
    (the asset with the highest mean Kendall tau to all other members of the cluster),
    ensuring zero human discretion and zero lookahead.

    Parameters
    ----------
    tau_df : pd.DataFrame
        d x d Kendall's tau correlation matrix.
    n_clusters : int, default=6
        Target number of clusters (5-6 asset core representative portfolio).
    linkage_method : str, default='ward'
        Agglomerative clustering linkage ('ward', 'average', or 'complete').

    Returns
    -------
    cluster_df : pd.DataFrame
        Table mapping each asset to its Cluster ID and Cluster Medoid.
    representative_assets : List[str]
        List of representative medoid tickers.
    """
    tickers = list(tau_df.columns)
    d = len(tickers)
    tau_mat = tau_df.to_numpy()

    # Angular correlation distance
    D = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - tau_mat)))
    np.fill_diagonal(D, 0.0)
    condensed_D = squareform(D)

    Z = linkage(condensed_D, method=linkage_method)
    cluster_assignments = fcluster(Z, t=n_clusters, criterion="maxclust")

    records = []
    medoids = []

    for c in range(1, n_clusters + 1):
        member_indices = [i for i in range(d) if cluster_assignments[i] == c]
        members = [tickers[i] for i in member_indices]
        
        if len(members) == 1:
            medoid = members[0]
        else:
            sub_tau = tau_df.loc[members, members]
            # Medoid has maximal average correlation with cluster peers
            medoid = sub_tau.mean().idxmax()
        
        if medoid not in medoids:
            medoids.append(medoid)

        for member in members:
            records.append({
                "Ticker": member,
                "Sector": SECTOR_MAP.get(member, "Unknown"),
                "Cluster_ID": c,
                "Cluster_Size": len(members),
                "Cluster_Medoid": medoid,
                "Is_Representative": bool(member == medoid)
            })

    cluster_df = pd.DataFrame(records).sort_values(["Cluster_ID", "Ticker"]).reset_index(drop=True)
    return cluster_df, sorted(medoids)


def gaussian_copula_loglik(u: np.ndarray, R: np.ndarray) -> float:
    """
    Multivariate Gaussian copula log-likelihood:
        ln c_{Gauss}(u; R) = -0.5 * ln|R| - 0.5 * sum_t [ zeta_t^T (R^{-1} - I_d) zeta_t ]
    where zeta_{t,j} = Phi^{-1}(u_{t,j}).
    """
    N, d = u.shape
    u_clipped = np.clip(u, 1e-6, 1.0 - 1e-6)
    zeta = stats.norm.ppf(u_clipped)
    
    sign, logdet = np.linalg.slogdet(R)
    if sign <= 0:
        return -float("inf")
    
    R_inv = np.linalg.inv(R)
    quad = np.sum((zeta @ (R_inv - np.eye(d))) * zeta, axis=1)
    ll = -0.5 * N * logdet - 0.5 * np.sum(quad)
    return float(ll)


def student_t_copula_loglik(u: np.ndarray, R: np.ndarray, nu: float) -> float:
    """
    Multivariate Student-t copula log-likelihood:
        ln c_t(u; R, nu) = N * [ ln Gamma((nu+d)/2) + (d-1) ln Gamma(nu/2) - d ln Gamma((nu+1)/2) - 0.5 ln|R| ]
                           - ((nu+d)/2) sum_t ln(1 + x_t^T R^{-1} x_t / nu)
                           + ((nu+1)/2) sum_t sum_j ln(1 + x_{t,j}^2 / nu)
    where x_{t,j} = t_{nu}^{-1}(u_{t,j}).
    """
    if nu <= 2.0:
        return -float("inf")
    
    N, d = u.shape
    u_clipped = np.clip(u, 1e-6, 1.0 - 1e-6)
    x = stats.t.ppf(u_clipped, df=nu)
    
    sign, logdet = np.linalg.slogdet(R)
    if sign <= 0:
        return -float("inf")
    
    R_inv = np.linalg.inv(R)
    c_const = (
        gammaln((nu + d) / 2.0)
        + (d - 1) * gammaln(nu / 2.0)
        - d * gammaln((nu + 1) / 2.0)
        - 0.5 * logdet
    )
    
    quad_R = np.sum((x @ R_inv) * x, axis=1)
    term1 = -((nu + d) / 2.0) * np.log(1.0 + quad_R / nu)
    term2 = ((nu + 1) / 2.0) * np.sum(np.log(1.0 + (x ** 2) / nu), axis=1)
    
    ll = N * c_const + np.sum(term1 + term2)
    return float(ll)


def fit_student_t_copula(
    u: np.ndarray,
    R: np.ndarray,
    nu_bounds: Tuple[float, float] = (2.05, 50.0)
) -> Dict[str, Union[float, bool]]:
    """
    Estimate Student-t copula degrees of freedom via Pseudo-Maximum Likelihood (PML)
    using bounded scalar optimization.
    """
    def obj(nu):
        return -student_t_copula_loglik(u, R, nu)
    
    res = minimize_scalar(obj, bounds=nu_bounds, method="bounded")
    nu_hat = float(res.x)
    ll_t = float(-res.fun)
    converged = bool(res.success)
    
    return {
        "nu_dof": nu_hat,
        "log_likelihood": ll_t,
        "converged": converged
    }


def fit_multivariate_copulas_across_horizons(
    daily_returns: pd.DataFrame,
    horizons: List[int] = RISK_HORIZONS
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Fit and evaluate Gaussian and Student-t copulas across non-overlapping horizons.

    Returns
    -------
    stability_df : pd.DataFrame
        Spectral stability metrics for 14D Kendall tau inverted correlation.
    comparison_df : pd.DataFrame
        Gaussian vs. Student-t comparison table (LogLik, AIC, BIC, nu, LR stat, p-value).
    clustering_df : pd.DataFrame
        6-cluster core portfolio mapping.
    """
    tickers = list(daily_returns.columns)
    d = len(tickers)
    k_gauss = d * (d - 1) // 2  # correlation matrix free parameters
    k_t = k_gauss + 1           # plus degrees of freedom nu

    stability_records = []
    comparison_records = []

    # First evaluate clustering on daily returns (h=1) as benchmark core portfolio
    tau_daily = daily_returns.corr(method="kendall")
    clustering_df, core_assets = hierarchical_kendall_clustering(tau_daily, n_clusters=6, linkage_method="ward")

    for h in horizons:
        # Construct non-overlapping multi-day returns
        ret_h = construct_non_overlapping_horizon_returns(daily_returns, horizon=h)
        N_h = len(ret_h)
        
        # 1. Non-parametric Kendall's tau and inverted linear correlation
        tau_mat = ret_h.corr(method="kendall").to_numpy()
        R = invert_kendall_tau_to_linear_corr(tau_mat)
        
        # 2. Stability evaluation
        stab = evaluate_dispersion_matrix_stability(R)
        stability_records.append({
            "Horizon_Days": h,
            "N_Obs": N_h,
            "Dimension": d,
            "Min_Eigenvalue": stab["min_eigenvalue"],
            "Max_Eigenvalue": stab["max_eigenvalue"],
            "Condition_Number": stab["condition_number"],
            "Determinant": stab["determinant"],
            "Is_Positive_Definite": stab["is_positive_definite"],
            "Is_Numerically_Stable": stab["is_numerically_stable"],
            "Retain_14D": bool(stab["is_numerically_stable"])
        })

        # 3. Uniform pseudo-observations via rank transform (empirical PIT)
        u = ret_h.rank(pct=True).to_numpy() * (N_h / (N_h + 1.0))

        # 4. Fit Gaussian Copula (Benchmark)
        ll_gauss = gaussian_copula_loglik(u, R)
        aic_gauss = -2.0 * ll_gauss + 2.0 * k_gauss
        bic_gauss = -2.0 * ll_gauss + k_gauss * np.log(N_h)

        # 5. Fit Student-t Copula via PML
        t_fit = fit_student_t_copula(u, R)
        nu_hat = t_fit["nu_dof"]
        ll_t = t_fit["log_likelihood"]
        aic_t = -2.0 * ll_t + 2.0 * k_t
        bic_t = -2.0 * ll_t + k_t * np.log(N_h)

        # Likelihood Ratio test: H0: Gaussian copula (nu -> inf) vs H1: Student-t copula
        lr_stat = max(0.0, 2.0 * (ll_t - ll_gauss))
        lr_pval = float(1.0 - stats.chi2.cdf(lr_stat, df=1))

        # 6. Clayton lower-tail robustness check
        # Mean pairwise off-diagonal tau
        mask = ~np.eye(d, dtype=bool)
        mean_tau = float(np.mean(tau_mat[mask]))
        clayton_theta = float(2.0 * mean_tau / max(1e-4, (1.0 - mean_tau)))
        clayton_lambda_l = float(2.0 ** (-1.0 / clayton_theta)) if clayton_theta > 0 else 0.0

        comparison_records.append({
            "Horizon_Days": h,
            "N_Obs": N_h,
            "Dimension": d,
            "Gaussian_LogLik": ll_gauss,
            "Gaussian_AIC": aic_gauss,
            "Gaussian_BIC": bic_gauss,
            "StudentT_Nu_DoF": nu_hat,
            "StudentT_LogLik": ll_t,
            "StudentT_AIC": aic_t,
            "StudentT_BIC": bic_t,
            "Delta_AIC_t_vs_Gauss": aic_t - aic_gauss,  # Negative favors Student-t
            "LR_Stat_t_vs_Gauss": lr_stat,
            "LR_pvalue": lr_pval,
            "Clayton_Theta": clayton_theta,
            "Clayton_Lambda_L": clayton_lambda_l
        })

    stability_df = pd.DataFrame(stability_records)
    comparison_df = pd.DataFrame(comparison_records)

    # Save CSVs and Markdown tables
    os.makedirs(RESULTS_TABLES_DIR, exist_ok=True)
    out_stab_csv = os.path.join(RESULTS_TABLES_DIR, "copula_stability_14d.csv")
    out_comp_csv = os.path.join(RESULTS_TABLES_DIR, "copula_model_comparison.csv")
    out_clust_csv = os.path.join(RESULTS_TABLES_DIR, "copula_cluster_core_portfolio.csv")

    stability_df.to_csv(out_stab_csv, index=False)
    comparison_df.to_csv(out_comp_csv, index=False)
    clustering_df.to_csv(out_clust_csv, index=False)

    try:
        with open(out_stab_csv.replace(".csv", ".md"), "w", encoding="utf-8") as f:
            f.write("# 14-Dimensional Kendall Tau Copula Stability Diagnostics\n\n")
            f.write(stability_df.round(6).to_markdown(index=False) + "\n")

        with open(out_comp_csv.replace(".csv", ".md"), "w", encoding="utf-8") as f:
            f.write("# Multivariate Copula Model Comparison: Gaussian vs. Student-t\n\n")
            f.write(comparison_df.round(4).to_markdown(index=False) + "\n")

        with open(out_clust_csv.replace(".csv", ".md"), "w", encoding="utf-8") as f:
            f.write("# Hierarchical Kendall-Tau Core Portfolio Dimension Reduction\n\n")
            f.write(clustering_df.to_markdown(index=False) + "\n")
    except Exception as e:
        logger.warning(f"Failed to write markdown tables for copula: {e}")

    logger.info(f"Saved copula stability metrics to {out_stab_csv}")
    logger.info(f"Saved copula model comparison to {out_comp_csv}")
    logger.info(f"Saved core portfolio clustering to {out_clust_csv}")

    return stability_df, comparison_df, clustering_df
