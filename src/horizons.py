"""
Horizon Return Construction and Effective Sample Size Estimation.

Implements multi-horizon return aggregation for both overlapping and non-overlapping
sampling, and quantifies effective sample sizes accounting for serial dependence.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from config import INVESTIGATION_HORIZONS, TICKERS
from src.utils import setup_logger

logger = setup_logger("horizons")


def construct_overlapping_horizon_returns(
    daily_returns: pd.DataFrame,
    horizon: int
) -> pd.DataFrame:
    """
    Construct overlapping multi-day log returns over horizon h:
        r_{i,t}^{(h)} = sum_{k=0}^{h-1} r_{i, t-k}

    Parameters
    ----------
    daily_returns : pd.DataFrame
        T x d DataFrame of 1-day log returns.
    horizon : int
        Horizon in trading days (e.g. 1, 2, 4, 8, 16, 32).

    Returns
    -------
    pd.DataFrame of length (T - h + 1).
    """
    if horizon == 1:
        return daily_returns.copy()
    if horizon < 1:
        raise ValueError(f"Horizon must be >= 1, got {horizon}")
    if horizon > len(daily_returns):
        raise ValueError(f"Horizon {horizon} exceeds sample length {len(daily_returns)}")

    # Rolling sum of log returns
    h_returns = daily_returns.rolling(window=horizon).sum().dropna()
    return h_returns


def construct_non_overlapping_horizon_returns(
    daily_returns: pd.DataFrame,
    horizon: int
) -> pd.DataFrame:
    """
    Construct strictly non-overlapping multi-day log returns:
        r_{i, m}^{(h)} = sum_{t=(m-1)h}^{m h - 1} r_{i, t}  for m = 1, ..., floor(T/h)

    Parameters
    ----------
    daily_returns : pd.DataFrame
        T x d DataFrame of 1-day log returns.
    horizon : int
        Horizon in trading days.

    Returns
    -------
    pd.DataFrame of length floor(T / h), indexed by the end-date of each block.
    """
    if horizon == 1:
        return daily_returns.copy()
    if horizon < 1:
        raise ValueError(f"Horizon must be >= 1, got {horizon}")

    t_len = len(daily_returns)
    n_blocks = t_len // horizon
    if n_blocks == 0:
        raise ValueError(f"Horizon {horizon} exceeds sample size {t_len}")

    block_data = []
    block_dates = []

    for m in range(n_blocks):
        sub = daily_returns.iloc[m * horizon : (m + 1) * horizon]
        block_sum = sub.sum(axis=0)
        block_data.append(block_sum)
        block_dates.append(sub.index[-1])

    df_non_ovl = pd.DataFrame(block_data, index=block_dates)
    return df_non_ovl


def compute_effective_sample_sizes(
    daily_returns: pd.DataFrame,
    horizons: List[int] = INVESTIGATION_HORIZONS
) -> pd.DataFrame:
    """
    Compute raw, overlapping, non-overlapping, and effective sample sizes for each horizon.

    Effective sample size accounts for the (h-1)-step overlapping serial dependence:
        N_eff ≈ T / h

    Assesses statistical adequacy for 14-dimensional portfolio risk estimation
    (heuristic: N_eff >= 10 * d = 140 for joint estimation).
    """
    t_len = len(daily_returns)
    n_assets = len(daily_returns.columns)
    min_required_obs = 10 * n_assets  # 140 for 14 assets

    results = []
    for h in horizons:
        n_ovl = t_len - h + 1
        n_non_ovl = t_len // h
        # Effective sample size: Bartlett / overlapping adjustment factor
        # Under rolling sum of i.i.d. increments, Var(mean) is inflated by h,
        # so N_eff = T / h
        n_eff = float(t_len / h)

        if n_non_ovl >= min_required_obs:
            adequacy = "Strongly Supported (Joint 14D & Pairwise)"
        elif n_non_ovl >= 50:
            adequacy = "Adequate for Pairwise / Marginal Models"
        else:
            adequacy = "Statistically Inadequate for 14D (High Estimation Variance)"

        results.append({
            "Horizon_Days": h,
            "N_Overlapping": n_ovl,
            "N_NonOverlapping": n_non_ovl,
            "N_Effective": round(n_eff, 1),
            "DegreesOfFreedom_PerAsset": round(n_eff / n_assets, 2),
            "Statistical_Adequacy": adequacy
        })

    df = pd.DataFrame(results)
    return df
