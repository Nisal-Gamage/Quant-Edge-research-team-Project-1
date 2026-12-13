"""
Return Construction, Descriptive Statistics, and Cross-Asset Dependence Tables.
"""

import os
from typing import Dict, Tuple
import pandas as pd
import numpy as np
from scipy import stats

from config import (
    DATA_CLEAN_DIR,
    RESULTS_TABLES_DIR,
    TICKERS,
    SECTOR_MAP
)
from src.utils import setup_logger

logger = setup_logger("returns")


def compute_log_returns(
    prices_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Compute daily log returns: r_{i,t} = log(P_{i,t} / P_{i,t-1}).
    Guarantees no returns are computed from invalid or zero prices.
    """
    # Replace non-positive prices with NaN to avoid log of zero or negative
    valid_prices = prices_df.copy()
    valid_prices[valid_prices <= 0] = np.nan

    log_prices = np.log(valid_prices)
    returns = log_prices.diff()
    return returns


def generate_returns_and_dependence(
    adj_prices_df: pd.DataFrame,
    clean_dir: str = DATA_CLEAN_DIR,
    tables_dir: str = RESULTS_TABLES_DIR
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Construct cleaned return series, descriptive statistics, and correlation matrices.

    Returns
    -------
    common_returns : pd.DataFrame
        Cleaned log returns for the common 14-company period (no missing values).
    stats_df : pd.DataFrame
        Descriptive statistics for each company.
    pearson_df : pd.DataFrame
        14x14 Pearson correlation matrix.
    spearman_df : pd.DataFrame
        14x14 Spearman rank correlation matrix.
    kendall_df : pd.DataFrame
        14x14 Kendall tau correlation matrix.
    """
    os.makedirs(clean_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    # 1. Master return series (all dates)
    returns_master = compute_log_returns(adj_prices_df)
    returns_master.to_csv(os.path.join(clean_dir, "returns_master.csv"))

    # 2. Common 14-company return panel (drop rows with any NaN across the 14 stocks)
    common_returns = returns_master.dropna().copy()
    common_returns.to_csv(os.path.join(clean_dir, "returns_clean.csv"))
    logger.info(f"Common 14-company return panel: {len(common_returns)} sessions ({common_returns.index[0].strftime('%Y-%m-%d')} to {common_returns.index[-1].strftime('%Y-%m-%d')})")

    # 3. Descriptive Statistics
    stats_list = []
    for col in TICKERS:
        r = common_returns[col].dropna()
        n = len(r)
        mean_daily = float(r.mean())
        mean_ann = mean_daily * 252
        std_daily = float(r.std(ddof=1))
        std_ann = std_daily * np.sqrt(252)
        skew = float(stats.skew(r))
        kurt = float(stats.kurtosis(r))  # Excess kurtosis (Fisher)
        min_val = float(r.min())
        max_val = float(r.max())
        q01 = float(np.percentile(r, 1))
        q05 = float(np.percentile(r, 5))

        stats_list.append({
            "Ticker": col,
            "Sector": SECTOR_MAP.get(col, "Unknown"),
            "N_Obs": n,
            "Mean_Daily_Pct": mean_daily * 100,
            "Mean_Annual_Pct": mean_ann * 100,
            "Std_Daily_Pct": std_daily * 100,
            "Std_Annual_Pct": std_ann * 100,
            "Skewness": skew,
            "Excess_Kurtosis": kurt,
            "Min_Pct": min_val * 100,
            "Max_Pct": max_val * 100,
            "Q01_Pct": q01 * 100,
            "Q05_Pct": q05 * 100
        })

    stats_df = pd.DataFrame(stats_list)
    stats_df.to_csv(os.path.join(tables_dir, "descriptive_statistics.csv"), index=False)

    try:
        stats_md = stats_df.to_markdown(index=False)
    except Exception:
        stats_md = stats_df.to_string(index=False)
    with open(os.path.join(tables_dir, "descriptive_statistics.md"), "w", encoding="utf-8") as f:
        f.write("# Descriptive Statistics: 14 CSE Companies (Common Sample 2017-2026)\n\n" + stats_md + "\n")

    # 4. Dependence Matrices (Pearson, Spearman, Kendall Tau)
    pearson_df = common_returns.corr(method="pearson")
    spearman_df = common_returns.corr(method="spearman")
    kendall_df = common_returns.corr(method="kendall")

    pearson_df.to_csv(os.path.join(tables_dir, "pearson_correlation.csv"))
    spearman_df.to_csv(os.path.join(tables_dir, "spearman_correlation.csv"))
    kendall_df.to_csv(os.path.join(tables_dir, "kendall_tau.csv"))

    for name, df_corr in [
        ("pearson_correlation", pearson_df),
        ("spearman_correlation", spearman_df),
        ("kendall_tau", kendall_df)
    ]:
        try:
            md_table = df_corr.round(4).to_markdown()
        except Exception:
            md_table = df_corr.round(4).to_string()
        with open(os.path.join(tables_dir, f"{name}.md"), "w", encoding="utf-8") as f:
            f.write(f"# Cross-Company {name.replace('_', ' ').title()} Matrix\n\n{md_table}\n")

    logger.info("Saved descriptive statistics and dependence matrices (Pearson, Spearman, Kendall Tau).")
    return common_returns, stats_df, pearson_df, spearman_df, kendall_df
