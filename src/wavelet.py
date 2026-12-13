"""
Causal Haar Multiscale Decomposition (MODWT-style).

Implements strictly causal Haar multiscale filtering using only past observations.
Dyadic scales: 1, 2, 4, 8, 16, 32 trading days (2^j for j = 1, ..., J).

Mathematical Definition:
    V_0(t) = r_t
    V_j(t) = mean of the most recent 2^j returns (causal rolling mean)
    W_j(t) = V_{j-1}(t) - V_j(t)  for j = 1, ..., J

Exact Reconstruction Identity:
    r_t = V_J(t) + sum_{j=1}^J W_j(t)
"""

import os
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


def causal_haar_decompose(
    series: Union[np.ndarray, pd.Series],
    max_scale_exponent: int = 5,
    min_periods: Optional[int] = None
) -> Dict[str, Union[pd.DataFrame, pd.Series, np.ndarray, Dict[int, np.ndarray]]]:
    """
    Perform causal Haar multiscale decomposition on a 1D return series.

    Parameters
    ----------
    series : Union[np.ndarray, pd.Series]
        1D array or Series of returns r_t.
    max_scale_exponent : int, default=5
        Maximum scale exponent J. Dyadic scales will be 2^j for j = 1, ..., J.
        For J=5, scales are 2, 4, 8, 16, 32 (with base scale 2^0 = 1).
    min_periods : Optional[int], default=None
        Minimum observations required for rolling mean. If None, min_periods is set
        to 1 (expanding mean during warm-up), which preserves exact reconstruction
        for all t >= 0 while remaining 100% causal. If set to 2^j, returns NaN during
        the warm-up period.

    Returns
    -------
    dict with keys:
        - 'details': dict mapping scale j (1..J) to detail array W_j(t)
        - 'smooth': array of smooth approximation V_J(t)
        - 'scales': list of dyadic scales [2^1, ..., 2^J]
        - 'reconstruction': array of reconstructed returns V_J(t) + sum W_j(t)
        - 'is_pandas': bool indicating if input was pd.Series
        - 'index': pandas index if input was pd.Series, else None
    """
    is_pandas = isinstance(series, pd.Series)
    index = series.index if is_pandas else None
    values = np.asarray(series, dtype=np.float64)
    n = len(values)

    if n == 0:
        raise ValueError("Cannot decompose empty series.")

    v_levels = {}
    v_levels[0] = values.copy()

    # Compute causal rolling means V_j(t)
    # Using pandas rolling for robust handling of NaNs and causal window
    s = pd.Series(values)

    for j in range(1, max_scale_exponent + 1):
        window = 2 ** j
        mp = min_periods if min_periods is not None else 1
        # Rolling mean causal window: strictly past window observations [t - window + 1 : t + 1]
        v_j = s.rolling(window=window, min_periods=mp).mean().to_numpy()
        v_levels[j] = v_j

    # Compute wavelet details W_j(t) = V_{j-1}(t) - V_j(t)
    details = {}
    scales = []
    for j in range(1, max_scale_exponent + 1):
        details[j] = v_levels[j - 1] - v_levels[j]
        scales.append(2 ** j)

    smooth = v_levels[max_scale_exponent]

    # Reconstruct: V_J(t) + sum_{j=1}^J W_j(t)
    reconstruction = smooth.copy()
    for j in range(1, max_scale_exponent + 1):
        reconstruction = reconstruction + details[j]

    res = {
        "details": details,
        "smooth": smooth,
        "scales": scales,
        "max_scale_exponent": max_scale_exponent,
        "reconstruction": reconstruction,
        "original": values,
        "is_pandas": is_pandas,
        "index": index
    }

    if is_pandas:
        # Provide DataFrame format as well
        df_components = pd.DataFrame(index=index)
        for j in range(1, max_scale_exponent + 1):
            df_components[f"W_{2**j}"] = details[j]
        df_components[f"V_{2**max_scale_exponent}"] = smooth
        df_components["reconstruction"] = reconstruction
        df_components["original"] = values
        res["dataframe"] = df_components

    return res


def causal_haar_decompose_df(
    df: pd.DataFrame,
    max_scale_exponent: int = 5
) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Decompose multiple return series in a DataFrame.

    Returns dict mapping:
        - 'details': dict mapping scale 2^j to DataFrame of details across all columns
        - 'smooth': DataFrame of smooth approximations V_J across all columns
        - 'reconstruction': DataFrame of reconstructed series
    """
    columns = df.columns
    index = df.index
    scales = [2 ** j for j in range(1, max_scale_exponent + 1)]

    details_by_scale = {s: pd.DataFrame(index=index, columns=columns, dtype=np.float64) for s in scales}
    smooth_df = pd.DataFrame(index=index, columns=columns, dtype=np.float64)
    reconstruction_df = pd.DataFrame(index=index, columns=columns, dtype=np.float64)

    for col in columns:
        decomp = causal_haar_decompose(df[col], max_scale_exponent=max_scale_exponent)
        for j in range(1, max_scale_exponent + 1):
            s = 2 ** j
            details_by_scale[s][col] = decomp["details"][j]
        smooth_df[col] = decomp["smooth"]
        reconstruction_df[col] = decomp["reconstruction"]

    return {
        "details": details_by_scale,
        "smooth": smooth_df,
        "reconstruction": reconstruction_df,
        "scales": scales
    }


def verify_reconstruction(
    original: Union[np.ndarray, pd.Series],
    reconstruction: Union[np.ndarray, pd.Series],
    tol: float = 1e-12
) -> Tuple[bool, float]:
    """
    Verify the exact reconstruction identity r_t = V_J(t) + sum W_j(t).

    Returns
    -------
    (is_valid, max_absolute_error)
    """
    orig = np.asarray(original, dtype=np.float64)
    recon = np.asarray(reconstruction, dtype=np.float64)

    # Ignore NaNs if any exist during warm-up
    valid_mask = np.isfinite(orig) & np.isfinite(recon)
    if not np.any(valid_mask):
        return False, float("nan")

    abs_err = np.abs(orig[valid_mask] - recon[valid_mask])
    max_err = float(np.max(abs_err))
    is_valid = max_err < tol
    return is_valid, max_err


def verify_causality_prefix_invariance(
    series: Union[np.ndarray, pd.Series],
    prefix_length: int,
    max_scale_exponent: int = 5,
    tol: float = 1e-12
) -> Tuple[bool, float]:
    """
    Verify prefix invariance / causality.

    Given a full series of length N and a prefix of length T_sub < N:
    Decompose the full series -> get details and smooth for t in [0, T_sub - 1].
    Decompose the prefix series -> get details and smooth for t in [0, T_sub - 1].
    Verify that they are identical within floating point tolerance.

    Returns
    -------
    (is_causal, max_discrepancy)
    """
    full_decomp = causal_haar_decompose(series, max_scale_exponent=max_scale_exponent)
    prefix_series = series[:prefix_length] if isinstance(series, np.ndarray) else series.iloc[:prefix_length]
    prefix_decomp = causal_haar_decompose(prefix_series, max_scale_exponent=max_scale_exponent)

    max_diff = 0.0
    for j in range(1, max_scale_exponent + 1):
        diff_w = np.abs(full_decomp["details"][j][:prefix_length] - prefix_decomp["details"][j])
        valid_w = diff_w[np.isfinite(diff_w)]
        if len(valid_w) > 0:
            max_diff = max(max_diff, float(np.max(valid_w)))

    diff_v = np.abs(full_decomp["smooth"][:prefix_length] - prefix_decomp["smooth"])
    valid_v = diff_v[np.isfinite(diff_v)]
    if len(valid_v) > 0:
        max_diff = max(max_diff, float(np.max(valid_v)))

    return (max_diff < tol), max_diff


def compute_scale_variance_contributions(
    decomposition: Dict
) -> pd.DataFrame:
    """
    Compute sample variance of each detail level W_j and smooth V_J,
    along with variance contribution percentage relative to total variance.
    """
    details = decomposition["details"]
    smooth = decomposition["smooth"]
    original = decomposition["original"]
    scales = decomposition["scales"]

    # Valid mask where all components are finite
    valid = np.isfinite(original)
    for j in details:
        valid = valid & np.isfinite(details[j])
    valid = valid & np.isfinite(smooth)

    orig_var = np.var(original[valid], ddof=1)
    results = []

    for j, s in enumerate(scales, 1):
        w_var = np.var(details[j][valid], ddof=1)
        results.append({
            "Component": f"W_{s} ({s}d)",
            "Scale_Days": s,
            "Type": "Detail",
            "Variance": w_var,
            "Pct_Original_Variance": (w_var / orig_var) * 100 if orig_var > 0 else 0.0
        })

    v_var = np.var(smooth[valid], ddof=1)
    results.append({
        "Component": f"V_{scales[-1]} (Smooth >{scales[-1]}d)",
        "Scale_Days": scales[-1],
        "Type": "Smooth",
        "Variance": v_var,
        "Pct_Original_Variance": (v_var / orig_var) * 100 if orig_var > 0 else 0.0
    })

    df = pd.DataFrame(results)
    return df


def generate_wavelet_tables(
    returns_df: pd.DataFrame,
    out_variance_csv: Optional[str] = None,
    out_dependence_csv: Optional[str] = None,
    max_scale_exponent: int = 5
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate multiscale variance decomposition and scale-by-scale dependence tables.
    """
    decomp = causal_haar_decompose_df(returns_df, max_scale_exponent=max_scale_exponent)
    scales = decomp["scales"]
    tickers = list(returns_df.columns)
    d = len(tickers)

    # 1. Variance Contribution Table
    var_records = []
    for col in tickers:
        tot_var = returns_df[col].var(ddof=1)
        row = {"Ticker": col, "Total_Variance": tot_var}
        for s in scales:
            w_var = decomp["details"][s][col].var(ddof=1)
            row[f"Var_W_{s}"] = w_var
            row[f"Pct_W_{s}"] = (w_var / tot_var) * 100 if tot_var > 0 else 0.0
        v_var = decomp["smooth"][col].var(ddof=1)
        row[f"Var_V_{scales[-1]}"] = v_var
        row[f"Pct_V_{scales[-1]}"] = (v_var / tot_var) * 100 if tot_var > 0 else 0.0
        var_records.append(row)

    # Add Universe Average row
    avg_row = {"Ticker": "UNIVERSE_MEAN", "Total_Variance": np.mean([r["Total_Variance"] for r in var_records])}
    for s in scales:
        avg_row[f"Var_W_{s}"] = np.mean([r[f"Var_W_{s}"] for r in var_records])
        avg_row[f"Pct_W_{s}"] = np.mean([r[f"Pct_W_{s}"] for r in var_records])
    avg_row[f"Var_V_{scales[-1]}"] = np.mean([r[f"Var_V_{scales[-1]}"] for r in var_records])
    avg_row[f"Pct_V_{scales[-1]}"] = np.mean([r[f"Pct_V_{scales[-1]}"] for r in var_records])
    var_records.append(avg_row)

    var_df = pd.DataFrame(var_records)

    # 2. Dependence by Scale Table
    dep_records = []
    triu_idx = np.triu_indices(d, k=1)

    all_components = [(f"W_{s}", f"{s} trading days", decomp["details"][s]) for s in scales]
    all_components.append((f"V_{scales[-1]}", f">{scales[-1]} trading days (Smooth)", decomp["smooth"]))

    for comp_name, desc, comp_df in all_components:
        corr_pearson = comp_df.corr(method="pearson").to_numpy()[triu_idx]
        corr_kendall = comp_df.corr(method="kendall").to_numpy()[triu_idx]
        corr_spearman = comp_df.corr(method="spearman").to_numpy()[triu_idx]

        # Equal-weighted portfolio of this component
        port_comp = comp_df.mean(axis=1)
        port_var = port_comp.var(ddof=1)
        mean_asset_var = comp_df.var(ddof=1).mean()
        # Diversification ratio: port_var / mean_asset_var (ranges from 1/d to 1)
        div_ratio = port_var / mean_asset_var if mean_asset_var > 0 else 1.0

        dep_records.append({
            "Component": comp_name,
            "Timescale": desc,
            "Mean_Kendall_Tau": float(np.mean(corr_kendall)),
            "Median_Kendall_Tau": float(np.median(corr_kendall)),
            "Mean_Pearson_R": float(np.mean(corr_pearson)),
            "Median_Pearson_R": float(np.median(corr_pearson)),
            "Mean_Spearman_Rho": float(np.mean(corr_spearman)),
            "Min_Pearson_R": float(np.min(corr_pearson)),
            "Max_Pearson_R": float(np.max(corr_pearson)),
            "Portfolio_Diversification_Ratio": float(div_ratio)
        })

    dep_df = pd.DataFrame(dep_records)

    if out_variance_csv:
        os.makedirs(os.path.dirname(out_variance_csv), exist_ok=True)
        var_df.to_csv(out_variance_csv, index=False)
    if out_dependence_csv:
        os.makedirs(os.path.dirname(out_dependence_csv), exist_ok=True)
        dep_df.to_csv(out_dependence_csv, index=False)

    return var_df, dep_df
