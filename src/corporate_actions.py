"""
Corporate Action Adjustment and Audit Trail Layer for CSE Universe.

Implements verified corporate actions (share subdivisions / splits) for CSE equities
to eliminate artificial price cliffs while preserving genuine price dynamics.
Maintains full audit trails and dual raw/adjusted price series.
"""

import os
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np

from config import (
    DATA_RAW_DIR,
    DATA_CLEAN_DIR,
    RESULTS_AUDIT_DIR,
    TICKERS
)
from src.utils import setup_logger

logger = setup_logger("corporate_actions")

# Verified Colombo Stock Exchange (CSE) Corporate Actions
# Sourced from official CSE filings, announcements, and price audit
VERIFIED_CORPORATE_ACTIONS = [
    {
        "Ticker": "CFIN.N0000",
        "Company": "Central Finance Company PLC",
        "Effective_Date": "2016-07-22",
        "Action_Type": "Subdivision",
        "Split_Ratio": "2-for-1",
        "Split_Factor": 2.0,
        "Pre_Split_Close": 223.0,
        "Post_Split_Close": 112.0,
        "Unadjusted_Return": -0.4978,
        "Adjusted_Return": +0.0058,
        "Notes": "2-for-1 share split following CSE book closure from 2016-07-18 to 2016-07-21."
    },
    {
        "Ticker": "HAYL.N0000",
        "Company": "Hayleys PLC",
        "Effective_Date": "2021-02-16",
        "Action_Type": "Subdivision",
        "Split_Ratio": "10-for-1",
        "Split_Factor": 10.0,
        "Pre_Split_Close": 675.0,
        "Post_Split_Close": 66.0,
        "Unadjusted_Return": -0.9022,
        "Adjusted_Return": -0.0306,
        "Notes": "10-for-1 share subdivision following book closure from 2021-02-11 to 2021-02-15; volume surged 10x."
    },
    {
        "Ticker": "SAMP.N0000",
        "Company": "Sampath Bank PLC",
        "Effective_Date": "2021-03-23",
        "Action_Type": "Subdivision",
        "Split_Ratio": "3-for-1",
        "Split_Factor": 3.0,
        "Pre_Split_Close": 154.5,
        "Post_Split_Close": 51.3,
        "Unadjusted_Return": -0.6680,
        "Adjusted_Return": -0.0023,
        "Notes": "3-for-1 share subdivision following book closure from 2021-03-18 to 2021-03-22."
    },
    {
        "Ticker": "JKH.N0000",
        "Company": "John Keells Holdings PLC",
        "Effective_Date": "2024-11-06",
        "Action_Type": "Subdivision",
        "Split_Ratio": "10-for-1",
        "Split_Factor": 10.0,
        "Pre_Split_Close": 212.5,
        "Post_Split_Close": 21.3,
        "Unadjusted_Return": -0.8998,
        "Adjusted_Return": +0.0024,
        "Notes": "10-for-1 share subdivision following book closure from 2024-10-30 to 2024-11-05; 57.8M shares traded on resumption."
    },
    {
        "Ticker": "HHL.N0000",
        "Company": "Hemas Holdings PLC",
        "Effective_Date": "2025-05-07",
        "Action_Type": "Subdivision",
        "Split_Ratio": "5-for-1",
        "Split_Factor": 5.0,
        "Pre_Split_Close": 121.5,
        "Post_Split_Close": 24.5,
        "Unadjusted_Return": -0.7984,
        "Adjusted_Return": +0.0061,
        "Notes": "5-for-1 share subdivision following book closure from 2025-04-30 to 2025-05-06."
    }
]


def build_corporate_actions_audit_table(
    out_csv: str = os.path.join(RESULTS_AUDIT_DIR, "corporate_actions.csv")
) -> pd.DataFrame:
    """Save verified corporate actions audit table."""
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df = pd.DataFrame(VERIFIED_CORPORATE_ACTIONS)
    df.to_csv(out_csv, index=False)
    logger.info(f"Saved verified corporate actions audit trail to {out_csv}")
    return df


def process_clean_and_adjusted_series(
    raw_dir: str = DATA_RAW_DIR,
    clean_dir: str = DATA_CLEAN_DIR,
    tickers: List[str] = TICKERS
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Construct dual raw and adjusted price series for all 14 tickers,
    along with trade status indicator (differentiating trading vs non-trading days).

    Returns
    -------
    raw_prices_df : pd.DataFrame
        DataFrame of raw prices (using VWAP on zero-close non-trading days).
    adj_prices_df : pd.DataFrame
        DataFrame of split-adjusted prices.
    trade_status_df : pd.DataFrame
        DataFrame of boolean indicators (True if trades occurred, False if zero-volume day).
    """
    os.makedirs(clean_dir, exist_ok=True)
    actions_df = build_corporate_actions_audit_table()

    # Create mapping of ticker -> list of (split_date, factor)
    splits_by_ticker: Dict[str, List[Tuple[pd.Timestamp, float]]] = {t: [] for t in tickers}
    for action in VERIFIED_CORPORATE_ACTIONS:
        t = action["Ticker"]
        dt = pd.to_datetime(action["Effective_Date"])
        factor = float(action["Split_Factor"])
        splits_by_ticker[t].append((dt, factor))

    # Read all tickers and align to master date index
    raw_series = {}
    adj_series = {}
    trade_status = {}

    for t in tickers:
        fpath = os.path.join(raw_dir, f"{t}.csv")
        df = pd.read_csv(fpath)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        df.set_index("Date", inplace=True)

        # Economic Price:
        # On days where Close > 0, price is Close.
        # On zero-close days (non-trading or block crossing), price is VWAP (the prevailing reference valuation).
        raw_p = df["Close"].copy()
        zero_mask = raw_p <= 0
        raw_p[zero_mask] = df.loc[zero_mask, "VWAP"]

        # Track trade status: True if actual volume traded, False if zero volume
        is_traded = df["Volume"] > 0

        # Adjust for corporate actions:
        # For an S-for-1 split at date t*, all prices prior to t* are scaled by (1 / S)
        adj_p = raw_p.copy()
        for split_dt, factor in splits_by_ticker[t]:
            pre_split_mask = df.index < split_dt
            adj_p[pre_split_mask] = adj_p[pre_split_mask] / factor

        raw_series[t] = raw_p
        adj_series[t] = adj_p
        trade_status[t] = is_traded

    raw_prices_df = pd.DataFrame(raw_series)
    adj_prices_df = pd.DataFrame(adj_series)
    trade_status_df = pd.DataFrame(trade_status)

    # Save to data/clean/
    raw_prices_df.to_csv(os.path.join(clean_dir, "prices_raw.csv"))
    adj_prices_df.to_csv(os.path.join(clean_dir, "prices_clean.csv"))
    trade_status_df.to_csv(os.path.join(clean_dir, "trade_status.csv"))

    logger.info(f"Saved dual prices series and trade status to {clean_dir}")
    return raw_prices_df, adj_prices_df, trade_status_df
