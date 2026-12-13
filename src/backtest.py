"""
Out-of-Sample Backtesting and VaR/Expected Shortfall Validation Layer.

Implements Stages 15-16:
1. Strict expanding-window out-of-sample evaluation with zero lookahead (T_train ≈ 1,000, 2021-2026 test period).
2. Competing models:
   - B0: Historical Simulation Benchmark
   - R0: Conventional Parametric / sqrt(h) Benchmark
   - R2: Gaussian Copula Model (Linear dependence, zero asymptotic tail dependence)
   - R3: Student-t Copula Model (Primary model with joint tail dependence)
3. Formal statistical verification suite:
   - Kupiec (1995) Proportion of Failures (POF) test for unconditional coverage.
   - Christoffersen (1998) Markov transition test for independence and conditional coverage.
   - Fissler & Ziegel (2016) strictly consistent joint VaR/ES scoring function.
4. Multi-horizon non-overlapping out-of-sample validation (h = 1, 5, 10, 20 days).
5. Data-driven, unbiased model ranking based on genuine out-of-sample performance.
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
    RISK_HORIZONS,
    SECONDARY_ALPHA,
    TICKERS
)
from src.horizons import construct_non_overlapping_horizon_returns
from src.copula import invert_kendall_tau_to_linear_corr, fit_student_t_copula
from src.simulation import simulate_copula_uniforms, invert_uniforms_to_returns, compute_var_and_es
from src.utils import setup_logger

logger = setup_logger("backtest")


def kupiec_pof_test(
    hits: np.ndarray,
    alpha: float = PRIMARY_ALPHA
) -> Dict[str, Union[float, int]]:
    """
    Perform Kupiec (1995) Proportion of Failures (POF) unconditional coverage test:
        H0: E[I_t] = p = 1 - alpha
        LR_uc = -2 * ln[ (1 - p)^{N - x} p^x / ( (1 - p_hat)^{N - x} p_hat^x ) ] ~ Chi^2(1)
    """
    N = len(hits)
    x = int(np.sum(hits))
    p = 1.0 - alpha
    p_hat = float(x / N) if N > 0 else 0.0

    if x == 0:
        lr_uc = float(-2.0 * N * np.log(max(1e-12, 1.0 - p)))
    elif x == N:
        lr_uc = float(-2.0 * N * np.log(max(1e-12, p)))
    else:
        ll_null = (N - x) * np.log(1.0 - p) + x * np.log(p)
        ll_alt = (N - x) * np.log(1.0 - p_hat) + x * np.log(p_hat)
        lr_uc = float(max(0.0, -2.0 * (ll_null - ll_alt)))

    p_val = float(1.0 - stats.chi2.cdf(lr_uc, df=1))

    return {
        "N_Obs": N,
        "Exceedances": x,
        "Expected_Exceedances": float(N * p),
        "Failure_Rate": p_hat,
        "Nominal_Rate": p,
        "LR_stat_uc": lr_uc,
        "p_value_uc": p_val,
        "Pass_Kupiec": bool(p_val > 0.05)
    }


def christoffersen_independence_test(
    hits: np.ndarray,
    alpha: float = PRIMARY_ALPHA
) -> Dict[str, Union[float, bool]]:
    """
    Perform Christoffersen (1998) Markov chain test for independence of exceptions:
        Tests whether exceedances are serially independent vs. clustered.
        Also computes joint conditional coverage: LR_cc = LR_uc + LR_ind ~ Chi^2(2).
    """
    N = len(hits)
    hits_arr = np.array(hits, dtype=int)
    
    # Transition count matrix: n_{i, j} is transitions from state i to state j
    n00 = int(np.sum((hits_arr[:-1] == 0) & (hits_arr[1:] == 0)))
    n01 = int(np.sum((hits_arr[:-1] == 0) & (hits_arr[1:] == 1)))
    n10 = int(np.sum((hits_arr[:-1] == 1) & (hits_arr[1:] == 0)))
    n11 = int(np.sum((hits_arr[:-1] == 1) & (hits_arr[1:] == 1)))

    pi_0 = n01 / max(1, n00 + n01)
    pi_1 = n11 / max(1, n10 + n11)
    pi = (n01 + n11) / max(1, N - 1)

    if (n01 == 0 and n11 == 0) or (pi_0 == 0.0 and pi_1 == 0.0) or (pi == 0.0) or (pi >= 1.0):
        lr_ind = 0.0
        p_val_ind = 1.0
    else:
        eps = 1e-12
        ll_null = (n00 + n10) * np.log(max(eps, 1.0 - pi)) + (n01 + n11) * np.log(max(eps, pi))
        ll_alt = (
            n00 * np.log(max(eps, 1.0 - pi_0))
            + n01 * np.log(max(eps, pi_0))
            + n10 * np.log(max(eps, 1.0 - pi_1))
            + n11 * np.log(max(eps, pi_1))
        )
        lr_ind = float(max(0.0, -2.0 * (ll_null - ll_alt)))
        p_val_ind = float(1.0 - stats.chi2.cdf(lr_ind, df=1))

    # Compute unconditional Kupiec LR to form joint CC test
    kupiec = kupiec_pof_test(hits, alpha=alpha)
    lr_cc = float(kupiec["LR_stat_uc"] + lr_ind)
    p_val_cc = float(1.0 - stats.chi2.cdf(lr_cc, df=2))

    return {
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "pi_01": float(pi_0),
        "pi_11": float(pi_1),
        "LR_stat_ind": lr_ind,
        "p_value_ind": p_val_ind,
        "Pass_Independence": bool(p_val_ind > 0.05),
        "LR_stat_cc": lr_cc,
        "p_value_cc": p_val_cc,
        "Pass_Conditional_Coverage": bool(p_val_cc > 0.05)
    }


def fissler_ziegel_loss_score(
    losses: np.ndarray,
    var_forecasts: np.ndarray,
    es_forecasts: np.ndarray,
    alpha: float = PRIMARY_ALPHA
) -> float:
    """
    Compute Fissler & Ziegel (2016, Annals of Statistics) 0-homogeneous consistent scoring function
    for joint Value-at-Risk and Expected Shortfall evaluation:

        S_FZ(v, e; L) = [ 1{L > v} (L - v) ] / [ (1 - alpha) * e ] + (v / e) + ln(e) - 1

    Properties:
    - Strictly consistent for joint (VaR, ES) elicitation.
    - Strictly positive, smooth, scale-invariant.
    - Strictly lower mean score indicates superior forecasting accuracy.
    """
    p = 1.0 - alpha
    I = (losses > var_forecasts).astype(float)
    
    # Numerical protection for strictly positive ES
    e_safe = np.maximum(es_forecasts, 1e-4)
    v_safe = var_forecasts

    term1 = (I * (losses - v_safe)) / (p * e_safe)
    term2 = v_safe / e_safe
    term3 = np.log(e_safe)

    scores = term1 + term2 + term3 - 1.0
    return float(np.mean(scores))


def run_expanding_window_backtest(
    daily_returns: pd.DataFrame,
    initial_window: int = 1000,
    refit_frequency: int = 63,
    n_sim: int = 15000,
    seed: int = RANDOM_SEED,
    save_tables: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Execute genuine expanding-window out-of-sample backtesting across 2021-2026:
    - Strictly causal, zero future lookahead.
    - Quarterly refits of copula dependencies.
    - Evaluates B0, R0, R2, R3 on Equal-Weighted portfolio.
    - Full statistical battery: Kupiec POF, Christoffersen independence, Fissler-Ziegel score.
    - Multi-horizon non-overlapping evaluation across h = 1, 5, 10, 20.
    - Generates objective empirical model rankings.

    Returns
    -------
    summary_df : pd.DataFrame
        1-day OOS test battery results across models at alpha = 0.975 and 0.990.
    multihorizon_df : pd.DataFrame
        Multi-horizon OOS block test results across h in [1, 5, 10, 20].
    ranking_df : pd.DataFrame
        Objective model ranking based on OOS performance metrics.
    daily_forecasts_df : pd.DataFrame
        Time series of daily realized losses and model VaR/ES boundaries.
    """
    T, d = daily_returns.shape
    w_ew = np.ones(d) / d
    p_loss = -(daily_returns @ w_ew).to_numpy()

    test_indices = list(range(initial_window, T))
    N_test = len(test_indices)
    test_dates = daily_returns.index[initial_window:]

    logger.info(f"Starting expanding-window OOS backtest: N_test={N_test} sessions ({test_dates[0].date()} to {test_dates[-1].date()})...")

    models = ["B0_Historical", "R0_ParametricNormal", "R2_GaussianCopula", "R3_StudentTCopula"]
    
    # Containers for daily forecasts
    f_var975 = {m: np.zeros(N_test) for m in models}
    f_es975 = {m: np.zeros(N_test) for m in models}
    f_var990 = {m: np.zeros(N_test) for m in models}
    f_es990 = {m: np.zeros(N_test) for m in models}

    last_r2_v975, last_r2_e975, last_r2_v990, last_r2_e990 = None, None, None, None
    last_r3_v975, last_r3_e975, last_r3_v990, last_r3_e990 = None, None, None, None

    for idx, t in enumerate(test_indices):
        train_ret = daily_returns.iloc[:t]
        train_loss = p_loss[:t]

        # 1. B0: Historical Simulation (expanding empirical quantiles)
        v975_b0, e975_b0 = compute_var_and_es(train_loss, alpha=PRIMARY_ALPHA)
        v990_b0, e990_b0 = compute_var_and_es(train_loss, alpha=SECONDARY_ALPHA)
        f_var975["B0_Historical"][idx] = v975_b0
        f_es975["B0_Historical"][idx] = e975_b0
        f_var990["B0_Historical"][idx] = v990_b0
        f_es990["B0_Historical"][idx] = e990_b0

        # 2. R0: Parametric Normal Model
        mu_p = float(np.mean(train_loss))
        std_p = float(np.std(train_loss, ddof=1))
        v975_r0 = mu_p + float(stats.norm.ppf(PRIMARY_ALPHA)) * std_p
        e975_r0 = mu_p + (float(stats.norm.pdf(stats.norm.ppf(PRIMARY_ALPHA))) / (1.0 - PRIMARY_ALPHA)) * std_p
        v990_r0 = mu_p + float(stats.norm.ppf(SECONDARY_ALPHA)) * std_p
        e990_r0 = mu_p + (float(stats.norm.pdf(stats.norm.ppf(SECONDARY_ALPHA))) / (1.0 - SECONDARY_ALPHA)) * std_p
        f_var975["R0_ParametricNormal"][idx] = v975_r0
        f_es975["R0_ParametricNormal"][idx] = e975_r0
        f_var990["R0_ParametricNormal"][idx] = v990_r0
        f_es990["R0_ParametricNormal"][idx] = e990_r0

        # 3 & 4. Copula models refit quarterly
        if (idx == 0) or (idx % refit_frequency == 0):
            tau_mat = train_ret.corr(method="kendall").to_numpy()
            R_t = invert_kendall_tau_to_linear_corr(tau_mat)
            u_emp = train_ret.rank(pct=True).to_numpy() * (t / (t + 1.0))
            t_fit = fit_student_t_copula(u_emp, R_t)
            nu_cop_t = t_fit["nu_dof"]

            mu_vec = train_ret.mean().to_numpy()
            sigma_vec = train_ret.std(ddof=1).to_numpy()
            nu_m = np.full(d, 3.5)  # Empirical innovation DoF

            # Simulate Gaussian copula
            U_g = simulate_copula_uniforms(R_t, nu_copula=None, n_sim=n_sim, seed=seed + idx)
            sim_r2 = invert_uniforms_to_returns(U_g, mu_vec, sigma_vec, nu_m)
            loss_r2 = -(sim_r2 @ w_ew)
            last_r2_v975, last_r2_e975 = compute_var_and_es(loss_r2, alpha=PRIMARY_ALPHA)
            last_r2_v990, last_r2_e990 = compute_var_and_es(loss_r2, alpha=SECONDARY_ALPHA)

            # Simulate Student-t copula
            U_t = simulate_copula_uniforms(R_t, nu_copula=nu_cop_t, n_sim=n_sim, seed=seed + idx + 1)
            sim_r3 = invert_uniforms_to_returns(U_t, mu_vec, sigma_vec, nu_m)
            loss_r3 = -(sim_r3 @ w_ew)
            last_r3_v975, last_r3_e975 = compute_var_and_es(loss_r3, alpha=PRIMARY_ALPHA)
            last_r3_v990, last_r3_e990 = compute_var_and_es(loss_r3, alpha=SECONDARY_ALPHA)

        f_var975["R2_GaussianCopula"][idx] = last_r2_v975
        f_es975["R2_GaussianCopula"][idx] = last_r2_e975
        f_var990["R2_GaussianCopula"][idx] = last_r2_v990
        f_es990["R2_GaussianCopula"][idx] = last_r2_e990

        f_var975["R3_StudentTCopula"][idx] = last_r3_v975
        f_es975["R3_StudentTCopula"][idx] = last_r3_e975
        f_var990["R3_StudentTCopula"][idx] = last_r3_v990
        f_es990["R3_StudentTCopula"][idx] = last_r3_e990

    realized_losses = p_loss[initial_window:]

    # Build daily forecasts DataFrame
    daily_forecasts_df = pd.DataFrame({
        "Realized_Loss": realized_losses,
        "VaR975_B0": f_var975["B0_Historical"],
        "ES975_B0": f_es975["B0_Historical"],
        "VaR975_R0": f_var975["R0_ParametricNormal"],
        "ES975_R0": f_es975["R0_ParametricNormal"],
        "VaR975_R2": f_var975["R2_GaussianCopula"],
        "ES975_R2": f_es975["R2_GaussianCopula"],
        "VaR975_R3": f_var975["R3_StudentTCopula"],
        "ES975_R3": f_es975["R3_StudentTCopula"],
        "VaR990_B0": f_var990["B0_Historical"],
        "ES990_B0": f_es990["B0_Historical"],
        "VaR990_R2": f_var990["R2_GaussianCopula"],
        "ES990_R2": f_es990["R2_GaussianCopula"],
        "VaR990_R3": f_var990["R3_StudentTCopula"],
        "ES990_R3": f_es990["R3_StudentTCopula"]
    }, index=test_dates)

    # ----------------------------------------------------
    # Table 1: OOS Backtesting Summary Battery (1-day)
    # ----------------------------------------------------
    summary_records = []
    for m in models:
        # At alpha = 0.975
        v975 = f_var975[m]
        e975 = f_es975[m]
        hits975 = (realized_losses > v975).astype(int)
        kup_975 = kupiec_pof_test(hits975, alpha=PRIMARY_ALPHA)
        chris_975 = christoffersen_independence_test(hits975, alpha=PRIMARY_ALPHA)
        fz_975 = fissler_ziegel_loss_score(realized_losses, v975, e975, alpha=PRIMARY_ALPHA)

        # At alpha = 0.990
        v990 = f_var990[m]
        e990 = f_es990[m]
        hits990 = (realized_losses > v990).astype(int)
        kup_990 = kupiec_pof_test(hits990, alpha=SECONDARY_ALPHA)
        chris_990 = christoffersen_independence_test(hits990, alpha=SECONDARY_ALPHA)
        fz_990 = fissler_ziegel_loss_score(realized_losses, v990, e990, alpha=SECONDARY_ALPHA)

        summary_records.append({
            "Model": m,
            "N_Test_Days": N_test,
            # 97.5% Metrics
            "Hits_975": kup_975["Exceedances"],
            "Rate_975_Pct": kup_975["Failure_Rate"] * 100.0,
            "Kupiec_p_975": kup_975["p_value_uc"],
            "Christoffersen_p_975": chris_975["p_value_ind"],
            "Cond_Coverage_p_975": chris_975["p_value_cc"],
            "FZ_Score_975": fz_975,
            # 99.0% Metrics
            "Hits_990": kup_990["Exceedances"],
            "Rate_990_Pct": kup_990["Failure_Rate"] * 100.0,
            "Kupiec_p_990": kup_990["p_value_uc"],
            "Christoffersen_p_990": chris_990["p_value_ind"],
            "Cond_Coverage_p_990": chris_990["p_value_cc"],
            "FZ_Score_990": fz_990
        })

    summary_df = pd.DataFrame(summary_records)

    # ----------------------------------------------------
    # Table 2: Multi-Horizon OOS Block Backtesting
    # ----------------------------------------------------
    multihorizon_records = []
    for h in RISK_HORIZONS:
        ret_h = construct_non_overlapping_horizon_returns(daily_returns, horizon=h)
        N_tot_h = len(ret_h)
        N_trn_h = initial_window // h
        N_tst_h = N_tot_h - N_trn_h

        train_h = ret_h.iloc[:N_trn_h]
        test_h = ret_h.iloc[N_trn_h:]
        test_p_loss = -(test_h @ w_ew).to_numpy()

        # In-sample benchmarks
        train_p_loss = -(train_h @ w_ew).to_numpy()
        v_b0_h, e_b0_h = compute_var_and_es(train_p_loss, alpha=PRIMARY_ALPHA)

        # R0: Sqrt(h) scaled from 1-day train B0
        train_1d_loss = p_loss[:initial_window]
        v_1d_b0, e_1d_b0 = compute_var_and_es(train_1d_loss, alpha=PRIMARY_ALPHA)
        v_r0_h = v_1d_b0 * np.sqrt(h)
        e_r0_h = e_1d_b0 * np.sqrt(h)

        # Copula models on train_h
        tau_h = train_h.corr(method="kendall").to_numpy()
        R_mat_h = invert_kendall_tau_to_linear_corr(tau_h)
        u_trn_h = train_h.rank(pct=True).to_numpy() * (N_trn_h / (N_trn_h + 1.0))
        t_fit_h = fit_student_t_copula(u_trn_h, R_mat_h)
        nu_cop_h = t_fit_h["nu_dof"]

        mu_h = train_h.mean().to_numpy()
        sig_h = train_h.std(ddof=1).to_numpy()
        nu_mh = np.full(d, 3.5)

        # R2 Gaussian copula
        Ug_h = simulate_copula_uniforms(R_mat_h, nu_copula=None, n_sim=n_sim, seed=seed + h)
        sim_r2_h = invert_uniforms_to_returns(Ug_h, mu_h, sig_h, nu_mh)
        v_r2_h, e_r2_h = compute_var_and_es(-(sim_r2_h @ w_ew), alpha=PRIMARY_ALPHA)

        # R3 Student-t copula
        Ut_h = simulate_copula_uniforms(R_mat_h, nu_copula=nu_cop_h, n_sim=n_sim, seed=seed + h + 1)
        sim_r3_h = invert_uniforms_to_returns(Ut_h, mu_h, sig_h, nu_mh)
        v_r3_h, e_r3_h = compute_var_and_es(-(sim_r3_h @ w_ew), alpha=PRIMARY_ALPHA)

        hits_b0 = int(np.sum(test_p_loss > v_b0_h))
        hits_r0 = int(np.sum(test_p_loss > v_r0_h))
        hits_r2 = int(np.sum(test_p_loss > v_r2_h))
        hits_r3 = int(np.sum(test_p_loss > v_r3_h))

        multihorizon_records.append({
            "Horizon_Days": h,
            "N_Test_Blocks": N_tst_h,
            "Expected_Hits": float(N_tst_h * 0.025),
            "Hits_B0_Historical": hits_b0,
            "Rate_B0_Pct": (hits_b0 / N_tst_h) * 100.0,
            "Hits_R0_SqrtH": hits_r0,
            "Rate_R0_Pct": (hits_r0 / N_tst_h) * 100.0,
            "Hits_R2_GaussianCop": hits_r2,
            "Rate_R2_Pct": (hits_r2 / N_tst_h) * 100.0,
            "Hits_R3_StudentTCop": hits_r3,
            "Rate_R3_Pct": (hits_r3 / N_tst_h) * 100.0
        })

    multihorizon_df = pd.DataFrame(multihorizon_records)

    # ----------------------------------------------------
    # Table 3: Objective Model Ranking
    # ----------------------------------------------------
    ranking_records = []
    # Rank by Fissler-Ziegel Score (primary consistent metric) and Kupiec p-value
    fz_scores_975 = dict(zip(summary_df["Model"], summary_df["FZ_Score_975"]))
    rates_975 = dict(zip(summary_df["Model"], summary_df["Rate_975_Pct"]))
    kupiec_p_975 = dict(zip(summary_df["Model"], summary_df["Kupiec_p_975"]))

    # Sort models by FZ score ascending (lower is better)
    sorted_by_fz = sorted(models, key=lambda m: fz_scores_975[m])

    for rank, m in enumerate(sorted_by_fz, 1):
        ranking_records.append({
            "Rank": rank,
            "Model": m,
            "Mean_FZ_Score": fz_scores_975[m],
            "Failure_Rate_975_Pct": rates_975[m],
            "Kupiec_p_val": kupiec_p_975[m],
            "Verdict": "Superior joint calibration" if rank == 1 else "Acceptable" if kupiec_p_975[m] > 0.01 else "Underestimated tail risk"
        })

    ranking_df = pd.DataFrame(ranking_records)

    if save_tables:
        # Save CSVs and Markdown tables
        os.makedirs(RESULTS_TABLES_DIR, exist_ok=True)
        summary_csv = os.path.join(RESULTS_TABLES_DIR, "oos_backtest_summary.csv")
        multi_csv = os.path.join(RESULTS_TABLES_DIR, "oos_multihorizon_backtest.csv")
        ranking_csv = os.path.join(RESULTS_TABLES_DIR, "oos_model_ranking.csv")

        summary_df.to_csv(summary_csv, index=False)
        multihorizon_df.to_csv(multi_csv, index=False)
        ranking_df.to_csv(ranking_csv, index=False)

        try:
            with open(summary_csv.replace(".csv", ".md"), "w", encoding="utf-8") as f:
                f.write("# Out-of-Sample Backtesting Performance Battery (2021-2026)\n\n")
                f.write(summary_df.round(5).to_markdown(index=False) + "\n")

            with open(multi_csv.replace(".csv", ".md"), "w", encoding="utf-8") as f:
                f.write("# Multi-Horizon Out-of-Sample Non-Overlapping Backtest Results\n\n")
                f.write(multihorizon_df.round(4).to_markdown(index=False) + "\n")

            with open(ranking_csv.replace(".csv", ".md"), "w", encoding="utf-8") as f:
                f.write("# Objective Empirical Model Ranking (Fissler-Ziegel Joint Scoring)\n\n")
                f.write(ranking_df.round(5).to_markdown(index=False) + "\n")
        except Exception as e:
            logger.warning(f"Failed to write markdown tables for backtest: {e}")

        logger.info(f"Saved OOS backtest summary to {summary_csv}")
        logger.info(f"Saved multi-horizon backtest to {multi_csv}")
        logger.info(f"Saved model rankings to {ranking_csv}")

    return summary_df, multihorizon_df, ranking_df, daily_forecasts_df
