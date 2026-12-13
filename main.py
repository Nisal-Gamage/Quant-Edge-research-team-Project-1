"""
Quant Edge 1.0 — Fixed CSE Universe Portfolio Risk Framework
Main execution entry point.

Usage:
    python main.py             # Full deterministic pipeline execution
    python main.py --fast      # Fast smoke-test execution
    python main.py --audit     # Run data audit and calendar verification only
    python main.py --test      # Run automated pytest verification suite
"""

import argparse
import json
import os
import sys
import time

from config import (
    MC_DRAWS_FULL,
    MC_DRAWS_FAST,
    RANDOM_SEED,
    RESULTS_AUDIT_DIR,
    RESULTS_DIR,
    RESULTS_LOGS_DIR,
    RESULTS_TABLES_DIR,
    RISK_HORIZONS,
    get_environment_info
)
from src.utils import set_seed, setup_logger
from src.data import audit_raw_files
from src.corporate_actions import process_clean_and_adjusted_series
from src.returns import generate_returns_and_dependence
from src.wavelet import (
    causal_haar_decompose,
    verify_reconstruction,
    verify_causality_prefix_invariance,
    generate_wavelet_tables
)
from src.horizons import compute_effective_sample_sizes
from src.dependence import run_full_tail_dependence_analysis
from src.marginals import fit_all_marginals
from src.copula import fit_multivariate_copulas_across_horizons
from src.simulation import run_full_risk_ladder_simulation
from src.backtest import run_expanding_window_backtest
from src.regime import run_stage_18_regime_analysis
from src.visualization import (
    plot_wavelet_timescale_dependence,
    plot_tail_dependence_by_horizon,
    plot_risk_ladder_and_scaling,
    plot_oos_backtest_exceedances,
    plot_regime_volatility_and_tail_premium
)



logger = setup_logger("main", log_file=os.path.join(RESULTS_LOGS_DIR, "pipeline.log"))


def run_stage_audit():
    """Execute Stage 2, 3 Data Audit and Calendar Verification."""
    logger.info("Executing Stage 2, 3: Data Audit & Calendar Construction...")
    audit_df, jumps_df, hashes, cal_info = audit_raw_files()
    logger.info(f"Audit completed: {len(audit_df)} tickers checked, {cal_info['common_sessions']} common sessions.")
    return audit_df, jumps_df, hashes, cal_info


def run_stage_corporate_actions():
    """Execute Stage 4 Corporate Action Adjustment Layer."""
    logger.info("Executing Stage 4: Corporate Action Adjustment Layer...")
    raw_p, adj_p, trade_status = process_clean_and_adjusted_series()
    logger.info("Corporate actions adjusted: verified splits adjusted, dual price series maintained.")
    return raw_p, adj_p, trade_status


def run_stage_returns(adj_p):
    """Execute Stage 5 Return Construction & Cross-Asset Dependence."""
    logger.info("Executing Stage 5: Log Return Construction & Dependence Tables...")
    common_ret, stats_df, pearson, spearman, kendall = generate_returns_and_dependence(adj_p)
    logger.info(f"Log returns constructed: {len(common_ret)} sessions for 14 tickers.")
    return common_ret, stats_df, pearson, spearman, kendall


def run_stage_wavelet_gate():
    """Verify Causal Haar Multiscale Module against Quality Gate."""
    logger.info("Verifying Stage 6: Causal Haar Multiscale Quality Gate...")
    import numpy as np
    np.random.seed(RANDOM_SEED)
    dummy_returns = np.random.normal(0, 0.02, size=1000)

    # 1. Reconstruction identity test
    decomp = causal_haar_decompose(dummy_returns, max_scale_exponent=5)
    is_valid, max_err = verify_reconstruction(decomp["original"], decomp["reconstruction"])
    if not is_valid or max_err >= 1e-12:
        raise RuntimeError(f"QUALITY GATE FAILURE: Haar reconstruction error {max_err} exceeds 1e-12!")
    logger.info(f"Haar reconstruction identity verified: max absolute error = {max_err:.2e}")

    # 2. Causality prefix invariance test
    is_causal, max_diff = verify_causality_prefix_invariance(dummy_returns, prefix_length=500, max_scale_exponent=5)
    if not is_causal or max_diff >= 1e-12:
        raise RuntimeError(f"QUALITY GATE FAILURE: Haar causality prefix invariance failed (diff={max_diff})!")
    logger.info(f"Haar prefix invariance & causality verified: max discrepancy = {max_diff:.2e}")
    return True


def run_stage_wavelet_analysis(common_ret):
    """Execute Stage 6: Causal Wavelet Multiscale Empirical Analysis."""
    logger.info("Executing Stage 6: Multiscale Variance Decomposition & Dependence...")
    out_var_csv = os.path.join(RESULTS_TABLES_DIR, "wavelet_variance.csv")
    out_dep_csv = os.path.join(RESULTS_TABLES_DIR, "wavelet_dependence.csv")
    var_df, dep_df = generate_wavelet_tables(
        common_ret,
        out_variance_csv=out_var_csv,
        out_dependence_csv=out_dep_csv,
        max_scale_exponent=5
    )
    logger.info(f"Multiscale analysis completed. Saved to {out_var_csv} and {out_dep_csv}")
    return var_df, dep_df


def run_stage_horizons(common_ret):
    """Execute Stage 7: Multi-Horizon Returns & Effective Sample Size Analysis."""
    logger.info("Executing Stage 7: Multi-Horizon Returns & Sample Size Estimation...")
    eff_df = compute_effective_sample_sizes(common_ret)
    out_eff_csv = os.path.join(RESULTS_TABLES_DIR, "effective_sample_sizes.csv")
    eff_df.to_csv(out_eff_csv, index=False)
    logger.info(f"Effective sample sizes computed. Saved to {out_eff_csv}")
    return eff_df


def run_stage_tail_dependence(common_ret, fast_mode: bool = False):
    """Execute Stage 9: Finite-Level Lower-Tail Dependence & Bootstrap CIs."""
    logger.info("Executing Stage 9: Finite-Level Lower-Tail Concordance & Bootstrap CIs...")
    n_boot = 100 if fast_mode else 500
    pairs_df, ci_df = run_full_tail_dependence_analysis(
        common_ret,
        horizons=[1, 2, 4, 8, 16, 32],
        q_levels=[0.05, 0.10],
        n_boot=n_boot
    )
    logger.info("Tail dependence analysis completed.")
    return pairs_df, ci_df


def run_stage_marginals(common_ret):
    """Execute Stage 8: AR(1)-GARCH(1,1)-t Marginal Volatility Models."""
    logger.info("Executing Stage 8: AR(1)-GARCH(1,1)-t Marginal Volatility Models...")
    out_params_csv = os.path.join(RESULTS_TABLES_DIR, "garch_parameters.csv")
    out_diag_csv = os.path.join(RESULTS_TABLES_DIR, "garch_diagnostics.csv")
    out_fb_csv = os.path.join(RESULTS_TABLES_DIR, "garch_fallbacks.csv")
    models_dict, params_df, diag_df, z_df, u_df = fit_all_marginals(
        common_ret,
        mean_model="AR",
        lags=1,
        dist="StudentsT",
        out_params_csv=out_params_csv,
        out_diag_csv=out_diag_csv,
        out_fallbacks_csv=out_fb_csv
    )
    logger.info(f"GARCH marginals fitted for all {len(models_dict)} assets. Saved parameters and diagnostics.")
    return models_dict, params_df, diag_df, z_df, u_df


def run_stage_copula(common_ret):
    """Execute Stage 10: Multivariate Copula Modeling (Gaussian vs Student-t across horizons)."""
    logger.info("Executing Stage 10: Multivariate Copula Models (14D Stability, Gaussian vs Student-t, Clustering)...")
    stability_df, comparison_df, clustering_df = fit_multivariate_copulas_across_horizons(common_ret)
    logger.info("Stage 10 completed: Evaluated all 4 risk horizons; 14D positive-definiteness verified.")
    return stability_df, comparison_df, clustering_df


def run_stage_simulation(common_ret, fast_mode: bool = False):
    """Execute Stages 11-14: Nested Risk Ladder, Monte Carlo Simulation, VaR/ES, and Sqrt(h) Comparison."""
    logger.info("Executing Stages 11-14: Nested Risk Ladder, Monte Carlo Simulation, and Sqrt(h) Benchmark...")
    n_sim = MC_DRAWS_FAST if fast_mode else MC_DRAWS_FULL
    ladder_df, sqrt_df, weights_df = run_full_risk_ladder_simulation(
        common_ret,
        horizons=RISK_HORIZONS,
        n_sim=n_sim
    )
    logger.info(f"Stages 11-14 completed: Simulated {n_sim:,} draws across {len(RISK_HORIZONS)} horizons.")
    return ladder_df, sqrt_df, weights_df


def run_stage_backtest(common_ret, fast_mode: bool = False):
    """Execute Stages 15-16: Expanding Window Out-of-Sample Backtesting and VaR/ES Validation."""
    logger.info("Executing Stages 15-16: Expanding Window Out-of-Sample Validation (2021-2026)...")
    n_sim = 5000 if fast_mode else 15000
    summary_df, multi_df, ranking_df, daily_forecasts_df = run_expanding_window_backtest(
        common_ret,
        initial_window=1000,
        refit_frequency=63,
        n_sim=n_sim
    )
    logger.info("Stages 15-16 completed: Evaluated Kupiec, Christoffersen, and Fissler-Ziegel scores.")
    return summary_df, multi_df, ranking_df, daily_forecasts_df



def run_stage_regime(common_ret, fast_mode: bool = False):
    """Execute Stage 18: Lagged High-Volatility Regime Analysis."""
    logger.info("Executing Stage 18: Lagged High-Volatility Regime Analysis...")
    n_sim = 10000 if fast_mode else 50000
    definitions_df, all_metrics_df, all_comparison_df, regimes_primary = run_stage_18_regime_analysis(
        common_ret,
        initial_window=1000,
        window=21,
        n_sim=n_sim
    )
    logger.info("Stage 18 completed: Evaluated conditional copula tail premiums across regimes.")
    return definitions_df, all_metrics_df, all_comparison_df, regimes_primary


def run_visualizations(var_df, dep_df, ci_df, pairs_df, ladder_df, sqrt_df, daily_forecasts_df, common_ret, regimes_primary, all_metrics_df):
    """Generate Publication Figures for Stages 6, 7, 9, 11-14, 15-16, 18."""
    logger.info("Generating publication-quality figures...")
    f1_path = plot_wavelet_timescale_dependence(var_df, dep_df)
    f2_path = plot_tail_dependence_by_horizon(ci_df, pairs_df)
    f3_path = plot_risk_ladder_and_scaling(ladder_df, sqrt_df)
    f4_path = plot_oos_backtest_exceedances(daily_forecasts_df)
    f5_path = plot_regime_volatility_and_tail_premium(common_ret, regimes_primary, all_metrics_df, initial_window=1000)
    logger.info(f"Generated figures: {f1_path}, {f2_path}, {f3_path}, {f4_path}, {f5_path}")


def run_tests():
    """Run full automated pytest test suite."""
    import pytest
    logger.info("Running automated test suite via pytest...")
    ret = pytest.main(["tests/", "-v"])
    if ret != 0:
        raise RuntimeError(f"Pytest test suite failed with exit code {ret}")
    logger.info("All unit tests passed successfully.")
    return ret


def main():
    parser = argparse.ArgumentParser(description="Quant Edge 1.0 CSE Portfolio Risk Framework")
    parser.add_argument("--fast", action="store_true", help="Run fast smoke-test pipeline")
    parser.add_argument("--audit", action="store_true", help="Run data audit and calendar verification only")
    parser.add_argument("--test", action="store_true", help="Run automated test suite")
    args = parser.parse_args()

    start_time = time.time()
    set_seed(RANDOM_SEED)
    env_info = get_environment_info()

    logger.info("=" * 60)
    logger.info("Quant Edge 1.0: Colombo Stock Exchange (CSE) Risk Framework")
    logger.info(f"Python: {env_info['python_version'].split()[0]} | Platform: {env_info['platform']}")
    logger.info(f"NumPy: {env_info['numpy_version']} | Pandas: {env_info['pandas_version']} | Arch: {env_info['arch_version']}")
    logger.info(f"Random Seed: {RANDOM_SEED} | Fast Mode: {args.fast}")
    logger.info("=" * 60)

    if args.test:
        run_tests()
        return

    # Stage 2-3: Audit & Calendar
    audit_df, jumps_df, hashes, cal_info = run_stage_audit()

    if args.audit:
        logger.info("Audit-only flag passed. Complete.")
        return

    # Stage 4: Corporate Actions
    raw_p, adj_p, trade_status = run_stage_corporate_actions()

    # Stage 5: Return Construction & Dependence
    common_ret, stats_df, pearson, spearman, kendall = run_stage_returns(adj_p)

    # Stage 6 Gate: Wavelet verification
    run_stage_wavelet_gate()

    # Stage 6: Causal Wavelet Multiscale Empirical Analysis
    var_df, dep_df = run_stage_wavelet_analysis(common_ret)

    # Stage 7: Multi-Horizon Returns & Sample Size Estimation
    eff_df = run_stage_horizons(common_ret)

    # Stage 8: Marginal GARCH Volatility Models
    models_dict, params_df, diag_df, z_df, u_df = run_stage_marginals(common_ret)

    # Stage 9: Finite-Level Lower-Tail Concordance & Bootstrap CIs
    pairs_df, ci_df = run_stage_tail_dependence(common_ret, fast_mode=args.fast)

    # Stage 10: Multivariate Copula Models (Gaussian vs Student-t across horizons)
    stab_df, comp_df, clust_df = run_stage_copula(common_ret)

    # Stages 11-14: Nested Risk Ladder, Monte Carlo Simulation, and Sqrt(h) Comparison
    ladder_df, sqrt_df, weights_df = run_stage_simulation(common_ret, fast_mode=args.fast)

    # Stages 15-16: Expanding Window Out-of-Sample Backtesting and VaR/ES Validation
    summary_df, multi_df, ranking_df, daily_forecasts_df = run_stage_backtest(common_ret, fast_mode=args.fast)

    # Stage 18: Lagged High-Volatility Regime Analysis
    def_df, reg_met_df, reg_comp_df, regimes_primary = run_stage_regime(common_ret, fast_mode=args.fast)

    # Publication Figures (Stages 6, 9, 11-14, 15-16, 18)
    run_visualizations(var_df, dep_df, ci_df, pairs_df, ladder_df, sqrt_df, daily_forecasts_df, common_ret, regimes_primary, reg_met_df)

    elapsed = time.time() - start_time
    logger.info(f"Stages 1 through 18 executed successfully in {elapsed:.2f} seconds.")



if __name__ == "__main__":
    main()


