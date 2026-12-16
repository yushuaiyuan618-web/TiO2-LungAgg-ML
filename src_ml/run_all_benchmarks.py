"""
Master one-command runner for reproducing the three grouped
machine learning benchmarks reported in the Journal of Hazardous Materials (JHM)
manuscript:

    python -m src_ml.run_all_benchmarks

All reproduced evaluation tables are saved in ./outputs_reproduced/ and asserted
against the selected manuscript headline numbers.
"""

from __future__ import annotations

import time
from src_ml.block1_baseline_holdout import run_block1
from src_ml.block2_corona_loco_bias import load_aligned, run_block2
from src_ml.block3_24h_cross_scale_forecast import run_block3


def main():
    load_aligned()  # Detect incompatible input before any results are overwritten.
    t0 = time.perf_counter()
    print("=" * 78, flush=True)
    print("TiO2-LungAgg-ML | Grouped JHM Benchmark Reproduction Suite", flush=True)
    print("=" * 78, flush=True)

    print("\n[1/3] Running Block 1 (0-20 min Baseline, Ablation & 24-Curve Holdout)...", flush=True)
    b1 = run_block1(include_all_ann=False)
    print(f"  -> Dev 5-fold RBF-SVR/F4 MAE          : {b1['svr_f4_dev_mae_nm']:.2f} nm", flush=True)
    print(f"  -> Crystal phase gain (F4 - F3)       : {b1['crystal_delta_mae_nm'][0]:.2f} nm (95% CI {b1['crystal_delta_mae_nm'][1:]})", flush=True)
    print(f"  -> Powder pH contrast (F5 - F4)       : {b1['powder_ph_delta_mae_nm'][0]:+.2f} nm (95% CI {b1['powder_ph_delta_mae_nm'][1:]})", flush=True)
    print(f"  -> N2-BET contrast (F4+BET - F4)      : {b1['bet_delta_mae_nm'][0]:+.2f} nm (95% CI {b1['bet_delta_mae_nm'][1:]})", flush=True)
    print(f"  -> Locked 24-curve Holdout MAE / R2   : {b1['holdout_mae_nm']:.2f} nm / R2 = {b1['holdout_r2']:.3f}", flush=True)
    print(f"  -> High-Dh tail (>= {b1['p90_cutoff_nm']:.0f} nm, n={b1['p90_tail_points']}) : mean bias = {b1['p90_tail_bias_nm']:.2f} nm", flush=True)

    print("\n[2/3] Running Block 2 (24 + 16 LOCO folds BSA/DPPC Corona & Persistent Bias)...", flush=True)
    b2 = run_block2()
    print(f"  -> DPPC RBF-SVR MAE (Model A -> B)    : {b2['dppc_svr_mae_A_to_B_nm'][0]:.2f} -> {b2['dppc_svr_mae_A_to_B_nm'][1]:.2f} nm", flush=True)
    print(f"  -> DPPC Persistent Bias (Model A -> B): {b2['dppc_svr_bias_min_A_to_B'][0]} -> {b2['dppc_svr_bias_min_A_to_B'][1]} min", flush=True)
    print(f"  -> BSA RBF-SVR MAE (Model A -> B)     : {b2['bsa_svr_mae_A_to_B_nm'][0]:.2f} -> {b2['bsa_svr_mae_A_to_B_nm'][1]:.2f} nm", flush=True)

    print(f"  -> BSA persistent bias (Model A -> B) : {b2['bsa_svr_bias_min_A_to_B'][0]} -> {b2['bsa_svr_bias_min_A_to_B'][1]} min", flush=True)
    print("\n[3/3] Running Block 3 (24-h 30-Fold LOCO, 2-h Anchor & Time-Forward)...", flush=True)
    b3 = run_block3()
    print(f"  -> 24-h LOCO F1_Cat/RF/linear MAE     : {b3['loco_f1_rf_linear_mae_nm']:.1f} nm", flush=True)
    print(f"  -> 24-h LOCO F2_Phys/GBR/log10        : MAE = {b3['loco_f2_gbr_log10_mae_nm']:.1f} nm | R2_log10 = {b3['loco_f2_gbr_log10_r2_log10']:.3f}", flush=True)
    print(f"  -> Paired 2-h Anchor (4-24 h MAE)     : {b3['anchor_2h_mae_prior_to_anchored_nm'][0]:.1f} -> {b3['anchor_2h_mae_prior_to_anchored_nm'][1]:.1f} nm", flush=True)
    print(f"  -> 8-h RBF-SVR Forecast (t -> ln(1+t)): {b3['forecast_8h_svr_linear_to_log1p_mae_nm'][0]:.1f} -> {b3['forecast_8h_svr_linear_to_log1p_mae_nm'][1]:.1f} nm", flush=True)
    print(f"  -> 12-h Persistence by 24h/12h ratio  : <=1.10 (n={b3['near_plateau_n']}) = {b3['near_plateau_12h_mae_nm']:.1f} nm vs. >1.10 (n={b3['continued_increase_n']}) = {b3['continued_increase_12h_mae_nm']:.1f} nm", flush=True)

    # Exact consistency assertions against JHM manuscript
    assert abs(b1["holdout_mae_nm"] - 178.08) < 0.05
    assert abs(b1["svr_f4_dev_mae_nm"] - 152.92) < 0.05
    assert b2["dppc_svr_mae_A_to_B_nm"] == (75.38, 66.12)
    assert b2["bsa_svr_mae_A_to_B_nm"] == (223.34, 228.45)
    assert b2["dppc_svr_bias_min_A_to_B"] == (39, 20)
    assert b2["bsa_svr_bias_min_A_to_B"] == (218, 286)
    assert b3["anchor_2h_mae_prior_to_anchored_nm"] == (2837.8, 2472.1)
    assert abs(b3["loco_f1_rf_linear_mae_nm"] - 2078.26) < 0.05
    assert abs(b3["loco_f2_gbr_log10_r2_log10"] - 0.914) < 0.002
    assert abs(b3["forecast_8h_svr_linear_to_log1p_mae_nm"][1] - 2681.2) < 0.2

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 78)
    print(f"[ALL BENCHMARKS REPRODUCED & VERIFIED] Completed in {elapsed:.1f} s.")
    print("=" * 78)


if __name__ == "__main__":
    main()
