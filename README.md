# Predicting TiO₂ agglomeration in simulated lung fluids with machine learning across experimental conditions and time

This package contains processed modeling tables and Python code for the three grouped validation benchmarks reported in the manuscript. Raw instrument workbooks, individual 24 h replicate sheets, and electrophoretic raw exports are excluded.

## Reproduction

Run from the package directory in Python 3.12. The tested numerical environment is specified in `requirements.txt`.

```sh
python -m pip install -r requirements.txt
python -B -m src_ml.run_all_benchmarks
```

Run `python -B -m unittest -v src_ml.test_validation` for fast regression verification of synthetic cases and aggregate tables without full model refitting. Set `TIO2_BLOCK2_INPUT` to override the path to `block2_corona_loco_ml.csv` when storing it outside the checkout.

The runner overwrites nine CSV tables in `outputs_reproduced/` and verifies all manuscript headline metrics. Individual modules can also run standalone (for example, `python -B -m src_ml.block2_corona_loco_bias`). Run `python -B -m src_ml.plot_aligned` to regenerate Figures 3, 4, S3 and the graphical abstract in `figures_reproduced/` directly from the processed Block 2 tables (verifying all 800 one-minute window medians).

## Prediction tasks

1. **Short-term baseline (0–20 min, 10–80 mg/L TiO₂).** Five curve-grouped development folds use 96 profiles (7,680 points), and an internal holdout contains 24 reserved profiles (1,920 points). The fixed F4 RBF-SVR configuration achieves development and holdout MAEs of 152.92 and 178.08 nm; adding crystal phase reduces development MAE by 101.57 nm. Earlier project analyses used all 120 curves. Stratification at the development 90th percentile (1,745 nm) uses observed responses for post-hoc residual diagnostics.
2. **Biomolecular additives (0–20 min, 20 mg/L TiO₂).** Separate 24-fold BSA (0, 5, 10, 260, 520 and 1,040 mg/L) and 16-fold DPPC (12, 50, 100 and 200 mg/L) leave-one-condition-out (LOCO) analyses withhold one powder–fluid–concentration combination at a time, with five inner condition-grouped folds for hyperparameter tuning. Model A uses nominal time, powder and fluid identity; Model B adds numerical additive concentration (mg/L). MAE is averaged within each condition and then weighted equally across conditions. Under RBF-SVR, adding DPPC concentration reduced MAE from 75.38 to 66.12 nm and shortened cumulative persistent bias from 39 to 20 min; for BSA, RBF-SVR MAE changed from 223.34 to 228.45 nm (bias 218 to 286 min), whereas scale-invariant random forests (RF) reduced BSA MAE from 260.74 to 217.22 nm (bias 318 to 231 min). Paired 95% bootstrap percentile intervals (10,000 condition resamples, seed 42) include zero. Because each LOCO fold withholds one combination while other powder–fluid pairs retain the same concentration tier, these benchmarks do not test extrapolation to an entirely unseen concentration tier.
3. **Multi-hour trajectories (0–24 h, 20 mg/L TiO₂).** Thirty outer LOCO folds withhold powder–fluid pairs (five inner grouped folds). RF/F1_Cat on the linear target scale achieves MAE = 2,078.3 nm; GBR/F2_Phys trained on $\log_{10}(D_{\mathrm{h}})$ targets achieves MAE = 2,205.1 nm and pooled log-scale $R^2 = 0.914$. In a paired 4–24 h test (180 points), adding a single 2 h observation reduces MAE from 2,837.8 to 2,472.1 nm (Wilcoxon $p = 0.067$). Time-forward tests train through 8 h (predicting 10, 12 and 24 h together, 90 points) or 12 h (predicting 24 h, 30 points) with the 2 h input included. Transforming time to $\ln(1 + t)$ lowers 8 h RBF-SVR forecast MAE from 4,679.4 to 2,681.2 nm, whereas last-value persistence leads at 12 h (1,896.6 nm). Retrospective grouping uses the observed 24 h / 12 h ratio. All 24 h condition means exceed the nominal 5 µm Zetasizer Nano ZS90 specification; metrics quantify agreement with apparent optical responses rather than calibrated physical aggregate diameters.

## Processed data

### `block1_short_term_baseline_ml.csv` (`9,600` rows, `120` curves)
- `curve_id`: Unique trajectory identifier (`96` development + `24` internal holdout curves).
- `cohort_split`: `"development"` (`7,680` rows) or `"locked_holdout"` (`1,920` rows).
- `cv_fold`: Outer 5-fold `GroupKFold` index (`1..5` for development; `0` for holdout).
- `fluid_type`: Simulated lung fluid compartment (`SLF`, `PAF`, `GMB`, `SS` at pH 7.3; `ALF` at pH 4.5).
- `particle_id`, `crystal_phase`, `primary_size_nm`: Commercial $\mathrm{TiO_2}$ grade (`A15, A30, A60, R15, R30, R60`), polymorph (`Anatase` / `Rutile`), and nominal primary diameter ($d_0 \in \{15, 30, 60\}\ \mathrm{nm}$).
- `concentration_mg_L`, `time_s`: $\mathrm{TiO_2}$ mass concentration ($10, 20, 40, 80\ \mathrm{mg/L}$) and exposure time ($15\text{–}1,200\ \mathrm{s}$ at $15\text{-s}$ steps).
- `pH_reference`, `ionic_strength_reference_mM`, `ca_added_reference_mM`, `mg_added_reference_mM`: Reference fluid physicochemical descriptors.
- `particle_pH_ultrapure_water`, `bet_surface_area_m2_g`: Same-batch aqueous powder pH and $\mathrm{N_2}$-BET specific surface area ($\mathrm{m^2\ g^{-1}}$).
- `target_dh_nm`: Processed apparent hydrodynamic diameter $D_{\mathrm{h}}$ ($\mathrm{nm}$).

### `block2_corona_loco_ml.csv` (`3,189` observations from `40` conditions at `20 mg/L` $\mathrm{TiO_2}$)
- `corona_series`: `"BSA"` (`1,912` values across `0, 5, 10, 260, 520, 1,040 mg/L`) or `"DPPC"` (`1,277` values across `12, 50, 100, 200 mg/L`). Shared `0 mg/L` baseline profiles are included only in BSA.
- `obs_index`: Fixed observation order (`1..3189`). `condition_id` and `loco_fold` index held-out combinations within each series (`fluid_type` $\in \{\mathrm{ALF, GMB}\}$, `particle_id` $\in \{\mathrm{A30, R30}\}$). `additive_level` gives BSA or DPPC concentration in $\mathrm{mg/L}$.
- `time_s`: Nominal $15\ \mathrm{s}$ grid through $1,200\ \mathrm{s}$ (80 positions per aligned reference profile prior to validity filtering $0 < D_{\mathrm{h}} \le 10,000\ \mathrm{nm}$, which omits eight zero entries in BSA and three $>10,000\ \mathrm{nm}$ spikes in DPPC). `target_dh_nm` is the retained apparent diameter ($\mathrm{nm}$).
- `minute_window`: Nominal 1-min window (`1..20`; all `800` condition–window pairs contain data). Persistent bias requires $\ge 3$ consecutive windows with same-sign median residual $|\tilde{e}_{c,w}| \ge 100\ \mathrm{nm}$.
- In `outputs_reproduced/block2_condition_errors_and_bias.csv`, the five `minute_medians_*` columns store 20-element JSON arrays (minutes `1..20`) for observed values, out-of-fold predictions, and paired residuals supporting Figures 3 and 4.

### `block3_24h_cross_scale_ml.csv` (`234` rows, `30` 24-h conditions at `20 mg/L` $\mathrm{TiO_2}$)
- `condition_id`, `loco_fold`: Condition identifier (`5` fluids $\times$ `6` powders) and 30-fold LOCO index (`1..30`).
- `fluid_type`, `particle_id`, `crystal_phase`, `crystal_code`, `primary_size_nm`, `bet_surface_area_m2_g`, `particle_pH_ultrapure_water`: Particle and compartment identifiers/descriptors.
- `pH_reference`, `ionic_strength_reference_mM`, `ca_added_reference_mM`, `mg_added_reference_mM`: Simulated lung fluid chemical descriptors.
- `time_h`, `log1p_time_h`: Nominal incubation time ($0, 2, 4, 6, 8, 10, 12, 24\ \mathrm{h}$; $2\text{–}24\ \mathrm{h}$ for ALF) and natural-logarithm time transform $\tau(t) = \ln(1 + t)$.
- `anchor_log10_dh_2h`: Single-point 2-h observation $\log_{10}(D_{\mathrm{h}}(2\ \mathrm{h}))$ evaluated in paired `4–24 h` tests and time-forward cutoffs.
- `target_dh_nm`, `target_log10_dh`: Condition–time mean apparent hydrodynamic diameter $D_{\mathrm{h}}$ ($\mathrm{nm}$) and $\log_{10}(D_{\mathrm{h}})$.
