"""
Block 1 (0-20 min Inorganic Simulated Lung Fluid Baseline):
  1. Five-fold curve-grouped cross-validation (GroupKFold, 96 development curves,
     7,680 observations) across nested feature sets F0-F5 and F4+BET to quantify
     the incremental predictive value of powder properties (crystal phase vs. powder pH & BET).
  2. Paired 10,000-draw curve-level bootstrap 95% confidence intervals for feature
     ablation contrasts (F4 - F3, F5 - F4, and F4+BET - F4).
  3. Internal whole-curve holdout evaluation of the locked RBF-SVR/F4 model on 24
     reserved trajectories (1,920 observations) and high-Dh residual stratification
     at the development 90th percentile (Dh >= 1,745 nm).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import warnings

for _env_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from src_ml import write_formatted_csv

PKG_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PKG_ROOT / "data_processed_ml" / "block1_short_term_baseline_ml.csv"
OUT_DIR = PKG_ROOT / "outputs_reproduced"

NUMERIC_COLS = {
    "time_s",
    "primary_size_nm",
    "concentration_mg_L",
    "pH_reference",
    "ionic_strength_reference_mM",
    "ca_added_reference_mM",
    "mg_added_reference_mM",
    "particle_pH_ultrapure_water",
    "bet_surface_area_m2_g",
}
CATEGORICAL_COLS = {"fluid_type", "crystal_phase"}

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "F0": ("time_s",),
    "F1": ("time_s", "primary_size_nm", "concentration_mg_L", "fluid_type"),
    "F2": (
        "time_s",
        "primary_size_nm",
        "concentration_mg_L",
        "pH_reference",
        "ionic_strength_reference_mM",
        "ca_added_reference_mM",
        "mg_added_reference_mM",
    ),
    "F3": (
        "time_s",
        "primary_size_nm",
        "concentration_mg_L",
        "fluid_type",
        "pH_reference",
        "ionic_strength_reference_mM",
        "ca_added_reference_mM",
        "mg_added_reference_mM",
    ),
    "F4": (
        "time_s",
        "primary_size_nm",
        "concentration_mg_L",
        "fluid_type",
        "pH_reference",
        "ionic_strength_reference_mM",
        "ca_added_reference_mM",
        "mg_added_reference_mM",
        "crystal_phase",
    ),
    "F5": (
        "time_s",
        "primary_size_nm",
        "concentration_mg_L",
        "fluid_type",
        "pH_reference",
        "ionic_strength_reference_mM",
        "ca_added_reference_mM",
        "mg_added_reference_mM",
        "crystal_phase",
        "particle_pH_ultrapure_water",
    ),
    "F4_BET": (
        "time_s",
        "primary_size_nm",
        "concentration_mg_L",
        "fluid_type",
        "pH_reference",
        "ionic_strength_reference_mM",
        "ca_added_reference_mM",
        "mg_added_reference_mM",
        "crystal_phase",
        "bet_surface_area_m2_g",
    ),
}


def make_estimator(model_name: str, seed: int = 42):
    if model_name == "Dummy":
        return DummyRegressor(strategy="mean")
    if model_name == "Ridge":
        return Ridge(alpha=1000.0, random_state=seed)
    if model_name == "RBF-SVR":
        return SVR(kernel="rbf", C=100.0, epsilon=0.05, gamma="scale")
    if model_name == "RF":
        return RandomForestRegressor(
            n_estimators=1000,
            max_depth=40,
            min_samples_split=10,
            min_samples_leaf=8,
            max_features="sqrt",
            random_state=seed,
            n_jobs=-1,
        )
    if model_name == "ANN":
        return MLPRegressor(
            hidden_layer_sizes=(64,),
            activation="relu",
            solver="adam",
            alpha=1e-5,
            learning_rate_init=1e-4,
            batch_size=128,
            max_iter=10000,
            tol=1e-4,
            n_iter_no_change=50,
            early_stopping=False,
            random_state=seed,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def build_pipeline(model_name: str, feature_cols: tuple[str, ...]) -> Pipeline:
    if model_name == "Dummy":
        return Pipeline([("model", make_estimator(model_name))])
    num_cols = [c for c in feature_cols if c in NUMERIC_COLS]
    cat_cols = [c for c in feature_cols if c in CATEGORICAL_COLS]
    num_tf = "passthrough" if model_name == "RF" else StandardScaler()
    transformers = [("numeric", num_tf, num_cols)]
    if cat_cols:
        transformers.append(
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        )
    pre = ColumnTransformer(transformers, remainder="drop")
    return Pipeline([("preprocess", pre), ("model", make_estimator(model_name))])


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    residual = y_pred - y_true
    return {
        "mae_nm": float(np.mean(np.abs(residual))),
        "rmse_nm": float(np.sqrt(np.mean(residual ** 2))),
        "r2": float(r2_score(y_true, y_pred)),
        "mean_bias_nm": float(np.mean(residual)),
    }


def paired_curve_bootstrap_ci(
    curve_mae_a: pd.Series,
    curve_mae_b: pd.Series,
    n_boot: int = 10000,
    seed: int = 20261118,
) -> tuple[float, float, float]:
    """Bootstrap 95% CI for paired curve-level delta MAE (B minus A)."""
    aligned = pd.DataFrame({"a": curve_mae_a, "b": curve_mae_b}).dropna()
    diffs = (aligned["b"] - aligned["a"]).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    return (
        float(diffs.mean()),
        float(np.quantile(boot_means, 0.025)),
        float(np.quantile(boot_means, 0.975)),
    )


def _fit_one_cv_fold(task: tuple) -> tuple[int, np.ndarray]:
    fold_id, model_name, cols, X_tr, y_tr, X_val = task
    pipe = build_pipeline(model_name, cols)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        pipe.fit(X_tr, y_tr)
    return fold_id, pipe.predict(X_val)


def run_block1(include_all_ann: bool = False) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    dev = df[df["cohort_split"] == "development"].reset_index(drop=True)
    hold = df[df["cohort_split"] == "locked_holdout"].reset_index(drop=True)
    assert len(dev) == 7680 and dev["curve_id"].nunique() == 96
    assert len(hold) == 1920 and hold["curve_id"].nunique() == 24

    if (not set(dev.curve_id).isdisjoint(hold.curve_id)
            or set(dev.cv_fold) != set(range(1, 6))
            or dev.groupby("curve_id").cv_fold.nunique().ne(1).any()):
        raise ValueError("Each development curve must belong to exactly one fold and never to holdout.")

    # 1. 5-fold GroupKFold ablation on 96 development curves
    models_to_run = ["Dummy", "Ridge", "RF", "RBF-SVR", "ANN"]
    cv_rows = []
    svr_curve_mae: dict[str, pd.Series] = {}

    for fs_name, cols in FEATURE_SETS.items():
        for model_name in models_to_run:
            # By default run ANN on locked F4 (and F0-F5 if include_all_ann=True)
            if model_name == "ANN" and not include_all_ann and fs_name != "F4":
                continue
            if fs_name == "F4_BET" and model_name != "RBF-SVR":
                continue

            oof_pred = np.empty(len(dev), dtype=float)
            if model_name == "ANN":
                fold_tasks = []
                for fold_id in range(1, 6):
                    val_mask = dev["cv_fold"].eq(fold_id).to_numpy()
                    tr_mask = ~val_mask
                    fold_tasks.append((
                        fold_id, model_name, cols,
                        dev.loc[tr_mask, list(cols)], dev.loc[tr_mask, "target_dh_nm"],
                        dev.loc[val_mask, list(cols)],
                    ))
                with ProcessPoolExecutor(max_workers=5) as pool:
                    for fold_id, pred_f in pool.map(_fit_one_cv_fold, fold_tasks):
                        oof_pred[dev["cv_fold"].eq(fold_id).to_numpy()] = pred_f
            else:
                for fold_id in range(1, 6):
                    val_mask = dev["cv_fold"].eq(fold_id).to_numpy()
                    tr_mask = ~val_mask
                    pipe = build_pipeline(model_name, cols)
                    pipe.fit(dev.loc[tr_mask, list(cols)], dev.loc[tr_mask, "target_dh_nm"])
                    oof_pred[val_mask] = pipe.predict(dev.loc[val_mask, list(cols)])

            m = compute_metrics(dev["target_dh_nm"].to_numpy(), oof_pred)
            per_curve = (
                pd.DataFrame({
                    "curve_id": dev["curve_id"],
                    "ae": np.abs(oof_pred - dev["target_dh_nm"].to_numpy()),
                })
                .groupby("curve_id")["ae"]
                .mean()
            )
            if model_name == "RBF-SVR":
                svr_curve_mae[fs_name] = per_curve

            cv_rows.append({
                "feature_set": fs_name,
                "model": model_name,
                "n_curves": 96,
                "n_points": len(dev),
                "oof_mae_nm": round(m["mae_nm"], 2),
                "curve_median_mae_nm": round(float(per_curve.median()), 2),
                "oof_rmse_nm": round(m["rmse_nm"], 2),
                "oof_r2": round(m["r2"], 4),
            })

    cv_df = pd.DataFrame(cv_rows)
    write_formatted_csv(cv_df, OUT_DIR / "block1_cv_feature_ablation.csv")

    # Paired bootstrap contrasts for RBF-SVR characterization cost-benefit
    d_cryst, lo_cryst, hi_cryst = paired_curve_bootstrap_ci(svr_curve_mae["F3"], svr_curve_mae["F4"])
    d_ph, lo_ph, hi_ph = paired_curve_bootstrap_ci(svr_curve_mae["F4"], svr_curve_mae["F5"])
    d_bet, lo_bet, hi_bet = paired_curve_bootstrap_ci(svr_curve_mae["F4"], svr_curve_mae["F4_BET"])

    # 2. Locked RBF-SVR/F4 trained on full 96-curve development set -> internal 24-curve holdout
    f4_cols = FEATURE_SETS["F4"]
    locked_pipe = build_pipeline("RBF-SVR", f4_cols)
    locked_pipe.fit(dev[list(f4_cols)], dev["target_dh_nm"])
    hold_pred = locked_pipe.predict(hold[list(f4_cols)])

    hold_out = hold[["curve_id", "fluid_type", "particle_id", "crystal_phase", "concentration_mg_L", "time_s", "target_dh_nm"]].copy()
    hold_out["pred_dh_nm"] = hold_pred
    hold_out["residual_nm"] = hold_out["pred_dh_nm"] - hold_out["target_dh_nm"]
    hold_out.to_csv(OUT_DIR / "block1_holdout_point_predictions.csv", index=False)

    all_hold_m = compute_metrics(hold_out["target_dh_nm"].to_numpy(), hold_pred)
    # Curve-level bootstrap 95% CI on 24 holdout curves
    hold_curve_mae = hold_out.assign(ae=hold_out["residual_nm"].abs()).groupby("curve_id")["ae"].mean().to_numpy()
    rng = np.random.default_rng(20261118)
    boot_hold = hold_curve_mae[rng.integers(0, len(hold_curve_mae), size=(10000, len(hold_curve_mae)))].mean(axis=1)

    no_alf_f = hold_out[hold_out["curve_id"] != "DLS-ALF-F"]
    excl_m = compute_metrics(no_alf_f["target_dh_nm"].to_numpy(), no_alf_f["pred_dh_nm"].to_numpy())

    # Post-hoc stratification at development P90 (>= 1,745 nm)
    dev_p90 = float(np.quantile(dev["target_dh_nm"].to_numpy(), 0.90))
    high_tail = hold_out[hold_out["target_dh_nm"] >= dev_p90]
    below_tail = hold_out[hold_out["target_dh_nm"] < dev_p90]

    hold_summary = pd.DataFrame([
        {
            "evaluation_subset": "All 24 locked holdout curves",
            "n_curves": int(hold_out["curve_id"].nunique()),
            "n_points": len(hold_out),
            "mae_nm": round(all_hold_m["mae_nm"], 2),
            "mae_95ci_low_nm": round(float(np.quantile(boot_hold, 0.025)), 2),
            "mae_95ci_high_nm": round(float(np.quantile(boot_hold, 0.975)), 2),
            "rmse_nm": round(all_hold_m["rmse_nm"], 2),
            "pooled_r2": round(all_hold_m["r2"], 4),
            "mean_residual_nm": round(all_hold_m["mean_bias_nm"], 2),
        },
        {
            "evaluation_subset": "Sensitivity excluding high-leverage DLS-ALF-F (23 curves)",
            "n_curves": int(no_alf_f["curve_id"].nunique()),
            "n_points": len(no_alf_f),
            "mae_nm": round(excl_m["mae_nm"], 2),
            "mae_95ci_low_nm": np.nan,
            "mae_95ci_high_nm": np.nan,
            "rmse_nm": round(excl_m["rmse_nm"], 2),
            "pooled_r2": round(excl_m["r2"], 4),
            "mean_residual_nm": round(excl_m["mean_bias_nm"], 2),
        },
        {
            "evaluation_subset": f"Below development P90 (< {dev_p90:.0f} nm)",
            "n_curves": int(below_tail["curve_id"].nunique()),
            "n_points": len(below_tail),
            "mae_nm": round(float(below_tail["residual_nm"].abs().mean()), 2),
            "mae_95ci_low_nm": np.nan,
            "mae_95ci_high_nm": np.nan,
            "rmse_nm": round(float(np.sqrt((below_tail["residual_nm"] ** 2).mean())), 2),
            "pooled_r2": np.nan,
            "mean_residual_nm": round(float(below_tail["residual_nm"].mean()), 2),
        },
        {
            "evaluation_subset": f"Development P90 high-Dh tail (>= {dev_p90:.0f} nm)",
            "n_curves": int(high_tail["curve_id"].nunique()),
            "n_points": len(high_tail),
            "mae_nm": round(float(high_tail["residual_nm"].abs().mean()), 2),
            "mae_95ci_low_nm": np.nan,
            "mae_95ci_high_nm": np.nan,
            "rmse_nm": round(float(np.sqrt((high_tail["residual_nm"] ** 2).mean())), 2),
            "pooled_r2": np.nan,
            "mean_residual_nm": round(float(high_tail["residual_nm"].mean()), 2),
        },
    ])
    write_formatted_csv(hold_summary, OUT_DIR / "block1_holdout_metrics_and_p90_tail.csv")

    return {
        "svr_f4_dev_mae_nm": round(float(svr_curve_mae["F4"].mean()), 2),
        "crystal_delta_mae_nm": (round(d_cryst, 2), round(lo_cryst, 2), round(hi_cryst, 2)),
        "powder_ph_delta_mae_nm": (round(d_ph, 2), round(lo_ph, 2), round(hi_ph, 2)),
        "bet_delta_mae_nm": (round(d_bet, 2), round(lo_bet, 2), round(hi_bet, 2)),
        "holdout_mae_nm": round(all_hold_m["mae_nm"], 2),
        "holdout_r2": round(all_hold_m["r2"], 3),
        "holdout_excl_alf_f_mae_nm": round(excl_m["mae_nm"], 2),
        "p90_cutoff_nm": dev_p90,
        "p90_tail_points": len(high_tail),
        "p90_tail_bias_nm": round(float(high_tail["residual_nm"].mean()), 2),
    }


if __name__ == "__main__":
    res = run_block1()
    print("[Block 1 Summary]", res)
