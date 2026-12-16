"""
Block 3 (0-24 h Multi-Compartment Cross-Scale ML Generalization & Forecasting):
  1. Whole-curve 30-fold nested Leave-One-Condition-Out (LOCO) validation across
     four feature sets (F0_Time, F1_Cat, F2_Phys, F3_PhysCat), four ML algorithms
     (RBF-SVR, RF, GBR, Ridge) plus Time_Baseline_Median, and linear vs. log10(Dh)
     target scaling (234 condition-time means across 30 trajectories at 37 C).
  2. Out-of-fold grouped permutation importance (100 repeats on F2_Phys/GBR/log10)
     comparing contributions within one model on the reported optical response.
  3. Paired single-point 2-h experimental anchor evaluation over 4-24 h (180 points).
  4. Time-forward forecasting across 0-12 h -> 24 h (204 -> 30 test points) and
     0-8 h -> 10, 12, 24 h (144 -> 90 test points), comparing time encodings.
     The 24 h / 12 h ratio is retrospective. Late readings exceed the instrument range.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

for _env_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from src_ml import write_formatted_csv

PKG_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PKG_ROOT / "data_processed_ml" / "block3_24h_cross_scale_ml.csv"
OUT_DIR = PKG_ROOT / "outputs_reproduced"

SEED = 42
CHEM_COLS = [
    "pH_reference",
    "ionic_strength_reference_mM",
    "ca_added_reference_mM",
    "mg_added_reference_mM",
]
PARTICLE_COLS = [
    "crystal_code",
    "primary_size_nm",
    "bet_surface_area_m2_g",
    "particle_pH_ultrapure_water",
]
CATEGORICAL_COLS = ["crystal_phase", "fluid_type"]

FEATURE_SETS = {
    "F0_Time": ["model_time"],
    "F1_Cat": ["model_time", "primary_size_nm", "crystal_phase", "fluid_type"],
    "F2_Phys": ["model_time", *PARTICLE_COLS, *CHEM_COLS],
    "F3_PhysCat": ["model_time", *PARTICLE_COLS, *CHEM_COLS, "fluid_type"],
    "F2_Phys+2h": ["model_time", *PARTICLE_COLS, *CHEM_COLS, "anchor_log10_dh_2h"],
}

ML_ALGORITHMS = ("RBF-SVR", "RF", "Ridge", "GBR")
TARGET_SCALES = ("linear", "log10")


def to_target(y_nm: np.ndarray, scale: str) -> np.ndarray:
    return np.log10(y_nm) if scale == "log10" else y_nm


def to_nm(pred: np.ndarray, scale: str) -> np.ndarray:
    return np.power(10.0, pred) if scale == "log10" else pred


def get_param_grid(algorithm: str, scale: str) -> ParameterGrid:
    if algorithm == "RBF-SVR":
        return ParameterGrid({
            "C": [1000.0, 10000.0, 100000.0] if scale == "linear" else [1.0, 10.0, 100.0],
            "epsilon": [100.0, 500.0] if scale == "linear" else [0.01, 0.06],
            "gamma": ["scale", 0.08],
        })
    if algorithm == "RF":
        return ParameterGrid({"max_depth": [6, None], "min_samples_leaf": [1, 3]})
    if algorithm == "GBR":
        return ParameterGrid({"n_estimators": [80, 160], "max_depth": [1, 3]})
    if algorithm == "Ridge":
        return ParameterGrid({"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]})
    raise ValueError(f"Unknown algorithm: {algorithm}")


def make_estimator(algorithm: str, params: dict):
    if algorithm == "RBF-SVR":
        return SVR(kernel="rbf", **params)
    if algorithm == "RF":
        return RandomForestRegressor(n_estimators=64, random_state=SEED, n_jobs=1, **params)
    if algorithm == "GBR":
        return GradientBoostingRegressor(learning_rate=0.05, random_state=SEED, **params)
    if algorithm == "Ridge":
        return Ridge(**params)
    raise ValueError(f"Unknown algorithm: {algorithm}")


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cats = [c for c in CATEGORICAL_COLS if c in X.columns]
    nums = [c for c in X.columns if c not in cats]
    steps = [("numeric", StandardScaler(), nums)]
    if cats:
        steps.append(("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats))
    return ColumnTransformer(steps)


def build_feature_frame(df: pd.DataFrame, set_name: str, use_log_time: bool = False) -> pd.DataFrame:
    cols = FEATURE_SETS[set_name]
    out = pd.DataFrame(index=df.index)
    for c in cols:
        if c == "model_time":
            out[c] = df["log1p_time_h"] if use_log_time else df["time_h"]
        else:
            out[c] = df[c]
    return out


def condition_weighted_scorer(groups_arr: np.ndarray, y_obs_nm: np.ndarray):
    cond_codes, _ = pd.factorize(groups_arr, sort=True)
    cond_counts = np.bincount(cond_codes)
    weights = 1.0 / (len(cond_counts) * cond_counts[cond_codes])

    def _score(pred_nm: np.ndarray) -> float:
        return float(weights @ np.abs(pred_nm - y_obs_nm))

    return _score


def nested_fit_predict(
    X: pd.DataFrame,
    y_nm: np.ndarray,
    groups: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    configs: list[tuple[str, str]],
    select_best_single: bool = False,
    keep_fitted: bool = False,
) -> dict:
    inner_Prepared = []
    splitter = GroupKFold(n_splits=5)
    for tr_sub, va_sub in splitter.split(train_idx, groups=groups[train_idx]):
        a_idx, b_idx = train_idx[tr_sub], train_idx[va_sub]
        enc = make_preprocessor(X)
        Xa = enc.fit_transform(X.iloc[a_idx])
        Xb = enc.transform(X.iloc[b_idx])
        scorer = condition_weighted_scorer(groups[b_idx], y_nm[b_idx])
        n_grp = len(set(groups[b_idx]))
        inner_Prepared.append((y_nm[a_idx], Xa, Xb, scorer, n_grp))

    selected = []
    for alg, scale in configs:
        best_loss = np.inf
        best_params = None
        for params in get_param_grid(alg, scale):
            loss_sum, grp_sum = 0.0, 0
            for ya, Xa, Xb, scorer, n_grp in inner_Prepared:
                est = make_estimator(alg, params).fit(Xa, to_target(ya, scale))
                loss_sum += n_grp * scorer(to_nm(est.predict(Xb), scale))
                grp_sum += n_grp
            avg_loss = loss_sum / grp_sum
            if avg_loss < best_loss:
                best_loss, best_params = avg_loss, params
        selected.append((alg, scale, best_loss, best_params))

    if select_best_single:
        selected = [min(selected, key=lambda item: item[2])]

    outer_enc = make_preprocessor(X)
    X_tr = outer_enc.fit_transform(X.iloc[train_idx])
    X_va = outer_enc.transform(X.iloc[val_idx])

    results = {}
    for alg, scale, inner_loss, params in selected:
        est = make_estimator(alg, params).fit(X_tr, to_target(y_nm[train_idx], scale))
        pred_nm = to_nm(est.predict(X_va), scale)
        results[(alg, scale)] = {
            "pred_nm": pred_nm,
            "params": params,
            "inner_mae_nm": inner_loss,
            "fitted": (outer_enc, est) if keep_fitted else None,
        }
    return results


def score_predictions(df_eval: pd.DataFrame, pred_col: str = "pred_dh_nm") -> dict[str, float]:
    def _single(y_t: np.ndarray, y_p: np.ndarray) -> dict[str, float]:
        err = y_p - y_t
        ly = np.log10(y_t)
        lp = np.log10(np.maximum(y_p, 1.0))
        return {
            "mae_nm": float(np.mean(np.abs(err))),
            "rmse_nm": float(np.sqrt(np.mean(err ** 2))),
            "mape_pct": float(100.0 * np.mean(np.abs(err / y_t))),
            "r2": float(r2_score(y_t, y_p)) if len(y_t) > 1 and np.ptp(y_t) > 0 else np.nan,
            "r2_log10": float(r2_score(ly, lp)) if len(y_t) > 1 and np.ptp(ly) > 0 else np.nan,
        }

    per_cond = pd.DataFrame([
        _single(g["target_dh_nm"].to_numpy(), g[pred_col].to_numpy())
        for _, g in df_eval.groupby("condition_id")
    ])
    pooled = _single(df_eval["target_dh_nm"].to_numpy(), df_eval[pred_col].to_numpy())
    return {
        "n_conditions": len(per_cond),
        "n_points": len(df_eval),
        "condition_weighted_mae_nm": round(float(per_cond["mae_nm"].mean()), 2),
        "condition_weighted_rmse_nm": round(float(per_cond["rmse_nm"].mean()), 2),
        "condition_mape_pct": round(float(per_cond["mape_pct"].mean()), 2),
        "pooled_r2": round(pooled["r2"], 4),
        "pooled_r2_log10": round(pooled["r2_log10"], 4),
    }


def curve_kinetic_model(kind: str, t: np.ndarray, params: np.ndarray) -> np.ndarray:
    d0, delta, t50 = params[:3]
    if kind == "Exp-Sat":
        frac = -np.expm1(-np.log(2.0) * t / t50)
    elif kind == "Hill":
        with np.errstate(divide="ignore"):
            frac = special.expit(params[3] * (np.log(t) - np.log(t50)))
    else:
        raise ValueError(kind)
    return d0 + delta * frac


def fit_guarded_kinetic_curve(kind: str, t_train: np.ndarray, y_train: np.ndarray, t_test: np.ndarray):
    scale = max(float(y_train.max()), 1.0)
    yn = y_train / scale
    low, high = [0.0, 0.0, 0.05], [2.0, 20.0, 240.0]
    times = [0.4, 2.0, 6.0, 16.0, 55.0, 150.0]
    if kind == "Hill":
        low.append(0.15)
        high.append(8.0)
        shapes = [(t50, n) for t50 in times for n in (0.6, 1.5, 3.0, 6.0)]
    else:
        shapes = [(t50,) for t50 in times]

    starts = [
        [d0, delta, *sh]
        for d0, delta in [(max(yn.min() * 0.8, 0.01), max(yn.max() - yn.min(), 0.1)), (0.01, 1.3)]
        for sh in shapes
    ]
    res_list = [
        optimize.least_squares(
            lambda p: curve_kinetic_model(kind, t_train, p) - yn,
            st,
            bounds=(low, high),
            x_scale="jac",
            max_nfev=500,
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
        )
        for st in starts
    ]
    ok = [r for r in res_list if r.success]
    best = min(ok or res_list, key=lambda r: r.cost)
    p_phys = best.x.copy()
    p_phys[:2] *= scale
    raw_pred = curve_kinetic_model(kind, t_test, p_phys)
    cap = 2.0 * float(y_train.max())
    fallback = (not best.success) or (not np.all(np.isfinite(raw_pred)))
    guarded_pred = np.full_like(raw_pred, y_train[-1]) if fallback else np.minimum(raw_pred, cap)
    return guarded_pred, raw_pred


def _fit_b3_loco_worker(task: tuple):
    X, y_nm, groups, cid, all_configs, keep_fitted = task
    val_idx = np.flatnonzero(groups == cid)
    tr_idx = np.flatnonzero(groups != cid)
    return val_idx, nested_fit_predict(X, y_nm, groups, tr_idx, val_idx, all_configs, keep_fitted=keep_fitted)


def _anchor_fold(args):
    cid, g_4h, X_prior, X_anch, y_4h, all_configs = args
    va_i = np.flatnonzero(g_4h == cid)
    tr_i = np.flatnonzero(g_4h != cid)
    p_res = nested_fit_predict(X_prior, y_4h, g_4h, tr_i, va_i, all_configs, select_best_single=True)
    chosen_cfg = next(iter(p_res.keys()))
    a_res = nested_fit_predict(X_anch, y_4h, g_4h, tr_i, va_i, [chosen_cfg])
    return tuple(float(np.mean(np.abs(out[chosen_cfg]["pred_nm"] - y_4h[va_i]))) for out in (p_res,a_res))


def run_block3(max_workers: int = 6) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH, float_precision="round_trip").sort_values(["condition_id", "time_h"]).reset_index(drop=True)
    assert len(df) == 234 and df["condition_id"].nunique() == 30

    conditions = sorted(df["condition_id"].unique())
    groups = df["condition_id"].to_numpy()
    y_nm = df["target_dh_nm"].to_numpy()
    all_configs = [(alg, sc) for alg in ML_ALGORITHMS for sc in TARGET_SCALES]

    # 1. Whole-curve 30-fold LOCO across F0_Time, F1_Cat, F2_Phys, F3_PhysCat
    loco_rows = []
    fitted_f2_folds = []

    # Time_Baseline_Median reference
    for sc in TARGET_SCALES:
        base_preds = np.empty(len(df), dtype=float)
        for cid in conditions:
            is_c = df["condition_id"].eq(cid).to_numpy()
            tr_sub = df.loc[~is_c]
            med_map = tr_sub.assign(yt=to_target(tr_sub["target_dh_nm"].to_numpy(), sc)).groupby("time_h")["yt"].median()
            base_preds[is_c] = to_nm(df.loc[is_c, "time_h"].map(med_map).to_numpy(), sc)
        sc_res = score_predictions(df.assign(pred_dh_nm=base_preds))
        loco_rows.append({
            "feature_set": "F0_Time",
            "algorithm": "Time_Baseline_Median",
            "target_scale": sc,
            **sc_res,
        })

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for fs_name in ("F0_Time", "F1_Cat", "F2_Phys", "F3_PhysCat"):
            X = build_feature_frame(df, fs_name, use_log_time=False)
            oof_by_cfg = {cfg: np.empty(len(df), dtype=float) for cfg in all_configs}
            tasks = [(X, y_nm, groups, cid, all_configs, fs_name == "F2_Phys") for cid in conditions]
            for val_idx, fold_res in pool.map(_fit_b3_loco_worker, tasks):
                if fs_name == "F2_Phys":
                    fitted_f2_folds.append(fold_res)
                for cfg, info in fold_res.items():
                    oof_by_cfg[cfg][val_idx] = info["pred_nm"]

            for (alg, sc), preds in oof_by_cfg.items():
                sc_res = score_predictions(df.assign(pred_dh_nm=preds))
                loco_rows.append({
                    "feature_set": fs_name,
                    "algorithm": alg,
                    "target_scale": sc,
                    **sc_res,
                })

    loco_df = pd.DataFrame(loco_rows).sort_values("condition_weighted_mae_nm").reset_index(drop=True)
    write_formatted_csv(loco_df, OUT_DIR / "block3_loco_cross_scale_summary.csv")

    # 2. Out-of-fold grouped permutation importance on F2_Phys / GBR / log10 (100 repeats)
    best_f2_cfg = ("GBR", "log10")
    base_f2_mae = float(
        loco_df[
            (loco_df["feature_set"] == "F2_Phys")
            & (loco_df["algorithm"] == "GBR")
            & (loco_df["target_scale"] == "log10")
        ]["condition_weighted_mae_nm"].iloc[0]
    )
    X_f2 = build_feature_frame(df, "F2_Phys")
    rng = np.random.default_rng(SEED)
    cond_order = list(df.groupby("condition_id").groups.keys())
    lookup = X_f2.assign(condition_id=df["condition_id"]).drop_duplicates("condition_id").set_index("condition_id").loc[cond_order]

    perm_groups = {
        "Exposure time": ["model_time"],
        "Fluid chemistry": CHEM_COLS,
        "Particle descriptors": PARTICLE_COLS,
    }
    perm_anchor_rows = []
    repeats = 100
    for grp_label, cols in perm_groups.items():
        donor_orders = np.array([rng.permutation(len(cond_order)) for _ in range(repeats)])
        holdout_losses = []
        for idx, (cid, curve) in enumerate(df.groupby("condition_id")):
            orig = X_f2.loc[curve.index]
            vals = np.broadcast_to(orig.to_numpy(), (repeats, *orig.shape)).copy()
            pos = X_f2.columns.get_indexer(cols)
            if grp_label == "Exposure time":
                vals[:, :, pos[0]] = np.array([
                    rng.permutation(orig["model_time"].to_numpy()) for _ in range(repeats)
                ])
            else:
                donor = lookup[cols].to_numpy()[donor_orders[:, idx]]
                vals[:, :, pos] = donor[:, None, :]
            altered = pd.DataFrame(vals.reshape(-1, X_f2.shape[1]), columns=X_f2.columns)
            enc, est = fitted_f2_folds[idx][best_f2_cfg]["fitted"]
            preds = to_nm(est.predict(enc.transform(altered)), best_f2_cfg[1])
            holdout_losses.append(
                np.abs(preds.reshape(repeats, len(curve)) - curve["target_dh_nm"].to_numpy()).mean(axis=1)
            )
        inc = np.mean(holdout_losses, axis=0) - base_f2_mae
        perm_anchor_rows.append({
            "analysis_type": "Grouped OOF permutation (F2_Phys/GBR/log10)",
            "comparison": grp_label,
            "baseline_mae_nm": round(base_f2_mae, 2),
            "mean_delta_mae_nm": round(float(np.mean(inc)), 2),
            "p2_5_nm": round(float(np.quantile(inc, 0.025)), 2),
            "p97_5_nm": round(float(np.quantile(inc, 0.975)), 2),
            "improved_conditions": np.nan,
            "wilcoxon_p": np.nan,
        })

    # 3. Paired 2-h anchor evaluation over 4-24 h (180 test points)
    df_4h = df[df["time_h"] >= 4.0].reset_index(drop=True)
    assert len(df_4h) == 180
    X_prior = build_feature_frame(df_4h, "F2_Phys")
    X_anch = build_feature_frame(df_4h, "F2_Phys+2h")
    g_4h = df_4h["condition_id"].to_numpy()
    y_4h = df_4h["target_dh_nm"].to_numpy()

    prior_maes, anch_maes = [], []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for prior, anchored in pool.map(_anchor_fold, [(cid, g_4h, X_prior, X_anch, y_4h, all_configs) for cid in conditions]):
            prior_maes.append(prior)
            anch_maes.append(anchored)

    gains = np.round(np.array(prior_maes) - np.array(anch_maes), 10)
    w_res = stats.wilcoxon(gains, method="exact")
    perm_anchor_rows.append({
        "analysis_type": "Paired 2-h anchor (4-24 h window, 180 pts)",
        "comparison": "F2_Phys+2h vs. F2_Phys prior",
        "baseline_mae_nm": round(float(np.mean(prior_maes)), 2),
        "mean_delta_mae_nm": round(float(np.mean(anch_maes) - np.mean(prior_maes)), 2),
        "median_gain_nm": round(float(np.median(gains)), 2),  # median condition MAE reduction
        "anchored_mae_nm": round(float(np.mean(anch_maes)), 2),
        "improved_conditions": int(np.sum(gains > 0)),
        "wilcoxon_p": round(float(w_res.pvalue), 4),
    })
    write_formatted_csv(pd.DataFrame(perm_anchor_rows), OUT_DIR / "block3_grouped_permutation_and_2h_anchor.csv")

    # 4. Time-forward forecasting (12 h -> 24 h and 8 h -> 10, 12, 24 h) & retrospective 24h/12h grouping
    fwd_configs = [(alg, sc) for alg in ("RBF-SVR", "RF", "Ridge") for sc in TARGET_SCALES]
    wide_12_24 = df.pivot(index="condition_id", columns="time_h", values="target_dh_nm")
    ratio_24_12 = (wide_12_24[24.0] / wide_12_24[12.0]).to_dict()

    fwd_rows = []
    ratio_group_stats = {}
    for cutoff_h in (12.0, 8.0):
        tr_mask = df["time_h"].le(cutoff_h).to_numpy()
        tr_idx = np.flatnonzero(tr_mask)
        te_idx = np.flatnonzero(~tr_mask)
        test_df = df.iloc[te_idx].copy()

        # Persistence baseline
        last_vals = df.iloc[tr_idx].groupby("condition_id", sort=False).tail(1).set_index("condition_id")["target_dh_nm"]
        pers_pred = test_df["condition_id"].map(last_vals).to_numpy()
        pers_sc = score_predictions(test_df.assign(pred_dh_nm=pers_pred))
        fwd_rows.append({
            "cutoff_h": int(cutoff_h),
            "method": "Persistence",
            "time_mapping": "last_observed",
            "target_scale": "linear",
            **pers_sc,
        })

        if cutoff_h == 12.0:
            p_df = test_df.assign(
                pred_dh_nm=pers_pred,
                ae=np.abs(pers_pred - test_df["target_dh_nm"].to_numpy()),
                ratio=test_df["condition_id"].map(ratio_24_12),
            )
            near_p = p_df[p_df["ratio"] <= 1.10]
            cont_p = p_df[p_df["ratio"] > 1.10]
            ratio_group_stats = {
                "near_plateau_n": len(near_p),
                "near_plateau_12h_mae_nm": round(float(near_p["ae"].mean()), 1),
                "continued_increase_n": len(cont_p),
                "continued_increase_12h_mae_nm": round(float(cont_p["ae"].mean()), 1),
            }

        # ML models under linear t vs. compressed log(1+t)
        for t_map, use_log in (("linear_t", False), ("log1p_t", True)):
            X_fwd = build_feature_frame(df, "F2_Phys+2h", use_log_time=use_log)
            res_fwd = nested_fit_predict(X_fwd, y_nm, groups, tr_idx, te_idx, fwd_configs)
            for (alg, sc), info in res_fwd.items():
                sc_m = score_predictions(test_df.assign(pred_dh_nm=info["pred_nm"]))
                fwd_rows.append({
                    "cutoff_h": int(cutoff_h),
                    "method": alg,
                    "time_mapping": t_map,
                    "target_scale": sc,
                    **sc_m,
                })

        # Guarded parametric kinetic fits (Exp-Sat & Hill)
        for kin_kind in ("Exp-Sat", "Hill"):
            g_preds = []
            for cid, c_all in df.groupby("condition_id"):
                c_tr = c_all[c_all["time_h"] <= cutoff_h]
                c_te = c_all[c_all["time_h"] > cutoff_h]
                gp, _ = fit_guarded_kinetic_curve(
                    kin_kind,
                    c_tr["time_h"].to_numpy(),
                    c_tr["target_dh_nm"].to_numpy(),
                    c_te["time_h"].to_numpy(),
                )
                g_preds.append(c_te.assign(pred_dh_nm=gp))
            kin_eval = pd.concat(g_preds, ignore_index=True)
            sc_k = score_predictions(kin_eval)
            fwd_rows.append({
                "cutoff_h": int(cutoff_h),
                "method": f"Guarded_{kin_kind}",
                "time_mapping": "parametric_t",
                "target_scale": "linear",
                **sc_k,
            })

    fwd_df = pd.DataFrame(fwd_rows)
    write_formatted_csv(fwd_df, OUT_DIR / "block3_time_forward_extrapolation.csv")

    f1_rf = loco_df[(loco_df["feature_set"] == "F1_Cat") & (loco_df["algorithm"] == "RF") & (loco_df["target_scale"] == "linear")].iloc[0]
    f2_gbr = loco_df[(loco_df["feature_set"] == "F2_Phys") & (loco_df["algorithm"] == "GBR") & (loco_df["target_scale"] == "log10")].iloc[0]
    svr_8h_lin = fwd_df[(fwd_df["cutoff_h"] == 8) & (fwd_df["method"] == "RBF-SVR") & (fwd_df["time_mapping"] == "linear_t") & (fwd_df["target_scale"] == "linear")].iloc[0]
    svr_8h_log = fwd_df[(fwd_df["cutoff_h"] == 8) & (fwd_df["method"] == "RBF-SVR") & (fwd_df["time_mapping"] == "log1p_t") & (fwd_df["target_scale"] == "linear")].iloc[0]

    return {
        "loco_f1_rf_linear_mae_nm": float(f1_rf["condition_weighted_mae_nm"]),
        "loco_f2_gbr_log10_mae_nm": float(f2_gbr["condition_weighted_mae_nm"]),
        "loco_f2_gbr_log10_r2_log10": float(f2_gbr["pooled_r2_log10"]),
        "anchor_2h_mae_prior_to_anchored_nm": (round(float(np.mean(prior_maes)), 1), round(float(np.mean(anch_maes)), 1)),
        "forecast_8h_svr_linear_to_log1p_mae_nm": (
            float(svr_8h_lin["condition_weighted_mae_nm"]),
            float(svr_8h_log["condition_weighted_mae_nm"]),
        ),
        **ratio_group_stats,
    }


if __name__ == "__main__":
    res = run_block3()
    print("[Block 3 Summary]", res)
