"""
Block 2 (0-20 min BSA Protein & DPPC Surfactant Biomolecular Corona Perturbation):
  1. Separate 24- and 16-fold Leave-One-Condition-Out (LOCO) validation (24 BSA folds +
     16 DPPC folds) with inner 5-fold condition-grouped hyperparameter tuning
     comparing concentration-omitted (Model_A) and concentration-encoded (Model_B) specifications across
     RBF-SVR, RF, Ridge, and a training-fold minute-window median baseline.
  2. Fixed 1-min window median residual persistent-bias detector
     (|e_tilde_{c,w}| >= 100 nm maintained in identical sign for >= 3 consecutive
     1-min windows) plus full 3 x 3 threshold-duration sensitivity grid
     ({50, 100, 200 nm} x {2, 3, 5 min}).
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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from src_ml import write_formatted_csv

PKG_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = Path(os.environ.get(
    "TIO2_BLOCK2_INPUT", PKG_ROOT / "data_processed_ml" / "block2_corona_loco_ml.csv"
))
OUT_DIR = PKG_ROOT / "outputs_reproduced"

PARAM_GRIDS = {
    "Ridge": {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
    "RBF-SVR": {"C": [10.0, 100.0, 500.0], "epsilon": [0.05, 5.0, 20.0], "gamma": ["scale", 0.1]},
    "RF": {"n_estimators": [200], "max_depth": [6, 12, None], "min_samples_leaf": [1, 3, 5]},
}

FEATURE_SPECS = {
    "Model_A": {
        "columns": ["time_s", "particle_id", "fluid_type"],
        "numeric": ["time_s"],
        "categorical": ["particle_id", "fluid_type"],
    },
    "Model_B": {
        "columns": ["time_s", "particle_id", "fluid_type", "additive_level"],
        "numeric": ["time_s", "additive_level"],
        "categorical": ["particle_id", "fluid_type"],
    },
}

SENSITIVITY_GRID = [
    (thr, min_w) for thr in (50.0, 100.0, 200.0) for min_w in (2, 3, 5)
]


class DeterministicRF(RandomForestRegressor):
    """RandomForestRegressor with deterministic fixed-order tree summation."""

    def predict(self, X):
        mat = np.asarray(X, dtype=np.float32, order="C")
        pred = np.zeros(mat.shape[0], dtype=np.float64)
        for tree in self.estimators_:
            pred += tree.predict(mat, check_input=False)
        return pred / len(self.estimators_)


def make_pipeline(algorithm: str, spec: dict, params: dict) -> Pipeline:
    if algorithm == "Ridge":
        est = Ridge(**params)
    elif algorithm == "RBF-SVR":
        est = SVR(kernel="rbf", **params)
    elif algorithm == "RF":
        est = DeterministicRF(random_state=42, n_jobs=1, **params)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    pre = ColumnTransformer(
        [
            ("numeric", "passthrough" if algorithm == "RF" else StandardScaler(), spec["numeric"]),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), spec["categorical"]),
        ],
        sparse_threshold=0,
    )
    return Pipeline([("preprocess", pre), ("model", est)])


def detect_persistent_bias_events(
    window_medians: dict[int, float],
    threshold_nm: float = 100.0,
    min_consecutive_windows: int = 3,
) -> list[dict]:
    """Identify consecutive 1-min windows exceeding threshold_nm with identical sign."""
    events = []
    run_sign = 0
    run_windows: list[int] = []

    def _flush():
        if len(run_windows) >= min_consecutive_windows:
            vals = [window_medians[w] for w in run_windows]
            events.append({
                "direction": "overestimation" if run_sign > 0 else "underestimation",
                "start_min": run_windows[0],
                "end_min": run_windows[-1],
                "duration_min": len(run_windows),
                "event_median_bias_nm": float(np.median(vals)),
            })

    for w in range(1, 21):
        val = window_medians.get(w, np.nan)
        if not np.isfinite(val) or abs(val) < threshold_nm:
            _flush()
            run_sign, run_windows = 0, []
            continue
        sgn = 1 if val > 0 else -1
        if sgn == run_sign:
            run_windows.append(w)
        else:
            _flush()
            run_sign, run_windows = sgn, [w]
    _flush()
    return events


def _fit_one_loco_fold(task: tuple) -> list[pd.DataFrame]:
    series_df, held_cond = task
    is_held = series_df["condition_id"].eq(held_cond)
    train_df = series_df.loc[~is_held]
    held_df = series_df.loc[is_held]

    groups = train_df["condition_id"].to_numpy()
    y_train = train_df["target_dh_nm"].to_numpy()

    inner_splits = []
    for fit_idx, val_idx in GroupKFold(n_splits=5).split(train_df, y_train, groups):
        _, codes, counts = np.unique(groups[val_idx], return_inverse=True, return_counts=True)
        inner_splits.append((fit_idx, val_idx, codes, counts))

    fold_outputs = []
    # Training-fold time-window median baseline
    win_med = train_df.groupby("minute_window")["target_dh_nm"].median()
    base_pred = held_df["minute_window"].map(win_med).to_numpy()
    for fs_name in ("Model_A", "Model_B"):
        blk = held_df.copy()
        blk["algorithm"] = "Time_Baseline_Median"
        blk["feature_set"] = fs_name
        blk["pred_dh_nm"] = base_pred
        blk["residual_nm"] = blk["pred_dh_nm"] - blk["target_dh_nm"]
        blk["best_params"] = "{}"
        fold_outputs.append(blk)

    for fs_name, spec in FEATURE_SPECS.items():
        X_train = train_df[spec["columns"]]
        X_val = held_df[spec["columns"]]
        for alg in PARAM_GRIDS:
            best_score = np.inf
            best_params = None
            for params in ParameterGrid(PARAM_GRIDS[alg]):
                cond_maes = []
                for fit_idx, val_idx, codes, counts in inner_splits:
                    pipe = make_pipeline(alg, spec, params)
                    pipe.fit(X_train.iloc[fit_idx], y_train[fit_idx])
                    err = np.abs(pipe.predict(X_train.iloc[val_idx]) - y_train[val_idx])
                    cond_maes.extend(np.bincount(codes, weights=err) / counts)
                score = float(np.mean(cond_maes))
                if score < best_score:
                    best_score, best_params = score, params

            final_pipe = make_pipeline(alg, spec, best_params)
            final_pipe.fit(X_train, y_train)
            pred = final_pipe.predict(X_val)

            blk = held_df.copy()
            blk["algorithm"] = alg
            blk["feature_set"] = fs_name
            blk["pred_dh_nm"] = pred
            blk["residual_nm"] = blk["pred_dh_nm"] - blk["target_dh_nm"]
            blk["best_params"] = json.dumps(best_params, sort_keys=True)
            fold_outputs.append(blk)

    return fold_outputs


def load_aligned(path=DATA_PATH):
    """Reject legacy point series before training or plotting the aligned profiles."""
    if not Path(path).is_file():
        raise FileNotFoundError(
            "Block 2 requires a local 3,189-row CSV. Set TIO2_BLOCK2_INPUT to its path. "
            "Blocks 1 and 3 can run independently. See README.md."
        )
    df = pd.read_csv(path, float_precision="round_trip")
    if "additive_level" not in df or df.groupby("corona_series").size().to_dict() != {"BSA": 1912, "DPPC": 1277}:
        raise ValueError("Block 2 requires the aligned 3,189-row processed table. See README.md.")
    df = df.sort_values("obs_index").reset_index(drop=True)
    if (df.isna().any().any() or df.obs_index.duplicated().any()
            or df.duplicated(["condition_id", "time_s"]).any()
            or not df.time_s.isin(range(15, 1201, 15)).all()
            or not df.minute_window.eq((df.time_s + 59) // 60).all()
            or not df.target_dh_nm.between(0, 10000, inclusive="right").all()):
        raise ValueError("Invalid time, point index or apparent diameter in Block 2.")
    for series, levels in [("BSA", [0, 5, 10, 260, 520, 1040]), ("DPPC", [12, 50, 100, 200])]:
        sub = df[df.corona_series == series]
        expected = sorted(f"{series}-{p}-{f}-{v}" for p in ["A30", "R30"] for f in ["ALF", "GMB"] for v in levels)
        ids = series + "-" + sub.particle_id + "-" + sub.fluid_type + "-" + sub.additive_level.astype(str)
        if (not ids.eq(sub.condition_id).all()
                or sorted(sub.condition_id.unique()) != expected
                or not sub.loco_fold.eq(sub.condition_id.map(dict(zip(expected, range(1, len(expected)+1))))).all()
                or not sub.groupby("condition_id").minute_window.nunique().eq(20).all()):
            raise ValueError(f"Inconsistent profile labels, folds or minute windows in {series}.")
    return df


def run_block2(max_workers: int = 6) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_aligned()

    tasks = []
    for series_name in ("BSA", "DPPC"):
        sub = df[df["corona_series"] == series_name].reset_index(drop=True)
        for cond_id in sorted(sub["condition_id"].unique()):
            tasks.append((sub, cond_id))

    all_blocks = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for res_list in pool.map(_fit_one_loco_fold, tasks):
            all_blocks.extend(res_list)

    oof = pd.concat(all_blocks, ignore_index=True)

    return summarize_predictions(oof)


def summarize_predictions(oof):
    # 1. Per-condition MAE & persistent-bias table (RBF-SVR primary + all algorithms summary)
    summary_rows = []
    cond_rows = []
    sens_rows = []

    for series_name in ("BSA", "DPPC"):
        s_oof = oof[oof["corona_series"] == series_name]
        for alg in ("RBF-SVR", "RF", "Ridge", "Time_Baseline_Median"):
            a_oof = s_oof[s_oof["algorithm"] == alg]
            for fs_name in ("Model_A", "Model_B"):
                sub = a_oof[a_oof["feature_set"] == fs_name]
                per_cond_mae = sub.groupby("condition_id")["residual_nm"].apply(lambda r: float(np.mean(np.abs(r))))
                pooled_r2 = float(r2_score(sub["target_dh_nm"], sub["pred_dh_nm"]))
                pooled_rmse = float(np.sqrt(np.mean(sub["residual_nm"] ** 2)))

                # Compute primary persistent-bias events (100 nm, 3 min)
                n_trig_cond = 0
                n_events = 0
                total_dur_min = 0
                for cid, c_grp in sub.groupby("condition_id"):
                    win_meds = c_grp.groupby("minute_window")["residual_nm"].median().to_dict()
                    evts = detect_persistent_bias_events(win_meds, 100.0, 3)
                    dur = sum(e["duration_min"] for e in evts)
                    if evts:
                        n_trig_cond += 1
                        n_events += len(evts)
                        total_dur_min += dur
                    if alg == "RBF-SVR":
                        first = c_grp.iloc[0]
                        cond_rows.append({
                            "corona_series": series_name,
                            "condition_id": cid,
                            "particle_id": first["particle_id"],
                            "fluid_type": first["fluid_type"],
                            "additive_level": first["additive_level"],
                            "feature_set": fs_name,
                            "condition_mae_nm": float(per_cond_mae.loc[cid]),
                            "persistent_bias_events": len(evts),
                            "persistent_bias_duration_min": dur,
                        })

                summary_rows.append({
                    "corona_series": series_name,
                    "algorithm": alg,
                    "feature_set": fs_name,
                    "n_conditions": len(per_cond_mae),
                    "n_points": len(sub),
                    "condition_weighted_mae_nm": round(float(per_cond_mae.mean()), 2),
                    "condition_mae_sd_nm": round(float(per_cond_mae.std(ddof=1)), 2),
                    "condition_median_mae_nm": round(float(per_cond_mae.median()), 2),
                    "pooled_rmse_nm": round(pooled_rmse, 2),
                    "pooled_r2": round(pooled_r2, 4),
                    "triggered_conditions_100nm_3min": n_trig_cond,
                    "total_bias_events_100nm_3min": n_events,
                    "total_bias_duration_min_100nm_3min": total_dur_min,
                })

                if alg == "RBF-SVR":
                    for thr, min_w in SENSITIVITY_GRID:
                        t_cond, t_dur = 0, 0
                        for _, c_grp in sub.groupby("condition_id"):
                            w_meds = c_grp.groupby("minute_window")["residual_nm"].median().to_dict()
                            ev = detect_persistent_bias_events(w_meds, thr, min_w)
                            if ev:
                                t_cond += 1
                                t_dur += sum(e["duration_min"] for e in ev)
                        sens_rows.append({
                            "corona_series": series_name,
                            "feature_set": fs_name,
                            "threshold_nm": int(thr),
                            "min_consecutive_min": int(min_w),
                            "triggered_conditions": t_cond,
                            "total_duration_min": t_dur,
                        })

    sum_df = pd.DataFrame(summary_rows)
    # Paired condition bootstrap (10,000 resamples, seed=42) for each ML learner.
    for series in ("BSA", "DPPC"):
        for alg_name in ("RBF-SVR", "RF", "Ridge"):
            sub = oof[(oof.corona_series == series) & (oof.algorithm == alg_name)]
            g = sub.groupby(["condition_id", "feature_set"]).residual_nm.apply(lambda e: e.abs().mean()).unstack()
            ordered = sub.sort_values(["particle_id", "fluid_type", "additive_level"]).condition_id.unique()
            delta = (g.Model_B - g.Model_A).loc[ordered].to_numpy()
            limits = np.quantile(np.random.default_rng(42).choice(delta, (10000, len(delta))).mean(axis=1), [.025, .975])
            mask = (sum_df.corona_series == series) & (sum_df.algorithm == alg_name) & (sum_df.feature_set == "Model_B")
            sum_df.loc[mask, ["B_minus_A_nm", "paired_p025_nm", "paired_p975_nm", "improved_conditions"]] = [
                round(delta.mean(), 2), *np.round(limits, 2), int((delta < 0).sum())]
    write_formatted_csv(sum_df, OUT_DIR / "block2_loco_model_comparison.csv")

    cond_piv = (
        pd.DataFrame(cond_rows)
        .pivot(
            index=["corona_series", "condition_id", "particle_id", "fluid_type", "additive_level"],
            columns="feature_set",
            values=["condition_mae_nm", "persistent_bias_duration_min"],
        )
    )
    cond_piv.columns = [f"{m}_{fs}" for m, fs in cond_piv.columns]
    cond_piv = cond_piv.reset_index()
    cond_piv["delta_mae_B_minus_A_nm"] = (
        cond_piv["condition_mae_nm_Model_B"] - cond_piv["condition_mae_nm_Model_A"]
    )
    # Preserve the 20 plotted windows per condition in this existing results table.
    # Predictions and errors remain separate from the modeling inputs.
    svr = oof[oof.algorithm == "RBF-SVR"]
    for fs, suffix in (("Model_A", "A"), ("Model_B", "B")):
        windows = svr[svr.feature_set == fs].groupby(["condition_id", "minute_window"])[
            ["target_dh_nm", "pred_dh_nm", "residual_nm"]].median()
        assert len(windows) == 800
        for field, label in (("target_dh_nm", "observed"), ("pred_dh_nm", "pred_" + suffix),
                             ("residual_nm", "residual_" + suffix)):
            wide = windows[field].unstack().reindex(columns=range(1, 21))
            assert wide.shape == (40, 20) and wide.notna().all().all()
            series = wide.apply(lambda x: json.dumps(x.tolist(), separators=(",", ":")), axis=1)
            col = "minute_medians_" + label + "_nm"
            values = cond_piv.condition_id.map(series)
            if col in cond_piv:
                assert cond_piv[col].equals(values)
            cond_piv[col] = values
    write_formatted_csv(cond_piv, OUT_DIR / "block2_condition_errors_and_bias.csv")

    write_formatted_csv(pd.DataFrame(sens_rows), OUT_DIR / "block2_persistent_bias_sensitivity_grid.csv")

    dppc_svr = sum_df[(sum_df["corona_series"] == "DPPC") & (sum_df["algorithm"] == "RBF-SVR")].set_index("feature_set")
    bsa_svr = sum_df[(sum_df["corona_series"] == "BSA") & (sum_df["algorithm"] == "RBF-SVR")].set_index("feature_set")

    return {
        "dppc_svr_mae_A_to_B_nm": (
            round(float(dppc_svr.loc["Model_A", "condition_weighted_mae_nm"]), 2),
            round(float(dppc_svr.loc["Model_B", "condition_weighted_mae_nm"]), 2),
        ),
        "dppc_svr_bias_min_A_to_B": (
            int(dppc_svr.loc["Model_A", "total_bias_duration_min_100nm_3min"]),
            int(dppc_svr.loc["Model_B", "total_bias_duration_min_100nm_3min"]),
        ),
        "bsa_svr_bias_min_A_to_B": (
            int(bsa_svr.loc["Model_A", "total_bias_duration_min_100nm_3min"]),
            int(bsa_svr.loc["Model_B", "total_bias_duration_min_100nm_3min"]),
        ),
        "bsa_svr_mae_A_to_B_nm": (
            round(float(bsa_svr.loc["Model_A", "condition_weighted_mae_nm"]), 2),
            round(float(bsa_svr.loc["Model_B", "condition_weighted_mae_nm"]), 2),
        ),
    }


if __name__ == "__main__":
    res = run_block2()
    print("[Block 2 Summary]", res)
