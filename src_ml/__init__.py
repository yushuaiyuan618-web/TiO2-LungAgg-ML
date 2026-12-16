"""
Grouped machine learning benchmarks for predicting TiO2 nanoparticle
agglomeration (hydrodynamic diameter Dh(t)) in simulated lung fluids across
physicochemical tails (Block 1), biomolecular coronas (Block 2), and 24-h
multi-compartment scales (Block 3).
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

__version__ = "1.0.0"

_INT_COLS = {
    "n_curves",
    "n_points",
    "n_conditions",
    "cutoff_h",
    "threshold_nm",
    "min_consecutive_min",
    "triggered_conditions",
    "total_duration_min",
    "triggered_conditions_100nm_3min",
    "total_bias_events_100nm_3min",
    "total_bias_duration_min_100nm_3min",
    "improved_conditions",
    "additive_level",
    "persistent_bias_duration_min_Model_A",
    "persistent_bias_duration_min_Model_B",
}
_FOUR_DEC_COLS = {"oof_r2", "pooled_r2", "pooled_r2_log10", "wilcoxon_p"}


def write_formatted_csv(df: pd.DataFrame, path: Path) -> None:
    """Write summary table with uniform 2-decimal metrics and integer counts."""
    out = df.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            continue
        if col in _INT_COLS:
            out[col] = out[col].map(lambda v: "" if pd.isna(v) else f"{int(round(float(v)))}")
        elif col in _FOUR_DEC_COLS:
            out[col] = out[col].map(lambda v: "" if pd.isna(v) else f"{float(v):.4f}")
        else:
            out[col] = out[col].map(lambda v: "" if pd.isna(v) else f"{float(v):.2f}")
    out.to_csv(path, index=False)
