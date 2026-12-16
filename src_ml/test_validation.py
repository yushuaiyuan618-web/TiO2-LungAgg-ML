"""Regression tests using synthetic inputs and published aggregate metrics only."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src_ml import block2_corona_loco_bias as b2
from src_ml import block3_24h_cross_scale_forecast as b3


class ValidationTests(unittest.TestCase):
    def test_bias_threshold_and_sign(self):
        values = dict(enumerate([100, 150, 100, -120, -100, -130, 99, 130, 150], 1))
        events = b2.detect_persistent_bias_events(values)
        self.assertEqual([(e["start_min"], e["end_min"]) for e in events], [(1, 3), (4, 6)])

    def test_missing_window_breaks_event(self):
        self.assertEqual(b2.detect_persistent_bias_events({1: 100, 2: 150, 4: 100}), [])

    def test_conditions_receive_equal_weight(self):
        score = b3.condition_weighted_scorer(np.array(["a", "a", "b"]), np.array([5., 5., 5.]))
        self.assertAlmostEqual(score(np.array([5., 5., 15.])), 5.)

    def test_model_inputs_exclude_outcomes(self):
        for name, spec in b2.FEATURE_SPECS.items():
            expected = {"time_s", "particle_id", "fluid_type"}
            if name == "Model_B":
                expected.add("additive_level")
            self.assertEqual(set(spec["columns"]), expected)

    def test_missing_input_explains_how_to_supply_local_data(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "TIO2_BLOCK2_INPUT"):
                b2.load_aligned(Path(tmp) / "missing.csv")

    def test_legacy_table_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.csv"
            path.write_text("obs_index,corona_series,additive_conc_mg_L\n1,BSA,0\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "aligned"):
                b2.load_aligned(path)

    def test_paired_intervals_and_durations(self):
        results = pd.read_csv(b2.OUT_DIR / "block2_loco_model_comparison.csv")
        svr = results[results.algorithm == "RBF-SVR"].set_index(["corona_series", "feature_set"])
        for series, expect in [
            ("BSA", (223.34, 228.45, 218, 286, -47.82, 48.36)),
            ("DPPC", (75.38, 66.12, 39, 20, -26.07, 6.60)),
        ]:
            a, b = (svr.loc[series, model] for model in ("Model_A", "Model_B"))
            actual = (round(a.condition_weighted_mae_nm, 2), round(b.condition_weighted_mae_nm, 2),
                      a.total_bias_duration_min_100nm_3min, b.total_bias_duration_min_100nm_3min,
                      b.paired_p025_nm, b.paired_p975_nm)
            self.assertEqual(actual, expect)
        rf = results[results.algorithm == "RF"].set_index(["corona_series", "feature_set"])
        ra, rb = (rf.loc["BSA", model] for model in ("Model_A", "Model_B"))
        self.assertEqual(
            (round(ra.condition_weighted_mae_nm, 2), round(rb.condition_weighted_mae_nm, 2),
             ra.total_bias_duration_min_100nm_3min, rb.total_bias_duration_min_100nm_3min,
             rb.B_minus_A_nm, rb.paired_p025_nm, rb.paired_p975_nm, int(rb.improved_conditions)),
            (260.74, 217.22, 318, 231, -43.51, -98.30, 9.62, 15),
        )

    def test_anchor_and_forecast_scope(self):
        anchor = pd.read_csv(b2.OUT_DIR / "block3_grouped_permutation_and_2h_anchor.csv")
        row = anchor[anchor.anchored_mae_nm.notna()].iloc[0]
        self.assertEqual((row.baseline_mae_nm, row.anchored_mae_nm, row.wilcoxon_p),
                         (2837.83, 2472.1, 0.0667))
        fwd = pd.read_csv(b2.OUT_DIR / "block3_time_forward_extrapolation.csv")
        for cutoff, count in [(8, 90), (12, 30)]:
            sub = fwd[fwd.cutoff_h == cutoff]
            self.assertEqual(set(sub.n_points), {count})
            self.assertEqual(set(sub.n_conditions), {30})


if __name__ == "__main__":
    unittest.main()
