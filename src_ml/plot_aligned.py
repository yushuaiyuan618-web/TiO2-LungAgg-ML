"""Render aligned Figures 3, 4, S3 and the graphical abstract from processed tables.

Run python -B -m src_ml.plot_aligned from the package directory.
"""
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from src_ml import block2_corona_loco_bias as ml

PKG = ml.PKG_ROOT
FIGDIR = PKG / "figures_reproduced"
INK, MUTED, GRID, SPINE = "#16243A", "#5A6B7B", "#E4E9ED", "#7B8A97"
BLUE, TEAL, VERM, PLUM, NAVY = "#2B6CB0", "#00897B", "#C8501E", "#7A4A8C", "#16324F"
MODELA, MODELB = VERM, TEAL
W = 7.48
NAMES = {
    "Fig3": "Fig3_Block2_Corona_Persistent_Bias_Heatmap",
    "Fig4": "Fig4_Block2_Representative_Corona_Trajectories",
    "FigS3": "FigS3_Block2_Algorithm_Comparison_and_Sensitivity",
    "Graphical": "Graphical_Abstract_JHM",
}


def apply_jhm_style():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "mathtext.default": "regular", "font.size": 7, "axes.titlesize": 7.6, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.edgecolor": SPINE,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "figure.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
    })


def save(fig, key):
    FIGDIR.mkdir(exist_ok=True)
    for ext, kw in (("png", {"dpi": 400}), ("pdf", {})):
        fig.savefig(FIGDIR / f"{NAMES[key]}.{ext}", **kw)
    plt.close(fig)


def box(ax, x, y, w, h, fc, ec="none", lw=0.8, r=0.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def fig3(t, win, ev):
    fig = plt.figure(figsize=(W, 5.4))
    outer = fig.add_gridspec(1, 2, left=0.095, right=0.995, top=0.905, bottom=0.165, wspace=0.27)
    cmap = LinearSegmentedColormap.from_list("bal", ["#164E89", "#759FCA", "#F9FAF8", "#EEA46F", "#982D14"])
    for i, s in enumerate(["BSA", "DPPC"]):
        g = t[t.corona_series == s]
        n = len(g)
        inner = outer[i].subgridspec(1, 2, wspace=0.06)
        for j, m in enumerate("AB"):
            ax = fig.add_subplot(inner[j])
            mat = np.array([win[c, m].res.values for c in g.index])
            im = ax.imshow(mat, aspect="auto", interpolation="nearest", cmap=cmap, vmin=-600, vmax=600)
            ax.set_title(["A  Without level", "B  With level"][j], fontsize=7, fontweight="bold", color=[MODELA, MODELB][j], pad=3)
            ax.set_xticks([0, 4, 9, 14, 19], [1, 5, 10, 15, 20])
            ax.set_xlabel("Nominal minute")
            ax.set_yticks(range(n), [f"{p}·{f}  {int(l):,}" for p, f, l in zip(g.particle_id, g.fluid_type, g.additive_level)] if j == 0 else [""] * n)
            ax.tick_params(length=0, pad=2)
            ax.tick_params(axis="y", labelsize=5.8)
            for k, c in enumerate(g.index):
                if k and k % (n // 4) == 0:
                    ax.axhline(k - .5, lw=1.6, color="white")
                for e in ev[c, m]:
                    ax.add_patch(Rectangle((e["start_min"] - 1.5, k - .46), e["duration_min"], .92, ec=INK, fc="none", lw=0.9))
            for sp in ax.spines.values():
                sp.set_visible(False)
        x0 = outer[i].get_position(fig).x0
        fig.text(x0 - (0.085 if i == 0 else 0.095), 0.93, f"{'ab'[i]}  {s}: {n} held-out conditions (rows: powder·fluid  level, mg/L)",
                 fontsize=7.6, fontweight="bold", ha="left", va="bottom")
    cax = fig.add_axes([0.30, 0.075, 0.40, 0.016])
    bar = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    bar.outline.set_visible(False)
    bar.set_label("Median residual, predicted − observed (nm)", fontsize=6.5, labelpad=1.5)
    fig.text(0.5, 0.008, "Black frames: ≥3 consecutive windows with same-sign median residual ≥100 nm (persistent bias)",
             ha="center", fontsize=6.3, color=MUTED)
    save(fig, "Fig3")


def fig4(t, win, ev, raw):
    cids = ["BSA-A30-GMB-1040", "BSA-R30-ALF-1040", "BSA-A30-GMB-260", "DPPC-A30-ALF-12", "DPPC-A30-GMB-12", "DPPC-A30-ALF-200"]
    fig, axs = plt.subplots(2, 3, figsize=(W, 4.95))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.885, bottom=0.165, hspace=0.62, wspace=0.27)
    x = np.arange(.5, 20)
    for i, (cid, ax) in enumerate(zip(cids, axs.flat)):
        a = t.loc[cid]
        pts = raw[raw.condition_id == cid]
        ax.scatter(pts.time_s / 60, pts.target_dh_nm, s=5, color="#9AA8B5", alpha=.7, edgecolors="none", zorder=2)
        ax.plot(x, win[cid, "A"].obs, color=NAVY, marker="o", lw=1.1, ms=2.6, zorder=4)
        ax.plot(x, win[cid, "A"].pred, color=MODELA, ls="--", lw=1.4, zorder=3)
        ax.plot(x, win[cid, "B"].pred, color=MODELB, lw=1.4, zorder=3)
        lo, hi = ax.get_ylim()
        ax.set_ylim(max(0, lo - .03 * (hi - lo)), hi + .30 * (hi - lo))
        for j, (m, col) in enumerate([("A", MODELA), ("B", MODELB)]):
            yy = .93 - j * .075
            ax.add_patch(Rectangle((0, yy), 20, .05, transform=ax.get_xaxis_transform(), color="#E8EEF2", lw=0))
            for e in ev[cid, m]:
                ax.add_patch(Rectangle((e["start_min"] - 1, yy), e["duration_min"], .05, transform=ax.get_xaxis_transform(), color=col, lw=0))
        ax.set_xlim(-.2, 20.3)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.grid(axis="y")
        ax.set_title(f"{'abcdef'[i]}  {a.corona_series} · {a.particle_id}·{a.fluid_type} · {int(a.additive_level):,} mg/L", loc="left", fontsize=7.2, fontweight="bold", pad=11)
        ax.text(0, 1.015, f"MAE (nm):  A {a.condition_mae_nm_Model_A:.0f}   B {a.condition_mae_nm_Model_B:.0f}", transform=ax.transAxes, fontsize=6.3, color=MUTED)
        if i % 3 == 0:
            ax.set_ylabel("Apparent diameter (nm)")
        if i >= 3:
            ax.set_xlabel("Nominal time (min)")
    fig.legend(handles=[Line2D([], [], marker="o", color="#9AA8B5", ls="", ms=3, label="Retained point"),
                        Line2D([], [], marker="o", color=NAVY, lw=1.1, ms=3, label="1-min window median"),
                        Line2D([], [], color=MODELA, ls="--", lw=1.4, label="A  Without level (prediction)"),
                        Line2D([], [], color=MODELB, lw=1.4, label="B  With level (prediction)")],
               ncol=4, loc="lower center", bbox_to_anchor=(.5, .045), fontsize=6.3, columnspacing=1.4)
    fig.text(.5, .012, "Top strips: persistent bias for A (upper) and B (lower); ≥3 consecutive 1-min windows with same-sign median residual ≥100 nm. Vertical scales differ.",
             ha="center", fontsize=6, color=MUTED)
    save(fig, "Fig4")


def figs3(cmp_, gr):
    fig = plt.figure(figsize=(W, 3.7))
    gs = fig.add_gridspec(2, 3, left=0.105, right=0.995, top=0.80, bottom=0.115, wspace=0.34, hspace=0.62, width_ratios=[1.45, 1, 1])
    algs = [("RBF-SVR", "RBF-SVR"), ("RF", "RF"), ("Ridge", "Ridge"), ("Time_Baseline_Median", "Time median")]
    for i, s in enumerate(["BSA", "DPPC"]):
        ax = fig.add_subplot(gs[i, 0])
        ax.set_title(f"{'ab'[i]}  {s}: condition-weighted MAE", loc="left", fontsize=7.6, fontweight="bold", pad=4)
        for k, (a, _) in enumerate(algs):
            for j, m in enumerate(["Model_A", "Model_B"]):
                v = cmp_[(cmp_.corona_series == s) & (cmp_.algorithm == a) & (cmp_.feature_set == m)].condition_weighted_mae_nm.iloc[0]
                ax.barh(k + (j - .5) * .36, v, height=.32, color=[MODELA, MODELB][j])
                ax.text(v + 4, k + (j - .5) * .36, f"{v:.1f}", va="center", fontsize=6)
        ax.set_yticks(range(4), [l for _, l in algs])
        ax.invert_yaxis()
        ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
        ax.set_xlabel("MAE (nm)")
    for i, s in enumerate(["BSA", "DPPC"]):
        sub_s = gr[gr.corona_series == s]
        vmax = sub_s.total_duration_min.max()
        for j, m in enumerate(["Model_A", "Model_B"]):
            ax = fig.add_subplot(gs[i, 1 + j])
            sub = sub_s[sub_s.feature_set == m].sort_values(["threshold_nm", "min_consecutive_min"])
            ax.imshow(sub.total_duration_min.to_numpy().reshape(3, 3), cmap="Blues", vmin=0, vmax=vmax * 1.15, aspect="auto")
            for k, r in enumerate(sub.itertuples()):
                ax.text(k % 3, k // 3, f"{r.triggered_conditions} / {r.total_duration_min}", ha="center", va="center", fontsize=6.2, fontweight="bold",
                        color="white" if r.total_duration_min > .55 * vmax else INK)
            ax.add_patch(Rectangle((.5, .5), 1, 1, ec="#EE8423", lw=1.6, fc="none"))
            ax.set_xticks(range(3), [2, 3, 5])
            ax.set_yticks(range(3), [50, 100, 200] if j == 0 else [""] * 3)
            ax.tick_params(length=0)
            ax.set_title(f"{s} · Model {m[-1]}", fontsize=6.8, fontweight="bold", color=[MODELA, MODELB][j], pad=3)
            if i == 1:
                ax.set_xlabel("Required windows")
            if j == 0:
                ax.set_ylabel("Threshold (nm)")
            for sp in ax.spines.values():
                sp.set_visible(False)
    fig.text(0.105, 0.94, "Model A  Without level", color=MODELA, fontsize=7, fontweight="bold")
    fig.text(0.285, 0.94, "Model B  With level", color=MODELB, fontsize=7, fontweight="bold")
    fig.text(0.60, 0.94, "Cells: affected conditions / total minutes of bias (RBF-SVR)", fontsize=7, fontweight="bold")
    fig.text(0.60, 0.895, "Orange outline: primary rule (100 nm, three windows)", fontsize=6.3, color=MUTED)
    save(fig, "FigS3")


def graphical():
    fig = plt.figure(figsize=(12.5, 5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    heads = [(BLUE, "1  Exposure context"), (TEAL, "2  Leakage-controlled validation"), (VERM, "3  What the models showed")]
    xs, wd = [1.2, 34.6, 68], 30.8
    for (col, h), x in zip(heads, xs):
        box(ax, x, 3.2, wd, 36, "#F5F8FA", ec="#D3DDE4", lw=1.2, r=1.2)
        box(ax, x, 33.4, wd, 5.8, col, r=1.2)
        ax.text(x + wd / 2, 36.3, h, color="white", fontsize=15, fontweight="bold", ha="center", va="center")
    for xa in (32.3, 65.7):
        ax.add_patch(FancyArrowPatch((xa, 21), (xa + 2, 21), arrowstyle="-|>", mutation_scale=22, color=SPINE, lw=2))
    rng = np.random.default_rng(3)
    x0 = xs[0]
    ax.text(x0 + 1.4, 31.4, "Inhaled TiO$_2$ in two lung compartments", fontsize=12.2, fontweight="bold", va="center")
    for k, (ttl, sub, col) in enumerate([("Extracellular fluids, pH 7.3", "SLF · PAF · GMB · SS", "#2E7DAF"),
                                         ("Macrophage lysosome, pH 4.5", "ALF (citrate-rich; phase reversal)", "#B5532A")]):
        y = 22.8 - k * 9.6
        box(ax, x0 + 1.2, y, wd - 2.4, 7.4, "white", ec=col, lw=1.8, r=0.8)
        ax.text(x0 + 2.2, y + 5.2, ttl, fontsize=11.6, fontweight="bold", color=col, va="center")
        ax.text(x0 + 2.2, y + 2.2, sub, fontsize=10.4, color=MUTED, va="center")
        for q in range(7):
            ax.add_patch(Circle((x0 + 20.6 + (q % 4) * 0.9 + rng.normal(0, .06), y + 2.2 + (q // 4) * 1.5), .35, fc="#9AA8B5", ec="none"))
        ax.add_patch(FancyArrowPatch((x0 + 24.4, y + 3.6), (x0 + 25.8, y + 3.6), arrowstyle="-|>", mutation_scale=9, color=SPINE, lw=1))
        for q in range(9):
            ax.add_patch(Circle((x0 + 27.1 + np.clip(rng.normal(0, .48), -0.9, 0.9), y + 3.6 + np.clip(rng.normal(0, .48), -1.1, 1.1)), .46, fc=NAVY, ec="white", lw=.4))
    ax.text(x0 + wd / 2, 5.0, "When must apparent size be measured directly?", fontsize=11.0, ha="center", va="center", color=MUTED, style="italic")
    x0 = xs[1]
    items = [("Whole-curve holdout", "120 curves (10–80 mg/L TiO$_2$, 0–20 min)", BLUE),
             ("Leave-one-condition-out", "24 BSA & 16 DPPC profiles (20 mg/L TiO$_2$)", TEAL),
             ("Multi-hour forecasting", "30 curves (0–24 h); 8 h and 12 h cutoffs", PLUM)]
    for k, (a, b, col) in enumerate(items):
        y = 25.0 - k * 9.6
        box(ax, x0 + 1.2, y, wd - 2.4, 7.6, "white", ec=col, lw=1.8, r=0.8)
        ax.add_patch(Circle((x0 + 3.8, y + 3.8), 1.45, fc=col, ec="none"))
        ax.text(x0 + 3.8, y + 3.8, str(k + 1), color="white", fontsize=11.8, fontweight="bold", ha="center", va="center")
        ax.text(x0 + 6.3, y + 5.5, a, fontsize=12.0, fontweight="bold", color=col, va="center")
        ax.text(x0 + 6.3, y + 2.2, b, fontsize=10.3, va="center")
    ax.text(x0 + wd / 2, 5.0, "The split unit sets what a model can access", fontsize=11.0, ha="center", va="center", color=MUTED, style="italic")
    x0 = xs[2]
    kp = [("Crystal phase", "254 → 153 nm", "holdout MAE: 178 nm", BLUE),
          ("DPPC / BSA mg/L", "39 → 20 min", "BSA RF: 261 → 217 nm", TEAL),
          ("8 h / 12 h cutoffs", "4,679 → 2,681 nm", "12 h: persistence; >5 µm limit", VERM)]
    for k, (a, b, c, col) in enumerate(kp):
        y = 25.0 - k * 9.6
        box(ax, x0 + 1.2, y, wd - 2.4, 7.6, "white", ec=col, lw=1.8, r=0.8)
        ax.text(x0 + 2.3, y + 5.6, a, fontsize=11.0, fontweight="bold", color=MUTED, va="center")
        ax.text(x0 + wd - 2.3, y + 5.6, c, fontsize=9.3, color=MUTED, va="center", ha="right")
        ax.text(x0 + 2.3, y + 2.3, b, fontsize=15.8, fontweight="bold", color=col, va="center")
    ax.text(x0 + wd / 2, 5.0, "Identifies where direct characterization is required", fontsize=10.8, ha="center", va="center", color=MUTED, style="italic")
    save(fig, "Graphical")


def from_tables(only_ga=False):
    apply_jhm_style()
    out = PKG / "outputs_reproduced"
    raw = ml.load_aligned()
    conditions = out / "block2_condition_errors_and_bias.csv"
    if not conditions.is_file():
        raise FileNotFoundError("Run python -B -m src_ml.block2_corona_loco_bias to generate the local condition table.")
    t = pd.read_csv(conditions, float_precision="round_trip")
    if "minute_medians_observed_nm" not in t or "additive_level" not in t:
        raise ValueError("The aligned condition results are required. Run Block 2 before rendering.")
    t = t.sort_values(["corona_series", "particle_id", "fluid_type", "additive_level"]).set_index("condition_id")
    if not t.index.is_unique or set(t.index) != set(raw.condition_id):
        raise ValueError("The condition table does not match the aligned input. Run Block 2.")
    observed = raw.groupby(["condition_id", "minute_window"]).target_dh_nm.median()
    win, ev = {}, {}
    for cid, row in t.iterrows():
        for m in "AB":
            frame = pd.DataFrame({
                "obs": json.loads(row["minute_medians_observed_nm"]),
                "pred": json.loads(row[f"minute_medians_pred_{m}_nm"]),
                "res": json.loads(row[f"minute_medians_residual_{m}_nm"]),
            }, index=range(1, 21))
            np.testing.assert_allclose(frame.obs, observed.loc[cid], rtol=0, atol=1e-9)
            win[cid, m] = frame
            ev[cid, m] = ml.detect_persistent_bias_events(frame.res.to_dict())
            assert sum(e["duration_min"] for e in ev[cid, m]) == row[f"persistent_bias_duration_min_Model_{m}"]
    graphical()
    if not only_ga:
        fig3(t, win, ev)
        fig4(t, win, ev, raw)
        cmp_ = pd.read_csv(out / "block2_loco_model_comparison.csv", float_precision="round_trip")
        gr = pd.read_csv(out / "block2_persistent_bias_sensitivity_grid.csv")
        figs3(cmp_, gr)
    print("Staged figures in", FIGDIR)


if __name__ == "__main__":
    from_tables()
