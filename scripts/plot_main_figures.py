#!/usr/bin/env python3
"""Generate publication-grade Fig. 2 - Fig. 5 directly from verified P3 & v02 CSVs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path("/mnt/data/yongan-admin-2/projects/林老师-多矿物数字岩心重构-X01")
FIG_DIR = ROOT / "_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Explicitly register Times New Roman
FONT_DIR = Path("/mnt/data/yongan-admin-2/.local/share/fonts/msttcorefonts")
for f in ["Times.TTF", "Timesbd.TTF", "Timesi.TTF", "Timesbi.TTF"]:
    fp = FONT_DIR / f
    if fp.exists():
        font_manager.fontManager.addfont(str(fp))

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.9,
    "axes.labelcolor": "#000000",
    "text.color": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": True,
    "legend.edgecolor": "#000000",
    "legend.facecolor": "#ffffff",
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

# Academic Okabe-Ito / Nature-inspired muted palette
COLORS = {
    "majority": "#7F7F7F",
    "nearest": "#4C78A8",
    "mps": "#F58518",
    "wgan": "#E45756",
    "mt00": "#72B7B2",
    "mt01": "#54A24B",
    "mt10": "#B279A2",
    "mt11": "#1F3B73",
}
METHOD_ORDER = ["majority", "nearest", "mps", "wgan", "mt00", "mt01", "mt10", "mt11"]
METHOD_LABELS = {
    "majority": "Majority",
    "nearest": "Nearest",
    "mps": "Cond. MPS",
    "wgan": "Cond. WGAN",
    "mt00": "MT-00",
    "mt01": "MT-01",
    "mt10": "MT-10",
    "mt11": "MT-11",
}

main_df = pd.read_csv(ROOT / "_reports/p3/main.csv")
bulk_df = pd.read_csv(ROOT / "_reports/p3_v02/bulk_accuracy.csv")
seed_df = pd.read_csv(ROOT / "_reports/p3_v02/seed_stability.csv")
trans_df = pd.read_csv(ROOT / "_reports/p3_v02/transition_mae.csv")

def add_panel_label(ax, label, x=-0.12, y=1.05):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=12, fontweight="bold",
            color="#000000", va="bottom", ha="left")

# =====================================================================
# Fig. 2: Evaluation Degeneration & Multi-Metric Benchmark (k=3 equidistant)
# =====================================================================
def plot_fig2():
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), gridspec_kw={"width_ratios": [1.0, 1.35, 1.05]})
    plt.subplots_adjust(wspace=0.34)

    # Panel a: BGS Majority Degeneration (Overall Solid Accuracy vs Calcite F1)
    ax = axes[0]
    bgs_cores = ["AH", "AL", "BH", "BL"]
    maj_bgs = bulk_df[(bulk_df["method"] == "majority") & (bulk_df["core"].isin(bgs_cores))]
    acc_vals = []
    cal_f1 = []
    for c in bgs_cores:
        sub = maj_bgs[maj_bgs["core"] == c]
        acc_vals.append(sub["overall_solid_accuracy"].iloc[0] * 100.0)
        csub = sub[sub["mineral"] == "calcite"]
        cal_f1.append(csub["mineral_f1"].iloc[0] * 100.0 if len(csub) else 0.0)

    y = np.arange(len(bgs_cores))
    h = 0.34
    ax.barh(y - h/2, acc_vals, height=h, color="#4C78A8", edgecolor="#000000", linewidth=0.7, label="Overall solid acc.")
    ax.barh(y + h/2, cal_f1, height=h, color="#E45756", edgecolor="#000000", linewidth=0.7, label="Calcite F1")
    for i, (av, cf) in enumerate(zip(acc_vals, cal_f1)):
        ax.text(av + 1.5, y[i] - h/2, f"{av:.1f}%", va="center", ha="left", fontsize=8.5, color="#000000")
        ax.text(cf + 1.5, y[i] + h/2, f"{cf:.1f}%", va="center", ha="left", fontsize=8.5, color="#000000")
    ax.set_yticks(y)
    ax.set_yticklabels(bgs_cores)
    ax.set_xlim(0, 114)
    ax.set_xlabel("Percentage (%)")
    ax.set_ylabel("BGS carbonate core")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2, fontsize=8.2, frameon=True)
    add_panel_label(ax, "a", x=-0.16)

    # Panel b: Discrete Heatmap of High-Loss Throat Wall MAE (k=3 equidistant) with full cell borders
    ax = axes[1]
    k3 = main_df[main_df["condition"] == "3"].copy()
    ds_list = ["BGS", "Ruhr4", "Ruhr8"]
    ds_labels = ["BGS\n($\\times 10^{-4}$)", "Ruhr 4 $\\mu$m\n($\\times 10^{-2}$)", "Ruhr 8 $\\mu$m\n($\\times 10^{-2}$)"]
    mat = np.zeros((len(METHOD_ORDER), len(ds_list)))
    norm_mat = np.zeros_like(mat)
    scales = [1e4, 1e2, 1e2]
    for j, (ds, sc) in enumerate(zip(ds_list, scales)):
        col_vals = []
        for i, m in enumerate(METHOD_ORDER):
            val = k3[(k3["dataset"] == ds) & (k3["method"] == m)]["high_mae"].iloc[0]
            mat[i, j] = val * sc
            col_vals.append(val)
        cmin, cmax = min(col_vals), max(col_vals)
        for i in range(len(METHOD_ORDER)):
            norm_mat[i, j] = (col_vals[i] - cmin) / (cmax - cmin + 1e-12)

    im = ax.imshow(norm_mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=1)
    # Full four-sided borders for EVERY cell
    nrows, ncols = mat.shape
    for r in range(nrows + 1):
        ax.axhline(r - 0.5, color="#000000", linewidth=0.75)
    for c in range(ncols + 1):
        ax.axvline(c - 0.5, color="#000000", linewidth=0.75)
    for i in range(nrows):
        for j in range(ncols):
            txt_color = "#ffffff" if norm_mat[i, j] > 0.65 else "#000000"
            fmt = f"{mat[i, j]:.2f}" if j > 0 else f"{mat[i, j]:.2f}"
            ax.text(j, i, fmt, ha="center", va="center", fontsize=8.5, color=txt_color)
    ax.set_xticks(np.arange(ncols))
    ax.set_xticklabels(ds_labels)
    ax.set_yticks(np.arange(nrows))
    ax.set_yticklabels([METHOD_LABELS[m] for m in METHOD_ORDER])
    ax.set_xlabel("High-loss throat wall MAE")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color("#000000")
    add_panel_label(ax, "b", x=-0.18)

    # Panel c: Solid Macro-F1 dot-line comparison across 3 datasets
    ax = axes[2]
    y = np.arange(len(METHOD_ORDER))
    markers = {"BGS": "o", "Ruhr4": "s", "Ruhr8": "D"}
    dcolors = {"BGS": "#1F3B73", "Ruhr4": "#E45756", "Ruhr8": "#54A24B"}
    dlabels = {"BGS": "BGS", "Ruhr4": "Ruhr 4 μm", "Ruhr8": "Ruhr 8 μm"}
    for ds in ds_list:
        vals = [k3[(k3["dataset"] == ds) & (k3["method"] == m)]["macro_f1"].iloc[0] for m in METHOD_ORDER]
        ax.plot(vals, y, marker=markers[ds], color=dcolors[ds], linewidth=1.2, markersize=5.5, label=dlabels[ds])
    ax.set_yticks(y)
    ax.set_yticklabels([METHOD_LABELS[m] for m in METHOD_ORDER])
    ax.invert_yaxis()
    ax.set_xlabel("Unobserved solid Macro-F1")
    ax.set_xlim(0.10, 0.68)
    ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.4, color="#888888")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.5)
    add_panel_label(ax, "c", x=-0.18)

    fig.savefig(FIG_DIR / "fig2_degeneration_eval.png")
    fig.savefig(FIG_DIR / "fig2_degeneration_eval.pdf")
    plt.close(fig)

# =====================================================================
# Fig. 3: Slice Count Scaling & 3-Seed Ablation Stability
# =====================================================================
def plot_fig3():
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.05, 1.15]})
    plt.subplots_adjust(wspace=0.30)

    # Panel a: MT-11 Macro-F1 vs slice count (0, 1, 3, 5)
    ax = axes[0]
    slices = ["0", "1", "3", "5"]
    x = np.array([0, 1, 3, 5])
    mt11 = main_df[(main_df["method"] == "mt11") & (main_df["condition"].isin(slices))]
    for ds, mk, col, lbl in [("BGS", "o", "#1F3B73", "BGS (4-core mean)"),
                              ("Ruhr4", "s", "#E45756", "Ruhr 4 μm"),
                              ("Ruhr8", "D", "#54A24B", "Ruhr 8 μm")]:
        vals = [mt11[(mt11["dataset"] == ds) & (mt11["condition"] == s)]["macro_f1"].iloc[0] for s in slices]
        ax.plot(x, vals, marker=mk, color=col, linewidth=1.6, markersize=6, label=lbl)
    ax.set_xticks(x)
    ax.set_xlabel("Number of equidistant 2D mineral slices")
    ax.set_ylabel("Unobserved solid Macro-F1 (MT-11)")
    ax.set_ylim(0.12, 0.64)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4, color="#888888")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="center right", fontsize=8.5)
    add_panel_label(ax, "a", x=-0.14)

    # Panel b: 3-Seed paired ablation stability (MT-11 minus MT-00 endpoint oil MAE)
    ax = axes[1]
    sub = seed_df[(seed_df["metric"] == "oil_mae") & (seed_df["contrast"] == "mt11-mt00")].copy()
    core_order = ["AH", "AL", "BH", "BL", "Ruhr8", "Ruhr4"]
    core_labels = ["BGS-AH", "BGS-AL", "BGS-BH", "BGS-BL", "Ruhr 8 μm", "Ruhr 4 μm"]
    y = np.arange(len(core_order))
    seed_markers = {0: "o", 1: "s", 2: "D"}
    seed_colors = {0: "#1F3B73", 1: "#F58518", 2: "#54A24B"}
    seed_names = {0: "Seed 1181", 1: "Seed 1182", 2: "Seed 1183"}

    ax.axvline(0.0, color="#000000", linestyle="--", linewidth=1.0)
    for sg in [0, 1, 2]:
        xs = []
        for c in core_order:
            row = sub[(sub["core"] == c) & (sub["seed_group"] == sg)]
            xs.append(row["difference"].iloc[0])
        ax.scatter(xs, y + (sg - 1) * 0.16, marker=seed_markers[sg], color=seed_colors[sg],
                   s=42, edgecolor="#000000", linewidth=0.5, label=seed_names[sg], zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(core_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Endpoint oil MAE difference (MT-11 minus MT-00)")
    ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.4, color="#888888")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.5)
    add_panel_label(ax, "b", x=-0.16)

    fig.savefig(FIG_DIR / "fig3_ablation_seeds.png")
    fig.savefig(FIG_DIR / "fig3_ablation_seeds.pdf")
    plt.close(fig)

# =====================================================================
# Fig. 4: Two-Phase Endpoint MAE, CRPS & 5-95% Transition MAE (k=3)
# =====================================================================
def plot_fig4():
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    plt.subplots_adjust(wspace=0.34)
    k3 = main_df[main_df["condition"] == "3"].copy()
    x = np.arange(len(METHOD_ORDER))
    w = 0.36

    # Panel a: BGS Endpoint MAE & CRPS
    ax = axes[0]
    bgs = k3[k3["dataset"] == "BGS"]
    mae_v = [bgs[bgs["method"] == m]["oil_mae"].iloc[0] * 1e3 for m in METHOD_ORDER]
    crps_v = [bgs[bgs["method"] == m]["oil_crps"].iloc[0] * 1e3 for m in METHOD_ORDER]
    ax.bar(x - w/2, mae_v, width=w, color="#4C78A8", edgecolor="#000000", linewidth=0.6, label="Endpoint MAE")
    ax.bar(x + w/2, crps_v, width=w, color="#F58518", edgecolor="#000000", linewidth=0.6, label="Endpoint CRPS")
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m] for m in METHOD_ORDER], rotation=35, ha="right")
    ax.set_ylabel("BGS error ($\\times 10^{-3}$ saturation)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.5)
    add_panel_label(ax, "a", x=-0.16)

    # Panel b: Ruhr 8 um Endpoint MAE & CRPS
    ax = axes[1]
    r8 = k3[k3["dataset"] == "Ruhr8"]
    mae_v = [r8[r8["method"] == m]["oil_mae"].iloc[0] * 1e2 for m in METHOD_ORDER]
    crps_v = [r8[r8["method"] == m]["oil_crps"].iloc[0] * 1e2 for m in METHOD_ORDER]
    ax.bar(x - w/2, mae_v, width=w, color="#4C78A8", edgecolor="#000000", linewidth=0.6, label="Endpoint MAE")
    ax.bar(x + w/2, crps_v, width=w, color="#F58518", edgecolor="#000000", linewidth=0.6, label="Endpoint CRPS")
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m] for m in METHOD_ORDER], rotation=35, ha="right")
    ax.set_ylabel("Ruhr 8 $\\mu$m error ($\\times 10^{-2}$ saturation)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.5)
    add_panel_label(ax, "b", x=-0.16)

    # Panel c: Full-grid Curve MAE vs 5-95% Transition MAE on Ruhr 8 um (k=3)
    ax = axes[2]
    tr8 = trans_df[(trans_df["core"] == "Ruhr8") & (trans_df["condition"] == "3")]
    full_v = [tr8[tr8["method"] == m]["curve_mae"].iloc[0] * 1e2 for m in METHOD_ORDER]
    tran_v = [tr8[tr8["method"] == m]["transition_mae"].iloc[0] * 1e2 for m in METHOD_ORDER]
    ax.bar(x - w/2, full_v, width=w, color="#72B7B2", edgecolor="#000000", linewidth=0.6, label="Full Pc-Sw MAE")
    ax.bar(x + w/2, tran_v, width=w, color="#1F3B73", edgecolor="#000000", linewidth=0.6, label="5–95% transition MAE")
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m] for m in METHOD_ORDER], rotation=35, ha="right")
    ax.set_ylabel("Ruhr 8 $\\mu$m curve MAE ($\\times 10^{-2}$)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.5)
    add_panel_label(ax, "c", x=-0.16)

    fig.savefig(FIG_DIR / "fig4_twophase_uncertainty.png")
    fig.savefig(FIG_DIR / "fig4_twophase_uncertainty.pdf")
    plt.close(fig)

# =====================================================================
# Fig. 5: Geometry-Flow Decoupling & Computational Cost Ledger
# =====================================================================
def plot_fig5():
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    plt.subplots_adjust(wspace=0.30)
    k3 = main_df[main_df["condition"] == "3"].copy()

    # Panel a: Solid Macro-F1 vs Endpoint Oil MAE (Ruhr 4 um & Ruhr 8 um)
    ax = axes[0]
    for ds, mk, col, lbl in [("Ruhr4", "s", "#E45756", "Ruhr 4 μm"), ("Ruhr8", "D", "#1F3B73", "Ruhr 8 μm")]:
        sub = k3[k3["dataset"] == ds]
        ax.scatter(sub["macro_f1"], sub["oil_mae"], marker=mk, color=col, s=55,
                   edgecolor="#000000", linewidth=0.6, label=lbl, zorder=3)
        for _, r in sub.iterrows():
            if r["method"] in ["majority", "nearest", "mt11"]:
                if r["method"] == "nearest":
                    dx, dy = (-0.014, 0.008) if ds == "Ruhr4" else (-0.012, -0.012)
                elif r["method"] == "mt11":
                    dx, dy = (0.004, -0.005)
                else:
                    dx, dy = (0.004, 0.003)
                ax.text(r["macro_f1"] + dx, r["oil_mae"] + dy, METHOD_LABELS[r["method"]],
                        fontsize=8, color="#000000")
    ax.set_xlabel("Unobserved solid Macro-F1")
    ax.set_ylabel("Endpoint oil saturation MAE")
    ax.set_xlim(0.12, 0.27)
    ax.set_ylim(0.0, 0.14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4, color="#888888")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.5)
    add_panel_label(ax, "a", x=-0.14)

    # Panel b: Dense CPU time (log) vs Peak Memory (MiB) on BGS & Ruhr8
    ax = axes[1]
    for ds, mk, col, lbl in [("BGS", "o", "#4C78A8", "BGS (256³)"),
                              ("Ruhr4", "s", "#E45756", "Ruhr 4 μm (384³)"),
                              ("Ruhr8", "D", "#54A24B", "Ruhr 8 μm (192³)")]:
        sub = k3[k3["dataset"] == ds]
        ax.scatter(sub["k3_dense_cpu_seconds"], sub["k3_process_peak_MiB"], marker=mk, color=col,
                   s=55, edgecolor="#000000", linewidth=0.6, label=lbl, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Dense voxel reconstruction CPU time (s, log scale)")
    ax.set_ylabel("Process peak memory (MiB)")
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.4, color="#888888")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.5)
    add_panel_label(ax, "b", x=-0.14)

    fig.savefig(FIG_DIR / "fig5_decoupling_cost.png")
    fig.savefig(FIG_DIR / "fig5_decoupling_cost.pdf")
    plt.close(fig)

if __name__ == "__main__":
    plot_fig2()
    plot_fig3()
    plot_fig4()
    plot_fig5()
    print("Generated Fig. 2 - Fig. 5 in", FIG_DIR)
