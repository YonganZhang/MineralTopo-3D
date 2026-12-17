#!/usr/bin/env python3
"""Render publication-grade Fig. 3: 0/1/3/5 slice 3D cutaway cube evolution + Macro-F1 curve + 3-seed stability."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

ROOT = Path("/mnt/data/yongan-admin-2/projects/林老师-多矿物数字岩心重构-X01")
sys.path.insert(0, str(ROOT / "scripts"))
import p3_data
import p3_export
from plot_fig2_3d_cubes import RUHR_RGB, render_cutaway_cube

FIG_DIR = ROOT / "_figures"
TMP_DIR = ROOT / ".work/fig_cubes"
TMP_DIR.mkdir(parents=True, exist_ok=True)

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
    "axes.labelcolor": "#000000",
    "text.color": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

def get_mt11_vol(sample, cond):
    out_p = TMP_DIR / f"{sample}_mt11_k{cond}_d0.npy"
    if not out_p.exists():
        p3_export.export(sample, "mt11", str(cond), 0, out_p)
    return np.load(out_p)

def plot_fig3():
    fig = plt.figure(figsize=(13.6, 8.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.05], wspace=0.22, hspace=0.28)

    # Top row: Unobserved slice z=64 error-highlight maps for k=0, 1, 3, 5 (Red = misclassified solid, Dark = pore, Light = correct solid, Teal = correct sericite)
    gt_vol = p3_data.native("Ruhr8")
    z_unobs = 64
    gt_s = gt_vol[z_unobs, 32:160, 32:160]
    for idx, (k, letter) in enumerate([("0", "a"), ("1", "b"), ("3", "c"), ("5", "d")]):
        pred_s = get_mt11_vol("Ruhr8", k)[z_unobs, 32:160, 32:160]
        h_s, w_s = gt_s.shape
        rgb = np.zeros((h_s, w_s, 3), dtype=np.float32)
        is_pore = (gt_s <= 2)
        correct = (pred_s == gt_s) & (~is_pore)
        correct_ser = correct & (gt_s == 4)
        wrong = (~correct) & (~is_pore)
        rgb[is_pore] = (0.10, 0.11, 0.14)
        rgb[correct & (~correct_ser)] = (0.86, 0.85, 0.80)
        rgb[correct_ser] = (0.11, 0.58, 0.55)
        rgb[wrong] = (0.86, 0.24, 0.22)
        err_pct = wrong.sum() / (~is_pore).sum() * 100.0
        ax_top = fig.add_subplot(gs[0, idx])
        ax_top.imshow(rgb, interpolation="nearest")
        ax_top.set_xticks([]); ax_top.set_yticks([])
        for sp in ax_top.spines.values(): sp.set_linewidth(1.0); sp.set_color("#000000")
        ax_top.text(-0.08, 1.04, letter, transform=ax_top.transAxes, fontsize=12, fontweight="bold", color="#000000")
        ax_top.set_xlabel(f"$k={k}$ slices (error: {err_pct:.1f}%)", fontsize=9.5)

    main_df = pd.read_csv(ROOT / "_reports/p3/main.csv")
    seed_df = pd.read_csv(ROOT / "_reports/p3_v02/seed_stability.csv")

    # Bottom-left (cols 0-1): Delta Macro-F1 gain relative to k=0 slices (eliminates 2-class vs 6-class gap)
    ax_e = fig.add_subplot(gs[1, 0:2])
    slices = ["0", "1", "3", "5"]
    x = np.array([0, 1, 3, 5])
    mt11 = main_df[(main_df["method"] == "mt11") & (main_df["condition"].isin(slices))]
    for ds, mk, col, lbl in [("BGS", "o", "#1F3B73", "BGS (2-class, base 0.532)"),
                              ("Ruhr4", "s", "#E45756", "Ruhr 4 $\\mu$m (6-class, base 0.160)"),
                              ("Ruhr8", "D", "#54A24B", "Ruhr 8 $\\mu$m (6-class, base 0.162)")]:
        vals = np.array([mt11[(mt11["dataset"] == ds) & (mt11["condition"] == s)]["macro_f1"].iloc[0] for s in slices])
        delta = (vals - vals[0]) * 100.0
        ax_e.plot(x, delta, marker=mk, color=col, linewidth=1.8, markersize=6.5, label=lbl)
    ax_e.set_xticks(x)
    ax_e.set_xlabel("Number of equidistant 2D mineral thin sections")
    ax_e.set_ylabel("Macro-F1 gain over $k=0$ ($\\Delta$Macro-F1, %)")
    ax_e.set_ylim(-0.5, 8.2)
    ax_e.grid(True, linestyle="--", linewidth=0.5, alpha=0.4, color="#888888")
    ax_e.spines["top"].set_visible(False); ax_e.spines["right"].set_visible(False)
    ax_e.legend(loc="upper left", fontsize=8.5, frameon=True, edgecolor="#000000")
    ax_e.text(-0.12, 1.04, "e", transform=ax_e.transAxes, fontsize=12, fontweight="bold", color="#000000")

    # Bottom-right (cols 2-3): 3-seed paired ablation forest plot (MT-11 minus MT-00)
    ax_f = fig.add_subplot(gs[1, 2:4])
    sub = seed_df[(seed_df["metric"] == "oil_mae") & (seed_df["contrast"] == "mt11-mt00")].copy()
    core_order = ["AH", "AL", "BH", "BL", "Ruhr8", "Ruhr4"]
    core_labels = ["BGS-AH", "BGS-AL", "BGS-BH", "BGS-BL", "Ruhr 8 $\\mu$m", "Ruhr 4 $\\mu$m"]
    y = np.arange(len(core_order))
    seed_markers = {0: "o", 1: "s", 2: "D"}
    seed_colors = {0: "#1F3B73", 1: "#F58518", 2: "#54A24B"}
    seed_names = {0: "Seed 1181", 1: "Seed 1182", 2: "Seed 1183"}

    ax_f.axvline(0.0, color="#000000", linestyle="--", linewidth=1.0)
    for sg in [0, 1, 2]:
        xs = [sub[(sub["core"] == c) & (sub["seed_group"] == sg)]["difference"].iloc[0] for c in core_order]
        ax_f.scatter(xs, y + (sg - 1) * 0.16, marker=seed_markers[sg], color=seed_colors[sg],
                     s=46, edgecolor="#000000", linewidth=0.5, label=seed_names[sg], zorder=3)
    ax_f.set_yticks(y); ax_f.set_yticklabels(core_labels)
    ax_f.invert_yaxis()
    ax_f.set_xlabel("Endpoint oil MAE difference (MT-11 minus MT-00)")
    ax_f.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.4, color="#888888")
    ax_f.spines["top"].set_visible(False); ax_f.spines["right"].set_visible(False)
    ax_f.legend(loc="upper right", fontsize=8.8)
    ax_f.text(-0.14, 1.04, "f", transform=ax_f.transAxes, fontsize=12, fontweight="bold", color="#000000")

    fig.savefig(FIG_DIR / "fig3_slice_cubes_ablation.png")
    fig.savefig(FIG_DIR / "fig3_slice_cubes_ablation.pdf")
    plt.close(fig)
    print("Saved Fig. 3 cutaway cubes + ablation")

if __name__ == "__main__":
    plot_fig3()
