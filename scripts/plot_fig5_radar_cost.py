#!/usr/bin/env python3
"""Render completely redesigned Fig. 5: 5D Parallel Coordinates Trade-off + Stability & Resource Profile."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path("/mnt/data/yongan-admin-2/projects/林老师-多矿物数字岩心重构-X01")
FIG_DIR = ROOT / "_figures"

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

main_df = pd.read_csv(ROOT / "_reports/p3/main.csv")
stab_df = pd.read_csv(ROOT / "_reports/p3/stability.csv")

METHODS = ["majority", "nearest", "mps", "wgan", "mt00", "mt10", "mt11"]
LABELS = {
    "majority": "Majority", "nearest": "Nearest", "mps": "Cond. MPS",
    "wgan": "Cond. WGAN", "mt00": "MT-00", "mt10": "MT-10", "mt11": "MT-11",
}
COLORS = {
    "majority": "#7F7F7F", "nearest": "#F58518", "mps": "#54A24B",
    "wgan": "#E45756", "mt00": "#72B7B2", "mt10": "#B279A2", "mt11": "#1F3B73",
}

def plot_fig5():
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    plt.subplots_adjust(wspace=0.28)

    # Panel a: 5-Dimensional Normalized Parallel Coordinates on Ruhr 8 um (k=3)
    # Higher = better on all 5 axes (0 = worst among methods, 1 = best among methods)
    ax = axes[0]
    r8 = main_df[(main_df["dataset"] == "Ruhr8") & (main_df["condition"] == "3") & (main_df["method"].isin(METHODS))].copy()
    r8 = r8.set_index("method").loc[METHODS]

    dims = [
        ("Wall\naccuracy", -r8["wall_mae"].values),
        ("Solid\nMacro-F1", r8["macro_f1"].values),
        ("Endpoint\naccuracy", -r8["oil_mae"].values),
        ("Prob. CRPS\nquality", -r8["oil_crps"].values),
        ("CPU\nspeed", -np.log10(r8["k3_dense_cpu_seconds"].values)),
    ]
    norm_vals = np.zeros((len(METHODS), len(dims)))
    for j, (_, raw) in enumerate(dims):
        mn, mx = raw.min(), raw.max()
        norm_vals[:, j] = (raw - mn) / (mx - mn + 1e-12)

    xs = np.arange(len(dims))
    for i, m in enumerate(METHODS):
        if m == "mt11":
            lw, alpha, ls, ms, z = 2.8, 1.0, "-", 6.5, 5
        elif m in ["majority", "nearest", "wgan"]:
            lw, alpha, ls, ms, z = 1.9, 0.95, "--" if m == "majority" else "-", 4.8, 4
        else:
            lw, alpha, ls, ms, z = 0.9, 0.30, ":", 3.2, 2
        ax.plot(xs, norm_vals[i], marker="o", markersize=ms,
                color=COLORS[m], linewidth=lw, alpha=alpha, linestyle=ls, label=LABELS[m], zorder=z)

    for x in xs:
        ax.axvline(x, color="#000000", linewidth=0.8, alpha=0.5, zorder=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([d[0] for d in dims], fontsize=9.5)
    ax.set_ylabel("Normalized performance (0 = worst, 1 = best)")
    ax.set_ylim(-0.08, 1.12)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=4, fontsize=8.5, frameon=True, edgecolor="#000000")
    ax.text(-0.12, 1.04, "a", transform=ax.transAxes, fontsize=12, fontweight="bold", color="#000000")

    # Panel b: 30 vs 60 Draws Ensemble Stability (Ruhr 8 um & BGS-AH)
    ax = axes[1]
    sub_r8 = stab_df[(stab_df["core"] == "Ruhr8") & (stab_df["metric"] == "oil_mae") & (stab_df["method"].isin(["mps", "wgan", "mt00", "mt01", "mt10", "mt11"]))]
    m_list = ["mps", "wgan", "mt00", "mt01", "mt10", "mt11"]
    m_lbls = ["Cond. MPS", "Cond. WGAN", "MT-00", "MT-01", "MT-10", "MT-11"]
    y = np.arange(len(m_list))

    e30 = [sub_r8[sub_r8["method"] == m]["n30"].iloc[0] * 100 for m in m_list]
    e60 = [sub_r8[sub_r8["method"] == m]["n60"].iloc[0] * 100 for m in m_list]
    for i in range(len(m_list)):
        ax.plot([e30[i], e60[i]], [y[i], y[i]], color="#000000", linewidth=1.4, zorder=1)
    ax.scatter(e30, y, s=55, marker="o", color="#4C78A8", edgecolor="#000000", linewidth=0.7, label="30 realizations", zorder=3)
    ax.scatter(e60, y, s=55, marker="D", color="#E45756", edgecolor="#000000", linewidth=0.7, label="60 realizations", zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(m_lbls)
    ax.invert_yaxis()
    ax.set_xlabel("Ruhr 8 $\\mu$m endpoint oil MAE ($\\times 10^{-2}$)")
    ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.4, color="#888888")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True, edgecolor="#000000")
    ax.text(-0.16, 1.04, "b", transform=ax.transAxes, fontsize=12, fontweight="bold", color="#000000")

    fig.savefig(FIG_DIR / "fig5_decoupling_cost.png")
    fig.savefig(FIG_DIR / "fig5_decoupling_cost.pdf")
    plt.close(fig)
    print("Saved redesigned Fig. 5")

if __name__ == "__main__":
    plot_fig5()
