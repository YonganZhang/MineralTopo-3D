#!/usr/bin/env python3
"""Render publication-grade Fig. 4: Real Pc-Sw imbibition curves with 90% uncertainty bands + zoomed transition."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path("/mnt/data/yongan-admin-2/projects/林老师-多矿物数字岩心重构-X01")
FIG_DIR = ROOT / "_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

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

draws_df = pd.read_csv(ROOT / "_reports/p3/flow_draws.csv")
imb_df = pd.read_csv(ROOT / "_reports/p2/imbibition.csv")
# Common pressure grid: -500 to +500 kPa in 1 kPa steps (1001 points)
pc_kpa = np.linspace(-500.0, 500.0, 1001)

def load_curves(core, method, cond="3"):
    sub = draws_df[(draws_df["core"] == core) & (draws_df["method"] == method) & (draws_df["condition"].astype(str) == cond)]
    sub = sub.sort_values("draw").head(30)
    npz = np.load(ROOT / f"_reports/p3/{core}/responses.npz", allow_pickle=True)
    keys = list(npz["keys"])
    key_to_idx = {k: i for i, k in enumerate(keys)}
    res = npz["responses"]
    curves = []
    for ak in sub["angle_key"]:
        idx = key_to_idx[ak]
        curves.append(res[idx, 1:1002])
    return np.array(curves, dtype=float)

def plot_panel(ax, core, title_str, panel_letter, zoom_pc=(-25, 40), inset_xlim=None, inset_ylim=None):
    ref_sw = imb_df[f"{core}_cos"].values
    maj_c = load_curves(core, "majority")[0]
    near_c = load_curves(core, "nearest")[0]
    wgan_c = load_curves(core, "wgan")
    mt11_c = load_curves(core, "mt11")

    m = (pc_kpa >= zoom_pc[0]) & (pc_kpa <= zoom_pc[1])
    p = pc_kpa[m]

    w_lo, w_med, w_hi = np.percentile(wgan_c[:, m], [5, 50, 95], axis=0)
    m_lo, m_med, m_hi = np.percentile(mt11_c[:, m], [5, 50, 95], axis=0)

    ax.fill_betweenx(p, w_lo, w_hi, color="#E45756", alpha=0.22, label="Cond. WGAN 90% band")
    ax.fill_betweenx(p, m_lo, m_hi, color="#1F3B73", alpha=0.30, label="MT-11 90% band")

    ax.plot(maj_c[m], p, linestyle=":", color="#7F7F7F", linewidth=1.5, label="Majority")
    ax.plot(near_c[m], p, linestyle="-.", color="#F58518", linewidth=1.4, label="Nearest")
    ax.plot(m_med, p, linestyle="-", color="#1F3B73", linewidth=1.6, label="MT-11 median")
    ax.plot(ref_sw[m], p, linestyle="--", color="#000000", linewidth=1.8, label="Ground Truth ref.")

    ax.axhline(0, color="#888888", linestyle=":", linewidth=0.7)
    ax.set_xlabel("Water saturation $S_w$")
    ax.set_ylabel("Capillary pressure $P_c$ (kPa)")
    ax.set_ylim(zoom_pc[0], zoom_pc[1])
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35, color="#888888")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.text(-0.14, 1.04, panel_letter, transform=ax.transAxes, fontsize=12, fontweight="bold", color="#000000")
    ax.text(0.5, 1.03, title_str, transform=ax.transAxes, fontsize=10, color="#000000", ha="center")

    # Add true zoomed-in inset box to clearly separate overlapping curves & 90% bands
    if inset_xlim and inset_ylim:
        axins = ax.inset_axes([0.36, 0.44, 0.60, 0.50])
        axins.fill_betweenx(p, w_lo, w_hi, color="#E45756", alpha=0.24)
        axins.fill_betweenx(p, m_lo, m_hi, color="#1F3B73", alpha=0.32)
        axins.plot(maj_c[m], p, linestyle=":", color="#7F7F7F", linewidth=1.4)
        axins.plot(near_c[m], p, linestyle="-.", color="#F58518", linewidth=1.3)
        axins.plot(m_med, p, linestyle="-", color="#1F3B73", linewidth=1.5)
        axins.plot(ref_sw[m], p, linestyle="--", color="#000000", linewidth=1.6)
        axins.axhline(0, color="#888888", linestyle=":", linewidth=0.6)
        axins.set_xlim(*inset_xlim)
        axins.set_ylim(*inset_ylim)
        axins.tick_params(labelsize=7.5)
        for sp in axins.spines.values():
            sp.set_color("#000000"); sp.set_linewidth(0.8)
        ax.indicate_inset_zoom(axins, edgecolor="#000000", linewidth=0.75)

def plot_fig4():
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.8))
    plt.subplots_adjust(wspace=0.30)

    plot_panel(axes[0], "Ruhr8", "Ruhr 8 $\\mu$m ($k=3$ slices)", "a",
               zoom_pc=(-15, 25), inset_xlim=(0.37, 0.47), inset_ylim=(-4, 2.5))
    plot_panel(axes[1], "Ruhr4", "Ruhr 4 $\\mu$m ($k=3$ slices)", "b",
               zoom_pc=(-15, 35), inset_xlim=(0.41, 0.56), inset_ylim=(-4, 3.0))
    plot_panel(axes[2], "AL", "BGS-AL 5.2 $\\mu$m ($k=3$ slices)", "c",
               zoom_pc=(-10, 20), inset_xlim=(0.585, 0.608), inset_ylim=(-3, 2.5))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06),
               ncol=6, fontsize=8.8, frameon=True, edgecolor="#000000")

    fig.savefig(FIG_DIR / "fig4_pc_sw_uncertainty_bands.png")
    fig.savefig(FIG_DIR / "fig4_pc_sw_uncertainty_bands.pdf")
    plt.close(fig)
    print("Saved real Pc-Sw uncertainty bands Fig. 4")

if __name__ == "__main__":
    plot_fig4()
