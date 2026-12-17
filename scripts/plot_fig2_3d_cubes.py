#!/usr/bin/env python3
"""Render publication-grade Fig. 2 with 3D Cutaway-Corner Multi-Mineral Digital Rock Cubes."""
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

FIG_DIR = ROOT / "_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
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

RUHR_RGB = {
    1: (0.08, 0.09, 0.12),
    2: (0.18, 0.22, 0.28),
    3: (0.87, 0.85, 0.79),
    4: (0.11, 0.58, 0.55),
    5: (0.91, 0.63, 0.18),
    6: (0.27, 0.48, 0.78),
    7: (0.82, 0.22, 0.22),
    8: (0.56, 0.37, 0.66),
}

BGS_RGB = {
    1: (0.08, 0.09, 0.12),
    2: (0.82, 0.85, 0.88),
    3: (0.86, 0.26, 0.20),
}

def colorize(slice_2d, cmap_dict, shade=1.0):
    h, w = slice_2d.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for k, col in cmap_dict.items():
        mask = (slice_2d == k)
        if np.any(mask):
            rgb[mask] = np.array(col, dtype=np.float32) * shade
    return np.clip(rgb, 0.0, 1.0)

def render_cutaway_cube(ax, vol, cmap_dict, title_text=None, panel_letter=None, cut=0.46):
    """Render an isometric 3D digital rock cube with a front-top corner cutaway revealing the interior."""
    step = max(1, vol.shape[0] // 128)
    v = vol[::step, ::step, ::step]
    nz, ny, nx = v.shape
    cz = int((1.0 - cut) * nz)
    cy_idx = int(cut * ny)
    cx_idx = int(cut * nx)

    c30 = np.cos(np.deg2rad(30))
    s30 = np.sin(np.deg2rad(30))

    S = 380
    canvas = np.ones((S, S, 3), dtype=np.float32)
    cx, cy = S * 0.5, S * 0.50
    scale = S * 0.43

    py, px = np.mgrid[0:S, 0:S]
    X = (px - cx) / scale
    Y = (cy - py) / scale

    # Outer faces (drawn first)
    top_rgb = colorize(v[-1, :, :], cmap_dict, shade=1.04)
    left_rgb = colorize(v[:, -1, :], cmap_dict, shade=0.90)
    right_rgb = colorize(v[:, :, -1], cmap_dict, shade=0.76)

    a_top = (Y / s30 - X / c30) * 0.5
    b_top = (Y / s30 + X / c30) * 0.5
    m_top = (a_top >= 0) & (a_top < 1) & (b_top >= 0) & (b_top < 1)
    iy = np.clip((a_top[m_top] * ny).astype(int), 0, ny - 1)
    ix = np.clip((b_top[m_top] * nx).astype(int), 0, nx - 1)
    canvas[m_top] = top_rgb[iy, ix]

    a_left = -X / c30
    d_left = a_left * s30 - Y
    m_left = (a_left >= 0) & (a_left < 1) & (d_left >= 0) & (d_left < 1)
    iz = np.clip(((1.0 - d_left[m_left]) * nz).astype(int), 0, nz - 1)
    ix = np.clip((a_left[m_left] * nx).astype(int), 0, nx - 1)
    canvas[m_left] = left_rgb[iz, ix]

    b_right = X / c30
    d_right = b_right * s30 - Y
    m_right = (b_right >= 0) & (b_right < 1) & (d_right >= 0) & (d_right < 1)
    iz = np.clip(((1.0 - d_right[m_right]) * nz).astype(int), 0, nz - 1)
    iy = np.clip((b_right[m_right] * ny).astype(int), 0, ny - 1)
    canvas[m_right] = right_rgb[iz, iy]

    # Cutaway interior faces (front-top corner a in [0, cut], b in [0, cut], d in [0, cut])
    # 1. Cutaway floor (horizontal at d = cut, i.e., z = cz)
    # Shifted down by cut in Y: Y_floor = Y + cut
    in_floor_rgb = colorize(v[cz, :, :], cmap_dict, shade=0.98)
    a_fl = ((Y + cut) / s30 - X / c30) * 0.5
    b_fl = ((Y + cut) / s30 + X / c30) * 0.5
    m_fl = (a_fl >= 0) & (a_fl < cut) & (b_fl >= 0) & (b_fl < cut)
    iy = np.clip((a_fl[m_fl] * ny).astype(int), 0, ny - 1)
    ix = np.clip((b_fl[m_fl] * nx).astype(int), 0, nx - 1)
    canvas[m_fl] = in_floor_rgb[iy, ix]

    # 2. Cutaway inner-left wall (at a = cut, b in [0, cut], d in [0, cut])
    # Origin shifted by cut*eL = (-cut*c30, cut*s30)
    in_lw_rgb = colorize(v[:, cy_idx, :], cmap_dict, shade=0.84)
    X_lw = X + cut * c30
    Y_lw = Y - cut * s30
    b_lw = X_lw / c30
    d_lw = b_lw * s30 - Y_lw
    m_lw = (b_lw >= 0) & (b_lw < cut) & (d_lw >= 0) & (d_lw < cut)
    iz = np.clip(((1.0 - d_lw[m_lw]) * nz).astype(int), 0, nz - 1)
    ix = np.clip((b_lw[m_lw] * nx).astype(int), 0, nx - 1)
    canvas[m_lw] = in_lw_rgb[iz, ix]

    # 3. Cutaway inner-right wall (at b = cut, a in [0, cut], d in [0, cut])
    # Origin shifted by cut*eR = (cut*c30, cut*s30)
    in_rw_rgb = colorize(v[:, :, cx_idx], cmap_dict, shade=0.70)
    X_rw = X - cut * c30
    Y_rw = Y - cut * s30
    a_rw = -X_rw / c30
    d_rw = a_rw * s30 - Y_rw
    m_rw = (a_rw >= 0) & (a_rw < cut) & (d_rw >= 0) & (d_rw < cut)
    iz = np.clip(((1.0 - d_rw[m_rw]) * nz).astype(int), 0, nz - 1)
    iy = np.clip((a_rw[m_rw] * ny).astype(int), 0, ny - 1)
    canvas[m_rw] = in_rw_rgb[iz, ix if False else iy]

    ax.imshow(canvas, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    def to_px(a, b, d):
        xv = (-a + b) * c30
        yv = (a + b) * s30 - d
        return cx + xv * scale, cy - yv * scale

    # Outer wireframe (skipping removed corner edges) + crisp cutaway edges
    segs = [
        # Outer back & bottom edges
        ((1, 0, 0), (1, 1, 0)), ((0, 1, 0), (1, 1, 0)),
        ((1, 0, 0), (1, 0, 1)), ((0, 1, 0), (0, 1, 1)),
        ((0, 0, 1), (1, 0, 1)), ((0, 0, 1), (0, 1, 1)),
        # Remaining outer front edges outside cutaway
        ((cut, 0, 0), (1, 0, 0)), ((0, cut, 0), (0, 1, 0)), ((0, 0, cut), (0, 0, 1)),
        # Cutaway rim edges
        ((cut, 0, 0), (cut, cut, 0)), ((0, cut, 0), (cut, cut, 0)),
        ((cut, 0, 0), (cut, 0, cut)), ((0, cut, 0), (0, cut, cut)),
        ((0, 0, cut), (cut, 0, cut)), ((0, 0, cut), (0, cut, cut)),
        # Cutaway interior corner edges
        ((cut, cut, 0), (cut, cut, cut)),
        ((cut, 0, cut), (cut, cut, cut)),
        ((0, cut, cut), (cut, cut, cut)),
    ]
    for p1, p2 in segs:
        x1, y1 = to_px(*p1)
        x2, y2 = to_px(*p2)
        ax.plot([x1, x2], [y1, y2], color="#000000", linewidth=0.85)

    if panel_letter:
        ax.text(0.02, 0.98, panel_letter, transform=ax.transAxes, fontsize=12, fontweight="bold",
                color="#000000", va="top", ha="left")
    if title_text:
        ax.text(0.5, 0.01, title_text, transform=ax.transAxes, fontsize=9.8,
                color="#000000", va="bottom", ha="center")

def get_vol(sample, method):
    if method == "gt":
        return p3_data.native(sample)
    out_p = TMP_DIR / f"{sample}_{method}_k3_d0.npy"
    if not out_p.exists():
        p3_export.export(sample, method, "3", 0, out_p)
    return np.load(out_p)

def plot_fig2():
    fig = plt.figure(figsize=(13.8, 7.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0], wspace=0.18, hspace=0.18)

    ruhr_gt = get_vol("Ruhr8", "gt")
    ruhr_maj = get_vol("Ruhr8", "majority")
    ruhr_near = get_vol("Ruhr8", "nearest")
    ruhr_mt11 = get_vol("Ruhr8", "mt11")

    render_cutaway_cube(fig.add_subplot(gs[0, 0]), ruhr_gt, RUHR_RGB, "Ruhr 8 $\\mu$m: Ground Truth", "a")
    render_cutaway_cube(fig.add_subplot(gs[0, 1]), ruhr_maj, RUHR_RGB, "Majority (interior erased)", "b")
    render_cutaway_cube(fig.add_subplot(gs[0, 2]), ruhr_near, RUHR_RGB, "Nearest (axial streaks)", "c")
    render_cutaway_cube(fig.add_subplot(gs[0, 3]), ruhr_mt11, RUHR_RGB, "MT-11 (3D multi-mineral)", "d")

    bgs_gt = get_vol("AL", "gt")
    render_cutaway_cube(fig.add_subplot(gs[1, 0]), bgs_gt, BGS_RGB, "BGS-AL 5.2 $\\mu$m: Ground Truth", "e")

    z_unobs = 64
    ax_s1 = fig.add_subplot(gs[1, 1])
    ax_s1.imshow(colorize(ruhr_gt[z_unobs, 32:160, 32:160], RUHR_RGB), interpolation="nearest")
    ax_s1.set_xticks([]); ax_s1.set_yticks([])
    for sp in ax_s1.spines.values(): sp.set_linewidth(1.0); sp.set_color("#000000")
    ax_s1.text(-0.08, 1.04, "f", transform=ax_s1.transAxes, fontsize=12, fontweight="bold", color="#000000")
    ax_s1.set_xlabel("Unobserved slice ($z=64$): GT", fontsize=9.5)

    ax_s2 = fig.add_subplot(gs[1, 2])
    ax_s2.imshow(colorize(ruhr_mt11[z_unobs, 32:160, 32:160], RUHR_RGB), interpolation="nearest")
    ax_s2.set_xticks([]); ax_s2.set_yticks([])
    for sp in ax_s2.spines.values(): sp.set_linewidth(1.0); sp.set_color("#000000")
    ax_s2.text(-0.08, 1.04, "g", transform=ax_s2.transAxes, fontsize=12, fontweight="bold", color="#000000")
    ax_s2.set_xlabel("Unobserved slice ($z=64$): MT-11", fontsize=9.5)

    # Panel h: BGS-AL Majority 3D cutaway cube (showing 100% calcite erasure despite 96.2% bulk accuracy)
    bgs_maj = get_vol("AL", "majority")
    render_cutaway_cube(fig.add_subplot(gs[1, 3]), bgs_maj, BGS_RGB, "BGS-AL Majority (96.2% acc., 0% calcite)", "h")

    legend_handles = [
        Patch(facecolor=RUHR_RGB[1], edgecolor="#000000", label="Pore"),
        Patch(facecolor=RUHR_RGB[3], edgecolor="#000000", label="Quartz / Dolomite"),
        Patch(facecolor=RUHR_RGB[4], edgecolor="#000000", label="Sericite (oil-wet)"),
        Patch(facecolor=RUHR_RGB[5], edgecolor="#000000", label="Albite"),
        Patch(facecolor=RUHR_RGB[6], edgecolor="#000000", label="Orthoclase"),
        Patch(facecolor=RUHR_RGB[7], edgecolor="#000000", label="Pyrite / Calcite"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.02),
               ncol=6, fontsize=9, frameon=True, edgecolor="#000000")

    fig.savefig(FIG_DIR / "fig2_3d_digital_rock_cubes.png")
    fig.savefig(FIG_DIR / "fig2_3d_digital_rock_cubes.pdf")
    plt.close(fig)
    print("Saved cutaway Fig. 2")

if __name__ == "__main__":
    plot_fig2()
