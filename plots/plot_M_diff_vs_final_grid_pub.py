"""
plot_M_diff_vs_final_grid_pub.py

Combined, single-figure version of plot_M_diff_vs_final_pub.py: same
per-snapshot diff/shot-noise computation and same "biggest violation"
search, reused unchanged, but drawn into one 2x2 grid instead of three
separate PNGs -- beta=0.8 spans the left column (all times on top,
zoomed below), beta=0.1 and beta=0.01 each take one panel on the right.

All four main panels and their colorbars are placed with EXPLICIT
figure-fraction rectangles (fig.add_axes) so every main panel is
exactly the same size/shape. The "violent phase ends" annotation sits
to the RIGHT of each colorbar (into the open margin there), never to
the left (which would bleed into the neighboring main panel).

Usage:
    python3 scripts/plot_M_diff_vs_final_grid_pub.py
"""
import re
import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.patches import Patch

LABEL_FS = 14
TICK_FS = 11
TITLE_FS = 16
CAPTION_FS = 12

N_TOTAL = 1_000_000
N_TIMES = 10

RUNS = [
    {"beta": "0.8",  "npz": "results/mixing_collapse_P5_beta0.8_N1000000_v4_sh_inst_sqrt.npz",
     "violent_end": 0.2031, "ylim": (-0.005, 0.025)},
    {"beta": "0.1",  "npz": "results/mixing_collapse_P5_beta0.1_N1000000_v4_sh_inst_sqrt.npz",
     "violent_end": 0.1020, "ylim": None},
    {"beta": "0.01", "npz": "results/mixing_collapse_P5_beta0.01_N1000000_v4_sh_inst_sqrt.npz",
     "violent_end": 0.0951, "ylim": None},
]

# --- hand-picked figure-fraction layout -----------------------------------
LEFT, RIGHT, TOP, BOTTOM = 0.06, 0.955, 0.95, 0.055
HGAP_BLOCKS = 0.09    # gap between the left block and the right block
GAP_MAIN_CBAR = 0.01  # gap between a main panel and its own colorbar
CBAR_W = 0.022
VGAP = 0.065          # gap between the top row and the bottom row

total_w = RIGHT - LEFT
block_w = (total_w - HGAP_BLOCKS) / 2.0
main_w = block_w - GAP_MAIN_CBAR - CBAR_W

total_h = TOP - BOTTOM
row_h = (total_h - VGAP) / 2.0

x_main_left = LEFT
x_cbar_left = x_main_left + main_w + GAP_MAIN_CBAR
x_main_right = x_cbar_left + CBAR_W + HGAP_BLOCKS
x_cbar_right = x_main_right + main_w + GAP_MAIN_CBAR

y_row0 = BOTTOM + row_h + VGAP   # top row
y_row1 = BOTTOM                  # bottom row


def parse_n_total(npz_path):
    m = re.search(r"_N(\d+)_", os.path.basename(npz_path))
    return int(m.group(1)) if m else None


def plot_panel(ax, npz_path, show_legend=False, ylim=None):
    d = np.load(npz_path)
    V_grid = d["V_grid"]; M_grid = d["M_grid"]; times = d["times"]
    M_used = d["M_used"]; M_tot = d["M_tot"]
    N_total = parse_n_total(npz_path) or N_TOTAL
    N_used = N_total * (M_used / M_tot)

    n_snap = M_grid.shape[0]
    idx = np.unique(np.linspace(0, n_snap - 1, N_TIMES).round().astype(int))
    M_last = M_grid[-1]
    N_last = N_used[-1]
    with np.errstate(invalid="ignore"):
        SE_last = np.sqrt(np.clip(M_last * (1 - M_last), 0, None) / N_last)

    norm_c = mcolors.Normalize(vmin=times[idx[0]], vmax=times[idx[-1]])
    cmap = cm.rainbow

    best = {"z": np.inf}
    ax.axhline(0, color="k", lw=0.8)
    for i in idx:
        color = cmap(norm_c(times[i]))
        diff = M_grid[i] - M_last
        with np.errstate(invalid="ignore"):
            SE_i = np.sqrt(np.clip(M_grid[i] * (1 - M_grid[i]), 0, None) / N_used[i])
            SE_diff = np.sqrt(SE_i**2 + SE_last**2)
        ax.plot(V_grid, diff, color=color, lw=1.5)
        ax.fill_between(V_grid, diff - SE_diff, diff + SE_diff, color=color, alpha=0.15, lw=0)
        with np.errstate(invalid="ignore"):
            z = diff / SE_diff
        if np.all(np.isnan(z)):
            continue
        k = np.nanargmin(z)
        if z[k] < best["z"]:
            best.update(z=z[k], t=times[i], V=V_grid[k], diff=diff[k], SE=SE_diff[k])

    ax.set_xscale("log")
    ax.tick_params(labelsize=TICK_FS)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if show_legend:
        noise_patch = Patch(facecolor="gray", alpha=0.3, label="shaded: shot-noise $1\\sigma$")
        ax.legend(handles=[noise_patch], loc="upper left", fontsize=10)

    if np.isfinite(best["z"]):
        p = 0.5 * math.erfc(-best["z"] / math.sqrt(2))
        print(f"{os.path.basename(npz_path)}: biggest violation t={best['t']:.4f}, V={best['V']:.4g}, "
              f"diff={best['diff']:.4e}, SE={best['SE']:.4e}, z={best['z']:.2f}, p={p:.2e}")

    return norm_c, cmap


def draw_colorbar(fig, cax, norm_c, cmap, violent_end):
    sm = cm.ScalarMappable(norm=norm_c, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("$t$", fontsize=LABEL_FS)
    cbar.ax.tick_params(labelsize=TICK_FS)
    if violent_end is not None:
        cbar.ax.axhline(violent_end, color="k", lw=1.6, ls="--")


def main():
    fig = plt.figure(figsize=(12.5, 11.5))

    ax_08_all = fig.add_axes([x_main_left, y_row0, main_w, row_h])
    cax_08_all = fig.add_axes([x_cbar_left, y_row0, CBAR_W, row_h])
    ax_01 = fig.add_axes([x_main_right, y_row0, main_w, row_h])
    cax_01 = fig.add_axes([x_cbar_right, y_row0, CBAR_W, row_h])

    ax_08_zoom = fig.add_axes([x_main_left, y_row1, main_w, row_h])
    ax_001 = fig.add_axes([x_main_right, y_row1, main_w, row_h])
    cax_001 = fig.add_axes([x_cbar_right, y_row1, CBAR_W, row_h])

    run08, run01, run001 = RUNS

    norm_c, cmap = plot_panel(ax_08_all, run08["npz"], show_legend=True)
    draw_colorbar(fig, cax_08_all, norm_c, cmap, run08["violent_end"])

    plot_panel(ax_08_zoom, run08["npz"], ylim=run08["ylim"])

    norm_c01, cmap01 = plot_panel(ax_01, run01["npz"])
    draw_colorbar(fig, cax_01, norm_c01, cmap01, run01["violent_end"])

    norm_c001, cmap001 = plot_panel(ax_001, run001["npz"])
    draw_colorbar(fig, cax_001, norm_c001, cmap001, run001["violent_end"])

    for ax, beta in ((ax_08_all, run08["beta"]), (ax_01, run01["beta"]), (ax_001, run001["beta"])):
        ax.set_title(r"$\beta$ = " + beta, fontsize=TITLE_FS, fontweight="bold")

    ax_08_zoom.set_title(r"$\beta$ = 0.8 (zoomed in)", fontsize=CAPTION_FS, style="italic")

    for ax in (ax_08_all, ax_08_zoom, ax_01, ax_001):
        ax.set_ylabel(r"$M(V,t) - M(V,t_{\mathrm{final}})$", fontsize=LABEL_FS)

    for ax in (ax_08_zoom, ax_001):
        ax.set_xlabel("V (phase-space volume)", fontsize=LABEL_FS)

    out = "results/M_diff_vs_final_grid_pub.png"
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
