"""
plot_M_vs_V_times_pub.py

Same as plot_M_vs_V_times.py (raw M(V,t) curves, rainbow colormap by
time), reformatted to match the other "_pub" figures: bigger fonts,
cleaner title with just beta (N/profile already explained in the text),
constrained_layout.

Usage:
    python3 scripts/plot_M_vs_V_times_pub.py <npz_path> [n_times]
"""
import sys
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors

plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 18,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 13,
})


def parse_beta(npz_path):
    m = re.search(r"beta([0-9.]+)", os.path.basename(npz_path))
    if not m:
        raise ValueError(f"could not find 'betaX.XX' in filename: {npz_path}")
    return m.group(1)


def main():
    npz_path = sys.argv[1]
    n_times = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    beta = parse_beta(npz_path)

    d = np.load(npz_path)
    V_grid = d["V_grid"]
    M_grid = d["M_grid"]
    times = d["times"]

    n_snap = M_grid.shape[0]
    idx = np.unique(np.linspace(0, n_snap - 1, n_times).round().astype(int))

    norm = mcolors.Normalize(vmin=times[idx[0]], vmax=times[idx[-1]])
    cmap = cm.rainbow

    fig, ax = plt.subplots(figsize=(8, 6.5), constrained_layout=True)
    for i in idx:
        color = cmap(norm(times[i]))
        ax.plot(V_grid, M_grid[i], color=color, lw=1.8)

    ax.set_xscale("log")
    ax.set_xlabel("V (phase-space volume)")
    ax.set_ylabel(r"$M(V,t)$")
    ax.grid(alpha=0.2)

    fig.suptitle(
        r"$M(V)$ at different times" + "\n" + r"$\beta$" + f" = {beta}",
        fontsize=20, fontweight="bold",
    )

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label(r"$t$", fontsize=18)

    out = npz_path.replace(".npz", "_M_vs_V_times_pub.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
