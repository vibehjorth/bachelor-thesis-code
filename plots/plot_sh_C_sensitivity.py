"""
plot_sh_C_sensitivity.py

Shows how sensitive the found mixing violation is to the choice of the
SH eq. (3.5) constant C_g, across the 8-point x_c scan that
mixing_analysis_v4.py computed (converted to C_g via C_g = frac^(-1.5),
where frac = x_c in units of |Phi_0|). Instead of marking the literal
C_g = 1 / C_g = 10 citations with stars, this draws a horizontal
dashed reference line at the clean g ~ y^(1/2) limit (x_c -> 0), which
is what the main analysis actually uses -- showing that the main
analysis sits on the plateau.

Produces two PNGs per call: one for the "all snapshots" max violation,
one for the "t > t_cr" restricted max violation.

Usage:
    python3 scripts/plot_sh_C_sensitivity.py <results_dir> <tag> <cutoff> [variant]

    results_dir : e.g. results
    tag         : e.g. collapse_P5_beta0.8_N1000000_v4
    cutoff      : raw-time t/t_cr=1 cutoff for this run (e.g. 0.2031)
    variant     : "fixed" or "inst"  (default: inst)

Expects npz files named
    mixing_<tag>_sh_<variant>_xc<fraction>.npz   (8 of these)
    mixing_<tag>_sh_<variant>_sqrt.npz
in <results_dir>, exactly what mixing_analysis_v4.py produces.
"""
import os
import re
import sys
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABEL_FS = 13
TICK_FS = 11
LEGEND_FS = 10


def restricted_worst_violation(M_grid, N_used, i_lo, i_hi):
    sub = M_grid[i_lo:i_hi + 1]
    if sub.shape[0] < 2:
        return None
    running_min = np.fmin.accumulate(sub, axis=0)
    rise = sub[1:] - running_min[:-1]
    if np.all(np.isnan(rise)):
        return None
    i, k = np.unravel_index(np.nanargmax(rise), rise.shape)
    t2_local = i + 1
    t1_local = int(np.nanargmin(sub[:t2_local, k]))
    return float(sub[t2_local, k] - sub[t1_local, k])


def rise_cutoff(path, cutoff, N_total=1_000_000):
    d = np.load(path, allow_pickle=True)
    M_grid, times = d["M_grid"], d["times"]
    M_used, M_tot = d["M_used"], d["M_tot"]
    N_used = N_total * (M_used / M_tot)
    n_snap = M_grid.shape[0]
    i_lo = int(np.searchsorted(times, cutoff))
    if i_lo >= n_snap - 1:
        return float("nan")
    r = restricted_worst_violation(M_grid, N_used, i_lo, n_snap - 1)
    return r if r is not None else float("nan")


def main(results_dir, tag, cutoff, variant="inst"):
    pattern = os.path.join(results_dir, f"mixing_{tag}_sh_{variant}_xc*.npz")
    Cs, rises_all, rises_cut = [], [], []
    for path in sorted(glob.glob(pattern)):
        m = re.search(r"_xc([0-9.]+)\.npz$", path)
        if not m:
            continue
        frac = float(m.group(1))
        C = frac ** (-1.5)
        d = np.load(path, allow_pickle=True)
        Cs.append(C)
        rises_all.append(float(d["max_rise_all_pairs"]))
        rises_cut.append(rise_cutoff(path, cutoff))

    order = np.argsort(Cs)
    Cs = np.array(Cs)[order]
    rises_all = np.array(rises_all)[order]
    rises_cut = np.array(rises_cut)[order]

    sqrt_path = os.path.join(results_dir, f"mixing_{tag}_sh_{variant}_sqrt.npz")
    sqrt_all = sqrt_cut = None
    if os.path.exists(sqrt_path):
        d = np.load(sqrt_path, allow_pickle=True)
        sqrt_all = float(d["max_rise_all_pairs"])
        sqrt_cut = rise_cutoff(sqrt_path, cutoff)
    else:
        print(f"  NOTE: {sqrt_path} not found, no reference line will be drawn")

    for rises, sqrt_val, label_y, out_suffix in (
        (rises_all, sqrt_all, r"$\Delta_{\max}$ (all snapshots)", "all"),
        (rises_cut, sqrt_cut, r"$\Delta_{\max}$ ($t > t_{cr}$)", "cutoff"),
    ):
        fig, ax = plt.subplots(figsize=(7, 5.5))
        ax.plot(Cs, rises, "-o", color="steelblue", label=r"scan over $C_g$")
        if sqrt_val is not None:
            ax.axhline(sqrt_val, color="crimson", ls="--", lw=1.5,
                       label=r"$g \propto y^{1/2}$ limit (main analysis)")
        ax.set_xscale("log")
        ax.set_xlabel("$C_g$", fontsize=LABEL_FS)
        ax.set_ylabel(label_y, fontsize=LABEL_FS)
        ax.tick_params(labelsize=TICK_FS)
        ax.legend(fontsize=LEGEND_FS)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        out = os.path.join(results_dir, f"{tag}_sh_{variant}_C_sensitivity_{out_suffix}.png")
        fig.savefig(out, dpi=150)
        print(f"Saved {out}")


if __name__ == "__main__":
    results_dir = sys.argv[1]
    tag = sys.argv[2]
    cutoff = float(sys.argv[3])
    variant = sys.argv[4] if len(sys.argv) > 4 else "inst"
    main(results_dir, tag, cutoff, variant)
