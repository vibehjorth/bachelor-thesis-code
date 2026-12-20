"""
plot_violation_decay_vs_cutoff_combined_pub.py

Combined, publication-formatted version of plot_violation_decay_vs_cutoff_pub.py:
same restricted_worst_violation logic, same sweep over every snapshot as a
candidate cutoff, for all three beta runs -- but drawn as three vertically
stacked panels in one figure with consistent styling and a single shared
legend (placed inside the first panel), instead of three separate PNGs.

Each panel keeps its own raw-time x-axis (run durations differ), so time
values stay directly comparable to the raw timestamps reported elsewhere
in the thesis (e.g. the Delta_max/z table).

Usage:
    python3 scripts/plot_violation_decay_vs_cutoff_combined_pub.py
"""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TITLE_FS = 17
PANEL_TITLE_FS = 14
LABEL_FS = 15
TICK_FS = 12
LEGEND_FS = 11

N_TOTAL = 1_000_000
RUNS = [
    {"beta": "0.01", "npz": "results/mixing_collapse_P5_beta0.01_N1000000_v4_sh_inst_sqrt.npz", "violent_end": 0.0951},
    {"beta": "0.1",  "npz": "results/mixing_collapse_P5_beta0.1_N1000000_v4_sh_inst_sqrt.npz",  "violent_end": 0.1020},
    {"beta": "0.8",  "npz": "results/mixing_collapse_P5_beta0.8_N1000000_v4_sh_inst_sqrt.npz",  "violent_end": 0.2031},
]


def restricted_worst_violation(M_grid, V_grid, N_used, i_lo, i_hi):
    sub = M_grid[i_lo:i_hi + 1]
    sub_N = N_used[i_lo:i_hi + 1]
    if sub.shape[0] < 2:
        return None
    running_min = np.fmin.accumulate(sub, axis=0)
    rise = sub[1:] - running_min[:-1]
    if np.all(np.isnan(rise)):
        return None
    i, k = np.unravel_index(np.nanargmax(rise), rise.shape)
    t2_local = i + 1
    t1_local = int(np.nanargmin(sub[:t2_local, k]))
    M1, M2 = sub[t1_local, k], sub[t2_local, k]
    N1, N2 = sub_N[t1_local], sub_N[t2_local]
    with np.errstate(invalid="ignore"):
        SE1 = math.sqrt(max(M1 * (1 - M1), 0) / N1)
        SE2 = math.sqrt(max(M2 * (1 - M2), 0) / N2)
    SE = math.sqrt(SE1**2 + SE2**2)
    rise_val = M2 - M1
    z = rise_val / SE if SE > 0 else np.inf
    return rise_val, z


def compute_curve(npz_path):
    d = np.load(npz_path)
    V_grid = d["V_grid"]; M_grid = d["M_grid"]; times = d["times"]
    M_used = d["M_used"]; M_tot = d["M_tot"]
    N_used = N_TOTAL * (M_used / M_tot)
    n_snap = M_grid.shape[0]

    cutoff_t, rise_arr, z_arr = [], [], []
    for i_lo in range(0, n_snap - 2):
        res = restricted_worst_violation(M_grid, V_grid, N_used, i_lo, n_snap - 1)
        if res is None:
            continue
        cutoff_t.append(times[i_lo])
        rise_arr.append(res[0])
        z_arr.append(res[1])
    return np.array(cutoff_t), np.array(rise_arr), np.array(z_arr)


def main():
    fig, axes = plt.subplots(3, 1, figsize=(9, 14), constrained_layout=True)

    for idx, (ax1, run) in enumerate(zip(axes, RUNS)):
        cutoff_t, rise_arr, z_arr = compute_curve(run["npz"])

        ax1.axvspan(cutoff_t[0], run["violent_end"], color="orange", alpha=0.15,
                    label="violent phase")
        ax1.plot(cutoff_t, rise_arr, color="black", lw=1.8,
                  label=r"$\Delta_{\max}$")
        ax1.set_xlabel(r"Cutoff time $t_{\rm cut}$ (code units)", fontsize=LABEL_FS)
        ax1.set_ylabel(r"$\Delta_{\max}$ after given cutoff", color="black", fontsize=LABEL_FS)
        ax1.tick_params(axis="y", labelcolor="black", labelsize=TICK_FS)
        ax1.tick_params(axis="x", labelsize=TICK_FS)
        ax1.set_title(r"$\beta$ = " + run["beta"], fontsize=PANEL_TITLE_FS)

        ax2 = ax1.twinx()
        ax2.plot(cutoff_t, z_arr, color="crimson", lw=1.5, ls="--", label="z-score")
        ax2.set_ylabel("z-score", color="crimson", fontsize=LABEL_FS)
        ax2.set_yscale("log")
        ax2.tick_params(axis="y", labelcolor="crimson", labelsize=TICK_FS)
        ax2.axhline(5, color="crimson", lw=0.8, ls=":", alpha=0.5,
                    label="z = 5 (significance threshold)")

        if idx == 0:
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=LEGEND_FS)

    fig.suptitle("Largest violation after a given cutoff time", fontsize=TITLE_FS, fontweight="bold")

    out = "results/violation_decay_vs_cutoff_combined_pub.png"
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
