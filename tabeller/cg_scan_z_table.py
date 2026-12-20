"""
cg_scan_z_table.py

For each C_g in the sh_inst C_g-sensitivity scan (8 x_c points + the two
literal citations C_g=1, C_g=10), reports the largest violation (rise)
and its shot-noise z-score, both over all snapshots and restricted to
snapshots with t >= the t/t_cr=1 cutoff for that beta -- reusing
restricted_worst_violation() from plot_violation_by_phase.py unchanged,
and the C_g = x_c^(-1.5) conversion from plot_sh_C_sensitivity.py unchanged.

Usage:
    python3 scripts/cg_scan_z_table.py
"""
import os
import re
import glob
import math
import numpy as np

N_TOTAL = 1_000_000
VARIANT = "inst"
BETAS = {
    "0.01": 0.0951,
    "0.1":  0.1020,
    "0.8":  0.2031,
}


def restricted_worst_violation(M_grid, V_grid, times, N_used, i_lo, i_hi):
    sub = M_grid[i_lo:i_hi + 1]
    sub_times = times[i_lo:i_hi + 1]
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
    M1 = sub[t1_local, k]
    M2 = sub[t2_local, k]
    N1 = sub_N[t1_local]
    N2 = sub_N[t2_local]
    with np.errstate(invalid="ignore"):
        SE1 = math.sqrt(max(M1 * (1 - M1), 0) / N1)
        SE2 = math.sqrt(max(M2 * (1 - M2), 0) / N2)
    SE = math.sqrt(SE1**2 + SE2**2)
    rise_val = M2 - M1
    z = rise_val / SE if SE > 0 else np.inf
    return {"t1": sub_times[t1_local], "t2": sub_times[t2_local], "V": V_grid[k],
            "rise": rise_val, "z": z}


def get_result(path):
    d = np.load(path, allow_pickle=True)
    V_grid, M_grid, times = d["V_grid"], d["M_grid"], d["times"]
    M_used, M_tot = d["M_used"], d["M_tot"]
    N_used = N_TOTAL * (M_used / M_tot)
    n_snap = M_grid.shape[0]
    return V_grid, M_grid, times, N_used, n_snap


for beta, cutoff in BETAS.items():
    tag = f"collapse_P5_beta{beta}_N1000000_v4"
    phi0_key = f"phi0_{VARIANT}"

    print(f"\n=== beta = {beta}  (t/t_cr=1 cutoff: t = {cutoff}) ===")
    print(f"{'C_g':>10} {'rise(all)':>12} {'z(all)':>10} {'rise(t>t_cr)':>14} {'z(t>t_cr)':>12}")

    rows = []

    # 8-point x_c scan -> C_g
    pattern = f"results/mixing_{tag}_sh_{VARIANT}_xc*.npz"
    for path in sorted(glob.glob(pattern)):
        m = re.search(r"_xc([0-9.]+)\.npz$", path)
        if not m:
            continue
        frac = float(m.group(1))
        C_g = frac ** (-1.5)
        rows.append((C_g, path))

    rows.sort(key=lambda r: r[0])

    for C_g, path in rows:
        V_grid, M_grid, times, N_used, n_snap = get_result(path)

        res_all = restricted_worst_violation(M_grid, V_grid, times, N_used, 0, n_snap - 1)
        i_lo = int(np.searchsorted(times, cutoff))
        res_cut = None
        if i_lo < n_snap - 1:
            res_cut = restricted_worst_violation(M_grid, V_grid, times, N_used, i_lo, n_snap - 1)

        rise_all = res_all["rise"] if res_all else float("nan")
        z_all = res_all["z"] if res_all else float("nan")
        rise_cut = res_cut["rise"] if res_cut else float("nan")
        z_cut = res_cut["z"] if res_cut else float("nan")

        print(f"{C_g:>10.4g} {rise_all:>12.4e} {z_all:>10.2f} {rise_cut:>14.4e} {z_cut:>12.2f}")

    # the clean g ~ y^(1/2) limit (C_g -> infinity, x_c -> 0): the version
    # actually used in the main analysis
    sqrt_path = f"results/mixing_{tag}_sh_{VARIANT}_sqrt.npz"
    if os.path.exists(sqrt_path):
        V_grid, M_grid, times, N_used, n_snap = get_result(sqrt_path)
        res_all = restricted_worst_violation(M_grid, V_grid, times, N_used, 0, n_snap - 1)
        i_lo = int(np.searchsorted(times, cutoff))
        res_cut = None
        if i_lo < n_snap - 1:
            res_cut = restricted_worst_violation(M_grid, V_grid, times, N_used, i_lo, n_snap - 1)
        rise_all = res_all["rise"] if res_all else float("nan")
        z_all = res_all["z"] if res_all else float("nan")
        rise_cut = res_cut["rise"] if res_cut else float("nan")
        z_cut = res_cut["z"] if res_cut else float("nan")
        print(f"{'inf (sqrt)':>10} {rise_all:>12.4e} {z_all:>10.2f} {rise_cut:>14.4e} {z_cut:>12.2f}")
    else:
        print(f"  NOTE: {sqrt_path} not found, skipping inf row")
