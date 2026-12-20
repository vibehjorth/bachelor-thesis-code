"""
make_delta_max_z_table.py

Delta_max and z for all three betas, for sh_inst_C1 and sh_fixed_C1,
over all snapshots and restricted to t > 0.3.

"All snapshots": read directly from the npz's own max_rise_all_pairs /
t1 / t2 / V_at_max_rise (computed by largest_rise_all_pairs()).

"t > 0.3": same NaN-masked running-min / argmax algorithm as
largest_rise_all_pairs(), applied to the time-restricted rows of the
already-saved common-grid M_grid / V_grid -- no rerun needed.

z: N_used(t) = N_total * M_used(t) (M_tot = 1 in these units);
sigma(V,t) = sqrt(M(1-M)/N_used(t)); z = dM / sqrt(sigma1^2 + sigma2^2).
"""
import numpy as np
import csv

N_TOTAL = 1_000_000
BETAS = ["0.01", "0.1", "0.8"]
VARIANTS = ["sh_inst_sqrt", "sh_fixed_sqrt"]

def restricted_max_rise(V, M, t, mask):
    Mg, tg = M[mask], t[mask]
    running_min = np.fmin.accumulate(Mg, axis=0)
    rise = Mg[1:] - running_min[:-1]
    if np.all(np.isnan(rise)):
        return None
    i, k = np.unravel_index(np.nanargmax(rise), rise.shape)
    t2_idx = i + 1
    t1_idx = int(np.nanargmin(Mg[:t2_idx, k]))
    return {"delta_max": rise[i, k], "V": V[k],
            "t1": tg[t1_idx], "t2": tg[t2_idx],
            "M1": Mg[t1_idx, k], "M2": Mg[t2_idx, k]}

def z_score(M1, M2, N1, N2):
    s1 = np.sqrt(M1 * (1 - M1) / N1)
    s2 = np.sqrt(M2 * (1 - M2) / N2)
    return (M2 - M1) / np.sqrt(s1**2 + s2**2)

rows = []
for b in BETAS:
    for variant in VARIANTS:
        d = np.load(f"results/mixing_collapse_P5_beta{b}_N1000000_v4_{variant}.npz")
        V, M, t = d["V_grid"], d["M_grid"], d["times"]
        M_used = d["M_used"]

        # all snapshots
        dmax_all = float(d["max_rise_all_pairs"])
        t1_all, t2_all = float(d["t1"]), float(d["t2"])
        i1 = int(np.argmin(np.abs(t - t1_all)))
        i2 = int(np.argmin(np.abs(t - t2_all)))
        V_all = float(d["V_at_max_rise"])
        k = int(np.argmin(np.abs(V - V_all)))
        z_all = z_score(M[i1, k], M[i2, k], N_TOTAL * M_used[i1], N_TOTAL * M_used[i2])
        rows.append({"beta": b, "variant": variant, "range": "all",
                     "delta_max": dmax_all, "V": V_all, "t1": t1_all, "t2": t2_all, "z": z_all})

        # t/t_cr > 1 (end of violent phase: virial-ratio peak)
        T_CR_CUTOFF = {"0.01": 0.0951, "0.1": 0.1020, "0.8": 0.2031}
        res = restricted_max_rise(V, M, t, t > T_CR_CUTOFF[b])
        if res is None:
            rows.append({"beta": b, "variant": variant, "range": "t/tcr>1",
                         "delta_max": float("nan"), "V": float("nan"),
                         "t1": float("nan"), "t2": float("nan"), "z": float("nan")})
            continue
        i1 = int(np.argmin(np.abs(t - res["t1"])))
        i2 = int(np.argmin(np.abs(t - res["t2"])))
        z_late = z_score(res["M1"], res["M2"], N_TOTAL * M_used[i1], N_TOTAL * M_used[i2])
        rows.append({"beta": b, "variant": variant, "range": "t/tcr>1",
                     "delta_max": res["delta_max"], "V": res["V"],
                     "t1": res["t1"], "t2": res["t2"], "z": z_late})

hdr = f"{'beta':>6} {'variant':>12} {'range':>6} {'Delta_max':>11} {'V':>8} {'t1':>8} {'t2':>8} {'z':>8}"
print(hdr); print("-" * len(hdr))
for r in rows:
    print(f"{r['beta']:>6} {r['variant']:>12} {r['range']:>6} "
          f"{r['delta_max']:>11.4e} {r['V']:>8.4g} {r['t1']:>8.4g} {r['t2']:>8.4g} {r['z']:>8.2f}")

with open("results/delta_max_z_table.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["beta", "variant", "range", "delta_max", "V", "t1", "t2", "z"])
    w.writeheader(); w.writerows(rows)
print("\nsaved: results/delta_max_z_table.csv")
