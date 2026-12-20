"""
plot_M_vs_Etot_overlay_all_betas.py

Overlay M(V, t) with E_tot(t) (GADGET's own energy.txt) for all three
betas, checking the correlation both over the full run and restricted
to t > t_cr (i.e. after the violent phase ends) -- the discussion is
about the LATE-time violations (t/t_cr > 1), so V is fixed at the V
where that late-time violation actually occurs (from the main
Delta_max table's t/t_cr > 1 rows), and the correlation split / dashed
marker line sits at each beta's own t_cr, not an arbitrary t = 0.3.

Uses the sh_inst_sqrt.npz files (the g ~ y^(1/2) limit used in the main
analysis), not the retired sh_inst_C1.npz.

E_tot column convention matches check_energy.py: col 0 = time,
col 2 = potential, col 3 = kinetic, E_tot = col2 + col3
(col 1 is internal energy, zero for collisionless dark matter -- NOT E_tot).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 14, "axes.labelsize": 16,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12})

BETAS = ["0.01", "0.1", "0.8"]
# V at which the late-time (t/t_cr > 1) violation occurs, from the main
# Delta_max table (sh_inst_sqrt)
V_LATE = {"0.01": 0.306, "0.1": 0.290, "0.8": 0.217}
# t/t_cr = 1 cutoff (raw code time), same as used throughout the thesis
T_CR = {"0.01": 0.0951, "0.1": 0.1020, "0.8": 0.2031}

for b in BETAS:
    d = np.load(f"results/mixing_collapse_P5_beta{b}_N1000000_v4_sh_inst_sqrt.npz")

    V_target = V_LATE[b]
    k = np.argmin(np.abs(d["V_grid"] - V_target))
    t, M = d["times"], d["M_grid"][:, k]
    V_used = d["V_grid"][k]
    t_cr = T_CR[b]

    e = np.loadtxt(f"results/collapse_P5_beta{b}_N1000000/output/energy.txt")
    t_e, pot, kin = e[:, 0], e[:, 2], e[:, 3]
    E_tot = pot + kin
    E_tot_interp = np.interp(t, t_e, E_tot)

    corr_full = np.corrcoef(M, E_tot_interp)[0, 1]
    mask = t > t_cr
    corr_late = np.corrcoef(M[mask], E_tot_interp[mask])[0, 1] if mask.sum() > 1 else float("nan")

    print(f"\nbeta={b}: V used = {V_used:.4g} (late-time violation V)")
    print(f"  correlation, full range:    {corr_full:.4f}")
    print(f"  correlation, t > t_cr={t_cr}: {corr_late:.4f}")

    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    ax.plot(t, M, "k", linewidth=1.8, label=f"M(V={V_used:.3g})")
    ax2 = ax.twinx()
    ax2.plot(t_e, E_tot, "r", alpha=0.6, linewidth=1.5, label=r"$E_{\mathrm{tot}}$")
    ax.axvline(t_cr, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xlabel("t")
    ax.set_ylabel("M")
    ax2.set_ylabel(r"$E_{\mathrm{tot}}$", color="r")
    ax2.tick_params(axis="y", colors="r")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="best")

    out = f"results/M_vs_Etot_overlay_beta{b}.png"
    fig.savefig(out, dpi=150)
    print(f"  saved: {out}")
