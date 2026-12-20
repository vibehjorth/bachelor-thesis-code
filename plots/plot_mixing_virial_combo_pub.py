"""
plot_mixing_virial_combo_pub.py

Same computation as plot_mixing_virial_combo.py (same virial_quantities,
same running-minimum logic, same reported-violation markers) -- only
difference is larger title/axis/legend fonts and a cleaner, auto-generated
title (parsed beta instead of the raw npz filename).

Usage:
    python3 scripts/plot_mixing_virial_combo_pub.py <npz_path> <folder> [--V value]
"""
import os
import sys
import re
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gadget_io import read_gadget_full

TITLE_FS = 17
LABEL_FS = 15
TICK_FS = 12
LEGEND_FS = 11


def parse_beta(path):
    m = re.search(r"beta([\d.]+)", os.path.basename(os.path.normpath(path)))
    return m.group(1) if m else "?"


def all_snapshots(folder):
    snaps = sorted(glob.glob(os.path.join(folder, "output", "snapshot_*")),
                   key=lambda p: int(p.rsplit("_", 1)[-1]))
    if not snaps:
        snaps = sorted(glob.glob(os.path.join(folder, "snapshot_*")),
                       key=lambda p: int(p.rsplit("_", 1)[-1]))
    if not snaps:
        raise FileNotFoundError(f"No snapshots found in {folder}")
    return snaps


def virial_quantities(snap):
    vel = np.asarray(snap["vel"], dtype=float)
    mass = np.asarray(snap["mass"], dtype=float)
    assert "pot" in snap, "needs the real per-particle potential (snap['pot'])"
    phi = np.asarray(snap["pot"], dtype=float)
    v_com = np.average(vel, axis=0, weights=mass)
    v_rel = vel - v_com
    T = 0.5 * np.sum(mass * np.sum(v_rel**2, axis=1))
    W = 0.5 * np.sum(mass * phi)
    return T, W


def main(npz_path, folder, V=None):
    d = np.load(npz_path, allow_pickle=True)
    V_grid = d["V_grid"]
    M_grid = d["M_grid"]
    times_mix = d["times"]
    t1_index = int(d["t1_index"])
    t2_index = int(d["t2_index"])
    V_at_max = float(d["V_at_max_rise"])

    Vc = V if V is not None else V_at_max
    vidx = np.argmin(np.abs(np.log(V_grid) - np.log(Vc)))
    V_display = V if V is not None else V_at_max
    M_t = M_grid[:, vidx]
    prior_min = np.concatenate(([np.inf], np.minimum.accumulate(M_t[:-1])))

    times_v, vratio = [], []
    for path in all_snapshots(folder):
        snap = read_gadget_full(path)
        T, W = virial_quantities(snap)
        times_v.append(snap.get("time", np.nan))
        vratio.append(2 * T / abs(W))
    times_v = np.array(times_v)
    vratio = np.array(vratio)

    fig, ax1 = plt.subplots(figsize=(10, 6.5), constrained_layout=True)

    l1, = ax1.plot(times_mix, M_t, "-", color="black", lw=1.6, label=f"M(V={V_display:.4g}, t)")
    l2, = ax1.plot(times_mix, prior_min, "--", color="gray", lw=1.2, label="running minimum")
    ax1.set_xlabel(r"$t$ (code units)", fontsize=LABEL_FS)
    ax1.set_ylabel(f"M(V={V_display:.4g}, t)", color="black", fontsize=LABEL_FS)
    ax1.tick_params(axis="y", labelcolor="black", labelsize=TICK_FS)
    ax1.tick_params(axis="x", labelsize=TICK_FS)

    ax2 = ax1.twinx()
    l3, = ax2.plot(times_v, vratio, "-", color="crimson", lw=1.6, label="2T / |W|")
    l4 = ax2.axhline(1.0, color="crimson", ls="--", lw=1, alpha=0.6, label="virial equilibrium (2T/|W| = 1)")
    ax2.set_ylabel("2T / |W|", color="crimson", fontsize=LABEL_FS)
    ax2.tick_params(axis="y", labelcolor="crimson", labelsize=TICK_FS)

    v1 = ax1.axvline(times_mix[t1_index], color="indigo", lw=1, ls=":", label=r"$t_1$")
    v2 = ax1.axvline(times_mix[t2_index], color="gold", lw=1, ls=":", label=r"$t_2$")

    lines = [l1, l2, l3, l4, v1, v2]
    ax1.legend(lines, [ln.get_label() for ln in lines], fontsize=LEGEND_FS, loc="upper right")

    beta = parse_beta(npz_path)
    fig.suptitle(r"$\beta$" + f" = {beta}, V = {V_display:.4g}",
                 fontsize=TITLE_FS, fontweight="bold")
    out = npz_path.replace(".npz", "_mixing_vs_virial_overlay_pub.png")
    fig.savefig(out, dpi=200)
    print(f"Saved {out}")


if __name__ == "__main__":
    npz_path = sys.argv[1]
    folder = sys.argv[2]
    V = None
    args = sys.argv[3:]
    i = 0
    while i < len(args):
        if args[i] == "--V":
            V = float(args[i + 1])
            i += 2
        else:
            i += 1
    main(npz_path, folder, V)
