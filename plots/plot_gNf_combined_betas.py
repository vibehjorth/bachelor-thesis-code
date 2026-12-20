"""
plot_gNf_combined_betas.py

Same g(E)/f(E)/N(E) computation as plot_gNf_zoomed_per_beta.py (reuses
analyse_snapshot_data_general + the same KEYS dict), but combines
several folders (one per beta) into ONE figure with three stacked
panels -- g(E) top, N(E) middle, f(E) bottom -- where each panel has
one line PER BETA (not per quantity), with a single legend (top-left,
on the g(E) panel) mapping color -> beta.

Default convention is "sh": g(E) here is specifically SH's restricted
density of states (Eq. 6 in the thesis text), not THLB's psi (Eq. 5).

Caches the (slow) per-folder analysis to results/.cache_gNf_*.npz so
re-running for cosmetic tweaks only (title/colors/axes) is instant
after the first run. Delete the cache files if the underlying data
ever changes and you need a real recompute.

Usage:
    python3 scripts/plot_gNf_combined_betas.py <folder1> <folder2> <folder3> [--convention sh|thlb] [--snap i]

Colors are assigned in order of increasing beta: lowest = dark violet,
middle = deep sky blue, highest = dark orange.
"""
import os
import re
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 18,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 13,
})

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gadget_io import read_gadget_full
from mixing_analysis_general import all_snapshots, analyse_snapshot_data_general
from mixing_analysis_v4 import resolve_units, gadget_G, automatic_length_unit, to_hj26_units

KEYS = {"thlb": ("psi_E", "F_E"), "sh": ("g_E", "x_E")}

BETA_COLORS = ["darkviolet", "deepskyblue", "darkorange"]


def parse_beta(folder):
    m = re.search(r"beta([0-9.]+)", os.path.basename(os.path.normpath(folder)))
    if not m:
        raise ValueError(f"could not find 'betaX.XX' in folder name: {folder}")
    return float(m.group(1))


def load_curves(folder, snap_idx, convention):
    tag = os.path.basename(os.path.normpath(folder))
    # "_hj26" in the cache name: this now converts to HJ26 units (G=1,
    # M=1, length L) before computing g/N/f, same convention as
    # mixing_analysis_v4.py -- old pre-conversion caches (raw GADGET
    # units, E of order 1e5) are intentionally NOT reused.
    cache_path = os.path.join("results", f".cache_gNf_{tag}_{convention}_hj26_snap{snap_idx}.npz")
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        print(f"  {folder}: loaded from cache")
        return d["E"], d["g"], d["N"], d["f"], float(d["t"])

    g_key, f_key = KEYS[convention]
    snaps = all_snapshots(folder)
    idx = snap_idx if snap_idx >= 0 else len(snaps) + snap_idx
    path = snaps[idx]
    print(f"  {folder}: snapshot {idx} -> {os.path.basename(path)}")

    # convert to HJ26 units (G=1, total mass 1, length L), exactly as
    # mixing_analysis_v4.py does: L and M are set from the FIRST
    # snapshot of the run (the initial system), G from the GADGET
    # parameter file.
    snap0 = read_gadget_full(snaps[0])
    unit_vals, _source = resolve_units(folder)
    G = gadget_G(unit_vals["UNIT_MASS_IN_G"], unit_vals["UNIT_LENGTH_IN_CM"],
                 unit_vals["UNIT_VELOCITY_IN_CM_PER_S"])
    L = automatic_length_unit(snap0)
    M = float(np.asarray(snap0["mass"], dtype=float).sum())

    snap_raw = read_gadget_full(path)
    snap = to_hj26_units(snap_raw, L, M, G)
    res = analyse_snapshot_data_general(snap)

    order = np.argsort(res["E_bar"])
    E = res["E_bar"][order]
    g = np.log10(res[g_key][order])
    N = np.log10(res["N_E"][order])
    f = np.log10(res[f_key][order])
    t = res["time"]

    np.savez(cache_path, E=E, g=g, N=N, f=f, t=t)
    return E, g, N, f, t


def main():
    args = sys.argv[1:]
    convention = "sh"
    snap_idx = -1
    folders = []
    i = 0
    while i < len(args):
        if args[i] == "--convention":
            convention = args[i + 1]
            i += 2
        elif args[i] == "--snap":
            snap_idx = int(args[i + 1])
            i += 2
        else:
            folders.append(args[i])
            i += 1

    folders = sorted(folders, key=parse_beta)
    colors = BETA_COLORS[: len(folders)]

    fig, (ax_g, ax_n, ax_f) = plt.subplots(3, 1, figsize=(8, 11), sharex=True)

    for folder, color in zip(folders, colors):
        beta = parse_beta(folder)
        E, g, N, f, t = load_curves(folder, snap_idx, convention)
        label = rf"$\beta$ = {beta:g} (t={t:.2f})"
        ax_g.plot(E, g, color=color, label=label)
        ax_n.plot(E, N, color=color)
        ax_f.plot(E, f, color=color)

    ax_g.set_ylabel("log g(E)")
    ax_g.legend(loc="upper left")
    ax_g.grid(alpha=0.3)

    ax_n.set_ylabel("log N(E)")
    ax_n.grid(alpha=0.3)

    ax_f.set_ylabel("log f(E)")
    ax_f.set_xlabel("Energy $E$")
    ax_f.grid(alpha=0.3)

    for ax in (ax_g, ax_n, ax_f):
        ax.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))

    snap_label = "final snapshot" if snap_idx == -1 else f"snapshot {snap_idx}"
    fig.suptitle(
        f"log g(E), log N(E), and log f(E) as a function of E\n({snap_label})",
        fontsize=20, fontweight="bold",
    )
    fig.tight_layout()

    out = os.path.join("results", f"gNf_combined_betas_{convention}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
