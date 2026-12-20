"""
build_fig2b_data_and_plot.py
Reproducerer Figur 2b fra Londrillo, Messina & Stiavelli (1991), s. 57:
  2*T_r/T_t vs log beta (den "globale" anisotropi-parameter)
T_r = 0.5 * sum(m * v_r^2), T_t = 0.5 * sum(m * v_t^2), summeret over alle partikler
i det sidste snapshot. Ingen binning noedvendig -- det er et globalt integral-maal.

Koeres for ALLE familier/beta uden udelukkelser (i modsaetning til fig2a/fig1/fig5).
"""
import os
import glob
import sys
import csv
import numpy as np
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

FAMILIES = ["P5", "P7", "AL", "CL03", "CL10"]
BETAS = [0.001, 0.005, 0.01, 0.03, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8]


def resolve_folder(family, beta):
    tag = f"collapse_{family}_beta{beta}_N100000"
    long_path = f"results/{tag}_long"
    if os.path.isdir(long_path):
        return long_path
    return f"results/{tag}"


def last_snapshot(folder):
    candidates = sorted(glob.glob(os.path.join(folder, "output", "snapshot_*")))
    if not candidates:
        candidates = sorted(glob.glob(os.path.join(folder, "snapshot_*")))
    if not candidates:
        raise FileNotFoundError(f"Ingen snapshots fundet i {folder}")
    return candidates[-1]


def shrinking_sphere_center(pos, mass, min_particles=50, shrink=0.9):
    cur_pos, cur_mass = pos, mass
    center = np.average(cur_pos, axis=0, weights=cur_mass)
    while len(cur_pos) > min_particles:
        r = np.linalg.norm(cur_pos - center, axis=1)
        new_radius = r.max() * shrink
        keep = r <= new_radius
        if keep.sum() < min_particles:
            break
        cur_pos, cur_mass = cur_pos[keep], cur_mass[keep]
        center = np.average(cur_pos, axis=0, weights=cur_mass)
    return center


def process_one(family, beta):
    folder = resolve_folder(family, beta)
    snap_path = last_snapshot(folder)
    snap = read_gadget_full(snap_path)
    pos, vel, mass = snap["pos"], snap["vel"], snap["mass"]

    center_pos = shrinking_sphere_center(pos, mass)
    pos_c = pos - center_pos

    v_com = np.average(vel, axis=0, weights=mass)
    vel_c = vel - v_com

    r = np.linalg.norm(pos_c, axis=1)
    r_hat = pos_c / r[:, None]
    v_r = np.sum(vel_c * r_hat, axis=1)
    v_r2 = v_r ** 2
    v2_total = np.sum(vel_c ** 2, axis=1)
    v_t2 = v2_total - v_r2

    T_r = 0.5 * np.sum(mass * v_r2)
    T_t = 0.5 * np.sum(mass * v_t2)

    return 2.0 * T_r / T_t


def main():
    rows = []
    for family in FAMILIES:
        for beta in BETAS:
            try:
                ratio = process_one(family, beta)
                log_beta = np.log10(beta)
                rows.append([family, beta, log_beta, ratio])
                print(f"{family} beta={beta}: 2Tr/Tt = {ratio:.4f}")
            except FileNotFoundError as e:
                print(f"{family} beta={beta}: -- ikke klar endnu -- ({e})")

    with open("results/fig2b_data.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["family", "beta", "log_beta", "two_Tr_over_Tt"])
        writer.writerows(rows)
    print("\nGemt: results/fig2b_data.csv")

    colors = {
        "P5": "#1b6ba0", "P7": "#2a9d6f", "AL": "#d97a2b",
        "CL03": "#c14b4b", "CL10": "#7b5ea7",
    }
    markers = {"P5": "o", "P7": "s", "AL": "^", "CL03": "D", "CL10": "v"}

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for family in FAMILIES:
        sub = [r for r in rows if r[0] == family]
        if not sub:
            continue
        sub.sort(key=lambda r: r[2])
        xs = [r[2] for r in sub]
        ys = [r[3] for r in sub]
        ax.scatter(xs, ys, marker=markers[family], color=colors[family],
                   s=60, label=family, edgecolor="white", linewidths=0.5, zorder=3)

    ax.axhline(1.8, color="gray", linewidth=0.8, linestyle="--")

    ax.set_xlabel(r"$\log\ \beta$")
    ax.set_ylabel(r"$2T_r/T_t$")
    ax.grid(alpha=0.2)
    ax.set_title("Reproduction", fontsize=20, fontweight="bold")
    fig.tight_layout()
    fig.savefig("results/fig2b_reproduction.png", dpi=200)
    print("Gemt: results/fig2b_reproduction.png")


if __name__ == "__main__":
    main()
