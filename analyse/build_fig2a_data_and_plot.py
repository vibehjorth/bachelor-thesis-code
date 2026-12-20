"""
build_fig2a_data_and_plot.py
Reproducerer Figur 2a fra Londrillo, Messina & Stiavelli (1991), s. 57:
  r_a/r_0.5 vs log beta
r_a er defineret som radius hvor <v_t^2> = <v_r^2> (se artiklens sektion 3.2/5.2).

Bruger det sidste snapshot for hver (familie, beta)-kombination.
Soegningen efter krydset begraenses til r <= 5*r_half for at undgaa
stoej-drevne falske krydsninger i den daarligt samplede yderste hale
(faa partikler spredt over et meget stort radius-interval).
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

EXCLUDE = {("CL03", 0.15), ("CL03", 0.3), ("CL03", 0.5), ("CL03", 0.8)}

MAX_R_OVER_RHALF = 5.0  # graense for hvor langt ude vi accepterer et kryds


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


def half_mass_radius(r, mass):
    order = np.argsort(r)
    r_sorted, m_sorted = r[order], mass[order]
    cum = np.cumsum(m_sorted)
    idx = np.searchsorted(cum, 0.5 * cum[-1])
    return r_sorted[idx]


def find_r_a(r, v_r2, v_t2, r_half, n_bins=30, max_r_over_rhalf=MAX_R_OVER_RHALF):
    keep = r <= max_r_over_rhalf * r_half
    r, v_r2, v_t2 = r[keep], v_r2[keep], v_t2[keep]

    order = np.argsort(r)
    r_s, vr2_s, vt2_s = r[order], v_r2[order], v_t2[order]
    N = len(r_s)
    edges = np.linspace(0, N, n_bins + 1).astype(int)
    r_mid, vr2_m, vt2_m = [], [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if hi <= lo:
            continue
        r_mid.append(r_s[lo:hi].mean())
        vr2_m.append(vr2_s[lo:hi].mean())
        vt2_m.append(vt2_s[lo:hi].mean())
    r_mid, vr2_m, vt2_m = np.array(r_mid), np.array(vr2_m), np.array(vt2_m)
    diff = vt2_m - vr2_m
    for i in range(len(diff) - 1):
        if diff[i] >= 0 and diff[i + 1] < 0:
            frac = diff[i] / (diff[i] - diff[i + 1])
            return r_mid[i] + frac * (r_mid[i + 1] - r_mid[i])
    return None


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

    r_half = half_mass_radius(r, mass)
    r_a = find_r_a(r, v_r2, v_t2, r_half)

    if r_a is None:
        return None
    return r_a / r_half


def main():
    rows = []
    for family in FAMILIES:
        for beta in BETAS:
            if (family, beta) in EXCLUDE:
                continue
            try:
                ratio = process_one(family, beta)
                if ratio is None:
                    print(f"{family} beta={beta}: intet kryds fundet indenfor r<={MAX_R_OVER_RHALF}*r_half -- springer over")
                    continue
                log_beta = np.log10(beta)
                rows.append([family, beta, log_beta, ratio])
                print(f"{family} beta={beta}: r_a/r_0.5 = {ratio:.4f}")
            except FileNotFoundError as e:
                print(f"{family} beta={beta}: -- ikke klar endnu -- ({e})")

    with open("results/fig2a_data.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["family", "beta", "log_beta", "r_a_over_r_half"])
        writer.writerows(rows)
    print("\nGemt: results/fig2a_data.csv")

    colors = {
        "P5": "#1b6ba0", "P7": "#2a9d6f", "AL": "#d97a2b",
        "CL03": "#c14b4b", "CL10": "#7b5ea7",
    }
    markers = {"P5": "o", "P7": "s", "AL": "^", "CL03": "D", "CL10": "v"}

    def make_plot(families, outpath):
        fig, ax = plt.subplots(figsize=(7, 5.5))
        for family in families:
            sub = [r for r in rows if r[0] == family]
            if not sub:
                continue
            sub.sort(key=lambda r: r[2])
            xs = [r[2] for r in sub]
            ys = [r[3] for r in sub]
            ax.scatter(xs, ys, marker=markers[family], color=colors[family],
                       s=60, label=family, edgecolor="white", linewidths=0.5, zorder=3)

        ax.set_xlabel(r"$\log\ \beta$")
        ax.set_ylabel(r"$r_a/r_{0.5}$")
        ax.grid(alpha=0.2)
        ax.set_title("Reproduction", fontsize=20, fontweight="bold")
        fig.tight_layout()
        fig.savefig(outpath, dpi=200)
        print("Gemt:", outpath)

    make_plot(FAMILIES, "results/fig2a_reproduction.png")
    make_plot(["P5", "P7", "AL"], "results/fig2a_reproduction_zoom.png")


if __name__ == "__main__":
    main()
