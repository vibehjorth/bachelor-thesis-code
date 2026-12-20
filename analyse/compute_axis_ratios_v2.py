import os
import sys
import glob
import csv
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gadget_io import read_gadget_full

FAMILIES = ["P5", "P7", "AL", "CL03", "CL10"]
BETAS = [0.001, 0.005, 0.01, 0.03, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8]

EXCLUDE = {("CL03", 0.3), ("CL03", 0.5), ("CL03", 0.8)}

R_FRACTION = 0.90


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


def radius_containing_mass_fraction(r, mass, frac):
    order = np.argsort(r)
    r_sorted, m_sorted = r[order], mass[order]
    cum = np.cumsum(m_sorted)
    idx = np.searchsorted(cum, frac * cum[-1])
    idx = min(idx, len(r_sorted) - 1)
    return r_sorted[idx]


def simple_inertia_axis_ratios(p, r_sphere):
    r = np.linalg.norm(p, axis=1)
    p_sel = p[r <= r_sphere]
    S = (p_sel.T @ p_sel) / len(p_sel)
    eigvals = np.sort(np.linalg.eigvalsh(S))[::-1]
    a, b, c = np.sqrt(eigvals)
    return b / a, c / a


def reduced_inertia_axis_ratios(p, r_sphere_initial, tol=1e-3, max_iter=25):
    r = np.linalg.norm(p, axis=1)
    p = p[r <= r_sphere_initial]
    n_r90 = len(p)

    axes = np.array([1.0, 1.0, 1.0])
    eigvecs = np.eye(3)
    prev_ba, prev_ca = 1.0, 1.0
    converged = False
    n_final = n_r90

    for i in range(max_iter):
        p_rot = p @ eigvecs
        a, b, c = axes
        norm = (r_sphere_initial ** 3 / (a * b * c)) ** (1 / 3)
        a_n, b_n, c_n = a * norm, b * norm, c * norm
        r_ell = np.sqrt((p_rot[:, 0] / a_n) ** 2 + (p_rot[:, 1] / b_n) ** 2 + (p_rot[:, 2] / c_n) ** 2)
        sel = r_ell <= 1.0
        n_final = int(sel.sum())
        if n_final < 200:
            break
        p_sel = p_rot[sel]
        r_ell_sel = r_ell[sel]
        w = 1.0 / r_ell_sel ** 2
        S = (p_sel * w[:, None]).T @ p_sel / w.sum()

        eigvals, eigvecs_new = np.linalg.eigh(S)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs_new = eigvecs_new[:, order]
        axes_new = np.sqrt(eigvals)
        axes_new /= axes_new[0]

        eigvecs = eigvecs @ eigvecs_new
        ba_new, ca_new = axes_new[1], axes_new[2]

        if abs(ba_new - prev_ba) < tol and abs(ca_new - prev_ca) < tol:
            axes = axes_new
            converged = True
            break
        axes = axes_new
        prev_ba, prev_ca = ba_new, ca_new

    kept_fraction = n_final / n_r90
    print(f"    partikler: {n_r90} indenfor R90 -> {n_final} i endelig ellipsoide "
          f"({100*kept_fraction:.1f}% bevaret){'' if converged else ' [IKKE KONVERGERET]'}")

    return axes[1], axes[2], kept_fraction


def process_one(family, beta):
    folder = resolve_folder(family, beta)
    snap_path = last_snapshot(folder)
    snap = read_gadget_full(snap_path)
    pos, mass = snap["pos"], snap["mass"]

    center = shrinking_sphere_center(pos, mass)
    p_centered = pos - center

    r = np.linalg.norm(p_centered, axis=1)
    r_ref = radius_containing_mass_fraction(r, mass, R_FRACTION)

    ba_old, ca_old = simple_inertia_axis_ratios(p_centered, r_ref)
    ba_new, ca_new, kept_fraction = reduced_inertia_axis_ratios(p_centered, r_ref)

    naive_center = pos[np.linalg.norm(pos - center, axis=1) <= r_ref].mean(axis=0)
    center_drift = np.linalg.norm(naive_center - center)

    return ba_old, ca_old, ba_new, ca_new, center_drift, kept_fraction


def main():
    rows = []
    for family in FAMILIES:
        for beta in BETAS:
            if (family, beta) in EXCLUDE:
                continue
            try:
                print(f"{family} beta={beta}:")
                ba_old, ca_old, ba_new, ca_new, drift, kept_fraction = process_one(family, beta)
                rows.append(dict(
                    family=family, beta=beta,
                    b_over_a_old=ba_old, c_over_a_old=ca_old,
                    b_over_a=ba_new, c_over_a=ca_new,
                    center_drift=drift, kept_fraction=kept_fraction,
                ))
                print(f"    simpel: b/a={ba_old:.3f} c/a={ca_old:.3f}  "
                      f"reduceret: b/a={ba_new:.3f} c/a={ca_new:.3f}  drift={drift:.2f}")
            except FileNotFoundError as e:
                print(f"{family} beta={beta}: -- ikke klar endnu -- ({e})")

    os.makedirs("results", exist_ok=True)
    with open("results/axis_ratios_v2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "family", "beta", "b_over_a_old", "c_over_a_old",
            "b_over_a", "c_over_a", "center_drift", "kept_fraction",
        ])
        w.writeheader()
        w.writerows(rows)
    print("\nGemt: results/axis_ratios_v2.csv")


if __name__ == "__main__":
    main()
