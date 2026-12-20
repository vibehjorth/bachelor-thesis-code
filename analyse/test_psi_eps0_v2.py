"""
test_psi_eps0_v2.py

Corrected version of test_psi_eps0.py: reuses build_fig1_data.py's ACTUAL
methodology verbatim (shrinking-sphere centering + the real SofteningHalo
read from the simulation's own parameter file), since that -- not
extract_summary.py -- is the pipeline that produced the thesis's real
psi values (confirmed: matches psi=-2.5ish for cold, -1.5ish for warm).

Computes psi twice per (family, beta): once with the real softening
(as in the thesis), once with eps=0 (excluding r=0 particles).

Usage:
    python3 scripts/test_psi_eps0_v2.py <family> <beta1> [beta2 ...]
"""
import sys
import struct
import glob
import os
import numpy as np

G = 43007.1


def read_gadget_snapshot(path):
    with open(path, 'rb') as f:
        f.read(4)
        header_raw = f.read(256)
        f.read(4)
        npart = struct.unpack('6i', header_raw[0:24])
        mass  = struct.unpack('6d', header_raw[24:72])
        time  = struct.unpack('d', header_raw[72:80])[0]
        blocksize = struct.unpack('i', f.read(4))[0]
        pos_bytes = f.read(blocksize)
        f.read(4)
        N = blocksize // (4 * 3)
        pos = np.frombuffer(pos_bytes, dtype=np.float32).reshape(N, 3).astype(np.float64)
    return npart, mass, time, pos


def resolve_folder(family, beta):
    for suffix in ["_long", ""]:
        path = f"results/collapse_{family}_beta{beta}_N100000{suffix}"
        if os.path.isdir(path):
            return path
    raise FileNotFoundError(f"No folder for {family} beta={beta}")


def get_softening(tag):
    paramfile = f"parameterfiles/collapse_{tag}.param"
    with open(paramfile) as f:
        for line in f:
            parts = line.split()
            if parts and parts[0] == "SofteningHalo":
                return float(parts[1])
    raise ValueError(f"SofteningHalo ikke fundet i {paramfile}")


def shrinking_sphere_center(pos, shrink_factor=0.9, min_particles=50):
    center = pos.mean(axis=0)
    r = np.linalg.norm(pos - center, axis=1)
    radius = r.max()
    mask = np.ones(len(pos), dtype=bool)
    while mask.sum() > min_particles:
        radius *= shrink_factor
        sub = pos[mask]
        center = sub.mean(axis=0)
        r = np.linalg.norm(pos - center, axis=1)
        new_mask = r < radius
        if new_mask.sum() < min_particles:
            break
        mask = new_mask
    return center, mask, radius


def radius_containing_fraction(r, frac):
    return np.sort(r)[int(len(r) * frac)]


def central_potential(r, m_per_particle, G, eps):
    return -G * m_per_particle * np.sum(1.0 / np.sqrt(r**2 + eps**2))


def main(family, beta):
    tag = f"{family}_beta{beta}_N100000"
    folder = resolve_folder(family, beta)
    snaps = sorted(glob.glob(f'{folder}/output/snapshot_*'))
    npart, mass, time, pos = read_gadget_snapshot(snaps[-1])
    N = len(pos)
    ptype = next(i for i, n in enumerate(npart) if n > 0)
    m_per_particle = mass[ptype]
    M_total = N * m_per_particle

    eps_real = get_softening(tag)

    center, core_mask, core_radius = shrinking_sphere_center(pos)
    r = np.linalg.norm(pos - center, axis=1)
    R_half = radius_containing_fraction(r, 0.5)

    Phi0_real = central_potential(r, m_per_particle, G, eps_real)
    psi_real = R_half * Phi0_real / (G * M_total)

    r_nz = r[r > 0]
    n_dropped = len(r) - len(r_nz)
    Phi0_zero = central_potential(r_nz, m_per_particle, G, 0.0)
    psi_zero = R_half * Phi0_zero / (G * M_total)

    print(f"\n{family} beta={beta} (log_beta={np.log10(beta):.3f}, eps_real={eps_real:.4g}, "
          f"{n_dropped} particle(s) at r=0 dropped for eps=0)")
    print(f"  eps = {eps_real:.4g} (real softening) : Phi(0) = {Phi0_real:.6g}   psi = {psi_real:.4f}")
    print(f"  eps = 0                        : Phi(0) = {Phi0_zero:.6g}   psi = {psi_zero:.4f}")
    print(f"  shift in psi: {psi_zero - psi_real:+.4f}")


if __name__ == "__main__":
    family = sys.argv[1]
    for beta in sys.argv[2:]:
        main(family, float(beta))
