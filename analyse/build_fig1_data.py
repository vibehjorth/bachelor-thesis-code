import numpy as np
import struct
import glob
import os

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

FAMILIES = ["P5", "P7", "AL", "CL03", "CL10"]
BETAS = [0.001, 0.005, 0.01, 0.03, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8]

results = []
print(f"{'family':>7} {'beta':>6} {'log_beta':>9} {'psi':>8} {'R_half':>9} {'R_0.1':>9} {'R_half/R_0.1':>13}")

for family in FAMILIES:
    for beta in BETAS:
        tag = f"{family}_beta{beta}_N100000"
        try:
            folder = resolve_folder(family, beta)
            snaps = sorted(glob.glob(f'{folder}/output/snapshot_*'))
            npart, mass, time, pos = read_gadget_snapshot(snaps[-1])
            N = len(pos)
            ptype = next(i for i, n in enumerate(npart) if n > 0)
            m_per_particle = mass[ptype]
            M_total = N * m_per_particle

            eps = get_softening(tag)

            center, core_mask, core_radius = shrinking_sphere_center(pos)
            r = np.linalg.norm(pos - center, axis=1)

            R_half = radius_containing_fraction(r, 0.5)
            R_10 = radius_containing_fraction(r, 0.1)
            Phi0 = central_potential(r, m_per_particle, G, eps)
            psi = R_half * Phi0 / (G * M_total)
            conc = R_half / R_10

            results.append((family, beta, np.log10(beta), psi, R_half, R_10, conc))
            print(f"{family:>7} {beta:6.2f} {np.log10(beta):9.3f} {psi:8.3f} {R_half:9.3f} {R_10:9.3f} {conc:13.3f}")
        except Exception as e:
            print(f"{family:>7} {beta:6.2f}   -- ikke klar endnu ({e}) --")

with open("results/fig1_data.csv", "w") as f:
    f.write("family,beta,log_beta,psi,R_half,R_0.1,R_half_over_R_0.1\n")
    for row in results:
        f.write(",".join(str(x) for x in row) + "\n")

print("\nGemt: results/fig1_data.csv")
