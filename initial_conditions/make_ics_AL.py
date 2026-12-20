import numpy as np
import struct

def write_gadget_ics(filename, pos, vel, ids, npart, masses, time=0.0):
    N = sum(npart)
    with open(filename, 'wb') as f:
        header  = struct.pack('6i', *npart)
        header += struct.pack('6d', *masses)
        header += struct.pack('d', time)
        header += struct.pack('d', 0.0)
        header += struct.pack('i', 0)
        header += struct.pack('i', 0)
        header += struct.pack('6i', *npart)
        header += struct.pack('i', 0)
        header += struct.pack('i', 1)
        header += struct.pack('d', 0.0)
        header += struct.pack('d', 0.0)
        header += struct.pack('d', 0.0)
        header += struct.pack('d', 1.0)
        header += struct.pack('i', 0)
        header += struct.pack('i', 0)
        header += struct.pack('6i', 0,0,0,0,0,0)
        header += struct.pack('i', 0)
        header += b'\x00' * (256 - len(header))
        assert len(header) == 256
        f.write(struct.pack('i', 256)); f.write(header); f.write(struct.pack('i', 256))
        pos_bytes = pos.astype(np.float32).tobytes()
        f.write(struct.pack('i', len(pos_bytes))); f.write(pos_bytes); f.write(struct.pack('i', len(pos_bytes)))
        vel_bytes = vel.astype(np.float32).tobytes()
        f.write(struct.pack('i', len(vel_bytes))); f.write(vel_bytes); f.write(struct.pack('i', len(vel_bytes)))
        id_bytes = ids.astype(np.int32).tobytes()
        f.write(struct.pack('i', len(id_bytes))); f.write(id_bytes); f.write(struct.pack('i', len(id_bytes)))

rng = np.random.default_rng(42)

import sys
N = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
a = 20.0            # skala-radius (Hernquist)
M_total = 100.0
G = 43007.1
import sys
beta = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
R_max_scale = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
R_max = R_max_scale * a   # trunkeringsradius i enheder af a (test: mindre R_max = haardere afskaering, taettere paa artiklens "smooth decay at boundary")

f_max = (R_max / (R_max + a))**2
print(f"AL (Hernquist stand-in): a={a}, R_max={R_max}, indfanger {f_max*100:.2f}% af massen")

f = rng.uniform(0, f_max, N)
r = a * np.sqrt(f) / (1 - np.sqrt(f))

theta = np.arccos(rng.uniform(-1, 1, N))
phi = rng.uniform(0, 2*np.pi, N)
x = r * np.sin(theta) * np.cos(phi)
y = r * np.sin(theta) * np.sin(phi)
z = r * np.cos(theta)
pos = np.column_stack([x, y, z])

m_per_particle = M_total / N

W_closed_form = -G * M_total**2 / (6 * a)

r_grid = np.linspace(1e-4, R_max, 400000)
M_norm_grid = r_grid**2 / (r_grid + a)**2
dM_norm = np.diff(M_norm_grid)
r_mid = 0.5 * (r_grid[:-1] + r_grid[1:])
W_numeric = -G * M_total**2 * np.sum((M_norm_grid[:-1] / r_mid) * dM_norm)

W_correct = W_numeric / f_max**2  # korrekt trunkeret+omnormaliseret W

print(f"W (lukket form)        = {W_closed_form:.4e}")
print(f"W (numerisk tjek)      = {W_numeric:.4e}")
print(f"W (korrekt, trunkeret) = {W_correct:.4e}")

sigma = np.sqrt(beta * abs(W_correct) / (3 * M_total))
vel = rng.normal(0, sigma, size=(N, 3))

T_actual = 0.5 * m_per_particle * np.sum(vel**2)
beta_actual = 2 * T_actual / abs(W_correct)

R_half = a * (1 + np.sqrt(2))  # eksakt for Hernquist
t_dyn = np.sqrt(2 * R_half**3 / (G * M_total))
softening_anbefalet = R_half / N**(1/3)   # NY: R_half/N^(1/3)-reglen

print(f"sigma             = {sigma:.4f}")
print(f"beta_actual       = {beta_actual:.4f}")
print(f"R_half (eksakt)   = {R_half:.2f} kpc/h")
print(f"Foreslaaet TimeMax = {3*t_dyn:.4f}")
print(f"Anbefalet softening = {softening_anbefalet:.4f} kpc/h (R_half/N^(1/3))")

npart = [0, N, 0, 0, 0, 0]
masses = [0.0, m_per_particle, 0.0, 0.0, 0.0, 0.0]
ids = np.arange(1, N + 1)

tag = f"_Rmax{R_max_scale:.0f}a" if R_max_scale != 5.0 else ""
write_gadget_ics(f'collapse_AL_beta{beta}{tag}.ic', pos, vel, ids, npart, masses)
print(f"Skrev {N} partikler til collapse_AL_beta{beta}{tag}.ic")
