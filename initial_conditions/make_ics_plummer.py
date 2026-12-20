import numpy as np
import struct
import sys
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
N = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
M_total = 100.0
G = 43007.1
# --- Londrillo et al. (1991), eq. (1): generalized Plummer, rho = rho0 / (1+r^2)^(n/2) ---
n_exp = int(sys.argv[1]) if len(sys.argv) > 1 else 7
beta = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
a_scale = 20.0     # skalaradius - vores eget valg (ligningen er skala-fri i artiklen)
R_max = 20 * a_scale  # afskaering: indeholder >99.6% af massen for n=5, ~100% for n=7
# --- Trin 1: byg den kumulative masseprofil M(r) numerisk og invertér for at traekke r ---
r_grid = np.linspace(1e-4, R_max, 400000)
x = r_grid / a_scale
dMdr_shape = r_grid**2 / (1 + x**2)**(n_exp / 2)   # rho0 sat til 1, normaliseres vaek alligevel
M_unnorm = np.concatenate([[0.0], np.cumsum(0.5 * (dMdr_shape[1:] + dMdr_shape[:-1]) * np.diff(r_grid))])
M_norm = M_unnorm / M_unnorm[-1]   # CDF, 0 til 1 (per konstruktion: al masse er inden for R_max)
u = rng.uniform(0, 1, N)
r = np.interp(u, M_norm, r_grid)
theta = np.arccos(rng.uniform(-1, 1, N))
phi = rng.uniform(0, 2 * np.pi, N)
xpos = r * np.sin(theta) * np.cos(phi)
ypos = r * np.sin(theta) * np.sin(phi)
zpos = r * np.cos(theta)
pos = np.column_stack([xpos, ypos, zpos]).astype(np.float32)
# --- Trin 2: potentiel energi via skal-for-skal opbygning: W = -G * integral[ M(r)/r dM(r) ] ---
dM_norm = np.diff(M_norm)
r_mid = 0.5 * (r_grid[1:] + r_grid[:-1])
M_norm_mid = 0.5 * (M_norm[1:] + M_norm[:-1])
shape_integral = np.sum((M_norm_mid / r_mid) * dM_norm)   # enhed: 1/laengde
W = -G * M_total**2 * shape_integral
# --- Trin 3: hastigheder - samme Maxwell-opskrift som hele vejen igennem, nu kalibreret mod det rigtige W ---
sigma = np.sqrt(beta * abs(W) / (3 * M_total))
vel = rng.normal(0, sigma, size=(N, 3)).astype(np.float32)
T_actual = 0.5 * (M_total / N) * np.sum(vel.astype(np.float64)**2)
beta_actual = 2 * T_actual / abs(W)
print(f'P{n_exp}: skalaradius a={a_scale}, R_max={R_max} (indeholder {M_norm[-1]*100:.3f}% per konstruktion)')
print(f'Beregnet W = {W:.4e}, sigma = {sigma:.4f}')
print(f'Maalsat beta: {beta}, faktisk beta i genereret IC: {beta_actual:.4f}')
ids = np.arange(1, N + 1, dtype=np.int32)
m_per_particle = M_total / N
npart = [0, N, 0, 0, 0, 0]
masses = [0.0, m_per_particle, 0.0, 0.0, 0.0, 0.0]
fname = f'collapse_P{n_exp}_beta{beta}.ic'
write_gadget_ics(fname, pos, vel, ids, npart, masses)
print(f'Skrev {N} partikler til {fname}')
R_half = np.interp(0.5, M_norm, r_grid)
t_dyn = np.sqrt(2 * R_half**3 / (G * M_total))
softening_anbefalet = R_half / N**(1/3)
print(f'Halv-masse radius R_half = {R_half:.2f} kpc/h')
print(f'Estimeret dynamisk tid: {t_dyn:.4f}')
print(f'Foreslaaet TimeMax: {3*t_dyn:.4f}')
print(f'Anbefalet softening: {softening_anbefalet:.4f} kpc/h (R_half/N^(1/3))')
