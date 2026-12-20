"""
mixing_analysis_v4.py

Mixing analysis of GADGET-2 snapshots (Tremaine, Henon & Lynden-Bell 1986;
Spergel & Hernquist 1992; Hjorth 1995).

===========================================================================
PROVENANCE TAGS  -- every step in this file carries one of these
===========================================================================
  [THLB eq. n]   Taken directly from Tremaine, Henon & Lynden-Bell (1986),
                 MNRAS 219, 285.
  [SH eq. n]     Taken directly from Spergel & Hernquist (1992),
                 ApJ 397, L75.
  [H95 eq. n]    Taken directly from Hjorth (1995), "Note on mixing
                 enhancement in the Spergel-Hernquist theory".
  [HJ26 sec. n]  Taken from Hjorth, "Monotonic mixing as a test of the
                 Spergel-Hernquist theory of violent relaxation", DRAFT of
                 15 Nov 2026 (not peer reviewed; parts marked [new] there).

  [OWN DERIVATION]  NOT in the three papers. Derived by us (Claude or the
                    author) from other sources or by algebra. Must be
                    justified or cited separately in the thesis.
  [OWN CHOICE]      NOT in the three papers. An arbitrary choice (a value,
                    a method, a convention). Results should be shown to be
                    insensitive to it, or it should be stated openly.
  [NUMERICS]        Pure implementation detail (discretisation, memory,
                    bookkeeping). No physics content.

Anything tagged OWN ... is NOT "from the papers".
===========================================================================

CHANGES FROM v3 (only where the HJ26 sec. 7.4-7.6 method was judged better)
---------------------------------------------------------------------------
  1. psi(E) from a FIXED SPATIAL GRID [HJ26 sec. 7.4, eq. 38] instead of the
     particle + kNN-volume estimate. The potential at the grid points is a
     direct sum over all particles with GADGET-2's spline softening.
     The v3 estimator is kept as version "thlb_knn" for comparison.
  2. psi INTEGRATED over each bin: V(<E_hi) - V(<E_lo) [HJ26 sec. 7.4]
     (also applied to "thlb_knn", so the two differ only in grid vs. kNN).
  3. Grid centre = mean position of the 200 lowest-potential particles (taken
     around the deepest particle, so two equal minima are not averaged); two
     grid copies split at the mid-plane when the potential has two minima
     (merger before overlap) [HJ26 sec. 7.4].
  4. Only particles with E < E_MAX = -0.01 enter N(E) [HJ26 sec. 7.4, 7.5].
  5. Velocities in the centre-of-mass frame [HJ26 sec. 7.3].
  6. N(E) in FRACTIONS OF THE TOTAL MASS; the largest rise is no longer
     divided by the bound mass [HJ26 sec. 7.5: M = k/N].
  6b. Snapshots converted to HJ26 units on loading (G = 1, M = 1, length L),
     so that the grid radii, E_MAX, C_g etc. mean what they do in the paper.
  7. Construction 1 of HJ26 sec. 7.5 added (energy-ordered curve, no bins):
     version "thlb_E".
  8. K also with SH's unnormalised g [HJ26 sec. 6.1]; C_g = 1 and 10 added
     to the x_c scan [HJ26 sec. 7.6]; the two limits in the docstring fixed.

KEPT FROM v3 (judged as good as or better than the paper)
  - largest rise evaluated on the exact knots of all curves (no 181-pt grid)
  - C_g parametrised by the crossover energy x_c and scanned
  - both a fixed and an instantaneous Phi_0 for g
  - "massw" sensitivity version (unchanged, point values as in v3)

Three choices of the weight w(E) are analysed, each giving x = N/w:

  "thlb"         w = psi(E), the density of states, so x = N/psi = f
                 [THLB eq. 9, 24-27; SH eq. 3.1-3.2; H95 eq. 11-12]
                 psi integrated over each bin from V(<E) of HJ26 eq. 38.
  "thlb_E"       Same reference, construction 1 of HJ26 sec. 7.5: particles
                 ordered by energy, V = V(<E_k), M = cumulative mass fraction.
                 Equals the Lorenz curve only if f decreases with E.
  "thlb_knn"     psi from the v3 particle + kNN-volume sum, bin-integrated
                 [OWN DERIVATION]. Comparison only.

  "sh_<phi0>_<form>"   w = g(E), the restricted density of states of SH,
                 INTEGRATED over each energy bin [HJ26 sec. 7.6] and
                 normalised to unit integral over Phi_0 < E < 0
                 [HJ26 sec. 6.1, 7.6], so V_g runs from 0 to 1.
                 K is also stored with the UNnormalised g [HJ26 sec. 6.1].

                 <form>:
                   xc<val>  SH eq. 3.5 with Phi(r_a) = Phi_0 [SH sec. 4;
                            HJ26 eq. 16 with r_a = 0], C = x_c^(-3/2), x_c in
                            units of |Phi_0 (fixed)|. x_c is the energy above
                            Phi_0 where g turns from ~y^2 into ~y^(1/2).
                            Scanned [OWN CHOICE].
                   C1, C10  The same with C_g = 1 and 10 in the run's units,
                            the values used in HJ26 sec. 7.6.
                   sq       g ~ (E - Phi_0)^2      limit of eq. 3.5 for C -> 0
                   sqrt     g ~ (E - Phi_0)^(1/2)  limit of eq. 3.5 for C -> inf
                            [both limits used in HJ26 sec. 7.6; the two forms
                            themselves: SH sec. 3]

                 <phi0>: SH give no prescription for a central potential that
                 changes in time [HJ26 sec. 6.1, 8.6], so two variants:
                   fixed    ONE Phi_0 for all snapshots (deepest particle
                            potential over all snapshots), so g is fixed in
                            time [SH sec. 3: "g(E) is independent of N(E)";
                            H95 eq. 5; HJ26 Table 2]. Value: [OWN CHOICE].
                   inst     Phi_0 = lowest particle potential IN EACH snapshot,
                            g renormalised at each time [HJ26 sec. 7.6].

  "massw"        w = 4 pi sum_i m_i sqrt(2[E - Phi_i]), a mass-weighted local
                 density of states [OWN DERIVATION]. NOT SH's g. Kept only as a
                 sensitivity check (unchanged from v3).

Requires snap["pot"] (real per-particle potential, GADGET OUTPUTPOTENTIAL).

USAGE:  python mixing_analysis_v4.py <run folder> [<GADGET parameter file>]
Nothing needs to be filled in. The GADGET units and softening are read from
the parameter file (by default 'parameters-usedvalues', which GADGET-2 writes
into its output folder), and L is set from the first snapshot. Both are
printed at the start; every value can be overridden under Settings.
Each snapshot prints a check of the direct-sum potential against GADGET's
own; a median relative difference above ~1e-2 means the units or the
softening are wrong.
Snapshot times are kept in GADGET units.
"""
import os
import sys
import glob
import hashlib
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gadget_io import read_gadget_full


# ===========================================================================
# Settings
# ===========================================================================
# --- units: found AUTOMATICALLY, nothing to fill in -------------------------
# Every snapshot is converted on loading to HJ26 units (G = 1, total mass 1,
# length unit L) [HJ26 sec. 7], so that all constants below mean what they
# mean in the paper.
#
# The four GADGET values are read from the parameter file GADGET-2 writes into
# its output folder ("parameters-usedvalues"), or from a *.param file in the
# run folder, or from a file given as the 2nd command-line argument.
# Leave them as None; set a number only to override what is in the file.
UNIT_LENGTH_IN_CM = None          # UnitLength_in_cm
UNIT_MASS_IN_G = None             # UnitMass_in_g
UNIT_VELOCITY_IN_CM_PER_S = None  # UnitVelocity_in_cm_per_s
SOFTENING_GADGET = None           # SofteningHalo, in GADGET length units
#
# L (length unit, GADGET length units). None: set automatically to the radius
# around the centre of mass that holds L_MASS_FRACTION of the mass in the
# FIRST snapshot, i.e. the size of the initial system (HJ26: radius of the
# initial sphere) [OWN CHOICE]. Set a number to override.
L_UNIT = None
L_MASS_FRACTION = 0.99            # [OWN CHOICE]
M_UNIT = None    # None: total mass of the first snapshot
GADGET_G_CGS = 6.672e-8   # the value hard-coded in GADGET-2 (allvars.h)
PARAM_FILE_NAMES = ("parameters-usedvalues",)   # written by GADGET-2 in OutputDir

# Set from the above in main(); do not edit.
G_GRAV = 1.0
SOFTENING = None          # SOFTENING_GADGET / L_UNIT

# --- HJ26 sec. 7.4 grid ---------------------------------------------------
N_SHELLS = 320                      # [HJ26 sec. 7.4]
N_DIRS = 96                         # [HJ26 sec. 7.4] Fibonacci lattice
R_MIN_GRID, R_MAX_GRID = 2e-3, 300.0  # [HJ26 sec. 7.4] (paper units)
N_CENTRE_PARTICLES = 200            # [HJ26 sec. 7.4]
E_MAX = -0.01                       # [HJ26 sec. 7.4, 7.5] (paper units)
SECOND_MIN_SEP = 0.5                # [OWN CHOICE] min. distance at which a
                                    # second potential minimum is looked for
N_LINE = 21                         # [NUMERICS] points on the c1-c2 line
LINE_SMOOTH = 0.2                   # [OWN CHOICE] line potential smoothed with
                                    # eps = LINE_SMOOTH * SECOND_MIN_SEP, so that
                                    # single-particle graininess is not a minimum
LINE_BARRIER = 0.01                 # [OWN CHOICE] required barrier between the
                                    # minima, as a fraction of |Phi(c1)|

# --- unchanged from v3 ----------------------------------------------------
CENTER_MIN_PARTICLES = 1000
CENTER_SHRINK = 0.9
N_ENERGY_BINS = 100                 # [HJ26 sec. 7.5]
N_V_GRID = 300
K_NN = 32
XC_FRACTIONS = tuple(np.logspace(-2, np.log10(3.0), 8))
C_G_VALUES = (1.0, 10.0)            # [HJ26 sec. 7.6]
N_CENTRAL_PHI = 100

# --- numerics -------------------------------------------------------------
N_E_FINE = 2000      # energies (equal-mass quantiles) where V(<E) is tabulated
POT_CHUNK = None     # grid points per block in the direct sum; None: chosen
                     # so that each block array is about POT_BLOCK_BYTES
POT_BLOCK_BYTES = 2.5e8   # ~4 such arrays live at once, so ~1 GB in total
N_POT_CHECK = 200    # particles used to check the potential against GADGET


# ===========================================================================
# Step 1: centring and particle energies
# ===========================================================================
def shrinking_sphere_center(pos, mass, min_particles=CENTER_MIN_PARTICLES,
                            shrink=CENTER_SHRINK):
    cur_pos, cur_mass = pos, mass
    center = np.average(cur_pos, axis=0, weights=cur_mass)
    while len(cur_pos) > min_particles:
        r = np.linalg.norm(cur_pos - center, axis=1)
        keep = r <= r.max() * shrink
        if keep.sum() < min_particles:
            break
        cur_pos, cur_mass = cur_pos[keep], cur_mass[keep]
        center = np.average(cur_pos, axis=0, weights=cur_mass)
    return center


def gadget_G(unit_mass, unit_length, unit_velocity):
    """G in GADGET internal units [NUMERICS]."""
    return GADGET_G_CGS * unit_mass / (unit_length * unit_velocity ** 2)


def find_param_file(folder, explicit=None):
    """The GADGET parameter file: an explicit path, else 'parameters-usedvalues'
    in <folder>/output or <folder>, else the only *.param file in <folder>.
    [NUMERICS]"""
    if explicit:
        return explicit
    for d in (os.path.join(folder, "output"), folder):
        for name in PARAM_FILE_NAMES:
            p = os.path.join(d, name)
            if os.path.isfile(p):
                return p
    params = sorted(glob.glob(os.path.join(folder, "*.param")))
    if len(params) == 1:
        return params[0]
    raise FileNotFoundError(
        f"No GADGET parameter file found: looked for {PARAM_FILE_NAMES} in "
        f"{folder}/output and {folder}, and for a single *.param in {folder} "
        f"(found {len(params)}). Give the path as 2nd argument, or set the "
        f"values under Settings.")


def read_param_file(path):
    """'Key value' lines of a GADGET-2 parameter file; '%' starts a comment.
    [NUMERICS]"""
    out = {}
    with open(path) as f:
        for line in f:
            parts = line.split("%", 1)[0].split()
            if len(parts) >= 2:
                out[parts[0]] = parts[1]
    return out


def resolve_units(folder, param_path=None):
    """GADGET unit values and softening: Settings override, else parameter
    file. [NUMERICS]"""
    wanted = {"UNIT_LENGTH_IN_CM": "UnitLength_in_cm",
              "UNIT_MASS_IN_G": "UnitMass_in_g",
              "UNIT_VELOCITY_IN_CM_PER_S": "UnitVelocity_in_cm_per_s",
              "SOFTENING_GADGET": "SofteningHalo"}
    vals = {k: globals()[k] for k in wanted}
    source = "Settings"
    if any(v is None for v in vals.values()):
        path = find_param_file(folder, param_path)
        params = read_param_file(path)
        source = path
        for k, key in wanted.items():
            if vals[k] is None:
                if key not in params:
                    raise KeyError(f"'{key}' not found in {path}")
                vals[k] = float(params[key])
    return vals, source


def automatic_length_unit(snap, fraction=L_MASS_FRACTION):
    """Radius around the centre of mass holding `fraction` of the mass, in
    GADGET length units [OWN CHOICE]."""
    pos = np.asarray(snap["pos"], dtype=float)
    mass = np.asarray(snap["mass"], dtype=float)
    r = np.linalg.norm(pos - np.average(pos, axis=0, weights=mass), axis=1)
    o = np.argsort(r)
    cm = np.cumsum(mass[o]) / mass.sum()
    return float(r[o][np.searchsorted(cm, fraction)])


def to_hj26_units(snap, L, M, G):
    """Lengths / L, masses / M, velocities / sqrt(GM/L), potential / (GM/L):
    afterwards G = 1, total mass 1 [HJ26 sec. 7]. Time is left in GADGET
    units. [NUMERICS]"""
    v = np.sqrt(G * M / L)
    out = dict(snap)
    out["pos"] = np.asarray(snap["pos"], dtype=float) / L
    out["vel"] = np.asarray(snap["vel"], dtype=float) / v
    out["mass"] = np.asarray(snap["mass"], dtype=float) / M
    out["pot"] = np.asarray(snap["pot"], dtype=float) / v ** 2
    return out


def particle_energies(vel, mass, phi):
    """E_i = |v_i|^2/2 + Phi_i, velocities in the centre-of-mass frame
    [HJ26 eq. 37, sec. 7.3]."""
    v_cm = np.average(vel, axis=0, weights=mass)
    return 0.5 * np.sum((vel - v_cm) ** 2, axis=1) + phi


# ===========================================================================
# Step 2: energy distribution N(E)  (unchanged; N now in mass fractions)
# ===========================================================================
def energy_distribution(E, mass, n_bins=N_ENERGY_BINS):
    order = np.argsort(E)
    E_s, m_s = E[order], mass[order]
    idx = np.linspace(0, len(E_s), n_bins + 1).astype(int)
    edges = np.append(E_s[idx[:-1]], E_s[-1])
    dE = np.diff(edges)
    m_bin = np.array([m_s[lo:hi].sum() for lo, hi in zip(idx[:-1], idx[1:])])
    E_bar = np.array([np.average(E_s[lo:hi], weights=m_s[lo:hi])
                      for lo, hi in zip(idx[:-1], idx[1:])])
    ok = dE > 0
    E_lo, E_hi = edges[:-1], edges[1:]
    return E_bar[ok], m_bin[ok] / dE[ok], dE[ok], E_lo[ok], E_hi[ok]


# ===========================================================================
# Step 3a: potential on a fixed spatial grid  [HJ26 sec. 7.4]
# ===========================================================================
def softened_potential(targets, pos, mass, eps=None, G=None, chunk=None):
    """Potential at arbitrary points by direct summation, with the spline
    softening kernel of GADGET-2 (forcetree.c, h = 2.8 eps) so that it matches
    the potential written by OUTPUTPOTENTIAL. [NUMERICS; kernel: GADGET-2]"""
    eps = SOFTENING if eps is None else eps
    G = G_GRAV if G is None else G
    chunk = chunk or POT_CHUNK or max(8, int(POT_BLOCK_BYTES / (8 * len(pos))))
    ref = np.average(pos, axis=0, weights=mass)   # shift for precision
    x = pos - ref
    t_all = np.asarray(targets, dtype=float) - ref
    xx = np.einsum("ij,ij->i", x, x)
    h = 2.8 * eps
    out = np.empty(len(t_all))
    for a in range(0, len(t_all), chunk):
        t = t_all[a:a + chunk]
        r = np.einsum("ij,ij->i", t, t)[:, None] + xx[None, :] - 2.0 * (t @ x.T)
        np.maximum(r, 0.0, out=r)
        np.sqrt(r, out=r)
        near = r < h
        with np.errstate(divide="ignore"):
            inv = 1.0 / r
        inv[near] = 0.0
        p = -(inv @ mass)
        if near.any():
            i, j = np.nonzero(near)
            u = r[i, j] / h
            wp = np.where(
                u < 0.5,
                -2.8 + u * u * (5.333333333333 + u * u * (6.4 * u - 9.6)),
                -3.2 + 0.066666666667 / np.maximum(u, 0.5)
                + u * u * (10.666666666667 + u * (-16.0 + u * (9.6 - 2.133333333333 * u))))
            p += np.bincount(i, weights=mass[j] * wp / h, minlength=len(t))
        out[a:a + chunk] = G * p
    return out


def check_potential(pos, mass, phi, n=N_POT_CHECK, seed=0):
    """Direct-sum potential at n particles (own contribution G m/eps removed,
    as GADGET-2 does) compared with GADGET's. Tests SOFTENING and G_GRAV.
    [NUMERICS]"""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pos), size=min(n, len(pos)), replace=False)
    p = softened_potential(pos[idx], pos, mass) + G_GRAV * mass[idx] / SOFTENING
    rel = np.abs(p / phi[idx] - 1.0)
    return np.median(rel), rel.max()


def fibonacci_directions(n):
    """n nearly uniform directions on the unit sphere [HJ26 sec. 7.4]."""
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    s = np.sqrt(1.0 - z * z)
    a = np.pi * (3.0 - np.sqrt(5.0)) * i
    return np.column_stack([s * np.cos(a), s * np.sin(a), z])


def base_grid():
    """Sample points around the origin, weights w_s = 4 pi r_s^3 dlnr / N_DIRS
    [HJ26 sec. 7.4]. Also returns the shell index of each point."""
    lnr = np.linspace(np.log(R_MIN_GRID), np.log(R_MAX_GRID), N_SHELLS)
    dlnr = lnr[1] - lnr[0]
    r = np.exp(lnr)
    dirs = fibonacci_directions(N_DIRS)
    pts = (r[:, None, None] * dirs[None, :, :]).reshape(-1, 3)
    w = np.repeat(4.0 * np.pi * r ** 3 * dlnr / N_DIRS, N_DIRS)
    shell = np.repeat(np.arange(N_SHELLS), N_DIRS)
    return pts, w, shell


def potential_centres(pos, mass, phi):
    """Centre = mean position of the 200 lowest-potential particles
    [HJ26 sec. 7.4], taken only around the deepest particle (within
    SECOND_MIN_SEP/2 of it): with two equally deep minima, the 200 lowest
    particles of the whole system are split between them and their mean falls
    in between [OWN CHOICE; for one centre this is the paper's centre].
    A second centre is returned if the potential has a second minimum: the
    deepest particle farther than SECOND_MIN_SEP from the first centre is
    refined the same way, and accepted only if the (smoothed) potential along
    the line between the two centres has a maximum inside it that rises above
    both ends by LINE_BARRIER * |Phi(c1)|.
    [detection rule: OWN CHOICE; HJ26 does not say how the minima are found]"""
    def refine(j):
        cand = np.nonzero(np.linalg.norm(pos - pos[j], axis=1) < 0.5 * SECOND_MIN_SEP)[0]
        cand = cand[np.argsort(phi[cand])[:N_CENTRE_PARTICLES]]
        return pos[cand].mean(axis=0)

    c1 = refine(np.argmin(phi))
    far = np.nonzero(np.linalg.norm(pos - c1, axis=1) > SECOND_MIN_SEP)[0]
    if len(far) == 0:
        return [c1]
    c2 = refine(far[np.argmin(phi[far])])
    if np.linalg.norm(c2 - c1) < 0.5 * SECOND_MIN_SEP:
        return [c1]
    s = np.linspace(0.0, 1.0, N_LINE)
    p_line = softened_potential(c1 + s[:, None] * (c2 - c1), pos, mass,
                                eps=LINE_SMOOTH * SECOND_MIN_SEP)
    if p_line[1:-1].max() - max(p_line[0], p_line[-1]) > LINE_BARRIER * abs(p_line[0]):
        return [c1, c2]
    return [c1]


def grid_points(centres):
    """One grid copy per centre; with two centres each copy keeps only the
    points on its own side of the mid-plane [HJ26 sec. 7.4]."""
    pts0, w0, sh0 = base_grid()
    if len(centres) == 1:
        return pts0 + centres[0], w0, sh0
    c1, c2 = centres
    n = (c2 - c1) / np.linalg.norm(c2 - c1)
    mid = 0.5 * (c1 + c2)
    p1, p2 = pts0 + c1, pts0 + c2
    k1 = (p1 - mid) @ n < 0
    k2 = (p2 - mid) @ n >= 0
    return (np.concatenate([p1[k1], p2[k2]]), np.concatenate([w0[k1], w0[k2]]),
            np.concatenate([sh0[k1], sh0[k2]]))


def volume_below(E_vals, phi_pts, w_pts):
    """V(<E) = sum_s w_s (4 pi/3) [2 max(E - Phi_s, 0)]^(3/2)  [HJ26 eq. 38].
    Used both for the grid (w_s = cell volume) and for the kNN version
    (w_i = m_i / rho_i)."""
    order = np.argsort(phi_pts)
    ph, w = phi_pts[order], w_pts[order]
    V = np.empty(len(E_vals))
    for k, E in enumerate(np.asarray(E_vals, dtype=float)):
        n = np.searchsorted(ph, E)
        V[k] = np.dot(w[:n], (2.0 * (E - ph[:n])) ** 1.5)
    return (4.0 * np.pi / 3.0) * V


# ===========================================================================
# Step 3b: the other weights w(E)
# ===========================================================================
def local_density_knn(pos, mass, k=K_NN):
    tree = cKDTree(pos)
    dists, idx = tree.query(pos, k=k + 1)
    h = dists[:, -1]
    neighbor_mass = mass[idx[:, 1:]].sum(axis=1)
    return neighbor_mass / ((4.0 / 3.0) * np.pi * h ** 3)


def massw_pointwise(E_bar, phi_all, mass_all):
    """Unchanged from v3 [OWN DERIVATION]."""
    order = np.argsort(phi_all)
    phi_s, m_s = phi_all[order], mass_all[order]
    out = np.empty(len(E_bar))
    for k, E in enumerate(E_bar):
        n = np.searchsorted(phi_s, E)
        out[k] = 4.0 * np.pi * np.dot(m_s[:n], np.sqrt(2.0 * (E - phi_s[:n])))
    return out


def g_sh_eq35(E, phi0, x_c):
    y = np.asarray(E, dtype=float) - phi0
    g = np.zeros_like(y)
    pos = y > 0
    C = x_c ** -1.5
    g[pos] = 1.0 / (y[pos] ** -2 + C * y[pos] ** -0.5)
    return g


def g_shape(E, phi0, form, x_c=None):
    if form == "eq35":
        return g_sh_eq35(E, phi0, x_c)
    y = np.clip(np.asarray(E, dtype=float) - phi0, 0.0, None)
    if form == "sqrt":
        return np.sqrt(y)
    if form == "sq":
        return y ** 2
    raise ValueError(form)


_trapz = getattr(np, "trapezoid", None) or np.trapz


def g_reference(res, phi0, form, x_c=None, n_sub=64, n_norm=4001):
    """Returns g integrated over each bin, normalised to unit integral over
    Phi_0 < E < 0, per unit energy; and the normalisation G_tot, needed for
    K with SH's unnormalised g [HJ26 sec. 6.1, 7.6]."""
    lo, hi, dE = res["E_lo"], res["E_hi"], res["dE"]
    u = np.linspace(0.0, 1.0, n_sub + 1)
    E_sub = lo[:, None] + (hi - lo)[:, None] * u[None, :]
    G_bin = _trapz(g_shape(E_sub, phi0, form, x_c), E_sub, axis=1)

    E_all = phi0 + abs(phi0) * np.linspace(0.0, 1.0, n_norm)
    G_tot = _trapz(g_shape(E_all, phi0, form, x_c), E_all)

    return (G_bin / G_tot) / dE, G_tot


# ===========================================================================
# Step 4: H-functions and mixing curves
# ===========================================================================
def h_functions(N, w, dE):
    x = N / w
    xlnx = np.where(x > 0, x * np.log(np.where(x > 0, x, 1.0)), 0.0)
    return {
        "xlnx": -np.sum(w * xlnx * dE),
        "x2": -np.sum(w * x ** 2 * dE),
    }


def mixing_curve(N, w, dE):
    x = N / w
    order = np.argsort(-x)
    V = np.concatenate([[0.0], np.cumsum((w * dE)[order])])
    M = np.concatenate([[0.0], np.cumsum((N * dE)[order])])
    return V, M


def threshold_h(res, version, phis):
    w, x, dE = res[f"w_{version}"], res[f"x_{version}"], res[f"dE_{version}"]
    return np.array([-np.sum(w * np.clip(x - p, 0.0, None) * dE) for p in phis])


def max_excess(Va, Ma, Vb, Mb):
    vmax = min(Va[-1], Vb[-1])
    knots = np.union1d(Va, Vb)
    knots = knots[knots <= vmax]
    return np.max(np.interp(knots, Vb, Mb) - np.interp(knots, Va, Ma))


def largest_rise_all_pairs(V_list, M_list):
    """Largest M(V, t2) - M(V, t1) over all t2 > t1 and all V [HJ26 sec. 7.5],
    on the exact knots of all curves. M is a fraction of the total mass, so
    no further normalisation [HJ26 sec. 7.5].

    [PATCH] A snapshot's curve is only defined up to its own V_end (set by
    the E < E_MAX cut, which admits a different mass fraction at each
    time). Flat-extrapolating past V_end with np.interp(..., right=m[-1])
    held that snapshot's M artificially constant beyond its own range,
    which could manufacture a "rise" against a snapshot with a larger
    V_end that isn't a real violation. Fix: only compare at V <= that
    curve's own V_end; mark the rest NaN and use NaN-aware min/argmax so
    those points are excluded from the search entirely."""
    knots = np.unique(np.concatenate(V_list))
    Mk = np.array([np.where(knots <= v[-1], np.interp(knots, v, m), np.nan)
                   for v, m in zip(V_list, M_list)])
    running_min = np.fmin.accumulate(Mk, axis=0)   # fmin ignores NaN
    rise = Mk[1:] - running_min[:-1]
    i, k = np.unravel_index(np.nanargmax(rise), rise.shape)
    t2 = i + 1
    t1 = int(np.nanargmin(Mk[:t2, k]))
    return {
        "max_rise": rise[i, k], "t1_index": t1, "t2_index": t2, "V_at_max": knots[k],
        "rise_vs_V": np.nanmax(rise, axis=0), "V_knots": knots,
    }


def add_version(res, name, w, w_unnorm=None):
    N, dE = res["N_E"], res["dE"]
    keep = w > 0
    res[f"dropped_{name}"] = np.sum((N * dE)[~keep])
    w, N, dE = w[keep], N[keep], dE[keep]
    res[f"w_{name}"], res[f"dE_{name}"] = w, dE
    res[f"x_{name}"] = N / w
    res[f"H_{name}"] = h_functions(N, w, dE)
    res[f"V_{name}"], res[f"M_{name}"] = mixing_curve(N, w, dE)
    if w_unnorm is not None:
        res[f"Kun_{name}"] = h_functions(N, w_unnorm[keep], dE)["xlnx"]


def add_curve(res, name, V, M):
    """A version given only by its curve (construction 1, HJ26 sec. 7.5)."""
    res[f"V_{name}"], res[f"M_{name}"] = V, M
    res[f"dropped_{name}"] = 0.0


# ===========================================================================
# Step 5: comparing snapshots
# ===========================================================================
def compare_snapshots(results, version):
    times = np.array([res["time"] for res in results])
    V = [res[f"V_{version}"] for res in results]
    M = [res[f"M_{version}"] for res in results]

    viol_consecutive = np.array([max_excess(V[k], M[k], V[k + 1], M[k + 1])
                                 for k in range(len(results) - 1)])
    viol_vs_initial = np.array([max_excess(V[0], M[0], V[k], M[k])
                                for k in range(1, len(results))])
    allp = largest_rise_all_pairs(V, M)

    V_lo = min(v[v > 0].min() for v in V)
    V_hi = max(v[-1] for v in V)
    V_grid = np.logspace(np.log10(V_lo), np.log10(V_hi), N_V_GRID)
    # [PATCH] Same flat-extrapolation artifact as largest_rise_all_pairs: a
    # snapshot's curve is only defined up to its own V_end, so holding it
    # flat past that point falsely extends it. Mark those points NaN so
    # this grid can be safely reused for any further analysis (e.g.
    # restricting the rise computation to a sub-range of snapshots).
    M_grid = np.array([np.where(V_grid <= v[-1], np.interp(V_grid, v, m), np.nan)
                        for v, m in zip(V, M)])

    out = {
        "version": version, "times": times, "V_grid": V_grid, "M_grid": M_grid,
        "M_tot": np.array([res["M_tot"] for res in results]),
        "M_used": np.array([res["M_used"] for res in results]),
        "M_bound": np.array([res["M_bound"] for res in results]),
        "max_rise_all_pairs": allp["max_rise"],
        "t1_index": allp["t1_index"], "t2_index": allp["t2_index"],
        "t1": times[allp["t1_index"]], "t2": times[allp["t2_index"]],
        "V_at_max_rise": allp["V_at_max"],
        "rise_vs_V": allp["rise_vs_V"], "V_knots": allp["V_knots"],
        "viol_consecutive": viol_consecutive,
        "viol_vs_initial": viol_vs_initial,
        "dropped_mass_frac": np.array([res[f"dropped_{version}"] for res in results]),
        "n_centres": np.array([res["n_centres"] for res in results]),
        "pot_check_median": np.array([res["pot_check"][0] for res in results]),
    }
    if f"w_{version}" in results[0]:
        x0 = results[0][f"x_{version}"]
        phis = np.quantile(x0, [0.1, 0.25, 0.5, 0.75, 0.9])
        out["H_xlnx"] = np.array([res[f"H_{version}"]["xlnx"] for res in results])
        out["H_x2"] = np.array([res[f"H_{version}"]["x2"] for res in results])
        out["phis"] = phis
        out["H_thr"] = np.array([threshold_h(res, version, phis) for res in results])
    if f"Kun_{version}" in results[0]:
        out["K_unnormalised"] = np.array([res[f"Kun_{version}"] for res in results])
    return out


# ===========================================================================
# Per-snapshot analysis (part that does not depend on the choice of g)
# ===========================================================================
def analyse_snapshot_data_general(snap, cache_path=None, k_nn=K_NN, n_bins=N_ENERGY_BINS):
    pos = np.asarray(snap["pos"], dtype=float)
    vel = np.asarray(snap["vel"], dtype=float)
    mass = np.asarray(snap["mass"], dtype=float)
    assert "pot" in snap, "this method requires the real per-particle potential (snap['pot'])"
    phi = np.asarray(snap["pot"], dtype=float)

    # Mass fractions for all counting; physical masses for gravity.
    M_tot = mass.sum()
    mfrac = mass / M_tot                                   # [HJ26 sec. 7.5]

    E = particle_energies(vel, mass, phi)
    bound = E < 0
    used = E < E_MAX                                       # [HJ26 sec. 7.4]
    E_bar, N_E, dE, E_lo, E_hi = energy_distribution(E[used], mfrac[used], n_bins=n_bins)

    # --- potential on the grid (cached: the expensive step) ---------------
    if cache_path and os.path.exists(cache_path):
        c = np.load(cache_path)
        n_centres, pts_w, shell, phi_s = int(c["n_centres"]), c["w_s"], c["shell"], c["phi_s"]
    else:
        centres = potential_centres(pos, mass, phi)
        pts, pts_w, shell = grid_points(centres)
        phi_s = softened_potential(pts, pos, mass)
        n_centres = len(centres)
        if cache_path:
            np.savez(cache_path, n_centres=n_centres, w_s=pts_w, shell=shell,
                     phi_s=phi_s, centres=np.array(centres))
    pot_check = check_potential(pos, mass, phi)

    phi_outer = phi_s[shell == N_SHELLS - 1].min()
    if E_MAX >= phi_outer:
        print(f"    WARNING: Phi < E_MAX reaches beyond R_MAX_GRID "
              f"(min Phi on outer shell = {phi_outer:.4g}); lower E_MAX or raise R_MAX_GRID")

    # --- V(<E): bin edges exactly, plus equal-mass quantiles for constr. 1 -
    E_used = np.sort(E[used])
    E_fine = np.quantile(E_used, np.linspace(0.0, 1.0, N_E_FINE))
    E_eval = np.unique(np.concatenate([E_fine, E_lo, E_hi]))
    V_eval = volume_below(E_eval, phi_s, pts_w)
    psi_bin = np.interp(E_hi, E_eval, V_eval) - np.interp(E_lo, E_eval, V_eval)

    # --- v3 estimator, bin-integrated, for comparison ---------------------
    rho_all = local_density_knn(pos, mass, k=k_nn)
    vol_p = mass / rho_all
    psi_knn_bin = volume_below(E_hi, phi, vol_p) - volume_below(E_lo, phi, vol_p)

    massw_E = massw_pointwise(E_bar, phi, mass)

    # --- construction 1 [HJ26 sec. 7.5] -----------------------------------
    # Thinned to N_E_FINE equal-mass points: a point per particle would make
    # the all-pairs comparison need ~ (snapshots x N) knots per curve.
    # Error between points <= 1/N_E_FINE of the mass. [NUMERICS]
    o = np.argsort(E[used])
    E_s, cm = E[used][o], np.cumsum(mfrac[used][o])
    idx = np.linspace(0, len(E_s) - 1, N_E_FINE).astype(int)
    V_E = np.concatenate([[0.0], np.interp(E_s[idx], E_eval, V_eval)])
    M_E = np.concatenate([[0.0], cm[idx]])

    center = shrinking_sphere_center(pos, mass)
    r = np.linalg.norm(pos - center, axis=1)
    nearest = np.argsort(r)[:N_CENTRAL_PHI]
    return {
        "time": snap.get("time", np.nan),
        "M_tot": M_tot,
        "M_bound": mfrac[bound].sum(),
        "M_used": mfrac[used].sum(),
        "E_bar": E_bar, "dE": dE, "N_E": N_E, "E_lo": E_lo, "E_hi": E_hi,
        "psi_w": psi_bin / dE, "psi_knn_w": psi_knn_bin / dE, "massw_E": massw_E,
        "V_E": V_E, "M_E": M_E,
        "phi_min": phi.min(),
        "phi_center": np.median(phi[nearest]),
        "n_centres": n_centres, "pot_check": pot_check,
    }


def main(folder, param_path=None, n_bins=N_ENERGY_BINS):
    paths = sorted(glob.glob(os.path.join(folder, "output", "snapshot_*"))) or \
        sorted(glob.glob(os.path.join(folder, "snapshot_*")))
    if not paths:
        raise FileNotFoundError(f"No snapshots found in {folder}")

    global SOFTENING
    u, source = resolve_units(folder, param_path)
    G_gadget = gadget_G(u["UNIT_MASS_IN_G"], u["UNIT_LENGTH_IN_CM"],
                        u["UNIT_VELOCITY_IN_CM_PER_S"])
    first = read_gadget_full(paths[0])
    M_unit = M_UNIT if M_UNIT is not None else float(np.sum(first["mass"]))
    L_unit = L_UNIT if L_UNIT is not None else automatic_length_unit(first)
    SOFTENING = u["SOFTENING_GADGET"] / L_unit
    print(f"  units from {source}:")
    print(f"    UnitLength_in_cm = {u['UNIT_LENGTH_IN_CM']:g}, UnitMass_in_g = "
          f"{u['UNIT_MASS_IN_G']:g}, UnitVelocity_in_cm_per_s = "
          f"{u['UNIT_VELOCITY_IN_CM_PER_S']:g}, SofteningHalo = {u['SOFTENING_GADGET']:g}")
    how_L = ("set in Settings" if L_UNIT is not None
             else f"auto: radius holding {L_MASS_FRACTION:g} of the mass in the first snapshot")
    print(f"    G_gadget = {G_gadget:.6g}, M = {M_unit:.6g}, L = {L_unit:.6g} ({how_L}),"
          f" v_unit = {np.sqrt(G_gadget * M_unit / L_unit):.6g}, softening = {SOFTENING:.4g} L")

    tag = os.path.basename(os.path.normpath(folder)) + "_v4"
    out_tag = tag if n_bins == N_ENERGY_BINS else f"{tag}_nbins{n_bins}"
    cache_dir = os.path.join("results", f"cache_{tag}")
    os.makedirs(cache_dir, exist_ok=True)
    # Every setting the grid potential depends on goes into the cache key.
    key = repr((N_SHELLS, N_DIRS, R_MIN_GRID, R_MAX_GRID, N_CENTRE_PARTICLES,
                SECOND_MIN_SEP, LINE_SMOOTH, LINE_BARRIER, N_LINE,
                u["SOFTENING_GADGET"], L_unit, float(M_unit), G_gadget))
    key = hashlib.md5(key.encode()).hexdigest()[:12]

    results = []
    for path in paths:
        base = os.path.basename(path)
        cache = os.path.join(cache_dir, f"{base}_phigrid_{key}.npz")
        snap = to_hj26_units(read_gadget_full(path), L_unit, M_unit, G_gadget)
        res = analyse_snapshot_data_general(snap, cache_path=cache, n_bins=n_bins)
        med, mx = res["pot_check"]
        print(f"  {base}: M_tot = {res['M_tot']:.6g} M  centres = {res['n_centres']}"
              f"  E<E_MAX mass = {res['M_used']:.4f}"
              f"  potential vs GADGET: median {med:.1e}, max {mx:.1e}")
        results.append(res)

    M_tots = np.array([res["M_tot"] for res in results])
    if np.ptp(M_tots) > 1e-10 * M_tots[0]:
        print("  WARNING: total mass changes between snapshots")

    phi0_fixed = min(res["phi_min"] for res in results)
    central = ", ".join("%.4g" % res["phi_center"] for res in results)
    print(f"  Phi_0 (fixed) = {phi0_fixed:.6g}   [diagnostic: median Phi of "
          f"{N_CENTRAL_PHI} central particles per snapshot: {central}]")

    # (label, form, x_c)
    forms = [(f"xc{frac:.3g}", "eq35", frac * abs(phi0_fixed)) for frac in XC_FRACTIONS]
    forms += [(f"C{C:g}", "eq35", C ** (-2.0 / 3.0) * abs(phi0_fixed)) for C in C_G_VALUES]
    forms += [("sqrt", "sqrt", None), ("sq", "sq", None)]

    versions = ["thlb", "thlb_E", "thlb_knn", "massw"]
    for res in results:
        add_version(res, "thlb", res["psi_w"])
        add_curve(res, "thlb_E", res["V_E"], res["M_E"])
        add_version(res, "thlb_knn", res["psi_knn_w"])
        add_version(res, "massw", res["massw_E"])
    for variant in ("fixed", "inst"):
        for label, form, x_c in forms:
            name = f"sh_{variant}_{label}"
            for res in results:
                phi0 = phi0_fixed if variant == "fixed" else res["phi_min"]
                w, G_tot = g_reference(res, phi0, form, x_c)
                add_version(res, name, w, w_unnorm=w * G_tot)
            versions.append(name)

    for version in versions:
        comp = compare_snapshots(results, version)
        comp["phi0_fixed"] = phi0_fixed
        comp["phi0_inst"] = np.array([res["phi_min"] for res in results])
        np.savez(f"results/mixing_{out_tag}_{version}.npz",
                 **{k: v for k, v in comp.items() if k != "version"}, version=comp["version"])
        Vmax = comp["V_knots"][-1]
        if comp["max_rise_all_pairs"] > 0:
            where = (f"  (snap {comp['t1_index']} -> {comp['t2_index']},"
                     f" t = {comp['t1']:.4g} -> {comp['t2']:.4g},"
                     f" V/Vmax = {comp['V_at_max_rise'] / Vmax:.2e})")
        else:
            where = "  (no rise anywhere)"
        print(f"  [{version:>20}] largest rise, all pairs: {comp['max_rise_all_pairs']:.3e}"
              f"{where}"
              f" | consecutive: {comp['viol_consecutive'].max():.3e}"
              f"  vs initial: {comp['viol_vs_initial'].max():.3e}"
              f" | bound mass (frac): {comp['M_bound'][0]:.4f} -> {comp['M_bound'][-1]:.4f}")


if __name__ == "__main__":
    # usage: python mixing_analysis_v4.py <run folder> [<GADGET parameter file>]
    main(sys.argv[1],
         sys.argv[2] if len(sys.argv) > 2 else None,
         int(sys.argv[3]) if len(sys.argv) > 3 else N_ENERGY_BINS)
