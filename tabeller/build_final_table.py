import numpy as np, struct, glob, re, os, csv

G = 43007.1

def read_gadget_snapshot(path):
    with open(path, 'rb') as f:
        f.read(4)
        header = f.read(256)
        npart = struct.unpack('6i', header[0:24])
        mass = struct.unpack('6d', header[24:72])
        f.read(4); f.read(4)
        N = sum(npart)
        pos = np.frombuffer(f.read(N*3*4), dtype=np.float32).reshape(N, 3)
    return npart, mass, pos

def radius_containing_fraction(r, frac):
    return np.sort(r)[int(len(r) * frac)]

def central_potential(r, m, G, eps):
    return -G * m * np.sum(1.0 / np.sqrt(r**2 + eps**2))

equilibrium = {}
with open('results/equilibrium_check.csv') as f:
    for row in csv.DictReader(f):
        equilibrium[(row['family'], float(row['beta']))] = row

pattern = re.compile(r'collapse_(P5|P7|AL|CL03|CL10)_beta([0-9.]+)(?:_N100000)?$')
rows_by_key = {}
realpath_by_key = {}
for folder in sorted(glob.glob('results/collapse_*_beta*')):
    m = pattern.fullmatch(os.path.basename(folder))
    if not m:
        continue
    family, beta_str = m.groups()
    beta = float(beta_str)
    real_path = os.path.realpath(folder)
    key = (family, beta)

    if key in rows_by_key:
        if realpath_by_key[key] == real_path:
            continue
        print(f'ADVARSEL: dobbelt match for {family} beta={beta} ({folder}) - springer over')
        continue

    snaps = sorted(glob.glob(f'{folder}/output/snapshot_*'))
    if len(snaps) < 2:
        continue

    npart0, mass0, pos0 = read_gadget_snapshot(snaps[0])
    ptype = next(i for i, n in enumerate(npart0) if n > 0)
    N, m_per = npart0[ptype], mass0[ptype]
    M_tot = N * m_per
    r0 = np.linalg.norm(pos0, axis=1)
    eps = np.sort(r0)[len(r0)//2] / N**(1/3)

    _, _, pos_final = read_gadget_snapshot(snaps[-1])
    r = np.linalg.norm(pos_final, axis=1)
    R_half = radius_containing_fraction(r, 0.5)
    R_01 = radius_containing_fraction(r, 0.1)
    psi_final = R_half * central_potential(r, m_per, G, eps) / (G * M_tot)
    ratio_final = R_half / R_01

    if key in equilibrium:
        eq = equilibrium[key]
        psi, ratio = float(eq['psi_mean_last25pct']), float(eq['ratio_final'])
        status = 'PLATEAU' if eq['plateaued'] == 'True' else 'STADIG DRIFT'
    else:
        psi, ratio, status = psi_final, ratio_final, 'KORT KOERSEL (ikke t_cr-tjekket)'

    rows_by_key[key] = dict(family=family, beta=beta, psi=psi, ratio=ratio, status=status)
    realpath_by_key[key] = real_path

rows = sorted(rows_by_key.values(), key=lambda r: (r['family'], r['beta']))
with open('results/summary_table_final.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['family', 'beta', 'psi', 'ratio', 'status'])
    w.writeheader(); w.writerows(rows)

for r in rows:
    print(f"{r['family']:4s} beta={r['beta']:<5} psi={r['psi']:7.3f}  ratio={r['ratio']:5.2f}  [{r['status']}]")
print('\nGemt: results/summary_table_final.csv')
