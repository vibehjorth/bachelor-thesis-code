"""
gadget_io.py

Minimal reader for GADGET-2 binary snapshots (format 1, no block-ID
tags), extending the proven read_gadget_positions() from
density_profile.py to also read velocities and time, and to return
the dict shape mixing_analysis.py expects.

Only the Halo particle type (GADGET-2 type index 1) is returned --
every particle in these collapse runs is type 1, matching the
offsets[1]:offsets[2] convention already used in density_profile.py.

No POT block is read: this local build has OUTPUTPOTENTIAL commented
out in the Makefile, so mixing_analysis.py's potential_per_particle()
will correctly fall back to the spherical approximation.
"""
import struct
import numpy as np


def read_gadget_full(filename):
    with open(filename, 'rb') as f:
        block_size = struct.unpack('i', f.read(4))[0]
        header_bytes = f.read(block_size)
        f.read(4)

        npart = struct.unpack('6i', header_bytes[0:24])
        mass_header = struct.unpack('6d', header_bytes[24:72])
        time = struct.unpack('d', header_bytes[72:80])[0]
        n_total = sum(npart)

        block_size = struct.unpack('i', f.read(4))[0]
        pos_data = f.read(block_size)
        pos = np.frombuffer(pos_data, dtype=np.float32).reshape(n_total, 3)
        f.read(4)

        block_size = struct.unpack('i', f.read(4))[0]
        vel_data = f.read(block_size)
        vel = np.frombuffer(vel_data, dtype=np.float32).reshape(n_total, 3)
        f.read(4)

        # ID block -- always present (independent of OUTPUTPOTENTIAL),
        # consumed here but not needed downstream.
        pot = None
        size_bytes = f.read(4)
        if len(size_bytes) == 4:
            block_size = struct.unpack('i', size_bytes)[0]
            f.read(block_size)
            f.read(4)

            # POT block -- only present if GADGET-2 was compiled with
            # OUTPUTPOTENTIAL (e.g. the potcheck run). Absent for older
            # runs -- falls back to None gracefully in that case.
            size_bytes = f.read(4)
            if len(size_bytes) == 4:
                block_size = struct.unpack('i', size_bytes)[0]
                pot_data = f.read(block_size)
                if len(pot_data) == block_size and block_size == n_total * 4:
                    pot = np.frombuffer(pot_data, dtype=np.float32).astype(np.float64)
                f.read(4)

    offsets = np.cumsum([0] + list(npart))
    lo, hi = offsets[1], offsets[2]

    pos_halo = pos[lo:hi].astype(np.float64)
    vel_halo = vel[lo:hi].astype(np.float64)
    mass_halo = np.full(hi - lo, mass_header[1], dtype=np.float64)

    out = {
        "pos": pos_halo,
        "vel": vel_halo,
        "mass": mass_halo,
        "time": time,
    }
    if pot is not None:
        out["pot"] = pot[lo:hi]
    return out
