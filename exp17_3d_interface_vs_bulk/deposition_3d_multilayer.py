"""
3D (2+1D) multilayer ballistic-deposition geometry for Step 3 -- combines
exp15's validated 3D lateral-sticking rule (4-neighbor von Neumann,
periodic in both lateral directions) with exp5's multilayer/particle-
tracking convention (n_layers*L*L total deposition attempts, recording
each particle's (y,x,z) landing position for the resulting porous 3D
occupancy), generalizing deposition_multilayer.py from 2D to 3D exactly
the way exp15 generalized deposition.py's growth rule.
"""

import numpy as np


def deposit_multilayer_3d(L, n_layers, rng):
    """n_layers deposition layers (n_layers*L*L total attempts). Returns
    the final height profile h[L,L], an (n_layers*L*L, 3) array of
    (y, x, z) landing positions in deposition order, and the actual max
    height reached."""
    h = np.zeros((L, L), dtype=np.int64)
    n_particles = n_layers * L * L
    particles = np.zeros((n_particles, 3), dtype=np.int64)
    idx = 0
    for _ in range(n_layers):
        xs = rng.integers(0, L, size=L * L)
        zs = rng.integers(0, L, size=L * L)
        for x, z in zip(xs, zs):
            h[x, z] = max(
                h[x, z] + 1,
                h[(x + 1) % L, z], h[(x - 1) % L, z],
                h[x, (z + 1) % L], h[x, (z - 1) % L],
            )
            particles[idx] = (h[x, z] - 1, x, z)
            idx += 1
    actual_height = int(h.max())
    return h, particles, actual_height


def assign_spins_3d(particles, actual_height, L, rng):
    s = np.zeros((actual_height, L, L), dtype=np.int64)
    spins = rng.choice(np.array([-1, 1], dtype=np.int64), size=len(particles))
    s[particles[:, 0], particles[:, 1], particles[:, 2]] = spins
    return s


def calc_magnetization(s):
    return float(np.sum(s))
