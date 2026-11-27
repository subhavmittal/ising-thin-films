"""
Multilayer ballistic-deposition geometry for Experiment 5, generalizing
Experiment 4's single-layer deposit_monolayer
(exp4_ballistic_monolayer_ising_finitesize/deposition_ising.py) to
n_layers > 1, matching isingNNNfractal_openBC_phasetransition.py's
row-based convention (each layer = L deposition attempts). Same lateral-
sticking rule as Experiments 3-4: h[site] = max(h[site]+1, h[left], h[right]).
"""

import numpy as np


def deposit_multilayer(L, n_layers, rng):
    """n_layers deposition rows (n_layers*L total attempts). Returns the
    final height profile h, an (n_layers*L, 2) array of (row, col) landing
    positions in deposition order, and the actual max height reached."""
    h = np.zeros(L, dtype=np.int64)
    n_particles = n_layers * L
    particles = np.zeros((n_particles, 2), dtype=np.int64)
    idx = 0
    for _ in range(n_layers):
        for _ in range(L):
            site = int(rng.integers(0, L))
            h[site] = max(h[site] + 1, h[(site + 1) % L], h[(site - 1) % L])
            particles[idx] = (h[site] - 1, site)
            idx += 1
    actual_height = int(h.max())
    return h, particles, actual_height


def occupancy_grid(particles, actual_height, L):
    """Boolean (actual_height, L) grid: True at each deposited particle
    location, False at voids/overhangs and unfilled space above the surface."""
    occ = np.zeros((actual_height, L), dtype=bool)
    occ[particles[:, 0], particles[:, 1]] = True
    return occ
