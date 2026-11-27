"""
Swendsen-Wang (Fortuin-Kasteleyn) cluster updates for the disordered NNN
lattice built by ballistic deposition. Occupied sites only form graph
nodes/bonds; voids simply contribute no bonds -- exactly equivalent to
J_ij=0 there, the same convention as ising_mc.py's energy/Metropolis code.

Why this exists: burnin_probe.py showed Metropolis has a genuine
equilibration failure (energy still steadily drifting after 4000 sweeps)
at low T for taller films (L=128, r=2) -- curvature-driven domain
coarsening from a random initial spin configuration is slow, and gets
slower with system size, unlike Experiments 1/4's smaller/sparser systems.
SW flips whole clusters in one move and doesn't suffer from this local
coarsening bottleneck.

Bond convention matches ising_mc.calc_energy exactly (each bond counted
once): right (periodic in x), down, down-left, down-right (open in y --
only present when row+1 < Ly). A bond is only ever a candidate between two
OCCUPIED sites; for a candidate bond, activate with probability
1-exp(-2J/(K T)) if the two spins already agree (standard FK/SW for the
B=0 ferromagnetic Ising model: only satisfied bonds can ever be frozen).
Cluster connectivity is found via scipy.sparse.csgraph.connected_components
on the resulting bond graph (the same tool Experiment 2 used for SW on the
dense lattice, and this project's Step 0 percolation check used for
periodic-lateral spanning clusters); each cluster is flipped independently
with probability 1/2. Void sites are included as graph nodes for indexing
convenience but always end up singleton clusters (no bonds touch them) and
are never actually flipped (spin 0 * -1 = 0), so no separate occupancy mask
is needed when applying the flip.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def sw_sweep(s, T, rng, J=1.0, K=1.0):
    Ly, Lx = s.shape
    occ = s != 0
    idx = np.arange(Ly * Lx).reshape(Ly, Lx)
    p_add = 1.0 - np.exp(-2.0 * J / (K * T))

    rows, cols = [], []

    # right bond, periodic in x
    right_s = np.roll(s, -1, axis=1)
    right_occ = np.roll(occ, -1, axis=1)
    right_idx = np.roll(idx, -1, axis=1)
    valid = occ & right_occ & (s == right_s)
    activate = valid & (rng.random((Ly, Lx)) < p_add)
    rows.append(idx[activate])
    cols.append(right_idx[activate])

    if Ly > 1:
        # down, down-left, down-right bonds, open in y (row -> row+1 only)
        top, top_occ, top_idx = s[:-1, :], occ[:-1, :], idx[:-1, :]
        down, down_occ, down_idx = s[1:, :], occ[1:, :], idx[1:, :]
        down_p = np.roll(down, -1, axis=1)
        down_p_occ = np.roll(down_occ, -1, axis=1)
        down_p_idx = np.roll(down_idx, -1, axis=1)
        down_m = np.roll(down, 1, axis=1)
        down_m_occ = np.roll(down_occ, 1, axis=1)
        down_m_idx = np.roll(down_idx, 1, axis=1)

        for nb_s, nb_occ, nb_idx in [(down, down_occ, down_idx),
                                      (down_p, down_p_occ, down_p_idx),
                                      (down_m, down_m_occ, down_m_idx)]:
            valid = top_occ & nb_occ & (top == nb_s)
            activate = valid & (rng.random(top.shape) < p_add)
            rows.append(top_idx[activate])
            cols.append(nb_idx[activate])

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    n = Ly * Lx
    data = np.ones(len(rows), dtype=bool)
    graph = coo_matrix(
        (np.concatenate([data, data]),
         (np.concatenate([rows, cols]), np.concatenate([cols, rows]))),
        shape=(n, n),
    )
    n_components, labels = connected_components(graph, directed=False)

    flips = rng.random(n_components) < 0.5
    flip_per_site = flips[labels].reshape(Ly, Lx)
    return np.where(flip_per_site, -s, s)
