"""
Swendsen-Wang cluster updates for a dense NN simple-cubic Ising lattice,
periodic in all three directions -- the 3D analog of
exp2_2D_finite_size_scaling's dense periodic-torus SW code and
exp9_clean_rectangular_strip_control's NN sw_sweep, extended from 2 bond
directions to 3.

Bond convention: +x, +y, +z (each counted once per bond via a forward
np.roll), all periodic (full torus -- no film geometry yet, this is Step 0
of the 3D validation ladder, pure bulk finite-size scaling against the
literature 3D Ising universality class before any slab/growth geometry is
introduced). Standard Fortuin-Kasteleyn: activate a bond between aligned
neighbors with probability 1-exp(-2J/KT); connected_components via a
whole-lattice sparse graph (same tool as exp2/6/7/9); flip each cluster
independently with probability 1/2.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def sw_sweep(s, T, rng, J=1.0, K=1.0):
    L = s.shape[0]
    N = L ** 3
    p = 1.0 - np.exp(-2.0 * J / (K * T))
    idx = np.arange(N).reshape(L, L, L)

    rows, cols = [], []
    for axis in (0, 1, 2):
        nbr_s = np.roll(s, -1, axis=axis)
        nbr_idx = np.roll(idx, -1, axis=axis)
        aligned = s == nbr_s
        activate = aligned & (rng.random(s.shape) < p)
        rows.append(idx[activate])
        cols.append(nbr_idx[activate])

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    data = np.ones(rows.size, dtype=np.uint8)
    graph = coo_matrix((data, (rows, cols)), shape=(N, N))
    n_comp, labels = connected_components(graph, directed=False)
    flips = rng.choice(np.array([1, -1], dtype=np.int64), size=n_comp)
    return s * flips[labels].reshape(L, L, L)


def calc_energy(s, J=1.0):
    e = 0.0
    for axis in (0, 1, 2):
        e += np.sum(s * np.roll(s, -1, axis=axis))
    return -J * e


def calc_magnetization(s):
    return float(np.sum(s))
