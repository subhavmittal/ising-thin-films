"""
Swendsen-Wang cluster updates for a disordered 3D NN lattice built by 3D
ballistic deposition -- combines exp14's dense 3D NN bond structure
(x,y,z bonds, periodic laterally) with exp11's void-aware masking pattern
(bonds only between occupied same-sign sites; voids act as J_ij=0),
generalized from exp11's disordered-2D-NNN case to disordered-3D-NN: axis
0 = y (height, OPEN -- no wraparound, matching the film's growth
direction), axes 1,2 = x,z (lateral, PERIODIC).

NN only (not the project's usual 2D NNN king-move) -- matches exp14 Step
0's validated interaction range, consistent with exp13's finding that
interaction range is a secondary effect compared to disorder, and avoids
the complexity of a 26-neighbor 3D NNN generalization for this first pass.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def sw_sweep(s, T, rng, J=1.0, K=1.0):
    Ly, Lx, Lz = s.shape
    N = Ly * Lx * Lz
    occ = s != 0
    idx = np.arange(N).reshape(Ly, Lx, Lz)
    p = 1.0 - np.exp(-2.0 * J / (K * T))

    rows, cols = [], []

    # x bond, periodic (lateral)
    x_s = np.roll(s, -1, axis=1)
    x_occ = np.roll(occ, -1, axis=1)
    x_idx = np.roll(idx, -1, axis=1)
    valid = occ & x_occ & (s == x_s)
    act = valid & (rng.random(s.shape) < p)
    rows.append(idx[act]); cols.append(x_idx[act])

    # z bond, periodic (lateral)
    z_s = np.roll(s, -1, axis=2)
    z_occ = np.roll(occ, -1, axis=2)
    z_idx = np.roll(idx, -1, axis=2)
    valid = occ & z_occ & (s == z_s)
    act = valid & (rng.random(s.shape) < p)
    rows.append(idx[act]); cols.append(z_idx[act])

    # y bond, open (height -- no wraparound)
    if Ly > 1:
        top, bot = s[:-1], s[1:]
        top_occ, bot_occ = occ[:-1], occ[1:]
        top_idx, bot_idx = idx[:-1], idx[1:]
        valid = top_occ & bot_occ & (top == bot)
        act = valid & (rng.random(top.shape) < p)
        rows.append(top_idx[act]); cols.append(bot_idx[act])

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    data = np.ones(rows.size, dtype=np.uint8)
    graph = coo_matrix((data, (rows, cols)), shape=(N, N))
    n_comp, labels = connected_components(graph, directed=False)
    flips = rng.choice(np.array([1, -1], dtype=np.int64), size=n_comp)
    return s * flips[labels].reshape(Ly, Lx, Lz)


def calc_energy(s, J=1.0):
    occ = s != 0
    e = 0.0
    for axis in (1, 2):  # periodic lateral bonds
        nbr_s = np.roll(s, -1, axis=axis)
        nbr_occ = np.roll(occ, -1, axis=axis)
        e += np.sum(np.where(occ & nbr_occ, s * nbr_s, 0))
    if s.shape[0] > 1:  # open height bond
        e += np.sum(np.where(occ[:-1] & occ[1:], s[:-1] * s[1:], 0))
    return -J * e
