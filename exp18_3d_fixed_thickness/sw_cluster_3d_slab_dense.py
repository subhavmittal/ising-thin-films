"""
Swendsen-Wang for a DENSE (non-disordered) NN 3D slab: periodic in the two
lateral directions (x,z), OPEN in height (y) -- the "Step 1" geometry
skipped earlier in the 3D validation ladder, now needed directly: this is
the correct geometry for a fixed-thickness sweep, since h=1 here is a
genuine 2D Ising monolayer (2 periodic directions), not a degenerate
quasi-1D chain the way exp1's strip was.

Generalizes exp14's fully-periodic dense 3D SW (Step 0) by removing the
periodicity of the y-axis bond only -- same modification exp9 applied to
go from exp2's fully-periodic 2D torus to an open-height 2D strip.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def sw_sweep(s, T, rng, J=1.0, K=1.0):
    Ly, Lx, Lz = s.shape
    N = Ly * Lx * Lz
    idx = np.arange(N).reshape(Ly, Lx, Lz)
    p = 1.0 - np.exp(-2.0 * J / (K * T))

    rows, cols = [], []

    # x bond, periodic
    x_s = np.roll(s, -1, axis=1)
    x_idx = np.roll(idx, -1, axis=1)
    valid = s == x_s
    act = valid & (rng.random(s.shape) < p)
    rows.append(idx[act]); cols.append(x_idx[act])

    # z bond, periodic
    z_s = np.roll(s, -1, axis=2)
    z_idx = np.roll(idx, -1, axis=2)
    valid = s == z_s
    act = valid & (rng.random(s.shape) < p)
    rows.append(idx[act]); cols.append(z_idx[act])

    # y bond, OPEN (no wraparound)
    if Ly > 1:
        top, bot = s[:-1], s[1:]
        top_idx, bot_idx = idx[:-1], idx[1:]
        valid = top == bot
        act = valid & (rng.random(top.shape) < p)
        rows.append(top_idx[act]); cols.append(bot_idx[act])

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    data = np.ones(rows.size, dtype=np.uint8)
    graph = coo_matrix((data, (rows, cols)), shape=(N, N))
    n_comp, labels = connected_components(graph, directed=False)
    flips = rng.choice(np.array([1, -1], dtype=np.int64), size=n_comp)
    return s * flips[labels].reshape(Ly, Lx, Lz)


def calc_magnetization(s):
    return float(np.sum(s))
