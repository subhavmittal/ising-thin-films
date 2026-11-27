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


# ---------------------------------------------------------------------------
# exp23 addition (the code above is a verbatim copy of exp18's module).
#
# Bond-list Swendsen-Wang on the SAME exchange graph as sw_sweep: NN bonds
# between occupied sites, x and z periodic, y (height) open. The box version
# above rebuilds masks over the whole (max_height x L x L) box every sweep,
# most of which is void for a porous film; here the bond list is built once
# per frozen geometry and each sweep touches only the N particles and their
# bonds. The Markov chain is the same (same bonds, same activation
# probability p = 1 - exp(-2J/T) for satisfied bonds, independent +/-1 flip
# per cluster); validate.py checks the bond set against the box version and
# the observables against exact enumeration.
# ---------------------------------------------------------------------------
def build_bond_list(particles, actual_height, L):
    """Return (bi, bj): int arrays of particle-index pairs, one entry per NN
    bond between occupied sites (x, z periodic; y open)."""
    N = len(particles)
    idx = -np.ones((actual_height, L, L), dtype=np.int64)
    idx[particles[:, 0], particles[:, 1], particles[:, 2]] = np.arange(N)
    occ = idx >= 0
    bi, bj = [], []
    for axis in (1, 2):
        nbr = np.roll(idx, -1, axis=axis)
        ok = occ & (nbr >= 0)
        bi.append(idx[ok]); bj.append(nbr[ok])
    if actual_height > 1:
        ok = occ[:-1] & occ[1:]
        bi.append(idx[:-1][ok]); bj.append(idx[1:][ok])
    return np.concatenate(bi), np.concatenate(bj)


def sw_sweep_bonds(spins, bi, bj, p, rng):
    """One SW update of the 1D spin array (length N, values +/-1)."""
    N = spins.size
    act = (spins[bi] == spins[bj]) & (rng.random(bi.size) < p)
    a, b = bi[act], bj[act]
    graph = coo_matrix((np.ones(a.size, dtype=np.uint8), (a, b)), shape=(N, N))
    n_comp, labels = connected_components(graph, directed=False)
    flips = rng.choice(np.array([1, -1], dtype=np.int8), size=n_comp)
    return spins * flips[labels]


def bond_energy(spins, bi, bj, J=1.0):
    return -J * float(np.dot(spins[bi].astype(np.int64), spins[bj]))
