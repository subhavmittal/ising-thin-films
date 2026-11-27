"""
exp23 copy of exp18's percolation_check_3d.py. giant_component_fraction()
below is VERBATIM from exp18; exp18's main() (which imported run_porous.py
to replay exp18's seeds) is removed because exp23's run scripts call the
function directly on each geometry they simulate.

exp23 addition: fragment_stats(), which also returns the finite-fragment
second moment S' = sum_{non-largest} s^2 / N (exp20's primary observable,
the low-T Curie amplitude of the fragments) and sum_all s^2 / N.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def giant_component_fraction(particles, actual_height, L):
    """Largest connected component's particle count / total occupied
    particles, using NN periodic-lateral/open-height geometric adjacency
    (no spin filtering)."""
    occ = np.zeros((actual_height, L, L), dtype=bool)
    occ[particles[:, 0], particles[:, 1], particles[:, 2]] = True
    idx = -np.ones((actual_height, L, L), dtype=np.int64)
    idx[occ] = np.arange(occ.sum())
    N = occ.sum()

    rows, cols = [], []
    for axis in (1, 2):  # x, z: periodic lateral
        nbr_occ = np.roll(occ, -1, axis=axis)
        nbr_idx = np.roll(idx, -1, axis=axis)
        valid = occ & nbr_occ
        rows.append(idx[valid]); cols.append(nbr_idx[valid])
    if actual_height > 1:  # y: open height
        top_occ, bot_occ = occ[:-1], occ[1:]
        top_idx, bot_idx = idx[:-1], idx[1:]
        valid = top_occ & bot_occ
        rows.append(top_idx[valid]); cols.append(bot_idx[valid])

    rows = np.concatenate(rows); cols = np.concatenate(cols)
    data = np.ones(rows.size, dtype=np.uint8)
    graph = coo_matrix((data, (rows, cols)), shape=(N, N))
    n_comp, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    return sizes.max() / N, n_comp, N


def fragment_stats(N, bi, bj):
    """Cluster statistics of the geometric exchange graph given its bond
    list (same graph as giant_component_fraction). Returns dict with
    giant_fraction, n_components, S_prime, sum_s2_over_N."""
    g = coo_matrix((np.ones(bi.size, dtype=np.uint8), (bi, bj)), shape=(N, N))
    n_comp, labels = connected_components(g, directed=False)
    sizes = np.bincount(labels).astype(np.float64)
    smax = sizes.max()
    s2 = float((sizes ** 2).sum())
    return dict(giant_fraction=smax / N, n_components=int(n_comp),
                S_prime=(s2 - smax ** 2) / N, sum_s2_over_N=s2 / N)
