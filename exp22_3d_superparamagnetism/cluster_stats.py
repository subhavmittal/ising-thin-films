"""
Cluster statistics of a film's exchange graph (exp20).

Bond graph = nearest-neighbour bonds between occupied sites, lateral (x, z)
periodic and height (y) open: the same edge set as sw_cluster_3d_porous.py and
exp18's percolation_check_3d.py. The non-magnetic substrate is not a site.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

N_BINS = 40  # log2 size bins: bin k holds sizes in [2^k, 2^(k+1))


def cluster_sizes(occ):
    """Sizes of all connected clusters of occupied sites in occ[y, x, z]."""
    N = int(occ.sum())
    if N == 0:
        return np.zeros(0, dtype=np.int64)
    idx = -np.ones(occ.shape, dtype=np.int64)
    idx[occ] = np.arange(N)
    rows, cols = [], []
    for axis in (1, 2):                      # lateral, periodic
        nbr_occ = np.roll(occ, -1, axis=axis)
        nbr_idx = np.roll(idx, -1, axis=axis)
        valid = occ & nbr_occ
        rows.append(idx[valid]); cols.append(nbr_idx[valid])
    if occ.shape[0] > 1:                     # height, open
        valid = occ[:-1] & occ[1:]
        rows.append(idx[:-1][valid]); cols.append(idx[1:][valid])
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    graph = coo_matrix((np.ones(rows.size, dtype=np.uint8), (rows, cols)), shape=(N, N))
    _, labels = connected_components(graph, directed=False)
    return np.bincount(labels)


def film_stats(occ, h, L):
    """Observables for one film (see README)."""
    sizes = cluster_sizes(occ)
    N = int(sizes.sum())
    s2 = sizes.astype(np.float64) ** 2
    smax = int(sizes.max()) if N else 0
    s2nd = int(np.partition(sizes, -2)[-2]) if len(sizes) > 1 else 0
    mean_h = float(h.mean())
    density = N / (L * L * mean_h) if mean_h > 0 else 0.0
    hist = np.bincount(np.floor(np.log2(sizes)).astype(int), minlength=N_BINS)[:N_BINS] if N else np.zeros(N_BINS, int)
    return dict(
        N=N,
        mean_height=mean_h,
        max_height=int(h.max()),
        density=density,
        porosity=1.0 - density,
        P=smax / N if N else 0.0,
        S_prime=(s2.sum() - smax ** 2) / N if N else 0.0,
        sum_s2_over_N=s2.sum() / N if N else 0.0,
        clusters_per_site=len(sizes) / (L * L),
        s2_over_s1=s2nd / smax if smax else 0.0,
    ), hist
