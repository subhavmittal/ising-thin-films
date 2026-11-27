"""
Direct percolation check for the porous fixed-thickness geometries, testing
the mechanism hypothesized (but not confirmed) in README.md for the
critical-thickness finding: does the film fail to form a laterally-
connected (periodic x,z) giant cluster at small mean_height, precluding
long-range order regardless of temperature?

Geometric (spin-independent) NN connectivity -- occupied sites only,
periodic in x,z (matching the actual simulation's boundary conditions,
via np.roll wraparound so genuine periodic-image connectivity is
captured, not just naive within-cell adjacency), open in y. Unlike
sw_cluster_3d_porous.py's bond graph, this does NOT filter by spin
alignment -- it's the physical lattice question (can this geometry
possibly support long-range order at all), not a thermal bond-activation
question.

Reuses the EXACT quenched geometries run_porous.py generated (same
geom_seed spawning order, replayed via recover_mean_height.py's pattern)
so percolation status can be directly correlated with each geometry's
actual measured behavior, not just aggregated by h_nominal.
"""

import csv
import os

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from deposition_3d_multilayer import deposit_multilayer_3d
from run_porous import H_VALUES, L, N_REPLICAS, MASTER_SEED

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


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


def main():
    geom_ss = np.random.SeedSequence(MASTER_SEED + 1)
    geom_seeds_flat = geom_ss.spawn(len(H_VALUES) * N_REPLICAS)

    out_path = os.path.join(DATA_DIR, "percolation_porous.csv")
    geom_idx = 0
    rows_out = []
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["h_nominal", "replica", "N_particles", "actual_height",
                     "mean_height", "giant_fraction", "n_components"])
        for h_nominal in H_VALUES:
            for rep in range(N_REPLICAS):
                geom_seed = geom_seeds_flat[geom_idx]; geom_idx += 1
                geom_rng = np.random.default_rng(geom_seed)
                h, particles, actual_height = deposit_multilayer_3d(L, h_nominal, geom_rng)
                gf, n_comp, N = giant_component_fraction(particles, actual_height, L)
                w.writerow([h_nominal, rep, N, actual_height, float(h.mean()), gf, n_comp])
                rows_out.append((h_nominal, float(h.mean()), gf))

    print(f"{'h_nom':>6} {'mean_height (avg)':>18} {'giant_fraction (mean)':>22} {'(min)':>8}")
    import collections
    by_h = collections.defaultdict(list)
    mh_by_h = collections.defaultdict(list)
    for h_nominal, mh, gf in rows_out:
        by_h[h_nominal].append(gf)
        mh_by_h[h_nominal].append(mh)
    for h in H_VALUES:
        gfs = np.array(by_h[h])
        mhs = np.array(mh_by_h[h])
        print(f"{h:>6} {mhs.mean():>18.2f} {gfs.mean():>22.4f} {gfs.min():>8.4f}")
    print("Written to", out_path)


if __name__ == "__main__":
    main()
