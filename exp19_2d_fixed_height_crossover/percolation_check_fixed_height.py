"""
Experiment 19, Step 0: percolation check for FIXED nominal height films.

Motivation (see conversation / README.md): exp4 showed a monolayer
(n_layers=1, height~O(1)) never shows a transition as L->infinity -- but
that's guaranteed on theoretical grounds alone (the strip theorem: any
FIXED finite height, periodic-lateral / open-height geometry has T_c=0 as
L->infinity, same reasoning as exp1's exact 1D chain). The open question
this experiment asks is whether a somewhat taller but still FIXED height
(2-10 layers, not scaled with L the way exp5-exp10's r=height/L was)
shows a *transient* apparent-2D-like susceptibility peak at intermediate L
before the mathematically guaranteed eventual turnover -- and whether that
transient window is governed by percolation, mirroring exp18's confirmed
3D fixed-thickness finding (a genuine percolation-driven critical
thickness there, NOT covered by the strip theorem since exp18's geometry
grows a full 2D lateral cross-section).

Unlike exp18's 3D check (periodic in x AND z, open in y -- NOT covered by
the strip theorem), this 2D geometry (periodic in x only, open in y) IS
covered by the strip theorem, so percolation here can only ever gate
whether a transient apparent-2D peak appears at intermediate L, not
whether a genuine T_c>0 transition exists asymptotically. Still a
necessary condition worth checking directly, since exp5's Part B already
established that voids/overhangs can break the exchange-coupling graph.

Metric: giant-component fraction of the ACTUAL NNN exchange-coupling graph
(same edge set as sw_cluster.py: right periodic-in-x, down, down-left,
down-right open-in-y -- i.e. the real bond graph the SW/Metropolis
dynamics run on, not a generic king-move proxy), tracked across L at each
FIXED h. A giant fraction that stays roughly constant (or grows) as L
increases indicates a percolating (system-spanning-capable) cluster
exists at that h; a giant fraction that shrinks toward 0 (e.g. ~1/L or
~log(L)/L) indicates the film stays fragmented into disconnected finite
clusters at that h, in which case no interior susceptibility peak should
ever appear at any L (same flat signature as exp4's monolayer).
"""

import csv
import os

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from deposition_multilayer import deposit_multilayer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

H_VALUES = [2, 3, 4, 6, 8, 10]
L_VALUES = [32, 64, 128, 256, 512]
N_REPLICAS = 50
MASTER_SEED = 20260821


def giant_component_fraction(particles, actual_height, L):
    """Largest connected component's particle count / total occupied
    particles, using the EXACT NNN exchange-coupling bond graph
    (right periodic-in-x, down/down-left/down-right open-in-y -- same
    edge enumeration as sw_cluster.py, just without thermal/spin
    filtering: every occupied-occupied bond counts, matching exp5 Part B's
    'necessary condition' framing)."""
    occ = np.zeros((actual_height, L), dtype=bool)
    occ[particles[:, 0], particles[:, 1]] = True
    idx = -np.ones((actual_height, L), dtype=np.int64)
    idx[occ] = np.arange(occ.sum())
    N = int(occ.sum())

    rows, cols = [], []

    right_occ = np.roll(occ, -1, axis=1)
    right_idx = np.roll(idx, -1, axis=1)
    valid = occ & right_occ
    rows.append(idx[valid]); cols.append(right_idx[valid])

    if actual_height > 1:
        top_occ, bot_occ = occ[:-1, :], occ[1:, :]
        top_idx, bot_idx = idx[:-1, :], idx[1:, :]
        bot_p_occ = np.roll(bot_occ, -1, axis=1)
        bot_p_idx = np.roll(bot_idx, -1, axis=1)
        bot_m_occ = np.roll(bot_occ, 1, axis=1)
        bot_m_idx = np.roll(bot_idx, 1, axis=1)
        for nb_occ, nb_idx in [(bot_occ, bot_idx), (bot_p_occ, bot_p_idx), (bot_m_occ, bot_m_idx)]:
            valid = top_occ & nb_occ
            rows.append(top_idx[valid]); cols.append(nb_idx[valid])

    rows = np.concatenate(rows); cols = np.concatenate(cols)
    data = np.ones(rows.size, dtype=np.uint8)
    graph = coo_matrix((data, (rows, cols)), shape=(N, N))
    n_comp, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    return sizes.max() / N, n_comp, N


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    geom_ss = np.random.SeedSequence(MASTER_SEED)
    geom_seeds_flat = geom_ss.spawn(len(H_VALUES) * len(L_VALUES) * N_REPLICAS)

    out_path = os.path.join(DATA_DIR, "percolation_fixed_height.csv")
    idx = 0
    rows_out = []
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["h_nominal", "L", "replica", "N_particles", "actual_height",
                    "mean_height", "giant_fraction", "n_components"])
        for h in H_VALUES:
            for L in L_VALUES:
                for rep in range(N_REPLICAS):
                    seed = geom_seeds_flat[idx]; idx += 1
                    rng = np.random.default_rng(seed)
                    hh, particles, actual_height = deposit_multilayer(L, h, rng)
                    gf, n_comp, N = giant_component_fraction(particles, actual_height, L)
                    w.writerow([h, L, rep, N, actual_height, float(hh.mean()), gf, n_comp])
                    rows_out.append((h, L, float(hh.mean()), gf))
                print(f"h={h} L={L} done", flush=True)

    print(f"\n{'h_nom':>6} {'L':>6} {'mean_height':>12} {'giant_frac(mean)':>18} {'(min)':>8}")
    import collections
    by_hl_gf = collections.defaultdict(list)
    by_hl_mh = collections.defaultdict(list)
    for h, L, mh, gf in rows_out:
        by_hl_gf[(h, L)].append(gf)
        by_hl_mh[(h, L)].append(mh)
    for h in H_VALUES:
        for L in L_VALUES:
            gfs = np.array(by_hl_gf[(h, L)])
            mhs = np.array(by_hl_mh[(h, L)])
            print(f"{h:>6} {L:>6} {mhs.mean():>12.2f} {gfs.mean():>18.4f} {gfs.min():>8.4f}")
    print("\nWritten to", out_path)


if __name__ == "__main__":
    main()
