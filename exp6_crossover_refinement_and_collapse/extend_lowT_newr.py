"""
Follow-up to study_refinement.py: r=0.2, 0.25, 0.3 all came back with their
susceptibility maximum sitting at the T-grid boundary (T=0.2) across every
L -- the same edge-artifact signature exp5 first got fooled by at r=0.125,
before extend_r0125_lowT.py showed it was genuine (chi keeps rising smoothly
to T=0.02 with no interior peak, matching the exact 1D chain's T_c=0). This
script runs the identical check for r=0.2, 0.25, 0.3: extend T down to 0.02
to see whether a real interior peak was hiding just below the original
T=0.2 floor, or whether these three intermediate r's are genuinely
strip-like (no transition) too -- which would mean exp5's crossover
boundary sits closer to r=0.5 than a smooth 0.125-to-0.5 gradient would
suggest.

Reuses the EXACT SAME deposition geometries as study_refinement.py, by
replaying its geom_ss = SeedSequence(MASTER_SEED) spawn call in the same
(r major, L, replica) order and indexing into the sub-range each r
consumed -- deterministic given the same consumption order (same convention
exp5's extend_r0125_lowT.py used). Fresh MC (thermal) seeds are used for
the new T grid since those were never tied to a specific T value.
"""

import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from study_refinement import L_VALUES, N_REPLICAS, MASTER_SEED, R_VALUES, run_unit

T_LOW_VALUES = np.array([0.02, 0.04, 0.07, 0.11, 0.16])

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def main():
    geom_ss = np.random.SeedSequence(MASTER_SEED)
    all_geom_seeds = geom_ss.spawn(len(R_VALUES) * len(L_VALUES) * N_REPLICAS)

    mc_ss = np.random.SeedSequence(MASTER_SEED + 100)
    mc_seeds_flat = mc_ss.spawn(len(R_VALUES) * len(L_VALUES) * N_REPLICAS * len(T_LOW_VALUES))

    units = []
    geom_idx = 0
    mc_idx = 0
    for r_i, r in enumerate(R_VALUES):
        for L in L_VALUES:
            for rep in range(N_REPLICAS):
                geom_seed = all_geom_seeds[geom_idx]
                geom_idx += 1
                mc_seeds = mc_seeds_flat[mc_idx:mc_idx + len(T_LOW_VALUES)]
                mc_idx += len(T_LOW_VALUES)
                units.append((r, L, rep, geom_seed, mc_seeds, T_LOW_VALUES))

    out_path = os.path.join(DATA_DIR, "raw_results_lowT_newr.csv")
    done = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["r", "L", "T", "replica", "N_particles", "actual_height", "avg_E", "avg_M",
                    "avg_E2", "avg_M2", "specific_heat", "susceptibility"])
        with ProcessPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(run_unit, *unit): unit for unit in units}
            for fut in as_completed(futures):
                r, L, rep, *_ = futures[fut]
                rows = fut.result()
                w.writerows(rows)
                f.flush()
                done += 1
                print(f"[{done}/{len(units)}] r={r} L={L} rep={rep} done")
    print(f"Done. Low-T results for r=0.2,0.25,0.3 written to {out_path}")


if __name__ == "__main__":
    main()
