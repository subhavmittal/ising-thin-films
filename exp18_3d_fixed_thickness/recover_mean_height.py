"""
Recovers mean_height (and std_h) per (h_nominal, replica) for the porous
run, without rerunning any Monte Carlo -- geometry generation is cheap
and fully determined by geom_seed, so this just replays run_porous.py's
exact SeedSequence spawning order and records h.mean()/h.std() from each
resulting deposition.

Needed because run_porous.py only logged `actual_height = h.max()` (the
single tallest column, dominated by roughness outliers) -- the correct
"typical thickness" classification is h.mean() (average column height
across the L*L lateral footprint), per the discussion that caught this:
using max height systematically overstates and mis-characterizes typical
film thickness, especially given exp15/exp16 already documented this
specific growth rule produces large height overshoot/roughness.
"""

import csv
import os

import numpy as np

from deposition_3d_multilayer import deposit_multilayer_3d
from run_porous import H_VALUES, L, N_REPLICAS, MASTER_SEED

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def main():
    geom_ss = np.random.SeedSequence(MASTER_SEED + 1)
    geom_seeds_flat = geom_ss.spawn(len(H_VALUES) * N_REPLICAS)

    out_path = os.path.join(DATA_DIR, "mean_height_porous.csv")
    geom_idx = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["h_nominal", "replica", "N_particles", "actual_height",
                     "mean_height", "std_h"])
        for h_nominal in H_VALUES:
            for rep in range(N_REPLICAS):
                geom_seed = geom_seeds_flat[geom_idx]; geom_idx += 1
                geom_rng = np.random.default_rng(geom_seed)
                h, particles, actual_height = deposit_multilayer_3d(L, h_nominal, geom_rng)
                w.writerow([h_nominal, rep, len(particles), actual_height,
                            float(h.mean()), float(h.std())])
    print("Written to", out_path)


if __name__ == "__main__":
    main()
