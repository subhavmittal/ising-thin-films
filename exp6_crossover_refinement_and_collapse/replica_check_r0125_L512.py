"""
Extension of replica_check_r0125.py to L=512: does r=0.125's fast-growing
interior susceptibility peak (chi=126.9+/-8.6 at L=128, T=1.0; chi=438.6+/-19.8
at L=256, T~1.2; 2-point growth exponent ~1.79 between them) keep growing at
this rate, or start to level off? Same setup (30 replicas, same T grid) as
the L=128/256 check for direct comparability -- N=32768 at r=0.125, L=512
(4x L=256's particle count).
"""

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from study_refinement import run_unit

R = 0.125
L = 512
T_VALUES = np.concatenate([
    [0.02, 0.04, 0.07, 0.11, 0.16, 0.20],
    np.linspace(0.4, 3.0, 14),
])
N_REPLICAS = 30
MASTER_SEED = 20260811

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    metadata = dict(
        r=R, L=L, T_VALUES=T_VALUES.tolist(),
        N_REPLICAS=N_REPLICAS, MASTER_SEED=MASTER_SEED,
        purpose="L=512 extension of replica_check_r0125.py: does r=0.125's "
                "fast-growing interior peak (exponent ~1.79 between L=128,256) "
                "persist or level off?",
    )
    with open(os.path.join(DATA_DIR, "metadata_replica_check_r0125_L512.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    geom_ss = np.random.SeedSequence(MASTER_SEED)
    geom_seeds = geom_ss.spawn(N_REPLICAS)
    mc_ss = np.random.SeedSequence(MASTER_SEED + 1)
    mc_seeds_flat = mc_ss.spawn(N_REPLICAS * len(T_VALUES))

    units = []
    mc_idx = 0
    for rep in range(N_REPLICAS):
        geom_seed = geom_seeds[rep]
        mc_seeds = mc_seeds_flat[mc_idx:mc_idx + len(T_VALUES)]
        mc_idx += len(T_VALUES)
        units.append((R, L, rep, geom_seed, mc_seeds, T_VALUES))

    out_path = os.path.join(DATA_DIR, "raw_results_replica_check_r0125_L512.csv")
    t_start = time.time()
    done = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["r", "L", "T", "replica", "N_particles", "actual_height", "avg_E", "avg_M",
                    "avg_E2", "avg_M2", "specific_heat", "susceptibility"])
        with ProcessPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(run_unit, *unit): unit for unit in units}
            for fut in as_completed(futures):
                r, L_, rep, *_ = futures[fut]
                rows = fut.result()
                w.writerows(rows)
                f.flush()
                done += 1
                elapsed = time.time() - t_start
                rate = done / elapsed
                eta = (len(units) - done) / rate
                print(f"[{done}/{len(units)}] L={L_} rep={rep} done "
                      f"elapsed={elapsed:.0f}s eta={eta:.0f}s")
    print(f"Done. L=512 results written to {out_path}")


if __name__ == "__main__":
    main()
