"""
Follow-up to exp6's peak-detection-pitfall discussion: r=0.125, L=128 showed
a non-monotonic wobble in susceptibility around T~0.9 (chi=157+/-50 vs.
neighbors 85.6+/-45.5 and 134.8+/-13.7) that failed the significance test in
quadratic_peak (candidate peak's 1-sigma lower bound didn't clear the T=0.5
boundary point's 1-sigma upper bound) -- but L=64's data at the same r is
unambiguously monotonic with much tighter error bars, so it's genuinely
unclear whether L=128's wobble is (a) pure replica-count noise (only 5
replicas were used everywhere in exp5/exp6) or (b) an early, still-faint
hint that the dimensional-crossover length L*(r) for r=0.125 -- the scale
at which a strip starts trending toward "looks like a genuine 2D
transition" before the strip theorem eventually reasserts T_c=0 at even
larger L -- is somewhere around/beyond L=128, i.e. larger than initially
assumed but not literally infinite/nonexistent.

This directly tests it with 6x the replica count (30 vs 5) at r=0.125,
L=128 AND L=256 (L=256 never run for r=0.125 before). More replicas should
average out (b)-type genuine quenched-disorder sampling noise and either
sharpen a real bump into statistical significance, or flatten it back into
the clean monotonic shape L=16-64 already show.

T grid: the low-T extension's original 6 points (0.02-0.20, where exp5/exp6
established the monotonic-to-T=0.02 baseline) plus 14 points spanning
0.4-3.0 (where the candidate wobble and every other r's genuine peak sits),
20 points total -- enough resolution to see peak shape without repeating
the full original 30-point broad scan, which established nothing
interesting happens above T~3 for any r tested so far.
"""

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from study_refinement import run_unit

R = 0.125
L_VALUES = [128, 256]
T_VALUES = np.concatenate([
    [0.02, 0.04, 0.07, 0.11, 0.16, 0.20],
    np.linspace(0.4, 3.0, 14),
])
N_REPLICAS = 30
MASTER_SEED = 20260810

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    metadata = dict(
        r=R, L_VALUES=L_VALUES, T_VALUES=T_VALUES.tolist(),
        N_REPLICAS=N_REPLICAS, MASTER_SEED=MASTER_SEED,
        purpose="High-replica-count check of whether r=0.125's L=128 "
                "susceptibility wobble near T~0.9 is a genuine (if faint) "
                "dimensional-crossover-length signal or replica-count noise; "
                "L=256 included to check if it's more resolved there.",
    )
    with open(os.path.join(DATA_DIR, "metadata_replica_check_r0125.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    geom_ss = np.random.SeedSequence(MASTER_SEED)
    geom_seeds = geom_ss.spawn(len(L_VALUES) * N_REPLICAS)
    mc_ss = np.random.SeedSequence(MASTER_SEED + 1)
    mc_seeds_flat = mc_ss.spawn(len(L_VALUES) * N_REPLICAS * len(T_VALUES))

    units = []
    geom_idx = 0
    mc_idx = 0
    for L in L_VALUES:
        for rep in range(N_REPLICAS):
            geom_seed = geom_seeds[geom_idx]
            geom_idx += 1
            mc_seeds = mc_seeds_flat[mc_idx:mc_idx + len(T_VALUES)]
            mc_idx += len(T_VALUES)
            units.append((R, L, rep, geom_seed, mc_seeds, T_VALUES))

    out_path = os.path.join(DATA_DIR, "raw_results_replica_check_r0125.csv")
    t_start = time.time()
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
                elapsed = time.time() - t_start
                rate = done / elapsed
                eta = (len(units) - done) / rate
                print(f"[{done}/{len(units)}] L={L} rep={rep} done "
                      f"elapsed={elapsed:.0f}s eta={eta:.0f}s")
    print(f"Done. Replica-check results written to {out_path}")


if __name__ == "__main__":
    main()
