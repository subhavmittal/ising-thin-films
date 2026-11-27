"""
Follow-up to study_crossover.py: r=0.125's susceptibility rose monotonically
across the entire original T grid ([0.2, 10.0]) with NO interior peak,
unlike r=0.5/1/2, which all show a clear interior peak near T~1.2 that
grows sharply with L. This extends the T grid down to T=0.02 for r=0.125
ONLY, to determine whether it has a genuine transition hiding below the
original grid's T=0.2 floor, or truly shows none -- matching the exact 1D
chain's smooth T->0 divergence with no interior peak (T_c=0, Experiment 1).

Reuses the EXACT SAME deposition geometries as the main run for r=0.125:
geom_ss = SeedSequence(MASTER_SEED) is spawned in the same
(r major, L, replica) order as study_crossover.py's main(), and r=0.125 is
R_VALUES[0], so its geometries are exactly the first
len(L_VALUES)*N_REPLICAS spawned seeds -- recomputing that same spawn call
reproduces them deterministically. MC (thermal) seeds are fresh (a new
SeedSequence), since they weren't tied to any specific T grid to begin with.
"""

import csv
import os

import numpy as np

from study_crossover import (L_VALUES, N_REPLICAS, MASTER_SEED, R_VALUES, run_one)
from deposition_multilayer import deposit_multilayer

R_TARGET = 0.125
T_LOW_VALUES = np.array([0.02, 0.04, 0.07, 0.11, 0.16])

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def main():
    assert R_VALUES[0] == R_TARGET, "this script assumes r=0.125 is R_VALUES[0]"

    geom_ss = np.random.SeedSequence(MASTER_SEED)
    all_geom_seeds = geom_ss.spawn(len(R_VALUES) * len(L_VALUES) * N_REPLICAS)
    r0125_geom_seeds = all_geom_seeds[:len(L_VALUES) * N_REPLICAS]

    mc_ss = np.random.SeedSequence(MASTER_SEED + 100)
    mc_seeds = mc_ss.spawn(len(L_VALUES) * N_REPLICAS * len(T_LOW_VALUES))

    out_path = os.path.join(DATA_DIR, "raw_results_lowT_r0125.csv")
    mc_idx = 0
    geom_idx = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["r", "L", "T", "replica", "N_particles", "actual_height", "avg_E", "avg_M",
                    "avg_E2", "avg_M2", "specific_heat", "susceptibility"])
        for L in L_VALUES:
            n_layers = max(1, round(R_TARGET * L))
            for rep in range(N_REPLICAS):
                geom_rng = np.random.default_rng(r0125_geom_seeds[geom_idx])
                geom_idx += 1
                _, particles, actual_height = deposit_multilayer(L, n_layers, geom_rng)
                N_particles = len(particles)
                for T in T_LOW_VALUES:
                    seed = mc_seeds[mc_idx]
                    mc_idx += 1
                    avg_E, avg_M, avg_E2, avg_M2, C, chi = run_one(
                        particles, actual_height, L, float(T), seed)
                    w.writerow([R_TARGET, L, T, rep, N_particles, actual_height, avg_E, avg_M,
                                avg_E2, avg_M2, C, chi])
                    print(f"L={L} rep={rep} T={T:.3f} chi={chi:.4f} done")
            f.flush()
    print(f"Done. Low-T r=0.125 results written to {out_path}")


if __name__ == "__main__":
    main()
