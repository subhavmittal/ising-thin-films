"""
Experiment 18b: fixed-thickness T_c(h) sweep, POROUS 3D film.

Companion to run_dense.py. `h` here is the NOMINAL n_layers input to the
BD deposition rule, NOT the actual achieved film thickness -- calibration
confirmed n_layers=1 already produces actual_height~6-7 (not 1) due to
the same growth-roughness effect exp15 documented, with substantial
replica-to-replica variance. actual_height is recorded per unit and
should be used as the real thickness axis in analysis, not the nominal h.

Calibration probe (see conversation) found NO interior susceptibility
peak at all for nominal h=1 (chi monotonically decreasing with T, same
signature exp1/exp4 showed for a genuine absence of transition) while
h>=4 showed clear, sharply-growing peaks -- a first hint of a possible
percolation-driven critical thickness. Given this project's own
established lesson (the 2D r=0.125 "no transition" verdict was overturned
once replica count increased, see
the project notes on the dimensional crossover length), N_REPLICAS=20 is used
throughout (not fewer) specifically so a "no peak" result at small h can
be trusted rather than being a repeat of that same mistake.

Wide shared T grid (0.1-2.2, not per-h fine windows) for the same reason
run_dense.py gives: the question of WHETHER a peak exists at all at small
h is as important here as its precise location, and a per-h fine window
would risk missing an unexpected/absent peak.
"""

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from deposition_3d_multilayer import deposit_multilayer_3d, assign_spins_3d
from sw_cluster_3d_porous import sw_sweep

J, K = 1.0, 1.0
H_VALUES = [1, 2, 3, 4, 6, 8, 12, 16]
L = 32
N_REPLICAS = 20
EQ_SWEEPS = 300
MEASURE_SWEEPS = 800
T_VALUES = np.linspace(0.1, 2.2, 41)
MASTER_SEED = 20260817

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def run_one(particles, actual_height, L, T, seed):
    rng = np.random.default_rng(seed)
    N = len(particles)
    s = assign_spins_3d(particles, actual_height, L, rng)

    for _ in range(EQ_SWEEPS):
        s = sw_sweep(s, T, rng, J=J, K=K)

    M_sum = M2_sum = 0.0
    for _ in range(MEASURE_SWEEPS):
        s = sw_sweep(s, T, rng, J=J, K=K)
        M = float(s.sum())
        M_sum += abs(M)
        M2_sum += M * M

    n = MEASURE_SWEEPS
    avg_M, avg_M2 = M_sum / n / N, M2_sum / n / N
    susceptibility = (avg_M2 - N * avg_M ** 2) / (K * T)
    return avg_M, susceptibility


def run_unit(h_nominal, rep, geom_seed, mc_seeds, T_values):
    geom_rng = np.random.default_rng(geom_seed)
    h, particles, actual_height = deposit_multilayer_3d(L, h_nominal, geom_rng)
    N_particles = len(particles)
    rows = []
    for T, seed in zip(T_values, mc_seeds):
        avg_M, chi = run_one(particles, actual_height, L, float(T), seed)
        rows.append([h_nominal, L, T, rep, N_particles, actual_height, avg_M, chi])
    return rows


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    metadata = dict(H_VALUES=H_VALUES, L=L, N_REPLICAS=N_REPLICAS,
                     EQ_SWEEPS=EQ_SWEEPS, MEASURE_SWEEPS=MEASURE_SWEEPS,
                     T_VALUES=T_VALUES.tolist(), MASTER_SEED=MASTER_SEED,
                     purpose="Exp18b: fixed-(nominal)-thickness T_c(h), porous 3D film")
    with open(os.path.join(DATA_DIR, "metadata_porous.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    geom_ss = np.random.SeedSequence(MASTER_SEED + 1)
    geom_seeds_flat = geom_ss.spawn(len(H_VALUES) * N_REPLICAS)
    mc_ss = np.random.SeedSequence(MASTER_SEED + 2)
    mc_seeds_flat = mc_ss.spawn(len(H_VALUES) * N_REPLICAS * len(T_VALUES))

    units = []
    geom_idx = mc_idx = 0
    for h in H_VALUES:
        for rep in range(N_REPLICAS):
            geom_seed = geom_seeds_flat[geom_idx]; geom_idx += 1
            mc_seeds = mc_seeds_flat[mc_idx:mc_idx + len(T_VALUES)]
            mc_idx += len(T_VALUES)
            units.append((h, rep, geom_seed, mc_seeds, T_VALUES))
    units.sort(key=lambda u: -u[0])

    out_path = os.path.join(DATA_DIR, "raw_results_porous.csv")
    t_start = time.time()
    done = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["h_nominal", "L", "T", "replica", "N", "actual_height", "avg_M", "susceptibility"])
        with ProcessPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(run_unit, *unit): unit for unit in units}
            for fut in as_completed(futures):
                h, rep, *_ = futures[fut]
                rows = fut.result()
                w.writerows(rows)
                f.flush()
                done += 1
                elapsed = time.time() - t_start
                print(f"[{done}/{len(units)}] h={h} rep={rep} done ({elapsed:.0f}s)", flush=True)
    print(f"Total time: {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
