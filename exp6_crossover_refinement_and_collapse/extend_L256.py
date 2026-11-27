"""
Experiment 6, part B: push L higher at the aspect ratios exp5 already showed
a clean interior susceptibility peak for (r=0.5, 1, 2), adding L=256 on top
of exp5's L=16,32,64,128. This is the direct test of exp5's own caveat: a
literal fixed-r thermodynamic-limit transition is guaranteed *not* to exist
(strip theorem, T_c=0 as L->infinity at any fixed r) -- what exp5 showed is
only that the crossover length already exceeds L=128 at r>=0.5. Adding L=256
checks whether the susceptibility peak keeps growing (crossover length still
far off) or starts to saturate (crossover length being approached).

T grid is narrowed (not exp5's broad [0.2,10.0]) around exp5's fitted peak
locations (T_c(fit) = 1.33, 1.24, 1.16 for r=0.5,1,2) -- we already know
where to look, and N = r*L^2 at L=256 is up to 4x exp5's largest point
(r=2, L=128: N=32768 -> r=2, L=256: N=131072), so this targeted grid keeps
the added compute tractable instead of repeating the full broad scan.

Data is combined with exp5's *unmodified* L=16-128 rows (copied verbatim
into data/raw_results_exp5_reference.csv) by analyze_and_plot.py -- this
script only adds the new L=256 rows.
"""

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from deposition_multilayer import deposit_multilayer
from ising_mc import assign_spins, calc_energy, calc_magnetization
from sw_cluster import sw_sweep

J, K = 1.0, 1.0
R_VALUES = [0.5, 1, 2]
L = 256
T_VALUES = np.linspace(0.4, 3.0, 20)
N_REPLICAS = 5
EQ_SWEEPS = 300
MEASURE_SWEEPS = 1000
MASTER_SEED = 20260809

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def run_one(particles, actual_height, L, T, seed):
    rng = np.random.default_rng(seed)
    N = len(particles)
    s = assign_spins(particles, actual_height, L, rng)

    for _ in range(EQ_SWEEPS):
        s = sw_sweep(s, T, rng, J=J, K=K)

    E_sum = M_sum = E2_sum = M2_sum = 0.0
    for _ in range(MEASURE_SWEEPS):
        s = sw_sweep(s, T, rng, J=J, K=K)
        E = calc_energy(s, J=J)
        M = calc_magnetization(s)
        E_sum += E
        M_sum += abs(M)
        E2_sum += E * E
        M2_sum += M * M

    n = MEASURE_SWEEPS
    avg_E, avg_M = E_sum / n / N, M_sum / n / N
    avg_E2, avg_M2 = E2_sum / n / N, M2_sum / n / N
    specific_heat = (avg_E2 - N * avg_E ** 2) / (K * T ** 2)
    susceptibility = (avg_M2 - N * avg_M ** 2) / (K * T)
    return avg_E, avg_M, avg_E2, avg_M2, specific_heat, susceptibility


def run_unit(r, L, rep, geom_seed, mc_seeds, T_values):
    n_layers = max(1, round(r * L))
    geom_rng = np.random.default_rng(geom_seed)
    _, particles, actual_height = deposit_multilayer(L, n_layers, geom_rng)
    N_particles = len(particles)
    rows = []
    for T, seed in zip(T_values, mc_seeds):
        avg_E, avg_M, avg_E2, avg_M2, C, chi = run_one(
            particles, actual_height, L, float(T), seed)
        rows.append([r, L, T, rep, N_particles, actual_height, avg_E, avg_M,
                     avg_E2, avg_M2, C, chi])
    return rows


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    metadata = dict(
        J=J, K=K,
        R_VALUES=R_VALUES,
        L=L,
        T_VALUES=T_VALUES.tolist(),
        N_REPLICAS=N_REPLICAS,
        EQ_SWEEPS=EQ_SWEEPS,
        MEASURE_SWEEPS=MEASURE_SWEEPS,
        MASTER_SEED=MASTER_SEED,
        purpose="Experiment 6 part B: L=256 extension at r=0.5,1,2 (exp5's "
                "confirmed transition-like aspect ratios), narrow T grid around "
                "exp5's fitted peak locations, to test whether the susceptibility "
                "peak keeps growing with L or starts to saturate",
        boundary_conditions="periodic (lateral), open (height)",
        interactions="NNN (8-neighbor, king-move)",
        deposition="ballistic, multilayer (n_layers = round(r*L)), same rule as exp5",
        update_rule="Swendsen-Wang (Fortuin-Kasteleyn cluster), same as exp5",
        replica_convention="each replica = independent deposition geometry, measured across all T",
        note="T grid intentionally narrower than exp5's broad [0.2,10.0] scan -- "
             "targeted around exp5's fitted peak locations (T_c(fit)=1.33,1.24,1.16 "
             "for r=0.5,1,2) since exp5 already established this is where to look, "
             "and N=r*L^2 here is up to 4x exp5's largest point.",
    )
    with open(os.path.join(DATA_DIR, "metadata_L256.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    geom_ss = np.random.SeedSequence(MASTER_SEED)
    geom_seeds = geom_ss.spawn(len(R_VALUES) * N_REPLICAS)
    mc_ss = np.random.SeedSequence(MASTER_SEED + 1)
    mc_seeds_flat = mc_ss.spawn(len(R_VALUES) * N_REPLICAS * len(T_VALUES))

    units = []
    geom_idx = 0
    mc_idx = 0
    for r in R_VALUES:
        for rep in range(N_REPLICAS):
            geom_seed = geom_seeds[geom_idx]
            geom_idx += 1
            mc_seeds = mc_seeds_flat[mc_idx:mc_idx + len(T_VALUES)]
            mc_idx += len(T_VALUES)
            units.append((r, L, rep, geom_seed, mc_seeds, T_VALUES))

    out_path = os.path.join(DATA_DIR, "raw_results_L256.csv")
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
                print(f"[{done}/{len(units)}] r={r} L={L_} rep={rep} done "
                      f"elapsed={elapsed:.0f}s eta={eta:.0f}s")
    print(f"Done. L=256 extension results written to {out_path}")


if __name__ == "__main__":
    main()
