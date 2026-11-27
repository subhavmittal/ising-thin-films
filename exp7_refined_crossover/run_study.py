"""
Experiment 7: refined crossover-length study incorporating exp6's learnings.

Differences from exp6's main run:
- L in {128, 256, 512} only -- exp6 showed L<=64 is uninformative strip
  regime for every r tested so far and just wastes compute/replica budget.
- N_REPLICAS = 30 throughout (not 5) -- exp6's r=0.125 follow-up showed 5
  replicas cannot resolve a real interior peak from quenched-disorder noise
  at these L (SEM ~ mean); 30 replicas was what actually worked.
- r = 0.125, 0.2, 0.3, 0.5. r=0.125 at L=128/256/512 is NOT rerun here --
  those exact 30-replica results already exist from exp6's
  replica_check_r0125.py / replica_check_r0125_L512.py and are copied
  into this experiment's data/ directory unchanged (same seeds, same T
  grid, so directly reusable).
- T grid: same 20-point grid as exp6's replica-check scripts (6 points
  0.02-0.20 densely covering the Curie-tail region found there, plus 14
  linear points 0.4-3.0 covering the interior-peak region for L up to
  512). Kept identical across r for comparability and to keep the r=0.125
  data directly poolable with the new runs.

Physics/engine files (deposition_multilayer.py, ising_mc.py, sw_cluster.py)
copied verbatim from exp6 -- unchanged since exp4's Swendsen-Wang validation.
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
R_VALUES = [0.2, 0.3, 0.5]
L_VALUES = [128, 256, 512]
T_VALUES = np.concatenate([
    [0.02, 0.04, 0.07, 0.11, 0.16, 0.20],
    np.linspace(0.4, 3.0, 14),
])
N_REPLICAS = 30
EQ_SWEEPS = 300
MEASURE_SWEEPS = 1000
MASTER_SEED = 20260812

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
    """One (r, L, replica): deposit one geometry, sweep it across every T."""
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
        L_VALUES=L_VALUES,
        T_VALUES=T_VALUES.tolist(),
        N_REPLICAS=N_REPLICAS,
        EQ_SWEEPS=EQ_SWEEPS,
        MEASURE_SWEEPS=MEASURE_SWEEPS,
        MASTER_SEED=MASTER_SEED,
        purpose="Experiment 7: refined crossover-length study. L limited to "
                "128/256/512 (exp6 showed L<=64 uninformative), 30 replicas "
                "throughout (exp6 showed 5 replicas cannot resolve small "
                "interior peaks against quenched-disorder noise), r=0.2,0.3,0.5 "
                "run fresh; r=0.125 reused unchanged from exp6's "
                "replica_check_r0125[_L512].py (same T grid, same convention).",
        boundary_conditions="periodic (lateral), open (height)",
        interactions="NNN (8-neighbor, king-move)",
        deposition="ballistic, multilayer (n_layers = round(r*L)), same rule as exp5/exp6",
        update_rule="Swendsen-Wang (Fortuin-Kasteleyn cluster), same as exp5/exp6",
        replica_convention="each replica = independent deposition geometry, measured across all T",
        aspect_ratio_definition="r = n_layers / L; actual_height measured post-hoc per geometry",
        parallelization="process pool over (r,L,replica) units; identical math to serial, "
                         "just faster wall-clock; units submitted largest-N first to "
                         "keep all workers busy until the end",
    )
    with open(os.path.join(DATA_DIR, "metadata_study7.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    geom_ss = np.random.SeedSequence(MASTER_SEED)
    geom_seeds = geom_ss.spawn(len(R_VALUES) * len(L_VALUES) * N_REPLICAS)
    mc_ss = np.random.SeedSequence(MASTER_SEED + 1)
    mc_seeds_flat = mc_ss.spawn(len(R_VALUES) * len(L_VALUES) * N_REPLICAS * len(T_VALUES))

    units = []
    geom_idx = 0
    mc_idx = 0
    for r in R_VALUES:
        for L in L_VALUES:
            for rep in range(N_REPLICAS):
                geom_seed = geom_seeds[geom_idx]
                geom_idx += 1
                mc_seeds = mc_seeds_flat[mc_idx:mc_idx + len(T_VALUES)]
                mc_idx += len(T_VALUES)
                units.append((r, L, rep, geom_seed, mc_seeds, T_VALUES))

    # Largest-N first so the 8 workers stay busy until the end instead of
    # idling while one straggler L=512 unit finishes last.
    units.sort(key=lambda u: -(u[0] * u[1] ** 2))

    out_path = os.path.join(DATA_DIR, "raw_results_study7.csv")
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
                print(f"[{done}/{len(units)}] r={r} L={L} rep={rep} done "
                      f"elapsed={elapsed:.0f}s eta_naive={eta:.0f}s", flush=True)
    print(f"Done. Experiment 7 results written to {out_path}")


if __name__ == "__main__":
    main()
