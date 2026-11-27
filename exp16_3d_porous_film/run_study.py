"""
Experiment 16, 3D Step 3: full 3D porous film (BD + Ising combined) --
first genuine 3D analog of exp10, the actual disordered film this whole
project is about, now with two periodic lateral directions instead of the
2D work's one.

Combines exp15's validated 3D lateral-sticking BD rule (Step 2 -- growth
exponents left unresolved there, but the RULE and geometry generation
itself is not in question) with exp14's validated 3D NN Swendsen-Wang
machinery (Step 0), generalized to a disordered/porous lattice the same
way exp11 generalized exp9's dense 2D NN SW code -- see
deposition_3d_multilayer.py and sw_cluster_3d_porous.py.

Scoping notes:
- r in {0.125, 0.5}, matching the 2D work's exp11-13 pilots for eventual
  comparison.
- L in {16, 24} (LATERAL size; total system size is L*L*height, i.e.
  O(L^2 * r*L) = O(r*L^3) -- much more expensive per lateral unit than the
  2D strip's O(r*L^2), hence the much smaller L range than exp10-13's
  16-512/128-512).
- A quick single-replica coarse probe (see conversation) showed wildly
  inconsistent chi readings at the same T across different quenched
  geometries (e.g. chi=18 vs 61.8 at T=1.0, L=16) -- the same rare-outlier
  percolating-cluster contamination the project notes on the dimensional crossover length
  already documented for the 2D disordered work, now confirmed present in
  3D too. Learned from that: 25 replicas (not fewer) from the start, and a
  moderately fine T grid across the whole plausible range up front (T=0.2
  to 3.5, spacing ~0.1) rather than trying to pin down a precise coarse
  center from unreliable single-shot probes -- this is a first-pass
  scoping run, not a final peak-resolution study (that refinement, if
  needed, is future work, same tiered approach as the rest of this
  project's ladder).
- NN interactions (not the project's usual 2D NNN king-move), matching
  exp14's validated 3D machinery and exp13's finding that interaction
  range is a secondary effect vs. disorder.
"""

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from deposition_3d_multilayer import deposit_multilayer_3d, assign_spins_3d, calc_magnetization
from sw_cluster_3d_porous import sw_sweep, calc_energy

J, K = 1.0, 1.0
R_VALUES = [0.125, 0.5]
L_VALUES = [16, 24]
T_VALUES = np.linspace(0.2, 3.5, 34)
N_REPLICAS = 25
EQ_SWEEPS = 300
MEASURE_SWEEPS = 800
MASTER_SEED = 20260817

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def run_one(particles, actual_height, L, T, seed):
    rng = np.random.default_rng(seed)
    N = len(particles)
    s = assign_spins_3d(particles, actual_height, L, rng)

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
    h, particles, actual_height = deposit_multilayer_3d(L, n_layers, geom_rng)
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
        J=J, K=K, R_VALUES=R_VALUES, L_VALUES=L_VALUES,
        T_VALUES=T_VALUES.tolist(), N_REPLICAS=N_REPLICAS,
        EQ_SWEEPS=EQ_SWEEPS, MEASURE_SWEEPS=MEASURE_SWEEPS,
        MASTER_SEED=MASTER_SEED,
        purpose="Experiment 16, 3D Step 3: full 3D porous ballistic-"
                "deposition film + Ising, first-pass T_c(r) scoping run, "
                "3D analog of exp10.",
        boundary_conditions="periodic (lateral x,z), open (height y)",
        interactions="NN only (6-neighbor simple cubic)",
        deposition="3D ballistic, multilayer (n_layers=round(r*L)), 4-neighbor "
                    "von Neumann lateral sticking (exp15's Step 2 rule)",
        update_rule="Swendsen-Wang (Fortuin-Kasteleyn cluster), void-aware",
        aspect_ratio_definition="r = n_layers / L; actual_height measured post-hoc",
    )
    with open(os.path.join(DATA_DIR, "metadata_study16.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    combos = [(r, L) for r in R_VALUES for L in L_VALUES]
    geom_ss = np.random.SeedSequence(MASTER_SEED)
    geom_seeds_flat = geom_ss.spawn(len(combos) * N_REPLICAS)
    mc_ss = np.random.SeedSequence(MASTER_SEED + 1)
    mc_seeds_flat = mc_ss.spawn(len(combos) * N_REPLICAS * len(T_VALUES))

    units = []
    geom_idx = mc_idx = 0
    for (r, L) in combos:
        for rep in range(N_REPLICAS):
            geom_seed = geom_seeds_flat[geom_idx]; geom_idx += 1
            mc_seeds = mc_seeds_flat[mc_idx:mc_idx + len(T_VALUES)]
            mc_idx += len(T_VALUES)
            units.append((r, L, rep, geom_seed, mc_seeds, T_VALUES))

    units.sort(key=lambda u: -(u[0] * u[1] ** 3))

    out_path = os.path.join(DATA_DIR, "raw_results_study16.csv")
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
                print(f"[{done}/{len(units)}] r={r} L={L} rep={rep} done "
                      f"({elapsed:.0f}s elapsed)", flush=True)
    print(f"Total time: {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
