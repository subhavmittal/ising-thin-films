"""
Experiment 6, part A: narrow the strip-vs-transition crossover boundary found
in Experiment 5 (see exp5's README "Future work") by filling in intermediate
aspect ratios r=0.2, 0.25, 0.3 between the two bracketing values exp5 already
ran -- r=0.125 (no interior susceptibility peak, T_c=0-like, matches the exact
1D chain) and r=0.5 (clean interior peak that grows with L, transition-like).

Same geometry/update rule/method as exp5, reused unchanged:
- deposition_multilayer.py, ising_mc.py, sw_cluster.py copied verbatim
  (docstrings there explain the 4-coloring/randomized-order Metropolis code
  that's kept only as a reference/cross-check point; sw_cluster.sw_sweep is
  the update actually used, per exp5's validated Swendsen-Wang fix for the
  curvature-driven Metropolis equilibration failure on tall/large films).
- L = 16, 32, 64, 128 (matches exp5, so exp6's new r's are directly
  comparable to exp5's existing r's at the same L values).
- T = 30 linearly-spaced points in [0.2, 10.0] (same broad grid as exp5 --
  we don't know a priori whether these intermediate r's behave like the
  monotonic r=0.125 or the peaked r=0.5, so keep the same safety margin).
- 5 replicas (independent deposition geometries) per (r, L), each swept
  across the full T grid -- same convention as exp4/exp5.
- EQ_SWEEPS=300, MEASURE_SWEEPS=1000 Swendsen-Wang sweeps (exp5's
  burnin_probe_sw.py showed ~50-sweep settling even at a harder combo than
  anything here, so this keeps a comfortable margin).
- avg_M is saved per point (exp5 always computed it but never plotted it;
  exp6 adds magnetization plots, see analyze_and_plot.py).

Parallelized over (r, L, replica) work units with a process pool -- each unit
independently deposits one geometry and sweeps it across the whole T grid,
which is exactly the same math as exp5's serial loop, just spread over cores
(this machine has 8). This is purely a wall-clock optimization: results are
identical to running everything serially with the same seeds.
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
R_VALUES = [0.2, 0.25, 0.3]
L_VALUES = [16, 32, 64, 128]
T_VALUES = np.linspace(0.2, 10.0, 30)
N_REPLICAS = 5
EQ_SWEEPS = 300
MEASURE_SWEEPS = 1000
MASTER_SEED = 20260808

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
    """One (r, L, replica): deposit one geometry, sweep it across every T.
    Returns a list of result rows -- run independently in a worker process."""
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
        purpose="Experiment 6 part A: intermediate aspect ratios r=0.2,0.25,0.3 "
                "to narrow the strip-vs-transition crossover boundary exp5 found "
                "between r=0.125 (no transition) and r=0.5 (transition-like)",
        boundary_conditions="periodic (lateral), open (height)",
        interactions="NNN (8-neighbor, king-move)",
        deposition="ballistic, multilayer (n_layers = round(r*L)), same rule as exp5",
        update_rule="Swendsen-Wang (Fortuin-Kasteleyn cluster), same as exp5 "
                     "(exp5 validated vs exact enumeration + documented the "
                     "Metropolis equilibration failure this replaces)",
        replica_convention="each replica = independent deposition geometry, measured across all T",
        aspect_ratio_definition="r = n_layers / L; actual_height measured post-hoc per geometry",
        parallelization="process pool over (r,L,replica) units; identical math to serial, "
                         "just faster wall-clock",
    )
    with open(os.path.join(DATA_DIR, "metadata_refinement.json"), "w") as f:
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

    out_path = os.path.join(DATA_DIR, "raw_results_newr.csv")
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
                      f"elapsed={elapsed:.0f}s eta={eta:.0f}s")
    print(f"Done. New-r results written to {out_path}")


if __name__ == "__main__":
    main()
