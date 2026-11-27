"""
Experiment 19, Step 1: coarse MC pilot for FIXED nominal height films
(h NOT scaled with L, unlike exp5-exp10's r=height/L). h_nominal is the
deposit_multilayer input; actual_height (recorded per unit) is somewhat
larger and grows slowly with L due to extreme-value roughening of the
growth front (see README.md) -- both are recorded, actual_height/mean_height
should be used as the real thickness axis in analysis, matching exp18's
convention.

Step 0 (percolation_check_fixed_height.py) showed giant-component fraction
decays toward 0 as L->infinity at EVERY tested h=2..10 (just at very
different rates -- h=2 nearly gone by L=256, h=10 still 37% connected at
L=512), confirming no fixed h in this range gives genuine percolation
(consistent with the strip theorem, now confirmed independently via pure
geometry). Physical prediction: susceptibility should show a TRANSIENT
apparent-2D-like growing peak at intermediate L (while giant fraction is
still O(1)) before an eventual turnover once giant fraction collapses --
same three-regime structure as the L*(r)/L**(r) framework
(the project notes on the dimensional crossover length), but here reached because h is
truly fixed (not r), so regime 3 (asymptotic strip/no-transition
character reasserting) should actually be observable for the first time
in this project.

Coarse, wide T grid (dense near the known Curie-tail region + broad
linear coverage) mirroring exp7's original grid, since a per-(h,L) fine
window can't be centered until a first pass locates each peak (or
confirms none exists) -- same reasoning exp7/exp9/exp10 already
established. This pass intentionally does NOT yet apply the fine-grid
refinement fix (exp9/exp10/exp14's proactive lesson) -- that's the planned
Step 2 once peak locations are roughly known here.

N_REPLICAS=30 throughout (not fewer), per this project's own repeated
lesson (exp6's r=0.125 "no transition" verdict was overturned once
replica count went from 5 to 30) -- a "no peak" verdict at small h must be
trustworthy, not a repeat of that mistake.

Physics engine (deposition_multilayer.py, ising_mc.py, sw_cluster.py)
copied verbatim from exp10 -- unchanged since exp4/exp5's validation.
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
H_VALUES = list(range(2, 11))  # 2,3,4,5,6,7,8,9,10 -- full integer coverage
L_VALUES = [16, 32, 64, 128, 256]
N_REPLICAS = 30
EQ_SWEEPS = 300
MEASURE_SWEEPS = 1000

# Coarse T grid: dense near the Curie-tail region + broad linear coverage,
# same design as exp7's original coarse grid (this project's porous NNN/SW
# T_c(r) values for r=0.125-0.5 landed at 1.28-1.31; fixed small h could
# differ, so keep the range wide rather than assuming).
T_VALUES = np.concatenate([
    np.linspace(0.02, 0.30, 6),
    np.linspace(0.40, 3.00, 24),
])

MC_MASTER_SEED = 20260821
GEOM_MASTER_SEED = 20260822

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


def run_unit(h, L, rep, geom_seed, mc_seeds, T_values):
    """One (h, L, replica): fixed nominal height h (NOT scaled with L)."""
    geom_rng = np.random.default_rng(geom_seed)
    hh, particles, actual_height = deposit_multilayer(L, h, geom_rng)
    N_particles = len(particles)
    mean_height = float(hh.mean())
    rows = []
    for T, seed in zip(T_values, mc_seeds):
        avg_E, avg_M, avg_E2, avg_M2, C, chi = run_one(
            particles, actual_height, L, float(T), seed)
        rows.append([h, L, T, rep, N_particles, actual_height, mean_height,
                     avg_E, avg_M, avg_E2, avg_M2, C, chi])
    return rows


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    combos = [(h, L) for h in H_VALUES for L in L_VALUES]

    metadata = dict(
        J=J, K=K,
        H_VALUES=H_VALUES, L_VALUES=L_VALUES,
        N_REPLICAS=N_REPLICAS,
        EQ_SWEEPS=EQ_SWEEPS, MEASURE_SWEEPS=MEASURE_SWEEPS,
        T_VALUES=T_VALUES.tolist(),
        MC_MASTER_SEED=MC_MASTER_SEED, GEOM_MASTER_SEED=GEOM_MASTER_SEED,
        purpose="Experiment 19 Step 1: coarse MC pilot for FIXED nominal "
                "height h (not scaled with L), testing whether a transient "
                "apparent-2D susceptibility peak appears at intermediate L "
                "before the strip-theorem-guaranteed eventual turnover, "
                "and whether the turnover length tracks Step 0's "
                "percolation cutoff length.",
        boundary_conditions="periodic (lateral), open (height)",
        interactions="NNN (8-neighbor, king-move)",
        deposition="ballistic, multilayer (n_layers = h, FIXED, independent of L)",
        update_rule="Swendsen-Wang (Fortuin-Kasteleyn cluster), same as exp5-exp10",
        replica_convention="each replica = independent deposition geometry, measured across all T",
        parallelization="process pool over (h,L,replica) units; identical math to serial",
    )
    with open(os.path.join(DATA_DIR, "metadata_study19.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    geom_ss = np.random.SeedSequence(GEOM_MASTER_SEED)
    geom_seeds_flat = geom_ss.spawn(len(combos) * N_REPLICAS)
    mc_ss = np.random.SeedSequence(MC_MASTER_SEED)
    mc_seeds_flat = mc_ss.spawn(len(combos) * N_REPLICAS * len(T_VALUES))

    units = []
    geom_idx = mc_idx = 0
    for (h, L) in combos:
        for rep in range(N_REPLICAS):
            geom_seed = geom_seeds_flat[geom_idx]; geom_idx += 1
            mc_seeds = mc_seeds_flat[mc_idx:mc_idx + len(T_VALUES)]
            mc_idx += len(T_VALUES)
            units.append((h, L, rep, geom_seed, mc_seeds, T_VALUES))

    # Largest-N first so the 8 workers stay busy until the end instead of
    # idling while one straggler large-L unit finishes last.
    units.sort(key=lambda u: -(u[0] * u[1]))

    out_path = os.path.join(DATA_DIR, "raw_results_study19.csv")
    t_start = time.time()
    done = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["h_nominal", "L", "T", "replica", "N_particles", "actual_height",
                    "mean_height", "avg_E", "avg_M", "avg_E2", "avg_M2",
                    "specific_heat", "susceptibility"])
        with ProcessPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(run_unit, *unit): unit for unit in units}
            for fut in as_completed(futures):
                h, L, rep, *_ = futures[fut]
                rows = fut.result()
                w.writerows(rows)
                f.flush()
                done += 1
                elapsed = time.time() - t_start
                rate = done / elapsed
                eta = (len(units) - done) / rate
                print(f"[{done}/{len(units)}] h={h} L={L} rep={rep} done "
                      f"elapsed={elapsed:.0f}s eta_naive={eta:.0f}s", flush=True)
    print(f"Done. Experiment 19 results written to {out_path}")


if __name__ == "__main__":
    main()
