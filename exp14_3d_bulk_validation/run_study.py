"""
Experiment 14, Step 0: 3D bulk validation control.

First step of the 3D validation ladder discussed before starting any 3D
work (see conversation / the supervisor feedback notes point 3): before
building a genuine 3D slab (two periodic lateral directions + one open
height direction) or a 3D ballistic-deposition growth model, validate the
Swendsen-Wang MC machinery on a dense, non-disordered, NN simple-cubic
Ising lattice, PERIODIC IN ALL THREE DIRECTIONS (a full 3D torus, no film
geometry at all yet) against the literature 3D Ising universality class.
Exactly mirrors exp2_2D_finite_size_scaling's role for the 2D work (dense
periodic-torus finite-size scaling against an exact/established reference)
and exp9_clean_rectangular_strip_control's role as the first "does the
engine reproduce known physics" checkpoint before adding disorder or
reduced-dimensionality geometry.

Unlike the 2D Onsager solution, the 3D Ising model has NO exact closed-form
solution -- the literature reference values used below are commonly cited
high-precision numerical estimates for the simple-cubic NN 3D Ising
universality class (see e.g. Pelissetto & Vicari's 2002 review of critical
phenomena, or more recent conformal-bootstrap results):
    T_c / J ~ 4.5115   (K_c ~ 0.221654)
    nu      ~ 0.6301
    gamma   ~ 1.2372   -> gamma/nu ~ 1.963
    beta    ~ 0.3265   -> beta/nu  ~ 0.518
    1/nu    ~ 1.587
These are NOT exact theorems the way Onsager's solution is -- treat this
validation as "matches the established numerical consensus," analogous in
spirit to exp3's KPZ-exponent check, not to exp2's exact-Onsager check.

Geometry: L^3 cube, periodic in x, y, AND z (all three) -- deliberately no
open boundary anywhere yet, since the point is to validate bulk critical
behavior first, in isolation from any surface/finite-thickness effect
(those come in at Step 1, the 3D slab with open height).

L in {8, 12, 16, 24, 32} -- smaller absolute range than the 2D work's
16-512 (3D cost is O(L^3) not O(L^2), a genuine budget constraint), but a
timing check showed even L=32 costs only ~2.7ms/sweep (SW cluster,
scipy.sparse.csgraph.connected_components), so the full grid at 20
replicas is expected to take only a few minutes wall-clock (8-way
parallel) -- cheap enough that this is a real pilot, not a scoped-down
compromise. T grid: 31 points bracketing T_c~4.5115 (same bracketing
convention as exp9's dense NN 2D control). 20 replicas (matching exp9's
30 in spirit but slightly reduced for a first pass -- no quenched disorder
here, so replica-to-replica variance should be small, same reasoning
exp9 gave for using fewer than exp7's disorder-driven 30).

Swendsen-Wang (sw_cluster_3d.py, extends exp2/6/7/9's 2-bond-direction SW
to 3 directions, same standard Fortuin-Kasteleyn cluster method) --
necessary near a genuine T_c to avoid critical slowing down, same
reasoning as every cluster-algorithm choice in this project.
"""

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from sw_cluster_3d import sw_sweep, calc_energy, calc_magnetization

J, K = 1.0, 1.0
TC_LIT = 4.5115
NU_LIT = 0.6301
GAMMA_OVER_NU_LIT = 1.2372 / NU_LIT
BETA_OVER_NU_LIT = 0.3265 / NU_LIT
INV_NU_LIT = 1.0 / NU_LIT

L_VALUES = [8, 12, 16, 24, 32]
T_VALUES = np.linspace(4.0, 5.0, 31)
N_REPLICAS = 20
EQ_SWEEPS = 300
MEASURE_SWEEPS = 600
MASTER_SEED = 20260818

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def run_one(L, T, seed):
    rng = np.random.default_rng(seed)
    N = L ** 3
    s = rng.choice(np.array([-1, 1], dtype=np.int64), size=(L, L, L))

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


def run_unit(L, rep, mc_seeds, T_values):
    rows = []
    for T, seed in zip(T_values, mc_seeds):
        avg_E, avg_M, avg_E2, avg_M2, C, chi = run_one(L, float(T), seed)
        rows.append([L, T, rep, L ** 3, avg_E, avg_M, avg_E2, avg_M2, C, chi])
    return rows


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    metadata = dict(
        J=J, K=K,
        TC_LIT=TC_LIT, GAMMA_OVER_NU_LIT=GAMMA_OVER_NU_LIT,
        BETA_OVER_NU_LIT=BETA_OVER_NU_LIT, INV_NU_LIT=INV_NU_LIT,
        L_VALUES=L_VALUES, T_VALUES=T_VALUES.tolist(),
        N_REPLICAS=N_REPLICAS, EQ_SWEEPS=EQ_SWEEPS, MEASURE_SWEEPS=MEASURE_SWEEPS,
        MASTER_SEED=MASTER_SEED,
        purpose="Experiment 14 Step 0: 3D bulk validation control -- dense "
                "NN simple-cubic Ising, periodic in all 3 directions, "
                "validated against literature 3D Ising universality class "
                "values before any slab/growth geometry is introduced.",
        boundary_conditions="periodic in x, y, z (full 3D torus)",
        interactions="NN only (6-neighbor simple cubic)",
        update_rule="Swendsen-Wang (Fortuin-Kasteleyn cluster), 3D generalization "
                     "of exp2/6/7/9's 2D SW code",
        replica_convention="each replica = independent MC thermal trajectory on "
                            "the same dense lattice (no quenched disorder)",
        parallelization="process pool over (L, replica) units, largest-L first",
    )
    with open(os.path.join(DATA_DIR, "metadata_study14.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    mc_ss = np.random.SeedSequence(MASTER_SEED)
    mc_seeds_flat = mc_ss.spawn(len(L_VALUES) * N_REPLICAS * len(T_VALUES))

    units = []
    mc_idx = 0
    for L in L_VALUES:
        for rep in range(N_REPLICAS):
            mc_seeds = mc_seeds_flat[mc_idx:mc_idx + len(T_VALUES)]
            mc_idx += len(T_VALUES)
            units.append((L, rep, mc_seeds, T_VALUES))

    units.sort(key=lambda u: -u[0])  # largest L first

    out_path = os.path.join(DATA_DIR, "raw_results_study14.csv")
    t_start = time.time()
    done = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["L", "T", "replica", "N", "avg_E", "avg_M", "avg_E2", "avg_M2",
                    "specific_heat", "susceptibility"])
        with ProcessPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(run_unit, L, rep, mc_seeds, T_values): (L, rep)
                       for (L, rep, mc_seeds, T_values) in units}
            for fut in as_completed(futures):
                L, rep = futures[fut]
                rows = fut.result()
                w.writerows(rows)
                f.flush()
                done += 1
                elapsed = time.time() - t_start
                print(f"[{done}/{len(units)}] L={L} rep={rep} done "
                      f"({elapsed:.0f}s elapsed)", flush=True)
    print(f"Total time: {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
