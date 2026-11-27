"""
Experiment 16 push: fine-grid finite-size study, L in {16,24,32,40}.

Extends the first-pass scoping run (run_study.py, L={16,24} only, coarse
34-point global grid) with two more L points and, critically, a per-(r,L)
FINE T grid from the start -- applying the lesson from exp9/exp10/exp14
proactively this time (all three needed a fix-up pass after the fact;
here the grid is built fine enough up front).

T_STAR_PREDICTED: centers for the fine window, linearly extrapolated from
the scoping run's own L=16,24 peak locations via T*(L)=Tc+a/L (2-point
fit per r, see conversation): r=0.125 -> 0.90/1.00/1.05/1.08 for
L=16/24/32/40; r=0.5 -> 1.10/1.20/1.25/1.28. These are rough (2-point)
predictions, not precise -- WINDOW_HALF=0.35 is generous specifically to
tolerate that uncertainty.

Fresh quenched geometries for all four L (not reusing the scoping run's
L=16,24 disorder realizations) -- this is a full refinement/replacement of
the scoping run's grid, not an addition to it, so there's no strong reason
to preserve those specific realizations (unlike exp10's extension of
exp7's exact grid).

Physics motivation for pushing further (see conversation,
the supervisor feedback notes and project_ising_thinfilm_thesis.md for the
Harris-criterion note): T_c(r) converging to a common value across r is
expected (mirrors exp9/exp10's 2D finding, r just sets a finite-size aspect
ratio). Whether gamma/nu matches exp14's PURE 3D Ising value is a genuinely
open, different-in-kind question here versus in 2D -- the 3D Ising
specific-heat exponent alpha~0.11 is POSITIVE (unlike 2D's exactly-zero,
marginal case), which by the Harris criterion means quenched disorder is
RELEVANT in 3D, generically flowing to a distinct "random/dilute 3D Ising"
universality class with its own exponents rather than preserving the pure
values the way exp10 found in 2D. A clean mismatch from exp14's gamma/nu
would be a genuine confirmation of this, not a failure.
"""

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from deposition_3d_multilayer import deposit_multilayer_3d, assign_spins_3d, calc_magnetization
from sw_cluster_3d_porous import sw_sweep, calc_energy
from run_study import run_one, EQ_SWEEPS, MEASURE_SWEEPS

# NOTE: EQ_SWEEPS/MEASURE_SWEEPS imported directly from run_study (300/800)
# rather than reassigned here -- ProcessPoolExecutor uses 'spawn' on macOS,
# so worker processes re-import run_study fresh and would NOT see any
# post-hoc reassignment of its module globals made in the parent process.
# Values match run_study's own defaults, so run_one() uses the right
# sweep counts as-is.

J, K = 1.0, 1.0
R_VALUES = [0.125, 0.5]
L_VALUES = [16, 24, 32, 40]
N_REPLICAS = 25

T_STAR_PREDICTED = {
    (0.125, 16): 0.90, (0.125, 24): 1.00, (0.125, 32): 1.05, (0.125, 40): 1.08,
    (0.5, 16): 1.10, (0.5, 24): 1.20, (0.5, 32): 1.25, (0.5, 40): 1.28,
}
WINDOW_HALF = 0.35
N_FINE = 41
MASTER_SEED = 20260818

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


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

    combos = [(r, L) for r in R_VALUES for L in L_VALUES]
    grids = {combo: np.linspace(t0 - WINDOW_HALF, t0 + WINDOW_HALF, N_FINE)
              for combo, t0 in T_STAR_PREDICTED.items()}

    metadata = dict(
        J=J, K=K, R_VALUES=R_VALUES, L_VALUES=L_VALUES,
        T_STAR_PREDICTED={f"{r},{L}": t0 for (r, L), t0 in T_STAR_PREDICTED.items()},
        WINDOW_HALF=WINDOW_HALF, N_FINE=N_FINE,
        N_REPLICAS=N_REPLICAS, EQ_SWEEPS=EQ_SWEEPS, MEASURE_SWEEPS=MEASURE_SWEEPS,
        MASTER_SEED=MASTER_SEED,
        purpose="Experiment 16 push: fine-grid finite-size study of the 3D "
                "porous film, L=16-40, per-(r,L) fine T grid applied "
                "proactively (see docstring). Tests whether T_c(r) "
                "converges across r (expected) and whether exponents match "
                "pure 3D Ising (Harris criterion predicts NOT, since "
                "alpha_3D>0 makes disorder relevant, unlike 2D's marginal "
                "alpha=0 case).",
        boundary_conditions="periodic (lateral x,z), open (height y)",
        interactions="NN only (6-neighbor simple cubic)",
    )
    with open(os.path.join(DATA_DIR, "metadata_study16_fine.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    geom_ss = np.random.SeedSequence(MASTER_SEED)
    geom_seeds_flat = geom_ss.spawn(len(combos) * N_REPLICAS)
    mc_ss = np.random.SeedSequence(MASTER_SEED + 1)
    mc_seeds_flat = mc_ss.spawn(len(combos) * N_REPLICAS * N_FINE)

    units = []
    geom_idx = mc_idx = 0
    for (r, L) in combos:
        T_values = grids[(r, L)]
        for rep in range(N_REPLICAS):
            geom_seed = geom_seeds_flat[geom_idx]; geom_idx += 1
            mc_seeds = mc_seeds_flat[mc_idx:mc_idx + N_FINE]
            mc_idx += N_FINE
            units.append((r, L, rep, geom_seed, mc_seeds, T_values))

    units.sort(key=lambda u: -(u[0] * u[1] ** 3))

    out_path = os.path.join(DATA_DIR, "raw_results_study16_fine.csv")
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
