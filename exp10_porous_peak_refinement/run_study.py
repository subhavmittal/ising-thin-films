"""
Experiment 10: fine-grid susceptibility-peak refinement for the porous
(ballistic-deposition, NNN, disordered) film, applying the fix exp9 found
on the CLEAN dense strip control to this project's actual disordered
system.

Motivation: exp9 (`exp9_clean_rectangular_strip_control/`) showed that
exp7's global T grid (20 points: 6 dense in [0.02,0.20] + 14 linear,
spacing 0.2, in [0.4,3.0]) badly under-resolves the susceptibility peak at
large L -- true peak width shrinks with L while the grid doesn't -- and
that this alone was enough to produce a spurious DOWNWARD-bending local
growth exponent that looked like genuine saturation but wasn't. Checking
exp7's own raw data confirms the identical symptom here, even more
dramatically than exp9's dense case, e.g. r=0.125, L=512:
    T=1.0: chi=116.6   T=1.2: chi=1654.4   T=1.4: chi=437.3
an 8-14x swing between ADJACENT 0.2-spaced grid points -- the true peak is
almost certainly narrower than the grid itself, and the reported chi_max/
growth exponent for every r at L=256,512 is likely a severe (and
inconsistently-sampled-per-L) underestimate.

Fix, mirroring exp9's refine_peak_grid.py: a per-(r,L) fine grid centered
on each combo's own coarse-run quadratic_peak() estimate (see
`compute_coarse_peaks.py`), computed with a WIDER window than exp9 used
(+/-0.4 vs exp9's +/-0.04) because the coarse spacing feeding the estimate
here is 0.2 (vs exp9's 0.0256) -- the quadratic fit is correspondingly
less trustworthy and the window must comfortably bracket the true peak
even if the fit is off by a full coarse-grid spacing. N_FINE=31 (spacing
~0.027, ~7.5x finer than the original 0.2) was chosen as a compute-budget
compromise (this porous/NNN/SW engine is markedly more expensive per
sweep than exp9's dense-NN engine, and L=512 alone dominates >75% of
total cost) -- coarser than exp9's 0.001 spacing, but should already
resolve whether the bending survives or was purely a grid artifact; a
second, tighter pass can follow if the peak turns out even narrower than
this grid resolves.

CRITICAL: reuses the EXACT SAME quenched deposition geometries exp7 (and
the r=0.125 replica-check scripts it pulled from) already used, replaying
the identical SeedSequence(...).spawn(...) call/consumption order --  see
`geometry_seeds.py` -- so this fine-grid data is a direct, mergeable
extension of the existing dataset (same physical disorder realizations,
just measured on a better T grid), not a fresh independent disorder
sample. Per the project's experiment methodology: fresh MC (thermal) seeds
are fine for the new T grid points since those were never tied to a
specific T value to begin with.

Physics engine files (deposition_multilayer.py, ising_mc.py, sw_cluster.py)
copied verbatim from exp7 -- unchanged since exp4/exp5's validation.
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
from geometry_seeds import build_geom_seed_lookup

J, K = 1.0, 1.0
R_VALUES = [0.125, 0.2, 0.3, 0.5]
L_VALUES = [128, 256, 512]
N_REPLICAS = 30
EQ_SWEEPS = 300
MEASURE_SWEEPS = 1000

# Coarse-run peak-location estimates (exp7's quadratic_peak fit, on its
# 20-point T grid) -- used only as the CENTER of each combo's fine window,
# not trusted as final numbers themselves. Computed via
# compute_coarse_peaks.py against exp7's raw_results_study7.csv +
# raw_results_replica_check_r0125[_L512].csv.
T_STAR_COARSE = {
    (0.125, 128): 0.9842, (0.125, 256): 1.2119, (0.125, 512): 1.2189,
    (0.2, 128): 1.2061, (0.2, 256): 1.2483, (0.2, 512): 1.2621,
    (0.3, 128): 1.3378, (0.3, 256): 1.3736, (0.3, 512): 1.3765,
    (0.5, 128): 1.3871, (0.5, 256): 1.3803, (0.5, 512): 1.3844,
}

WINDOW_HALF = 0.4
N_FINE = 31  # spacing = 2*0.4/30 ~ 0.0267
MC_MASTER_SEED = 20261012  # fresh; T points are new so no seed to replay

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


def run_unit_fine(r, L, rep, geom_seed, mc_seeds, T_values):
    """One (r, L, replica): regenerate the SAME deposition geometry exp7
    used (via geom_seed replayed from the original SeedSequence), then
    sweep it across the new fine T grid."""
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

    combos = [(r, L) for r in R_VALUES for L in L_VALUES]
    grids = {combo: np.linspace(t0 - WINDOW_HALF, t0 + WINDOW_HALF, N_FINE)
              for combo, t0 in T_STAR_COARSE.items()}

    geom_lookup = build_geom_seed_lookup()

    metadata = dict(
        J=J, K=K,
        R_VALUES=R_VALUES, L_VALUES=L_VALUES,
        T_STAR_COARSE={f"{r},{L}": t0 for (r, L), t0 in T_STAR_COARSE.items()},
        WINDOW_HALF=WINDOW_HALF, N_FINE=N_FINE,
        N_REPLICAS=N_REPLICAS,
        EQ_SWEEPS=EQ_SWEEPS, MEASURE_SWEEPS=MEASURE_SWEEPS,
        MC_MASTER_SEED=MC_MASTER_SEED,
        purpose="Experiment 10: fine per-(r,L) T-grid refinement of exp7's "
                "porous-film susceptibility peaks, applying exp9's "
                "clean-strip fix to the actual disordered system. Reuses "
                "exp7/exp6's exact quenched deposition geometries (see "
                "geometry_seeds.py) -- only the T-grid resolution changes.",
        boundary_conditions="periodic (lateral), open (height)",
        interactions="NNN (8-neighbor, king-move)",
        deposition="ballistic, multilayer (n_layers = round(r*L)), same rule as exp5-exp7",
        update_rule="Swendsen-Wang (Fortuin-Kasteleyn cluster), same as exp5-exp7",
        replica_convention="each replica = independent deposition geometry, measured across all T",
        aspect_ratio_definition="r = n_layers / L; actual_height measured post-hoc per geometry",
        geometry_reuse="geom_seed per (r,L,replica) replayed from the exact same "
                        "SeedSequence(...).spawn(...) calls exp6/exp7 used -- see "
                        "geometry_seeds.py's docstring for the per-r source mapping",
        parallelization="process pool over (r,L,replica) units; identical math to serial, "
                         "just faster wall-clock; units submitted largest-N first to "
                         "keep all workers busy until the end",
    )
    with open(os.path.join(DATA_DIR, "metadata_study10.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    mc_ss = np.random.SeedSequence(MC_MASTER_SEED)
    mc_seeds_flat = mc_ss.spawn(len(combos) * N_REPLICAS * N_FINE)

    units = []
    mc_idx = 0
    for (r, L) in combos:
        T_values = grids[(r, L)]
        for rep in range(N_REPLICAS):
            geom_seed = geom_lookup[(r, L, rep)]
            mc_seeds = mc_seeds_flat[mc_idx:mc_idx + N_FINE]
            mc_idx += N_FINE
            units.append((r, L, rep, geom_seed, mc_seeds, T_values))

    # Largest-N first so the 8 workers stay busy until the end instead of
    # idling while one straggler L=512 unit finishes last.
    units.sort(key=lambda u: -(u[0] * u[1] ** 2))

    out_path = os.path.join(DATA_DIR, "raw_results_study10.csv")
    t_start = time.time()
    done = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["r", "L", "T", "replica", "N_particles", "actual_height", "avg_E", "avg_M",
                    "avg_E2", "avg_M2", "specific_heat", "susceptibility"])
        with ProcessPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(run_unit_fine, *unit): unit for unit in units}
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
    print(f"Done. Experiment 10 results written to {out_path}")


if __name__ == "__main__":
    main()
