"""
Follow-up to exp10's main fine-grid refinement: push r=0.125 (the
smallest, slowest-converging aspect ratio -- largest surface-to-volume
finite-size correction, see README.md) out to L=1024, now that L=512's
peak is properly resolved (fine T*=1.2130, chi_max=1654.78) and
T_c(fit)=1.2982 is in hand from the four-r extrapolation.

Goes straight to a fine grid (skips a separate coarse pass) since the
trend already gives a good prior for where T* should land: L=128->512
fine T* was 1.0331 -> 1.2034 -> 1.2130, approaching T_c(fit)=1.2982 from
below (same direction exp9 established for the open-boundary/height
geometry). Linear-in-1/L extrapolation predicts the L=512->1024 gap
closes to roughly half of the L=512 gap to T_c (0.085 -> ~0.04), i.e.
T*(1024) ~ 1.26. Window centered at 1.26, +/-0.35 (wide margin given this
is a genuine prediction, not a measured coarse estimate) -- comfortably
brackets T_c(fit)=1.2982 itself in case the true T* lands closer to it
than predicted.

Timing calibration (single unit, this machine): deposit=0.24s,
one T-point (EQ=300+MEASURE=1000 sweeps) = 42.6s -- essentially identical
to the r=0.5,L=512 unit from the main run (40.2s), since L=1024,r=0.125
has the same N=131072 particles and nearly the same (height x L) array
footprint (~290k cells vs ~287k). 30 replicas x 41 T points = 1230
sim-runs, estimated ~14.5h single-threaded / ~1.8h ideal-parallel on 8
workers; realistically ~3-7h given today's observed system contention
(see exp10 main run's log).

Fresh (not reused) geometry seeds -- L=1024 was never run before, no
prior dataset to stay consistent with.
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
R = 0.125
L = 1024
N_REPLICAS = 30
EQ_SWEEPS = 300
MEASURE_SWEEPS = 1000

T_CENTER_PREDICTED = 1.26
WINDOW_HALF = 0.35
N_FINE = 41  # spacing = 0.7/40 = 0.0175

GEOM_MASTER_SEED = 20261013
MC_MASTER_SEED = 20261014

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


def run_unit(rep, geom_seed, mc_seeds, T_values):
    n_layers = max(1, round(R * L))
    geom_rng = np.random.default_rng(geom_seed)
    _, particles, actual_height = deposit_multilayer(L, n_layers, geom_rng)
    N_particles = len(particles)
    rows = []
    for T, seed in zip(T_values, mc_seeds):
        avg_E, avg_M, avg_E2, avg_M2, C, chi = run_one(
            particles, actual_height, L, float(T), seed)
        rows.append([R, L, T, rep, N_particles, actual_height, avg_E, avg_M,
                     avg_E2, avg_M2, C, chi])
    return rows


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    T_values = np.linspace(T_CENTER_PREDICTED - WINDOW_HALF,
                            T_CENTER_PREDICTED + WINDOW_HALF, N_FINE)

    metadata = dict(
        J=J, K=K, R=R, L=L, N_REPLICAS=N_REPLICAS,
        EQ_SWEEPS=EQ_SWEEPS, MEASURE_SWEEPS=MEASURE_SWEEPS,
        T_CENTER_PREDICTED=T_CENTER_PREDICTED, WINDOW_HALF=WINDOW_HALF, N_FINE=N_FINE,
        T_VALUES=T_values.tolist(),
        GEOM_MASTER_SEED=GEOM_MASTER_SEED, MC_MASTER_SEED=MC_MASTER_SEED,
        purpose="Push r=0.125 to L=1024 (largest L tested for this r yet), "
                "fine grid from the start (no coarse pass) using a "
                "1/L-extrapolation-predicted T* window. Fresh geometries "
                "(L=1024 never run before).",
        boundary_conditions="periodic (lateral), open (height)",
        interactions="NNN (8-neighbor, king-move)",
        deposition="ballistic, multilayer (n_layers = round(r*L)), same rule as exp5-exp10",
        update_rule="Swendsen-Wang (Fortuin-Kasteleyn cluster), same as exp5-exp10",
    )
    with open(os.path.join(DATA_DIR, "metadata_r0125_L1024.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    geom_ss = np.random.SeedSequence(GEOM_MASTER_SEED)
    geom_seeds = geom_ss.spawn(N_REPLICAS)
    mc_ss = np.random.SeedSequence(MC_MASTER_SEED)
    mc_seeds_flat = mc_ss.spawn(N_REPLICAS * N_FINE)

    units = []
    mc_idx = 0
    for rep in range(N_REPLICAS):
        mc_seeds = mc_seeds_flat[mc_idx:mc_idx + N_FINE]
        mc_idx += N_FINE
        units.append((rep, geom_seeds[rep], mc_seeds, T_values))

    out_path = os.path.join(DATA_DIR, "raw_results_r0125_L1024.csv")
    t_start = time.time()
    done = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["r", "L", "T", "replica", "N_particles", "actual_height", "avg_E", "avg_M",
                    "avg_E2", "avg_M2", "specific_heat", "susceptibility"])
        with ProcessPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(run_unit, *unit): unit for unit in units}
            for fut in as_completed(futures):
                rep = futures[fut][0]
                rows = fut.result()
                w.writerows(rows)
                f.flush()
                done += 1
                elapsed = time.time() - t_start
                rate = done / elapsed
                eta = (len(units) - done) / rate
                print(f"[{done}/{len(units)}] rep={rep} done "
                      f"elapsed={elapsed:.0f}s eta_naive={eta:.0f}s", flush=True)
    print(f"Done. r=0.125, L=1024 results written to {out_path}")


if __name__ == "__main__":
    main()
