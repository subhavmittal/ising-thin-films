"""
Experiment 1: finite-size scaling of the 1D Ising chain.

Question: does a strictly 1D Ising chain (the Ly=1 limit of ising2D_openBC.py)
show a finite-temperature phase transition? Classical theory says no (a domain
wall costs only O(1) energy in 1D, so entropy destroys long-range order at any
T>0 in the thermodynamic limit). This script tests that by simulating chains of
increasing length L and checking whether the specific-heat / susceptibility
peaks sharpen (would indicate a real transition) or stay bounded/broaden
(consistent with no transition), and by comparing directly against the exact
transfer-matrix solution of the infinite 1D Ising chain.

Method notes
------------
- Periodic boundary conditions along the chain (standard practice for finite-
  size scaling: minimizes boundary corrections so L-dependence reflects bulk
  finite-size physics, not edge effects).
- Same energy/specific-heat/susceptibility formulas as ising2D_rectangular.py
  (per-site quantities normalized consistently -- verified algebraically
  correct in that script's review), kept identical here for continuity.
- Updates use an *exact* checkerboard (even/odd sublattice) decomposition of
  single-spin-flip Metropolis dynamics: in a 1D nearest-neighbor chain, every
  even site's neighbors are odd sites and vice versa, so flipping all even
  sites simultaneously (using the currently-fixed odd sublattice) is
  mathematically identical to flipping them one at a time in any order. This
  is not an approximation -- it's the same Markov chain, just vectorized so
  L=1024 chains and many replicas are cheap (benchmarked at ~0.02-0.05 ms per
  full sweep).
- Energy/magnetization are recomputed exactly from the spin configuration at
  every measurement sweep (not accumulated incrementally), to eliminate any
  risk of incremental bookkeeping drift over long runs.
- Every (L, T) point is run with N_REPLICAS independent runs (independent
  random seeds via numpy's SeedSequence spawning), and results are saved
  per-replica. Downstream analysis reports mean +/- SEM across replicas rather
  than trusting a single run -- this is the primary source of error bars.
- Raw per-replica data is saved to data/raw_results.csv together with a
  metadata.json recording every parameter and the master seed, so figures can
  be regenerated (or reanalyzed differently) without rerunning the simulation.
"""

import csv
import json
import os
import time

import numpy as np

# ---------------- parameters ----------------
J = 1.0
K = 1.0  # Boltzmann constant, reduced units
B = 0.0  # zero field

L_VALUES = [16, 32, 64, 128, 256, 512, 1024]
T_VALUES = np.geomspace(0.15, 4.0, 50)  # log-spaced: more resolution at low T,
# where the (T=0) pseudo-critical peak is expected to sit for larger L
N_REPLICAS = 8
EQ_SWEEPS = 2000
MEASURE_SWEEPS = 2000
MASTER_SEED = 20260806

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def checkerboard_sweep(s, L, T, rng):
    """One full sweep = one even half-step + one odd half-step; every site is
    updated exactly once. Exactly equivalent to L single-spin Metropolis
    proposals done sequentially (see module docstring)."""
    for parity in (0, 1):
        idx = np.arange(parity, L, 2)
        left = s[(idx - 1) % L]
        right = s[(idx + 1) % L]
        dE = 2.0 * J * s[idx] * (left + right) + 2.0 * B * s[idx]
        p = np.exp(-dE / (K * T))
        r = rng.uniform(0.0, 1.0, size=idx.size)
        accept = r < p
        s[idx[accept]] *= -1
    return s


def calc_energy(s):
    return -J * np.sum(s * np.roll(s, -1)) - B * np.sum(s)


def calc_magnetization(s):
    return np.sum(s)


def run_one(L, T, seed):
    rng = np.random.default_rng(seed)
    s = rng.choice(np.array([-1, 1], dtype=np.int64), size=L)

    for _ in range(EQ_SWEEPS):
        checkerboard_sweep(s, L, T, rng)

    E_sum = M_sum = E2_sum = M2_sum = 0.0
    for _ in range(MEASURE_SWEEPS):
        checkerboard_sweep(s, L, T, rng)
        E = calc_energy(s)
        M = calc_magnetization(s)
        E_sum += E
        M_sum += abs(M)
        E2_sum += E * E
        M2_sum += M * M

    n = MEASURE_SWEEPS
    avg_E = E_sum / (n * L)
    avg_M = M_sum / (n * L)
    avg_E2 = E2_sum / (n * L)
    avg_M2 = M2_sum / (n * L)
    specific_heat = (avg_E2 - L * (avg_E ** 2)) / (K * T ** 2)
    susceptibility = (avg_M2 - L * (avg_M ** 2)) / (K * T)
    return avg_E, avg_M, avg_E2, avg_M2, specific_heat, susceptibility


def record_burnin_trace(L=256, T=0.3, seed=MASTER_SEED - 1, n_sweeps=None):
    """Track energy per sweep for one representative (L,T) so equilibration
    can be visually verified rather than just assumed."""
    n_sweeps = n_sweeps or (EQ_SWEEPS + MEASURE_SWEEPS)
    rng = np.random.default_rng(seed)
    s = rng.choice(np.array([-1, 1], dtype=np.int64), size=L)
    energies = np.empty(n_sweeps)
    for i in range(n_sweeps):
        checkerboard_sweep(s, L, T, rng)
        energies[i] = calc_energy(s) / L
    path = os.path.join(DATA_DIR, "burnin_trace.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sweep", "energy_per_site"])
        for i, e in enumerate(energies):
            w.writerow([i, e])
    print(f"Saved burn-in trace (L={L}, T={T}) to {path}")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    metadata = dict(
        J=J, K=K, B=B,
        L_VALUES=L_VALUES,
        T_VALUES=T_VALUES.tolist(),
        N_REPLICAS=N_REPLICAS,
        EQ_SWEEPS=EQ_SWEEPS,
        MEASURE_SWEEPS=MEASURE_SWEEPS,
        MASTER_SEED=MASTER_SEED,
        boundary_conditions="periodic (chain), open trivially in y since Ly=1",
        update_rule="exact checkerboard (even/odd sublattice) Metropolis",
    )
    with open(os.path.join(DATA_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print("Recording burn-in diagnostic...")
    record_burnin_trace()

    total_runs = len(L_VALUES) * len(T_VALUES) * N_REPLICAS
    ss = np.random.SeedSequence(MASTER_SEED)
    child_seeds = ss.spawn(total_runs)

    out_path = os.path.join(DATA_DIR, "raw_results.csv")
    t_start = time.time()
    run_idx = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["L", "T", "replica", "seed_index", "avg_E", "avg_M", "avg_E2",
                    "avg_M2", "specific_heat", "susceptibility"])
        for L in L_VALUES:
            for T in T_VALUES:
                for rep in range(N_REPLICAS):
                    seed = child_seeds[run_idx]
                    this_run_idx = run_idx
                    run_idx += 1
                    avg_E, avg_M, avg_E2, avg_M2, C, chi = run_one(L, float(T), seed)
                    w.writerow([L, T, rep, this_run_idx, avg_E, avg_M, avg_E2,
                                avg_M2, C, chi])
                    if run_idx % 200 == 0:
                        f.flush()
                        elapsed = time.time() - t_start
                        rate = run_idx / elapsed
                        eta = (total_runs - run_idx) / rate
                        print(f"[{run_idx}/{total_runs}] L={L} T={T:.3f} "
                              f"elapsed={elapsed:.0f}s eta={eta:.0f}s")
    print(f"Done. Raw results written to {out_path}")


if __name__ == "__main__":
    main()
