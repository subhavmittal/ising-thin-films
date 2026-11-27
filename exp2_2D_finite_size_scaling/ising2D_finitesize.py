"""
Experiment 2: finite-size scaling of the 2D Ising model (square lattice,
periodic boundary conditions), validated against Onsager's exact solution.

Question: unlike the 1D chain (Experiment 1, T_c=0, no finite-T transition),
the 2D square-lattice Ising model has a genuine finite-temperature continuous
phase transition at T_c = 2J / (K ln(1+sqrt(2))) ~ 2.269 (Onsager 1944), with
exactly known critical exponents (beta=1/8, gamma=7/4, nu=1, alpha=0). This
experiment checks whether our simulation machinery reproduces that exact
transition -- both the bulk thermodynamics (energy, specific heat, spontaneous
magnetization, all compared to the closed-form Onsager solution) and the
finite-size scaling behavior (peak locations drifting to T_c as L^-1, peak
heights growing as predicted by the exact exponents, and a genuine data
collapse using those exponents). This validates the computational machinery
itself before moving on to the ballistic-deposition thin-film thickness scan
experiment, where no exact solution will be available to check against.

Method notes
------------
- Periodic boundary conditions in both directions (standard finite-size
  scaling practice, same rationale as Experiment 1: removes open-boundary
  corrections so L-dependence reflects bulk finite-size physics).
- Update rule: Swendsen-Wang cluster algorithm, NOT single-spin Metropolis.
  Near a real critical point, single-spin-flip dynamics suffer critical
  slowing down (autocorrelation time tau ~ L^z with z~2.17 for 2D Metropolis),
  which makes independent measurements near T_c prohibitively expensive.
  Cluster algorithms (Swendsen-Wang / Wolff) have a much smaller dynamical
  exponent (z~0.25) and eliminate this problem almost entirely. See
  autocorrelation_benchmark.py for a direct, quantitative comparison of the
  two algorithms' autocorrelation times at T_c that justifies this choice.
- Swendsen-Wang is implemented here as an *exact* algorithm (not an
  approximation of the Gibbs measure): for every nearest-neighbor bond
  between aligned spins, the bond is "frozen" independently with probability
  p = 1 - exp(-2J/KT) (the Fortuin-Kasteleyn representation); all spins in
  each resulting connected cluster (found via a sparse graph over the whole
  lattice, scipy.sparse.csgraph.connected_components -- vectorized, no
  Python-level loop over clusters) are flipped together with probability 1/2,
  independently per cluster. This satisfies detailed balance with respect to
  the same Ising Gibbs measure as single-spin Metropolis. Benchmarked at
  ~1.5 ms/sweep even at L=128 on this machine.
- Energy/magnetization are recomputed exactly from the spin configuration at
  every measurement sweep (not accumulated incrementally), matching
  Experiment 1's convention.
- Every (L, T) point is run with N_REPLICAS independent runs (independent
  random seeds via numpy's SeedSequence spawning); downstream analysis
  reports mean +/- SEM across replicas.
- Raw per-replica data is saved to data/raw_results.csv together with
  data/metadata.json recording every parameter and the master seed, so
  figures can be regenerated without rerunning the simulation.
"""

import csv
import json
import os
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# ---------------- parameters ----------------
J = 1.0
K = 1.0  # Boltzmann constant, reduced units
B = 0.0  # zero field

TC_EXACT = 2.0 * J / (K * np.log(1.0 + np.sqrt(2.0)))  # ~2.269185

L_VALUES = [16, 32, 64, 128, 256]
T_VALUES = np.linspace(1.6, 3.0, 60)  # linear grid bracketing T_c on both sides
N_REPLICAS = 8
EQ_SWEEPS = 300
MEASURE_SWEEPS = 600
MASTER_SEED = 20260807

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def sw_sweep(s, L, T, rng, J=J, K=K):
    """One Swendsen-Wang cluster sweep: freeze aligned bonds with prob
    p=1-exp(-2J/KT), find connected components over the WHOLE lattice at
    once via a sparse graph, flip each cluster independently w.p. 1/2.
    Exact (detailed-balance-satisfying) update, not an approximation."""
    N = L * L
    p = 1.0 - np.exp(-2.0 * J / (K * T))
    idx = np.arange(N).reshape(L, L)
    right = np.roll(idx, -1, axis=1)
    down = np.roll(idx, -1, axis=0)

    aligned_h = s == np.roll(s, -1, axis=1)
    aligned_v = s == np.roll(s, -1, axis=0)
    act_h = aligned_h & (rng.random((L, L)) < p)
    act_v = aligned_v & (rng.random((L, L)) < p)

    rows = np.concatenate([idx[act_h], idx[act_v]])
    cols = np.concatenate([right[act_h], down[act_v]])
    data = np.ones(rows.size, dtype=np.uint8)
    graph = coo_matrix((data, (rows, cols)), shape=(N, N))
    n_comp, labels = connected_components(graph, directed=False)

    flips = rng.choice(np.array([1, -1], dtype=np.int64), size=n_comp)
    s *= flips[labels].reshape(L, L)
    return s


def calc_energy(s):
    return -J * (np.sum(s * np.roll(s, -1, axis=0)) +
                 np.sum(s * np.roll(s, -1, axis=1))) - B * np.sum(s)


def calc_magnetization(s):
    return np.sum(s)


def run_one(L, T, seed):
    rng = np.random.default_rng(seed)
    N = L * L
    s = rng.choice(np.array([-1, 1], dtype=np.int64), size=(L, L))

    for _ in range(EQ_SWEEPS):
        sw_sweep(s, L, T, rng)

    E_sum = M_sum = E2_sum = M2_sum = 0.0
    for _ in range(MEASURE_SWEEPS):
        sw_sweep(s, L, T, rng)
        E = calc_energy(s)
        M = calc_magnetization(s)
        E_sum += E
        M_sum += abs(M)
        E2_sum += E * E
        M2_sum += M * M

    n = MEASURE_SWEEPS
    avg_E = E_sum / (n * N)
    avg_M = M_sum / (n * N)
    avg_E2 = E2_sum / (n * N)
    avg_M2 = M2_sum / (n * N)
    specific_heat = (avg_E2 - N * (avg_E ** 2)) / (K * T ** 2)
    susceptibility = (avg_M2 - N * (avg_M ** 2)) / (K * T)
    return avg_E, avg_M, avg_E2, avg_M2, specific_heat, susceptibility


def record_burnin_trace(L=64, T=TC_EXACT, seed=MASTER_SEED - 1, n_sweeps=None):
    """Track energy per sweep at T_c (the hardest point to equilibrate,
    since the correlation length is largest there) for one representative L,
    so equilibration can be visually verified rather than just assumed."""
    n_sweeps = n_sweeps or (EQ_SWEEPS + MEASURE_SWEEPS)
    rng = np.random.default_rng(seed)
    N = L * L
    s = rng.choice(np.array([-1, 1], dtype=np.int64), size=(L, L))
    energies = np.empty(n_sweeps)
    for i in range(n_sweeps):
        sw_sweep(s, L, T, rng)
        energies[i] = calc_energy(s) / N
    path = os.path.join(DATA_DIR, "burnin_trace.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sweep", "energy_per_site"])
        for i, e in enumerate(energies):
            w.writerow([i, e])
    print(f"Saved burn-in trace (L={L}, T={T:.4f}) to {path}")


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
        TC_EXACT=TC_EXACT,
        boundary_conditions="periodic (both directions)",
        update_rule="Swendsen-Wang cluster algorithm (exact, vectorized via "
                     "scipy.sparse.csgraph.connected_components)",
    )
    with open(os.path.join(DATA_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"T_c (exact, Onsager) = {TC_EXACT:.6f}")
    print("Recording burn-in diagnostic at T_c...")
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
