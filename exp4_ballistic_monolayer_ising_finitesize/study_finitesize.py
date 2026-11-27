"""
Experiment 4: finite-size Ising scaling on a ballistic-deposited monolayer.

Question: Experiment 1 showed a strictly flat 1D chain has T_c=0 (a domain
wall costs O(1), not O(L)). A ballistic-deposition "monolayer" (n_dep_rows=1)
is NOT strictly 1D -- lateral sticking occasionally stacks particles 2-5
high (confirmed in Experiment 3), giving real vertical NN/NNN bonds a flat
chain never has. Does that morphological roughness alone produce a genuine
finite T_c, or does the system still behave like the flat 1D case? This is
a genuinely open question -- unlike Experiments 1-2, there's no exact theory
to check the answer against, so analyze_and_plot.py computes both possible
diagnostic signatures (peak-location extrapolation AND peak-height scaling)
without presupposing which one the data will show.

Method notes
------------
- Each replica = one independent ballistic-deposition geometry (quenched
  disorder) PLUS independent thermal Monte Carlo runs at every T for that
  fixed geometry -- the standard convention for a disordered system (same
  sample measured across the full T range, then averaged over samples/
  replicas), rather than re-randomizing the geometry at every T (which would
  inject extra, inconsistent disorder-averaging noise between adjacent T
  points measured on different geometries).
- Update rule: exact vectorized 4-coloring Metropolis (deposition_ising.py),
  the correct generalization of Experiments 1-2's checkerboard trick to NNN
  (non-bipartite) interactions. Validated against brute-force exact
  enumeration on a small fixed geometry (exact_enumeration_check.py) --
  which caught and fixed a real bug: a FIXED color-processing order biased
  <E>/<C>/<chi> on this sparse/void geometry (some sites have exactly-zero
  local field and so flip deterministically every sweep, resonating with a
  fixed cycle); randomizing the order each sweep fixed it.
- Every (L, T) point is run with N_REPLICAS independent geometries, results
  saved per-replica; downstream analysis reports mean +/- SEM across
  replicas.
- Raw per-replica data is saved to data/raw_results.csv together with
  data/metadata.json recording every parameter and the master seeds, so
  figures can be regenerated without rerunning any Monte Carlo.
"""

import csv
import json
import os
import time

import numpy as np

from deposition_ising import (assign_spins, calc_energy, calc_magnetization,
                               deposit_monolayer, vectorized_4color_sweep)

J, K, B = 1.0, 1.0, 0.0

L_VALUES = [16, 32, 64, 128, 256, 512]
T_VALUES = np.linspace(0.2, 6.0, 50)  # linear: no prior hypothesis for where
# (if anywhere) a transition sits, unlike Exp 1 (near T=0) or Exp 2 (known exactly)
N_REPLICAS = 8
EQ_SWEEPS = 2000
MEASURE_SWEEPS = 2000
MASTER_SEED = 20260807

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def run_one(particles, actual_height, L, T, seed):
    rng = np.random.default_rng(seed)
    N = len(particles)
    s = assign_spins(particles, actual_height, L, rng)

    for _ in range(EQ_SWEEPS):
        s = vectorized_4color_sweep(s, T, rng, J=J, K=K, B=B)

    E_sum = M_sum = E2_sum = M2_sum = 0.0
    for _ in range(MEASURE_SWEEPS):
        s = vectorized_4color_sweep(s, T, rng, J=J, K=K, B=B)
        E = calc_energy(s, J=J, B=B)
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


def record_burnin_trace(L=512, T=0.2, geom_seed=MASTER_SEED - 1, mc_seed=MASTER_SEED - 2,
                         n_sweeps=None):
    """Track energy per sweep at the lowest T (hardest to equilibrate: slow
    domain-wall dynamics, same rationale as Experiment 1) for one
    representative geometry, so equilibration can be visually verified."""
    n_sweeps = n_sweeps or (EQ_SWEEPS + MEASURE_SWEEPS)
    geom_rng = np.random.default_rng(geom_seed)
    _, particles, actual_height = deposit_monolayer(L, geom_rng)
    N = len(particles)
    rng = np.random.default_rng(mc_seed)
    s = assign_spins(particles, actual_height, L, rng)
    energies = np.empty(n_sweeps)
    for i in range(n_sweeps):
        s = vectorized_4color_sweep(s, T, rng, J=J, K=K, B=B)
        energies[i] = calc_energy(s, J=J, B=B) / N
    path = os.path.join(DATA_DIR, "burnin_trace.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sweep", "energy_per_site"])
        for i, e in enumerate(energies):
            w.writerow([i, e])
    print(f"Saved burn-in trace (L={L}, T={T}, N={N} particles) to {path}")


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
        boundary_conditions="periodic (lateral), open (height)",
        interactions="NNN (8-neighbor, king-move)",
        deposition="ballistic, single monolayer (n_dep_rows=1, N=L particles)",
        update_rule="exact vectorized 4-coloring Metropolis, randomized color order per sweep",
        replica_convention="each replica = independent deposition geometry, measured across all T",
    )
    with open(os.path.join(DATA_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print("Recording burn-in diagnostic (L=512, T=0.2, lowest T)...")
    record_burnin_trace()

    geom_ss = np.random.SeedSequence(MASTER_SEED)
    geom_seeds = geom_ss.spawn(len(L_VALUES) * N_REPLICAS)
    mc_ss = np.random.SeedSequence(MASTER_SEED + 1)
    mc_seeds = mc_ss.spawn(len(L_VALUES) * N_REPLICAS * len(T_VALUES))

    total_runs = len(L_VALUES) * N_REPLICAS * len(T_VALUES)
    out_path = os.path.join(DATA_DIR, "raw_results.csv")
    t_start = time.time()
    run_idx = 0
    geom_idx = 0
    mc_idx = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["L", "T", "replica", "N_particles", "actual_height", "avg_E", "avg_M",
                    "avg_E2", "avg_M2", "specific_heat", "susceptibility"])
        for L in L_VALUES:
            for rep in range(N_REPLICAS):
                geom_rng = np.random.default_rng(geom_seeds[geom_idx])
                geom_idx += 1
                _, particles, actual_height = deposit_monolayer(L, geom_rng)
                N_particles = len(particles)
                for T in T_VALUES:
                    seed = mc_seeds[mc_idx]
                    mc_idx += 1
                    run_idx += 1
                    avg_E, avg_M, avg_E2, avg_M2, C, chi = run_one(
                        particles, actual_height, L, float(T), seed)
                    w.writerow([L, T, rep, N_particles, actual_height, avg_E, avg_M,
                                avg_E2, avg_M2, C, chi])
                    if run_idx % 200 == 0:
                        f.flush()
                        elapsed = time.time() - t_start
                        rate = run_idx / elapsed
                        eta = (total_runs - run_idx) / rate
                        print(f"[{run_idx}/{total_runs}] L={L} rep={rep} T={T:.3f} "
                              f"elapsed={elapsed:.0f}s eta={eta:.0f}s")
    print(f"Done. Raw results written to {out_path}")


if __name__ == "__main__":
    main()
