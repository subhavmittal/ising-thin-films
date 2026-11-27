"""
Experiment 5 main study: does a genuine finite-T Ising transition emerge on
the ballistic-deposition multilayer film as film height grows in proportion
to lateral width?

Background/reasoning (see exp5's design discussion): the film geometry here
(one periodic lateral axis + open-BC height) is a *strip*, not a slab -- a
rigorous transfer-matrix argument (same reasoning as Experiment 1's flat
chain) guarantees T_c=0 at every FIXED finite height as L->infinity. A
genuine transition can only emerge in the JOINT limit where height and L
grow together. The natural control parameter is therefore the aspect ratio
r = n_layers/L, held fixed while L (and height = round(r*L)) both increase
-- this is the finite-size-scaling analog of Nightingale's phenomenological
strip-width renormalization, generalized to the ballistic-deposition
lattice's built-in structural disorder (buried voids/overhangs), rather
than a clean strip.

Step 0 (percolation_check.py) already showed the deposition rule's bulk
occupation density (~0.468) sits safely above the 8-neighbor percolation
threshold (~0.407), so a percolating (hence potentially ordering) medium is
geometrically possible in the h~L limit -- this study tests whether the
Ising dynamics on that medium actually shows growing (transition) or
saturating (no transition) specific-heat/susceptibility peaks as L grows,
separately at each fixed r.

Update rule: Swendsen-Wang (sw_cluster.py), not Metropolis. burnin_probe.py
showed Metropolis has a genuine equilibration failure at low T for tall
films (curvature-driven domain coarsening from a random initial condition
is slow and gets slower with system size); exact_enumeration_check.py
validated SW is correct (matches brute-force exact thermodynamics on a
small frozen geometry, including at the coldest T where Metropolis failed)
and burnin_probe_sw.py confirmed SW settles within ~50 sweeps even at the
worst-case combo in this grid (L=128, r=2, T=0.2), where Metropolis was
still drifting after 4000.

Method notes (same conventions as Experiment 4, generalized to n_layers>1
via deposition_multilayer.py):
- Each replica = one independent deposition geometry (quenched disorder)
  measured across the full T range for that same geometry, then averaged
  with the other replicas.
- Raw per-replica data saved to data/raw_results.csv with data/metadata.json
  recording every parameter and the master seeds; analyze_and_plot.py only
  reads this saved data.
"""

import csv
import json
import os
import time

import numpy as np

from deposition_multilayer import deposit_multilayer
from ising_mc import assign_spins, calc_energy, calc_magnetization
from sw_cluster import sw_sweep

J, K = 1.0, 1.0
R_VALUES = [0.125, 0.5, 1, 2]
L_VALUES = [16, 32, 64, 128]
T_VALUES = np.linspace(0.2, 10.0, 30)
N_REPLICAS = 5
EQ_SWEEPS = 300
MEASURE_SWEEPS = 1000
MASTER_SEED = 20260807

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


def record_burnin_trace(L=128, r=2.0, T=0.2, geom_seed=MASTER_SEED - 1,
                         mc_seed=MASTER_SEED - 2, n_sweeps=500):
    """Worst-case combo in the grid (largest L, largest r, coldest T --
    hardest equilibration point, same rationale as Experiments 1 and 4)."""
    n_layers = max(1, round(r * L))
    geom_rng = np.random.default_rng(geom_seed)
    _, particles, actual_height = deposit_multilayer(L, n_layers, geom_rng)
    N = len(particles)
    rng = np.random.default_rng(mc_seed)
    s = assign_spins(particles, actual_height, L, rng)
    energies = np.empty(n_sweeps)
    for i in range(n_sweeps):
        s = sw_sweep(s, T, rng, J=J, K=K)
        energies[i] = calc_energy(s, J=J) / N
    path = os.path.join(DATA_DIR, "burnin_trace.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sweep", "energy_per_site"])
        for i, e in enumerate(energies):
            w.writerow([i, e])
    print(f"Saved burn-in trace (L={L}, r={r}, T={T}, N={N} particles) to {path}")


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
        boundary_conditions="periodic (lateral), open (height)",
        interactions="NNN (8-neighbor, king-move)",
        deposition="ballistic, multilayer (n_layers = round(r*L))",
        update_rule="Swendsen-Wang (Fortuin-Kasteleyn cluster) on the occupied-site "
                     "subgraph; validated vs exact enumeration and vs a documented "
                     "Metropolis equilibration failure (exact_enumeration_check.py, "
                     "burnin_probe.py, burnin_probe_sw.py)",
        replica_convention="each replica = independent deposition geometry, measured across all T",
        aspect_ratio_definition="r = n_layers / L (control parameter); actual_height "
                                 "measured post-hoc per geometry and recorded per row",
        percolation_precheck="percolation_check.py: bulk occupation density ~0.468 vs "
                              "8-neighbor percolation threshold ~0.407 -- percolating "
                              "medium confirmed geometrically possible before this run",
    )
    with open(os.path.join(DATA_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print("Recording burn-in diagnostic (L=128, r=2, T=0.2, worst case)...")
    record_burnin_trace()

    geom_ss = np.random.SeedSequence(MASTER_SEED)
    geom_seeds = geom_ss.spawn(len(R_VALUES) * len(L_VALUES) * N_REPLICAS)
    mc_ss = np.random.SeedSequence(MASTER_SEED + 1)
    mc_seeds = mc_ss.spawn(len(R_VALUES) * len(L_VALUES) * N_REPLICAS * len(T_VALUES))

    total_runs = len(R_VALUES) * len(L_VALUES) * N_REPLICAS * len(T_VALUES)
    out_path = os.path.join(DATA_DIR, "raw_results.csv")
    t_start = time.time()
    run_idx = 0
    geom_idx = 0
    mc_idx = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["r", "L", "T", "replica", "N_particles", "actual_height", "avg_E", "avg_M",
                    "avg_E2", "avg_M2", "specific_heat", "susceptibility"])
        for r in R_VALUES:
            for L in L_VALUES:
                n_layers = max(1, round(r * L))
                for rep in range(N_REPLICAS):
                    geom_rng = np.random.default_rng(geom_seeds[geom_idx])
                    geom_idx += 1
                    _, particles, actual_height = deposit_multilayer(L, n_layers, geom_rng)
                    N_particles = len(particles)
                    for T in T_VALUES:
                        seed = mc_seeds[mc_idx]
                        mc_idx += 1
                        run_idx += 1
                        avg_E, avg_M, avg_E2, avg_M2, C, chi = run_one(
                            particles, actual_height, L, float(T), seed)
                        w.writerow([r, L, T, rep, N_particles, actual_height, avg_E, avg_M,
                                    avg_E2, avg_M2, C, chi])
                        if run_idx % 200 == 0:
                            f.flush()
                            elapsed = time.time() - t_start
                            rate = run_idx / elapsed
                            eta = (total_runs - run_idx) / rate
                            print(f"[{run_idx}/{total_runs}] r={r} L={L} rep={rep} T={T:.3f} "
                                  f"elapsed={elapsed:.0f}s eta={eta:.0f}s")
    print(f"Done. Raw results written to {out_path}")


if __name__ == "__main__":
    main()
