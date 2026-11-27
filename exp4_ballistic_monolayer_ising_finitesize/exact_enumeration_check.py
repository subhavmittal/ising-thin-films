"""
Machinery-validation diagnostic (run once, not part of the main L-sweep):
for one small, FIXED deposited geometry (L=8, N=8 particles), brute-force
enumerate all 2^N spin configurations to get exact Z, <E>, <|M|>, C, chi at
a handful of temperatures, and compare against Monte Carlo run on that exact
same frozen geometry.

Since there's no exact theory for the disordered/random geometry in general
(unlike Experiments 1-2's exact solutions), this is the closest available
substitute: it validates the energy formula, neighbor bookkeeping, and MC
acceptance rule exactly, for a specific fixed lattice, before trusting the
same code on larger L where enumeration is infeasible (2^N is only
tractable for N of order 10-20).
"""

import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from deposition_ising import (calc_energy, calc_magnetization,
                               deposit_monolayer, vectorized_4color_sweep)

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")

L = 8
GEOM_SEED = 12345
J, K, B = 1.0, 1.0, 0.0
T_VALUES = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
MC_EQ_SWEEPS = 2000
MC_MEASURE_SWEEPS = 4000
MC_REPLICAS = 10


def exact_thermodynamics(particles, actual_height, L, T):
    N = len(particles)
    Es = np.empty(2 ** N)
    Ms = np.empty(2 ** N)
    for idx, bits in enumerate(itertools.product([-1, 1], repeat=N)):
        s = np.zeros((actual_height, L), dtype=np.int64)
        s[particles[:, 0], particles[:, 1]] = bits
        Es[idx] = calc_energy(s, J=J, B=B)
        Ms[idx] = calc_magnetization(s)

    beta = 1.0 / (K * T)
    w = np.exp(-beta * (Es - Es.min()))  # shift for numerical stability
    Z = w.sum()
    avg_E = np.sum(Es * w) / Z
    avg_E2 = np.sum(Es ** 2 * w) / Z
    avg_M = np.sum(np.abs(Ms) * w) / Z
    avg_M2 = np.sum(Ms ** 2 * w) / Z
    C = (avg_E2 - avg_E ** 2) / (K * T ** 2) / N
    chi = (avg_M2 - avg_M ** 2) / (K * T) / N
    return avg_E / N, avg_M / N, C, chi


def mc_thermodynamics(particles, actual_height, L, T, seed):
    rng = np.random.default_rng(seed)
    N = len(particles)
    s = assign_spins_local(particles, actual_height, L, rng)
    for _ in range(MC_EQ_SWEEPS):
        s = vectorized_4color_sweep(s, T, rng, J=J, K=K, B=B)
    E_sum = M_sum = E2_sum = M2_sum = 0.0
    for _ in range(MC_MEASURE_SWEEPS):
        s = vectorized_4color_sweep(s, T, rng, J=J, K=K, B=B)
        E = calc_energy(s, J=J, B=B)
        M = calc_magnetization(s)
        E_sum += E
        M_sum += abs(M)
        E2_sum += E * E
        M2_sum += M * M
    n = MC_MEASURE_SWEEPS
    avg_E, avg_M = E_sum / n / N, M_sum / n / N
    avg_E2, avg_M2 = E2_sum / n / N, M2_sum / n / N
    C = (avg_E2 - N * avg_E ** 2) / (K * T ** 2)
    chi = (avg_M2 - N * avg_M ** 2) / (K * T)
    return avg_E, avg_M, C, chi


def assign_spins_local(particles, actual_height, L, rng):
    s = np.zeros((actual_height, L), dtype=np.int64)
    spins = rng.choice(np.array([-1, 1], dtype=np.int64), size=len(particles))
    s[particles[:, 0], particles[:, 1]] = spins
    return s


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    geom_rng = np.random.default_rng(GEOM_SEED)
    h, particles, actual_height = deposit_monolayer(L, geom_rng)
    N = len(particles)
    print(f"Fixed geometry: L={L}, N={N} particles, actual_height={actual_height}")

    exact_E, exact_M, exact_C, exact_chi = [], [], [], []
    mc_E, mc_M, mc_C, mc_chi = [], [], [], []
    mc_E_sem, mc_M_sem, mc_C_sem, mc_chi_sem = [], [], [], []

    for T in T_VALUES:
        eE, eM, eC, echi = exact_thermodynamics(particles, actual_height, L, T)
        exact_E.append(eE); exact_M.append(eM); exact_C.append(eC); exact_chi.append(echi)

        reps = np.array([mc_thermodynamics(particles, actual_height, L, T, seed=1000 + r)
                          for r in range(MC_REPLICAS)])
        means = reps.mean(axis=0)
        sems = reps.std(axis=0, ddof=1) / np.sqrt(MC_REPLICAS)
        mc_E.append(means[0]); mc_M.append(means[1]); mc_C.append(means[2]); mc_chi.append(means[3])
        mc_E_sem.append(sems[0]); mc_M_sem.append(sems[1]); mc_C_sem.append(sems[2]); mc_chi_sem.append(sems[3])

        print(f"T={T:.2f}  exact: E={eE:+.4f} M={eM:.4f} C={eC:.4f} chi={echi:.4f}   "
              f"MC: E={means[0]:+.4f}+/-{sems[0]:.4f} M={means[1]:.4f}+/-{sems[1]:.4f} "
              f"C={means[2]:.4f}+/-{sems[2]:.4f} chi={means[3]:.4f}+/-{sems[3]:.4f}")

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    labels = ["E per site", "<|M|> per site", "specific heat C", "susceptibility chi"]
    exacts = [exact_E, exact_M, exact_C, exact_chi]
    mcs = [mc_E, mc_M, mc_C, mc_chi]
    sems = [mc_E_sem, mc_M_sem, mc_C_sem, mc_chi_sem]
    for ax, label, exact_vals, mc_vals, sem_vals in zip(axes, labels, exacts, mcs, sems):
        ax.plot(T_VALUES, exact_vals, "k-", lw=1.5, label="exact enumeration")
        ax.errorbar(T_VALUES, mc_vals, yerr=sem_vals, fmt="o", ms=5, color="tab:red", label="MC (same geometry)")
        ax.set_xlabel("T")
        ax.set_title(label)
        ax.legend(fontsize=8)
    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "exact_enumeration_check.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
