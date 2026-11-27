"""
Validate sw_cluster.sw_sweep against brute-force exact enumeration on one
small, FIXED multilayer ballistic-deposition geometry (no closed-form
theory exists for this disordered geometry, so this is the substitute --
same approach as exp4_ballistic_monolayer_ising_finitesize/
exact_enumeration_check.py, generalized to n_layers>1 and to SW instead of
Metropolis). Also runs Metropolis on the same geometry at the SAME
temperatures for a three-way cross-check, since Metropolis is trustworthy
away from the slow-coarsening low-T regime found in burnin_probe.py.
"""

import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from deposition_multilayer import deposit_multilayer
from ising_mc import assign_spins, calc_energy, calc_magnetization, vectorized_4color_sweep
from sw_cluster import sw_sweep

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")

L, N_LAYERS = 6, 3
GEOM_SEED = 12345
J, K = 1.0, 1.0
T_VALUES = np.array([0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
SW_EQ_SWEEPS, SW_MEASURE_SWEEPS, SW_REPLICAS = 500, 2000, 10
MC_EQ_SWEEPS, MC_MEASURE_SWEEPS, MC_REPLICAS = 2000, 4000, 10


def exact_thermodynamics(particles, actual_height, L, T):
    N = len(particles)
    Es = np.empty(2 ** N)
    Ms = np.empty(2 ** N)
    for idx, bits in enumerate(itertools.product([-1, 1], repeat=N)):
        s = np.zeros((actual_height, L), dtype=np.int64)
        s[particles[:, 0], particles[:, 1]] = bits
        Es[idx] = calc_energy(s, J=J)
        Ms[idx] = calc_magnetization(s)

    beta = 1.0 / (K * T)
    w = np.exp(-beta * (Es - Es.min()))
    Z = w.sum()
    avg_E = np.sum(Es * w) / Z
    avg_E2 = np.sum(Es ** 2 * w) / Z
    avg_M = np.sum(np.abs(Ms) * w) / Z
    avg_M2 = np.sum(Ms ** 2 * w) / Z
    C = (avg_E2 - avg_E ** 2) / (K * T ** 2) / N
    chi = (avg_M2 - avg_M ** 2) / (K * T) / N
    return avg_E / N, avg_M / N, C, chi


def sw_thermodynamics(particles, actual_height, L, T, seed):
    rng = np.random.default_rng(seed)
    N = len(particles)
    s = assign_spins(particles, actual_height, L, rng)
    for _ in range(SW_EQ_SWEEPS):
        s = sw_sweep(s, T, rng, J=J, K=K)
    E_sum = M_sum = E2_sum = M2_sum = 0.0
    for _ in range(SW_MEASURE_SWEEPS):
        s = sw_sweep(s, T, rng, J=J, K=K)
        E = calc_energy(s, J=J)
        M = calc_magnetization(s)
        E_sum += E; M_sum += abs(M); E2_sum += E * E; M2_sum += M * M
    n = SW_MEASURE_SWEEPS
    avg_E, avg_M = E_sum / n / N, M_sum / n / N
    avg_E2, avg_M2 = E2_sum / n / N, M2_sum / n / N
    C = (avg_E2 - N * avg_E ** 2) / (K * T ** 2)
    chi = (avg_M2 - N * avg_M ** 2) / (K * T)
    return avg_E, avg_M, C, chi


def mc_thermodynamics(particles, actual_height, L, T, seed):
    rng = np.random.default_rng(seed)
    N = len(particles)
    s = assign_spins(particles, actual_height, L, rng)
    for _ in range(MC_EQ_SWEEPS):
        s = vectorized_4color_sweep(s, T, rng, J=J, K=K)
    E_sum = M_sum = E2_sum = M2_sum = 0.0
    for _ in range(MC_MEASURE_SWEEPS):
        s = vectorized_4color_sweep(s, T, rng, J=J, K=K)
        E = calc_energy(s, J=J)
        M = calc_magnetization(s)
        E_sum += E; M_sum += abs(M); E2_sum += E * E; M2_sum += M * M
    n = MC_MEASURE_SWEEPS
    avg_E, avg_M = E_sum / n / N, M_sum / n / N
    avg_E2, avg_M2 = E2_sum / n / N, M2_sum / n / N
    C = (avg_E2 - N * avg_E ** 2) / (K * T ** 2)
    chi = (avg_M2 - N * avg_M ** 2) / (K * T)
    return avg_E, avg_M, C, chi


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    geom_rng = np.random.default_rng(GEOM_SEED)
    h, particles, actual_height = deposit_multilayer(L, N_LAYERS, geom_rng)
    N = len(particles)
    print(f"Fixed geometry: L={L}, n_layers={N_LAYERS}, N={N} particles, actual_height={actual_height}")

    exact_vals = {k: [] for k in ["E", "M", "C", "chi"]}
    sw_vals = {k: [] for k in ["E", "M", "C", "chi"]}
    sw_sems = {k: [] for k in ["E", "M", "C", "chi"]}
    mc_vals = {k: [] for k in ["E", "M", "C", "chi"]}
    mc_sems = {k: [] for k in ["E", "M", "C", "chi"]}

    for T in T_VALUES:
        eE, eM, eC, echi = exact_thermodynamics(particles, actual_height, L, T)
        for k, v in zip(["E", "M", "C", "chi"], [eE, eM, eC, echi]):
            exact_vals[k].append(v)

        sw_reps = np.array([sw_thermodynamics(particles, actual_height, L, T, seed=2000 + r)
                             for r in range(SW_REPLICAS)])
        sw_mean, sw_sem = sw_reps.mean(axis=0), sw_reps.std(axis=0, ddof=1) / np.sqrt(SW_REPLICAS)
        for k, m, s_ in zip(["E", "M", "C", "chi"], sw_mean, sw_sem):
            sw_vals[k].append(m); sw_sems[k].append(s_)

        mc_reps = np.array([mc_thermodynamics(particles, actual_height, L, T, seed=3000 + r)
                             for r in range(MC_REPLICAS)])
        mc_mean, mc_sem = mc_reps.mean(axis=0), mc_reps.std(axis=0, ddof=1) / np.sqrt(MC_REPLICAS)
        for k, m, s_ in zip(["E", "M", "C", "chi"], mc_mean, mc_sem):
            mc_vals[k].append(m); mc_sems[k].append(s_)

        print(f"T={T:.2f}  exact: E={eE:+.4f} M={eM:.4f} C={eC:.4f} chi={echi:.4f}   "
              f"SW: E={sw_mean[0]:+.4f}+/-{sw_sem[0]:.4f} M={sw_mean[1]:.4f}+/-{sw_sem[1]:.4f} "
              f"C={sw_mean[2]:.4f}+/-{sw_sem[2]:.4f} chi={sw_mean[3]:.4f}+/-{sw_sem[3]:.4f}   "
              f"Metropolis: E={mc_mean[0]:+.4f}+/-{mc_sem[0]:.4f} M={mc_mean[1]:.4f}+/-{mc_sem[1]:.4f}")

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    labels = ["E per site", "<|M|> per site", "specific heat C", "susceptibility chi"]
    for ax, key, label in zip(axes, ["E", "M", "C", "chi"], labels):
        ax.plot(T_VALUES, exact_vals[key], "k-", lw=1.5, label="exact enumeration")
        ax.errorbar(T_VALUES, sw_vals[key], yerr=sw_sems[key], fmt="o", ms=5,
                     color="tab:red", label="Swendsen-Wang (same geometry)")
        ax.errorbar(T_VALUES, mc_vals[key], yerr=mc_sems[key], fmt="s", ms=4,
                     color="tab:blue", alpha=0.7, label="Metropolis (same geometry)")
        ax.set_xlabel("T")
        ax.set_title(label)
        ax.legend(fontsize=7)
    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "exact_enumeration_check.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
