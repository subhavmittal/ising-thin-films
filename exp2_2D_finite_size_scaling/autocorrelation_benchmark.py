"""
Methodology-justification diagnostic (run once, not part of the main
simulation/analysis pipeline): quantitatively compares the autocorrelation
time of single-spin checkerboard Metropolis dynamics against the
Swendsen-Wang cluster algorithm, at T=T_c, for a fixed lattice size.

This is the concrete evidence behind the choice of update rule used in
ising2D_finitesize.py. Near a genuine critical point, local-update dynamics
suffer critical slowing down: the autocorrelation time scales as tau ~ L^z
with z~2.17 for 2D Metropolis, meaning consecutive sweeps are highly
correlated and many sweeps must be discarded between "independent"
measurements. Cluster algorithms (Swendsen-Wang here) flip whole
percolation-like clusters at once and have a much smaller dynamical exponent
(z~0.25), decorrelating in O(1) sweeps even exactly at T_c.

Both algorithms target the identical Ising Gibbs measure (checkerboard
Metropolis is an exact vectorization of sequential single-spin Metropolis;
Swendsen-Wang is an exact Fortuin-Kasteleyn cluster algorithm) -- this
benchmark is purely about *how many sweeps are needed between independent
measurements*, not about correctness.

Writes figures/autocorrelation_comparison.png directly (self-contained
diagnostic; doesn't follow the simulate/analyze split used for the main
experiment data).
"""

import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ising2D_finitesize import J, K, TC_EXACT, calc_energy, sw_sweep

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")

L = 64
T = TC_EXACT
SEED = 999
N_SWEEPS_SW = 4000
N_SWEEPS_METRO = 4000  # same number of *sweeps* logged, for a fair x-axis
MAX_LAG = 300


def checkerboard_sweep_2d(s, L, T, rng, J=J, K=K):
    """Exact even/odd sublattice (checkerboard) vectorization of sequential
    single-spin Metropolis, for the 2D nearest-neighbor square lattice
    (bipartite w.r.t. nearest-neighbor range, so this is mathematically
    identical to flipping every site one at a time in any order -- same
    justification as the 1D case in Experiment 1)."""
    ii, jj = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    parity_mask = (ii + jj) % 2
    for parity in (0, 1):
        mask = parity_mask == parity
        neighbor_sum = (np.roll(s, 1, axis=0) + np.roll(s, -1, axis=0) +
                         np.roll(s, 1, axis=1) + np.roll(s, -1, axis=1))
        dE = 2.0 * J * s * neighbor_sum
        p = np.exp(-dE / (K * T))
        r = rng.random((L, L))
        accept = mask & (r < p)
        s[accept] *= -1
    return s


def autocorr_function(x, max_lag):
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    var = np.mean(x * x)
    n = len(x)
    ac = np.empty(max_lag)
    for lag in range(max_lag):
        ac[lag] = np.mean(x[:n - lag] * x[lag:]) / var
    return ac


def integrated_autocorr_time(ac):
    """Sum 1 + 2*sum(ac[1:]) up to the first point ac crosses ~0 (standard
    windowing to avoid summing pure noise in the tail)."""
    tau = 1.0
    for lag in range(1, len(ac)):
        if ac[lag] < 0.02:
            break
        tau += 2 * ac[lag]
    return tau


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    N = L * L

    # ---------------- Swendsen-Wang ----------------
    rng = np.random.default_rng(SEED)
    s = rng.choice(np.array([-1, 1], dtype=np.int64), size=(L, L))
    for _ in range(200):
        sw_sweep(s, L, T, rng)
    e_sw = np.empty(N_SWEEPS_SW)
    t0 = time.time()
    for i in range(N_SWEEPS_SW):
        sw_sweep(s, L, T, rng)
        e_sw[i] = calc_energy(s) / N
    t_sw = (time.time() - t0) / N_SWEEPS_SW

    # ---------------- checkerboard Metropolis ----------------
    rng = np.random.default_rng(SEED + 1)
    s = rng.choice(np.array([-1, 1], dtype=np.int64), size=(L, L))
    for _ in range(2000):
        checkerboard_sweep_2d(s, L, T, rng)
    e_metro = np.empty(N_SWEEPS_METRO)
    t0 = time.time()
    for i in range(N_SWEEPS_METRO):
        checkerboard_sweep_2d(s, L, T, rng)
        e_metro[i] = calc_energy(s) / N
    t_metro = (time.time() - t0) / N_SWEEPS_METRO

    ac_sw = autocorr_function(e_sw, MAX_LAG)
    ac_metro = autocorr_function(e_metro, MAX_LAG)
    tau_sw = integrated_autocorr_time(ac_sw)
    tau_metro = integrated_autocorr_time(ac_metro)

    print(f"L={L}, T=T_c={T:.4f}")
    print(f"  Swendsen-Wang:          tau_int = {tau_sw:6.2f} sweeps   "
          f"({t_sw*1e3:.3f} ms/sweep)")
    print(f"  Checkerboard Metropolis: tau_int = {tau_metro:6.2f} sweeps   "
          f"({t_metro*1e3:.3f} ms/sweep)")
    print(f"  -> {tau_metro/tau_sw:.1f}x fewer sweeps needed per independent "
          f"sample with Swendsen-Wang")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    lags = np.arange(MAX_LAG)
    axes[0].plot(lags, ac_metro, label=f"checkerboard Metropolis "
                                        f"(tau={tau_metro:.1f} sweeps)")
    axes[0].plot(lags, ac_sw, label=f"Swendsen-Wang (tau={tau_sw:.1f} sweeps)")
    axes[0].axhline(0, color="gray", lw=0.7)
    axes[0].set_xlabel("lag (sweeps)")
    axes[0].set_ylabel("energy autocorrelation")
    axes[0].set_title(f"Autocorrelation function at T=T_c, L={L}")
    axes[0].legend(fontsize=8)

    axes[1].semilogy(lags, np.clip(ac_metro, 1e-4, None),
                      label="checkerboard Metropolis")
    axes[1].semilogy(lags, np.clip(ac_sw, 1e-4, None), label="Swendsen-Wang")
    axes[1].set_xlabel("lag (sweeps)")
    axes[1].set_ylabel("energy autocorrelation (log scale)")
    axes[1].set_title("Same data, log scale: SW decorrelates within ~O(1) sweeps")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "autocorrelation_comparison.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
