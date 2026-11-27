"""
Bulk hysteresis engine, 1D chain and 2D square lattice, NN, periodic BC.

Deliberately separate from the rest of the project's machinery: hysteresis is
a non-equilibrium, history-dependent phenomenon, so it needs local
single-spin-flip (Metropolis) dynamics, NOT the Swendsen-Wang cluster
algorithm used everywhere else in this project. SW cluster moves erase
metastability/memory by design (that's exactly why they were adopted for
equilibration elsewhere) -- they have no meaningful notion of physical time
and would let the system jump straight through free-energy barriers that
real (or Metropolis) dynamics takes exponentially long to cross. Using SW
here would silently destroy the very physics being measured.

Checkerboard (bipartite sublattice) updates are used purely as a numpy
vectorization trick -- both the 1D ring and 2D square lattice are bipartite,
so all "even" sites can be updated in parallel (their neighbors are all
"odd" and therefore held fixed during that half-sweep), then all "odd"
sites. This is mathematically identical to sequential single-spin Metropolis,
just reordered within a sweep; it does not change the dynamics or the
physics, only the wall-clock cost.
"""

import numpy as np


def metropolis_sweep_1d(s, T, B, J, rng):
    N = len(s)
    for parity in (0, 1):
        idx = np.arange(parity, N, 2)
        neighbor_sum = s[(idx - 1) % N] + s[(idx + 1) % N]
        dE = 2.0 * s[idx] * (J * neighbor_sum + B)
        r = rng.random(len(idx))
        flip = r < np.exp(-dE / T)
        s[idx] = np.where(flip, -s[idx], s[idx])
    return s


def metropolis_sweep_2d(s, T, B, J, rng):
    L = s.shape[0]
    parity_grid = (np.add.outer(np.arange(L), np.arange(L)) % 2)
    for parity in (0, 1):
        mask = parity_grid == parity
        neighbor_sum = (np.roll(s, 1, axis=0) + np.roll(s, -1, axis=0)
                         + np.roll(s, 1, axis=1) + np.roll(s, -1, axis=1))
        dE = 2.0 * s * (J * neighbor_sum + B)
        r = rng.random(s.shape)
        flip = mask & (r < np.exp(-dE / T))
        s = np.where(flip, -s, s)
    return s


def run_hysteresis_loop(dim, size, T, B_max, dB, sweeps_per_step, J=1.0, seed=0):
    """Trace one full hysteresis loop: saturate at -B_max, ramp up to +B_max,
    ramp back down to -B_max. Configuration is carried over between field
    steps (never reset) -- this is what encodes history-dependence."""
    rng = np.random.default_rng(seed)
    sweep_fn = metropolis_sweep_1d if dim == 1 else metropolis_sweep_2d
    if dim == 1:
        s = -np.ones(size, dtype=np.int8)
    else:
        s = -np.ones((size, size), dtype=np.int8)

    def branch(B_start, B_end, step):
        nonlocal s
        n_steps = int(round(abs(B_end - B_start) / abs(step))) + 1
        Bs = B_start + step * np.arange(n_steps)
        Ms = np.empty(n_steps)
        for k, B in enumerate(Bs):
            for _ in range(sweeps_per_step):
                s = sweep_fn(s, T, float(B), J, rng)
            Ms[k] = s.mean()
        return Bs, Ms

    B_up, M_up = branch(-B_max, B_max, dB)
    B_down, M_down = branch(B_max, -B_max, -dB)
    return B_up, M_up, B_down, M_down


def loop_area(B_up, M_up, B_down, M_down):
    """Signed area enclosed by the loop via the shoelace formula (independent
    of dB step direction bookkeeping); always non-negative for a proper
    up-then-down loop."""
    B = np.concatenate([B_up, B_down])
    M = np.concatenate([M_up, M_down])
    return 0.5 * abs(np.sum(B * np.roll(M, -1) - np.roll(B, -1) * M))
