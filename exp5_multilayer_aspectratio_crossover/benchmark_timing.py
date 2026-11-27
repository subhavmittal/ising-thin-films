"""
Quick timing benchmark to inform Experiment 5's main-study parameter grid,
BEFORE committing to a compute budget. Height now scales with L (fixed
aspect ratio r=n_layers/L), unlike Experiment 4's near-monolayer films, so
per-sweep cost scales like L*actual_height instead of just L -- this
measures the real cost rather than guessing from Experiment 4's numbers.
"""

import time

import numpy as np

from deposition_multilayer import deposit_multilayer, occupancy_grid
from ising_mc import assign_spins, calc_energy, vectorized_4color_sweep

rng = np.random.default_rng(1)

for L, r in [(64, 0.5), (128, 0.5), (128, 2), (256, 2)]:
    n_layers = max(1, round(r * L))
    t0 = time.time()
    _, particles, actual_height = deposit_multilayer(L, n_layers, rng)
    t_dep = time.time() - t0

    s = assign_spins(particles, actual_height, L, rng)
    N = len(particles)

    n_bench = 20
    t0 = time.time()
    for _ in range(n_bench):
        s = vectorized_4color_sweep(s, 2.0, rng)
    t_sweep = (time.time() - t0) / n_bench

    print(f"L={L:4d} r={r:4.1f} n_layers={n_layers:5d} actual_height={actual_height:5d} "
          f"sites={L*actual_height:8d} particles={N:8d} | "
          f"deposit={t_dep:6.3f}s sweep={t_sweep*1000:7.2f}ms/sweep")
