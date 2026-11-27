import time

import numpy as np

from deposition_multilayer import deposit_multilayer
from ising_mc import assign_spins
from sw_cluster import sw_sweep

rng = np.random.default_rng(1)

for L, r in [(16, 0.125), (128, 0.125), (16, 2), (32, 2), (64, 2), (128, 2)]:
    n_layers = max(1, round(r * L))
    _, particles, actual_height = deposit_multilayer(L, n_layers, rng)
    s = assign_spins(particles, actual_height, L, rng)
    N = len(particles)

    n_bench = 20
    t0 = time.time()
    for _ in range(n_bench):
        s = sw_sweep(s, 2.0, rng)
    t_sweep = (time.time() - t0) / n_bench

    print(f"L={L:4d} r={r:5.3f} n_layers={n_layers:5d} actual_height={actual_height:5d} "
          f"sites={L*actual_height:8d} particles={N:8d} | sweep={t_sweep*1000:7.2f}ms/sweep")
