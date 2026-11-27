"""
Quick burn-in probe at the most demanding planned combo (largest aspect
ratio / L in the candidate grid), lowest T (hardest to equilibrate, same
rationale as Experiments 1 and 4), to determine EQ_SWEEPS before committing
the full parameter grid -- rather than reusing Experiment 4's near-monolayer
sweep counts, which may not be enough now that height scales with L.
"""

import numpy as np

from deposition_multilayer import deposit_multilayer, occupancy_grid
from ising_mc import assign_spins, calc_energy, vectorized_4color_sweep

L, r, T = 128, 2.0, 0.2
n_layers = round(r * L)

geom_rng = np.random.default_rng(11)
_, particles, actual_height = deposit_multilayer(L, n_layers, geom_rng)
print(f"L={L} r={r} n_layers={n_layers} actual_height={actual_height} particles={len(particles)}")

mc_rng = np.random.default_rng(22)
s = assign_spins(particles, actual_height, L, mc_rng)
N = len(particles)

n_sweeps = 4000
energies = np.empty(n_sweeps)
for i in range(n_sweeps):
    s = vectorized_4color_sweep(s, T, mc_rng)
    energies[i] = calc_energy(s) / N

for chunk_start in range(0, n_sweeps, 200):
    chunk = energies[chunk_start:chunk_start + 200]
    print(f"sweeps {chunk_start:5d}-{chunk_start+200:5d}: mean E/N = {chunk.mean():.5f}")

np.save("data/burnin_probe_energies.npy", energies)
