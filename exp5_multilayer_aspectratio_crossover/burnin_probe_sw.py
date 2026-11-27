"""
Re-run of burnin_probe.py's same worst-case combo (L=128, r=2, T=0.2) using
sw_sweep instead of vectorized_4color_sweep, to confirm SW actually fixes
the equilibration failure found with Metropolis before committing the main
study's parameter grid to it.
"""

import time

import numpy as np

from deposition_multilayer import deposit_multilayer
from ising_mc import assign_spins, calc_energy
from sw_cluster import sw_sweep

L, r, T = 128, 2.0, 0.2
n_layers = round(r * L)

geom_rng = np.random.default_rng(11)
_, particles, actual_height = deposit_multilayer(L, n_layers, geom_rng)
print(f"L={L} r={r} n_layers={n_layers} actual_height={actual_height} particles={len(particles)}")

mc_rng = np.random.default_rng(22)
s = assign_spins(particles, actual_height, L, mc_rng)
N = len(particles)

n_sweeps = 500
energies = np.empty(n_sweeps)
t0 = time.time()
for i in range(n_sweeps):
    s = sw_sweep(s, T, mc_rng)
    energies[i] = calc_energy(s) / N
t_sweep = (time.time() - t0) / n_sweeps

for chunk_start in range(0, n_sweeps, 25):
    chunk = energies[chunk_start:chunk_start + 25]
    print(f"sweeps {chunk_start:4d}-{chunk_start+25:4d}: mean E/N = {chunk.mean():.5f}")

print(f"\n{t_sweep*1000:.2f} ms/sweep")
