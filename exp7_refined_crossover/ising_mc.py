"""
Ising NNN Monte Carlo mechanics for Experiment 5, reused unchanged from
Experiment 4's deposition_ising.py (exp4_ballistic_monolayer_ising_finitesize/):
these functions are agnostic to the occupancy grid's height, so they apply
directly to the multilayer geometries built by deposition_multilayer.py.
See exp4's module docstring for the full derivation/justification of the
4-coloring vectorized update and the randomized-color-order fix.
"""

import numpy as np


def assign_spins(particles, actual_height, L, rng):
    s = np.zeros((actual_height, L), dtype=np.int64)
    spins = rng.choice(np.array([-1, 1], dtype=np.int64), size=len(particles))
    s[particles[:, 0], particles[:, 1]] = spins
    return s


def vectorized_4color_sweep(s, T, rng, J=1.0, K=1.0, B=0.0):
    Ly, Lx = s.shape
    sp = np.zeros((Ly + 2, Lx), dtype=np.int64)
    sp[1:-1, :] = s
    ii, jj = np.meshgrid(np.arange(Ly + 2), np.arange(Lx), indexing="ij")
    colors = [0, 1, 2, 3]
    rng.shuffle(colors)
    for color in colors:
        left = np.roll(sp, 1, axis=1)
        right = np.roll(sp, -1, axis=1)
        up = np.roll(sp, 1, axis=0)
        down = np.roll(sp, -1, axis=0)
        up_l = np.roll(up, 1, axis=1)
        up_r = np.roll(up, -1, axis=1)
        down_l = np.roll(down, 1, axis=1)
        down_r = np.roll(down, -1, axis=1)
        nsum = left + right + up + up_l + up_r + down + down_l + down_r
        mask = ((ii % 2) == (color // 2)) & ((jj % 2) == (color % 2)) & (sp != 0)
        dE = 2.0 * J * sp * nsum + 2.0 * B * sp
        p = np.exp(-dE / (K * T))
        r = rng.random(sp.shape)
        accept = mask & (r < p)
        sp[accept] *= -1
    return sp[1:-1, :]


def calc_energy(s, J=1.0, B=0.0):
    Ly, Lx = s.shape
    right = np.roll(s, -1, axis=1)
    energy = -J * np.sum(s * right)
    if Ly > 1:
        top = s[:-1, :]
        down = s[1:, :]
        down_p = np.roll(down, -1, axis=1)
        down_m = np.roll(down, 1, axis=1)
        energy += -J * np.sum(top * (down + down_p + down_m))
    energy += -B * np.sum(s)
    return float(energy)


def calc_magnetization(s):
    return float(np.sum(s))
