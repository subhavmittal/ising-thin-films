"""
3D (2+1D) generalization of exp3_ballistic_deposition_morphology/deposition.py
-- same two rules, now on an LxL lateral grid (periodic in both lateral
directions) producing a height profile h[L,L], landing in 2+1D KPZ
universality (numerically estimated alpha~0.38, beta~0.24, z~1.58 -- no
exact closed-form solution exists in 2+1D, unlike exp3's exactly-solvable
1+1D case) instead of exp3's exact 1+1D KPZ.

- Ballistic Deposition (BD): lateral-sticking rule generalized from 2
  neighbors (left, right) to the natural 4-neighbor (von Neumann) lateral
  neighborhood: h[x,z] = max(h[x,z]+1, h[x+-1,z], h[x,z+-1]).
  Sequential within a layer (L*L attempts, each depending on the current
  state), same reasoning as exp3 for why this can't be vectorized without
  changing the dynamics.
- Random Deposition (RD): i.i.d. across all L*L sites, so still exactly a
  multinomial draw regardless of lateral dimensionality -- unchanged in
  spirit from exp3, just over L*L sites instead of L.
"""

import numpy as np


def ballistic_layer_3d(h, L, rng):
    """One deposition layer (L*L sequential attempts), mutating h in place."""
    n_attempts = L * L
    xs = rng.integers(0, L, size=n_attempts)
    zs = rng.integers(0, L, size=n_attempts)
    for x, z in zip(xs, zs):
        h[x, z] = max(
            h[x, z] + 1,
            h[(x + 1) % L, z], h[(x - 1) % L, z],
            h[x, (z + 1) % L], h[x, (z - 1) % L],
        )


def random_deposition_attempts_3d(h, L, n_attempts, rng):
    """n_attempts independent random-deposition hits distributed across the
    L*L sites via a single multinomial draw, mutating h in place."""
    counts = rng.multinomial(n_attempts, np.full(L * L, 1.0 / (L * L)))
    h += counts.reshape(L, L)


def interface_width(h):
    """Population standard deviation of the height profile -- same
    surface-growth roughness measure W(L,t) as exp3, now over the LxL grid."""
    return float(np.std(h))
