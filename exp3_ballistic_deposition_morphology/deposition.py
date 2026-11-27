"""
Shared, spin-free surface-growth mechanics for Experiment 3.

Two deposition rules on a 1D lattice of L columns (periodic boundary
conditions), each producing a height profile h[0..L-1]:

- Ballistic Deposition (BD): a particle dropped on column `site` sticks to
  max(h[site]+1, h[site-1], h[site+1]) -- the lateral-sticking rule from
  isingNNNfractal_openBC_phasetransition.py, stripped of the spin bookkeeping
  (that script needed a 2D spin lattice sized to a height bound; here we only
  track the 1D integer height profile, so no such bound is needed at all).
  This rule is inherently sequential within a layer (each of the L attempts
  depends on the current state of h from the previous attempt), so it's
  implemented as a tight Python loop -- not vectorizable without changing the
  model's dynamics.
- Random Deposition (RD): a particle dropped on column `site` simply
  increments h[site] by 1, with no dependence on neighboring columns. Because
  RD attempts are i.i.d. across columns, the height increment accumulated
  over any number of attempts is exactly a multinomial draw -- so RD is
  implemented via rng.multinomial rather than a Python loop, making it
  essentially free (no sequential dependency to serialize).
"""

import numpy as np


def ballistic_layer(h, L, rng):
    """One deposition layer (L sequential attempts) of ballistic deposition,
    mutating h in place."""
    for _ in range(L):
        site = rng.integers(0, L)
        h[site] = max(h[site] + 1, h[(site + 1) % L], h[(site - 1) % L])


def random_deposition_attempts(h, L, n_attempts, rng):
    """n_attempts independent random-deposition hits, distributed across the
    L columns via a single multinomial draw (exact, since RD attempts are
    i.i.d. and uncorrelated across columns), mutating h in place."""
    counts = rng.multinomial(n_attempts, np.full(L, 1.0 / L))
    h += counts


def interface_width(h):
    """Population standard deviation of the height profile -- the standard
    surface-growth roughness measure W(L,t)."""
    return float(np.std(h))
