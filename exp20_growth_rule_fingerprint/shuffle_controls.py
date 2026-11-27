"""
Density-matched null models for exp20 Step 3. Each control is built by
shuffling one grown film, so it has exactly the same particles as that film.

Occupancy convention as in growth_rules_3d.py: occ[y, x, z], y = height.

LSH (layer shuffle)  : permute the occupied sites within each height layer y,
                       independently per layer. Keeps N and the per-layer
                       counts n(y) (the vertical density profile) exactly;
                       destroys every spatial correlation.
CSH (column shuffle) : permute whole columns (x, z) laterally. Keeps n(y) and
                       every column's vertical occupancy pattern, including
                       overhang gaps; destroys only the correlation between
                       neighbouring columns.

Ladder: grown -> CSH removes inter-column correlation -> LSH also removes
intra-column (vertical) structure -> RAND H also removes the profile n(y).
"""

import numpy as np


def heights_from_occ(occ):
    """Column-top height h[x, z] (highest occupied index + 1, 0 if empty)."""
    H = occ.shape[0]
    return np.where(occ.any(axis=0), H - np.argmax(occ[::-1], axis=0), 0)


def layer_shuffle(occ, rng):
    H, L, _ = occ.shape
    flat = occ.reshape(H, L * L)
    order = np.argsort(rng.random((H, L * L)), axis=1)
    return np.take_along_axis(flat, order, axis=1).reshape(H, L, L)


def column_shuffle(occ, rng):
    H, L, _ = occ.shape
    return occ.reshape(H, L * L)[:, rng.permutation(L * L)].reshape(H, L, L)


SHUFFLES = {"CSH": column_shuffle, "LSH": layer_shuffle}
