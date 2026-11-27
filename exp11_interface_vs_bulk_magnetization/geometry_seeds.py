"""
Reproduces the exact quenched-deposition-geometry seeds used across the
project's r=0.125..0.5, L=128..512 dataset, so exp10's fine T-grid runs on
the SAME physical disorder realizations rather than fresh ones (see
the project's experiment methodology's note on extending a parameter grid
for an already-run experiment).

Source of each (r, L) block, replayed verbatim:
  - r=0.125, L in {128, 256}: exp6's replica_check_r0125.py --
    SeedSequence(20260810).spawn(len([128,256]) * 30), consumed in the
    order `for L in [128, 256]: for rep in range(30)`.
  - r=0.125, L=512: exp6's replica_check_r0125_L512.py --
    SeedSequence(20260811).spawn(30), consumed `for rep in range(30)`.
  - r in {0.2, 0.3, 0.5}, L in {128, 256, 512}: exp7's run_study.py --
    SeedSequence(20260812).spawn(3 * 3 * 30), consumed in the order
    `for r in [0.2, 0.3, 0.5]: for L in [128, 256, 512]: for rep in range(30)`.
"""

import numpy as np


def build_geom_seed_lookup():
    lookup = {}

    ss = np.random.SeedSequence(20260810)
    seeds = ss.spawn(2 * 30)
    for li, L in enumerate([128, 256]):
        for rep in range(30):
            lookup[(0.125, L, rep)] = seeds[li * 30 + rep]

    ss = np.random.SeedSequence(20260811)
    seeds = ss.spawn(30)
    for rep in range(30):
        lookup[(0.125, 512, rep)] = seeds[rep]

    ss = np.random.SeedSequence(20260812)
    seeds = ss.spawn(3 * 3 * 30)
    idx = 0
    for r in [0.2, 0.3, 0.5]:
        for L in [128, 256, 512]:
            for rep in range(30):
                lookup[(r, L, rep)] = seeds[idx]
                idx += 1

    return lookup
