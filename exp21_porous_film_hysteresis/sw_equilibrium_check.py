"""
Experiment 21: equilibrium <|m|> at B = 0 for L = 128, r = 0.3 at 1.2 and
1.5 T_c with Swendsen-Wang (verbatim sw_cluster.py), as the reference the
Metropolis relaxation probe should reach. Equilibrium only -- SW is never
used for loops. 3 geometries (seeds 1000-1002), 300 burn-in + 1200
measured SW sweeps from an all +1 start. Writes data/sw_equilibrium_check.json.
"""

import json
import os

import numpy as np

from deposition_multilayer import deposit_multilayer
from ising_mc import assign_spins
from run_study import TC
from sw_cluster import sw_sweep

HERE = os.path.dirname(os.path.abspath(__file__))
L, R = 128, 0.3

out = {}
for f in (1.2, 1.5):
    T = f * TC
    vals = []
    for rep in range(3):
        rng = np.random.default_rng(1000 + rep)
        _, p, H = deposit_multilayer(L, round(R * L), rng)
        s = assign_spins(p, H, L, rng)
        s[s != 0] = 1
        ms = []
        for i in range(1500):
            s = sw_sweep(s, T, rng)
            if i >= 300:
                ms.append(abs(s.sum()) / len(p))
        vals.append(float(np.mean(ms)))
    out[f"{f}"] = vals
    print(f"T={f}Tc  SW equilibrium <|m|> (L={L}, 3 geometries): " + " ".join(f"{v:.4f}" for v in vals), flush=True)
with open(os.path.join(HERE, "data", "sw_equilibrium_check.json"), "w") as fh:
    json.dump(dict(L=L, r=R, Tc=TC, burn_in=300, measured=1200, seeds=[1000, 1001, 1002],
                   mean_abs_m=out), fh, indent=2)
print("Done. data/sw_equilibrium_check.json")
