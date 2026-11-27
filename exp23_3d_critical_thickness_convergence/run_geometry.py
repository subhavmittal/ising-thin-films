"""
exp23 geometry-only scan (no Monte Carlo): giant-cluster fraction and
finite-fragment moment S' vs coverage and mean height, at the production
lateral sizes, on a dense coverage grid. Used for the percolation-window
figure (does the window sharpen with L?) alongside the 20 production
geometries per (theta, L), which carry their own giant fraction.

Same BD rule and exchange graph as run_study.py. Independent seeds.

Usage: python3 run_geometry.py [--quick]
Writes data/geometry_scan.csv and data/geometry_scan_metadata.json.
"""

import csv
import json
import os
import sys
import time

import numpy as np

from growth_rules_3d import deposit_bd_layered
from percolation_check_3d import fragment_stats
from run_study import DATA_DIR, L_VALUES
from sw_cluster_3d_porous import build_bond_list

GEOM_SEED = 20261128
THETAS = [round(t, 2) for t in np.arange(0.6, 3.01, 0.1)]
N_REP = 100


def main():
    quick = "--quick" in sys.argv
    thetas, Ls, n_rep = ([1.0, 2.0], [32], 3) if quick else (THETAS, L_VALUES, N_REP)
    pre = "quick_" if quick else ""
    os.makedirs(DATA_DIR, exist_ok=True)
    kids = np.random.SeedSequence(GEOM_SEED).spawn(len(thetas) * len(Ls) * n_rep)
    t0 = time.time()
    with open(os.path.join(DATA_DIR, pre + "geometry_scan.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["theta", "L", "replica", "N", "mean_height", "max_height", "giant_fraction",
                    "n_components", "S_prime"])
        k = 0
        for it, th in enumerate(thetas):
            for il, L in enumerate(Ls):
                for rep in range(n_rep):
                    h, parts, ah = deposit_bd_layered(L, th, np.random.default_rng(kids[k])); k += 1
                    bi, bj = build_bond_list(parts, ah, L)
                    st = fragment_stats(len(parts), bi, bj)
                    w.writerow([th, L, rep, len(parts), float(h.mean()), ah, st["giant_fraction"],
                                st["n_components"], st["S_prime"]])
            print(f"[{it + 1}/{len(thetas)}] theta={th} ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(DATA_DIR, pre + "geometry_scan_metadata.json"), "w") as f:
        json.dump(dict(GEOM_SEED=GEOM_SEED, THETAS=thetas, L_VALUES=Ls, N_REP=n_rep), f, indent=2)
    print(f"Done. geometry scan {k} films, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
