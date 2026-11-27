"""
exp20 production run: cluster statistics of 3D films grown by different
rules, swept through the connectivity threshold at continuous coverage.
Geometry only (no Monte Carlo). See README.md for the plan.

    python3 run_study.py            # full production
    python3 run_study.py --quick    # smoke test (small, writes data/quick_*)
"""

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from cluster_stats import N_BINS, film_stats
from growth_rules_3d import deposit

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
MASTER_SEED = 20261012

RULES = [  # (label, rule, param)
    ("BD", "BD", None),
    ("BDSTICK 0.5", "BDSTICK", 0.5),
    ("BDSTICK 0.2", "BDSTICK", 0.2),
    ("MIX 0.5", "MIX", 0.5),
    ("RAND 4", "RAND", 4),
]
FULL = dict(thetas=[round(0.1 * k, 2) for k in range(1, 31)], Ls=[32, 64, 128, 256], nrep=100)
QUICK = dict(thetas=[0.5, 1.0, 1.5, 2.0], Ls=[16, 32], nrep=3)
FIELDS = ["N", "mean_height", "max_height", "density", "porosity", "P", "S_prime",
          "sum_s2_over_N", "clusters_per_site"]


def run_unit(label, rule, param, L, theta, seeds):
    rows, hist = [], np.zeros(N_BINS, dtype=np.int64)
    for rep, seed in enumerate(seeds):
        occ, h, _ = deposit(L, theta, rule, param, np.random.default_rng(seed))
        st, hst = film_stats(occ, h, L)
        rows.append([label, L, theta, rep] + [st[k] for k in FIELDS])
        hist += hst
    return label, L, theta, rows, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    cfg = QUICK if args.quick else FULL
    prefix = "quick_" if args.quick else ""
    os.makedirs(DATA_DIR, exist_ok=True)

    units = [(lab, r, p, L, th) for (lab, r, p) in RULES for L in cfg["Ls"] for th in cfg["thetas"]]
    seeds = np.random.SeedSequence(MASTER_SEED).spawn(len(units) * cfg["nrep"])
    json.dump(dict(MASTER_SEED=MASTER_SEED, rules=RULES, **cfg, fields=FIELDS, N_BINS=N_BINS,
                   seed_order="units in (rule, L, theta) order, nrep consecutive seeds per unit",
                   bond_graph="NN, lateral periodic, height open, substrate non-magnetic"),
              open(os.path.join(DATA_DIR, f"{prefix}metadata.json"), "w"), indent=2)

    out_csv = os.path.join(DATA_DIR, f"{prefix}raw_results.csv")
    hists = {}
    t0 = time.time()
    with open(out_csv, "w", newline="") as f, ProcessPoolExecutor(max_workers=8) as pool:
        w = csv.writer(f)
        w.writerow(["rule", "L", "theta", "replica"] + FIELDS)
        futs = [pool.submit(run_unit, *u, seeds[i * cfg["nrep"]:(i + 1) * cfg["nrep"]])
                for i, u in enumerate(units)]
        for done, fut in enumerate(as_completed(futs), 1):
            label, L, theta, rows, hist = fut.result()
            w.writerows(rows); f.flush()
            hists[f"{label}|{L}|{theta}"] = hist
            el = time.time() - t0
            print(f"[{done}/{len(units)}] {label} L={L} theta={theta} done "
                  f"elapsed={el:.0f}s eta_naive={el / done * (len(units) - done):.0f}s", flush=True)
    np.savez_compressed(os.path.join(DATA_DIR, f"{prefix}size_hist.npz"), **hists)
    print(f"Done. Experiment 20 results written to {out_csv}")


if __name__ == "__main__":
    main()
