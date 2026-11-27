"""
exp20 Step 3: density-matched shuffle controls (see README "Step 3").

Every grown film is measured three times: as grown (G), column-shuffled (CSH)
and layer-shuffled (LSH); see shuffle_controls.py. The shuffles keep the
film's particles and its layer-by-layer density n(y) exactly, so comparing
S'(P) across the three separates the effect of growth correlations from the
vertical density profile.

The shuffled films are far less connected than the grown film they come from,
so they reach a given P at larger coverage. The coverage grid therefore runs
well past the grown film's threshold: a fine part (step 0.02) over the grown
film's steep rise, then a coarse part (step 0.05) where only the controls
still change. The ranges come from an L = 128 probe (README).

Seeding: SeedSequence(MASTER_SEED).spawn(n_films), one child per film in unit
order. The grown film uses default_rng(child), exactly as run_step2.py does,
so a Step 2 seed regenerates the identical Step 2 film (checked in
validate_step3.py, V10). The shuffles use default_rng(child.spawn(1)[0]).

    python3 run_step3.py            # full run
    python3 run_step3.py --quick    # smoke test (writes data/quick_step3_*)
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
from run_step2 import FIELDS2
from shuffle_controls import SHUFFLES, heights_from_occ

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
MASTER_SEED = 20261106
VARIANTS = ["G"] + list(SHUFFLES)

RULES = [("BD", "BD", None), ("BDSTICK 0.5", "BDSTICK", 0.5),
         ("BDSTICK 0.2", "BDSTICK", 0.2), ("MIX 0.5", "MIX", 0.5)]
# (fine_lo, fine_hi, coarse_hi): step 0.02 on [fine_lo, fine_hi], 0.05 on (fine_hi, coarse_hi]
RANGES = {"BD": (1.2, 2.0, 4.0), "BDSTICK 0.5": (0.8, 1.6, 2.0),
          "BDSTICK 0.2": (0.7, 1.3, 1.6), "MIX 0.5": (0.8, 1.5, 1.8)}
FULL = dict(Ls=[64, 128, 256], nrep=200, fine=0.02, coarse=0.05)
QUICK = dict(Ls=[32, 64], nrep=2, fine=0.2, coarse=0.5)


def theta_grid(label, cfg):
    lo, mid, hi = RANGES[label]
    fine = np.arange(lo, mid + 1e-9, cfg["fine"])
    coarse = np.arange(mid + cfg["coarse"], hi + 1e-9, cfg["coarse"])
    return [round(float(t), 4) for t in np.concatenate([fine, coarse])]


def variants_of(occ, h, ss):
    """Yield (variant, occ, h) for the grown film and its shuffles."""
    yield "G", occ, h
    rs = np.random.default_rng(ss.spawn(1)[0])
    for name, fn in SHUFFLES.items():
        o = fn(occ, rs)
        yield name, o, heights_from_occ(o)


def run_unit(label, rule, param, L, theta, seeds):
    rows, hist = [], {v: np.zeros(N_BINS, dtype=np.int64) for v in VARIANTS}
    for rep, ss in enumerate(seeds):
        occ, h, _ = deposit(L, theta, rule, param, np.random.default_rng(ss))
        for var, o, hh in variants_of(occ, h, ss):
            st, hst = film_stats(o, hh, L)
            rows.append([label, var, L, theta, rep] + [st[k] for k in FIELDS2])
            hist[var] += hst
    return label, L, theta, rows, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    cfg = QUICK if args.quick else FULL
    prefix = "quick_step3_" if args.quick else "step3_"
    os.makedirs(DATA_DIR, exist_ok=True)

    grids = {lab: theta_grid(lab, cfg) for lab, _, _ in RULES}
    units = [(lab, r, p, L, th) for (lab, r, p) in RULES for L in cfg["Ls"] for th in grids[lab]]
    seeds = np.random.SeedSequence(MASTER_SEED).spawn(len(units) * cfg["nrep"])
    json.dump(dict(MASTER_SEED=MASTER_SEED, rules=RULES, variants=VARIANTS, ranges=RANGES, **cfg,
                   grids=grids, fields=FIELDS2, N_BINS=N_BINS,
                   seed_order="SeedSequence(MASTER_SEED).spawn(n_units*nrep), one child per film in unit order; "
                              "grown film rng = default_rng(child); shuffle rng = default_rng(child.spawn(1)[0])",
                   bond_graph="NN, lateral periodic, height open, substrate non-magnetic"),
              open(os.path.join(DATA_DIR, f"{prefix}metadata.json"), "w"), indent=2)

    out_csv = os.path.join(DATA_DIR, f"{prefix}raw_results.csv")
    hists = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as pool, open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule", "variant", "L", "theta", "replica"] + FIELDS2)
        n = cfg["nrep"]
        # largest units first so the pool's tail is short
        order = sorted(range(len(units)), key=lambda i: -units[i][3] ** 2 * units[i][4])
        futs = [pool.submit(run_unit, *units[i], seeds[i * n:(i + 1) * n]) for i in order]
        for done, fut in enumerate(as_completed(futs), 1):
            label, L, theta, rows, hist = fut.result()
            w.writerows(rows); f.flush()
            for var, hv in hist.items():
                hists[f"{label}|{var}|{L}|{theta}"] = hv
            el = time.time() - t0
            print(f"[{done}/{len(units)}] {label} L={L} theta={theta} done "
                  f"elapsed={el:.0f}s eta_naive={el / done * (len(units) - done):.0f}s", flush=True)
    np.savez_compressed(os.path.join(DATA_DIR, f"{prefix}size_hist.npz"), **hists)
    print(f"Done. Experiment 20 step3 results written to {out_csv}")


if __name__ == "__main__":
    main()
