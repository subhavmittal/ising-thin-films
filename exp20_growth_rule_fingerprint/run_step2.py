"""
exp20 Step 2: fine coverage windows around each rule's connectivity threshold,
for finite-size scaling (see README "Step 2").

Rules: the four growth rules from Step 1, plus random-dilution controls
RAND H for H = 1, 2, 3, 4. H = 1-3 bracket the growth films' mean heights at
threshold (about 1-2.3), so growth correlations can be separated from slab
thickness. RAND 1 is a plain 2D square-lattice monolayer (exact
rho_c = 0.592746); it doubles as an internal check of the threshold machinery.

A short pre-scan (L = 128) finds each rule's S' peak. The fine window is that
peak +/- WIN_HALF, in steps of WIN_STEP.

    python3 run_step2.py            # full run
    python3 run_step2.py --quick    # smoke test (writes data/quick_step2_*)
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
from run_study import FIELDS

FIELDS2 = FIELDS + ["s2_over_s1"]   # Step 2 adds the second-largest/largest cluster ratio


def run_unit(label, rule, param, L, theta, seeds):
    rows, hist = [], np.zeros(N_BINS, dtype=np.int64)
    for rep, seed in enumerate(seeds):
        occ, h, _ = deposit(L, theta, rule, param, np.random.default_rng(seed))
        st, hst = film_stats(occ, h, L)
        rows.append([label, L, theta, rep] + [st[k] for k in FIELDS2])
        hist += hst
    return label, L, theta, rows, hist

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
MASTER_SEED = 20261013

RULES = [
    ("BD", "BD", None), ("BDSTICK 0.5", "BDSTICK", 0.5), ("BDSTICK 0.2", "BDSTICK", 0.2),
    ("MIX 0.5", "MIX", 0.5),
    ("RAND 1", "RAND", 1), ("RAND 2", "RAND", 2), ("RAND 3", "RAND", 3), ("RAND 4", "RAND", 4),
]
FULL = dict(Ls=[64, 128, 256], nrep={64: 400, 128: 400, 256: 400},   # replicas > L=512: Q* precision is replica-limited
            win_half=0.15, win_step=0.005, prescan=dict(L=128, step=0.02, nrep=8))
# Step 2b (--extra-controls): thicker random slabs to test whether ANY random thickness
# can reproduce BD's S'(P). Separate seed and output prefix; the default run is unchanged.
EXTRA_RULES = [("RAND 5", "RAND", 5), ("RAND 6", "RAND", 6), ("RAND 7", "RAND", 7), ("RAND 8", "RAND", 8)]
QUICK = dict(Ls=[32, 64], nrep={32: 3, 64: 3},
             win_half=0.1, win_step=0.05, prescan=dict(L=32, step=0.1, nrep=2))


def theta_max(rule, param):
    return float(param) if rule == "RAND" else 2.6        # RAND: density <= 1


def prescan(cfg, pool, seeds, rules):
    pc = cfg["prescan"]
    units, peaks = [], {}
    for lab, r, p in rules:
        for th in np.arange(0.2, theta_max(r, p) + 1e-9, pc["step"]):
            units.append((lab, r, p, pc["L"], round(float(th), 4)))
    futs = [pool.submit(run_unit, *u, seeds[i * pc["nrep"]:(i + 1) * pc["nrep"]]) for i, u in enumerate(units)]
    sp = {}
    for fut in futs:
        lab, L, th, rows, _ = fut.result()
        sp.setdefault(lab, []).append((th, np.mean([row[4 + FIELDS.index("S_prime")] for row in rows])))
    for lab, vals in sp.items():
        vals.sort()
        peaks[lab] = vals[int(np.argmax([v for _, v in vals]))][0]
    return peaks, len(units)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--extra-controls", action="store_true", help="Step 2b: RAND H=5-8 only")
    args = ap.parse_args()
    cfg = QUICK if args.quick else FULL
    rules = EXTRA_RULES if args.extra_controls else RULES
    tag = "step2b_" if args.extra_controls else "step2_"
    prefix = ("quick_" + tag) if args.quick else tag
    os.makedirs(DATA_DIR, exist_ok=True)
    root = np.random.SeedSequence(MASTER_SEED + (1 if args.extra_controls else 0))
    pre_ss, main_ss = root.spawn(2)
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=8) as pool:
        peaks, n_pre = prescan(cfg, pool, pre_ss.spawn(100000), rules)
        print(f"prescan done ({time.time() - t0:.0f}s): S' peaks at L={cfg['prescan']['L']}: {peaks}", flush=True)
        windows = {}
        for lab, r, p in rules:
            lo = max(0.02, peaks[lab] - cfg["win_half"])
            hi = min(theta_max(r, p), peaks[lab] + cfg["win_half"])
            windows[lab] = [round(float(t), 4) for t in np.arange(lo, hi + 1e-9, cfg["win_step"])]

        units = [(lab, r, p, L, th) for (lab, r, p) in rules for L in cfg["Ls"] for th in windows[lab]]
        offsets, off = [], 0
        for u in units:
            offsets.append(off); off += cfg["nrep"][u[3]]
        seeds = main_ss.spawn(off)
        json.dump(dict(MASTER_SEED=MASTER_SEED + (1 if args.extra_controls else 0), rules=rules, Ls=cfg["Ls"], nrep=cfg["nrep"],
                       prescan=cfg["prescan"], prescan_peaks=peaks, windows=windows, fields=FIELDS2,
                       N_BINS=N_BINS, seed_order="root.spawn(2): [prescan, main]; main spawned per film in unit order",
                       bond_graph="NN, lateral periodic, height open, substrate non-magnetic"),
                  open(os.path.join(DATA_DIR, f"{prefix}metadata.json"), "w"), indent=2)

        out_csv = os.path.join(DATA_DIR, f"{prefix}raw_results.csv")
        hists = {}
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rule", "L", "theta", "replica"] + FIELDS2)
            futs = [pool.submit(run_unit, *u, seeds[offsets[i]:offsets[i] + cfg["nrep"][u[3]]])
                    for i, u in enumerate(units)]
            t1 = time.time()
            for done, fut in enumerate(as_completed(futs), 1):
                label, L, theta, rows, hist = fut.result()
                w.writerows(rows); f.flush()
                hists[f"{label}|{L}|{theta}"] = hist
                el = time.time() - t1
                print(f"[{done}/{len(units)}] {label} L={L} theta={theta} done "
                      f"elapsed={el:.0f}s eta_naive={el / done * (len(units) - done):.0f}s", flush=True)
    np.savez_compressed(os.path.join(DATA_DIR, f"{prefix}size_hist.npz"), **hists)
    print(f"Done. Experiment 20 {tag.rstrip('_')} results written to {out_csv}")


if __name__ == "__main__":
    main()
