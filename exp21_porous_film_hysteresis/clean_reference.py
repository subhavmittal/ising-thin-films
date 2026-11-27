"""
Experiment 21 appendix reference: clean-lattice loop areas vs ramp rate with
exp8's verbatim engine (hysteresis_engine.py, copied from exp8) and exp8's
protocol (B_max = 2, dB = 0.05, NN, periodic), 8 seeds per point.

  1D ring, N = 200 (T_c = 0):            T = 0.5, 1.0, 2.0
  2D square, L = 40 (T_c = 2.269):       T = 1.5, 2.269, 3.5
  sweeps_per_step = 1, 5, 20, 100, 300, 1000  (exp8's main + extended rates)

Writes data/clean_reference_loops.csv (one row per dim, T, rate, seed).
Uses exp8's update order (fixed even/odd checkerboard), so its time unit is
exp8's, not the porous production engine's (see README V3).
"""

import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import hysteresis_engine as exp8

HERE = os.path.dirname(os.path.abspath(__file__))
MASTER_SEED = 20261126
QUICK = "--quick" in sys.argv
CONFIGS = {1: dict(size=200, T=[0.5, 1.0, 2.0]), 2: dict(size=40, T=[1.5, 2.269, 3.5])}
RATES = [1, 5] if QUICK else [1, 5, 20, 100, 300, 1000]
N_SEEDS = 2 if QUICK else 8
B_MAX, DB = 2.0, 0.05


def unit(dim, T, rate, k, seed):
    t0 = time.time()
    Bu, Mu, Bd, Md = exp8.run_hysteresis_loop(dim, CONFIGS[dim]["size"], T, B_MAX, DB, rate,
                                              J=1.0, seed=seed)
    return dict(dim=dim, size=CONFIGS[dim]["size"], T=T, sweeps_per_step=rate, seed_index=k,
                area=exp8.loop_area(Bu, Mu, Bd, Md), wall_s=time.time() - t0)


def main():
    units = []
    ss = np.random.SeedSequence(MASTER_SEED)
    for dim, cfg in CONFIGS.items():
        for T in cfg["T"]:
            for rate in RATES:
                for k in range(N_SEEDS):
                    seed = int(ss.spawn(1)[0].generate_state(1)[0])
                    units.append((rate * cfg["size"] ** dim, dim, T, rate, k, seed))
    units.sort(key=lambda u: -u[0])
    name = "clean_reference_loops_quick.csv" if QUICK else "clean_reference_loops.csv"
    out = os.path.join(HERE, "data", name)
    t0 = time.time()
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dim", "size", "T", "sweeps_per_step", "seed_index",
                                          "area", "wall_s"])
        w.writeheader()
        with ProcessPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(unit, *u[1:]) for u in units]
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                w.writerow(r)
                f.flush()
                if i % 12 == 0 or i == len(units):
                    print(f"[{i}/{len(units)}] elapsed={time.time() - t0:.0f}s", flush=True)
    print(f"Done. clean reference written to {out} (master seed {MASTER_SEED}) "
          f"in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
