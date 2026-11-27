"""
Fine T-grid refinement for L=16,24,32 -- the coarse 31-point global grid
(spacing 0.0333) turned out to under-resolve the susceptibility peak at
these L (peak width ~ T_c * L^(-1/nu), which drops below the grid spacing
already at L=24 and is 1.8x narrower than the spacing at L=32 -- see
conversation / README). Same fix exp9 and exp10 already needed for their
2D controls, applied here to the very first 3D run before trusting the
gamma/nu, beta/nu fits.

Per-L window centered on that L's own coarse quadratic_peak() estimate,
half-width = max(0.12, 4x the expected peak width) to comfortably bracket
the true peak even if the coarse estimate itself is off by a grid spacing,
N_FINE=25 points.
"""

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from run_study import run_unit, J, K, N_REPLICAS
from analyze_and_plot import quadratic_peak

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

TC_LIT = 4.5115
INV_NU_LIT = 1.0 / 0.6301
REFINE_L = [16, 24, 32]
N_FINE = 25
MC_MASTER_SEED = 20260819


def main():
    df = pd.read_csv(os.path.join(DATA_DIR, "raw_results_study14.csv"))
    stats = df.groupby(["L", "T"]).agg(chi_mean=("susceptibility", "mean")).reset_index()

    grids = {}
    for L in REFINE_L:
        g = stats[stats["L"] == L].sort_values("T")
        Tstar_coarse, _ = quadratic_peak(g["T"].values, g["chi_mean"].values)
        peak_width = TC_LIT * L ** (-INV_NU_LIT)
        half_window = max(0.12, 4 * peak_width)
        grids[L] = np.linspace(Tstar_coarse - half_window, Tstar_coarse + half_window, N_FINE)
        print(f"L={L}: coarse T*={Tstar_coarse:.4f}, fine window=+/-{half_window:.4f}, "
              f"spacing={2*half_window/(N_FINE-1):.4f}")

    mc_ss = np.random.SeedSequence(MC_MASTER_SEED)
    mc_seeds_flat = mc_ss.spawn(len(REFINE_L) * N_REPLICAS * N_FINE)

    units = []
    mc_idx = 0
    for L in REFINE_L:
        for rep in range(N_REPLICAS):
            mc_seeds = mc_seeds_flat[mc_idx:mc_idx + N_FINE]
            mc_idx += N_FINE
            units.append((L, rep, mc_seeds, grids[L]))

    units.sort(key=lambda u: -u[0])

    out_path = os.path.join(DATA_DIR, "raw_results_study14_fine.csv")
    t_start = time.time()
    done = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["L", "T", "replica", "N", "avg_E", "avg_M", "avg_E2", "avg_M2",
                    "specific_heat", "susceptibility"])
        with ProcessPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(run_unit, L, rep, mc_seeds, T_values): (L, rep)
                       for (L, rep, mc_seeds, T_values) in units}
            for fut in as_completed(futures):
                L, rep = futures[fut]
                rows = fut.result()
                w.writerows(rows)
                f.flush()
                done += 1
                elapsed = time.time() - t_start
                print(f"[{done}/{len(units)}] L={L} rep={rep} done "
                      f"({elapsed:.0f}s elapsed)", flush=True)
    print(f"Total time: {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
