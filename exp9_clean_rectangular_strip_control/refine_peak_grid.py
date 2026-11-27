"""
Follow-up to run_study.py: the coarse 40-point T grid (spacing 0.0256)
badly under-resolves the susceptibility peak, especially at L=512 -- e.g.
r=0.5, L=512 jumps chi=50.9 -> 1335 -> 432 across THREE adjacent grid
points, meaning the true peak width is well under 0.0256 and the coarse
chi_max is a severe underestimate. This gets worse at larger L since the
true peak width shrinks as L^(-1/nu)=L^-1 (2D Ising) while the grid stays
fixed -- almost certainly the real explanation for the "local exponent
bending further BELOW 1.75 as L grows" seen in the coarse run, which is
backwards from what genuine corrections-to-scaling would produce (that
should approach 1.75, not move away from it).

Fix: a per-(r,L) fine grid (81 points, spacing 0.001) centered on each
combo's own coarse-run peak estimate (+/- 0.04), independent per (r,L)
pair since T* shifts with both r and L. Written to a SEPARATE data file;
analyze_and_plot.py merges it with the coarse run (coarse run still useful
for the broad bulk-observable-vs-T plots and specific heat, which don't
need this level of resolution).
"""

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from run_study import run_one

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

# Coarse-run peak-location estimates (quadratic_peak fit, from the 40-point
# T in [1.8,2.8] grid) -- used only as the CENTER of each combo's fine
# window, not trusted as final numbers themselves.
T_STAR_COARSE = {
    (0.125, 128): 2.0822, (0.125, 256): 2.1690, (0.125, 512): 2.2189,
    (0.2, 128): 2.1824, (0.2, 256): 2.2225, (0.2, 512): 2.2447,
    (0.3, 128): 2.2246, (0.3, 256): 2.2483, (0.3, 512): 2.2636,
    (0.5, 128): 2.2631, (0.5, 256): 2.2668, (0.5, 512): 2.2654,
}

WINDOW_HALF = 0.04
N_FINE = 81  # spacing = 2*0.04/80 = 0.001
N_REPLICAS = 30
MASTER_SEED = 20260810

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def run_unit_fine(r, L, rep, mc_seeds, T_values):
    Ly = max(1, round(r * L))
    Lx = L
    rows = []
    for T, seed in zip(T_values, mc_seeds):
        avg_E, avg_M, avg_E2, avg_M2, C, chi = run_one(Ly, Lx, float(T), seed)
        rows.append([r, L, T, rep, Ly * Lx, Ly, avg_E, avg_M, avg_E2, avg_M2, C, chi])
    return rows


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    combos = list(T_STAR_COARSE.keys())
    grids = {combo: np.linspace(t0 - WINDOW_HALF, t0 + WINDOW_HALF, N_FINE)
             for combo, t0 in T_STAR_COARSE.items()}

    metadata = dict(
        T_STAR_COARSE={f"{r},{L}": t0 for (r, L), t0 in T_STAR_COARSE.items()},
        WINDOW_HALF=WINDOW_HALF, N_FINE=N_FINE,
        N_REPLICAS=N_REPLICAS, MASTER_SEED=MASTER_SEED,
        purpose="Fine per-(r,L) T grid refinement around each combo's coarse "
                "peak estimate, to fix severe under-resolution of the "
                "susceptibility peak in the original 40-point run.",
    )
    with open(os.path.join(DATA_DIR, "metadata_refine_peak.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    mc_ss = np.random.SeedSequence(MASTER_SEED)
    mc_seeds_flat = mc_ss.spawn(len(combos) * N_REPLICAS * N_FINE)

    units = []
    mc_idx = 0
    for (r, L) in combos:
        T_values = grids[(r, L)]
        for rep in range(N_REPLICAS):
            mc_seeds = mc_seeds_flat[mc_idx:mc_idx + N_FINE]
            mc_idx += N_FINE
            units.append((r, L, rep, mc_seeds, T_values))

    units.sort(key=lambda u: -(u[0] * u[1] ** 2))

    out_path = os.path.join(DATA_DIR, "raw_results_refine_peak.csv")
    t_start = time.time()
    done = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["r", "L", "T", "replica", "N_particles", "actual_height", "avg_E", "avg_M",
                    "avg_E2", "avg_M2", "specific_heat", "susceptibility"])
        with ProcessPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(run_unit_fine, *unit): unit for unit in units}
            for fut in as_completed(futures):
                r, L, rep, *_ = futures[fut]
                rows = fut.result()
                w.writerows(rows)
                f.flush()
                done += 1
                elapsed = time.time() - t_start
                rate = done / elapsed
                eta = (len(units) - done) / rate
                print(f"[{done}/{len(units)}] r={r} L={L} rep={rep} done "
                      f"elapsed={elapsed:.0f}s eta_naive={eta:.0f}s", flush=True)
    print(f"Done. Fine-grid refinement written to {out_path}")


if __name__ == "__main__":
    main()
