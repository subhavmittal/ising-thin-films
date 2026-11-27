"""
Experiment 13: clean-strip surface vs. bulk magnetization with NNN coupling
-- second control for exp11, testing a specific alternative explanation
raised while discussing exp12's result.

exp12 found the clean (disorder-free) surface suppression is only ~4-5% at
0.8 T_c, vs. exp11's porous interface suppression of 19-27% -- but exp12
used NN coupling (matching exp9's exact Onsager reference), while exp11's
porous film uses NNN (8-neighbor king-move, matching exp5-11 throughout).
This is a real confound exp9's own docstring already flagged and left as
future work: bond-counting alone predicts NNN edges lose a LARGER fraction
of their bonds than NN edges do (open-height boundary loses 3 of 8 NNN
bonds = 37.5%, vs. 1 of 4 NN bonds = 25%), so NNN coupling could produce
stronger generic surface suppression even with zero disorder -- meaning
part of exp12-vs-exp11's gap might be interaction-range, not porosity.

This experiment reruns exp12's exact methodology (same r, L, replica count,
T-factor grid, SURFACE_BAND_WIDTH default) but with NNN coupling on a
dense, disorder-free strip -- decisive 3-way comparison against exp12 (NN
clean) and exp11 (NNN porous) isolates interaction-range from disorder.

Physics engine: sw_cluster.py copied verbatim from exp11 (already NNN,
already handles a dense/no-void array correctly since it only checks
occ=s!=0, which is True everywhere on a fully-occupied grid -- no new
cluster code needed).

No closed-form T_c exists for this coupling (unlike NN's exact Onsager
value) -- calibrated via a coarse susceptibility scan on an L=96, r=1
dense NNN strip (open height, periodic lateral) beforehand: peak located
around T~5.25-5.30 (see conversation/README for the calibration scan).
Treat T_C_APPROX as a rough centering value, not a precision fit -- same
epistemic status as exp11's porous T_c(r) fits, just cruder (single L,
no finite-size extrapolation).
"""

import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from sw_cluster import sw_sweep

J, K = 1.0, 1.0
T_C_APPROX = 5.28  # coarse calibration, L=96 r=1 proxy scan -- see docstring

R_VALUES = [0.125, 0.5]
L = 256
N_REPLICAS = 15
EQ_SWEEPS = 300
MEASURE_SWEEPS = 1000

T_FACTORS = [0.4, 0.6, 0.8, 0.9, 1.0, 1.05, 1.1, 1.2, 1.4, 1.7, 2.0]

# Same absolute row-count band as exp12, for a clean 3-way comparison
# against both exp12 (NN clean) and exp11 (NNN porous).
SURFACE_BAND_WIDTH = {0.125: 4.4, 0.5: 6.4}

MC_MASTER_SEED = 20260817

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def run_one(Ly, Lx, T, seed, band_width):
    rng = np.random.default_rng(seed)
    N = Ly * Lx
    s = rng.choice(np.array([-1, 1], dtype=np.int64), size=(Ly, Lx))

    for _ in range(EQ_SWEEPS):
        s = sw_sweep(s, T, rng, J=J, K=K)

    row_abs_sum = np.zeros(Ly, dtype=np.float64)
    M_sum = 0.0
    for _ in range(MEASURE_SWEEPS):
        s = sw_sweep(s, T, rng, J=J, K=K)
        row_sum = s.sum(axis=1)
        row_abs_sum += np.abs(row_sum)
        M_sum += abs(row_sum.sum())

    avg_row_abs_m = (row_abs_sum / MEASURE_SWEEPS) / Lx
    avg_M_total = M_sum / MEASURE_SWEEPS / N

    y = np.arange(Ly)
    surface_mask = (y < band_width) | (y > Ly - 1 - band_width)
    bulk_mask = ~surface_mask

    def region_avg(mask):
        n_particles_region = int(mask.sum()) * Lx
        if n_particles_region == 0:
            return np.nan, 0
        return float(avg_row_abs_m[mask].mean()), n_particles_region

    m_surface, n_surface = region_avg(surface_mask)
    m_bulk, n_bulk = region_avg(bulk_mask)

    dist_from_edge = np.minimum(y, Ly - 1 - y)
    return avg_M_total, m_surface, n_surface, m_bulk, n_bulk, y, dist_from_edge, avg_row_abs_m


def run_unit(r, L, rep, mc_seeds, T_values):
    Ly, Lx = max(1, round(r * L)), L
    band_width = SURFACE_BAND_WIDTH[r]
    summary_rows, profile_rows = [], []
    for T, seed in zip(T_values, mc_seeds):
        (avg_M, m_surf, n_surf, m_bulk, n_bulk,
         y, dist_from_edge, avg_row_abs_m) = run_one(Ly, Lx, float(T), seed, band_width)
        summary_rows.append([r, L, T, rep, Ly * Lx, Ly, band_width,
                              avg_M, m_surf, n_surf, m_bulk, n_bulk])
        for yi, di, mi in zip(y, dist_from_edge, avg_row_abs_m):
            profile_rows.append([r, L, T, rep, int(yi), int(di), float(mi)])
    return summary_rows, profile_rows


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    mc_ss = np.random.SeedSequence(MC_MASTER_SEED)
    mc_seeds_flat = mc_ss.spawn(len(R_VALUES) * N_REPLICAS * len(T_FACTORS))

    units = []
    mc_idx = 0
    for r in R_VALUES:
        T_values = [f * T_C_APPROX for f in T_FACTORS]
        for rep in range(N_REPLICAS):
            mc_seeds = mc_seeds_flat[mc_idx:mc_idx + len(T_FACTORS)]
            mc_idx += len(T_FACTORS)
            units.append((r, rep, mc_seeds, T_values))

    units.sort(key=lambda u: -u[0])

    summary_path = os.path.join(DATA_DIR, "summary_surface_bulk_nnn.csv")
    profile_path = os.path.join(DATA_DIR, "profile_surface_bulk_nnn.csv")

    t_start = time.time()
    done = 0
    with open(summary_path, "w", newline="") as fs, open(profile_path, "w", newline="") as fp:
        ws = csv.writer(fs)
        wp = csv.writer(fp)
        ws.writerow(["r", "L", "T", "replica", "N_particles", "Ly", "band_width",
                     "avg_M_total", "m_surface", "n_surface", "m_bulk", "n_bulk"])
        wp.writerow(["r", "L", "T", "replica", "y", "dist_from_edge", "avg_row_abs_m"])
        with ProcessPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(run_unit, r, L, rep, mc_seeds, T_values): (r, rep)
                       for (r, rep, mc_seeds, T_values) in units}
            for fut in as_completed(futures):
                r, rep = futures[fut]
                summary_rows, profile_rows = fut.result()
                ws.writerows(summary_rows)
                wp.writerows(profile_rows)
                fs.flush()
                fp.flush()
                done += 1
                elapsed = time.time() - t_start
                print(f"[{done}/{len(units)}] r={r} rep={rep} done "
                      f"({elapsed:.0f}s elapsed)", flush=True)

    print(f"Total time: {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
