"""
Experiment 12: surface vs. bulk magnetization on the CLEAN (non-disordered,
no ballistic deposition) rectangular strip -- the control counterpart to
`exp11_interface_vs_bulk_magnetization/`.

Motivation: exp11 decomposed the porous ballistic-deposition film into a
growth-interface band and a deep-bulk region, finding the interface is
clearly less ordered below T_c and that a system-wide total masks this
almost entirely (interface holds only 2.6-7.6% of the film's particles).
Open question raised while discussing exp11: how much of that is generic
open-boundary surface-critical-phenomena (would happen in ANY finite-
thickness film, disorder or not) vs. something specific to the porous/rough
growth interface? This experiment isolates the generic part by running the
identical row-decomposition analysis on `exp9`'s clean, dense, NN
rectangular strip (periodic laterally, open top AND bottom, every site
occupied, exact Onsager ground truth T_c~2.269) -- same r, same L, same
replica count as exp11's pilot, for direct side-by-side comparison.

Two structural differences from exp11, both consequences of there being no
growth process here:
  1. No roughness, so no "mean height +/- std_h" definition is available.
     Both boundaries (y=0 and y=Ly-1) are perfectly flat and, by top-bottom
     symmetry, physically identical to each other -- unlike exp11 where the
     substrate (y=0) and the rough growth interface (top) are different
     physical objects that just happened to both be open boundaries.
     "Surface" here is symmetric: within SURFACE_BAND_WIDTH rows of EITHER
     edge. "Bulk" is everything more than SURFACE_BAND_WIDTH rows from BOTH
     edges.
  2. SURFACE_BAND_WIDTH is a free parameter (not derived from a roughness
     measurement, since there isn't one) -- defaulted per r to exp11's own
     replica-averaged std_h at the same (r, L=256), so the comparison uses
     the same absolute row-count band width on both sides:
       r=0.125: std_h~4.4 (exp11 pilot, L=256)
       r=0.5:   std_h~6.4 (exp11 pilot, L=256)
     Override via SURFACE_BAND_WIDTH below to sensitivity-check this choice.

Physics engine (sw_sweep, calc_energy, calc_magnetization) copied verbatim
from exp9_clean_rectangular_strip_control/run_study.py -- unchanged, dense
NN, periodic-lateral/open-height Swendsen-Wang. T grid centered on the
EXACT Onsager T_c (exp9 already confirmed T_c(r) matches this to within
0.0003-0.0082 for every r tested, so no per-r fit lookup is needed here,
unlike exp11's porous T_c(r) which had no closed-form value).
"""

import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

J, K = 1.0, 1.0
TC_EXACT = 2.0 * J / (K * np.log(1.0 + np.sqrt(2.0)))  # ~2.269185

R_VALUES = [0.125, 0.5]
L = 256
N_REPLICAS = 15
EQ_SWEEPS = 300
MEASURE_SWEEPS = 1000

T_FACTORS = [0.4, 0.6, 0.8, 0.9, 1.0, 1.05, 1.1, 1.2, 1.4, 1.7, 2.0]

# Free parameter -- default matches exp11's own replica-averaged std_h at
# the same (r, L=256), so the surface band is the same absolute row count
# on both experiments. Override per r to sensitivity-check.
SURFACE_BAND_WIDTH = {0.125: 4.4, 0.5: 6.4}

MC_MASTER_SEED = 20260817

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def sw_sweep(s, T, rng, J=J, K=K):
    """NN Swendsen-Wang: bond right (periodic, x/lateral) + bond down (open,
    y/height). Copied verbatim from exp9_clean_rectangular_strip_control/
    run_study.py."""
    Ly, Lx = s.shape
    N = Ly * Lx
    p = 1.0 - np.exp(-2.0 * J / (K * T))
    idx = np.arange(N).reshape(Ly, Lx)

    right = np.roll(idx, -1, axis=1)
    aligned_h = s == np.roll(s, -1, axis=1)
    act_h = aligned_h & (rng.random((Ly, Lx)) < p)
    rows = [idx[act_h]]
    cols = [right[act_h]]

    if Ly > 1:
        top, bot = s[:-1, :], s[1:, :]
        top_idx, bot_idx = idx[:-1, :], idx[1:, :]
        aligned_v = top == bot
        act_v = aligned_v & (rng.random(top.shape) < p)
        rows.append(top_idx[act_v])
        cols.append(bot_idx[act_v])

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    data = np.ones(rows.size, dtype=np.uint8)
    graph = coo_matrix((data, (rows, cols)), shape=(N, N))
    n_comp, labels = connected_components(graph, directed=False)
    flips = rng.choice(np.array([1, -1], dtype=np.int64), size=n_comp)
    return s * flips[labels].reshape(Ly, Lx)


def run_one(Ly, Lx, T, seed, band_width):
    """Equilibrate then measure, accumulating per-row |sum of spins| each
    measurement sweep, mirroring exp11's run_one."""
    rng = np.random.default_rng(seed)
    N = Ly * Lx
    s = rng.choice(np.array([-1, 1], dtype=np.int64), size=(Ly, Lx))

    for _ in range(EQ_SWEEPS):
        s = sw_sweep(s, T, rng)

    row_abs_sum = np.zeros(Ly, dtype=np.float64)
    M_sum = 0.0
    for _ in range(MEASURE_SWEEPS):
        s = sw_sweep(s, T, rng)
        row_sum = s.sum(axis=1)
        row_abs_sum += np.abs(row_sum)
        M_sum += abs(row_sum.sum())

    avg_row_abs_m = (row_abs_sum / MEASURE_SWEEPS) / Lx  # every row has exactly Lx particles (no voids)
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

    # rel_y for profile plotting: distance from nearest edge (0 = at either
    # edge, increasing toward the middle) -- folds top/bottom symmetry
    # together the same way exp11's rel_y=y-mean_h folds replicas together.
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
        T_values = [f * TC_EXACT for f in T_FACTORS]
        for rep in range(N_REPLICAS):
            mc_seeds = mc_seeds_flat[mc_idx:mc_idx + len(T_FACTORS)]
            mc_idx += len(T_FACTORS)
            units.append((r, rep, mc_seeds, T_values))

    units.sort(key=lambda u: -u[0])

    summary_path = os.path.join(DATA_DIR, "summary_surface_bulk.csv")
    profile_path = os.path.join(DATA_DIR, "profile_surface_bulk.csv")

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
