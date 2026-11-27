"""
Experiment 17: interface vs. bulk magnetization decomposition, 3D porous
film -- direct 3D generalization of
exp11_interface_vs_bulk_magnetization/run_interface_bulk.py, reusing
exp16's validated 3D BD+Ising engine (deposition_3d_multilayer.py,
sw_cluster_3d_porous.py).

Motivation (same as exp11, now testing in a genuine 3D slab instead of
the 2D strip): does the growth interface (rough top surface, incomplete
lateral bonding) show a distinct, less-ordered magnetization signature
from the bulk interior, and does the system-wide total mask that signature
the way it did in 2D?

Interface/bulk definition unchanged from exp11: per replica, mean_h =
h.mean() and std_h = h.std() computed over the L*L lateral height profile
(this project's roughness measure, exp3). Interface = rows (height layers)
within std_h of mean_h. Bulk = rows more than std_h from BOTH the
interface AND the substrate (y=0, also an open boundary here) -- same fix
exp11 needed after its initial two-region split wrongly conflated the two.

L=40 chosen (not L=16/24 used in exp16's original scoping run) because it
gives the most room for a genuine bulk region away from both boundaries:
average actual_height at L=40 is ~20.7 (r=0.125) and ~70.6 (r=0.5) --
r=0.125's smaller number means the interface/substrate bands (each ~1
std_h~1.14 wide) still leave decent room, unlike L=16 (height~9, std~0.91,
barely any room at all). Compute is cheap enough (per exp16's timing
data) that using the largest already-characterized L was free to choose.

T grid: 3 points (0.8x, 1.0x, 1.4x T_c(fit)) per r, matching exp11's
convention, using exp16's fine-grid T_c(fit) values (r=0.125: 1.251,
r=0.5: 1.210 -- note r=0.125's fit is still climbing/not fully converged
per exp16's README_fine.md, so treat this as the same "provisional"
reference point exp11 used, not a precision value).
"""

import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from deposition_3d_multilayer import deposit_multilayer_3d, assign_spins_3d
from sw_cluster_3d_porous import sw_sweep

J, K = 1.0, 1.0
R_VALUES = [0.125, 0.5]
L = 40
N_REPLICAS = 20
EQ_SWEEPS = 300
MEASURE_SWEEPS = 800

TC_FIT = {0.125: 1.251, 0.5: 1.210}  # exp16 fine-grid push, see README_fine.md
T_FACTORS = [0.8, 1.0, 1.4]

MC_MASTER_SEED = 20260817

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def run_one(particles, actual_height, L, T, seed, mean_h, std_h):
    rng = np.random.default_rng(seed)
    N = len(particles)
    s = assign_spins_3d(particles, actual_height, L, rng)

    for _ in range(EQ_SWEEPS):
        s = sw_sweep(s, T, rng, J=J, K=K)

    row_abs_sum = np.zeros(actual_height, dtype=np.float64)
    M_sum = 0.0
    for _ in range(MEASURE_SWEEPS):
        s = sw_sweep(s, T, rng, J=J, K=K)
        row_sum = s.sum(axis=(1, 2))
        row_abs_sum += np.abs(row_sum)
        M_sum += abs(row_sum.sum())

    N_row = np.bincount(particles[:, 0], minlength=actual_height).astype(np.float64)
    avg_row_abs_m = np.divide(
        row_abs_sum / MEASURE_SWEEPS, N_row,
        out=np.zeros_like(row_abs_sum), where=N_row > 0,
    )
    avg_M_total = M_sum / MEASURE_SWEEPS / N

    y = np.arange(actual_height)
    rel_y = y - mean_h
    interface_mask = np.abs(rel_y) <= std_h
    bulk_mask = (rel_y < -std_h) & (y > std_h)

    def region_avg(mask):
        n_particles_region = N_row[mask].sum()
        if n_particles_region == 0:
            return np.nan, 0.0
        weighted = (avg_row_abs_m[mask] * N_row[mask]).sum() / n_particles_region
        return weighted, n_particles_region

    m_interface, n_interface = region_avg(interface_mask)
    m_bulk, n_bulk = region_avg(bulk_mask)

    return avg_M_total, m_interface, n_interface, m_bulk, n_bulk, y, rel_y, avg_row_abs_m, N_row


def run_unit(r, rep, geom_seed, mc_seeds, T_values):
    n_layers = max(1, round(r * L))
    geom_rng = np.random.default_rng(geom_seed)
    h, particles, actual_height = deposit_multilayer_3d(L, n_layers, geom_rng)
    N_particles = len(particles)
    mean_h, std_h = float(h.mean()), float(h.std())

    summary_rows = []
    profile_rows = []
    for T, seed in zip(T_values, mc_seeds):
        (avg_M, m_int, n_int, m_bulk, n_bulk,
         y, rel_y, avg_row_abs_m, N_row) = run_one(
            particles, actual_height, L, float(T), seed, mean_h, std_h)
        summary_rows.append([r, L, T, rep, N_particles, actual_height,
                              mean_h, std_h, avg_M, m_int, n_int, m_bulk, n_bulk])
        for yi, ryi, mi, ni in zip(y, rel_y, avg_row_abs_m, N_row):
            if ni > 0:
                profile_rows.append([r, L, T, rep, int(yi), float(ryi), float(mi), float(ni)])
    return summary_rows, profile_rows


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    geom_ss = np.random.SeedSequence(MC_MASTER_SEED)
    geom_seeds_flat = geom_ss.spawn(len(R_VALUES) * N_REPLICAS)
    mc_ss = np.random.SeedSequence(MC_MASTER_SEED + 1)
    mc_seeds_flat = mc_ss.spawn(len(R_VALUES) * N_REPLICAS * len(T_FACTORS))

    units = []
    geom_idx = mc_idx = 0
    for r in R_VALUES:
        T_values = [f * TC_FIT[r] for f in T_FACTORS]
        for rep in range(N_REPLICAS):
            geom_seed = geom_seeds_flat[geom_idx]; geom_idx += 1
            mc_seeds = mc_seeds_flat[mc_idx:mc_idx + len(T_FACTORS)]
            mc_idx += len(T_FACTORS)
            units.append((r, rep, geom_seed, mc_seeds, T_values))

    units.sort(key=lambda u: -u[0])

    summary_path = os.path.join(DATA_DIR, "summary_interface_bulk_3d.csv")
    profile_path = os.path.join(DATA_DIR, "profile_interface_bulk_3d.csv")

    t_start = time.time()
    done = 0
    with open(summary_path, "w", newline="") as fs, open(profile_path, "w", newline="") as fp:
        ws = csv.writer(fs)
        wp = csv.writer(fp)
        ws.writerow(["r", "L", "T", "replica", "N_particles", "actual_height",
                     "mean_h", "std_h", "avg_M_total", "m_interface",
                     "n_interface", "m_bulk", "n_bulk"])
        wp.writerow(["r", "L", "T", "replica", "y", "rel_y", "avg_row_abs_m", "N_row"])
        with ProcessPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(run_unit, *unit): unit for unit in units}
            for fut in as_completed(futures):
                r, rep, *_ = futures[fut]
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
