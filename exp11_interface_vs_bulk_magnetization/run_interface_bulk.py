"""
Experiment 11: interface vs. bulk magnetization decomposition.

Motivation (professor feedback, point 4, tracked in
the supervisor feedback notes): the system-wide magnetization used in
every prior experiment (exp5-exp10) averages over the whole deposited
film. If the growth interface (the rough top surface, where lateral
bonding is incomplete and coordination is lower) behaves differently from
the interior, a bulk-dominated average could be masking that effect
entirely -- most of a film's particles sit well below the interface, so a
bulk transition signature would swamp a distinct interface one in a single
system-wide number.

Approach: reuse the exact SAME quenched deposition geometries exp10 used
(via geometry_seeds.py's lookup, first N_REPLICAS of its 30), reuse the
same Swendsen-Wang engine, but during the measurement sweeps also
accumulate the PER-ROW (per-height) magnetization, not just the system
total. "Interface" is defined per professor's suggestion as the band of
rows within one standard deviation of each replica's own mean surface
height (`h.mean() +/- h.std()`, both computed directly from the final
deposition height profile `h` -- this IS the interface roughness/width
measure from exp3). "Bulk" is defined as rows more than one std below the
mean height (deep interior, away from the growth front) -- this also
naturally stays away from the OTHER open boundary (the substrate at y=0),
which is known from the project notes on the dimensional crossover length to have its
own surface-penalty suppression, so a well-separated bulk window avoids
conflating the two effects.

Since each replica has a different absolute mean height (though the same
r, L), rows are re-expressed as `rel_y = y - mean_h_i` per replica before
comparing/pooling across replicas -- this is what lets "the interface" and
"the bulk" mean the same physical thing across different quenched
disorder realizations.

Two r chosen to contrast thin vs. thick films at the same L: r=0.125 (this
project's most strip-like/interface-dominated case throughout exp5-exp10)
and r=0.5 (much more room for a genuine flat bulk region away from both
boundaries). L=256 (already fully resolved in exp10, so T_c(r) is known
precisely; also cheap enough for a same-day pilot run vs. L=512/1024).
N_REPLICAS=15 (half of exp10's 30) and an 11-point T grid spanning well
below to well above each r's own T_c(r) (not just near the peak -- this
run compares curve SHAPE, not exponents, so a wide qualitative sweep
matters more than fine peak resolution) -- deliberately a smaller/cheaper
pilot than exp10's fine-grid runs; scale up (more T points, more
replicas, add r=0.2/0.3, push L) only if the pilot shows a real effect
worth resolving more precisely.
"""

import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from deposition_multilayer import deposit_multilayer
from ising_mc import assign_spins
from sw_cluster import sw_sweep
from geometry_seeds import build_geom_seed_lookup

J, K = 1.0, 1.0
R_VALUES = [0.125, 0.5]
L = 256
N_REPLICAS = 15
EQ_SWEEPS = 300
MEASURE_SWEEPS = 1000

# T_c(r) fits from exp10_porous_peak_refinement/README.md's data-collapse
# table (128,256,512,1024 for r=0.125; 128,256,512 for r=0.5).
TC_FIT = {0.125: 1.2880, 0.5: 1.2844}
T_FACTORS = [0.4, 0.6, 0.8, 0.9, 1.0, 1.05, 1.1, 1.2, 1.4, 1.7, 2.0]

MC_MASTER_SEED = 20260816

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def run_one(particles, actual_height, L, T, seed, mean_h, std_h):
    """Equilibrate then measure, accumulating per-row |sum of spins| each
    measurement sweep (not just the system total)."""
    rng = np.random.default_rng(seed)
    N = len(particles)
    s = assign_spins(particles, actual_height, L, rng)

    for _ in range(EQ_SWEEPS):
        s = sw_sweep(s, T, rng, J=J, K=K)

    row_abs_sum = np.zeros(actual_height, dtype=np.float64)
    M_sum = 0.0
    for _ in range(MEASURE_SWEEPS):
        s = sw_sweep(s, T, rng, J=J, K=K)
        row_sum = s.sum(axis=1)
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
    # "Bulk" excludes a std_h-wide band near BOTH open boundaries -- not just
    # the growth interface but also the substrate at y=0, which the pilot
    # run showed is independently suppressed (own open-boundary surface
    # penalty, see the project notes on the dimensional crossover length). Without this,
    # "bulk" silently included the substrate-adjacent rows and their
    # suppression dragged the bulk average down toward the interface value,
    # masking the genuine mid-film plateau.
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
    h, particles, actual_height = deposit_multilayer(L, n_layers, geom_rng)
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
    geom_lookup = build_geom_seed_lookup()

    combos = R_VALUES
    mc_ss = np.random.SeedSequence(MC_MASTER_SEED)
    mc_seeds_flat = mc_ss.spawn(len(combos) * N_REPLICAS * len(T_FACTORS))

    units = []
    mc_idx = 0
    for r in R_VALUES:
        T_values = [f * TC_FIT[r] for f in T_FACTORS]
        for rep in range(N_REPLICAS):
            geom_seed = geom_lookup[(r, L, rep)]
            mc_seeds = mc_seeds_flat[mc_idx:mc_idx + len(T_FACTORS)]
            mc_idx += len(T_FACTORS)
            units.append((r, rep, geom_seed, mc_seeds, T_values))

    units.sort(key=lambda u: -u[0])  # larger r (taller film) first

    summary_path = os.path.join(DATA_DIR, "summary_interface_bulk.csv")
    profile_path = os.path.join(DATA_DIR, "profile_interface_bulk.csv")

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
