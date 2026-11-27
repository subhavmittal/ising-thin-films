"""
Experiment 18a: fixed-thickness T_c(h) sweep, DENSE (clean) 3D slab.

Unlike every prior experiment's r=height/L aspect-ratio family (which
converges to a thickness-INDEPENDENT bulk T_c), this fixes an absolute
integer height h and grows only the lateral L to probe the genuine
thickness-dependent T_c(h) -- the actual quantity real thin-film
Curie-temperature literature (T_c(t)=T_c(bulk)(1-t0/t)^lambda) measures.
See conversation for full motivation.

h=1 here is a true 2D Ising monolayer (both lateral directions periodic),
not a degenerate quasi-1D chain -- expected T_c(h) to rise monotonically
from Onsager's 2D value (2.269) at h=1 toward exp14's pure 3D bulk value
(4.5115) as h->infinity, staying positive throughout (no true critical
thickness expected for the CLEAN case -- see conversation).

Single L=32 per h (not a full L-extrapolation per h) -- first-pass
scoping, matching this project's tiered approach; calibration probe
(see conversation) confirmed clean, well-separated peaks at this L across
h=1..16. Shared T grid across all h (not per-h fine grids) since the
peak location itself is the main unknown here, not just its precise
value -- a wide-enough shared grid avoids missing an unexpected peak
location the way a narrow per-h window centered on a wrong guess could.
"""

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from sw_cluster_3d_slab_dense import sw_sweep, calc_magnetization

J, K = 1.0, 1.0
H_VALUES = [1, 2, 4, 8, 16]
L = 32
N_REPLICAS = 20
EQ_SWEEPS = 300
MEASURE_SWEEPS = 800
T_VALUES = np.linspace(2.0, 4.8, 41)
MASTER_SEED = 20260817

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def run_one(h, L, T, seed):
    rng = np.random.default_rng(seed)
    N = h * L * L
    s = rng.choice(np.array([-1, 1], dtype=np.int64), size=(h, L, L))

    for _ in range(EQ_SWEEPS):
        s = sw_sweep(s, T, rng, J=J, K=K)

    M_sum = M2_sum = 0.0
    for _ in range(MEASURE_SWEEPS):
        s = sw_sweep(s, T, rng, J=J, K=K)
        M = calc_magnetization(s)
        M_sum += abs(M)
        M2_sum += M * M

    n = MEASURE_SWEEPS
    avg_M, avg_M2 = M_sum / n / N, M2_sum / n / N
    susceptibility = (avg_M2 - N * avg_M ** 2) / (K * T)
    return avg_M, susceptibility


def run_unit(h, rep, mc_seeds, T_values):
    rows = []
    for T, seed in zip(T_values, mc_seeds):
        avg_M, chi = run_one(h, L, float(T), seed)
        rows.append([h, L, T, rep, h * L * L, avg_M, chi])
    return rows


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    metadata = dict(H_VALUES=H_VALUES, L=L, N_REPLICAS=N_REPLICAS,
                     EQ_SWEEPS=EQ_SWEEPS, MEASURE_SWEEPS=MEASURE_SWEEPS,
                     T_VALUES=T_VALUES.tolist(), MASTER_SEED=MASTER_SEED,
                     purpose="Exp18a: fixed-thickness T_c(h), dense 3D slab")
    with open(os.path.join(DATA_DIR, "metadata_dense.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    mc_ss = np.random.SeedSequence(MASTER_SEED)
    mc_seeds_flat = mc_ss.spawn(len(H_VALUES) * N_REPLICAS * len(T_VALUES))

    units = []
    idx = 0
    for h in H_VALUES:
        for rep in range(N_REPLICAS):
            mc_seeds = mc_seeds_flat[idx:idx + len(T_VALUES)]
            idx += len(T_VALUES)
            units.append((h, rep, mc_seeds, T_VALUES))
    units.sort(key=lambda u: -u[0])

    out_path = os.path.join(DATA_DIR, "raw_results_dense.csv")
    t_start = time.time()
    done = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["h", "L", "T", "replica", "N", "avg_M", "susceptibility"])
        with ProcessPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(run_unit, *unit): unit for unit in units}
            for fut in as_completed(futures):
                h, rep, *_ = futures[fut]
                rows = fut.result()
                w.writerows(rows)
                f.flush()
                done += 1
                elapsed = time.time() - t_start
                print(f"[{done}/{len(units)}] h={h} rep={rep} done ({elapsed:.0f}s)", flush=True)
    print(f"Total time: {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
