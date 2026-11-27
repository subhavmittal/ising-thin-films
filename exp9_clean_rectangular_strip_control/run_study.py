"""
Experiment 9: clean rectangular strip control (no ballistic deposition,
no disorder) -- direct test of the correction made in exp7's README
("Theoretical context"). Question: does the same susceptibility-peak
growth-exponent bending seen in exp7's porous r=0.2,0.3,0.5 data at
L=128->256->512 also show up on a fully dense, non-disordered rectangular
Ising strip of the same shape? If yes, that confirms it's ordinary
finite-size corrections-to-scaling on the way to a real T_c, not a
disorder/percolation-specific effect. If the porous system bends more (or
differently) than this clean control, that isolates a genuine
disorder-specific contribution on top of the generic corrections.

Deliberately NN (nearest-neighbor) only, not NNN (8-neighbor) like the
disordered films -- this sacrifices an exact interaction-range match in
exchange for an EXACT, closed-form ground truth to check convergence
against: Onsager's solution, T_c = 2J/(K ln(1+sqrt(2))) ~ 2.269,
gamma/nu=7/4, beta/nu=1/8, 1/nu=1. A dense NNN control (matching exp7's
interaction range exactly) would isolate the disorder variable even more
tightly but has no closed-form comparison point -- worth doing as a
follow-up if this run doesn't settle the question. See exp7's README for
the full reasoning.

Geometry: periodic BC laterally (L, matching every other experiment in
this project), open BC in height (Ly = round(r*L), matching the
disordered films' convention) -- but every site occupied (no voids). Same
r in {0.125, 0.2, 0.3, 0.5}, L in {128, 256, 512} as exp7, so results are
directly comparable side by side.

No quenched disorder here -- there is no "geometry" step at all, unlike
the ballistic-deposition experiments. Each replica is just an independent
Swendsen-Wang trajectory (different initial random spin configuration +
independent thermal RNG stream) on the SAME underlying lattice. 30
replicas kept anyway (not exp2's 8) for exact methodological parity with
exp7's replica count, even though the quenched-disorder-driven need for
high replica counts (see the project's experiment methodology) doesn't
apply here -- the SEM should be much smaller per replica than in exp7 at
matched L.

T grid: 40 points bracketing T_c=2.269 (not exp7's grid, which was tuned
for the porous system's much lower fitted T_c~1.3) -- same bracketing
convention as exp2_2D_finite_size_scaling's validated dense-lattice run.

Swendsen-Wang cluster dynamics (not Metropolis) -- this system sits near
a genuine T_c, so cluster updates are needed to avoid critical slowing
down, same reasoning as exp2 (see
the project's experiment methodology).
"""

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

J, K = 1.0, 1.0
TC_EXACT = 2.0 * J / (K * np.log(1.0 + np.sqrt(2.0)))  # ~2.269185
GAMMA_OVER_NU_EXACT = 7.0 / 4.0
BETA_OVER_NU_EXACT = 1.0 / 8.0
INV_NU_EXACT = 1.0

R_VALUES = [0.125, 0.2, 0.3, 0.5]
L_VALUES = [128, 256, 512]
T_VALUES = np.linspace(1.8, 2.8, 40)
N_REPLICAS = 30
EQ_SWEEPS = 300
MEASURE_SWEEPS = 600
MASTER_SEED = 20260809

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def sw_sweep(s, T, rng, J=J, K=K):
    """NN Swendsen-Wang: bond right (periodic, x/lateral) + bond down
    (open, y/height, no wraparound at the top/bottom edge). Standard
    Fortuin-Kasteleyn: activate a bond between aligned neighbors with
    probability 1-exp(-2J/KT); connected components via a whole-lattice
    sparse graph (same tool as exp2/exp6/exp7); flip each cluster
    independently with probability 1/2."""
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


def calc_energy(s):
    e_h = np.sum(s * np.roll(s, -1, axis=1))  # periodic, lateral
    e_v = np.sum(s[:-1, :] * s[1:, :]) if s.shape[0] > 1 else 0.0  # open, height
    return -J * (e_h + e_v)


def calc_magnetization(s):
    return np.sum(s)


def run_one(Ly, Lx, T, seed):
    rng = np.random.default_rng(seed)
    N = Ly * Lx
    s = rng.choice(np.array([-1, 1], dtype=np.int64), size=(Ly, Lx))

    for _ in range(EQ_SWEEPS):
        s = sw_sweep(s, T, rng)

    E_sum = M_sum = E2_sum = M2_sum = 0.0
    for _ in range(MEASURE_SWEEPS):
        s = sw_sweep(s, T, rng)
        E = calc_energy(s)
        M = calc_magnetization(s)
        E_sum += E
        M_sum += abs(M)
        E2_sum += E * E
        M2_sum += M * M

    n = MEASURE_SWEEPS
    avg_E, avg_M = E_sum / n / N, M_sum / n / N
    avg_E2, avg_M2 = E2_sum / n / N, M2_sum / n / N
    specific_heat = (avg_E2 - N * avg_E ** 2) / (K * T ** 2)
    susceptibility = (avg_M2 - N * avg_M ** 2) / (K * T)
    return avg_E, avg_M, avg_E2, avg_M2, specific_heat, susceptibility


def run_unit(r, L, rep, mc_seeds, T_values):
    """One (r, L, replica): same dense LxLy lattice every time (no
    disorder) -- only the MC thermal trajectory differs between replicas."""
    Ly = max(1, round(r * L))
    Lx = L
    rows = []
    for T, seed in zip(T_values, mc_seeds):
        avg_E, avg_M, avg_E2, avg_M2, C, chi = run_one(Ly, Lx, float(T), seed)
        rows.append([r, L, T, rep, Ly * Lx, Ly, avg_E, avg_M, avg_E2, avg_M2, C, chi])
    return rows


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    metadata = dict(
        J=J, K=K,
        TC_EXACT=TC_EXACT, GAMMA_OVER_NU_EXACT=GAMMA_OVER_NU_EXACT,
        BETA_OVER_NU_EXACT=BETA_OVER_NU_EXACT, INV_NU_EXACT=INV_NU_EXACT,
        R_VALUES=R_VALUES, L_VALUES=L_VALUES,
        T_VALUES=T_VALUES.tolist(),
        N_REPLICAS=N_REPLICAS, EQ_SWEEPS=EQ_SWEEPS, MEASURE_SWEEPS=MEASURE_SWEEPS,
        MASTER_SEED=MASTER_SEED,
        purpose="Experiment 9: clean (dense, non-disordered) rectangular-strip "
                "control for exp7's susceptibility-peak growth-exponent bending. "
                "NN coupling (exact Onsager ground truth), periodic-lateral/"
                "open-height BC matching the disordered films, same r/L grid as exp7.",
        boundary_conditions="periodic (lateral, x), open (height, y)",
        interactions="NN only (4-neighbor) -- deliberately NOT NNN, see docstring",
        update_rule="Swendsen-Wang (Fortuin-Kasteleyn cluster), same as exp2/6/7",
        replica_convention="each replica = independent MC thermal trajectory on "
                            "the SAME dense lattice (no quenched disorder here)",
        aspect_ratio_definition="r = Ly / Lx; Ly = round(r*Lx), Lx = L",
        parallelization="process pool over (r,L,replica) units, largest-N first",
    )
    with open(os.path.join(DATA_DIR, "metadata_study9.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    mc_ss = np.random.SeedSequence(MASTER_SEED)
    mc_seeds_flat = mc_ss.spawn(len(R_VALUES) * len(L_VALUES) * N_REPLICAS * len(T_VALUES))

    units = []
    mc_idx = 0
    for r in R_VALUES:
        for L in L_VALUES:
            for rep in range(N_REPLICAS):
                mc_seeds = mc_seeds_flat[mc_idx:mc_idx + len(T_VALUES)]
                mc_idx += len(T_VALUES)
                units.append((r, L, rep, mc_seeds, T_VALUES))

    units.sort(key=lambda u: -(u[0] * u[1] ** 2))

    out_path = os.path.join(DATA_DIR, "raw_results_study9.csv")
    t_start = time.time()
    done = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["r", "L", "T", "replica", "N_particles", "actual_height", "avg_E", "avg_M",
                    "avg_E2", "avg_M2", "specific_heat", "susceptibility"])
        with ProcessPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(run_unit, *unit): unit for unit in units}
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
    print(f"Done. Experiment 9 results written to {out_path}")


if __name__ == "__main__":
    main()
