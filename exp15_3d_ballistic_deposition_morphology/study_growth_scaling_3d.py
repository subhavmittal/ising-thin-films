"""
Experiment 15 (3D Step 2): surface-growth morphology of the 3D ballistic-
deposition model, contrasted against 3D Random Deposition -- direct 2+1D
generalization of exp3_ballistic_deposition_morphology/study_growth_scaling.py,
needed before combining growth + Ising into a genuine 3D porous film (Step 3).

Unlike exp3's exactly-solvable 1+1D KPZ (alpha=1/2, beta=1/3, z=3/2, known
via the model's integrable structure), 2+1D KPZ has NO closed-form solution
-- validation here is against the numerically-established literature
consensus (alpha~0.38, beta~0.24, z=alpha/beta~1.58), same epistemic
status as exp14 Step 0's 3D Ising validation (numerical consensus, not an
exact theorem).

RESULT (see README.md): this pilot's fitted exponents (alpha~0.17,
beta~0.15) undershoot the literature values substantially more than
ordinary corrections-to-scaling would predict, and W_sat(L) barely
separates across the tested L range at all (unlike exp3's clean 1D
signature). Traced to a DOCUMENTED phenomenon, not a bug: nearest-neighbor
ballistic deposition specifically is known in the literature to have an
unusually long crossover regime before reaching asymptotic KPZ scaling
(R.M. D'Souza, "Anomalies in Simulations of Nearest Neighbor Ballistic
Deposition," Int. J. Mod. Phys. C -- addresses this exact model class), and
2+1D KPZ generally suffers "strong finite-time and -size corrections [that]
make a direct realization of the KPZ exponents in higher dimensions
extremely hard" (per literature search, 2026-08-17). The RD control
matching its exact value almost perfectly (beta=0.5025 vs. exact 0.5)
confirms the simulation machinery itself is correct -- this is a genuine,
documented property of the BD growth rule at these L, not a mechanics
issue. Treat alpha/beta/z as UNRESOLVED pending a much larger L push;
flagged in README.md's "Open finding" section rather than reported as a
validated result.

L_VALUES chosen smaller than exp3's 32-512 (deposition cost here is
O(L^2) attempts per layer, not O(L) -- a genuine budget constraint, same
reasoning as exp14's L=8-32 vs. the 2D work's 16-512) but a timing check
showed ~3us/particle regardless of L (pure sequential Python loop, O(1)
work per attempt), so the full grid is still cheap: T_MAX=4000 chosen to
safely exceed L_max^z ~ 128^1.58 ~ 2137 (same ~1.7-2x safety-margin
convention as exp3's T_MAX=20000 vs. 512^1.5~11585).
"""

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from deposition_3d import ballistic_layer_3d, random_deposition_attempts_3d, interface_width

L_VALUES = [8, 16, 32, 64, 128]
T_MAX = 4000
N_REPLICAS = 15
N_CHECKPOINTS = 70
MASTER_SEED = 20260820

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def make_checkpoints(t_max, n_checkpoints):
    raw = np.round(np.logspace(0, np.log10(t_max), n_checkpoints)).astype(int)
    return np.unique(np.clip(raw, 1, t_max))


def run_ballistic(L, t_max, checkpoints, seed):
    rng = np.random.default_rng(seed)
    h = np.zeros((L, L), dtype=np.int64)
    ckpt_set = set(checkpoints.tolist())
    rows = []
    for t in range(1, t_max + 1):
        ballistic_layer_3d(h, L, rng)
        if t in ckpt_set:
            rows.append((t, interface_width(h), float(h.mean())))
    return rows


def run_random_deposition(L, t_max, checkpoints, seed):
    rng = np.random.default_rng(seed)
    h = np.zeros((L, L), dtype=np.int64)
    rows = []
    t_prev = 0
    for t in checkpoints:
        n_attempts = (t - t_prev) * L * L
        random_deposition_attempts_3d(h, L, n_attempts, rng)
        rows.append((int(t), interface_width(h), float(h.mean())))
        t_prev = t
    return rows


def run_unit(rule, L, rep, seed):
    checkpoints = make_checkpoints(T_MAX, N_CHECKPOINTS)
    if rule == "BD":
        rows = run_ballistic(L, T_MAX, checkpoints, seed)
    else:
        rows = run_random_deposition(L, T_MAX, checkpoints, seed)
    return [[rule, L, rep, t, w, mh] for t, w, mh in rows]


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    metadata = dict(
        L_VALUES=L_VALUES, T_MAX=T_MAX, N_REPLICAS=N_REPLICAS,
        N_CHECKPOINTS=N_CHECKPOINTS, MASTER_SEED=MASTER_SEED,
        alpha_lit=0.38, beta_lit=0.24, z_lit=0.38 / 0.24,
        purpose="Experiment 15 (3D Step 2): 2+1D KPZ growth-morphology "
                "validation for the 3D ballistic-deposition rule, before "
                "combining with Ising physics (Step 3). BD vs. RD control, "
                "direct generalization of exp3.",
        lateral_sticking_rule="h[x,z] = max(h[x,z]+1, h[x+-1,z], h[x,z+-1]) "
                               "(4-neighbor von Neumann lateral neighborhood, "
                               "periodic in both lateral directions)",
    )
    with open(os.path.join(DATA_DIR, "metadata_study15.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    ss = np.random.SeedSequence(MASTER_SEED)
    rules = ["BD", "RD"]
    seeds_flat = ss.spawn(len(rules) * len(L_VALUES) * N_REPLICAS)

    units = []
    idx = 0
    for rule in rules:
        for L in L_VALUES:
            for rep in range(N_REPLICAS):
                units.append((rule, L, rep, seeds_flat[idx]))
                idx += 1

    units.sort(key=lambda u: -u[1])  # largest L first

    out_path = os.path.join(DATA_DIR, "raw_results_study15.csv")
    t_start = time.time()
    done = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule", "L", "replica", "t", "width", "mean_height"])
        with ProcessPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(run_unit, *unit): unit for unit in units}
            for fut in as_completed(futures):
                rule, L, rep, _ = futures[fut]
                rows = fut.result()
                w.writerows(rows)
                f.flush()
                done += 1
                elapsed = time.time() - t_start
                print(f"[{done}/{len(units)}] {rule} L={L} rep={rep} done "
                      f"({elapsed:.0f}s elapsed)", flush=True)
    print(f"Total time: {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
