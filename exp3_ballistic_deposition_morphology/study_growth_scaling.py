"""
Experiment 3: surface-growth morphology of the ballistic-deposition model,
contrasted against plain Random Deposition.

Question: the thin-film thesis eventually needs an Ising model coupled to a
ballistically-deposited film's morphology. Before adding spins, this
experiment characterizes the growth process itself -- does the existing
lateral-sticking ballistic-deposition (BD) rule actually reproduce the
Kardar-Parisi-Zhang (KPZ) universality class exponents expected for 1+1D
ballistic deposition (roughness exponent alpha=1/2, growth exponent
beta=1/3, dynamic exponent z=3/2, all exactly known -- not just numerically
estimated -- via the model's integrable structure), and do those exponents
meaningfully differ from a simpler growth rule? Random Deposition (RD, no
lateral sticking -- particles just stack straight down with no correlation
between columns) is used as that contrasting control: RD has an *exact*
closed-form prediction for its interface width (see analyze_and_plot.py),
since it reduces to independent per-column counting statistics, and it never
saturates (beta=1/2 forever, no finite correlation length) -- a completely
different scaling story from BD.

Method
------
For both rules (BD, RD), for L in L_VALUES, for N_REPLICAS independent runs
each, deposit up to T_MAX layers, recording the interface width W(L,t) (and
mean height, as a sanity check) at log-spaced checkpoints. T_MAX=20000 is
chosen to safely exceed L_max^z ~ 512^1.5 ~ 11585 (expected KPZ z), so the
largest L reaches saturation with room to spare, while smaller L saturate
early and give a long flat plateau to average over for the alpha fit.

Raw per-replica, per-checkpoint data is saved to data/raw_results.csv
together with data/metadata.json (every parameter + the master seed), so
analyze_and_plot.py can regenerate all figures without rerunning anything.
"""

import csv
import json
import os
import time

import numpy as np

from deposition import ballistic_layer, random_deposition_attempts, interface_width

L_VALUES = [32, 64, 128, 256, 512]
T_MAX = 20000
N_REPLICAS = 30
N_CHECKPOINTS = 90
MASTER_SEED = 20260807

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def make_checkpoints(t_max, n_checkpoints):
    """Unique integer layer indices, log-spaced from 1 to t_max."""
    raw = np.round(np.logspace(0, np.log10(t_max), n_checkpoints)).astype(int)
    return np.unique(np.clip(raw, 1, t_max))


def run_ballistic(L, t_max, checkpoints, seed):
    rng = np.random.default_rng(seed)
    h = np.zeros(L, dtype=np.int64)
    ckpt_set = set(checkpoints.tolist())
    rows = []
    for t in range(1, t_max + 1):
        ballistic_layer(h, L, rng)
        if t in ckpt_set:
            rows.append((t, interface_width(h), float(h.mean())))
    return rows


def run_random_deposition(L, t_max, checkpoints, seed):
    """Jumps directly between checkpoints via multinomial increments --
    valid because RD attempts are i.i.d. across columns and across time, so
    no intermediate layer-by-layer state is needed."""
    rng = np.random.default_rng(seed)
    h = np.zeros(L, dtype=np.int64)
    rows = []
    t_prev = 0
    for t in checkpoints:
        n_attempts = (int(t) - t_prev) * L
        random_deposition_attempts(h, L, n_attempts, rng)
        rows.append((int(t), interface_width(h), float(h.mean())))
        t_prev = int(t)
    return rows


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    checkpoints = make_checkpoints(T_MAX, N_CHECKPOINTS)

    metadata = dict(
        L_VALUES=L_VALUES,
        T_MAX=T_MAX,
        N_REPLICAS=N_REPLICAS,
        checkpoints=checkpoints.tolist(),
        MASTER_SEED=MASTER_SEED,
        boundary_conditions="periodic (lateral)",
        rules=dict(
            BD="ballistic deposition: h[site] = max(h[site]+1, h[site-1], h[site+1])",
            RD="random deposition: h[site] += 1, no lateral correlation",
        ),
    )
    with open(os.path.join(DATA_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    total_runs = 2 * len(L_VALUES) * N_REPLICAS
    ss = np.random.SeedSequence(MASTER_SEED)
    child_seeds = ss.spawn(total_runs)

    out_path = os.path.join(DATA_DIR, "raw_results.csv")
    t_start = time.time()
    run_idx = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule", "L", "replica", "t", "width", "mean_height"])
        for rule, run_fn in [("BD", run_ballistic), ("RD", run_random_deposition)]:
            for L in L_VALUES:
                for rep in range(N_REPLICAS):
                    seed = child_seeds[run_idx]
                    run_idx += 1
                    rows = run_fn(L, T_MAX, checkpoints, seed)
                    for t, width, mean_h in rows:
                        w.writerow([rule, L, rep, t, width, mean_h])
                    if run_idx % 20 == 0:
                        f.flush()
                        elapsed = time.time() - t_start
                        rate = run_idx / elapsed
                        eta = (total_runs - run_idx) / rate
                        print(f"[{run_idx}/{total_runs}] rule={rule} L={L} "
                              f"elapsed={elapsed:.0f}s eta={eta:.0f}s")
    print(f"Done. Raw results written to {out_path}")


if __name__ == "__main__":
    main()
