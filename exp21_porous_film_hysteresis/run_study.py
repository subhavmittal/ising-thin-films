"""
Experiment 21: hysteresis of the 1+1D porous ballistic-deposition film
(r = 0.3, NNN, periodic x, open y) across temperature, ramp rate and size.

Question: in a finite system every loop closes at slow enough ramps, so the
test of a genuine transition is how the loop area depends on ramp rate AND
system size. Below T_c the area should decay only slowly with ramp rate and
not shrink (or grow) with L; above T_c it should go to zero with slowing
ramp for every L, essentially L-independently.

Protocol (exp8, validated there and in validate.py): local single-spin
Metropolis (4-colour vectorised, colour order reshuffled every sweep), start
all -1 at -B_MAX, ramp to +B_MAX and back in steps DB, SWEEPS_PER_STEP
sweeps at every field step, state carried over, never reset. No
Swendsen-Wang anywhere in this script.

Work unit = (L, sweeps_per_step, replica): one deposition geometry, all six
temperatures stacked in one engine (independent chains). The same geometry
(same geometry seed) is used for every rate and temperature of a replica, so
rate and T comparisons are paired.

Outputs (data/ only):
  raw_results_study21.csv     one row per (L, T, rate, replica)
  loops/loops_L{L}_spp{rate}_rep{rep}.npz   full loop curves of the unit
  metadata_study21.json       all parameters + master seed + seed layout
"""

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from deposition_multilayer import deposit_multilayer, occupancy_grid
from porous_hysteresis import (build_graph, colour_classes, field_schedule,
                               loop_observables, n_bonds, run_loops)

HERE = os.path.dirname(os.path.abspath(__file__))

J = 1.0
R = 0.3
TC = 1.3046                      # exp10 T_c(fit) for r = 0.3
T_OVER_TC = [0.5, 0.7, 0.85, 1.0, 1.2, 1.5]
B_MAX = 3.0                      # probe: loop saturated by B~2.25 at 0.5 T_c, 1 sweep/step
DB = 0.05                        # exp8's step
MASTER_SEED = 20261124

# Seed layout (fixed, so a later extension in L, rate or replicas replays
# identical geometries and MC streams): SeedSequence(MASTER_SEED).spawn(2)
# -> [geom_root, mc_root]; geom_root.spawn(len(L_LAYOUT)*REP_LAYOUT),
# index iL*REP_LAYOUT + rep; mc_root.spawn(len(L_LAYOUT)*len(RATE_LAYOUT)*
# REP_LAYOUT), index (iL*len(RATE_LAYOUT) + irate)*REP_LAYOUT + rep.
L_LAYOUT = [16, 32, 64, 128, 256, 512]
RATE_LAYOUT = [1, 4, 16, 64, 256, 1024, 4096, 16384]
REP_LAYOUT = 64

PRODUCTION = dict(L=[64, 128, 256], rates=[1, 4, 16, 64, 256, 1024, 4096], n_rep=12)
QUICK = dict(L=[16, 32], rates=[1, 4, 16], n_rep=2)

FIELDS = ["L", "T_over_Tc", "T", "sweeps_per_step", "replica", "N_spins", "height",
          "n_bonds", "giant_frac", "area", "Hc_up", "Hc_down", "Hc", "Mr_up", "Mr_down",
          "Mr", "M_top_up", "M_top_down", "M_end_down", "closure_top", "unit_wall_s"]


def seed_tables():
    """Replay the fixed seed layout once; returns lookup functions."""
    root = np.random.SeedSequence(MASTER_SEED)
    geom_root, mc_root = root.spawn(2)
    geom = geom_root.spawn(len(L_LAYOUT) * REP_LAYOUT)
    mc = mc_root.spawn(len(L_LAYOUT) * len(RATE_LAYOUT) * REP_LAYOUT)

    def seeds_for(L, rate, rep):
        iL, ir = L_LAYOUT.index(L), RATE_LAYOUT.index(rate)
        return geom[iL * REP_LAYOUT + rep], mc[(iL * len(RATE_LAYOUT) + ir) * REP_LAYOUT + rep]
    return seeds_for


def make_geometry(L, geom_seed):
    n_layers = max(1, round(R * L))
    _, particles, H = deposit_multilayer(L, n_layers, np.random.default_rng(geom_seed))
    occ = occupancy_grid(particles, H, L)
    rows, cols, nbr = build_graph(occ)
    classes = colour_classes(rows, cols, nbr, L)   # asserts no intra-class bond
    N = len(rows)
    i, k = np.nonzero(nbr < N)
    g = coo_matrix((np.ones(len(i), dtype=bool), (i, nbr[i, k])), shape=(N, N))
    _, lab = connected_components(g, directed=False)
    giant = np.bincount(lab).max() / N
    return n_layers, H, nbr, classes, float(giant)


def run_unit(L, rate, rep, geom_seed, mc_seed):
    t0 = time.time()
    n_layers, H, nbr, classes, giant = make_geometry(L, geom_seed)
    T_values = [f * TC for f in T_OVER_TC]
    B_up, M_up, B_down, M_down = run_loops(nbr, classes, T_values, B_MAX, DB, rate,
                                           np.random.default_rng(mc_seed), J=J)
    wall = time.time() - t0
    rows = []
    for i, (f, T) in enumerate(zip(T_OVER_TC, T_values)):
        o = loop_observables(B_up, M_up[i], B_down, M_down[i])
        rows.append(dict(L=L, T_over_Tc=f, T=T, sweeps_per_step=rate, replica=rep,
                         N_spins=nbr.shape[0], height=H, n_bonds=n_bonds(nbr),
                         giant_frac=giant, unit_wall_s=wall, **o))
    return L, rate, rep, rows, B_up, M_up.astype(np.float32), B_down, M_down.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test: tiny L, few rates, 2 replicas")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--resume", action="store_true", help="skip units already in the CSV")
    args = ap.parse_args()
    grid = QUICK if args.quick else PRODUCTION
    data_dir = os.path.join(HERE, "data", "quick") if args.quick else os.path.join(HERE, "data")
    loop_dir = os.path.join(data_dir, "loops")
    os.makedirs(loop_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "raw_results_study21.csv")

    n_steps = len(field_schedule(B_MAX, DB)[0])
    metadata = dict(
        experiment="exp21_porous_film_hysteresis", quick=args.quick,
        J=J, r=R, Tc_used=TC, Tc_source="exp10 T_c(fit), r=0.3",
        T_over_Tc=T_OVER_TC, T_values=[f * TC for f in T_OVER_TC],
        B_max=B_MAX, dB=DB, field_steps_per_branch=n_steps,
        L_values=grid["L"], sweeps_per_step=grid["rates"], n_replicas=grid["n_rep"],
        MASTER_SEED=MASTER_SEED,
        seed_layout=dict(L_LAYOUT=L_LAYOUT, RATE_LAYOUT=RATE_LAYOUT, REP_LAYOUT=REP_LAYOUT,
                         rule="SeedSequence(MASTER_SEED).spawn(2) -> [geom_root, mc_root]; "
                              "geom seed = geom_root.spawn(len(L_LAYOUT)*REP_LAYOUT)[iL*REP_LAYOUT+rep]; "
                              "mc seed = mc_root.spawn(len(L_LAYOUT)*len(RATE_LAYOUT)*REP_LAYOUT)"
                              "[(iL*len(RATE_LAYOUT)+irate)*REP_LAYOUT+rep]"),
        geometry="ballistic deposition, n_layers = round(r*L), each layer = L attempts, "
                 "rule h[i]=max(h[i]+1,h[i-1],h[i+1]) (exp5-exp10 deposition_multilayer.py)",
        interactions="NNN (8-neighbour king move), J=1, voids carry no spin",
        boundary_conditions="periodic x, open y",
        dynamics="single-spin Metropolis, 4-colour (row%2,col%2) vectorised, colour order "
                 "reshuffled every sweep; temperatures of one replica stacked as independent chains",
        protocol="start all -1 at -B_max; B: -B_max -> +B_max -> -B_max in steps dB; "
                 "sweeps_per_step sweeps per field step, state carried over, M recorded after "
                 "the last sweep of each step (exp8 protocol)",
        magnetisation="per occupied spin",
        observables="area = shoelace area of (B,M) loop; Hc_up/Hc_down = first zero crossing "
                    "of M on up/down branch (linear interpolation); Mr_up/Mr_down = M at B=0 on "
                    "each branch; Hc=(Hc_up-Hc_down)/2; Mr=(Mr_down-Mr_up)/2; closure_top = "
                    "|M_up(B_max)-M_down(B_max)|; giant_frac = largest connected NNN cluster / N",
        replica_convention="replica = independent deposition geometry, shared by all T and rates",
        workers=args.workers,
    )
    with open(os.path.join(data_dir, "metadata_study21.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    done_units = set()
    if args.resume and os.path.exists(csv_path):
        # a unit counts as done only if all its temperatures are present
        counts = {}
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                k = (int(row["L"]), int(row["sweeps_per_step"]), int(row["replica"]))
                counts[k] = counts.get(k, 0) + 1
        done_units = {k for k, c in counts.items() if c == len(T_OVER_TC)}

    seeds_for = seed_tables()
    units = []
    for L in grid["L"]:
        for rate in grid["rates"]:
            for rep in range(grid["n_rep"]):
                if (L, rate, rep) in done_units:
                    continue
                g, m = seeds_for(L, rate, rep)
                cost = R * L * L * rate
                units.append((cost, L, rate, rep, g, m))
    units.sort(key=lambda u: -u[0])
    total_cost = sum(u[0] for u in units)
    print(f"Experiment 21: {len(units)} units ({len(done_units)} already done), "
          f"{n_steps} field steps per branch, workers={args.workers}", flush=True)

    write_header = not (args.resume and os.path.exists(csv_path))
    t_start = time.time()
    done = 0
    cost_done = 0.0
    with open(csv_path, "w" if write_header else "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(run_unit, L, rate, rep, g, m): (cost, L, rate, rep)
                    for cost, L, rate, rep, g, m in units}
            for fut in as_completed(futs):
                cost, L, rate, rep = futs[fut]
                L_, rate_, rep_, rows, B_up, M_up, B_down, M_down = fut.result()
                for row in rows:
                    w.writerow({k: row[k] for k in FIELDS})
                f.flush()
                np.savez_compressed(os.path.join(loop_dir, f"loops_L{L}_spp{rate}_rep{rep}.npz"),
                                    B_up=B_up, M_up=M_up, B_down=B_down, M_down=M_down,
                                    T_over_Tc=np.array(T_OVER_TC), T=np.array([x * TC for x in T_OVER_TC]))
                done += 1
                cost_done += cost
                el = time.time() - t_start
                eta_naive = (len(units) - done) * el / done
                eta_cost = (total_cost - cost_done) * el / cost_done
                areas = " ".join(f"{r['area']:.3f}" for r in rows)
                print(f"[{done}/{len(units)}] L={L} spp={rate} rep={rep} unit_wall={rows[0]['unit_wall_s']:.0f}s "
                      f"areas(T/Tc={T_OVER_TC})=[{areas}] elapsed={el:.0f}s "
                      f"eta_naive={eta_naive:.0f}s eta_cost={eta_cost:.0f}s", flush=True)
    print(f"Done. Experiment 21 results written to {csv_path} in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
