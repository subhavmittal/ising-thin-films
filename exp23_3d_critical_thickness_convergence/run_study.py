"""
exp23 production run: critical thickness and T_c(h) of porous 3D BD films,
lateral-size convergence.

Porous BD films (exp20 BD rule at continuous coverage theta = N/L^2, drawn
layer by layer so integer theta is identical to exp18's films; see
growth_rules_3d.deposit_bd_layered), NN Ising on the occupied sites,
Swendsen-Wang equilibrium (bond-list version of exp18's porous SW, validated
in validate.py V3-V5).

Unit of work = one frozen geometry (theta, L, replica); every temperature of
that (theta, L)'s grid is run on the same geometry (paired across T), each
from an independent random start (EQ_SWEEPS discarded, MEASURE_SWEEPS
measured). Per row: geometry stats of that exact film and the moments
<|m|>, <m^2>, <m^4>, <e>, <e^2>, chi, C.

Seeding: SeedSequence(MASTER_SEED).spawn(2) -> (geometry root, MC root);
unit k = (i_theta * len(L_VALUES) + i_L) * N_REP + rep takes child k of each
root (children are fixed by index, so the grid can be extended without
changing existing geometries). Exception, for direct validation against
exp18: at L = 32 and integer theta the geometry seed is exp18's own
(SeedSequence(20260817 + 1).spawn(160)[h_index * 20 + rep]), so those films
are exactly exp18's films.

Temperature grids T_GRIDS[(theta, L)]: per-(theta, L) windows centred on the
coarse-probe peak (probe_peaks.py, data/probe_*), see README "Grid design".

Usage:
    python3 run_study.py --quick     # smoke test, writes data/quick_*
    nohup python3 run_study.py > run_study.log 2>&1 &
    python3 run_study.py --resume    # skip units already in raw_results.csv
"""

import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from growth_rules_3d import deposit_bd_layered
from mc_point import measure
from percolation_check_3d import fragment_stats
from sw_cluster_3d_porous import build_bond_list

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

MASTER_SEED = 20261124
EXP18_MASTER_SEED = 20260817
EXP18_H_VALUES = [1, 2, 3, 4, 6, 8, 12, 16]
EXP18_NREP = 20
MAX_WORKERS = min(3, int(os.environ.get("EXP23_WORKERS", "3")))   # shared machine: never more than 3

THETAS = [1.0, 1.4, 1.6, 1.8, 2.0, 3.0, 4.0, 6.0]
L_VALUES = [32, 48, 64, 96]
N_REP = 20
EQ_SWEEPS = 200          # burn-in probe: plateau within 10-20 sweeps, tau_int <= 1.8 (L=96)
MEASURE_SWEEPS = 1000    # ~300+ independent samples per (replica, T); disorder variance dominates


def _grid(lo, hi, step):
    return [round(float(t), 4) for t in np.arange(lo, hi + 1e-9, step)]


def _window(center, half=0.24, step=0.02):
    return _grid(round(center - half, 2), round(center + half, 2), step)


def _peak_window(c, L):
    """Fine core around the probe peak c plus coarse wings (edge guard).
    L >= 64: core c +/- 0.08 step 0.01 (probe FWHM at L=96 is 0.06-0.15);
    L <= 48: core c +/- 0.12 step 0.02. Wings: 0.05 steps out to +/- 0.30
    (L >= 64) or +/- 0.35 (L <= 48)."""
    if L >= 64:
        core, wing = _grid(round(c - 0.08, 2), round(c + 0.08, 2), 0.01), 0.30
        w = [round(c + d, 2) for d in np.arange(0.10, wing + 1e-9, 0.05)]
    else:
        core, wing = _grid(round(c - 0.12, 2), round(c + 0.12, 2), 0.02), 0.35
        w = [round(c + d, 2) for d in np.arange(0.15, wing + 1e-9, 0.05)]
    w += [round(2 * c - x, 2) for x in w]
    return sorted(set(core + w))


# Coarse probe (probe_peaks.py, 5 replicas, 0.05 grid; probe_windows.py prints it):
#   theta = 1.0, 1.4, 1.6 : chi rises monotonically to T = 0.1 at every L
#       (Curie tail of the fragments); theta = 1.6 has a shoulder at
#       T ~ 0.35-0.6 (L = 64, 96)  -> wide grids, dense where the shoulder is.
#   theta = 1.8 : peak 0.60-0.68, low-T upturn below 0.2 -> wide dense grid.
#   theta >= 2 : peak centres below (L = 32 integer theta: exp18's 20-replica
#       T*, recomputed with the same guarded finder; else probe T*).
PEAK_CENTRES = {
    (2.0, 32): 0.79, (2.0, 48): 0.79, (2.0, 64): 0.78, (2.0, 96): 0.73,
    (3.0, 32): 1.01, (3.0, 48): 1.01, (3.0, 64): 0.96, (3.0, 96): 0.96,
    (4.0, 32): 1.10, (4.0, 48): 1.09, (4.0, 64): 1.09, (4.0, 96): 1.07,
    (6.0, 32): 1.17, (6.0, 48): 1.17, (6.0, 64): 1.15, (6.0, 96): 1.16,
}
_WIDE = _grid(0.06, 0.30, 0.03) + _grid(0.35, 1.50, 0.05)
_TH16 = _grid(0.06, 0.24, 0.03) + _grid(0.26, 0.80, 0.02) + _grid(0.85, 1.50, 0.05)
_TH18 = _grid(0.10, 0.30, 0.05) + _grid(0.32, 0.90, 0.02) + _grid(0.95, 1.30, 0.05)
T_GRIDS = {}
for _L in L_VALUES:
    T_GRIDS[(1.0, _L)] = _WIDE
    T_GRIDS[(1.4, _L)] = _WIDE
    T_GRIDS[(1.6, _L)] = _TH16
    T_GRIDS[(1.8, _L)] = _TH18
    for _th in (2.0, 3.0, 4.0, 6.0):
        T_GRIDS[(_th, _L)] = _peak_window(PEAK_CENTRES[(_th, _L)], _L)
# theta = 2: add low-T points so the noisy-boundary guard is tested honestly
for _L in L_VALUES:
    T_GRIDS[(2.0, _L)] = sorted(set(T_GRIDS[(2.0, _L)] + [0.1, 0.2, 0.3]))

COLUMNS = ["theta", "L", "replica", "T", "geom_source", "N", "mean_height", "max_height",
           "giant_fraction", "n_components", "S_prime", "sum_s2_over_N",
           "abs_m", "m2", "m4", "e", "e2", "chi", "C", "abs_m_h1", "abs_m_h2",
           "eq_sweeps", "measure_sweeps"]


def exp18_geom_seed(theta, rep):
    flat = np.random.SeedSequence(EXP18_MASTER_SEED + 1).spawn(len(EXP18_H_VALUES) * EXP18_NREP)
    return flat[EXP18_H_VALUES.index(int(theta)) * EXP18_NREP + rep]


def run_unit(theta, L, rep, geom_seed, mc_seed, T_list, geom_source, eq, meas):
    h, parts, ah = deposit_bd_layered(L, theta, np.random.default_rng(geom_seed))
    N = len(parts)
    bi, bj = build_bond_list(parts, ah, L)
    st = fragment_stats(N, bi, bj)
    rows = []
    for T, s in zip(T_list, mc_seed.spawn(len(T_list))):
        r = measure(bi, bj, N, float(T), eq, meas, np.random.default_rng(s))
        rows.append([theta, L, rep, T, geom_source, N, float(h.mean()), ah,
                     st["giant_fraction"], st["n_components"], st["S_prime"], st["sum_s2_over_N"],
                     r["abs_m"], r["m2"], r["m4"], r["e"], r["e2"], r["chi"], r["C"],
                     r["abs_m_h1"], r["abs_m_h2"], eq, meas])
    return rows


def build_units(thetas, L_values, n_rep, grids, master_seed, use_exp18_seeds=True):
    geom_root, mc_root = np.random.SeedSequence(master_seed).spawn(2)
    n = len(thetas) * len(L_values) * n_rep
    geom_kids, mc_kids = geom_root.spawn(n), mc_root.spawn(n)
    units = []
    for it, th in enumerate(thetas):
        for il, L in enumerate(L_values):
            if (th, L) not in grids:
                continue
            for rep in range(n_rep):
                k = (it * len(L_values) + il) * n_rep + rep
                gs, src = geom_kids[k], "exp23"
                if use_exp18_seeds and L == 32 and float(th).is_integer() and int(th) in EXP18_H_VALUES \
                        and rep < EXP18_NREP:
                    gs, src = exp18_geom_seed(th, rep), "exp18"
                units.append((th, L, rep, gs, mc_kids[k], grids[(th, L)], src))
    # most expensive first for load balance
    units.sort(key=lambda u: -u[0] * u[1] ** 2 * len(u[5]))
    return units


def run_campaign(units, eq, meas, out_csv, meta_path, metadata, resume=False, workers=MAX_WORKERS):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    done_keys = set()
    if resume and os.path.exists(out_csv):
        with open(out_csv) as f:
            for r in csv.DictReader(f):
                done_keys.add((float(r["theta"]), int(r["L"]), int(r["replica"])))
        # a unit counts as done only if all its T rows are present
        counts = {}
        with open(out_csv) as f:
            for r in csv.DictReader(f):
                k = (float(r["theta"]), int(r["L"]), int(r["replica"]))
                counts[k] = counts.get(k, 0) + 1
        ngrid = {(u[0], u[1]): len(u[5]) for u in units}
        done_keys = {k for k in done_keys if counts[k] == ngrid.get(k[:2], -1)}
    todo = [u for u in units if (u[0], u[1], u[2]) not in done_keys]
    cost = {id(u): u[0] * u[1] ** 2 * len(u[5]) for u in todo}
    total_cost = sum(cost.values())
    mode = "a" if (resume and os.path.exists(out_csv)) else "w"
    print(f"{len(todo)} units to run ({len(units) - len(todo)} already done), workers={workers}, "
          f"EQ={eq}, MEASURE={meas}", flush=True)
    t0 = time.time()
    done_cost = 0
    with open(out_csv, mode, newline="") as f:
        w = csv.writer(f)
        if mode == "w":
            w.writerow(COLUMNS)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(run_unit, th, L, rep, gs, ms, Tl, src, eq, meas): (th, L, rep, cost[id(u)])
                    for u in todo for (th, L, rep, gs, ms, Tl, src) in [u]}
            for i, fut in enumerate(as_completed(futs), 1):
                th, L, rep, c = futs[fut]
                rows = fut.result()
                w.writerows(rows)
                f.flush()
                done_cost += c
                el = time.time() - t0
                eta = el * (total_cost - done_cost) / max(done_cost, 1)
                gf = rows[0][8]
                print(f"[{i}/{len(todo)}] theta={th} L={L} rep={rep} gf={gf:.3f} "
                      f"elapsed={el / 3600:.2f}h eta_naive={eta / 3600:.2f}h", flush=True)
    return time.time() - t0


def main():
    quick = "--quick" in sys.argv
    resume = "--resume" in sys.argv
    if quick:
        thetas, Ls, n_rep, eq, meas = [1.0, 2.0], [32], 2, 30, 60
        grids = {(1.0, 32): _grid(0.2, 1.4, 0.3), (2.0, 32): _window(0.8, 0.12, 0.04)}
        prefix = "quick_"
    else:
        thetas, Ls, n_rep, eq, meas, grids, prefix = THETAS, L_VALUES, N_REP, EQ_SWEEPS, MEASURE_SWEEPS, T_GRIDS, ""
        if not grids:
            raise SystemExit("T_GRIDS is empty: run probe_peaks.py and fill in the grids first")
    units = build_units(thetas, Ls, n_rep, grids, MASTER_SEED)
    meta = dict(experiment="exp23_3d_critical_thickness_convergence", MASTER_SEED=MASTER_SEED,
                EXP18_MASTER_SEED=EXP18_MASTER_SEED, THETAS=thetas, L_VALUES=Ls, N_REP=n_rep,
                EQ_SWEEPS=eq, MEASURE_SWEEPS=meas, MAX_WORKERS=MAX_WORKERS,
                T_GRIDS={f"{th}_{L}": g for (th, L), g in grids.items()},
                growth_rule="BD (exp20 rule, layer-chunked RNG draws = exp18 at integer theta)",
                coupling="NN Ising, J=1, x/z periodic, y open, non-magnetic substrate",
                algorithm="Swendsen-Wang, bond list, independent random start per T",
                chi_definition="N(<m^2>-<|m|>^2)/T", C_definition="N(<e^2>-<e>^2)/T^2",
                geometry_seed_note="L=32 integer theta use exp18's geometry seeds (geom_source=exp18)")
    el = run_campaign(units, eq, meas, os.path.join(DATA_DIR, prefix + "raw_results.csv"),
                      os.path.join(DATA_DIR, prefix + "metadata.json"), meta, resume=resume)
    print(f"Done. {len(units)} units, {el:.0f}s ({el / 3600:.2f}h)")


if __name__ == "__main__":
    main()
