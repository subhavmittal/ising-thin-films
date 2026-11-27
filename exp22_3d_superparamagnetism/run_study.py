"""
exp22 production run: superparamagnetism of fragmented 3D BD films.
Simulation only; writes data/ (analysis is analyze_and_plot.py).

    python3 run_study.py             # production (2 worker processes)
    python3 run_study.py --quick     # smoke test, writes data/quick_*
    python3 run_study.py --resume    # skip units listed in data/done_units.txt

Per (L, theta, replica) the geometry is one BD film (growth_rules_3d, frozen
copy from exp20). Three kinds of work unit use that SAME geometry (paired):

  geom   cluster sizes of the exchange graph + equilibrium m(B) by field-SW on a
         (T, B/T) grid, compared with (1/N) sum_c s_c tanh(s_c B / T)
  loop   hysteresis loops (local Metropolis, exp8 protocol) at all loop_Ts for
         one ramp rate (sweeps_per_step)
  zfc    ZFC / FC curves (local Metropolis) for one rate (sweeps per T step),
         n_hist independent thermal histories

Seeding: every random stream is SeedSequence(MASTER_SEED, spawn_key=key) with a
value-based key (L, round(100 theta), replica, task[, rate]); this is the same
tree SeedSequence(MASTER_SEED).spawn(...) builds, but keyed by parameter value,
so extending any grid (rates, replicas, T) reuses identical geometries.
task: 0 = geometry, 1 = loops, 2 = zfc/fc, 3 = equilibrium SW.
"""

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from growth_rules_3d import deposit
from spm_engine_3d import (build_lattice, cluster_sizes_from_edges, loop_observables, run_loops,
                           run_zfc_fc, sw_field_measure, tanh_prediction)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
MASTER_SEED = 20261124
N_WORKERS = 2

FULL = dict(
    Ls=[64, 32], thetas=[1.0, 1.3, 2.0, 3.0], nrep=15,
    loop_Ts=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5],
    loop_rates=[4, 16, 64, 256], B_max=2.5, dB=0.05,
    slow_rates=[1024], slow_Ls=[64], slow_nrep=6,      # extra slow rate on replicas 0..5 only
    zfc_Ls=[64], zfc_T_grid=[round(0.1 + 0.05 * k, 3) for k in range(35)],   # 0.10 .. 1.80
    zfc_rates=[100, 1000], B_small=0.02, n_hist=8,
    eq_Ts=[0.1, 0.2, 0.3, 0.5, 0.8], eq_BT=[1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
    eq_neq=100, eq_nmeas=400,
)
QUICK = dict(
    Ls=[16], thetas=[1.0, 2.0], nrep=2,
    loop_Ts=[0.2, 0.8, 1.4], loop_rates=[2, 8], B_max=3.0, dB=0.25,
    slow_rates=[32], slow_Ls=[16], slow_nrep=1,
    zfc_Ls=[16], zfc_T_grid=[0.1, 0.4, 0.7, 1.0, 1.3, 1.6], zfc_rates=[10], B_small=0.02, n_hist=2,
    eq_Ts=[0.1, 0.5], eq_BT=[0.01, 0.1, 1.0], eq_neq=20, eq_nmeas=50,
)


def seed(L, theta, rep, task, rate=None):
    key = (int(L), int(round(100 * theta)), int(rep), int(task)) + (() if rate is None else (int(rate),))
    return np.random.SeedSequence(MASTER_SEED, spawn_key=key)


def replica_seeds(cfg):
    for L in cfg["Ls"]:
        for th in cfg["thetas"]:
            for rep in range(cfg["nrep"]):
                yield L, th, rep, dict(geom=seed(L, th, rep, 0))


def make_lattice(L, theta, rep):
    occ, h, _ = deposit(L, theta, "BD", None, np.random.default_rng(seed(L, theta, rep, 0)))
    return occ, h, build_lattice(occ)


def unit_geom(cfg, L, theta, rep):
    occ, h, lat = make_lattice(L, theta, rep)
    N = lat["N"]
    sizes = np.sort(cluster_sizes_from_edges(N, lat["edges"]))[::-1]
    s2 = sizes.astype(np.float64) ** 2
    geo = dict(L=L, theta=theta, replica=rep, N=N, n_clusters=len(sizes), s_max=int(sizes[0]),
               P=sizes[0] / N, S2_over_N=s2.sum() / N, S_prime=(s2.sum() - s2[0]) / N,
               singleton_frac=float(np.sum(sizes == 1)) / N, mean_height=float(h.mean()),
               max_height=int(h.max()), n_bonds=int(len(lat["edges"])))
    Ts = np.repeat(cfg["eq_Ts"], len(cfg["eq_BT"])).astype(float)
    Bs = (np.tile(cfg["eq_BT"], len(cfg["eq_Ts"])) * Ts).astype(float)
    rng = np.random.default_rng(seed(L, theta, rep, 3))
    S0 = np.ones((len(Ts), N), dtype=np.int8)               # ordered start (B > 0)
    m, sd, sem, _ = sw_field_measure(lat, Ts, Bs, cfg["eq_neq"], cfg["eq_nmeas"], rng, S0=S0)
    eq = []
    for i in range(len(Ts)):
        pred = float(tanh_prediction(sizes, Bs[i], Ts[i])[0])
        eq.append([L, theta, rep, Ts[i], Bs[i], Bs[i] / Ts[i], m[i], sd[i], sem[i], pred])
    return dict(kind="geom", geo=geo, sizes=sizes, eq=eq)


def unit_loop(cfg, L, theta, rep, rate):
    occ, h, lat = make_lattice(L, theta, rep)
    Ts = np.array(cfg["loop_Ts"], dtype=float)
    rng = np.random.default_rng(seed(L, theta, rep, 1, rate))
    up, Mu, down, Md = run_loops(lat, Ts, cfg["B_max"], cfg["dB"], rate, rng)
    o = loop_observables(up, Mu, down, Md)
    rows = [[L, theta, rep, rate, Ts[i]] + [float(o[k][i]) for k in LOOP_FIELDS] for i in range(len(Ts))]
    return dict(kind="loop", rows=rows, curves=dict(Ts=Ts, B_up=up, M_up=Mu, B_down=down, M_down=Md))


def unit_zfc(cfg, L, theta, rep, rate):
    occ, h, lat = make_lattice(L, theta, rep)
    rng = np.random.default_rng(seed(L, theta, rep, 2, rate))
    Tg = np.array(cfg["zfc_T_grid"], dtype=float)
    o = run_zfc_fc(lat, Tg, cfg["B_small"], rate, cfg["n_hist"], rng)
    rows = []
    for hst in range(cfg["n_hist"]):
        for k, T in enumerate(Tg):
            rows.append([L, theta, rep, rate, hst, T, o["zfc"][hst, k], o["zfc_avg"][hst, k],
                         o["fc"][hst, k], o["fc_avg"][hst, k], o["m_zfc_quench"][hst]])
    return dict(kind="zfc", rows=rows)


LOOP_FIELDS = ["area", "Hc", "Bc_up", "Bc_down", "Mr", "M_sat_up", "M_sat_down"]
GEO_FIELDS = ["L", "theta", "replica", "N", "n_clusters", "s_max", "P", "S2_over_N", "S_prime",
              "singleton_frac", "mean_height", "max_height", "n_bonds"]
HEADERS = {
    "geometry": GEO_FIELDS,
    "loops": ["L", "theta", "replica", "rate", "T"] + LOOP_FIELDS,
    "zfc_fc": ["L", "theta", "replica", "rate", "hist", "T", "m_zfc", "m_zfc_avg", "m_fc", "m_fc_avg",
               "m_zfc_after_quench"],
    "eq_mB": ["L", "theta", "replica", "T", "B", "B_over_T", "m_sw", "m_sd", "m_sem", "m_tanh"],
}


def run_unit(cfg, u):
    t0 = time.time()
    kind, L, theta, rep, rate = u
    if kind == "geom":
        out = unit_geom(cfg, L, theta, rep)
    elif kind == "loop":
        out = unit_loop(cfg, L, theta, rep, rate)
    else:
        out = unit_zfc(cfg, L, theta, rep, rate)
    out["unit"] = u
    out["wall"] = time.time() - t0
    return out


def unit_cost(cfg, u):
    """Relative cost (site-sweeps) for ordering and the cost-weighted ETA."""
    kind, L, theta, rep, rate = u
    N = theta * L * L
    if kind == "loop":
        n_steps = 2 * (int(round(2 * cfg["B_max"] / cfg["dB"])) + 1)
        return N * len(cfg["loop_Ts"]) * n_steps * rate
    if kind == "zfc":
        return N * cfg["n_hist"] * 2 * (len(cfg["zfc_T_grid"]) + 1) * rate
    return 3.0 * N * len(cfg["eq_Ts"]) * len(cfg["eq_BT"]) * (cfg["eq_neq"] + cfg["eq_nmeas"])


def unit_key(u):
    return "|".join(str(x) for x in u)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = QUICK if args.quick else FULL
    prefix = "quick_" if args.quick else ""
    os.makedirs(DATA_DIR, exist_ok=True)
    curve_dir = os.path.join(DATA_DIR, f"{prefix}curves")
    size_dir = os.path.join(DATA_DIR, f"{prefix}cluster_sizes")
    os.makedirs(curve_dir, exist_ok=True)
    os.makedirs(size_dir, exist_ok=True)

    units = []
    for L in cfg["Ls"]:
        for th in cfg["thetas"]:
            for rep in range(cfg["nrep"]):
                units.append(("geom", L, th, rep, 0))
                units += [("loop", L, th, rep, r) for r in cfg["loop_rates"]]
                if L in cfg["slow_Ls"] and rep < cfg["slow_nrep"]:
                    units += [("loop", L, th, rep, r) for r in cfg["slow_rates"]]
                if L in cfg["zfc_Ls"]:
                    units += [("zfc", L, th, rep, r) for r in cfg["zfc_rates"]]
    done_path = os.path.join(DATA_DIR, f"{prefix}done_units.txt")
    done = set()
    if args.resume and os.path.exists(done_path):
        done = set(open(done_path).read().split())
    todo = [u for u in units if unit_key(u) not in done]
    # cheap geometry/equilibrium units first (the tanh check is available early), then longest first (LPT)
    todo.sort(key=lambda u: (u[0] != "geom", -unit_cost(cfg, u)))

    json.dump(dict(MASTER_SEED=MASTER_SEED, cfg=cfg, n_workers=N_WORKERS, growth_rule="BD (exp20 growth_rules_3d)",
                   seeding="SeedSequence(MASTER_SEED, spawn_key=(L, round(100*theta), replica, task[, rate])); "
                           "task 0 geometry, 1 loops, 2 zfc/fc, 3 equilibrium SW",
                   bond_graph="NN, lateral periodic, height open, substrate non-magnetic, J=1",
                   loop_protocol="start s=-1 at B=-B_max; ramp -B_max->+B_max->-B_max in steps dB; "
                                 "`rate` Metropolis sweeps per step, state carried over; m = end-of-step snapshot",
                   zfc_protocol="ZFC: random state, quench to T_grid[0] at B=0 for `rate` sweeps, B_small on, "
                                "warm through T_grid with `rate` sweeps per T; FC: random state, cool through "
                                "T_grid reversed in B_small. m_*_avg = mean over the sweeps of the step",
                   eq_protocol="field-SW (spm_engine_3d.sw_field_sweep), ordered start, eq_neq + eq_nmeas sweeps; "
                               "m_sem by 10 batch means",
                   units=len(units)),
              open(os.path.join(DATA_DIR, f"{prefix}metadata.json"), "w"), indent=2)

    files, writers = {}, {}
    for name, hdr in HEADERS.items():
        path = os.path.join(DATA_DIR, f"{prefix}{name}.csv")
        mode = "a" if (args.resume and os.path.exists(path)) else "w"
        files[name] = open(path, mode, newline="")
        writers[name] = csv.writer(files[name])
        if mode == "w":
            writers[name].writerow(hdr)
    done_f = open(done_path, "a" if args.resume else "w")

    total_cost = sum(unit_cost(cfg, u) for u in todo)
    done_cost = 0.0
    t0 = time.time()
    print(f"exp22: {len(todo)} units to run ({len(units)} total), {N_WORKERS} workers", flush=True)
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        futs = {pool.submit(run_unit, cfg, u): u for u in todo}
        for n_done, fut in enumerate(as_completed(futs), 1):
            out = fut.result()
            u = out["unit"]
            kind, L, th, rep, rate = u
            tag = f"L{L}_th{th:.2f}_r{rep:02d}"
            if kind == "geom":
                writers["geometry"].writerow([out["geo"][k] for k in GEO_FIELDS])
                writers["eq_mB"].writerows(out["eq"])
                np.savez_compressed(os.path.join(size_dir, f"sizes_{tag}.npz"), sizes=out["sizes"])
            elif kind == "loop":
                writers["loops"].writerows(out["rows"])
                np.savez_compressed(os.path.join(curve_dir, f"loop_{tag}_rate{rate}.npz"), **out["curves"])
            else:
                writers["zfc_fc"].writerows(out["rows"])
            for f in files.values():
                f.flush()
            done_f.write(unit_key(u) + "\n")
            done_f.flush()
            done_cost += unit_cost(cfg, u)
            el = time.time() - t0
            eta = el / done_cost * (total_cost - done_cost) if done_cost else float("nan")
            print(f"[{n_done}/{len(todo)}] {kind} L={L} theta={th} rep={rep} rate={rate} "
                  f"wall={out['wall']:.0f}s elapsed={el:.0f}s eta_naive={el / n_done * (len(todo) - n_done):.0f}s "
                  f"eta_cost={eta:.0f}s", flush=True)
    for f in files.values():
        f.close()
    done_f.close()
    print(f"Done. exp22 {'quick ' if args.quick else ''}run finished in {time.time() - t0:.0f}s; data in {DATA_DIR}",
          flush=True)


if __name__ == "__main__":
    main()
