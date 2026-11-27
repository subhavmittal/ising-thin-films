"""
exp23 validation suite (V1-V5 in README.md). Must pass before production.
Writes data/validation.json. Usage: python3 validate.py [--quick]

V1  deposit_bd_layered == exp18 deposit_multilayer_3d (exact, same seed) at
    integer theta; non-integer film is the exact prefix of the next integer.
V2  Replaying exp18's geometry spawn reproduces exp18's per-replica
    mean_height and giant_fraction exactly (data/percolation_porous.csv).
V3  Bond-list graph == exp18 box graph: bond_energy == calc_energy for random
    spins, fragment_stats giant fraction == giant_component_fraction.
V4  Bond-list SW vs exact enumeration on a small frozen geometry.
V5  exp18 Monte Carlo reproduced: exp18 geometries + exp18 protocol
    (EQ=300, MEASURE=800) at exp18 grid temperatures, compared with exp18's
    raw per-replica results (independent MC streams).
"""

import csv
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

from deposition_3d_multilayer import deposit_multilayer_3d, assign_spins_3d
from growth_rules_3d import deposit_bd_layered
from mc_point import measure
from percolation_check_3d import fragment_stats, giant_component_fraction
from sw_cluster_3d_porous import (bond_energy, build_bond_list, calc_energy,
                                  sw_sweep, sw_sweep_bonds)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
EXP18_DATA = os.path.join(HERE, "..", "exp18_3d_fixed_thickness", "data")
EXP18_MASTER_SEED = 20260817
EXP18_H_VALUES = [1, 2, 3, 4, 6, 8, 12, 16]
EXP18_NREP = 20
VALIDATION_SEED = 20261125
QUICK = "--quick" in sys.argv
ss = iter(np.random.SeedSequence(VALIDATION_SEED).spawn(100000))
rng_new = lambda: np.random.default_rng(next(ss))  # noqa: E731


def exp18_geom_seed(h_nominal, rep):
    flat = np.random.SeedSequence(EXP18_MASTER_SEED + 1).spawn(len(EXP18_H_VALUES) * EXP18_NREP)
    return flat[EXP18_H_VALUES.index(h_nominal) * EXP18_NREP + rep]


def occ_of(particles, ah, L):
    o = np.zeros((ah, L, L), bool)
    o[particles[:, 0], particles[:, 1], particles[:, 2]] = True
    return o


def v1():
    ok = True
    cases = [(32, 1), (32, 2), (32, 3), (32, 4), (32, 6), (48, 2), (64, 3)]
    for L, k in cases:
        seed = 1000 + 7 * L + k
        h_a, p_a, ah_a = deposit_bd_layered(L, float(k), np.random.default_rng(seed))
        h_b, p_b, ah_b = deposit_multilayer_3d(L, k, np.random.default_rng(seed))
        same = np.array_equal(h_a, h_b) and np.array_equal(p_a, p_b) and ah_a == ah_b
        ok &= bool(same)
    # prefix property
    h1, p1, _ = deposit_bd_layered(48, 1.4, np.random.default_rng(5))
    h2, p2, _ = deposit_bd_layered(48, 2.0, np.random.default_rng(5))
    prefix = bool(np.array_equal(p1, p2[: len(p1)]) and len(p1) == round(1.4 * 48 * 48))
    ok &= prefix
    print(f"V1 identical to exp18 at integer theta ({len(cases)} cases) and prefix property: "
          f"{'PASS' if ok else 'FAIL'}")
    return dict(cases=cases, prefix=prefix, passed=bool(ok))


def v2():
    ref = {}
    with open(os.path.join(EXP18_DATA, "percolation_porous.csv")) as f:
        for r in csv.DictReader(f):
            ref[(int(r["h_nominal"]), int(r["replica"]))] = (float(r["mean_height"]), float(r["giant_fraction"]))
    maxdiff_mh = maxdiff_gf = 0.0
    summary = {}
    for k in (1, 2, 3, 4, 6):
        mh, gf = [], []
        for rep in range(EXP18_NREP):
            h, parts, ah = deposit_bd_layered(32, float(k), np.random.default_rng(exp18_geom_seed(k, rep)))
            bi, bj = build_bond_list(parts, ah, 32)
            st = fragment_stats(len(parts), bi, bj)
            r_mh, r_gf = ref[(k, rep)]
            maxdiff_mh = max(maxdiff_mh, abs(h.mean() - r_mh))
            maxdiff_gf = max(maxdiff_gf, abs(st["giant_fraction"] - r_gf))
            mh.append(h.mean()); gf.append(st["giant_fraction"])
        summary[k] = dict(mean_height=float(np.mean(mh)), giant_fraction=float(np.mean(gf)))
        print(f"   theta={k}: mean_height {np.mean(mh):.3f}, giant fraction {np.mean(gf):.4f}")
    ok = maxdiff_mh < 1e-12 and maxdiff_gf < 1e-12
    print(f"V2 exp18 geometries replayed: max |d mean_height| = {maxdiff_mh:.1e}, "
          f"max |d giant_fraction| = {maxdiff_gf:.1e} -> {'PASS' if ok else 'FAIL'}")
    return dict(per_theta=summary, maxdiff_mean_height=maxdiff_mh,
                maxdiff_giant_fraction=maxdiff_gf, passed=bool(ok))


def v3():
    ok = True
    n = 0
    for L in (8, 32, 48):
        for th in (0.6, 1.0, 1.6, 2.0, 4.0):
            rng = rng_new()
            h, parts, ah = deposit_bd_layered(L, th, rng)
            bi, bj = build_bond_list(parts, ah, L)
            s_box = assign_spins_3d(parts, ah, L, rng)
            spins = s_box[parts[:, 0], parts[:, 1], parts[:, 2]]
            e_ok = bond_energy(spins, bi, bj) == calc_energy(s_box)
            gf_box, ncomp_box, _ = giant_component_fraction(parts, ah, L)
            st = fragment_stats(len(parts), bi, bj)
            g_ok = st["giant_fraction"] == gf_box and st["n_components"] == ncomp_box
            ok &= bool(e_ok and g_ok)
            n += 1
    print(f"V3 bond list == exp18 box graph ({n} films; energy + components): {'PASS' if ok else 'FAIL'}")
    return dict(n_films=n, passed=bool(ok))


def exact_enum(bi, bj, N, T_list):
    """Exact <|m|>, <m^2>, <m^4>, <e>, chi, C by enumerating all 2^N states."""
    states = np.arange(2 ** N, dtype=np.int64)
    spins = 1 - 2 * ((states[:, None] >> np.arange(N)) & 1).astype(np.int8)   # (2^N, N)
    M = spins.sum(axis=1).astype(np.float64)
    E = -(spins[:, bi].astype(np.int64) * spins[:, bj]).sum(axis=1).astype(np.float64)
    out = {}
    for T in T_list:
        w = np.exp(-(E - E.min()) / T)
        Z = w.sum()
        avg = lambda x: float((w * x).sum() / Z)  # noqa: E731
        m, e = M / N, E / N
        am, m2, m4, e1, e2 = avg(np.abs(m)), avg(m ** 2), avg(m ** 4), avg(e), avg(e ** 2)
        out[T] = dict(abs_m=am, m2=m2, m4=m4, e=e1,
                      chi=N * (m2 - am ** 2) / T, C=N * (e2 - e1 ** 2) / T ** 2)
    return out


def v4():
    # small frozen geometry with a non-trivial cluster structure
    L, th = 4, 1.125           # N = 18
    rng = np.random.default_rng(42)
    h, parts, ah = deposit_bd_layered(L, th, rng)
    bi, bj = build_bond_list(parts, ah, L)
    N = len(parts)
    st = fragment_stats(N, bi, bj)
    T_list = [0.5, 1.0, 1.5, 3.0]
    ex = exact_enum(bi, bj, N, T_list)
    n_runs, meas = (8, 4000) if QUICK else (20, 10000)
    res, ok = {}, True
    print(f"   geometry: L={L}, theta={th}, N={N}, bonds={bi.size}, components={st['n_components']}, "
          f"giant fraction={st['giant_fraction']:.3f}")
    for T in T_list:
        runs = [measure(bi, bj, N, T, 200, meas, rng_new()) for _ in range(n_runs)]
        row = {}
        for key in ("abs_m", "m2", "m4", "e", "chi", "C"):
            v = np.array([r[key] for r in runs])
            mean, sem = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
            z = (mean - ex[T][key]) / sem if sem > 0 else 0.0
            row[key] = dict(sw=float(mean), sem=float(sem), exact=ex[T][key], z=float(z))
            ok &= abs(z) < 4
        res[T] = row
        print(f"   T={T}: " + ", ".join(f"{k} {row[k]['sw']:.4f}/{row[k]['exact']:.4f} (z={row[k]['z']:+.1f})"
                                       for k in ("abs_m", "chi", "e", "C")))
    # the original exp18 box sw_sweep on the same geometry, as a cross-check
    T = 1.0
    vals = []
    for _ in range(n_runs):
        r2 = rng_new()
        s = assign_spins_3d(parts, ah, L, r2)
        for _ in range(200):
            s = sw_sweep(s, T, r2)
        am = []
        for _ in range(meas):
            s = sw_sweep(s, T, r2)
            am.append(abs(s.sum()) / N)
        vals.append(np.mean(am))
    vals = np.array(vals)
    z_box = (vals.mean() - ex[T]["abs_m"]) / (vals.std(ddof=1) / np.sqrt(len(vals)))
    print(f"   exp18 box sw_sweep, T=1.0: <|m|> {vals.mean():.4f} vs exact {ex[T]['abs_m']:.4f} (z={z_box:+.1f})")
    ok &= abs(z_box) < 4
    max_z = max(abs(res[T][k]["z"]) for T in T_list for k in res[T])
    print(f"V4 exact enumeration (max |z| = {max_z:.2f} over {len(T_list)} T x 6 observables): "
          f"{'PASS' if ok else 'FAIL'}")
    return dict(L=L, theta=th, N=N, results={str(k): v for k, v in res.items()},
                box_abs_m_z=float(z_box), max_abs_z=float(max_z), passed=bool(ok))


def v5():
    """exp18 per-(h,T) means of chi and <|m|> vs independent exp18-protocol runs."""
    ref = defaultdict(lambda: defaultdict(list))
    with open(os.path.join(EXP18_DATA, "raw_results_porous.csv")) as f:
        for r in csv.DictReader(f):
            key = (int(r["h_nominal"]), round(float(r["T"]), 4))
            ref[key]["chi"].append(float(r["susceptibility"]))
            ref[key]["abs_m"].append(float(r["avg_M"]))
    exp18_T = np.linspace(0.1, 2.2, 41)
    # temperatures: near each exp18 peak, plus one low-T point
    picks = {1: [exp18_T[2], exp18_T[10]], 2: [exp18_T[10], exp18_T[13]],
             4: [exp18_T[17], exp18_T[19]], 6: [exp18_T[21]]}
    nrep = 6 if QUICK else EXP18_NREP
    eq, meas = (100, 300) if QUICK else (300, 800)
    out, zs = {}, []
    for k, Ts in picks.items():
        geoms = []
        for rep in range(nrep):
            h, parts, ah = deposit_bd_layered(32, float(k), np.random.default_rng(exp18_geom_seed(k, rep)))
            geoms.append((len(parts),) + build_bond_list(parts, ah, 32))
        for T in Ts:
            new = [measure(bi, bj, N, float(T), eq, meas, rng_new()) for (N, bi, bj) in geoms]
            row = {}
            for key in ("chi", "abs_m"):
                a = np.array([r[key] for r in new])
                b = np.array(ref[(k, round(float(T), 4))][key])
                z = (a.mean() - b.mean()) / np.hypot(a.std(ddof=1) / np.sqrt(len(a)),
                                                     b.std(ddof=1) / np.sqrt(len(b)))
                row[key] = dict(exp23=float(a.mean()), exp18=float(b.mean()), z=float(z))
                zs.append(z)
            out[f"theta={k},T={T:.4f}"] = row
            print(f"   theta={k} T={T:.4f}: chi {row['chi']['exp23']:.2f} vs exp18 {row['chi']['exp18']:.2f} "
                  f"(z={row['chi']['z']:+.2f}); <|m|> {row['abs_m']['exp23']:.4f} vs {row['abs_m']['exp18']:.4f} "
                  f"(z={row['abs_m']['z']:+.2f})")
    zs = np.array(zs)
    ok = bool(np.all(np.abs(zs) < 3.5))
    print(f"V5 exp18 MC reproduced on identical geometries (max |z| = {np.abs(zs).max():.2f}, "
          f"rms z = {np.sqrt(np.mean(zs ** 2)):.2f}, n = {len(zs)}): {'PASS' if ok else 'FAIL'}")
    return dict(points=out, max_abs_z=float(np.abs(zs).max()),
                rms_z=float(np.sqrt(np.mean(zs ** 2))), passed=ok)


def main():
    t0 = time.time()
    results = dict(quick=QUICK, validation_seed=VALIDATION_SEED)
    for name, fn in (("V1", v1), ("V2", v2), ("V3", v3), ("V4", v4), ("V5", v5)):
        results[name] = fn()
    results["all_passed"] = all(results[k]["passed"] for k in ("V1", "V2", "V3", "V4", "V5"))
    os.makedirs(DATA_DIR, exist_ok=True)
    fn = "quick_validation.json" if QUICK else "validation.json"
    with open(os.path.join(DATA_DIR, fn), "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"Done. all_passed={results['all_passed']} ({time.time() - t0:.0f}s) -> data/{fn}")


if __name__ == "__main__":
    main()
