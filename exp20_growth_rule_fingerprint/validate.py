"""
exp20 validation suite (V1-V6 in README.md). Must pass before production.
Writes data/validation.json.
"""

import json
import os
import time

import numpy as np

from cluster_stats import cluster_sizes, film_stats
from deposition_3d_multilayer import deposit_multilayer_3d
from growth_rules_3d import deposit

HERE = os.path.dirname(os.path.abspath(__file__))
MASTER_SEED = 20261011
ss = iter(np.random.SeedSequence(MASTER_SEED).spawn(100000))
rng_new = lambda: np.random.default_rng(next(ss))  # noqa: E731
results = {}


def crossing(ps, curves):
    """Mean p where successive-L curves of P*L^(beta/nu) cross (linear interp)."""
    xs = []
    for a, b in zip(curves[:-1], curves[1:]):
        d = np.array(b) - np.array(a)
        for i in range(len(ps) - 1):
            if d[i] == 0 or np.sign(d[i]) != np.sign(d[i + 1]):
                xs.append(ps[i] - d[i] * (ps[i + 1] - ps[i]) / (d[i + 1] - d[i]))
                break
    return float(np.mean(xs)), xs


def v1():
    """Random site percolation thresholds from P*L^(beta/nu) crossings."""
    out = {}
    for name, shape_of, Ls, ps, bnu, pc, reps in [
        ("3D cube", lambda L: (L, L, L), [16, 32, 48], np.linspace(0.29, 0.34, 11), 0.477, 0.3116, 30),
        ("2D monolayer", lambda L: (1, L, L), [32, 64, 128], np.linspace(0.57, 0.62, 11), 5 / 48, 0.5927, 60),
    ]:
        curves = []
        for L in Ls:
            row = []
            for p in ps:
                Pv = []
                for _ in range(reps):
                    occ = rng_new().random(shape_of(L)) < p
                    s = cluster_sizes(occ)
                    Pv.append(s.max() / occ.size)       # fraction of ALL sites (standard P_inf)
                row.append(np.mean(Pv) * L ** bnu)
            curves.append(row)
        est, xs = crossing(list(ps), curves)
        ok = abs(est - pc) < 0.01
        out[name] = dict(estimate=est, pairwise=xs, exact=pc, passed=bool(ok))
        print(f"V1 {name}: crossing p = {est:.4f} (pairwise {[round(x, 4) for x in xs]}), exact {pc} -> {'PASS' if ok else 'FAIL'}")
    return out


def v2():
    """BD reproduces exp18 (L=32). Also an exact identity check at theta=1."""
    occ_a, h_a, _ = deposit(32, 1.0, "BD", None, np.random.default_rng(123))
    h_b, parts, ah = deposit_multilayer_3d(32, 1, np.random.default_rng(123))
    occ_b = np.zeros((ah, 32, 32), bool); occ_b[parts[:, 0], parts[:, 1], parts[:, 2]] = True
    identical = bool(np.array_equal(h_a, h_b) and np.array_equal(occ_a, occ_b))
    print(f"V2a identical film to exp18 deposit_multilayer_3d at theta=1, same seed: {'PASS' if identical else 'FAIL'}")
    ref = {1: (0.174, 1.35), 2: (0.926, 3.51), 3: (0.969, 6.15)}   # exp18 README (20 replicas)
    out = dict(identical_to_exp18=identical, layers={})
    ok_all = identical
    for k, (gf_ref, mh_ref) in ref.items():
        P, MH = [], []
        for _ in range(50):
            occ, h, _ = deposit(32, float(k), "BD", None, rng_new())
            st, _ = film_stats(occ, h, 32)
            P.append(st["P"]); MH.append(st["mean_height"])
        P, MH = np.array(P), np.array(MH)
        semP = P.std(ddof=1) / np.sqrt(len(P))
        # exp18's reference itself has ~20-replica noise: compare with combined error
        okP = abs(P.mean() - gf_ref) < 3 * np.hypot(semP, P.std(ddof=1) / np.sqrt(20))
        okH = abs(MH.mean() - mh_ref) < 0.05 * mh_ref
        ok_all &= okP and okH
        out["layers"][k] = dict(P=float(P.mean()), P_sem=float(semP), P_ref=gf_ref,
                                mean_height=float(MH.mean()), mean_height_ref=mh_ref, passed=bool(okP and okH))
        print(f"V2b {k} layer(s): P = {P.mean():.3f}+/-{semP:.3f} (exp18 {gf_ref}), "
              f"mean height {MH.mean():.2f} (exp18 {mh_ref}) -> {'PASS' if okP and okH else 'FAIL'}")
    out["passed"] = bool(ok_all)
    return out


def v3_v4_v5():
    out = {}
    L, theta = 32, 2.3
    base = deposit(L, theta, "BD", None, np.random.default_rng(7))[0]
    same_stick = np.array_equal(base, deposit(L, theta, "BDSTICK", 1.0, np.random.default_rng(7))[0])
    same_mix = np.array_equal(base, deposit(L, theta, "MIX", 1.0, np.random.default_rng(7))[0])
    occ_rd, h_rd, _ = deposit(L, theta, "MIX", 0.0, np.random.default_rng(7))
    rd_porosity = film_stats(occ_rd, h_rd, L)[0]["porosity"]
    ok3 = same_stick and same_mix and abs(rd_porosity) < 1e-12
    print(f"V3 BDSTICK p=1 == BD: {same_stick}; MIX q=1 == BD: {same_mix}; RD porosity = {rd_porosity:.2e} -> {'PASS' if ok3 else 'FAIL'}")
    out["V3"] = dict(stick1_equals_BD=bool(same_stick), mix1_equals_BD=bool(same_mix),
                     rd_porosity=float(rd_porosity), passed=bool(ok3))

    ok4 = True
    for rule, par in [("BD", None), ("BDSTICK", 0.5), ("BDSTICK", 0.2), ("MIX", 0.5), ("MIX", 0.0)]:
        for _ in range(5):
            occ, h, n = deposit(L, theta, rule, par, rng_new())
            count_ok = int(occ.sum()) == n
            lat = (np.roll(occ, 1, 1) | np.roll(occ, -1, 1) | np.roll(occ, 1, 2) | np.roll(occ, -1, 2))
            below = np.zeros_like(occ); below[1:] = occ[:-1]; below[0] = True   # substrate supports y=0
            supported = np.all(~occ | below | lat)
            ok4 &= count_ok and bool(supported)
    print(f"V4 occupancy count and support rule for all rules: {'PASS' if ok4 else 'FAIL'}")
    out["V4"] = dict(passed=bool(ok4))

    por = {}
    for label, rule, par in [("BD", "BD", None), ("BDSTICK 0.5", "BDSTICK", 0.5),
                             ("BDSTICK 0.2", "BDSTICK", 0.2), ("RD", "MIX", 0.0)]:
        vals = [film_stats(*deposit(64, 2.0, rule, par, rng_new())[:2], 64)[0]["porosity"] for _ in range(5)]
        por[label] = float(np.mean(vals))
    seq = [por["BD"], por["BDSTICK 0.5"], por["BDSTICK 0.2"], por["RD"]]
    ok5 = all(a > b for a, b in zip(seq[:-1], seq[1:]))
    print(f"V5 porosity at theta=2, L=64: " + ", ".join(f"{k} {v:.3f}" for k, v in por.items()) + f" -> {'PASS' if ok5 else 'FAIL'}")
    out["V5"] = dict(porosity=por, passed=bool(ok5))
    return out


def v6():
    out = {}
    for label, rule, par, theta in [("BD", "BD", None, 3.0), ("BDSTICK 0.5", "BDSTICK", 0.5, 3.0),
                                    ("BDSTICK 0.2", "BDSTICK", 0.2, 3.0), ("MIX 0.5", "MIX", 0.5, 3.0),
                                    ("RAND 4", "RAND", 4, 3.0)]:
        t = time.time()
        occ, h, _ = deposit(128, theta, rule, par, rng_new())
        t_dep = time.time() - t
        t = time.time(); film_stats(occ, h, 128); t_cl = time.time() - t
        out[label] = dict(deposit_s=t_dep, cluster_s=t_cl)
        print(f"V6 L=128 theta=3 {label}: deposit {t_dep:.2f}s, clusters {t_cl:.2f}s")
    return out


if __name__ == "__main__":
    t0 = time.time()
    results["V1"] = v1()
    results["V2"] = v2()
    results.update(v3_v4_v5())
    results["V6"] = v6()
    passed = all(r["passed"] for k, r in results.items() if k in ("V2", "V3", "V4", "V5")) and \
        all(v["passed"] for v in results["V1"].values())
    results["all_passed"] = bool(passed)
    with open(os.path.join(HERE, "data", "validation.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nALL VALIDATION {'PASSED' if passed else 'FAILED'}  ({time.time() - t0:.0f}s)")
