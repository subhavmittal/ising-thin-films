"""
exp22 validation (run before production; writes data/validation.json).

V1  Checkerboard classes have no intra-class bonds on the actual porous graphs
    (every production geometry), so class-parallel Metropolis = sequential.
V2  build_lattice's edge set gives the same clusters as exp20's cluster_stats
    (frozen copy) on every production geometry.
V3  Deposition reproduces exp20's giant fraction P and mean height at the
    production coverages (L = 32, 64), mean +/- SEM over the production replicas.
V4  Exact enumeration on one small frozen geometry (L = 6, theta = 0.5, N = 18,
    several disconnected pieces), following exp4's exact_enumeration_check.py:
    (a) the frozen-superspin formula m = (1/N) sum_c s_c tanh(s_c B/T) becomes
        exact as T -> 0 (max deviation over a B grid, per T);
    (b) field-SW equilibrium m agrees with the exact m at low and high T;
    (c) Metropolis equilibrium m agrees with the exact m at T >= 1.
V5  On a larger frozen geometry (L = 16, theta = 2.0, percolated, T > T_c)
    field-SW and Metropolis give the same m(B, T); at B = 0 field-SW gives the
    same <m^2> as the exp18 sw_sweep (frozen copy).
"""

import json
import os
import sys
import time

import numpy as np

from cluster_stats import cluster_sizes
from growth_rules_3d import deposit
from spm_engine_3d import (build_lattice, cluster_sizes_from_edges,
                           magnetisation, metropolis_sweep, new_state, sw_field_measure,
                           tanh_prediction)
import sw_cluster_3d_porous as exp18sw
import run_study as rs

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "validation.json")

# exp20 Step 1 reference (data/raw_results.csv, rule BD, 100 replicas): P mean, SEM, mean height
EXP20_REF = {
    (32, 1.0): (0.18495, 0.00894, 1.3540), (32, 1.3): (0.43878, 0.01823, 1.9279),
    (32, 2.0): (0.91029, 0.00563, 3.5159), (32, 3.0): (0.97253, 0.00132, 6.1474),
    (64, 1.0): (0.07168, 0.00259, 1.3515), (64, 1.3): (0.23334, 0.01128, 1.9282),
    (64, 2.0): (0.90839, 0.00337, 3.5089), (64, 3.0): (0.97300, 0.00049, 6.1485),
}


def log(*a):
    print(*a, flush=True)


def production_geometries():
    cfg = rs.FULL
    for (L, th, rep, seeds) in rs.replica_seeds(cfg):
        occ, h, _ = deposit(L, th, "BD", None, np.random.default_rng(seeds["geom"]))
        yield L, th, rep, occ, h


def v1_v2_v3():
    res = {"V1": {}, "V2": {}, "V3": {}}
    n_bad_par = 0
    n_bad_cl = 0
    n_geo = 0
    acc = {}
    for L, th, rep, occ, h in production_geometries():
        lat = build_lattice(occ)
        y, x, z = lat["coords"].T
        par = (x + y + z) % 2
        e = lat["edges"]
        n_bad_par += int(np.sum(par[e[:, 0]] == par[e[:, 1]]))
        for c in (0, 1):
            nb = lat["class_nbr"][c]
            real = nb[nb < lat["N"]]
            n_bad_par += int(np.sum(par[real] == c))
        s1 = np.sort(cluster_sizes_from_edges(lat["N"], e))
        s2 = np.sort(cluster_sizes(occ))
        n_bad_cl += int(not np.array_equal(s1, s2))
        n_geo += 1
        acc.setdefault((L, th), []).append((s1.max() / lat["N"], h.mean()))
    res["V1"] = dict(geometries=n_geo, intra_class_bonds=n_bad_par, pass_=n_bad_par == 0)
    res["V2"] = dict(geometries=n_geo, mismatches=n_bad_cl, pass_=n_bad_cl == 0)
    log(f"V1 intra-class bonds over {n_geo} production geometries: {n_bad_par}")
    log(f"V2 cluster-size mismatches vs exp20 cluster_stats: {n_bad_cl}")
    ok = True
    for key, vals in sorted(acc.items()):
        v = np.array(vals)
        P, Ps = v[:, 0].mean(), v[:, 0].std(ddof=1) / np.sqrt(len(v))
        hm = v[:, 1].mean()
        rP, rPs, rh = EXP20_REF[key]
        z = (P - rP) / np.hypot(Ps, rPs)
        ok &= abs(z) < 3
        res["V3"][f"L={key[0]} theta={key[1]}"] = dict(P=P, P_sem=Ps, P_exp20=rP, P_exp20_sem=rPs,
                                                      z=z, mean_h=hm, mean_h_exp20=rh, n=len(v))
        log(f"V3 L={key[0]} theta={key[1]}: P={P:.4f}+/-{Ps:.4f} (exp20 {rP:.4f}+/-{rPs:.4f}, z={z:+.2f}); "
            f"mean h {hm:.3f} (exp20 {rh:.3f})")
    res["V3"]["pass_"] = bool(ok)
    return res


def exact_m(N, edges, Ts, Bs):
    cfg = (((np.arange(2 ** N)[:, None] >> np.arange(N)[None, :]) & 1) * 2 - 1).astype(np.int8)
    Eb = -np.sum(cfg[:, edges[:, 0]].astype(np.int32) * cfg[:, edges[:, 1]], axis=1).astype(np.float64)
    M = cfg.sum(axis=1).astype(np.float64)
    out = np.empty((len(Ts), len(Bs)))
    for i, T in enumerate(Ts):
        for j, B in enumerate(Bs):
            lw = -(Eb - B * M) / T
            w = np.exp(lw - lw.max())
            out[i, j] = np.sum(w * M) / w.sum() / N
    return out


def metropolis_equilibrium(lat, T, B, R, n_eq, n_meas, rng):
    N = lat["N"]
    S = new_state(R, N, rng=rng)
    invT = np.full(R, 1.0 / T)
    for _ in range(n_eq):
        metropolis_sweep(S, lat, invT, B, rng)
    tot = np.zeros(R)
    for _ in range(n_meas):
        metropolis_sweep(S, lat, invT, B, rng)
        tot += magnetisation(S, N)
    per_chain = tot / n_meas
    return per_chain.mean(), per_chain.std(ddof=1) / np.sqrt(R)


def v4():
    res = {}
    L, th = 6, 0.5
    seed = None
    for sd in range(1000):
        occ, h, n = deposit(L, th, "BD", None, np.random.default_rng(sd))
        lat = build_lattice(occ)
        sz = cluster_sizes_from_edges(lat["N"], lat["edges"])
        if lat["N"] == 18 and sz.max() >= 5 and 3 <= len(sz) <= 7 and np.sum(sz == 1) <= 2:
            seed = sd
            break
    sizes = np.sort(sz)[::-1]
    log(f"V4 geometry: L={L} theta={th} seed={seed} N={lat['N']} bonds={len(lat['edges'])} "
        f"cluster sizes={sizes.tolist()}")
    res["geometry"] = dict(L=L, theta=th, seed=seed, N=lat["N"], bonds=int(len(lat["edges"])),
                           cluster_sizes=sizes.tolist())
    # (a) formula vs exact as T -> 0
    Ts_a = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
    BT = np.array([0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0])
    ex = np.array([exact_m(lat["N"], lat["edges"], [T], BT * T)[0] for T in Ts_a])
    dev = []
    for i, T in enumerate(Ts_a):
        pr = tanh_prediction(sizes, BT * T, T)
        d = float(np.max(np.abs(ex[i] - pr)))
        dev.append(d)
        log(f"V4a T={T}: max |m_exact - m_tanh| over B/T grid = {d:.2e}")
    res["V4a"] = dict(T=Ts_a, B_over_T=BT.tolist(), max_abs_dev=dev,
                      pass_=bool(dev[0] < 1e-6 and dev[1] < 1e-3 and np.all(np.diff(dev) > 0)))
    # (b) SW vs exact, (c) Metropolis vs exact
    rng = np.random.default_rng(20261125)
    Ts_b = [0.1, 0.3, 1.0, 2.0, 4.0]
    Bs = [0.05, 0.3]
    rows = []
    zs_sw, zs_me = [], []
    for T in Ts_b:
        exT = exact_m(lat["N"], lat["edges"], [T], Bs)[0]
        m_sw, _, sem_sw, _ = sw_field_measure(lat, np.full(len(Bs) * 8, T), np.repeat(Bs, 8),
                                              200, 4000, rng)
        m_sw = m_sw.reshape(len(Bs), 8)
        for j, B in enumerate(Bs):
            msw = m_sw[j].mean()
            ssw = m_sw[j].std(ddof=1) / np.sqrt(8)
            zsw = (msw - exT[j]) / ssw
            zs_sw.append(zsw)
            row = dict(T=T, B=B, exact=exT[j], sw=msw, sw_sem=ssw, z_sw=zsw)
            if T >= 1.0:
                mm, sm = metropolis_equilibrium(lat, T, B, 64, 2000, 6000, rng)
                row.update(metro=mm, metro_sem=sm, z_metro=(mm - exT[j]) / sm)
                zs_me.append(row["z_metro"])
            rows.append(row)
            log("V4bc " + " ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    res["V4bc"] = dict(rows=rows, max_abs_z_sw=float(np.max(np.abs(zs_sw))),
                       max_abs_z_metro=float(np.max(np.abs(zs_me))),
                       pass_=bool(np.max(np.abs(zs_sw)) < 3.5 and np.max(np.abs(zs_me)) < 3.5))
    return res


def v5():
    res = {}
    L, th = 16, 2.0
    occ, h, n = deposit(L, th, "BD", None, np.random.default_rng(7))
    lat = build_lattice(occ)
    sz = cluster_sizes_from_edges(lat["N"], lat["edges"])
    log(f"V5 geometry: L={L} theta={th} N={lat['N']} P={sz.max() / lat['N']:.3f} mean h={h.mean():.2f}")
    rng = np.random.default_rng(20261126)
    rows = []
    zs = []
    for T in (1.5, 2.5):
        for B in (0.05, 0.2):
            m_sw, _, _, _ = sw_field_measure(lat, np.full(8, T), np.full(8, B), 300, 3000, rng)
            msw, ssw = m_sw.mean(), m_sw.std(ddof=1) / np.sqrt(8)
            mm, sm = metropolis_equilibrium(lat, T, B, 32, 3000, 10000, rng)
            z = (msw - mm) / np.hypot(ssw, sm)
            zs.append(z)
            rows.append(dict(T=T, B=B, sw=msw, sw_sem=ssw, metro=mm, metro_sem=sm, z=z))
            log(f"V5 T={T} B={B}: SW {msw:.5f}+/-{ssw:.5f}  Metropolis {mm:.5f}+/-{sm:.5f}  z={z:+.2f}")
    # B = 0: field-SW vs exp18 sw_sweep, <m^2> at T = 1.0 (near/below T_c of this small film)
    T = 1.0
    from spm_engine_3d import sw_field_sweep
    m2_new, m2_old = [], []
    for c in range(8):
        r1 = np.random.default_rng(100 + c)
        S = r1.choice(np.array([-1, 1], dtype=np.int8), size=(1, lat["N"]))
        acc_ = []
        for t in range(3300):
            S = sw_field_sweep(S, lat, [T], [0.0], r1)
            if t >= 300:
                acc_.append((S.sum() / lat["N"]) ** 2)
        m2_new.append(np.mean(acc_))
        r2 = np.random.default_rng(200 + c)
        s = np.where(occ, r2.choice(np.array([-1, 1]), size=occ.shape), 0).astype(np.int64)
        acc_ = []
        for t in range(3300):
            s = exp18sw.sw_sweep(s, T, r2)
            if t >= 300:
                acc_.append((s.sum() / lat["N"]) ** 2)
        m2_old.append(np.mean(acc_))
    a, b = np.mean(m2_new), np.mean(m2_old)
    sa, sb = np.std(m2_new, ddof=1) / np.sqrt(8), np.std(m2_old, ddof=1) / np.sqrt(8)
    zb0 = (a - b) / np.hypot(sa, sb)
    log(f"V5 B=0 T={T}: <m^2> field-SW {a:.5f}+/-{sa:.5f}  exp18 sw_sweep {b:.5f}+/-{sb:.5f}  z={zb0:+.2f}")
    res = dict(geometry=dict(L=L, theta=th, seed=7, N=lat["N"]), rows=rows,
               B0=dict(T=T, m2_fieldSW=a, m2_fieldSW_sem=sa, m2_exp18=b, m2_exp18_sem=sb, z=zb0),
               pass_=bool(np.max(np.abs(zs)) < 3.5 and abs(zb0) < 3.5))
    return res


def main():
    t0 = time.time()
    out = {}
    out.update(v1_v2_v3())
    out["V4"] = v4()
    out["V5"] = v5()
    out["elapsed_s"] = time.time() - t0
    os.makedirs(os.path.dirname(OUT), exist_ok=True)

    def conv(o):
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        return o

    json.dump(conv(out), open(OUT, "w"), indent=2)
    log(f"Done. validation written to {OUT} ({out['elapsed_s']:.0f}s)")


if __name__ == "__main__":
    main()
