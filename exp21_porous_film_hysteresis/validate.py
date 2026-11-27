"""
Experiment 21 validation, run once before production. Writes
data/validation_results.json; progress/results go to stdout (validate.log).

V1  Colouring + bond bookkeeping on the actual porous NNN graphs: the
    (row%2, col%2) classes have no intra-class bond (assert, inside
    porous_hysteresis.colour_classes) and the engine's energy equals the
    verbatim ising_mc.calc_energy (B != 0) for random configurations.
V2a Exact enumeration in a field on one small frozen porous geometry:
    <m>, <E>/N from the fast stacked engine and from the verbatim
    ising_mc.vectorized_4color_sweep vs the exact Boltzmann averages.
V2b Larger frozen geometry (L=32, r=0.3) where enumeration is impossible:
    fast engine vs Swendsen-Wang with a ghost spin (independent algorithm)
    vs verbatim ising_mc Metropolis, at fixed B.
V3  Clean-lattice limit: NN periodic 40x40 square lattice through the same
    engine (graph = NN offsets, periodic y) vs exp8's verbatim
    hysteresis_engine (copied here) at exp8's parameters.
"""

import json
import os
import sys
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from deposition_multilayer import deposit_multilayer, occupancy_grid
from ising_mc import calc_energy, vectorized_4color_sweep
import hysteresis_engine as exp8
from porous_hysteresis import (NN_OFFSETS, StackedMetropolis, build_graph,
                               colour_classes, loop_area, n_bonds, run_loops)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
TC = 1.3046
R = 0.3
MASTER_SEED = 20261124
QUICK = "--quick" in sys.argv


def geometry(L, n_layers, seed):
    rng = np.random.default_rng(seed)
    _, particles, H = deposit_multilayer(L, n_layers, rng)
    occ = occupancy_grid(particles, H, L)
    rows, cols, nbr = build_graph(occ)
    classes = colour_classes(rows, cols, nbr, L)
    return particles, H, occ, rows, cols, nbr, classes


def grid_from_spins(rows, cols, H, L, s):
    g = np.zeros((H, L), dtype=np.int64)
    g[rows, cols] = s
    return g


# ----------------------------------------------------------------- V1
def v1(seeds):
    out = []
    for L in (64, 128, 256):
        for k in range(3):
            particles, H, occ, rows, cols, nbr, classes = geometry(L, round(R * L), seeds.pop())
            N = len(rows)
            rng = np.random.default_rng(k)
            eng = StackedMetropolis(nbr, classes, [1.0, 1.0, 1.0], rng, init="random")
            B = 0.37
            eng.set_field(B)
            E_eng = eng.energy()
            E_ref = [calc_energy(grid_from_spins(rows, cols, H, L, eng.S[:, j].astype(np.int64)),
                                 J=1.0, B=B) for j in range(3)]
            maxdiff = float(np.max(np.abs(E_eng - np.array(E_ref))))
            assert maxdiff < 1e-9, maxdiff
            assert N == len(particles)
            out.append(dict(L=L, N=N, height=H, bonds=n_bonds(nbr),
                            class_sizes=[len(c) for c in classes],
                            intra_class_bonds=0, energy_maxdiff_vs_ising_mc=maxdiff))
            print(f"V1 L={L} N={N} H={H} bonds={n_bonds(nbr)} classes={[len(c) for c in classes]} "
                  f"intra-class bonds=0  |E_engine-E_ising_mc|max={maxdiff:.1e}", flush=True)
    return out


# ----------------------------------------------------------------- V2a
def exact_averages(nbr, T, B):
    N = nbr.shape[0]
    assert N <= 22
    configs = ((np.arange(2 ** N)[:, None] >> np.arange(N)[None, :]) & 1).astype(np.int8) * 2 - 1
    i_idx, k_idx = np.nonzero(nbr < N)
    j_idx = nbr[i_idx, k_idx]
    keep = i_idx < j_idx
    bi, bj = i_idx[keep], j_idx[keep]
    E = -(configs[:, bi].astype(np.int64) * configs[:, bj]).sum(axis=1) - B * configs.sum(axis=1)
    M = configs.sum(axis=1)
    w = np.exp(-(E - E.min()) / T)
    Z = w.sum()
    return float((M * w).sum() / Z / N), float((E * w).sum() / Z / N)


def v2a(seeds):
    L, n_layers = 6, 3
    particles, H, occ, rows, cols, nbr, classes = geometry(L, n_layers, 4242)
    N = len(rows)
    print(f"V2a frozen geometry L={L} n_layers={n_layers} N={N} H={H} bonds={n_bonds(nbr)}")
    print("    occupancy (top row = highest):")
    for row in occ[::-1]:
        print("    " + "".join("#" if x else "." for x in row))
    points = [(0.5 * TC, 0.3), (0.85 * TC, -0.15), (1.0 * TC, 0.2), (1.5 * TC, 0.5), (1.5 * TC, 0.0)]
    n_chains = 32
    # Metropolis needs ~1e4 sweeps to escape the wrong-sign state at 0.5 T_c
    # even on this 18-spin geometry (measured), hence the long burn-in.
    n_eq, n_meas = (500, 3000) if QUICK else (60000, 60000)
    res = []
    for T, B in points:
        m_ex, e_ex = exact_averages(nbr, T, B)
        rng = np.random.default_rng(seeds.pop())
        eng = StackedMetropolis(nbr, classes, [T] * n_chains, rng, init="random")
        eng.set_field(B)
        for _ in range(n_eq):
            eng.sweep()
        msum = np.zeros(n_chains)
        esum = np.zeros(n_chains)
        for _ in range(n_meas):
            eng.sweep()
            msum += eng.magnetisation()
            esum += eng.energy() / N
        mc_m, mc_e = msum / n_meas, esum / n_meas
        # verbatim ising_mc sweep (single chain per seed, fewer sweeps)
        n_ref_chains, n_ref = (4, 2000) if QUICK else (8, 20000)
        ref_m, ref_e = [], []
        for c in range(n_ref_chains):
            rr = np.random.default_rng(seeds.pop())
            s = grid_from_spins(rows, cols, H, L, rr.choice([-1, 1], size=N))
            for _ in range(n_eq):
                s = vectorized_4color_sweep(s, T, rr, B=B)
            a = b = 0.0
            for _ in range(n_ref):
                s = vectorized_4color_sweep(s, T, rr, B=B)
                a += s.sum() / N
                b += calc_energy(s, B=B) / N
            ref_m.append(a / n_ref)
            ref_e.append(b / n_ref)
        ref_m, ref_e = np.array(ref_m), np.array(ref_e)

        def stat(x):
            return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
        fm, fms = stat(mc_m)
        fe, fes = stat(mc_e)
        rm, rms = stat(ref_m)
        re_, res_ = stat(ref_e)
        d = dict(T=T, B=B, exact_m=m_ex, exact_E=e_ex,
                 fast_m=fm, fast_m_sem=fms, fast_E=fe, fast_E_sem=fes,
                 ising_mc_m=rm, ising_mc_m_sem=rms, ising_mc_E=re_, ising_mc_E_sem=res_,
                 fast_m_z=(fm - m_ex) / fms if fms > 0 else 0.0,
                 fast_E_z=(fe - e_ex) / fes if fes > 0 else 0.0,
                 ising_mc_m_z=(rm - m_ex) / rms if rms > 0 else 0.0,
                 ising_mc_E_z=(re_ - e_ex) / res_ if res_ > 0 else 0.0)
        res.append(d)
        print(f"V2a T={T:.4f} B={B:+.2f}  exact m={m_ex:+.5f} E={e_ex:+.5f} | fast m={fm:+.5f}+/-{fms:.5f} "
              f"({d['fast_m_z']:+.1f}s) E={fe:+.5f}+/-{fes:.5f} ({d['fast_E_z']:+.1f}s) | ising_mc "
              f"m={rm:+.5f}+/-{rms:.5f} ({d['ising_mc_m_z']:+.1f}s) E={re_:+.5f}+/-{res_:.5f} "
              f"({d['ising_mc_E_z']:+.1f}s)", flush=True)
    return dict(L=L, n_layers=n_layers, N=N, height=H, geom_seed=4242, points=res,
                n_chains=n_chains, n_eq=n_eq, n_meas=n_meas)


# ----------------------------------------------------------------- V2b
def sw_field_sweep(s, bi, bj, T, B, rng, J=1.0):
    """Swendsen-Wang with a ghost spin (index N, fixed at sign(B)) carrying
    the field: site-ghost bond active w.p. 1-exp(-2|B|/T) if s_i = sign(B).
    Clusters attached to the ghost keep their orientation; every other
    cluster is flipped w.p. 1/2."""
    N = len(s)
    p_bond = 1.0 - np.exp(-2.0 * J / T)
    act = (s[bi] == s[bj]) & (rng.random(len(bi)) < p_bond)
    rows, cols = [bi[act]], [bj[act]]
    if B != 0.0:
        sgn = 1 if B > 0 else -1
        p_g = 1.0 - np.exp(-2.0 * abs(B) / T)
        g = np.nonzero((s == sgn) & (rng.random(N) < p_g))[0]
        rows.append(g)
        cols.append(np.full(len(g), N))
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    graph = coo_matrix((np.ones(len(r), dtype=bool), (r, c)), shape=(N + 1, N + 1))
    nc, lab = connected_components(graph, directed=False)
    flip = rng.random(nc) < 0.5
    flip[lab[N]] = False
    return np.where(flip[lab[:N]], -s, s)


def v2b(seeds):
    L = 32
    particles, H, occ, rows, cols, nbr, classes = geometry(L, round(R * L), 777)
    N = len(rows)
    i_idx, k_idx = np.nonzero(nbr < N)
    j_idx = nbr[i_idx, k_idx]
    keep = i_idx < j_idx
    bi, bj = i_idx[keep], j_idx[keep]
    print(f"V2b frozen geometry L={L} r={R} N={N} H={H} bonds={len(bi)}")
    points = [(1.5 * TC, 0.3), (1.2 * TC, 0.1), (0.85 * TC, 0.3)]
    # random-start Metropolis needs ~1e4 sweeps to settle at 1.2 T_c, B=0.1
    # on this geometry (measured chain traces), so burn in for 15000
    n_eq = 1000 if QUICK else 15000
    n_fast, n_fast_meas = 16, (2000 if QUICK else 20000)
    n_sw, n_sw_meas = 8, (500 if QUICK else 5000)
    n_ref, n_ref_meas = 4, (500 if QUICK else 5000)
    res = []
    for T, B in points:
        eng = StackedMetropolis(nbr, classes, [T] * n_fast, np.random.default_rng(seeds.pop()),
                                init="random")
        eng.set_field(B)
        for _ in range(n_eq):
            eng.sweep()
        acc = np.zeros(n_fast)
        for _ in range(n_fast_meas):
            eng.sweep()
            acc += eng.magnetisation()
        fast = acc / n_fast_meas
        sw = []
        for c in range(n_sw):
            rr = np.random.default_rng(seeds.pop())
            s = rr.choice(np.array([-1, 1]), size=N)
            for _ in range(200):
                s = sw_field_sweep(s, bi, bj, T, B, rr)
            a = 0.0
            for _ in range(n_sw_meas):
                s = sw_field_sweep(s, bi, bj, T, B, rr)
                a += s.mean()
            sw.append(a / n_sw_meas)
        sw = np.array(sw)
        ref = []
        for c in range(n_ref):
            rr = np.random.default_rng(seeds.pop())
            s = grid_from_spins(rows, cols, H, L, rr.choice([-1, 1], size=N))
            for _ in range(n_eq):
                s = vectorized_4color_sweep(s, T, rr, B=B)
            a = 0.0
            for _ in range(n_ref_meas):
                s = vectorized_4color_sweep(s, T, rr, B=B)
                a += s.sum() / N
            ref.append(a / n_ref_meas)
        ref = np.array(ref)

        def stat(x):
            return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
        fm, fs = stat(fast)
        sm, ss = stat(sw)
        rm, rs = stat(ref)
        z_fs = (fm - sm) / np.hypot(fs, ss)
        z_fr = (fm - rm) / np.hypot(fs, rs)
        res.append(dict(T=T, B=B, fast_m=fm, fast_sem=fs, sw_ghost_m=sm, sw_sem=ss,
                        ising_mc_m=rm, ising_mc_sem=rs, z_fast_vs_sw=float(z_fs),
                        z_fast_vs_ising_mc=float(z_fr)))
        print(f"V2b T={T:.4f} B={B:+.2f}  fast m={fm:.5f}+/-{fs:.5f} | SW+ghost m={sm:.5f}+/-{ss:.5f} "
              f"(z={z_fs:+.2f}) | ising_mc m={rm:.5f}+/-{rs:.5f} (z={z_fr:+.2f})", flush=True)
    return dict(L=L, N=N, height=H, geom_seed=777, points=res)


# ----------------------------------------------------------------- V3
def v3(seeds):
    """Three runs per (T, rate): (a) exp8's verbatim engine (2-colour
    checkerboard, fixed even->odd order); (b) this engine with the same
    2 classes in the same fixed order -- must agree with (a); (c) this
    engine as used in production (4 classes (row%2, col%2), order reshuffled
    every sweep). (c) differs from (a)/(b) at fast ramps because a random
    class order alternates less often than a fixed even/odd cycle, so a
    flipped region propagates more slowly per sweep: the sweep is a slightly
    longer time unit. Equilibrium is unaffected (V2a/V2b)."""
    L = 40
    occ = np.ones((L, L), dtype=bool)
    rows, cols, nbr = build_graph(occ, offsets=NN_OFFSETS, periodic_y=True)
    classes4 = colour_classes(rows, cols, nbr, L, Ly=L, periodic_y=True)
    par = (rows + cols) % 2
    classes2 = [np.nonzero(par == 0)[0], np.nonzero(par == 1)[0]]
    rates = [1, 5, 20, 100]
    Ts = [1.5, 3.5]
    n_seeds = 2 if QUICK else 8
    readme_exp8 = {1.5: [3.53, 2.13, 1.43, 0.96], 3.5: [0.126, 0.047, 0.031, 0.003]}
    out = []
    for rate in rates:
        a = np.empty((n_seeds, len(Ts)))
        b = np.empty((n_seeds, len(Ts)))
        c = np.empty((n_seeds, len(Ts)))
        for k in range(n_seeds):
            for i, T in enumerate(Ts):
                seed8 = int(seeds.pop().generate_state(1)[0])
                a[k, i] = loop_area(*exp8.run_hysteresis_loop(2, L, T, 2.0, 0.05, rate, seed=seed8))
            for arr, cl, order in ((b, classes2, "fixed"), (c, classes4, "random")):
                Bu, Mu, Bd, Md = run_loops(nbr, cl, Ts, 2.0, 0.05, rate,
                                           np.random.default_rng(seeds.pop()), order=order)
                arr[k] = [loop_area(Bu, Mu[i], Bd, Md[i]) for i in range(len(Ts))]

        def ms(x):
            return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
        for i, T in enumerate(Ts):
            (am, as_), (bm, bs), (cm, cs) = ms(a[:, i]), ms(b[:, i]), ms(c[:, i])
            d = dict(T=T, rate=rate, exp8_engine_mean=am, exp8_engine_sem=as_,
                     this_engine_2col_fixed_mean=bm, this_engine_2col_fixed_sem=bs,
                     this_engine_4col_random_mean=cm, this_engine_4col_random_sem=cs,
                     z_2col_fixed_vs_exp8=float((bm - am) / np.hypot(as_, bs)) if np.hypot(as_, bs) > 0 else 0.0,
                     exp8_readme_single_seed=readme_exp8[T][rates.index(rate)])
            out.append(d)
            print(f"V3 clean NN L=40 T={T} sweeps/step={rate:4d}  exp8 engine {am:.4f}+/-{as_:.4f} | "
                  f"this engine 2-col fixed {bm:.4f}+/-{bs:.4f} (z={d['z_2col_fixed_vs_exp8']:+.2f}) | "
                  f"this engine 4-col random (production) {cm:.4f}+/-{cs:.4f} | exp8 README 1 seed "
                  f"{d['exp8_readme_single_seed']}", flush=True)
    return dict(L=L, B_max=2.0, dB=0.05, n_seeds=n_seeds, points=out)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    t0 = time.time()
    seeds = list(np.random.SeedSequence(MASTER_SEED + 1).spawn(2000))
    results = dict(master_seed=MASTER_SEED + 1, quick=QUICK, Tc_used=TC)
    results["V1"] = v1(seeds)
    results["V2a"] = v2a(seeds)
    results["V2b"] = v2b(seeds)
    results["V3"] = v3(seeds)
    name = "validation_results_quick.json" if QUICK else "validation_results.json"
    with open(os.path.join(DATA_DIR, name), "w") as f:
        json.dump(results, f, indent=2)
    print(f"Done. validation written to data/{name} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
