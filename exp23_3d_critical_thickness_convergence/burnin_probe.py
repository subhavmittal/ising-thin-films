"""
exp23 burn-in probe (the project guidelines: probe at the coldest/largest combo before
fixing the sweep budget).

Largest lateral size and largest coverage (L=96, theta=6: N=55,296) at the
coldest temperature of its planned fine grid and near its expected peak,
plus the near-threshold film (theta=1.6/1.8, the most tenuous connected
cluster) at low T and near its peak. Each replica is an independent frozen
geometry started from random spins (as in production). Records |m| and e
per sweep and the integrated autocorrelation time of both in the second
part of the trace.

Usage: python3 burnin_probe.py [--quick] [--reanalyze]  (--reanalyze: recompute summary from saved traces)
Writes data/burnin_probe.npz and data/burnin_probe.json.
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from growth_rules_3d import deposit_bd_layered
from mc_point import measure
from sw_cluster_3d_porous import build_bond_list

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
QUICK = "--quick" in sys.argv
MASTER_SEED = 20261126
N_REP = 2 if QUICK else 8
N_SWEEPS = 200 if QUICK else 3000
COMBOS = [(32, 1.8, 0.5)] if QUICK else [
    (96, 6.0, 0.80),   # coldest point of the theta=6 fine window, largest L
    (96, 6.0, 1.20),   # near the expected theta=6 peak
    (96, 1.8, 0.20),   # tenuous connected film, cold
    (96, 1.8, 0.60),   # tenuous connected film, near its expected peak
    (96, 1.6, 0.40),   # at theta_c
]


def tau_int(x, c=6.0):
    """Integrated autocorrelation time with Sokal's automatic window."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    if np.var(x) == 0:
        return 0.5
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n] / (np.var(x) * n)
    tau = 0.5
    for w in range(1, n):
        tau += acf[w]
        if w >= c * tau:
            break
    return float(tau)


def burnin_estimate(tr, b=10):
    """Burn-in of a replica-averaged trace: end of the INITIAL run of
    consecutive b-sweep blocks whose mean deviates from the second-half
    plateau by more than 3 sigma_b (sigma_b = scatter of the second-half
    block means). Also returns the number of isolated deviant blocks later
    in the first half (expected ~0.4 of 150 by chance at 3 sigma).
    (History: a first rule compared a 25-sweep running mean with the SE of
    the tail; a second took the LAST deviant block in the first half. Both
    were dominated by single isolated 3-sigma excursions among ~150 blocks
    -- a multiple-comparison artifact -- and were replaced before any
    decision was based on them.)"""
    n = len(tr) // b
    blocks = tr[: n * b].reshape(n, b).mean(axis=1)
    tail = blocks[n // 2:]
    plateau, sig = tail.mean(), tail.std(ddof=1)
    dev = np.abs(blocks[: n // 2] - plateau) > 3 * max(sig, 1e-12)
    k = 0
    while k < dev.size and dev[k]:
        k += 1
    return int(k * b), int(dev[k:].sum())


def run(args):
    L, th, T, rep, seed = args
    gs, ms = seed.spawn(2)
    h, parts, ah = deposit_bd_layered(L, th, np.random.default_rng(gs))
    bi, bj = build_bond_list(parts, ah, L)
    t0 = time.time()
    _, m, e = measure(bi, bj, len(parts), T, 0, N_SWEEPS, np.random.default_rng(ms), return_trace=True)
    return L, th, T, rep, np.abs(m), e, time.time() - t0, len(parts)


def reanalyze():
    """Recompute the burn-in/tau summary from the saved traces (no MC)."""
    pre = "quick_" if QUICK else ""
    d = np.load(os.path.join(DATA_DIR, pre + "burnin_probe.npz"))
    with open(os.path.join(DATA_DIR, pre + "burnin_probe.json")) as f:
        js = json.load(f)
    for key, s in js["combos"].items():
        am, e = d[key + "_absm"], d[key + "_e"]
        s["burnin_absm"], s["isolated_dev_blocks_absm"] = burnin_estimate(am.mean(axis=0))
        s["burnin_e"], s["isolated_dev_blocks_e"] = burnin_estimate(e.mean(axis=0))
        print(f"{key}: N={s['N']} burn-in |m| {s['burnin_absm']} (+{s['isolated_dev_blocks_absm']} isolated), "
              f"e {s['burnin_e']} (+{s['isolated_dev_blocks_e']} isolated) sweeps; "
              f"tau_int |m| {s['tau_absm_mean']:.2f}, e {s['tau_e_mean']:.2f}; "
              f"{s['sec_per_sweep_mean'] * 1e3:.2f} ms/sweep")
    js["burnin_rule"] = burnin_estimate.__doc__
    with open(os.path.join(DATA_DIR, pre + "burnin_probe.json"), "w") as f:
        json.dump(js, f, indent=2)
    print("Done. burn-in summary recomputed from saved traces.")


def main():
    if "--reanalyze" in sys.argv:
        return reanalyze()
    os.makedirs(DATA_DIR, exist_ok=True)
    seeds = np.random.SeedSequence(MASTER_SEED).spawn(len(COMBOS) * N_REP)
    jobs = [(L, th, T, rep, seeds[i * N_REP + rep]) for i, (L, th, T) in enumerate(COMBOS) for rep in range(N_REP)]
    traces, summary = {}, {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for k, (L, th, T, rep, am, e, dt, N) in enumerate(pool.map(run, jobs)):
            key = f"L{L}_th{th}_T{T}"
            traces.setdefault(key + "_absm", []).append(am)
            traces.setdefault(key + "_e", []).append(e)
            summary.setdefault(key, dict(L=L, theta=th, T=T, N=N, sec_per_sweep=[], tau_absm=[], tau_e=[]))
            s = summary[key]
            s["sec_per_sweep"].append(dt / N_SWEEPS)
            tail = slice(N_SWEEPS // 3, None)
            s["tau_absm"].append(tau_int(am[tail])); s["tau_e"].append(tau_int(e[tail]))
            print(f"[{k + 1}/{len(jobs)}] {key} rep={rep} tau(|m|)={s['tau_absm'][-1]:.2f} "
                  f"tau(e)={s['tau_e'][-1]:.2f} {dt / N_SWEEPS * 1e3:.2f} ms/sweep", flush=True)
    for key, s in summary.items():
        am = np.mean(traces[key + "_absm"], axis=0)
        e = np.mean(traces[key + "_e"], axis=0)
        s["burnin_absm"], s["isolated_dev_blocks_absm"] = burnin_estimate(am)
        s["burnin_e"], s["isolated_dev_blocks_e"] = burnin_estimate(e)
        for k2 in ("sec_per_sweep", "tau_absm", "tau_e"):
            s[k2 + "_mean"] = float(np.mean(s[k2]))
        print(f"{key}: N={s['N']} burn-in |m| {s['burnin_absm']}, e {s['burnin_e']} sweeps; "
              f"tau_int |m| {s['tau_absm_mean']:.2f}, e {s['tau_e_mean']:.2f}; "
              f"{s['sec_per_sweep_mean'] * 1e3:.2f} ms/sweep")
    pre = "quick_" if QUICK else ""
    np.savez_compressed(os.path.join(DATA_DIR, pre + "burnin_probe.npz"),
                        **{k: np.array(v) for k, v in traces.items()})
    with open(os.path.join(DATA_DIR, pre + "burnin_probe.json"), "w") as f:
        json.dump(dict(master_seed=MASTER_SEED, n_rep=N_REP, n_sweeps=N_SWEEPS, combos=summary), f, indent=2)
    print("Done. burn-in probe written.")


if __name__ == "__main__":
    main()
