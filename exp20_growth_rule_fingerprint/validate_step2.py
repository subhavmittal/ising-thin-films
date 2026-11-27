"""
exp20 Step 2 validation (V7-V8). Checks that the U-crossing threshold
machinery in analyze_step2.py recovers known 2D percolation results before
it is applied to grown films. Writes data/validation_step2.json.

V7: Random 2D monolayer (RAND 1, exact theta_c = 0.592746). The U crossing
    and the P L^{5/48} crossing must both land within 0.005.
V8: Universality sanity. U* for RAND 1 (monolayer) and RAND 2 (bilayer, also
    in the 2D class asymptotically) should agree. Report the gap relative to
    the bootstrap error. This is informative rather than pass/fail, because
    the bilayer has slab corrections at small L.
"""

import json
import os

import numpy as np

from analyze_step2 import BETA_NU, Q_of, U_of, boot_curves, crossing
from run_step2 import run_unit

HERE = os.path.dirname(os.path.abspath(__file__))
ss = np.random.SeedSequence(20261014)


def scan(label, rule, param, Ls, thetas, nrep):
    raw = {}
    seeds = iter(ss.spawn(len(Ls) * len(thetas) * nrep))
    for L in Ls:
        for t in thetas:
            _, _, _, rows, _ = run_unit(label, rule, param, L, t, [next(seeds) for _ in range(nrep)])
            arr = np.array([r[4:] for r in rows], float)   # FIELDS order
            raw[(label, L, t)] = dict(N=arr[:, 0], P=arr[:, 5], S_prime=arr[:, 6], s2_over_s1=arr[:, 9])
    return raw


def analyse(raw, label, Ls, th, near):
    U = {L: np.array([U_of(raw[(label, L, t)]) for t in th]) for L in Ls}
    PL = {L: np.array([raw[(label, L, t)]["P"].mean() for t in th]) * L ** BETA_NU for L in Ls}
    a, b = Ls[-2], Ls[-1]
    tcU = crossing(th, U[a], U[b], near)
    tcP = crossing(th, PL[a], PL[b], near)
    Ub = {L: boot_curves(raw, label, L, th, U_of) for L in (a, b)}
    bt = np.array([crossing(th, Ub[a][k], Ub[b][k], near) for k in range(len(Ub[a]))])
    Q = {L: np.array([Q_of(raw[(label, L, t)]) for t in th]) for L in Ls}
    tcQ = crossing(th, Q[a], Q[b], near)
    Qb = {L: boot_curves(raw, label, L, th, Q_of) for L in (a, b)}
    btQ = np.array([crossing(th, Qb[a][k], Qb[b][k], near) for k in range(len(Qb[a]))])
    Qs_b = [np.interp(btQ[k], th, 0.5 * (Qb[a][k] + Qb[b][k])) for k in range(len(btQ)) if np.isfinite(btQ[k])]
    Ustar = float(np.interp(tcU, th, 0.5 * (U[a] + U[b]))) if np.isfinite(tcU) else np.nan
    Us_b = [np.interp(bt[k], th, 0.5 * (Ub[a][k] + Ub[b][k])) for k in range(len(bt)) if np.isfinite(bt[k])]
    return dict(theta_c_U=float(tcU), theta_c_U_err=float(np.nanstd(bt)), theta_c_PL=float(tcP),
                U_star=Ustar, U_star_err=float(np.std(Us_b)) if Us_b else np.nan,
                theta_c_Q=float(tcQ), theta_c_Q_err=float(np.nanstd(btQ)),
                Q_star=float(np.interp(tcQ, th, 0.5 * (Q[a] + Q[b]))) if np.isfinite(tcQ) else np.nan,
                Q_star_err=float(np.std(Qs_b)) if Qs_b else np.nan)


if __name__ == "__main__":
    Ls = [64, 128, 256]
    res = {}
    th1 = [round(x, 4) for x in np.arange(0.56, 0.6201, 0.004)]
    r1 = analyse(scan("RAND 1", "RAND", 1, Ls, th1, 150), "RAND 1", Ls, np.array(th1), 0.5927)
    ok7 = all(abs(r1[k] - 0.592746) < 0.005 for k in ("theta_c_U", "theta_c_PL", "theta_c_Q"))
    print(f"V7 RAND 1: theta_c(U) = {r1['theta_c_U']:.4f}+/-{r1['theta_c_U_err']:.4f}, "
          f"theta_c(P L^b/n) = {r1['theta_c_PL']:.4f}, theta_c(Q) = {r1['theta_c_Q']:.4f}+/-{r1['theta_c_Q_err']:.4f}, exact 0.5927 -> {'PASS' if ok7 else 'FAIL'};  U* = {r1['U_star']:.4f}+/-{r1['U_star_err']:.4f}, Q* = {r1['Q_star']:.4f}+/-{r1['Q_star_err']:.4f}")
    th2 = [round(x, 4) for x in np.arange(0.86, 1.0401, 0.006)]
    r2 = analyse(scan("RAND 2", "RAND", 2, Ls, th2, 150), "RAND 2", Ls, np.array(th2), 0.95)
    gap = abs(r1["Q_star"] - r2["Q_star"]) / np.hypot(r1["Q_star_err"], r2["Q_star_err"])
    print(f"V8 RAND 2: theta_c(U) = {r2['theta_c_U']:.4f}+/-{r2['theta_c_U_err']:.4f}; Q* = {r2['Q_star']:.4f}+/-{r2['Q_star_err']:.4f}, theta_c(Q) = {r2['theta_c_Q']:.4f}; "
          f"|Q*(1) - Q*(2)| = {gap:.1f} sigma (informative)")
    res = dict(V7=dict(**r1, passed=bool(ok7)), V8=dict(**r2, gap_sigma=float(gap)))
    json.dump(res, open(os.path.join(HERE, "data", "validation_step2.json"), "w"), indent=2)
    print(f"\nSTEP 2 VALIDATION {'PASSED' if ok7 else 'FAILED'}")
