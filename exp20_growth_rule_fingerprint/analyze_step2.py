"""
exp20 Step 2 analysis: finite-size scaling of fragmentation at the
connectivity threshold, compared across growth rules.

Key quantity: U = <sum over finite clusters of s^2> / <s_max^2> = S'/(N P^2).
The non-universal metric factor cancels, and by hyperscaling U is
scale-invariant at threshold. So U(theta; L) curves for different L cross
at theta_c (like a Binder cumulant), and the crossing value U* is universal.
Equal U* across rules means the same fragmentation physics at threshold.

    python3 analyze_step2.py [--quick]
Reads data/ only; writes figures/step2_* and data/step2_summary.json.
"""

import argparse
import csv
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
FIG_DIR = os.path.join(HERE, "figures")
NU, BETA_NU, GAMMA_NU = 4 / 3, 5 / 48, 43 / 24     # 2D percolation (finite-thickness slab)
RNG = np.random.default_rng(0)
NBOOT = 200


def load(prefix):
    meta = json.load(open(os.path.join(DATA_DIR, f"{prefix}metadata.json")))
    raw = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(os.path.join(DATA_DIR, f"{prefix}raw_results.csv"))):
        key = (r["rule"], int(r["L"]), float(r["theta"]))
        for k in ("N", "P", "S_prime", "density", "mean_height", "s2_over_s1"):
            if k in r:
                raw[key][k].append(float(r[k]))
    return meta, {k: {f: np.array(v) for f, v in d.items()} for k, d in raw.items()}


def U_of(d, idx=None):
    N, P, S = d["N"], d["P"], d["S_prime"]
    if idx is not None:
        N, P, S = N[idx], P[idx], S[idx]
    return np.mean(S * N) / np.mean((P * N) ** 2)


def Q_of(d, idx=None):
    """Q = <s2/s1>: second-largest over largest cluster. Bounded, low-noise, universal at threshold."""
    q = d["s2_over_s1"]
    return np.mean(q if idx is None else q[idx])


def series(raw, rule, L, thetas, fn):
    return np.array([fn(raw[(rule, L, t)]) for t in thetas])


def crossing(th, y1, y2, near):
    """theta where y2 - y1 changes sign, nearest to `near` (linear interpolation)."""
    d = y2 - y1
    roots = [th[i] - d[i] * (th[i + 1] - th[i]) / (d[i + 1] - d[i])
             for i in range(len(th) - 1) if d[i] == 0 or np.sign(d[i]) != np.sign(d[i + 1])]
    return min(roots, key=lambda r: abs(r - near)) if roots else np.nan


def boot_curves(raw, rule, L, thetas, fn):
    """NBOOT bootstrap realisations of fn over replicas, at each theta."""
    out = np.empty((NBOOT, len(thetas)))
    for j, t in enumerate(thetas):
        d = raw[(rule, L, t)]
        n = len(d["N"])
        for b in range(NBOOT):
            out[b, j] = fn(d, RNG.integers(0, n, n))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    prefix = "quick_step2_" if args.quick else "step2_"
    meta, raw = load(prefix)
    rules = [r[0] for r in meta["rules"]]
    Ls = meta["Ls"]
    os.makedirs(FIG_DIR, exist_ok=True)
    summ = {"edge_check": {}, "threshold": {}, "matched_connectivity": {}}
    Pfn = lambda d, idx=None: np.mean(d["P"] if idx is None else d["P"][idx])           # noqa: E731
    Sfn = lambda d, idx=None: np.mean(d["S_prime"] if idx is None else d["S_prime"][idx])  # noqa: E731

    # ---- edge check: S' peak must be interior to each window (the project guidelines pitfall) ----
    for rule in rules:
        th = np.array(meta["windows"][rule])
        for L in Ls:
            i = int(np.argmax(series(raw, rule, L, th, Sfn)))
            summ["edge_check"][f"{rule}|{L}"] = dict(theta_peak=float(th[i]), at_edge=bool(i in (0, len(th) - 1)))
    edges = [k for k, v in summ["edge_check"].items() if v["at_edge"]]
    print("EDGE CHECK:", "all S' peaks interior" if not edges else f"PEAK AT WINDOW EDGE: {edges}")

    # ---- thresholds from U crossings (+ P L^{beta/nu} crossings as cross-check) ----
    fig, axes = plt.subplots(2, len(rules), figsize=(3.3 * len(rules), 6.4), squeeze=False)
    for c, rule in enumerate(rules):
        th = np.array(meta["windows"][rule])
        near = float(np.median([summ["edge_check"][f"{rule}|{L}"]["theta_peak"] for L in Ls]))
        U = {L: series(raw, rule, L, th, U_of) for L in Ls}
        PL = {L: series(raw, rule, L, th, Pfn) * L ** BETA_NU for L in Ls}
        Ub = {L: boot_curves(raw, rule, L, th, U_of) for L in Ls[-2:]}
        Q = {L: series(raw, rule, L, th, Q_of) for L in Ls}
        Qb = {L: boot_curves(raw, rule, L, th, Q_of) for L in Ls[-2:]}
        pairs = list(zip(Ls[:-1], Ls[1:]))
        thU = {f"{a}-{b}": crossing(th, U[a], U[b], near) for a, b in pairs}
        thP = {f"{a}-{b}": crossing(th, PL[a], PL[b], near) for a, b in pairs}
        thQ = {f"{a}-{b}": crossing(th, Q[a], Q[b], near) for a, b in pairs}
        a, b = Ls[-2], Ls[-1]
        bt = np.array([crossing(th, Ub[a][k], Ub[b][k], near) for k in range(NBOOT)])
        btQ = np.array([crossing(th, Qb[a][k], Qb[b][k], near) for k in range(NBOOT)])
        tcQ = thQ[f"{a}-{b}"]
        Qstar = float(np.interp(tcQ, th, 0.5 * (Q[a] + Q[b]))) if np.isfinite(tcQ) else np.nan
        Qstar_b = [np.interp(btQ[k], th, 0.5 * (Qb[a][k] + Qb[b][k])) for k in range(NBOOT) if np.isfinite(btQ[k])]
        tc = thU[f"{a}-{b}"]
        tc_err = float(np.nanstd(bt))
        Ustar = float(np.interp(tc, th, 0.5 * (U[a] + U[b]))) if np.isfinite(tc) else np.nan
        Ustar_b = [np.interp(bt[k], th, 0.5 * (Ub[a][k] + Ub[b][k])) for k in range(NBOOT) if np.isfinite(bt[k])]
        j = int(np.argmin(np.abs(th - tc))) if np.isfinite(tc) else 0
        summ["threshold"][rule] = dict(
            theta_c_U_largest_pair=tc, theta_c_err=tc_err, theta_c_U_pairs=thU, theta_c_PLbn_pairs=thP,
            theta_c_Q_largest_pair=tcQ, theta_c_Q_err=float(np.nanstd(btQ)), theta_c_Q_pairs=thQ,
            Q_star=Qstar, Q_star_err=float(np.std(Qstar_b)) if Qstar_b else None,
            U_star=Ustar, U_star_err=float(np.std(Ustar_b)) if Ustar_b else None,
            density_at_tc=float(np.mean(raw[(rule, Ls[-1], float(th[j]))]["density"])),
            mean_height_at_tc=float(np.mean(raw[(rule, Ls[-1], float(th[j]))]["mean_height"])),
            P_at_tc_largestL=float(np.mean(raw[(rule, Ls[-1], float(th[j]))]["P"])))
        for L in Ls:
            axes[0, c].plot(th, U[L], "o-", ms=2, label=f"L={L}")
            x = (th - tc) * L ** (1 / NU)
            axes[1, c].plot(x, U[L], "o", ms=2, label=f"L={L}")
        axes[0, c].axvline(tc, color="k", ls=":", lw=1)
        axes[0, c].set_title(f"{rule}\ntheta_c={tc:.4f}+/-{tc_err:.4f}", fontsize=9)
        axes[0, c].set_xlabel("theta"); axes[1, c].set_xlabel("(theta-theta_c) L^{3/4}")
        axes[0, c].set_yscale("log"); axes[1, c].set_yscale("log")
    axes[0, 0].set_ylabel("U = S'/(N P^2)"); axes[1, 0].set_ylabel("U (collapse)")
    axes[0, -1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, f"{prefix}U_crossings_and_collapse.png"), dpi=130); plt.close()

    # ---- cross-rule comparison of the universal scaling function U(x), one metric factor a_r ----
    L = Ls[-1]
    def ux(rule):
        th = np.array(meta["windows"][rule]); tc = summ["threshold"][rule]["theta_c_U_largest_pair"]
        return (th - tc) * L ** (1 / NU), series(raw, rule, L, th, U_of)
    x0, u0 = ux(rules[0]); o = np.argsort(x0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    summ["metric_factor_a"] = {}
    for rule in rules:
        x, u = ux(rule)
        axes[0].plot(x, u, "o-", ms=2, label=rule)
        best = (1.0, np.inf)
        for aa in np.exp(np.linspace(np.log(0.1), np.log(10), 401)):
            xs = x * aa
            m = (xs > x0.min()) & (xs < x0.max()) & (u > 0)
            if m.sum() < 5:
                continue
            cost = np.mean((np.log(u[m]) - np.log(np.interp(xs[m], x0[o], u0[o]))) ** 2)
            if cost < best[1]:
                best = (aa, cost)
        summ["metric_factor_a"][rule] = dict(a=float(best[0]), rms_log_residual=float(np.sqrt(best[1])))
        axes[1].plot(x * best[0], u, "o-", ms=2, label=f"{rule} (a={best[0]:.2f})")
    for ax, t in zip(axes, ["U vs scaling variable", "after one metric factor x -> a x"]):
        ax.set_yscale("log"); ax.set_xlabel("x = (theta-theta_c) L^{3/4}"); ax.set_ylabel("U"); ax.set_title(f"{t} (L={L})"); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, f"{prefix}cross_rule_universality.png"), dpi=130); plt.close()

    # ---- resolved matched-connectivity comparison: S' vs P at the two largest L ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    grid = np.linspace(0.1, 0.9, 33)
    for ax, L in zip(axes, Ls[-2:]):
        curves = {}
        for rule in rules:
            th = np.array(meta["windows"][rule])
            P = series(raw, rule, L, th, Pfn); S = series(raw, rule, L, th, Sfn)
            Se = np.array([np.std(raw[(rule, L, t)]["S_prime"], ddof=1) / np.sqrt(len(raw[(rule, L, t)]["N"])) for t in th])
            ax.errorbar(P, S, Se, fmt="o-", ms=2, label=rule)
            o2 = np.argsort(P); keep = np.concatenate([[True], np.diff(P[o2]) > 0])
            curves[rule] = (np.interp(grid, P[o2][keep], S[o2][keep], left=np.nan, right=np.nan),
                            np.interp(grid, P[o2][keep], Se[o2][keep], left=np.nan, right=np.nan),
                            int(np.sum((P > 0.1) & (P < 0.9))))
        ax.set_yscale("log"); ax.set_xlabel("P (connectivity)"); ax.set_ylabel("S'"); ax.set_title(f"S' at matched connectivity, L={L} (fine windows)"); ax.legend(fontsize=7)
        y0, e0, _ = curves[rules[0]]
        summ["matched_connectivity"][L] = {r: {"points_in_P_0.1_0.9": curves[r][2],
                                               "max_z": float(np.nanmax(np.abs(curves[r][0] - y0) / np.hypot(curves[r][1], e0))),
                                               "median_rel_diff": float(np.nanmedian(np.abs(curves[r][0] - y0) / y0))}
                                           for r in rules[1:]}
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, f"{prefix}matched_connectivity.png"), dpi=130); plt.close()

    # ---- growth vs thickness-matched random control: is the S'(P) difference growth or thickness? ----
    L = Ls[-1]
    curves = {}
    for rule in rules:
        th = np.array(meta["windows"][rule])
        P = series(raw, rule, L, th, Pfn); S = series(raw, rule, L, th, Sfn)
        Se = np.array([np.std(raw[(rule, L, t)]["S_prime"], ddof=1) / np.sqrt(len(raw[(rule, L, t)]["N"])) for t in th])
        o2 = np.argsort(P); keep = np.concatenate([[True], np.diff(P[o2]) > 0])
        curves[rule] = (np.interp(grid, P[o2][keep], S[o2][keep], left=np.nan, right=np.nan),
                        np.interp(grid, P[o2][keep], Se[o2][keep], left=np.nan, right=np.nan))
    def compare(r1, r2):
        (y1, e1), (y2, e2) = curves[r1], curves[r2]
        z = np.abs(y1 - y2) / np.hypot(e1, e2); rel = np.abs(y1 - y2) / y2
        return dict(median_rel_diff=float(np.nanmedian(rel)), median_z=float(np.nanmedian(z)), max_z=float(np.nanmax(z)))
    hc = {r: summ["threshold"][r]["mean_height_at_tc"] for r in rules}
    rand = [r for r in rules if r.startswith("RAND")]
    growth = [r for r in rules if not r.startswith("RAND")]
    summ["growth_vs_thickness_matched_control"] = {}
    fig, axes = plt.subplots(1, len(growth), figsize=(4.6 * len(growth), 4.2), squeeze=False)
    print(f"\nGrowth rule vs random controls at matched P (L={L}); h_c = mean height at threshold")
    for ax, g in zip(axes[0], growth):
        nearest = min(rand, key=lambda r: abs(hc[r] - hc[g]))
        row = {r: compare(g, r) for r in rand}
        summ["growth_vs_thickness_matched_control"][g] = dict(h_c=hc[g], nearest_control=nearest, vs_controls=row,
                                                              vs_other_growth={o: compare(g, o) for o in growth if o != g})
        print(f"  {g:12s} (h_c={hc[g]:.2f}) nearest control {nearest} (h_c={hc[nearest]:.2f}): " +
              "; ".join(f"{r}(h={hc[r]:.2f}) med_rel={v['median_rel_diff']:.2f} med_z={v['median_z']:.1f}" for r, v in row.items()))
        for r in [g] + rand:
            ax.plot(grid, curves[r][0], "-" if r == g else "--", lw=2.2 if r == g else 1.2,
                    label=f"{r} (h_c={hc[r]:.2f})")
        ax.set_yscale("log"); ax.set_xlabel("P"); ax.set_ylabel("S'"); ax.set_title(f"{g} vs random slabs, L={L}", fontsize=10); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, f"{prefix}growth_vs_thickness_controls.png"), dpi=130); plt.close()
    print("  growth vs growth (median rel diff): " + "; ".join(
        f"{g}-{o}: {summ['growth_vs_thickness_matched_control'][g]['vs_other_growth'][o]['median_rel_diff']:.2f}"
        for i, g in enumerate(growth) for o in growth[i + 1:]))

    json.dump(summ, open(os.path.join(DATA_DIR, f"{prefix}summary.json"), "w"), indent=2, default=float)
    print(f"\n{'rule':12s} {'theta_c (Q)':>16s} {'Q*':>14s}")
    for rule in rules:
        t = summ["threshold"][rule]
        print(f"{rule:12s} {t['theta_c_Q_largest_pair']:.4f}+/-{t['theta_c_Q_err']:.4f}  {t['Q_star']:.4f}+/-{(t['Q_star_err'] or 0):.4f}  pairs {({k: round(v, 4) for k, v in t['theta_c_Q_pairs'].items()})}")
    print(f"\n{'rule':12s} {'theta_c (U)':>16s} {'U*':>14s} {'rho_c':>6s} {'h_c':>5s}  pair crossings (U) | (P L^b/n)")
    for rule in rules:
        t = summ["threshold"][rule]
        print(f"{rule:12s} {t['theta_c_U_largest_pair']:.4f}+/-{t['theta_c_err']:.4f}  "
              f"{t['U_star']:.4f}+/-{(t['U_star_err'] or 0):.4f} {t['density_at_tc']:6.3f} {t['mean_height_at_tc']:5.2f}  "
              f"{ {k: round(v, 4) for k, v in t['theta_c_U_pairs'].items()} } | { {k: round(v, 4) for k, v in t['theta_c_PLbn_pairs'].items()} }")
    print("\nmetric factor a (U collapse onto BD):", {r: (round(v['a'], 3), round(v['rms_log_residual'], 3)) for r, v in summ['metric_factor_a'].items()})
    print("matched connectivity (vs BD):", json.dumps(summ["matched_connectivity"], default=float)[:1500])
    print(f"\nFigures saved to {FIG_DIR}/ (prefix '{prefix}')")


if __name__ == "__main__":
    main()
