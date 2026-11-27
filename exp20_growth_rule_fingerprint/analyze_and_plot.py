"""
exp20 analysis: apply the pre-registered tests in README.md.

    python3 analyze_and_plot.py            # production data
    python3 analyze_and_plot.py --quick    # smoke-test data (data/quick_*)

Reads data/ only; writes figures/ and data/summary.json.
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
P_GRID = np.linspace(0.1, 0.9, 33)


def load(prefix):
    meta = json.load(open(os.path.join(DATA_DIR, f"{prefix}metadata.json")))
    acc = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(os.path.join(DATA_DIR, f"{prefix}raw_results.csv"))):
        key = (r["rule"], int(r["L"]), float(r["theta"]))
        for k in meta["fields"]:
            acc[key][k].append(float(r[k]))
    stats = {}
    for key, d in acc.items():
        stats[key] = {k: (np.mean(v), np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)
                      for k, v in d.items()}
    return meta, stats


def curve(stats, rule, L, thetas, field):
    m = np.array([stats[(rule, L, t)][field][0] for t in thetas])
    e = np.array([stats[(rule, L, t)][field][1] for t in thetas])
    return m, e


def on_p_grid(P, y, e):
    """Interpolate y(P) onto P_GRID using the monotone part of P(theta); NaN outside range."""
    order = np.argsort(P)
    P, y, e = P[order], y[order], e[order]
    keep = np.concatenate([[True], np.diff(P) > 0])
    P, y, e = P[keep], y[keep], e[keep]
    yi = np.interp(P_GRID, P, y, left=np.nan, right=np.nan)
    ei = np.interp(P_GRID, P, e, left=np.nan, right=np.nan)
    return yi, ei


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    prefix = "quick_" if args.quick else ""
    meta, stats = load(prefix)
    rules = [r[0] for r in meta["rules"]]
    Ls, thetas = meta["Ls"], meta["thetas"]
    Lbig = Ls[-2:] if len(Ls) >= 2 else Ls
    os.makedirs(FIG_DIR, exist_ok=True)
    summary = {}

    # ---- Fig 1: connectivity and porosity vs coverage (largest L) ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for rule in rules:
        P, Pe = curve(stats, rule, Ls[-1], thetas, "P")
        por, pore = curve(stats, rule, Ls[-1], thetas, "porosity")
        Sp, Spe = curve(stats, rule, Ls[-1], thetas, "S_prime")
        axes[0].errorbar(thetas, P, Pe, marker="o", ms=3, label=rule)
        axes[1].errorbar(thetas, por, pore, marker="o", ms=3, label=rule)
        axes[2].errorbar(thetas, Sp, Spe, marker="o", ms=3, label=rule)
    axes[0].set_ylabel("P (giant-cluster fraction)")
    axes[1].set_ylabel("porosity")
    axes[2].set_ylabel("S' (mean finite-fragment size)"); axes[2].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("coverage theta"); ax.legend(fontsize=7)
    fig.suptitle(f"Connectivity, porosity and fragment susceptibility vs coverage (L={Ls[-1]})")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, f"{prefix}overview_vs_coverage.png"), dpi=140); plt.close()

    # ---- Primary test: S' vs P at matched connectivity ----
    fig, axes = plt.subplots(1, len(Lbig), figsize=(6.5 * len(Lbig), 4.8), squeeze=False)
    sep = {}
    for ax, L in zip(axes[0], Lbig):
        grid = {}
        for rule in rules:
            P, _ = curve(stats, rule, L, thetas, "P")
            Sp, Spe = curve(stats, rule, L, thetas, "S_prime")
            ax.errorbar(P, Sp, Spe, marker="o", ms=3, label=rule)
            grid[rule] = on_p_grid(P, Sp, Spe)
        ax.set_xlabel("P (connectivity)"); ax.set_ylabel("S'"); ax.set_yscale("log")
        ax.set_title(f"Primary test: S' at matched connectivity, L={L}"); ax.legend(fontsize=7)
        # separation in units of combined SEM, pairwise vs BD
        sep[L] = {}
        y0, e0 = grid[rules[0]]
        for rule in rules[1:]:
            y, e = grid[rule]
            z = np.abs(y - y0) / np.hypot(e, e0)
            ok = np.isfinite(z)
            sep[L][rule] = dict(max_z=float(np.nanmax(z)) if ok.any() else None,
                                median_rel_diff=float(np.nanmedian(np.abs(y - y0) / y0)) if ok.any() else None)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, f"{prefix}primary_Sprime_vs_P.png"), dpi=140); plt.close()
    summary["primary_separation_vs_BD"] = sep

    # ---- Universality test: R = S'/(N P^2) vs P, single horizontal rescale onto BD ----
    L = Ls[-1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    refP, _ = curve(stats, rules[0], L, thetas, "P")
    def R_of(rule):
        P, _ = curve(stats, rule, L, thetas, "P")
        Sp, _ = curve(stats, rule, L, thetas, "S_prime")
        N, _ = curve(stats, rule, L, thetas, "N")
        R = Sp / (N * np.maximum(P, 1e-12) ** 2)
        return P, R
    P0, R0 = R_of(rules[0])
    resc = {}
    for rule in rules:
        P, R = R_of(rule)
        axes[0].plot(P, R, "o-", ms=3, label=rule)
        best = (1.0, np.inf)
        for b in np.linspace(0.5, 2.0, 301):
            Pr = np.clip(P * b, 0, 1)
            mask = (Pr > 0.1) & (Pr < 0.9)
            if mask.sum() < 3:
                continue
            r0 = np.interp(Pr[mask], P0[np.argsort(P0)], R0[np.argsort(P0)])
            cost = np.mean((np.log(R[mask]) - np.log(r0)) ** 2)
            if cost < best[1]:
                best = (b, cost)
        resc[rule] = dict(b=float(best[0]), rms_log_residual=float(np.sqrt(best[1])) if np.isfinite(best[1]) else None)
        axes[1].plot(np.clip(P * best[0], 0, 1), R, "o-", ms=3, label=f"{rule} (b={best[0]:.2f})")
    for ax, t in zip(axes, ["R = S'/(N P^2) vs P", "after one horizontal rescale P -> b P"]):
        ax.set_yscale("log"); ax.set_xlabel("P" if "vs P" in t else "b P"); ax.set_ylabel("R"); ax.set_title(f"{t} (L={L})"); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, f"{prefix}universality_rescale.png"), dpi=140); plt.close()
    summary["universality_rescale_onto_BD"] = resc

    # ---- Thresholds: theta*(L), P and density at the S' peak ----
    thr = {}
    for rule in rules:
        thr[rule] = {}
        for L in Ls:
            Sp, _ = curve(stats, rule, L, thetas, "S_prime")
            i = int(np.argmax(Sp))
            thr[rule][L] = dict(theta_star=thetas[i], at_grid_edge=bool(i in (0, len(thetas) - 1)),
                                P=stats[(rule, L, thetas[i])]["P"][0],
                                density=stats[(rule, L, thetas[i])]["density"][0])
    summary["S_prime_peak"] = thr

    # ---- Fragment-size distributions at matched P ~ 0.5 (largest L) ----
    hist = np.load(os.path.join(DATA_DIR, f"{prefix}size_hist.npz"))
    plt.figure(figsize=(6.5, 4.8))
    for rule in rules:
        P, _ = curve(stats, rule, Ls[-1], thetas, "P")
        t = thetas[int(np.argmin(np.abs(P - 0.5)))]
        h = hist[f"{rule}|{Ls[-1]}|{t}"].astype(float)
        k = np.arange(len(h)); s_mid = 2.0 ** (k + 0.5)
        ns = h / (2.0 ** k) / (meta["nrep"] * Ls[-1] ** 2)   # clusters per site per unit size
        m = h > 0
        plt.loglog(s_mid[m], ns[m], "o-", ms=3, label=f"{rule} (theta={t})")
    plt.xlabel("fragment size s"); plt.ylabel("n_s (per substrate site)")
    plt.title(f"Fragment-size distribution near P = 0.5 (L={Ls[-1]})"); plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, f"{prefix}fragment_size_distribution.png"), dpi=140); plt.close()

    json.dump(summary, open(os.path.join(DATA_DIR, f"{prefix}summary.json"), "w"), indent=2, default=str)
    print(json.dumps(summary, indent=1, default=str)[:3000])
    print(f"\nFigures saved to {FIG_DIR}/ (prefix '{prefix}')")


if __name__ == "__main__":
    main()
