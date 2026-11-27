"""
exp20 Step 2b analysis: can ANY uncorrelated random-slab thickness H = 1-8
reproduce a growth rule's S'(P) at matched connectivity?

Combines data/step2_* (growth rules, RAND 1-4) with data/step2b_* (RAND 5-8).
Writes data/step2b_summary.json and figures/step2b_*.

    python3 analyze_step2b.py [--quick]
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_step2 import DATA_DIR, FIG_DIR, Q_of, crossing, load, series

GRID = np.linspace(0.1, 0.9, 33)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    pa, pb = ("quick_step2_", "quick_step2b_") if args.quick else ("step2_", "step2b_")
    meta_a, raw_a = load(pa)
    meta_b, raw_b = load(pb)
    raw = {**raw_a, **raw_b}
    windows = {**meta_a["windows"], **meta_b["windows"]}
    Ls = meta_a["Ls"]
    L = Ls[-1]
    growth = [r[0] for r in meta_a["rules"] if not r[0].startswith("RAND")]
    rand = sorted([r[0] for r in meta_a["rules"] + meta_b["rules"] if r[0].startswith("RAND")],
                  key=lambda s: int(s.split()[1]))

    # threshold and thickness at threshold for every rule (Q crossing, two largest L)
    hc, tc = {}, {}
    for rule in growth + rand:
        th = np.array(windows[rule])
        Q = {l: series(raw, rule, l, th, Q_of) for l in Ls[-2:]}
        Sp = series(raw, rule, L, th, lambda d: d["S_prime"].mean())
        t = crossing(th, Q[Ls[-2]], Q[Ls[-1]], float(th[int(np.argmax(Sp))]))
        j = int(np.argmin(np.abs(th - t))) if np.isfinite(t) else int(np.argmax(Sp))
        tc[rule] = float(t)
        hc[rule] = float(np.mean(raw[(rule, L, float(th[j]))]["mean_height"]))

    def curve(rule):
        th = np.array(windows[rule])
        P = series(raw, rule, L, th, lambda d: d["P"].mean())
        S = series(raw, rule, L, th, lambda d: d["S_prime"].mean())
        o = np.argsort(P); k = np.concatenate([[True], np.diff(P[o]) > 0])
        return np.interp(GRID, P[o][k], S[o][k], left=np.nan, right=np.nan)

    C = {r: curve(r) for r in growth + rand}
    R = np.vstack([C[r] for r in rand])                       # random-slab family, rows = H
    env_lo, env_hi = np.nanmin(R, axis=0), np.nanmax(R, axis=0)
    summ = dict(L=L, theta_c=tc, h_c=hc, rules={})
    print(f"Thickness at threshold (mean column height), L={L}:")
    print("  " + ", ".join(f"{r} {hc[r]:.2f}" for r in rand))
    for g in growth:
        y = C[g]; m = np.isfinite(y) & np.isfinite(env_hi)
        above = float(np.mean(y[m] > env_hi[m])); below = float(np.mean(y[m] < env_lo[m]))
        best = {r: float(np.nanmedian(np.abs(np.log(y / C[r])))) for r in rand}
        rbest = min(best, key=best.get)
        summ["rules"][g] = dict(h_c=hc[g], fraction_P_above_all_random=above, fraction_P_below_all_random=below,
                                best_single_H=rbest, best_median_abs_log_ratio=best[rbest],
                                median_ratio_to_each_H={r: float(np.nanmedian(y / C[r])) for r in rand})
        print(f"{g:12s} (h_c={hc[g]:.2f}): above ALL random slabs at {above:.0%} of P, below all at {below:.0%}; "
              f"best single H = {rbest} (median |ratio-1| ~ {np.expm1(best[rbest]):.0%})")
        print("   median S'(rule)/S'(RAND H): " + ", ".join(f"H{r.split()[1]} {v:.2f}" for r, v in summ['rules'][g]['median_ratio_to_each_H'].items()))

    # thickness trend of the random family at fixed P, with the growth rules overlaid
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for r in rand:
        axes[0].plot(GRID, C[r], "--", lw=1.1, label=f"{r} (h_c={hc[r]:.2f})")
    for g in growth:
        axes[0].plot(GRID, C[g], "-", lw=2.4 if g == "BD" else 1.6, label=f"{g} (h_c={hc[g]:.2f})")
    axes[0].fill_between(GRID, env_lo, env_hi, color="0.85", zorder=0, label="random-slab envelope H=1-8")
    axes[0].set_yscale("log"); axes[0].set_xlabel("P (connectivity)"); axes[0].set_ylabel("S'")
    axes[0].set_title(f"Growth rules vs random slabs H=1-8 (L={L})"); axes[0].legend(fontsize=6, ncol=2)
    Hs = [int(r.split()[1]) for r in rand]
    for Pv in (0.3, 0.5, 0.75):
        i = int(np.argmin(np.abs(GRID - Pv)))
        axes[1].plot([hc[r] for r in rand], [C[r][i] for r in rand], "o--", label=f"random slabs, P={Pv}")
        axes[1].plot(hc["BD"], C["BD"][i], "*", ms=14, label=f"BD, P={Pv}")
    axes[1].set_yscale("log"); axes[1].set_xlabel("mean height at threshold h_c"); axes[1].set_ylabel("S' at fixed P")
    axes[1].set_title("Does any random thickness reach BD?"); axes[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, f"{pb}growth_vs_random_H1_8.png"), dpi=130); plt.close()
    summ["random_H"] = Hs
    json.dump(summ, open(os.path.join(DATA_DIR, f"{pb}summary.json"), "w"), indent=2)
    print(f"\nFigure: figures/{pb}growth_vs_random_H1_8.png")


if __name__ == "__main__":
    main()
