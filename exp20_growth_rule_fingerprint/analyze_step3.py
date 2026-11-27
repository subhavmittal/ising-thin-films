"""
exp20 Step 3 analysis: grown films vs their own density-matched shuffles
(CSH, LSH), with the Step 2/2b random-slab family as the outer reference.

    python3 analyze_step3.py [--quick]
Reads data/ only; writes figures/step3_* and data/step3_summary.json.
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_step2 import DATA_DIR, FIG_DIR, load, series

GRID = np.round(np.arange(0.1, 0.9001, 0.025), 4)
PLATEAU_N = 5          # last coverage points averaged for the plateau P
PLATEAU_MARGIN = 0.05  # S'(P) is used only for P below plateau - margin (S'(P) is multivalued on the plateau)
COLORS = {"G": "C3", "CSH": "C0", "LSH": "C2"}
NAMES = {"G": "grown", "CSH": "column-shuffled", "LSH": "layer-shuffled"}


def unit_table(df):
    g = df.groupby(["rule", "variant", "L", "theta"])
    t = g.agg(P=("P", "mean"), S=("S_prime", "mean"), Ssd=("S_prime", "std"), n=("S_prime", "size"),
              Nsum=("N", "sum")).reset_index()
    t["Se"] = t.Ssd / np.sqrt(t.n)
    frag = (df.N * (1 - df.P)).groupby([df.rule, df.variant, df.L, df.theta]).sum()
    t["frag_mass"] = frag.to_numpy()
    return t


def curve(t, rule, var, L):
    """S'(P) and its SEM on GRID, restricted to the rising part below the plateau."""
    d = t[(t.rule == rule) & (t.variant == var) & (t.L == L)].sort_values("theta")
    plateau = float(d.P.iloc[-PLATEAU_N:].mean())
    use = d[d.P < plateau - PLATEAU_MARGIN] if plateau < 0.97 else d
    o = np.argsort(use.P.to_numpy())
    P, S, Se = use.P.to_numpy()[o], use.S.to_numpy()[o], use.Se.to_numpy()[o]
    k = np.concatenate([[True], np.diff(P) > 0])
    f = lambda y: np.interp(GRID, P[k], y[k], left=np.nan, right=np.nan)
    return f(S), f(Se), plateau


def rand_curves(L, quick):
    """Random-slab S'(P) family from Step 2 / 2b at size L (same construction as analyze_step2b)."""
    out = {}
    for pre in (("quick_step2_", "quick_step2b_") if quick else ("step2_", "step2b_")):
        if not os.path.exists(os.path.join(DATA_DIR, f"{pre}metadata.json")):
            continue
        meta, raw = load(pre)
        if L not in meta["Ls"]:
            continue
        for lab, _, _ in meta["rules"]:
            if not lab.startswith("RAND"):
                continue
            th = np.array(meta["windows"][lab])
            P = series(raw, lab, L, th, lambda d: d["P"].mean())
            S = series(raw, lab, L, th, lambda d: d["S_prime"].mean())
            o = np.argsort(P); k = np.concatenate([[True], np.diff(P[o]) > 0])
            out[lab] = np.interp(GRID, P[o][k], S[o][k], left=np.nan, right=np.nan)
    return out


def compare(a, ae, b, be):
    m = np.isfinite(a) & np.isfinite(b)
    if not m.any():
        return None
    z = (a[m] - b[m]) / np.sqrt(ae[m] ** 2 + be[m] ** 2)
    r = a[m] / b[m]
    return dict(P_range=[float(GRID[m].min()), float(GRID[m].max())], n_points=int(m.sum()),
                median_ratio=float(np.median(r)), min_ratio=float(r.min()), max_ratio=float(r.max()),
                median_z=float(np.median(z)), frac_above_3sigma=float(np.mean(z > 3)),
                frac_within_2sigma=float(np.mean(np.abs(z) < 2)))


def at(y, Pv):
    i = int(np.argmin(np.abs(GRID - Pv)))
    return float(y[i]) if np.isfinite(y[i]) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    prefix = "quick_step3_" if args.quick else "step3_"
    meta = json.load(open(os.path.join(DATA_DIR, f"{prefix}metadata.json")))
    df = pd.read_csv(os.path.join(DATA_DIR, f"{prefix}raw_results.csv"))
    hist = np.load(os.path.join(DATA_DIR, f"{prefix}size_hist.npz"))
    t = unit_table(df)
    t["singletons"] = [int(hist[f"{r.rule}|{r.variant}|{r.L}|{r.theta}"][0]) for r in t.itertuples()]
    t["singleton_frac_of_fragment_mass"] = t.singletons / t.frag_mass.where(t.frag_mass > 0)
    rules = [r[0] for r in meta["rules"]]
    variants, Ls = meta["variants"], meta["Ls"]
    Lb = Ls[-1]
    os.makedirs(FIG_DIR, exist_ok=True)

    summ = dict(L_main=Lb, plateau={}, comparisons={}, values_at_P={}, singleton_frac_at_P={})
    C = {(r, v, L): curve(t, r, v, L) for r in rules for v in variants for L in Ls}

    print("Plateau P (mean of last coverage points) vs L:")
    for r in rules:
        summ["plateau"][r] = {v: {str(L): C[(r, v, L)][2] for L in Ls} for v in variants}
        print(f"  {r:12s} " + "  ".join(f"{v}: " + "/".join(f"{C[(r, v, L)][2]:.3f}" for L in Ls) for v in variants)
              + f"   (L={'/'.join(map(str, Ls))})")

    for L in Ls[-2:]:
        R = rand_curves(L, args.quick)
        env_hi = np.nanmax(np.vstack(list(R.values())), axis=0) if R else np.full(GRID.shape, np.nan)
        env_lo = np.nanmin(np.vstack(list(R.values())), axis=0) if R else np.full(GRID.shape, np.nan)
        summ["comparisons"][str(L)] = {}
        print(f"\nL = {L}: matched-P comparisons (ratio = S'(first)/S'(second))")
        for r in rules:
            G, CS, LS = (C[(r, v, L)] for v in ("G", "CSH", "LSH"))
            res = {"G/LSH": compare(G[0], G[1], LS[0], LS[1]),
                   "G/CSH": compare(G[0], G[1], CS[0], CS[1]),
                   "CSH/LSH": compare(CS[0], CS[1], LS[0], LS[1])}
            for v, cv in (("LSH", LS), ("G", G)):
                m = np.isfinite(cv[0]) & np.isfinite(env_hi)
                res[f"{v} vs RAND envelope"] = None if not m.any() else dict(
                    frac_above=float(np.mean(cv[0][m] > env_hi[m])), frac_inside=float(
                        np.mean((cv[0][m] <= env_hi[m]) & (cv[0][m] >= env_lo[m]))),
                    median_ratio_to_env_hi=float(np.median(cv[0][m] / env_hi[m])))
            summ["comparisons"][str(L)][r] = res
            print(f"  {r}")
            for k, v in res.items():
                if v is None:
                    print(f"    {k:22s} no overlap"); continue
                if "envelope" in k:
                    print(f"    {k:22s} above envelope at {v['frac_above']:.0%}, inside at {v['frac_inside']:.0%}, "
                          f"median ratio to envelope top {v['median_ratio_to_env_hi']:.2f}")
                else:
                    print(f"    {k:22s} P {v['P_range'][0]:.2f}-{v['P_range'][1]:.2f}: median {v['median_ratio']:.2f} "
                          f"(range {v['min_ratio']:.2f}-{v['max_ratio']:.2f}), median z {v['median_z']:+.1f}, "
                          f">3 sigma at {v['frac_above_3sigma']:.0%}, |z|<2 at {v['frac_within_2sigma']:.0%}")
        if L == Lb:
            summ["random_envelope"] = dict(hi=env_hi.tolist(), lo=env_lo.tolist(), rules=sorted(R))

    # values and singleton fraction at a few P, main L
    for r in rules:
        summ["values_at_P"][r] = {v: {str(Pv): at(C[(r, v, Lb)][0], Pv) for Pv in (0.3, 0.5, 0.75)} for v in variants}
        summ["singleton_frac_at_P"][r] = {}
        for v in variants:
            d = t[(t.rule == r) & (t.variant == v) & (t.L == Lb)].sort_values("P")
            d = d[np.isfinite(d.singleton_frac_of_fragment_mass)]
            summ["singleton_frac_at_P"][r][v] = {str(Pv): (float(np.interp(Pv, d.P, d.singleton_frac_of_fragment_mass))
                                                          if len(d) and d.P.min() <= Pv <= d.P.max() else None)
                                                 for Pv in (0.3, 0.5, 0.75)}
    print(f"\nS' at fixed P (L={Lb}):")
    for r in rules:
        print(f"  {r:12s} " + "  ".join(f"{v}: " + "/".join("-" if x is None else f"{x:.0f}" for x in summ['values_at_P'][r][v].values())
                                        for v in variants) + "   (P=0.3/0.5/0.75)")
    print(f"\nSingleton share of fragment mass (L={Lb}):")
    for r in rules:
        print(f"  {r:12s} " + "  ".join(f"{v}: " + "/".join("-" if x is None else f"{x:.2f}" for x in summ['singleton_frac_at_P'][r][v].values())
                                        for v in variants) + "   (P=0.3/0.5/0.75)")

    # Figure 1: S'(P) per rule, main L
    fig, axes = plt.subplots(1, len(rules), figsize=(4.2 * len(rules), 4.2), sharey=True)
    env = summ.get("random_envelope")
    for ax, r in zip(np.atleast_1d(axes), rules):
        if env:
            ax.fill_between(GRID, env["lo"], env["hi"], color="0.85", label="random slabs H=1-8")
        for v in variants:
            S, Se, pl = C[(r, v, Lb)]
            ax.plot(GRID, S, "-", color=COLORS[v], lw=2, label=f"{NAMES[v]} (plateau P={pl:.2f})")
            ax.fill_between(GRID, S - 2 * Se, S + 2 * Se, color=COLORS[v], alpha=0.25)
            if pl < 0.97:
                ax.axvline(pl, color=COLORS[v], ls=":", lw=1)
        ax.set_yscale("log"); ax.set_xlabel("P (connectivity)"); ax.set_title(f"{r}, L={Lb}")
        ax.legend(fontsize=7)
    np.atleast_1d(axes)[0].set_ylabel("S' (fragment Curie amplitude)")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, f"{prefix}Sprime_vs_P_shuffles.png"), dpi=130); plt.close()

    # Figure 2: P(theta) with L dependence: the plateaus
    fig, axes = plt.subplots(1, len(rules), figsize=(4.2 * len(rules), 4.0), sharey=True)
    for ax, r in zip(np.atleast_1d(axes), rules):
        for v in variants:
            for L, ls in zip(Ls, [":", "--", "-"][-len(Ls):]):
                d = t[(t.rule == r) & (t.variant == v) & (t.L == L)].sort_values("theta")
                ax.plot(d.theta, d.P, ls, color=COLORS[v], lw=1.5, label=f"{NAMES[v]} L={L}")
        ax.set_xlabel("coverage theta"); ax.set_title(r); ax.set_ylim(0, 1.02)
    np.atleast_1d(axes)[0].set_ylabel("P (giant-cluster fraction)")
    np.atleast_1d(axes)[0].legend(fontsize=6, ncol=1)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, f"{prefix}P_vs_theta_plateaus.png"), dpi=130); plt.close()

    # Figure 3: ratios vs P, two largest L
    fig, axes = plt.subplots(1, len(rules), figsize=(4.2 * len(rules), 3.8), sharey=True)
    for ax, r in zip(np.atleast_1d(axes), rules):
        for L, ls in zip(Ls[-2:], ["--", "-"]):
            G = C[(r, "G", L)][0]
            for v in ("CSH", "LSH"):
                ax.plot(GRID, G / C[(r, v, L)][0], ls, color=COLORS[v], label=f"G/{v} L={L}")
        ax.axhline(1, color="k", lw=0.8); ax.set_yscale("log"); ax.set_xlabel("P"); ax.set_title(r)
    np.atleast_1d(axes)[0].set_ylabel("S'(grown) / S'(shuffled) at matched P")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, f"{prefix}ratio_grown_over_shuffled.png"), dpi=130); plt.close()

    json.dump(summ, open(os.path.join(DATA_DIR, f"{prefix}summary.json"), "w"), indent=2)
    print(f"\nFigures: figures/{prefix}Sprime_vs_P_shuffles.png, {prefix}P_vs_theta_plateaus.png, "
          f"{prefix}ratio_grown_over_shuffled.png")


if __name__ == "__main__":
    main()
