"""
exp23 analysis. Reads data/ only (plus exp18's finished data for the L=32
comparison), writes figures/ only (PNG figures + figures/summary.json).
Never runs Monte Carlo.

Usage: python3 analyze_and_plot.py [--quick]   (--quick reads data/quick_*)

Figures
  chi_vs_T.png              chi(T) per theta, one curve per L
  C_vs_T.png                C(T) per theta, one curve per L
  tstar_vs_mean_height.png  T*(theta, L) vs mean height, per L (+exp18 L=32)
  tstar_vs_L.png            T*(theta, L) vs 1/L per theta (convergence in L)
  giant_fraction_window.png giant fraction vs mean height (and theta) per L
  chimax_vs_giant.png       per-replica chi_max vs giant fraction of that film
  curie_check.png           chi*T vs T and log-log chi(T) below threshold
  equilibration_check.png   <|m|> first vs second half of the measurement
  chiT_vs_T.png             chi*T(T) per theta, one curve per L (Curie-removed view)
  tstar_dense_vs_porous.png porous T*(h) (all L) vs exp18 dense slab T*(h)

Curie-removed peak (chi*T). Below and near threshold, frozen finite fragments
give chi ~ C/T at low T, which dominates the raw chi maximum (edge-flagged at
the lowest T even when a cooperative bump exists). Frozen fragments make chi*T
FLAT at low T, so a cooperative ordering bump shows up as an interior maximum
of chi*T. guarded_peak is applied to chi*T as well (same guards); it is a
diagnostic for "peak vs shoulder", the quoted T* above threshold is the raw
chi peak.

Peak finding (the project guidelines pitfalls): guarded_peak() flags a maximum at the
first/last grid point (grid-edge artifact) and accepts an interior maximum
only if its 1-sigma lower bound clears the 1-sigma upper bound of BOTH grid
endpoints (exp6 quadratic_peak noisy-boundary guard; here the low-T end is
the dangerous one because of the fragments' Curie tail). The location is
refined by a quadratic fit to the 5 points around the maximum; the error on
T* is the std over 400 bootstrap resamples of replicas (geometries are
paired across T, so whole replicas are resampled).
"""

import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
FIG_DIR = os.path.join(HERE, "figures")
EXP18_DATA = os.path.join(HERE, "..", "exp18_3d_fixed_thickness", "data")
QUICK = "--quick" in sys.argv
PRE = "quick_" if QUICK else ""
THETA_C = 1.615          # exp20 Step 2 (BD, Q crossing), +/- 0.008
L_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7"]   # dataviz categorical slots
N_BOOT = 400
CURIE_TMAX = 0.3         # low-T window for the Curie log-log slope (chi*T plateau ends at T~0.3-0.35; T<=0.5 values in README)


def theta_colors(thetas):
    cmap = plt.get_cmap("Blues")
    return {th: cmap(0.35 + 0.65 * i / max(1, len(thetas) - 1)) for i, th in enumerate(thetas)}


def load_raw(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            d = {k: (float(v) if k != "geom_source" else v) for k, v in r.items()}
            d["L"], d["replica"] = int(d["L"]), int(d["replica"])
            rows.append(d)
    return rows


def table(rows):
    """by[(theta, L)] -> dict with T grid, per-replica arrays [rep, T] of observables."""
    by = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        by[(r["theta"], r["L"])][r["replica"]][r["T"]] = r
    out = {}
    for key, reps in by.items():
        Ts = sorted({T for rr in reps.values() for T in rr})
        rep_ids = sorted(r for r in reps if len(reps[r]) == len(Ts))
        d = dict(T=np.array(Ts), reps=rep_ids)
        for obs in ("chi", "C", "abs_m", "m2", "m4", "e", "abs_m_h1", "abs_m_h2"):
            d[obs] = np.array([[reps[r][T][obs] for T in Ts] for r in rep_ids])
        for g in ("giant_fraction", "mean_height", "N", "S_prime", "sum_s2_over_N"):
            d[g] = np.array([reps[r][Ts[0]][g] for r in rep_ids])
        out[key] = d
    return out


def mean_sem(a):
    n = a.shape[0]
    return a.mean(axis=0), (a.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros(a.shape[1]))


def guarded_peak(T, y, sem):
    """Returns (T_peak, y_peak, is_edge, reason)."""
    i = int(np.argmax(y))
    if i == 0 or i == len(T) - 1:
        return T[i], y[i], True, "grid edge"
    bound = max(y[0] + sem[0], y[-1] + sem[-1])
    if y[i] - sem[i] <= bound:
        return T[i], y[i], True, "not resolved above endpoints"
    lo, hi = max(0, i - 2), min(len(T), i + 3)
    c = np.polyfit(T[lo:hi], y[lo:hi], 2)
    if c[0] >= 0:
        return T[i], y[i], False, "ok (grid max)"
    tp = -c[1] / (2 * c[0])
    if not (T[lo] <= tp <= T[hi - 1]):
        return T[i], y[i], False, "ok (grid max)"
    return tp, np.polyval(c, tp), False, "ok"


def peak_with_bootstrap(T, chi_reps, rng):
    m, s = mean_sem(chi_reps)
    tp, yp, edge, why = guarded_peak(T, m, s)
    boots = []
    if not edge and chi_reps.shape[0] > 2:
        n = chi_reps.shape[0]
        for _ in range(N_BOOT):
            b = chi_reps[rng.integers(0, n, n)]
            bm, bs = mean_sem(b)
            t2, _, e2, _ = guarded_peak(T, bm, bs)
            if not e2:
                boots.append(t2)
    err = float(np.std(boots)) if len(boots) > 10 else float("nan")
    frac_ok = len(boots) / N_BOOT if not edge else 0.0
    return dict(T_star=float(tp), chi_max=float(yp), edge=bool(edge), reason=why, T_star_err=err,
                boot_resolved_fraction=frac_ok, chi_sem_at_max=float(s[int(np.argmax(m))]))


def exp18_reference(rng):
    """exp18 L=32 porous T* with the same guarded finder (wide 0.1-2.2 grid)."""
    p_raw = os.path.join(EXP18_DATA, "raw_results_porous.csv")
    p_mh = os.path.join(EXP18_DATA, "mean_height_porous.csv")
    if not (os.path.exists(p_raw) and os.path.exists(p_mh)):
        return {}
    mh = defaultdict(list)
    with open(p_mh) as f:
        for r in csv.DictReader(f):
            mh[int(r["h_nominal"])].append(float(r["mean_height"]))
    chi = defaultdict(lambda: defaultdict(dict))
    with open(p_raw) as f:
        for r in csv.DictReader(f):
            chi[int(r["h_nominal"])][int(r["replica"])][float(r["T"])] = float(r["susceptibility"])
    out = {}
    for h in sorted(chi):
        Ts = sorted(next(iter(chi[h].values())).keys())
        a = np.array([[chi[h][rep][T] for T in Ts] for rep in sorted(chi[h])])
        pk = peak_with_bootstrap(np.array(Ts), a, rng)
        pk["mean_height"] = float(np.mean(mh[h]))
        out[h] = pk
    return out


def _spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return np.corrcoef(rx, ry)[0, 1]


def exp18_dense_reference(rng):
    """exp18 dense slab (L=32) T*(h), same guarded finder."""
    p = os.path.join(EXP18_DATA, "raw_results_dense.csv")
    if not os.path.exists(p):
        return {}
    chi = defaultdict(lambda: defaultdict(dict))
    with open(p) as f:
        for r in csv.DictReader(f):
            chi[int(r["h"])][int(r["replica"])][float(r["T"])] = float(r["susceptibility"])
    out = {}
    for h in sorted(chi):
        Ts = sorted(next(iter(chi[h].values())).keys())
        a = np.array([[chi[h][rep][T] for T in Ts] for rep in sorted(chi[h])])
        out[h] = peak_with_bootstrap(np.array(Ts), a, rng)
    return out


def fig_curves(tab, thetas, Ls, obs, ylabel, fname, logy=False):
    n = len(thetas)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.0 * nrow), squeeze=False)
    for ax, th in zip(axes.flat, thetas):
        for L, c in zip(Ls, L_COLORS):
            if (th, L) not in tab:
                continue
            d = tab[(th, L)]
            m, s = mean_sem(d[obs])
            ax.errorbar(d["T"], m, yerr=s, fmt="-o", ms=2.5, lw=1.2, color=c, label=f"L={L}")
        ax.set_title(f"θ = {th}" + ("  (< θ_c)" if th < THETA_C else ""), fontsize=9)
        ax.set_xlabel("T"); ax.set_ylabel(ylabel)
        if logy:
            ax.set_yscale("log")
        ax.grid(alpha=0.25, lw=0.5)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, PRE + fname), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = load_raw(os.path.join(DATA_DIR, PRE + "raw_results.csv"))
    tab = table(rows)
    thetas = sorted({k[0] for k in tab})
    Ls = sorted({k[1] for k in tab})
    summary = dict(peaks={}, curie={}, geometry={}, equilibration={})

    fig_curves(tab, thetas, Ls, "chi", "χ", "chi_vs_T.png", logy=True)
    fig_curves(tab, thetas, Ls, "C", "C", "C_vs_T.png")
    for d in tab.values():
        d["chiT"] = d["chi"] * d["T"][None, :]
    fig_curves(tab, thetas, Ls, "chiT", "χ T", "chiT_vs_T.png", logy=True)

    # --- peaks
    print(f"{'theta':>6} {'L':>4} {'mean_h':>7} {'P_giant':>8} {'T*':>14} {'chi_max':>16}  status"
          "   || chi*T peak: T*, max/lowT")
    peaks = {}
    for th in thetas:
        for L in Ls:
            if (th, L) not in tab:
                continue
            d = tab[(th, L)]
            pk = peak_with_bootstrap(d["T"], d["chi"], rng)
            pkT = peak_with_bootstrap(d["T"], d["chi"] * d["T"][None, :], rng)
            mT, sT = mean_sem(d["chi"] * d["T"][None, :])
            pk.update(chiT_T_star=pkT["T_star"], chiT_T_star_err=pkT["T_star_err"], chiT_edge=pkT["edge"],
                      chiT_reason=pkT["reason"], chiT_max=pkT["chi_max"],
                      chiT_lowT=float(mT[0]), chiT_lowT_sem=float(sT[0]),
                      chiT_bump_ratio=float(pkT["chi_max"] / mT[0]) if mT[0] > 0 else float("nan"))
            pk.update(mean_height=float(d["mean_height"].mean()),
                      mean_height_sem=float(d["mean_height"].std(ddof=1) / np.sqrt(len(d["reps"]))),
                      giant_fraction=float(d["giant_fraction"].mean()),
                      giant_fraction_sem=float(d["giant_fraction"].std(ddof=1) / np.sqrt(len(d["reps"]))),
                      T_min=float(d["T"][0]), T_max=float(d["T"][-1]), n_rep=len(d["reps"]))
            peaks[(th, L)] = pk
            summary["peaks"][f"{th}_{L}"] = pk
            ts = "EDGE" if pk["edge"] else f"{pk['T_star']:.3f}±{pk['T_star_err']:.3f}"
            print(f"{th:>6} {L:>4} {pk['mean_height']:>7.2f} {pk['giant_fraction']:>8.3f} {ts:>14} "
                  f"{pk['chi_max']:>9.1f}±{pk['chi_sem_at_max']:<6.1f}  {pk['reason']} "
                  f"[grid {pk['T_min']}-{pk['T_max']}]   || "
                  + ("EDGE" if pk["chiT_edge"] else f"{pk['chiT_T_star']:.3f}±{pk['chiT_T_star_err']:.3f}")
                  + f", {pk['chiT_max']:.0f}/{pk['chiT_lowT']:.0f}±{pk['chiT_lowT_sem']:.0f}")

    ref18 = exp18_reference(rng)
    summary["exp18_L32_reference"] = {str(k): v for k, v in ref18.items()}

    # --- giant fraction window
    geo_path = os.path.join(DATA_DIR, PRE + "geometry_scan.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    if os.path.exists(geo_path):
        g = defaultdict(lambda: defaultdict(list))
        with open(geo_path) as f:
            for r in csv.DictReader(f):
                g[(float(r["theta"]), int(r["L"]))]["gf"].append(float(r["giant_fraction"]))
                g[(float(r["theta"]), int(r["L"]))]["mh"].append(float(r["mean_height"]))
        for L, c in zip(sorted({k[1] for k in g}), L_COLORS):
            ths = sorted(k[0] for k in g if k[1] == L)
            gf = np.array([np.mean(g[(t, L)]["gf"]) for t in ths])
            gs = np.array([np.std(g[(t, L)]["gf"], ddof=1) / np.sqrt(len(g[(t, L)]["gf"])) for t in ths])
            mh = np.array([np.mean(g[(t, L)]["mh"]) for t in ths])
            axes[0].errorbar(ths, gf, yerr=gs, fmt="-", lw=1.4, color=c, label=f"L={L} (scan)")
            axes[1].errorbar(mh, gf, yerr=gs, fmt="-", lw=1.4, color=c, label=f"L={L} (scan)")
            summary["geometry"][str(L)] = dict(theta=ths, giant_fraction=gf.tolist(), mean_height=mh.tolist())
    for L, c in zip(Ls, L_COLORS):
        pts = [(th, peaks[(th, L)]) for th in thetas if (th, L) in peaks]
        axes[0].errorbar([t for t, _ in pts], [p["giant_fraction"] for _, p in pts],
                         yerr=[p["giant_fraction_sem"] for _, p in pts], fmt="o", ms=4, mfc="none", color=c,
                         label=f"L={L} (MC films)")
        axes[1].errorbar([p["mean_height"] for _, p in pts], [p["giant_fraction"] for _, p in pts],
                         yerr=[p["giant_fraction_sem"] for _, p in pts], fmt="o", ms=4, mfc="none", color=c)
    axes[0].axvline(THETA_C, color="0.5", ls="--", lw=0.8)
    axes[0].text(THETA_C, 0.03, " θ_c=1.615", fontsize=7, color="0.4")
    axes[0].set_xlabel("coverage θ = N/L²"); axes[1].set_xlabel("mean film height h")
    axes[1].set_xscale("log")
    for ax in axes:
        ax.set_ylabel("giant-cluster fraction P"); ax.grid(alpha=0.25, lw=0.5)
    axes[0].legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, PRE + "giant_fraction_window.png"), dpi=150)
    plt.close(fig)

    # --- T* vs mean height, per L (top) + giant fraction vs mean height (bottom)
    fig, (ax, axb) = plt.subplots(2, 1, figsize=(6.4, 7.0), sharex=True,
                                  gridspec_kw=dict(height_ratios=[1.4, 1]))
    MH_C = 2.61          # mean height at theta_c (exp20 Step 2)
    for L, c in zip(Ls, L_COLORS):
        pts = [(peaks[(th, L)]["mean_height"], peaks[(th, L)]) for th in thetas if (th, L) in peaks]
        ok = [(x, p) for x, p in pts if not p["edge"]]
        tonly = [(x, p) for x, p in pts if p["edge"] and not p["chiT_edge"]]
        bad = [(x, p) for x, p in pts if p["edge"] and p["chiT_edge"]]
        if ok:
            ax.errorbar([x for x, _ in ok], [p["T_star"] for _, p in ok],
                        yerr=[p["T_star_err"] for _, p in ok], fmt="-o", ms=4, color=c, label=f"L={L}")
        if tonly:
            ax.errorbar([x for x, _ in tonly], [p["chiT_T_star"] for _, p in tonly],
                        yerr=[p["chiT_T_star_err"] for _, p in tonly], fmt="o", mfc="none", ms=6, color=c)
        if bad:
            ax.plot([x for x, _ in bad], [0.05] * len(bad), "x", color=c, ms=7)
    if ref18:
        ok = [p for p in ref18.values() if not p["edge"]]
        ax.plot([p["mean_height"] for p in ok], [p["T_star"] for p in ok], "s", mfc="none",
                color="0.35", ms=6, label="exp18 L=32 (coarse grid)")
    for a_ in (ax, axb):
        a_.axvline(MH_C, color="0.5", ls="--", lw=0.8)
        a_.grid(alpha=0.25, lw=0.5)
    ax.text(MH_C * 1.03, 0.30, "θ_c (h=2.61)", fontsize=7, color="0.4")
    ax.set_ylabel("T*")
    ax.set_ylim(0, None)
    ax.text(0.02, 0.10, "filled: χ peak;  open: χT bump only (χ edge-flagged);  ×: neither resolved",
            transform=ax.transAxes, fontsize=6.5, color="0.3")
    ax.legend(fontsize=7, loc="lower right")
    for L, c in zip(Ls, L_COLORS):
        if str(L) in summary["geometry"]:
            gg = summary["geometry"][str(L)]
            axb.plot(gg["mean_height"], gg["giant_fraction"], "-", color=c, lw=1.4)
        pts = [peaks[(th, L)] for th in thetas if (th, L) in peaks]
        axb.plot([p["mean_height"] for p in pts], [p["giant_fraction"] for p in pts], "o", mfc="none",
                 color=c, ms=4)
    axb.set_xscale("log")
    axb.set_xlabel("mean film height h")
    axb.set_ylabel("giant-cluster fraction P")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, PRE + "tstar_vs_mean_height.png"), dpi=150)
    plt.close(fig)

    # --- T* vs 1/L per theta
    tc = theta_colors(thetas)
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    for th in thetas:
        pts = [(1 / L, peaks[(th, L)]) for L in Ls if (th, L) in peaks and not peaks[(th, L)]["edge"]]
        if pts:
            ax.errorbar([x for x, _ in pts], [p["T_star"] for _, p in pts],
                        yerr=[p["T_star_err"] for _, p in pts], fmt="-o", ms=4, color=tc[th], label=f"θ={th}")
    ax.set_xlabel("1/L"); ax.set_ylabel("T*")
    ax.set_xlim(0, None)
    ax.grid(alpha=0.25, lw=0.5); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, PRE + "tstar_vs_L.png"), dpi=150)
    plt.close(fig)

    # --- per-replica chi_max (and chi*T peak temperature) vs giant fraction
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    markers = ["o", "s", "^", "D", "v"]
    for th in thetas:
        for L, mk in zip(Ls, markers):
            if (th, L) not in tab:
                continue
            d = tab[(th, L)]
            axes[0].scatter(d["giant_fraction"], d["chi"].max(axis=1), s=12, marker=mk, color=tc[th],
                            edgecolors="none", alpha=0.8)
            axes[1].scatter(d["giant_fraction"], d["T"][np.argmax(d["chiT"], axis=1)], s=12, marker=mk,
                            color=tc[th], edgecolors="none", alpha=0.8)
    for th in thetas:
        axes[0].scatter([], [], color=tc[th], s=12, label=f"θ={th}")
    for L, mk in zip(Ls, markers):
        axes[0].scatter([], [], color="0.4", marker=mk, s=12, label=f"L={L}")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("giant-cluster fraction P of the film")
    axes[0].set_ylabel("per-replica max_T χ (on grid)")
    axes[1].set_xlabel("giant-cluster fraction P of the film")
    axes[1].set_ylabel("per-replica T at max of χT")
    axes[1].set_title("grid start (T≈0.06-0.1) = no cooperative bump in that film", fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, PRE + "chimax_vs_giant.png"), dpi=150)
    plt.close(fig)
    # per-replica correlation summary
    for th in thetas:
        for L in Ls:
            if (th, L) in tab and len(tab[(th, L)]["reps"]) > 3:
                d = tab[(th, L)]
                x, y = d["giant_fraction"], d["chi"].max(axis=1)
                if np.std(x) > 0:
                    summary.setdefault("per_replica", {})[f"{th}_{L}"] = dict(
                        spearman_P_vs_chimax=float(_spearman(x, y)),
                        spearman_P_vs_T_at_chiT_max=float(_spearman(x, d["T"][np.argmax(d["chiT"], axis=1)])))

    # --- dense vs porous T*(h)
    dense = exp18_dense_reference(rng)
    if dense:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        hs = sorted(dense)
        ax.plot(hs, [dense[h]["T_star"] for h in hs], "-s", color="0.25", ms=5, label="dense slab, L=32 (exp18)")
        for L, c in zip(Ls, L_COLORS):
            ok = [peaks[(th, L)] for th in thetas if (th, L) in peaks and not peaks[(th, L)]["edge"]]
            ax.errorbar([p["mean_height"] for p in ok], [p["T_star"] for p in ok],
                        yerr=[p["T_star_err"] for p in ok], fmt="-o", ms=4, color=c, label=f"porous, L={L}")
        if ref18:
            ok = [p for p in ref18.values() if not p["edge"]]
            ax.plot([p["mean_height"] for p in ok], [p["T_star"] for p in ok], "o", mfc="none", color="0.45",
                    ms=5, label="porous, L=32 (exp18)")
        ax.axhline(4.5115, color="0.25", ls="--", lw=0.8)
        ax.text(1.05, 4.56, "pure 3D bulk 4.51", fontsize=7, color="0.3")
        ax.axhline(2.269, color="0.6", ls=":", lw=0.8)
        ax.text(1.05, 2.31, "2D Onsager 2.269", fontsize=7, color="0.45")
        ax.axhspan(1.21, 1.25, color=L_COLORS[0], alpha=0.12, lw=0)
        ax.text(1.05, 1.32, "porous r-family T_c 1.21-1.25 (exp16)", fontsize=7, color="0.3")
        ax.set_xscale("log"); ax.set_ylim(0, 4.9)
        ax.set_xlabel("film thickness: h (dense) / mean height (porous)")
        ax.set_ylabel("T*  (χ peak)")
        ax.grid(alpha=0.25, lw=0.5); ax.legend(fontsize=6.5, loc="center right", bbox_to_anchor=(1.0, 0.62))
        fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, PRE + "tstar_dense_vs_porous.png"), dpi=150)
        plt.close(fig)
        summary["exp18_dense_L32"] = {str(h): v for h, v in dense.items()}

    # --- Curie check below threshold
    below = [th for th in thetas if th < THETA_C]
    if below:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        ls_th = ["-", "--", ":", "-."]
        for th, lst in zip(below, ls_th):
            for L, c in zip(Ls, L_COLORS):
                if (th, L) not in tab:
                    continue
                d = tab[(th, L)]
                chiT = d["chi"] * d["T"][None, :]
                m, s = mean_sem(chiT)
                axes[0].errorbar(d["T"], m, yerr=s, ls=lst, marker="o", ms=2, color=c, lw=1.1,
                                 label=f"θ={th}, L={L}")
                mc, sc = mean_sem(d["chi"])
                axes[1].errorbar(d["T"], mc, yerr=sc, ls=lst, marker="o", ms=2, color=c, lw=1.1)
                sel = d["T"] <= CURIE_TMAX
                if sel.sum() >= 3:
                    slope, _ = np.polyfit(np.log(d["T"][sel]), np.log(mc[sel]), 1)
                    # per-replica slopes -> SEM
                    sl = [np.polyfit(np.log(d["T"][sel]), np.log(np.clip(r[sel], 1e-12, None)), 1)[0]
                          for r in d["chi"]]
                    summary["curie"][f"{th}_{L}"] = dict(
                        loglog_slope=float(slope), slope_rep_mean=float(np.mean(sl)),
                        slope_rep_sem=float(np.std(sl, ddof=1) / np.sqrt(len(sl))),
                        chiT_lowT=float(m[0]), chiT_at_Tmax_window=float(m[sel][-1]),
                        S_prime_mean=float(d["S_prime"].mean()),
                        sum_s2_over_N_mean=float(d["sum_s2_over_N"].mean()), T_window=[float(d["T"][0]), CURIE_TMAX])
                    print(f"Curie θ={th} L={L}: log-log slope (T<={CURIE_TMAX}) {slope:.3f} "
                          f"(per-replica {np.mean(sl):.3f}±{np.std(sl, ddof=1) / np.sqrt(len(sl)):.3f}); "
                          f"χT at T={d['T'][0]:.2f}: {m[0]:.1f}, Σs²/N = {d['sum_s2_over_N'].mean():.1f}")
        axes[0].set_xlabel("T"); axes[0].set_ylabel("χ T")
        axes[1].set_xlabel("T"); axes[1].set_ylabel("χ"); axes[1].set_xscale("log"); axes[1].set_yscale("log")
        Tg = np.array([0.1, 0.5])
        axes[1].plot(Tg, 30 / Tg, color="0.5", lw=0.8, ls="--", label="∝ 1/T")
        axes[1].legend(fontsize=7)
        for ax in axes:
            ax.grid(alpha=0.25, lw=0.5)
        axes[0].legend(fontsize=6, ncol=2)
        fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, PRE + "curie_check.png"), dpi=150)
        plt.close(fig)

    # --- equilibration check: first vs second half of measurement
    diffs = []
    for key, d in tab.items():
        a, b = d["abs_m_h1"], d["abs_m_h2"]
        dm = (b - a).mean(axis=0)
        ds = (b - a).std(axis=0, ddof=1) / np.sqrt(a.shape[0])
        z = np.where(ds > 0, dm / np.where(ds > 0, ds, 1), 0)
        diffs.extend(z.tolist())
    diffs = np.array(diffs)
    summary["equilibration"] = dict(n_points=int(diffs.size), rms_z=float(np.sqrt(np.mean(diffs ** 2))),
                                    max_abs_z=float(np.abs(diffs).max()),
                                    frac_abs_z_gt_3=float(np.mean(np.abs(diffs) > 3)))
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.hist(diffs, bins=40, color=L_COLORS[0], alpha=0.8)
    ax.set_xlabel("z = (⟨|m|⟩₂ − ⟨|m|⟩₁)/SEM per (θ, L, T)")
    ax.set_ylabel("count")
    ax.set_title(f"halves drift: rms z = {summary['equilibration']['rms_z']:.2f}", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, PRE + "equilibration_check.png"), dpi=150)
    plt.close(fig)
    print(f"Equilibration: rms z (half 2 - half 1) = {summary['equilibration']['rms_z']:.2f}, "
          f"|z|>3 fraction {summary['equilibration']['frac_abs_z_gt_3']:.3f}")

    if ref18:
        print("exp18 L=32 (same finder, coarse grid):")
        for h, p in ref18.items():
            ts = "EDGE" if p["edge"] else f"{p['T_star']:.3f}"
            print(f"   h_nom={h} mean_h={p['mean_height']:.2f} T*={ts} chi_max={p['chi_max']:.1f}")
    with open(os.path.join(FIG_DIR, PRE + "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print("Done. figures written to figures/")


if __name__ == "__main__":
    main()
