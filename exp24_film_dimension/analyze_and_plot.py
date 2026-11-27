"""
exp24 analysis: reads data/ only (never runs deposition), writes figures/
and prints every number quoted in the README.

Usage: python3 analyze_and_plot.py [--quick]
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")

D_CARPET = np.log(8) / np.log(3)          # 1.8928
D_PERC = 91 / 48                          # 1.8958

# palette (reference instance of the dataviz skill), light surface
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
C_BD = {256: "#86b6ef", 1024: "#3987e5", 4096: "#184f95"}   # sequential blue
C_RAND, C_PERC, C_CARPET = "#eb6834", "#1baf7a", "#4a3aa7"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.labelsize": 9,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.linewidth": 0.8, "legend.frameon": False,
    "legend.fontsize": 7.5, "savefig.dpi": 300, "lines.linewidth": 1.6,
    "lines.markersize": 4,
})


def sem(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def load(pre):
    rd = lambda n: pd.read_csv(os.path.join(DATA, f"{pre}{n}.csv"))
    meta = json.load(open(os.path.join(DATA, f"{pre}metadata.json")))
    return dict(summary=rd("summary"), box=rd("box_counting"), pores=rd("pore_hist"),
                corr=rd("correlation"), prof=rd("density_profile"), meta=meta)


def dim_of(system):
    return 3 if system.endswith("3D") else 2


# ----------------------------------------------------------------- box counting
CARPET_ELLS = [1, 3, 9, 27, 81, 243, 729]


def local_slopes(box, subsets={"CARPET": CARPET_ELLS}):
    """Per replica: box-counting local slope D_box = d - dlog f/dlog l, with
    f = occupied-box fraction (normalising by the cropped area removes the
    crop-to-multiple-of-l jitter), and sandbox slope dlog M/dlog l.
    Returned at the geometric midpoint of consecutive l. The carpet uses
    l = 3^k only (its natural grid); its generic-grid fit is printed apart."""
    rows = []
    for (sysn, L, rep), g in box.groupby(["system", "L", "replica"]):
        g = g.sort_values("ell")
        if sysn in subsets:
            g = g[g.ell.isin(subsets[sysn])]
        d = dim_of(sysn)
        ell = g.ell.values.astype(float)
        f = g.n_boxes_occupied.values / g.n_boxes_total.values
        M = g.sandbox_mass.values
        for i in range(len(ell) - 1):
            dl = np.log(ell[i + 1] / ell[i])
            rows.append(dict(system=sysn, L=L, replica=rep, ell_mid=np.sqrt(ell[i] * ell[i + 1]),
                             ell_lo=ell[i], ell_hi=ell[i + 1],
                             D_box=d - np.log(f[i + 1] / f[i]) / dl,
                             D_sandbox=np.log(M[i + 1] / M[i]) / dl))
    return pd.DataFrame(rows)


def agg_slopes(sl, system, L, col, ells=None):
    g = sl[(sl.system == system) & (sl.L == L)]
    if ells is not None:
        g = g[g.ell_lo.isin(ells) & g.ell_hi.isin(ells)]
    a = g.groupby("ell_mid")[col].agg(["mean", sem, "count"]).reset_index()
    return a


def fit_D(box, system, L, lo, hi, col, ells_subset=None):
    """Per-replica least-squares slope over lo <= l <= hi; mean +- SEM.
    col = 'box' -> log(f l^-d) vs log l (D = -slope);
          'sandbox' -> log M vs log l (D = slope)."""
    out = []
    g0 = box[(box.system == system) & (box.L == L)]
    for rep, g in g0.groupby("replica"):
        g = g[(g.ell >= lo) & (g.ell <= hi)]
        if ells_subset is not None:
            g = g[g.ell.isin(ells_subset)]
        if len(g) < 2:
            continue
        x = np.log(g.ell.values.astype(float))
        if col == "box":
            y = np.log(g.n_boxes_occupied.values / g.n_boxes_total.values) - dim_of(system) * x
            out.append(-np.polyfit(x, y, 1)[0])
        else:
            out.append(np.polyfit(x, np.log(g.sandbox_mass.values), 1)[0])
    out = np.array(out)
    return out.mean(), sem(out), len(out)


def crossover(a, d, tol=0.05):
    """Smallest midpoint l after which the mean slope stays within tol of d."""
    ok = np.abs(a["mean"].values - d) <= tol
    for i in range(len(ok)):
        if ok[i:].all():
            return float(a.ell_mid.values[i])
    return np.nan


# --------------------------------------------------------------------- pores
def pooled_hist(pores, system, L, conn, kind):
    g = pores[(pores.system == system) & (pores.L == L) & (pores.conn == conn) & (pores.kind == kind)]
    h = g.groupby("value")["count"].sum()
    return h.index.values.astype(float), h.values.astype(float)


def ccdf(v, c):
    o = np.argsort(v)
    v, c = v[o], c[o]
    tail = np.cumsum(c[::-1])[::-1]
    return v, tail / tail[0]


def exp_tail_fit(v, c, p_hi=0.02, p_lo=1e-4):
    """Fit ln P(S>=s) = a - s/s* over the tail window p_lo <= P <= p_hi."""
    s, P = ccdf(v, c)
    m = (P <= p_hi) & (P >= p_lo)
    if m.sum() < 3:
        return np.nan, np.nan, (np.nan, np.nan)
    k, a = np.polyfit(s[m], np.log(P[m]), 1)
    return -1 / k, a, (s[m].min(), s[m].max())


def rep_tail_scales(pores, system, L, conn, kind, p_hi=0.02, p_lo=1e-3):
    vals = []
    g0 = pores[(pores.system == system) & (pores.L == L) & (pores.conn == conn) & (pores.kind == kind)]
    for rep, g in g0.groupby("replica"):
        s_star, _, _ = exp_tail_fit(g.value.values.astype(float), g["count"].values.astype(float),
                                    p_hi, p_lo)
        vals.append(s_star)
    vals = np.array(vals)
    return np.nanmean(vals), sem(vals)


def moments(v, c):
    m1 = (v * c).sum() / c.sum()
    m2 = (v * v * c).sum() / c.sum()
    return m1, m2 / m1


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    pre = "quick_" if args.quick else ""
    os.makedirs(FIG, exist_ok=True)
    D = load(pre)
    S, box, pores, corr, prof = D["summary"], D["box"], D["pores"], D["corr"], D["prof"]
    cfg = D["meta"]["config"]
    L2, L3 = cfg["L2"], cfg["L3"]
    Lbig = max(L2)
    Lp = cfg["Lp"]
    Lc = int(S[S.system == "CARPET"].L.iloc[0])
    print(f"master seed {D['meta']['master_seed']}")

    # ---------------- 1. density
    print("\n== Bulk density (window mean), mean +- SEM over replicas ==")
    dens_rows = []
    for sysn, Ls in (("BD2D", L2), ("BD3D", L3)):
        for L in Ls:
            g = S[(S.system == sysn) & (S.L == L)]
            # lower vs upper half of the bulk window, from the stored row profile
            lo_half, hi_half = [], []
            for _, r in g.iterrows():
                p = prof[(prof.system == sysn) & (prof.L == L) & (prof.replica == r.replica)]
                pv = p.sort_values("y").density.values
                mid = (int(r.y_lo) + int(r.y_hi)) // 2
                lo_half.append(pv[int(r.y_lo):mid].mean())
                hi_half.append(pv[mid:int(r.y_hi)].mean())
            row = dict(system=sysn, L=L, n=len(g), rho=g.bulk_density.mean(), rho_sem=sem(g.bulk_density),
                       rho_sd=g.bulk_density.std(ddof=1),
                       rho_lower=np.mean(lo_half), rho_lower_sem=sem(lo_half),
                       rho_upper=np.mean(hi_half), rho_upper_sem=sem(hi_half),
                       overall=g.overall_density.mean(), overall_sem=sem(g.overall_density),
                       mean_h=g.mean_h.mean(), W=g.W.mean(), win_h=g.win_height.mean())
            dens_rows.append(row)
            print(f"{sysn} L={L:5d} n={row['n']:2d}  rho_bulk={row['rho']:.4f}+-{row['rho_sem']:.4f} "
                  f"(sd {row['rho_sd']:.4f}) lower/upper half {row['rho_lower']:.4f}+-{row['rho_lower_sem']:.4f}"
                  f" / {row['rho_upper']:.4f}+-{row['rho_upper_sem']:.4f}  whole film {row['overall']:.4f}"
                  f"  <h>={row['mean_h']:.1f} W={row['W']:.2f} window={row['win_h']:.0f} rows")
    dens = pd.DataFrame(dens_rows)
    dens.to_csv(os.path.join(FIG, f"{pre}density_table.csv"), index=False)

    print("\n== Row density vs height y (octave bins; mean +- SEM over replicas) ==")
    edges = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    for sysn, Ls in (("BD2D", L2), ("BD3D", L3)):
        for L in Ls:
            g = prof[(prof.system == sysn) & (prof.L == L)]
            yhi = S[(S.system == sysn) & (S.L == L)].y_hi.min()
            parts = []
            for a, b in zip(edges[:-1], edges[1:]):
                if b > yhi:
                    break
                per = g[(g.y >= a) & (g.y < b)].groupby("replica").density.mean()
                parts.append(f"[{a},{b}):{per.mean():.4f}+-{sem(per):.4f}")
            print(f"{sysn} L={L}: " + " ".join(parts))

    # approach of rho(y) to its asymptote: rho_inf + A y^-q, versus a pure
    # power-law decay A y^-(2-D) that a fractal bulk would require
    print("\n== Fits to the height profile rho(y), y >= y_lo, log-binned (largest L) ==")
    prof_fits = {}
    for sysn, L, y0 in (("BD2D", Lbig, cfg["Y_LO2"]), ("BD3D", max(L3), cfg["Y_LO3"])):
        g = prof[(prof.system == sysn) & (prof.L == L)]
        yhi = int(S[(S.system == sysn) & (S.L == L)].y_hi.min())
        bins = np.unique(np.round(np.logspace(np.log10(y0), np.log10(yhi), 25)).astype(int))
        yc, r, e = [], [], []
        for a, b in zip(bins[:-1], bins[1:]):
            per = g[(g.y >= a) & (g.y < b)].groupby("replica").density.mean()
            yc.append(np.sqrt(a * b)); r.append(per.mean()); e.append(sem(per))
        yc, r, e = map(np.array, (yc, r, e))
        res = {}
        models = {"rho_inf + A y^-2/3": (lambda y, ri, A: ri + A * y ** (-2 / 3), [r[-1], 0.1]),
                  "rho_inf + A y^-q": (lambda y, ri, A, q: ri + A * y ** (-q), [r[-1], 0.1, 0.7]),
                  "A y^-(2-D) [fractal]": (lambda y, A, q: A * y ** (-q), [r[0], 0.01])}
        for name, (f, p0) in models.items():
            po, pc = curve_fit(f, yc, r, sigma=e, absolute_sigma=True, p0=p0, maxfev=20000)
            chi2 = float(np.sum(((r - f(yc, *po)) / e) ** 2)) / (len(r) - len(po))
            res[name] = (po, np.sqrt(np.diag(pc)), chi2, f)
            print(f"{sysn} L={L} {name:22s} params={np.round(po, 5)} +- {np.round(np.sqrt(np.diag(pc)), 5)}"
                  f"  chi2/dof={chi2:.2f}")
        prof_fits[sysn] = (yc, r, e, res)

    # ---------------- 2. correlations
    print("\n== Two-point function G(r) of the bulk occupancy (mean over replicas) ==")
    for sysn, L in [("BD2D", l) for l in L2] + [("RAND2D", Lbig)] + [("BD3D", l) for l in L3]:
        g = corr[(corr.system == sysn) & (corr.L == L)].groupby("r")[["G_lateral", "G_height"]].mean()
        def r_below(col, thr=0.01):
            v = g[col].values
            idx = np.flatnonzero(np.abs(v) < thr)
            return int(idx[0]) if len(idx) else np.nan
        print(f"{sysn} L={L}: G_lat(1..3)={np.round(g.G_lateral.values[1:4], 3)}  "
              f"G_height(1..3)={np.round(g.G_height.values[1:4], 3)}  "
              f"|G|<0.01 from r_lat={r_below('G_lateral')}, r_height={r_below('G_height')}")

    # ---------------- 3. box counting and sandbox dimensions
    sl = local_slopes(box)
    fit_rules = {"BD2D": (16, None), "RAND2D": (16, None), "BD3D": (8, None), "RAND3D": (8, None),
                 "PERC2D": (4, Lp // 16), "CARPET": (3, 729)}
    print("\n== Fitted dimensions (per-replica fits, mean +- SEM); l range in brackets ==")
    dim_rows = []
    combos = ([("BD2D", L) for L in L2] + [("RAND2D", L) for L in L2] + [("PERC2D", Lp), ("CARPET", Lc)]
              + [("BD3D", L) for L in L3] + [("RAND3D", L) for L in L3])
    for sysn, L in combos:
        lo, hi = fit_rules[sysn]
        g = box[(box.system == sysn) & (box.L == L)]
        hi = hi if hi is not None else int(g.ell.max())
        sub = [1, 3, 9, 27, 81, 243, 729] if sysn == "CARPET" else None
        Db, Dbe, n = fit_D(box, sysn, L, lo, hi, "box", sub)
        Ds, Dse, _ = fit_D(box, sysn, L, lo, hi, "sandbox")
        d = dim_of(sysn)
        ab = agg_slopes(sl, sysn, L, "D_box", sub)
        asb = agg_slopes(sl, sysn, L, "D_sandbox")
        lx_b = crossover(ab, d) if not sysn.startswith(("PERC", "CARPET")) else np.nan
        lx_s = crossover(asb, d) if not sysn.startswith(("PERC", "CARPET")) else np.nan
        # empty-box probability
        pe = {int(r.ell): 1 - r.n_boxes_occupied / r.n_boxes_total
              for r in g.groupby("ell")[["n_boxes_occupied", "n_boxes_total"]].sum().reset_index().itertuples()}
        l_full = min([e for e, v in pe.items() if v == 0 and all(pe[k] == 0 for k in pe if k >= e)],
                     default=np.nan)
        dim_rows.append(dict(system=sysn, L=L, n=n, fit_lo=lo, fit_hi=hi, D_box=Db, D_box_sem=Dbe,
                             D_sandbox=Ds, D_sandbox_sem=Dse, l_cross_box=lx_b, l_cross_sandbox=lx_s,
                             l_all_boxes_full=l_full))
        up_lo = max(lo, hi // 16)
        Du, Due, _ = fit_D(box, sysn, L, up_lo, hi, "sandbox")
        dim_rows[-1].update(D_sandbox_top=Du, D_sandbox_top_sem=Due, top_lo=up_lo)
        print(f"{sysn:6s} L={L:5d} n={n:2d} [{lo},{hi}]  D_box={Db:.5f}+-{Dbe:.5f}  "
              f"D_sandbox={Ds:.5f}+-{Dse:.5f}  top decade [{up_lo},{hi}] D_sandbox={Du:.5f}+-{Due:.5f}  "
              f"l_x(box,+-0.05)={lx_b:.1f}  l_x(sandbox)={lx_s:.1f}  every box full for l>={l_full}")
    dims = pd.DataFrame(dim_rows)
    dims.to_csv(os.path.join(FIG, f"{pre}dimension_table.csv"), index=False)
    # carpet on the generic (non 3^k) grid too, as a harder test of the method
    Dg, _, _ = fit_D(box, "CARPET", Lc, 3, 729, "box")
    print(f"CARPET generic-l grid box fit [3,729]: D={Dg:.4f}  (exact {D_CARPET:.4f})")
    print(f"exact: carpet {D_CARPET:.4f}, percolation {D_PERC:.4f}")

    print("\n== Empty-box probability P_empty(l), pooled over replicas ==")
    for sysn, L in [("BD2D", l) for l in L2] + [("RAND2D", Lbig), ("BD3D", max(L3)), ("RAND3D", max(L3))]:
        g = box[(box.system == sysn) & (box.L == L)].groupby("ell")[["n_boxes_occupied", "n_boxes_total"]].sum()
        pe = 1 - g.n_boxes_occupied / g.n_boxes_total
        print(f"{sysn} L={L}: " + "  ".join(f"l={e}:{v:.2e}" for e, v in pe.items() if e <= 24))

    print("\n== Local box-counting slope D_box(l) (mean +- SEM), BD2D vs RAND2D at L=%d ==" % Lbig)
    for sysn in ("BD2D", "RAND2D"):
        a = agg_slopes(sl, sysn, Lbig, "D_box")
        print(sysn, "  ".join(f"{m:.1f}:{v:.3f}" for m, v in zip(a.ell_mid, a["mean"]) if m < 40))
    print("== Local sandbox slope D_sandbox(l) ==")
    for sysn, L in (("BD2D", Lbig), ("RAND2D", Lbig), ("BD3D", max(L3)), ("RAND3D", max(L3))):
        a = agg_slopes(sl, sysn, L, "D_sandbox")
        print(sysn, L, "  ".join(f"{m:.1f}:{v:.3f}+-{e:.3f}" for m, v, e in zip(a.ell_mid, a["mean"], a["sem"])))

    # ---------------- 4. pores
    print("\n== Pores (empty components fully inside the bulk window), pooled ==")
    pore_rows = []
    for conn in (4, 8):
        for sysn, L in [("BD2D", l) for l in L2] + [("RAND2D", l) for l in L2]:
            g = S[(S.system == sysn) & (S.L == L)]
            v, c = pooled_hist(pores, sysn, L, conn, "size")
            m1, m2r = moments(v, c)
            s_star, _, win = exp_tail_fit(v, c)
            s_rep, s_rep_e = rep_tail_scales(pores, sysn, L, conn, "size")
            ve, ce = pooled_hist(pores, sysn, L, conn, "extent")
            e_star, _, _ = exp_tail_fit(ve, ce)
            vy, cy = pooled_hist(pores, sysn, L, conn, "extent_y")
            vx, cx = pooled_hist(pores, sysn, L, conn, "extent_x")
            ey_star, _, _ = exp_tail_fit(vy, cy)
            ex_star, _, _ = exp_tail_fit(vx, cx)
            area = (g.win_height * g.win_width).mean()
            row = dict(system=sysn, L=L, conn=conn, n_pores=c.sum(), mean_size=m1, s2_over_s=m2r,
                       s_star=s_star, s_star_rep=s_rep, s_star_rep_sem=s_rep_e, tail_window=win,
                       max_size_mean=g[f"pore{conn}_max_size"].mean(),
                       max_size_sem=sem(g[f"pore{conn}_max_size"]),
                       max_size_all=g[f"pore{conn}_max_size"].max(),
                       max_extent_mean=g[f"pore{conn}_max_extent"].mean(),
                       extent_star=e_star, extent_y_star=ey_star, extent_x_star=ex_star,
                       mean_extent_y=(vy * cy).sum() / cy.sum(), mean_extent_x=(vx * cx).sum() / cx.sum(),
                       frac_empty_edge=g[f"pore{conn}_frac_empty_edge"].mean(),
                       largest_edge=g[f"pore{conn}_largest_edge_component"].mean(),
                       window_area=area)
            pore_rows.append(row)
            print(f"conn={conn} {sysn:6s} L={L:5d}: <s>={m1:6.2f} <s^2>/<s>={m2r:7.1f}  "
                  f"s*(pooled tail)={s_star:6.1f} s*(per-rep)={s_rep:6.1f}+-{s_rep_e:4.1f}  "
                  f"max s={row['max_size_mean']:.0f}+-{row['max_size_sem']:.0f} (all {row['max_size_all']})  "
                  f"extent* y/x={ey_star:.1f}/{ex_star:.1f} mean ext y/x={row['mean_extent_y']:.2f}/"
                  f"{row['mean_extent_x']:.2f}  frac empty in edge comps={row['frac_empty_edge']:.3f} "
                  f"(largest edge comp {row['largest_edge']:.0f}, window area {area:.0f})")
    pd.DataFrame(pore_rows).to_csv(os.path.join(FIG, f"{pre}pore_table.csv"), index=False)
    print("\n== P(S >= s) at fixed s (4-conn.) -- L-independence of the distribution ==")
    for sysn in ("BD2D", "RAND2D"):
        for L in L2:
            v, c = pooled_hist(pores, sysn, L, 4, "size")
            sv, P = ccdf(v, c)
            vals = [P[np.searchsorted(sv, x)] if x <= sv.max() else 0.0 for x in (10, 30, 100, 300, 1000)]
            print(f"{sysn} L={L}: " + "  ".join(f"s={x}:{p:.2e}" for x, p in zip((10, 30, 100, 300, 1000), vals)))
    print("== tail shape (4-conn., pooled): local log-log slope -dlnP/dlns and far-tail exp scale ==")
    for sysn in ("BD2D", "RAND2D"):
        for L in L2[1:]:
            v, c = pooled_hist(pores, sysn, L, 4, "size")
            sv, P = ccdf(v, c)
            Pat = lambda x: P[min(np.searchsorted(sv, x), len(P) - 1)]
            pts = [x for x in (100, 300, 1000, 2000, 4000) if x <= sv.max()]
            slopes = [f"{a}-{b}:{np.log(Pat(a) / Pat(b)) / np.log(b / a):.2f}" for a, b in zip(pts[:-1], pts[1:])]
            far, _, fw = exp_tail_fit(v, c, p_hi=1e-4, p_lo=3e-7)
            print(f"{sysn} L={L}: log-log slopes {'  '.join(slopes)}   far-tail s* (P in [3e-7,1e-4]) = "
                  f"{far:.0f} over s in [{fw[0]:.0f},{fw[1]:.0f}]")
    print("== largest interior pore extent (mean over replicas, 4-conn.) ==")
    for sysn in ("BD2D", "RAND2D"):
        print(sysn, {L: round(S[(S.system == sysn) & (S.L == L)].pore4_max_extent.mean(), 1) for L in L2})

    # ================================================================ figures
    # ---------- main figure: (a) snapshot, (b) D(l), (c) pore CCDF
    snapL = 256 if 256 in L2 else min(L2)
    z = np.load(os.path.join(DATA, f"{pre}snapshot_bd2d_L{snapL}.npz"))
    H, W_ = z["shape"]
    occ = np.unpackbits(z["occ_packed"], axis=1)[:, :W_].astype(bool)
    h = z["h"]
    yy = np.arange(H)[:, None]
    img = np.zeros((H, W_), dtype=int)           # 0 pore, 1 particle, 2 vacuum
    img[occ] = 1
    img[(~occ) & (yy >= h[None, :])] = 2
    cmap = ListedColormap(["#ffffff", "#1c5cab", "#efeee9"])

    fig = plt.figure(figsize=(7.0, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.82, 1, 1], wspace=0.38)
    axa = fig.add_subplot(gs[0])
    axa.imshow(img, origin="lower", cmap=cmap, vmin=0, vmax=2, interpolation="nearest",
               extent=(0, W_, 0, H))
    for yv in (int(z["y_lo"]), int(z["y_hi"])):
        axa.axhline(yv, color=C_RAND, lw=0.9, ls="--")
    axa.text(W_ * 0.03, (int(z["y_lo"]) + int(z["y_hi"])) / 2, "bulk\nwindow", color=C_RAND,
             fontsize=7, va="center", ha="left",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
    axa.set_xlabel("x")
    axa.set_ylabel("height y")
    axa.set_title(f"(a) BD film, L = {snapL}", loc="left", fontsize=9, color=INK)

    axb = fig.add_subplot(gs[1])
    axb.axhline(2, color=MUTED, lw=0.8)
    axb.axhline(D_PERC, color=MUTED, lw=0.8, ls=":")
    series = [("BD2D", Lbig, "BD film, box count", C_BD[4096] if Lbig == 4096 else C_BD[1024], "o", "-", None),
              ("RAND2D", Lbig, "random, same density", C_RAND, "s", "--", None),
              ("PERC2D", Lp, "percolation cluster", C_PERC, "^", "-", None),
              ("CARPET", Lc, "Sierpinski carpet", C_CARPET, "D", "-", [1, 3, 9, 27, 81, 243, 729])]
    for sysn, L, lab, col, mk, ls, sub in series:
        a = agg_slopes(sl, sysn, L, "D_box", sub)
        if sysn == "PERC2D":
            a = a[a.ell_mid <= Lp // 8]
        axb.errorbar(a.ell_mid, a["mean"], yerr=a["sem"], color=col, marker=mk, ls=ls, lw=1.3,
                     ms=3.5, capsize=0, label=lab, mec="white", mew=0.5)

    a = agg_slopes(sl, "BD2D", Lbig, "D_sandbox")       # mass-radius slope of the same films
    axb.plot(a.ell_mid, a["mean"], color=series[0][3], marker="o", mfc="white", ls=":", lw=1.1,
             ms=3.2, label="BD film, sandbox mass")
    axb.set_xscale("log")
    axb.set_xlabel(r"box size $\ell$")
    axb.set_ylabel(r"local slope $D(\ell)$")
    axb.set_ylim(0.75, 2.12)
    axb.text(1.15, 2.025, "d = 2", color=INK2, fontsize=7, ha="left")
    axb.text(1300, D_PERC - 0.075, r"91/48", color=INK2, fontsize=7, ha="right")
    axb.legend(loc="lower right", handlelength=1.6, borderaxespad=0.2, fontsize=6.3)
    axb.set_title("(b) local dimension", loc="left", fontsize=9, color=INK)

    axc = fig.add_subplot(gs[2])
    for L in L2:
        v, c = pooled_hist(pores, "BD2D", L, 4, "size")
        s, P = ccdf(v, c)
        axc.plot(s, P, color=C_BD.get(L, "#3987e5"), lw=1.5, label=f"BD, L = {L}", drawstyle="steps-post")
    v, c = pooled_hist(pores, "RAND2D", Lbig, 4, "size")
    s, P = ccdf(v, c)
    axc.plot(s, P, color=C_RAND, lw=1.5, ls="--", label=f"random, L = {Lbig}", drawstyle="steps-post")
    v, c = pooled_hist(pores, "BD2D", Lbig, 4, "size")
    s_star, a0, win = exp_tail_fit(v, c)
    xs = np.linspace(win[0], win[1] * 1.6, 50)
    axc.plot(xs, np.exp(a0 - xs / s_star), color=INK, lw=0.9, ls=":",
             label=rf"$e^{{-s/s^*}}$, $s^*$={s_star:.0f}")
    axc.set_yscale("log")
    axc.set_xlabel("pore area s (sites)")
    axc.set_ylabel(r"$P(S \geq s)$")
    smax = max(pd.DataFrame(pore_rows).query("conn == 4").max_size_all.max(), 10)
    axc.set_xlim(0, smax * 1.02)
    axc.set_ylim(1e-7 if not args.quick else 1e-4, 1.5)
    axc.legend(loc="upper right", handlelength=1.6, fontsize=6.3, borderaxespad=0.2)
    axc.set_title("(c) pore sizes", loc="left", fontsize=9, color=INK)
    for ax in (axb, axc):
        ax.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    fig.savefig(os.path.join(FIG, f"{pre}fig_film_dimension.png"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, f"{pre}fig_film_dimension.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ---------- supplement 1: density profile and density vs L
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for L in L2:
        p = prof[(prof.system == "BD2D") & (prof.L == L)]
        yhi = int(S[(S.system == "BD2D") & (S.L == L)].y_hi.min())
        m = p[p.y < yhi].groupby("y").density.mean()
        bins = np.unique(np.round(np.logspace(0, np.log10(yhi), 30)).astype(int))
        yb = [np.sqrt(a * b) for a, b in zip(bins[:-1], bins[1:])]
        rb = [m[(m.index >= a) & (m.index < b)].mean() for a, b in zip(bins[:-1], bins[1:])]
        ax1.plot(yb, rb, color=C_BD.get(L, "#3987e5"), marker="o", ms=2.5, lw=1, label=f"L = {L}")
    yc, r, e, res = prof_fits["BD2D"]
    po, pe_, chi2, f = res["rho_inf + A y^-2/3"]
    yy_ = np.logspace(np.log10(yc.min()), np.log10(yc.max()), 100)
    ax1.plot(yy_, f(yy_, *po), color=INK, lw=0.9, ls=":",
             label=rf"$\rho_\infty + A\,y^{{-2/3}}$, $\rho_\infty$ = {po[0]:.4f}")
    ax1.axvline(cfg["Y_LO2"], color=MUTED, lw=0.7, ls="--")
    ax1.set_xscale("log")
    ax1.set_xlabel("height y")
    ax1.set_ylabel(r"row density $\rho(y)$")
    ax1.set_ylim(0.455, 0.61)
    ax1.legend(loc="upper right", fontsize=6.5)
    ax1.set_title("(a) 1+1D density profile", loc="left", fontsize=9)
    d2 = dens[dens.system == "BD2D"]
    ax2.errorbar(d2.L, d2.rho, yerr=d2.rho_sem, color=C_BD[1024], marker="o", ls="-", label="bulk window")
    ax2.errorbar(d2.L, d2.overall, yerr=d2.overall_sem, color=MUTED, marker="s", ls="--",
                 label=r"whole film, N/(L$\langle h\rangle$)")
    ax2.set_xscale("log", base=2)
    ax2.set_xlabel("L")
    ax2.set_ylabel("density")
    ax2.legend(loc="best")
    ax2.set_title("(b) 1+1D density vs L", loc="left", fontsize=9)
    for ax in (ax1, ax2):
        ax.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"{pre}density_profile_and_vs_L.png"), bbox_inches="tight")
    plt.close(fig)

    # ---------- supplement 2: slopes at every L, sandbox, 3D
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=False)
    ax = axs[0]
    for L in L2:
        a = agg_slopes(sl, "BD2D", L, "D_box")
        ax.errorbar(a.ell_mid, a["mean"], yerr=a["sem"], color=C_BD.get(L), marker="o", ms=3, label=f"BD L={L}")
    a = agg_slopes(sl, "RAND2D", Lbig, "D_box")
    ax.errorbar(a.ell_mid, a["mean"], yerr=a["sem"], color=C_RAND, marker="s", ms=3, ls="--", label="random")
    ax.set_title("(a) 2D box counting, all L", loc="left", fontsize=9)
    ax.set_ylabel(r"local slope")
    ax = axs[1]
    for sysn, L, col, mk, ls, lab in (("BD2D", Lbig, C_BD.get(Lbig), "o", "-", "BD"),
                                      ("RAND2D", Lbig, C_RAND, "s", "--", "random"),
                                      ("PERC2D", Lp, C_PERC, "^", "-", "percolation"),
                                      ("CARPET", Lc, C_CARPET, "D", "-", "carpet")):
        a = agg_slopes(sl, sysn, L, "D_sandbox")
        if sysn == "PERC2D":
            a = a[a.ell_mid <= Lp // 8]
        ax.errorbar(a.ell_mid, a["mean"], yerr=a["sem"], color=col, marker=mk, ms=3, ls=ls, label=lab)
    ax.axhline(D_PERC, color=MUTED, lw=0.8, ls=":")
    ax.set_title("(b) 2D sandbox mass", loc="left", fontsize=9)
    ax = axs[2]
    for sysn, col, mk, ls, lab in (("BD3D", C_BD[1024], "o", "-", "BD 2+1D"),
                                   ("RAND3D", C_RAND, "s", "--", "random 3D")):
        for col_name, mfc, suffix in (("D_box", col, "box"), ("D_sandbox", "white", "sandbox")):
            a = agg_slopes(sl, sysn, max(L3), col_name)
            ax.errorbar(a.ell_mid, a["mean"], yerr=a["sem"], color=col, marker=mk, ms=3.5, ls=ls,
                        mfc=mfc, label=f"{lab}, {suffix}")
    ax.axhline(3, color=MUTED, lw=0.8)
    ax.set_title(f"(c) 2+1D, L = {max(L3)}", loc="left", fontsize=9)
    for i, ax in enumerate(axs):
        ax.set_xscale("log")
        ax.set_xlabel(r"$\ell$")
        if i < 2:
            ax.axhline(2, color=MUTED, lw=0.8)
        ax.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"{pre}dimension_supplement.png"), bbox_inches="tight")
    plt.close(fig)

    # ---------- supplement 3: pore extents (vertical vs lateral) and 8-connectivity
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax = axs[0]
    for kind, ls in (("extent_y", "-"), ("extent_x", "--")):
        for L in L2:
            v, c = pooled_hist(pores, "BD2D", L, 4, kind)
            s, P = ccdf(v, c)
            ax.plot(s, P, color=C_BD.get(L), ls=ls, lw=1.2, drawstyle="steps-post",
                    label=f"L={L}, {'vertical' if kind == 'extent_y' else 'lateral'}")
    ax.set_yscale("log")
    ax.set_xlabel("pore extent (sites)")
    ax.set_ylabel(r"$P(\geq)$")
    ax.set_title("(a) BD pore extents (4-conn.)", loc="left", fontsize=9)
    ax.legend(fontsize=6, ncol=2)
    ax = axs[1]
    for L in L2:
        v, c = pooled_hist(pores, "BD2D", L, 8, "size")
        s, P = ccdf(v, c)
        ax.plot(s, P, color=C_BD.get(L), lw=1.4, drawstyle="steps-post", label=f"BD L={L}")
    ax.set_yscale("log")
    ax.set_xlabel("pore area s (8-connected empty sites)")
    ax.set_title("(b) BD pore areas, 8-conn.", loc="left", fontsize=9)
    ax.legend(fontsize=7)
    for ax in axs:
        ax.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"{pre}pore_supplement.png"), bbox_inches="tight")
    plt.close(fig)
    print("\nDone. figures in", FIG)


if __name__ == "__main__":
    main()
