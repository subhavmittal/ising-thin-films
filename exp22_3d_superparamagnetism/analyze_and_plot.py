"""
exp22 analysis: reads data/ only (never runs Monte Carlo), writes figures/ and
data/summary.json.

    python3 analyze_and_plot.py            # production data
    python3 analyze_and_plot.py --quick    # smoke-test data (quick_ prefix)

Figures
  loops_below_vs_above.png   replica-mean loops, L = 64, columns = theta,
                             rows = T, colours = ramp rate; field-SW equilibrium
                             m(B) overlaid where measured (T in eq_Ts)
  loop_area_vs_T.png         loop area vs T per rate (mean +/- SEM), T_B(rate)
                             marked; paired area(slow)/area(fast); Neel-Arrhenius
                             plot 1/T_B vs ln(rate) with linear fits
  coercivity_remanence.png   H_c(T) and M_r(T) per rate
  remanence_rate_sensitivity.png  M_r(T) at fastest/slowest ramp and the
                             paired ratio M_r(slow)/M_r(fast)
  size_check_L32_L64.png     area vs T for L = 32 and 64 (slowest/fastest rate)
  zfc_fc.png                 ZFC / FC m(T), both rates, ZFC peak and
                             irreversibility temperature marked
  eq_tanh_check.png          equilibrium m(B/T) (field-SW) vs the parameter-free
                             frozen-superspin prediction (1/N) sum s tanh(sB/T),
                             plus realisation-by-realisation residuals
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIGS = os.path.join(HERE, "figures")
AREA_THR = 0.05          # absolute loop-area threshold defining T_B(rate)
N_BOOT = 2000


def sem(x):
    x = np.asarray(x, dtype=float)
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def crossing_T(T, A, thr):
    """Lowest T at which A(T) drops below thr (linear interpolation between grid
    points). Returns (T_B, flag): flag 'edge_low' if A < thr already at T[0],
    'edge_high' if A never drops below thr on the grid."""
    T = np.asarray(T); A = np.asarray(A)
    below = np.flatnonzero(A < thr)
    if len(below) == 0:
        return np.nan, "edge_high"
    j = below[0]
    if j == 0:
        return T[0], "edge_low"
    a0, a1 = A[j - 1], A[j]
    return T[j - 1] + (T[j] - T[j - 1]) * (a0 - thr) / (a0 - a1), "ok"


def tb_with_boot(df, thr, rng):
    """T_B from the replica-mean area curve; bootstrap over replicas (paired
    across T because each replica's loops share one geometry)."""
    piv = df.pivot_table(index="replica", columns="T", values="area")
    T = piv.columns.values
    A = piv.values
    tb, flag = crossing_T(T, A.mean(axis=0), thr)
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, A.shape[0], A.shape[0])
        b, f = crossing_T(T, A[idx].mean(axis=0), thr)
        if f == "ok":
            boots.append(b)
    err = float(np.std(boots, ddof=1)) if len(boots) > 10 else np.nan
    return float(tb), err, flag


def quad_peak(T, y, ys):
    """exp6-style peak: argmax, flagged at the grid edge; refined by a quadratic
    through the three points around the max. Interior peak accepted only if its
    1-sigma lower bound clears the 1-sigma upper bound of both window ends."""
    T = np.asarray(T); y = np.asarray(y); ys = np.asarray(ys)
    i = int(np.nanargmax(y))
    if i == 0 or i == len(y) - 1:
        return float(T[i]), "edge"
    c = np.polyfit(T[i - 1:i + 2], y[i - 1:i + 2], 2)
    tp = -c[1] / (2 * c[0]) if c[0] < 0 else T[i]
    ok = (y[i] - ys[i] > y[0] + ys[0]) and (y[i] - ys[i] > y[-1] + ys[-1])
    return float(tp), "ok" if ok else "unresolved"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    pre = "quick_" if args.quick else ""
    os.makedirs(FIGS, exist_ok=True)
    meta = json.load(open(os.path.join(DATA, f"{pre}metadata.json")))
    cfg = meta["cfg"]
    rng = np.random.default_rng(1)
    summary = dict(source=f"{pre}*.csv", area_threshold=AREA_THR)

    geo = pd.read_csv(os.path.join(DATA, f"{pre}geometry.csv"))
    loops = pd.read_csv(os.path.join(DATA, f"{pre}loops.csv"))
    eq = pd.read_csv(os.path.join(DATA, f"{pre}eq_mB.csv"))
    zf_path = os.path.join(DATA, f"{pre}zfc_fc.csv")
    zf = pd.read_csv(zf_path) if os.path.exists(zf_path) else pd.DataFrame()

    thetas = sorted(geo.theta.unique())
    Ls = sorted(geo.L.unique())
    Lmain = max(Ls)
    rates = sorted(loops.rate.unique())
    cmap = plt.get_cmap("viridis")
    rcol = {r: cmap(i / max(1, len(rates) - 1)) for i, r in enumerate(rates)}

    # ---------------------------------------------------------------- geometry
    g = geo.groupby(["L", "theta"]).agg(P=("P", "mean"), P_sem=("P", sem), S2=("S2_over_N", "mean"),
                                        Sp=("S_prime", "mean"), s_max=("s_max", "mean"),
                                        h=("mean_height", "mean"), n=("P", "size"))
    summary["geometry"] = {f"L={L} theta={th}": r.to_dict() for (L, th), r in g.iterrows()}
    print(g.to_string())

    def ptag(L, th):
        r = g.loc[(L, th)]
        return f"θ={th:g}, P={r.P:.2f}"

    # ---------------------------------------------------------------- T_B(rate)
    tb = {}
    for (L, th, rate), d in loops.groupby(["L", "theta", "rate"]):
        tb[(L, th, rate)] = tb_with_boot(d, AREA_THR, rng)
    summary["T_B_from_loop_area"] = {f"L={k[0]} theta={k[1]} rate={k[2]}": dict(T_B=v[0], err=v[1], flag=v[2])
                                     for k, v in tb.items()}
    print("\nT_B (area < %.2f):" % AREA_THR)
    for k, v in sorted(tb.items()):
        print(f"  L={k[0]} theta={k[1]} rate={k[2]}: T_B={v[0]:.3f} +/- {v[1]:.3f} [{v[2]}]")

    # ---------------------------------------------------------------- fig: loops
    curves = {}
    for f in glob.glob(os.path.join(DATA, f"{pre}curves", "loop_*.npz")):
        name = os.path.basename(f)[5:-4]                      # L64_th1.00_r00_rate4
        parts = name.split("_")
        L = int(parts[0][1:]); th = float(parts[1][2:]); rate = int(parts[3][4:])
        z = np.load(f)
        curves.setdefault((L, th, rate), []).append(z)
    show_T = [T for T in (0.2, 0.5, 0.8, 1.2) if T in cfg["loop_Ts"]] or cfg["loop_Ts"][:4]
    fig, axes = plt.subplots(len(show_T), len(thetas), figsize=(3.2 * len(thetas), 2.6 * len(show_T)),
                             sharex=True, sharey=True, squeeze=False)
    for j, th in enumerate(thetas):
        for i, T in enumerate(show_T):
            ax = axes[i, j]
            for rate in rates:
                cs = curves.get((Lmain, th, rate), [])
                if not cs:
                    continue
                k = int(np.argmin(np.abs(cs[0]["Ts"] - T)))
                Mu = np.mean([c["M_up"][k] for c in cs], axis=0)
                Md = np.mean([c["M_down"][k] for c in cs], axis=0)
                ax.plot(cs[0]["B_up"], Mu, color=rcol[rate], lw=1.2, label=f"{rate} sw/step")
                ax.plot(cs[0]["B_down"], Md, color=rcol[rate], lw=1.2)
            e = eq[(eq.L == Lmain) & (eq.theta == th) & np.isclose(eq["T"], T)]
            if len(e):
                ee = e.groupby("B")["m_sw"].mean()
                Bv = np.concatenate([-ee.index.values[::-1], ee.index.values])
                mv = np.concatenate([-ee.values[::-1], ee.values])
                ax.plot(Bv, mv, "k--", lw=1, label="equilibrium (field-SW)")
            if i == 0:
                ax.set_title(ptag(Lmain, th), fontsize=9)
            if j == 0:
                ax.set_ylabel(f"T={T:g}\nm")
            if i == len(show_T) - 1:
                ax.set_xlabel("B")
            ax.axhline(0, color="0.8", lw=0.5); ax.axvline(0, color="0.8", lw=0.5)
    axes[0, 0].legend(fontsize=6, loc="lower right")
    fig.suptitle(f"Hysteresis loops, local Metropolis, L={Lmain}, replica mean\n"
                 f"(BD percolation coverage θ_c = 1.615: θ < θ_c fragmented, θ > θ_c percolated)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, f"{pre}loops_below_vs_above.png"), dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- fig: area vs T
    fig, axes = plt.subplots(1, len(thetas) + 2, figsize=(3.4 * (len(thetas) + 2), 3.4), squeeze=False)
    axes = axes[0]
    for j, th in enumerate(thetas):
        ax = axes[j]
        for rate in rates:
            d = loops[(loops.L == Lmain) & (loops.theta == th) & (loops.rate == rate)]
            a = d.groupby("T")["area"].agg(["mean", sem])
            ax.errorbar(a.index, a["mean"], yerr=a["sem"], color=rcol[rate], marker="o", ms=3, lw=1,
                        label=f"{rate}")
            v = tb[(Lmain, th, rate)]
            if v[2] == "ok":
                ax.axvline(v[0], color=rcol[rate], ls=":", lw=1)
        ax.axhline(AREA_THR, color="0.5", ls="--", lw=0.8)
        ax.set_yscale("log"); ax.set_ylim(1e-3, 6)
        ax.set_xlabel("T"); ax.set_title(ptag(Lmain, th), fontsize=9)
        if j == 0:
            ax.set_ylabel("loop area"); ax.legend(title="sweeps/step", fontsize=7)
    # rate sensitivity: area(slowest) / area(fastest), per replica then mean +/- SEM (paired)
    ax = axes[-2]
    summary["rate_sensitivity"] = {}
    for th in thetas:
        d = loops[(loops.L == Lmain) & (loops.theta == th)]
        slow = d[d.rate == rates[-1]].pivot_table(index="replica", columns="T", values="area")
        fast = d[d.rate == rates[0]].pivot_table(index="replica", columns="T", values="area")
        ok = fast.mean(axis=0) > 2 * AREA_THR
        ratio = (slow / fast).loc[:, ok].dropna(how="any")     # replicas that have both rates
        ax.errorbar(ratio.columns, ratio.mean(axis=0), yerr=ratio.std(axis=0, ddof=1) / np.sqrt(len(ratio)),
                    marker="o", ms=3, label=f"θ={th:g}")
        summary["rate_sensitivity"][f"L={Lmain} theta={th}"] = {f"{T:g}": float(v) for T, v in
                                                               ratio.mean(axis=0).items()}
    ax.set_xlabel("T"); ax.set_ylabel(f"area({rates[-1]}) / area({rates[0]})")
    ax.set_ylim(0, 1); ax.legend(fontsize=7)
    ax.set_title("rate sensitivity (1 = rate independent)", fontsize=9)
    # Neel-Arrhenius: blocking when tau0 exp(E/T_B) ~ observation time ∝ rate,
    # i.e. 1/T_B = a + b ln(rate), E = 1/b. Weighted LSQ on 1/T_B (bootstrap
    # errors propagated); a quadratic term tests for curvature.
    ax = axes[-1]
    summary["arrhenius"] = {}
    lnR_lab = np.log([1e9, 1e12, 1e14])          # lab-like sweeps per field step (see README)
    for k, th in enumerate(thetas):
        x, y, ye = [], [], []
        for rate in rates:
            v = tb[(Lmain, th, rate)]
            if v[2] == "ok" and np.isfinite(v[1]) and v[1] > 0:
                x.append(np.log(rate)); y.append(1.0 / v[0]); ye.append(v[1] / v[0] ** 2)
        x, y, ye = map(np.array, (x, y, ye))
        if len(x) < 3:
            continue
        line = ax.errorbar(x, y, yerr=ye, fmt="o", ms=4, label=f"θ={th:g}")
        w = 1.0 / ye
        (b, a_), cov = np.polyfit(x, y, 1, w=w, cov="unscaled")
        chi2 = float(np.sum(((y - (a_ + b * x)) / ye) ** 2))
        xx = np.linspace(x.min(), x.max(), 50)
        ax.plot(xx, a_ + b * xx, "-", color=line[0].get_color(), lw=0.8)
        res = dict(a=a_, b=b, b_err=float(np.sqrt(cov[0, 0])), E=1.0 / b, E_err=float(np.sqrt(cov[0, 0])) / b ** 2,
                   chi2=chi2, dof=len(x) - 2)
        if len(x) >= 4:
            c, cq = np.polyfit(x, y, 2, w=w, cov="unscaled")
            res.update(quad_c2=float(c[0]), quad_c2_err=float(np.sqrt(cq[0, 0])))
        res["T_B_extrapolated"] = {f"rate=1e{int(round(l / np.log(10)))}": float(1.0 / (a_ + b * l)) for l in lnR_lab}
        summary["arrhenius"][f"L={Lmain} theta={th}"] = res
        print(f"Arrhenius L={Lmain} theta={th}: E={res['E']:.2f}+/-{res['E_err']:.2f}, a={a_:.3f}, "
              f"chi2/dof={chi2:.1f}/{len(x) - 2}, c2={res.get('quad_c2', np.nan):+.4f}+/-{res.get('quad_c2_err', np.nan):.4f}, "
              f"T_B(1e9,1e12,1e14)=" + ", ".join(f"{v:.3f}" for v in res["T_B_extrapolated"].values()))
    ax.set_xlabel("ln(sweeps per field step)"); ax.set_ylabel(f"1 / T_B   (area < {AREA_THR})")
    ax.legend(fontsize=7); ax.set_title("Néel–Arrhenius plot (lines: linear fits)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, f"{pre}loop_area_vs_T.png"), dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- fig: remanence vs rate
    rs_, rf_ = rates[-1], rates[0]
    tcolors = {th: plt.get_cmap("tab10")(i) for i, th in enumerate(thetas)}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    summary["remanence_ratio"] = {}
    for th in thetas:
        d = loops[(loops.L == Lmain) & (loops.theta == th)]
        for rate, ls in ((rf_, "--"), (rs_, "-")):
            a = d[d.rate == rate].groupby("T")["Mr"].agg(["mean", sem])
            axes[0].errorbar(a.index, a["mean"], yerr=a["sem"], color=tcolors[th], ls=ls, marker="o", ms=2.5, lw=1,
                             label=f"θ={th:g}, {rate} sw/step")
        S = d[d.rate == rs_].pivot_table(index="replica", columns="T", values="Mr")
        F = d[d.rate == rf_].pivot_table(index="replica", columns="T", values="Mr")
        R = (S / F).dropna(how="any")
        R = R.loc[:, F.mean(axis=0) > 0.05]
        axes[1].errorbar(R.columns, R.mean(axis=0), yerr=R.std(axis=0, ddof=1) / np.sqrt(len(R)), color=tcolors[th],
                         marker="o", ms=3, lw=1, label=f"θ={th:g} ({len(R)} films)")
        summary["remanence_ratio"][f"L={Lmain} theta={th} {rs_}/{rf_}"] = {
            f"{T:g}": [float(R[T].mean()), float(R[T].std(ddof=1) / np.sqrt(len(R)))] for T in R.columns}
    axes[0].set_xlabel("T"); axes[0].set_ylabel("remanence M_r"); axes[0].legend(fontsize=6, ncol=2)
    axes[0].set_title(f"M_r at the fastest (dashed) and slowest (solid) ramp, L={Lmain}", fontsize=9)
    axes[1].set_xlabel("T"); axes[1].set_ylabel(f"M_r({rs_}) / M_r({rf_})  (paired)")
    axes[1].set_ylim(0, 1.05); axes[1].axhline(1, color="0.7", lw=0.6); axes[1].legend(fontsize=7)
    axes[1].set_title("rate sensitivity of the remanence (1 = rate independent)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, f"{pre}remanence_rate_sensitivity.png"), dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- fig: Hc, Mr
    fig, axes = plt.subplots(2, len(thetas), figsize=(3.2 * len(thetas), 5.6), sharey="row", squeeze=False)
    for j, th in enumerate(thetas):
        for rate in rates:
            d = loops[(loops.L == Lmain) & (loops.theta == th) & (loops.rate == rate)]
            for i, col in enumerate(("Hc", "Mr")):
                a = d.groupby("T")[col].agg(["mean", sem])
                axes[i, j].errorbar(a.index, a["mean"], yerr=a["sem"], color=rcol[rate], marker="o", ms=3,
                                    lw=1, label=f"{rate}")
        axes[0, j].set_title(ptag(Lmain, th), fontsize=9)
        axes[1, j].set_xlabel("T")
    axes[0, 0].set_ylabel("coercive field H_c"); axes[1, 0].set_ylabel("remanence M_r")
    axes[0, 0].legend(title="sweeps/step", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, f"{pre}coercivity_remanence.png"), dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- fig: size check
    if len(Ls) > 1:
        fig, axes = plt.subplots(1, len(thetas), figsize=(3.2 * len(thetas), 3.2), sharey=True, squeeze=False)
        for j, th in enumerate(thetas):
            ax = axes[0, j]
            common = sorted(set.intersection(*[set(loops[loops.L == L].rate.unique()) for L in Ls]))
            for rate in (common[0], common[-1]):
                for L, ls in zip(Ls, ("--", "-")):
                    d = loops[(loops.L == L) & (loops.theta == th) & (loops.rate == rate)]
                    a = d.groupby("T")["area"].agg(["mean", sem])
                    ax.errorbar(a.index, a["mean"], yerr=a["sem"], color=rcol[rate], ls=ls, marker="o", ms=2.5,
                                lw=1, label=f"L={L}, {rate} sw/step")
            ax.set_yscale("log"); ax.set_ylim(1e-3, 6); ax.set_xlabel("T")
            ax.set_title(f"θ={th:g}", fontsize=9)
        axes[0, 0].set_ylabel("loop area"); axes[0, 0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, f"{pre}size_check_L32_L64.png"), dpi=150)
        plt.close(fig)

    # ---------------------------------------------------------------- fig: ZFC/FC
    if len(zf):
        zrates = sorted(zf.rate.unique())
        Lz = max(zf.L.unique())
        fig, axes = plt.subplots(1, len(thetas), figsize=(3.3 * len(thetas), 3.3), squeeze=False)
        summary["zfc_fc"] = {}
        for j, th in enumerate(thetas):
            ax = axes[0, j]
            for rate, ls in zip(zrates, ("--", "-")):
                d = zf[(zf.L == Lz) & (zf.theta == th) & (zf.rate == rate)]
                # per replica: mean over thermal histories, then mean +/- SEM over replicas
                per = d.groupby(["replica", "T"])[["m_zfc_avg", "m_fc_avg"]].mean().reset_index()
                z = per.groupby("T")["m_zfc_avg"].agg(["mean", sem])
                f = per.groupby("T")["m_fc_avg"].agg(["mean", sem])
                dif = per.assign(d=per.m_fc_avg - per.m_zfc_avg).groupby("T")["d"].agg(["mean", sem])
                ax.errorbar(z.index, z["mean"], yerr=z["sem"], color="tab:blue", ls=ls, lw=1,
                            label=f"ZFC {rate}/step")
                ax.errorbar(f.index, f["mean"], yerr=f["sem"], color="tab:red", ls=ls, lw=1,
                            label=f"FC {rate}/step")
                tp, flag = quad_peak(z.index.values, z["mean"].values, z["sem"].values)
                sig = dif["mean"].values > 2 * dif["sem"].values
                Tv = dif.index.values
                # irreversibility: highest T at which FC - ZFC is still > 2 SEM
                T_irr = float(Tv[np.flatnonzero(sig)[-1]]) if sig.any() else np.nan
                if flag == "ok":
                    ax.axvline(tp, color="tab:blue", ls=ls, lw=0.7)
                summary["zfc_fc"][f"L={Lz} theta={th} rate={rate}"] = dict(T_zfc_peak=tp, peak_flag=flag,
                                                                            T_irr=T_irr)
                print(f"ZFC/FC L={Lz} theta={th} rate={rate}: ZFC peak T={tp:.3f} [{flag}], T_irr={T_irr:.3f}")
            ax.set_xlabel("T"); ax.set_title(ptag(Lz, th), fontsize=9)
            if j == 0:
                ax.set_ylabel(f"m (B = {cfg['B_small']})"); ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, f"{pre}zfc_fc.png"), dpi=150)
        plt.close(fig)

    # ---------------------------------------------------------------- fig: tanh check
    eqT = sorted(eq["T"].unique())
    tcol = {T: plt.get_cmap("plasma")(i / max(1, len(eqT) - 1) * 0.85) for i, T in enumerate(eqT)}
    fig, axes = plt.subplots(2, len(thetas), figsize=(3.3 * len(thetas), 6.2), squeeze=False)
    summary["eq_tanh"] = {}
    for j, th in enumerate(thetas):
        e = eq[(eq.L == Lmain) & (eq.theta == th)].copy()
        e["res"] = e.m_sw - e.m_tanh
        e["z"] = e.res / e.m_sem.where(e.m_sem > 0, np.nan)
        for T in eqT:
            d = e[np.isclose(e["T"], T)]
            a = d.groupby("B_over_T")[["m_sw", "m_tanh", "res"]].agg(["mean", sem])
            x = a.index.values
            axes[0, j].errorbar(x, a[("m_sw", "mean")], yerr=a[("m_sw", "sem")], fmt="o", ms=3, color=tcol[T],
                                label=f"T={T:g}")
            axes[0, j].plot(x, a[("m_tanh", "mean")], "-", color=tcol[T], lw=0.8)
            axes[1, j].errorbar(x, a[("res", "mean")], yerr=a[("res", "sem")], fmt="o-", ms=3, lw=0.8,
                                color=tcol[T])
            summary["eq_tanh"][f"L={Lmain} theta={th} T={T:g}"] = dict(
                max_abs_res=float(np.max(np.abs(d.res))), mean_abs_res=float(np.mean(np.abs(d.res))),
                max_abs_z=float(np.nanmax(np.abs(d.z))), median_abs_z=float(np.nanmedian(np.abs(d.z))),
                n=int(len(d)))
        for i in (0, 1):
            axes[i, j].set_xscale("log")
        axes[1, j].axhline(0, color="0.5", lw=0.6)
        axes[0, j].set_title(ptag(Lmain, th), fontsize=9)
        axes[1, j].set_xlabel("B / T")
    axes[0, 0].set_ylabel("m  (points: field-SW, lines: Σ s tanh(sB/T)/N)")
    axes[1, 0].set_ylabel("m_SW − m_tanh (same geometry)")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, f"{pre}eq_tanh_check.png"), dpi=150)
    plt.close(fig)
    for k, v in summary["eq_tanh"].items():
        print(f"tanh check {k}: max|res|={v['max_abs_res']:.4f} mean|res|={v['mean_abs_res']:.4f} "
              f"max|z|={v['max_abs_z']:.1f} median|z|={v['median_abs_z']:.2f}")

    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        return o

    json.dump(conv(summary), open(os.path.join(DATA, f"{pre}summary.json"), "w"), indent=2)
    print(f"Done. figures in {FIGS}, summary in data/{pre}summary.json")


if __name__ == "__main__":
    main()
