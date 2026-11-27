"""
Experiment 21 analysis: reads data/ only (never runs MC), writes figures/.

  loops_overview.png        replica-mean loops, rows = L, columns = T/T_c,
                            all ramp rates overlaid (light = fast, dark = slow)
  loops_below_vs_above.png  largest L: 0.7 T_c vs 1.2 T_c, all rates overlaid
  area_vs_rate.png          loop area vs sweeps_per_step (log-log), one panel
                            per T, one curve per L, mean +/- SEM over replicas;
                            dashed guide = slope -1 (linear-response decay)
  area_vs_L_slowest.png     area and coercive field vs L at the slowest rate,
                            one curve per T
  decay_slope.png           local slope d ln(area)/d ln(sweeps_per_step)
                            between the two slowest rates, vs T/T_c, per L
  local_slope_vs_rate.png   local slope between consecutive rates vs rate,
                            one panel per L, one curve per T (curvature of
                            log area vs log rate: flattening vs steepening)
  hc_mr_vs_rate.png         coercive field and remanence vs rate, largest L
  relaxation_probe.png      zero-field m(t) from saturation (if
                            data/relaxation_probe.npz exists)
  clean_reference.png       exp8-protocol clean 1D/2D loop area vs rate (if
                            data/clean_reference_loops.csv exists)
  summary_table.csv         mean/SEM of every observable per (L, T, rate)
  local_slopes.csv          local slopes with propagated SEM

Usage: python3 analyze_and_plot.py [--quick]   (--quick reads data/quick,
writes figures/quick)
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

# palette (dataviz reference instance): ink, grid, categorical slots for L,
# one-hue ordinal ramp for ramp rate, blue<->red diverging for T around T_c
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
L_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
L_MARKERS = ["o", "s", "^", "D"]
RATE_RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#256abf", "#184f95", "#0d366b", "#081f40"]
T_COLOURS = {0.5: "#104281", 0.7: "#2a78d6", 0.85: "#6da7ec", 1.0: "#6b6a66",
             1.2: "#e66767", 1.5: "#a32a29"}


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)


def t_colour(f):
    return T_COLOURS.get(round(f, 2), INK2)


def load(data_dir):
    df = pd.read_csv(os.path.join(data_dir, "raw_results_study21.csv"))
    with open(os.path.join(data_dir, "metadata_study21.json")) as f:
        meta = json.load(f)
    return df, meta


def summarise(df):
    obs = ["area", "Hc", "Hc_up", "Hc_down", "Mr", "closure_top", "giant_frac", "N_spins", "height"]
    g = df.groupby(["L", "T_over_Tc", "sweeps_per_step"])
    mean = g[obs].mean()
    sem = g[obs].sem()
    n = g.size().rename("n_rep")
    out = mean.join(sem, rsuffix="_sem").join(n).reset_index()
    return out


def mean_loops(loop_dir, L, rate):
    files = sorted(glob.glob(os.path.join(loop_dir, f"loops_L{L}_spp{rate}_rep*.npz")))
    if not files:
        return None
    d0 = np.load(files[0])
    Mu = np.mean([np.load(f)["M_up"] for f in files], axis=0)
    Md = np.mean([np.load(f)["M_down"] for f in files], axis=0)
    return d0["B_up"], Mu, d0["B_down"], Md, d0["T_over_Tc"], len(files)


def rate_colours(rates):
    idx = np.linspace(0, len(RATE_RAMP) - 1, len(rates)).round().astype(int)
    return {r: RATE_RAMP[i] for r, i in zip(rates, idx)}


def fig_loops_overview(loop_dir, Ls, Tf, rates, out):
    rc = rate_colours(rates)
    fig, axes = plt.subplots(len(Ls), len(Tf), figsize=(2.6 * len(Tf), 2.4 * len(Ls)),
                             sharex=True, sharey=True, squeeze=False)
    for i, L in enumerate(Ls):
        for rate in rates:
            res = mean_loops(loop_dir, L, rate)
            if res is None:
                continue
            Bu, Mu, Bd, Md, tf, nrep = res
            for j, f in enumerate(Tf):
                k = int(np.argmin(np.abs(tf - f)))
                ax = axes[i, j]
                ax.plot(np.r_[Bu, Bd], np.r_[Mu[k], Md[k]], color=rc[rate], lw=1.4,
                        label=f"{rate}" if (i == 0 and j == 0) else None)
        for j, f in enumerate(Tf):
            ax = axes[i, j]
            style(ax)
            if i == 0:
                ax.set_title(f"T = {f:g} T$_c$", color=INK, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"L = {L}\nm per spin", color=INK)
            if i == len(Ls) - 1:
                ax.set_xlabel("B", color=INK)
    fig.legend(title="sweeps per field step", loc="upper center", ncol=len(rates),
               frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Replica-mean hysteresis loops of the porous r = 0.3 film", y=1.06, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_loops_two(loop_dir, L, rates, f_lo, f_hi, out):
    rc = rate_colours(rates)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for rate in rates:
        res = mean_loops(loop_dir, L, rate)
        if res is None:
            continue
        Bu, Mu, Bd, Md, tf, nrep = res
        for ax, f in zip(axes, (f_lo, f_hi)):
            k = int(np.argmin(np.abs(tf - f)))
            ax.plot(np.r_[Bu, Bd], np.r_[Mu[k], Md[k]], color=rc[rate], lw=1.8,
                    label=f"{rate}" if ax is axes[0] else None)
    for ax, f in zip(axes, (f_lo, f_hi)):
        style(ax)
        ax.set_title(f"T = {f:g} T$_c$ ({'below' if f < 1 else 'above'} T$_c$), L = {L}", color=INK)
        ax.set_xlabel("B", color=INK)
        ax.set_xlim(-2.0, 2.0)
    axes[0].set_ylabel("m per spin (replica mean)", color=INK)
    axes[0].legend(title="sweeps/step", frameon=False, fontsize=8, title_fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_area_vs_rate(summ, Ls, Tf, out):
    n = len(Tf)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow), sharex=True, squeeze=False)
    for j, f in enumerate(Tf):
        ax = axes.flat[j]
        for i, L in enumerate(Ls):
            s = summ[(summ.L == L) & np.isclose(summ.T_over_Tc, f)].sort_values("sweeps_per_step")
            if s.empty:
                continue
            ax.errorbar(s.sweeps_per_step, s.area, yerr=s.area_sem, color=L_COLOURS[i % 4],
                        marker=L_MARKERS[i % 4], ms=5, lw=1.8, capsize=2, label=f"L = {L}")
        # slope -1 guide anchored at the first rate of the largest L
        s = summ[(summ.L == Ls[-1]) & np.isclose(summ.T_over_Tc, f)].sort_values("sweeps_per_step")
        if len(s) > 1:
            x = np.array(s.sweeps_per_step, dtype=float)
            y0 = float(s.area.iloc[0])
            ax.plot(x, y0 * x[0] / x, ls="--", color=INK2, lw=1, label="slope -1")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        rr = sorted(summ.sweeps_per_step.unique())
        ax.set_xticks(rr)
        ax.set_xticklabels([str(r) for r in rr], fontsize=8)
        ax.minorticks_off()
        style(ax)
        ax.set_title(f"T = {f:g} T$_c$", color=INK)
        if j % ncol == 0:
            ax.set_ylabel("loop area", color=INK)
        if j >= n - ncol:
            ax.set_xlabel("sweeps per field step (slower ramp →)", color=INK)
        if j == 0:
            ax.legend(frameon=False, fontsize=8)
    for k in range(n, nrow * ncol):
        axes.flat[k].set_visible(False)
    fig.suptitle("Loop area vs ramp rate (mean ± SEM over geometries)", color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_area_vs_L(summ, Ls, Tf, rate, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for f in Tf:
        s = summ[np.isclose(summ.T_over_Tc, f) & (summ.sweeps_per_step == rate)].sort_values("L")
        if s.empty:
            continue
        axes[0].errorbar(s.L, s.area, yerr=s.area_sem, color=t_colour(f), marker="o", ms=5,
                         lw=1.8, capsize=2, label=f"{f:g} T$_c$")
        axes[1].errorbar(s.L, s.Hc, yerr=s.Hc_sem, color=t_colour(f), marker="o", ms=5,
                         lw=1.8, capsize=2)
    for ax, lab in zip(axes, ("loop area", "coercive field H$_c$")):
        style(ax)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(Ls)
        ax.set_xticklabels([str(L) for L in Ls])
        ax.set_xlabel("L", color=INK)
        ax.set_ylabel(lab, color=INK)
    axes[1].legend(*axes[0].get_legend_handles_labels(), title="T", frameon=False, fontsize=8,
                   title_fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle(f"Size dependence at the slowest ramp ({rate} sweeps per field step)", color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def decay_slopes(summ, Ls, Tf, rates):
    r1, r2 = rates[-2], rates[-1]
    rows = []
    for L in Ls:
        for f in Tf:
            s = summ[(summ.L == L) & np.isclose(summ.T_over_Tc, f)].set_index("sweeps_per_step")
            if r1 not in s.index or r2 not in s.index:
                continue
            a1, a2 = s.loc[r1, "area"], s.loc[r2, "area"]
            e1, e2 = s.loc[r1, "area_sem"], s.loc[r2, "area_sem"]
            slope = np.log(a2 / a1) / np.log(r2 / r1)
            err = np.hypot(e1 / a1, e2 / a2) / np.log(r2 / r1)
            rows.append(dict(L=L, T_over_Tc=f, rate_1=r1, rate_2=r2, slope=slope, slope_err=err))
    return pd.DataFrame(rows)


def fig_decay_slope(sl, Ls, out):
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    for i, L in enumerate(Ls):
        s = sl[sl.L == L].sort_values("T_over_Tc")
        if s.empty:
            continue
        ax.errorbar(s.T_over_Tc, s.slope, yerr=s.slope_err, color=L_COLOURS[i % 4],
                    marker=L_MARKERS[i % 4], ms=5, lw=1.8, capsize=2, label=f"L = {L}")
    ax.axhline(-1, ls="--", color=INK2, lw=1)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(1, ls=":", color=INK2, lw=1)
    style(ax)
    ax.set_xlabel("T / T$_c$", color=INK)
    ax.set_ylabel("d ln(area) / d ln(sweeps/step)", color=INK)
    if not sl.empty:
        ax.set_title(f"Decay slope between {int(sl.rate_1.iloc[0])} and {int(sl.rate_2.iloc[0])} sweeps/step",
                     color=INK)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def local_slopes(summ, Ls, Tf, rates):
    rows = []
    for L in Ls:
        for f in Tf:
            s = summ[(summ.L == L) & np.isclose(summ.T_over_Tc, f)].set_index("sweeps_per_step")
            for r1, r2 in zip(rates[:-1], rates[1:]):
                if r1 not in s.index or r2 not in s.index:
                    continue
                a1, a2 = s.loc[r1, "area"], s.loc[r2, "area"]
                e1, e2 = s.loc[r1, "area_sem"], s.loc[r2, "area_sem"]
                rows.append(dict(L=L, T_over_Tc=f, rate_1=r1, rate_2=r2,
                                 rate_mid=float(np.sqrt(r1 * r2)),
                                 slope=np.log(a2 / a1) / np.log(r2 / r1),
                                 slope_err=np.hypot(e1 / a1, e2 / a2) / np.log(r2 / r1)))
    return pd.DataFrame(rows)


def fig_local_slope(ls, Ls, Tf, out):
    fig, axes = plt.subplots(1, len(Ls), figsize=(4.2 * len(Ls), 3.8), sharey=True, squeeze=False)
    for ax, L in zip(axes[0], Ls):
        for f in Tf:
            s = ls[(ls.L == L) & np.isclose(ls.T_over_Tc, f)].sort_values("rate_mid")
            ax.errorbar(s.rate_mid, s.slope, yerr=s.slope_err, color=t_colour(f), marker="o",
                        ms=4.5, lw=1.8, capsize=2, label=f"{f:g} T$_c$")
        ax.axhline(-1, ls="--", color=INK2, lw=1)
        ax.set_xscale("log", base=2)
        style(ax)
        ax.set_title(f"L = {L}", color=INK)
        ax.set_xlabel("sweeps per field step (pair midpoint)", color=INK)
    axes[0, 0].set_ylabel("local slope d ln(area) / d ln(sweeps/step)", color=INK)
    axes[0, -1].legend(title="T", frameon=False, fontsize=8, title_fontsize=8,
                       loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Local decay slope of the loop area between consecutive ramp rates", color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_hc_mr(summ, L, Tf, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for f in Tf:
        s = summ[(summ.L == L) & np.isclose(summ.T_over_Tc, f)].sort_values("sweeps_per_step")
        axes[0].errorbar(s.sweeps_per_step, s.Hc, yerr=s.Hc_sem, color=t_colour(f), marker="o",
                         ms=4.5, lw=1.8, capsize=2, label=f"{f:g} T$_c$")
        axes[1].errorbar(s.sweeps_per_step, s.Mr, yerr=s.Mr_sem, color=t_colour(f), marker="o",
                         ms=4.5, lw=1.8, capsize=2)
    axes[0].set_yscale("log")
    for ax, lab in zip(axes, ("coercive field H$_c$", "remanence M$_r$")):
        ax.set_xscale("log", base=2)
        style(ax)
        ax.set_xlabel("sweeps per field step", color=INK)
        ax.set_ylabel(lab, color=INK)
    axes[1].legend(*axes[0].get_legend_handles_labels(), title="T", frameon=False, fontsize=8,
                   title_fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle(f"Coercive field and remanence vs ramp rate, L = {L}", color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_relaxation(path, out):
    d = np.load(path)
    t, m, tf = d["t"], d["m"], d["T_over_Tc"]
    mean = m.mean(axis=0)
    sem = m.std(axis=0, ddof=1) / np.sqrt(m.shape[0])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, f in enumerate(tf):
        ax.plot(t, mean[i], color=t_colour(f), lw=1.8, label=f"{f:g} T$_c$")
        ax.fill_between(t, mean[i] - sem[i], mean[i] + sem[i], color=t_colour(f), alpha=0.2, lw=0)
    ax.set_xscale("log")
    style(ax)
    ax.set_xlabel("Metropolis sweeps at B = 0 (start all +1)", color=INK)
    ax.set_ylabel("m per spin", color=INK)
    ax.set_title(f"Zero-field relaxation, L = {int(d['L'])}, {m.shape[0]} geometries", color=INK)
    ax.legend(title="T", frameon=False, fontsize=8, title_fontsize=8, loc="center left",
              bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("\nZero-field relaxation: m(t) replica mean")
    for k in [np.searchsorted(t, x) for x in (100, 1000, 4096, 10000, t[-1])]:
        k = min(k, len(t) - 1)
        print(f"  t={t[k]:6d}: " + " ".join(f"{f:g}Tc={mean[i, k]:+.3f}+/-{sem[i, k]:.3f}"
                                         for i, f in enumerate(tf)))


def fig_clean_reference(path, out):
    d = pd.read_csv(path)
    g = d.groupby(["dim", "T", "sweeps_per_step"]).area
    s = g.mean().to_frame("area").join(g.sem().rename("area_sem")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    cols = {1: ["#104281", "#6b6a66", "#a32a29"], 2: ["#104281", "#6b6a66", "#a32a29"]}
    for ax, dim in zip(axes, (1, 2)):
        for c, T in zip(cols[dim], sorted(s[s.dim == dim]["T"].unique())):
            q = s[(s.dim == dim) & (s["T"] == T)].sort_values("sweeps_per_step")
            ax.errorbar(q.sweeps_per_step, q.area, yerr=q.area_sem, color=c, marker="o", ms=4.5,
                        lw=1.8, capsize=2, label=f"T = {T:g}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        style(ax)
        ax.set_xlabel("sweeps per field step", color=INK)
        ax.set_ylabel("loop area", color=INK)
        ax.set_title("clean 1D ring, N = 200 (T$_c$ = 0)" if dim == 1 else
                     "clean 2D square, L = 40 (T$_c$ = 2.269)", color=INK)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Clean-lattice reference, exp8 protocol, 8 seeds (mean ± SEM); areas ≈ 0.02–0.04 are the thermal-noise floor", color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("\nClean reference (area mean +/- SEM):")
    print(s.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    data_dir = os.path.join(HERE, "data", "quick") if args.quick else os.path.join(HERE, "data")
    fig_dir = os.path.join(HERE, "figures", "quick") if args.quick else os.path.join(HERE, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    loop_dir = os.path.join(data_dir, "loops")

    df, meta = load(data_dir)
    Ls = sorted(df.L.unique())
    Tf = sorted(df.T_over_Tc.unique())
    rates = sorted(df.sweeps_per_step.unique())
    summ = summarise(df)
    summ.to_csv(os.path.join(fig_dir, "summary_table.csv"), index=False)

    # saturation check: the loop must be closed at +B_max for the area to mean anything
    worst = df.closure_top.max()
    print(f"max |M_up(B_max) - M_down(B_max)| over all loops = {worst:.4f}")
    nan_hc = df.Hc.isna().sum()
    print(f"loops without both coercive crossings: {nan_hc} of {len(df)}")

    fig_loops_overview(loop_dir, Ls, Tf, rates, os.path.join(fig_dir, "loops_overview.png"))
    lo = 0.7 if any(np.isclose(Tf, 0.7)) else Tf[0]
    hi = 1.2 if any(np.isclose(Tf, 1.2)) else Tf[-1]
    fig_loops_two(loop_dir, Ls[-1], rates, lo, hi, os.path.join(fig_dir, "loops_below_vs_above.png"))
    fig_area_vs_rate(summ, Ls, Tf, os.path.join(fig_dir, "area_vs_rate.png"))
    fig_area_vs_L(summ, Ls, Tf, rates[-1], os.path.join(fig_dir, "area_vs_L_slowest.png"))
    sl = decay_slopes(summ, Ls, Tf, rates)
    sl.to_csv(os.path.join(fig_dir, "decay_slopes.csv"), index=False)
    fig_decay_slope(sl, Ls, os.path.join(fig_dir, "decay_slope.png"))

    ls = local_slopes(summ, Ls, Tf, rates)
    ls.to_csv(os.path.join(fig_dir, "local_slopes.csv"), index=False)
    fig_local_slope(ls, Ls, Tf, os.path.join(fig_dir, "local_slope_vs_rate.png"))
    fig_hc_mr(summ, Ls[-1], Tf, os.path.join(fig_dir, "hc_mr_vs_rate.png"))
    relax = os.path.join(data_dir, "relaxation_probe.npz")
    if os.path.exists(relax):
        fig_relaxation(relax, os.path.join(fig_dir, "relaxation_probe.png"))
    clean = os.path.join(data_dir, "clean_reference_loops.csv")
    if os.path.exists(clean):
        fig_clean_reference(clean, os.path.join(fig_dir, "clean_reference.png"))

    pd.set_option("display.width", 200)
    print("\nArea mean +/- SEM at the slowest rate:")
    s = summ[summ.sweeps_per_step == rates[-1]][["L", "T_over_Tc", "area", "area_sem", "Hc", "Hc_sem", "Mr", "n_rep"]]
    print(s.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nDecay slopes:")
    print(sl.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nFigures written to {fig_dir}")


if __name__ == "__main__":
    main()
