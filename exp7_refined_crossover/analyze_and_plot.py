"""
Analysis & plotting for Experiment 7 (refined crossover-length study).

Reads:
  1. data/raw_results_study7.csv -- r=0.2, 0.3, 0.5 at L=128, 256, 512,
     30 replicas each, run fresh for this experiment.
  2. data/raw_results_replica_check_r0125.csv +
     data/raw_results_replica_check_r0125_L512.csv -- r=0.125 at
     L=128, 256, 512, 30 replicas each, REUSED UNCHANGED from exp6's
     high-replica follow-up (same seeds/T-grid, not rerun).

All four r values share the same T grid (20 points: 6 dense in
[0.02, 0.20] + 14 linear in [0.4, 3.0]) and the same 30-replica convention,
so they're directly comparable/poolable -- unlike exp6's main run, which
mixed 5-replica L<=128 data with a separately-bootstrapped high-replica
r=0.125 check.

Peak detection reuses exp6's quadratic_peak() unchanged (T_min guard +
statistical-significance guard -- see its docstring and
the project's experiment methodology for why both are needed).

New in this analysis: a Curie-tail fit (chi ~ C/T) using the six T<=0.20
points per (r, L), motivated by the finding (during this experiment's
setup, on r=0.125) that susceptibility keeps rising at T->0 even at L=256
and L=512 well past where the earlier low-T "divergence" (a rare-outlier
percolating-cluster artifact) had already collapsed away -- and that this
residual rise is almost exactly chi~1/T (Curie's law), consistent with a
small, roughly L-independent density of weakly-coupled/quasi-isolated
spins in the porous disordered geometry (paramagnetic defect response),
not any critical/transition physics. Fitting C = chi*T (averaged over the
low-T points, in log-log space) per (r, L) lets us check whether that
picture holds across the new r values too, and whether C is indeed
roughly L-independent (a density effect) as opposed to growing with L
(which would suggest a different mechanism).
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
FIG_DIR = os.path.join(HERE, "figures")

R_VALUES = [0.125, 0.2, 0.3, 0.5]
L_VALUES = [128, 256, 512]
T_MIN_RELIABLE = 0.5
CURIE_T_MAX = 0.20  # the six dense low-T grid points, see run_study.py's T_VALUES

DATA_FILES = [
    "raw_results_study7.csv",
    "raw_results_replica_check_r0125.csv",
    "raw_results_replica_check_r0125_L512.csv",
]


def load_csv(path):
    rows = []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append({
                "r": float(row["r"]),
                "L": int(row["L"]),
                "T": float(row["T"]),
                "avg_E": float(row["avg_E"]),
                "avg_M": float(row["avg_M"]),
                "specific_heat": float(row["specific_heat"]),
                "susceptibility": float(row["susceptibility"]),
            })
    return rows


def load_all_raw():
    rows = []
    for fname in DATA_FILES:
        path = os.path.join(DATA_DIR, fname)
        if os.path.exists(path):
            rows += load_csv(path)
    return rows


def aggregate(rows):
    groups = {}
    for row in rows:
        key = (round(row["r"], 10), row["L"], round(row["T"], 10))
        groups.setdefault(key, []).append(row)

    by_rL = {}
    for (r, L, T), items in groups.items():
        d = by_rL.setdefault((r, L), {})
        d.setdefault("T", []).append(T)
        for obs in ["avg_E", "avg_M", "specific_heat", "susceptibility"]:
            vals = np.array([it[obs] for it in items])
            mean = vals.mean()
            sem = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
            d.setdefault(obs + "_mean", []).append(mean)
            d.setdefault(obs + "_sem", []).append(sem)

    for key, d in by_rL.items():
        order = np.argsort(d["T"])
        for k in list(d.keys()):
            d[k] = np.array(d[k])[order]
    return by_rL


def quadratic_peak(T, y, sem, T_min=T_MIN_RELIABLE):
    """Unchanged from exp6 -- see exp6/analyze_and_plot.py's docstring and
    the project's experiment methodology for the two guards this implements
    (T_min exclusion + statistical-significance check against the boundary
    point)."""
    mask = T >= T_min
    T_r, y_r, sem_r = T[mask], y[mask], sem[mask]
    i = np.argmax(y_r)
    at_boundary = (i == 0) or (i == len(T_r) - 1)
    significant = (y_r[i] - sem_r[i]) > (y_r[0] + sem_r[0])
    is_edge = at_boundary or not significant
    lo, hi = max(0, i - 2), min(len(T_r), i + 3)
    if hi - lo < 3:
        return T_r[i], y_r[i], is_edge
    coeffs = np.polyfit(T_r[lo:hi], y_r[lo:hi], 2)
    if coeffs[0] >= 0:
        return T_r[i], y_r[i], is_edge
    t_peak = -coeffs[1] / (2 * coeffs[0])
    y_peak = np.polyval(coeffs, t_peak)
    return t_peak, y_peak, is_edge


def curie_tail_fit(T, chi, T_max=CURIE_T_MAX):
    """Fit chi ~ C/T using the low-T points (T<=T_max). Returns C from a
    log-log slope-fixed-at--1 fit (i.e. fits ln(chi) = ln(C) - ln(T), the
    exponent is NOT free -- Curie's law is the specific hypothesis being
    tested, not a generic power law) plus the free-exponent slope as a
    diagnostic of how close to exactly -1 the low-T data actually is."""
    mask = T <= T_max
    T_low, chi_low = T[mask], chi[mask]
    if len(T_low) < 3:
        return None
    ln_C = np.mean(np.log(chi_low) + np.log(T_low))
    C = np.exp(ln_C)
    slope_free, _ = np.polyfit(np.log(T_low), np.log(chi_low), 1)
    return C, slope_free


def bulk_observable_figure(by_rL, r, L_values, obs_key, ylabel, out_name, logy=False, logx=False):
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(L_values)))
    plt.figure(figsize=(7, 5))
    for L, c in zip(L_values, colors):
        if (r, L) not in by_rL:
            continue
        d = by_rL[(r, L)]
        plt.errorbar(d["T"], d[obs_key + "_mean"], yerr=d[obs_key + "_sem"], fmt="o-",
                     ms=3, lw=0.8, color=c, label=f"L={L}", alpha=0.8)
    if logy:
        plt.yscale("log")
    if logx:
        plt.xscale("log")
    plt.xlabel("Temperature T")
    plt.ylabel(ylabel)
    plt.title(f"r={r} (aspect ratio h/L): {ylabel} vs T (30 replicas)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def peak_scaling_figure(by_rL, r, L_values, obs_key, title_prefix, out_name):
    L_arr = np.array(L_values, dtype=float)
    T_star, Y_max, is_edge = [], [], []
    for L in L_values:
        d = by_rL[(r, L)]
        t_peak, y_peak, edge = quadratic_peak(d["T"], d[obs_key + "_mean"], d[obs_key + "_sem"])
        T_star.append(t_peak)
        Y_max.append(y_peak)
        is_edge.append(edge)
    T_star = np.array(T_star)
    Y_max = np.array(Y_max)
    edge_mask = np.array(is_edge)
    any_edge = edge_mask.any()

    clean = ~edge_mask
    if clean.sum() >= 2:
        L_fit, T_fit, Y_fit = L_arr[clean], T_star[clean], Y_max[clean]
        fit_note = "" if clean.all() else f" (fit uses only the {clean.sum()} non-edge L values)"
    else:
        L_fit, T_fit, Y_fit = L_arr, T_star, Y_max
        fit_note = ""

    slope_loc, intercept_loc = np.polyfit(1.0 / L_fit, T_fit, 1)
    slope_pow, ln_amp = np.polyfit(np.log(L_fit), np.log(np.clip(Y_fit, 1e-12, None)), 1)

    warn = f" [CAUTION: peak at T-grid edge for some L{fit_note}]" if any_edge else ""

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(1.0 / L_arr[~edge_mask], T_star[~edge_mask], "o", color="tab:blue", label="interior peak")
    if edge_mask.any():
        axes[0].plot(1.0 / L_arr[edge_mask], T_star[edge_mask], "x", color="red", ms=10,
                     label="EDGE (not a real peak)")
    x_fit = np.linspace(0, 1.0 / L_arr.min() * 1.1, 50)
    axes[0].plot(x_fit, intercept_loc + slope_loc * x_fit, "r--", alpha=0.5,
                 label=f"linear fit: T_c(fit)={intercept_loc:.4f}")
    axes[0].set_xlabel("1/L")
    axes[0].set_ylabel(f"T* ({title_prefix} peak location)")
    axes[0].set_title(f"r={r}: {title_prefix} peak location vs 1/L{warn}", fontsize=8)
    axes[0].legend(fontsize=7)

    axes[1].loglog(L_arr[~edge_mask], Y_max[~edge_mask], "o", color="tab:blue", label=f"interior {title_prefix}_max(L)")
    if edge_mask.any():
        axes[1].loglog(L_arr[edge_mask], Y_max[edge_mask], "x", color="red", ms=10,
                       label="EDGE (not a real peak)")
    L_fine = np.linspace(L_arr.min(), L_arr.max(), 50)
    axes[1].loglog(L_fine, np.exp(ln_amp) * L_fine ** slope_pow, "r--", alpha=0.5,
                   label=f"power-law fit: L^{slope_pow:.3f}")
    axes[1].set_xlabel("L")
    axes[1].set_ylabel(f"{title_prefix}_max (peak height, log-log)")
    axes[1].set_title(f"r={r}: {title_prefix} peak height vs L{warn}", fontsize=8)
    axes[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()

    all_edge = edge_mask.all()
    return T_star, Y_max, slope_loc, intercept_loc, slope_pow, any_edge, all_edge


def curie_tail_analysis(by_rL):
    """Curie-tail coefficient C (chi~C/T) per (r,L) -- checks whether the
    low-T paramagnetic-defect-spin tail found for r=0.125 (roughly
    L-independent C, free-exponent slope ~-1) holds across r=0.2,0.3,0.5
    too."""
    results = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(R_VALUES)))
    for r, c in zip(R_VALUES, colors):
        Cs, slopes, Ls = [], [], []
        for L in L_VALUES:
            if (r, L) not in by_rL:
                continue
            d = by_rL[(r, L)]
            fit = curie_tail_fit(d["T"], d["susceptibility_mean"])
            if fit is None:
                continue
            C, slope_free = fit
            results[(r, L)] = dict(C=C, slope_free=slope_free)
            Cs.append(C)
            slopes.append(slope_free)
            Ls.append(L)
        if not Ls:
            continue
        axes[0].plot(Ls, Cs, "o-", color=c, label=f"r={r}")
        axes[1].plot(Ls, slopes, "o-", color=c, label=f"r={r}")
    axes[0].set_xlabel("L")
    axes[0].set_ylabel("Curie coefficient C (chi ~ C/T fit)")
    axes[0].set_title("Curie-tail amplitude vs L\n(roughly flat = density-of-defects effect, "
                       "not critical)", fontsize=8)
    axes[0].legend(fontsize=8)
    axes[1].axhline(-1.0, color="gray", ls="--", lw=1, label="exact Curie law (slope=-1)")
    axes[1].set_xlabel("L")
    axes[1].set_ylabel("free-exponent log-log slope of chi vs T (T<=0.20)")
    axes[1].set_title("How close to exact 1/T is the low-T tail?", fontsize=8)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "curie_tail_analysis.png"), dpi=150)
    plt.close()
    return results


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    rows = load_all_raw()
    by_rL = aggregate(rows)

    print(f"Loaded {len(rows)} raw rows -> {len(by_rL)} (r,L) groups")

    growth_exp_C, growth_exp_chi = [], []
    Tc_fit_chi_list = []
    any_edge_chi_list = []
    all_edge_chi_list = []

    print("\n=== Per-r bulk observables + peak scaling (L=128,256,512, 30 replicas) ===")
    for r in R_VALUES:
        L_here = [L for L in L_VALUES if (r, L) in by_rL]

        bulk_observable_figure(by_rL, r, L_here, "specific_heat", "Specific heat",
                                f"specific_heat_vs_T_r{r}.png")
        bulk_observable_figure(by_rL, r, L_here, "susceptibility", "Susceptibility",
                                f"susceptibility_vs_T_r{r}.png", logy=True)
        bulk_observable_figure(by_rL, r, L_here, "avg_M", "Magnetization <|M|>",
                                f"magnetization_vs_T_r{r}.png")
        bulk_observable_figure(by_rL, r, L_here, "susceptibility", "Susceptibility (log-log, low T)",
                                f"susceptibility_lowT_loglog_r{r}.png", logy=True, logx=True)

        _, _, _, _, slope_pow_C, any_edge_C, all_edge_C = peak_scaling_figure(
            by_rL, r, L_here, "specific_heat", "C", f"specific_heat_peak_scaling_r{r}.png")
        (T_star_chi, chi_max, slope_loc_chi, Tc_fit_chi, slope_pow_chi,
         any_edge_chi, all_edge_chi) = peak_scaling_figure(
            by_rL, r, L_here, "susceptibility", "chi", f"susceptibility_peak_scaling_r{r}.png")

        growth_exp_C.append(slope_pow_C)
        growth_exp_chi.append(slope_pow_chi)
        Tc_fit_chi_list.append(Tc_fit_chi)
        any_edge_chi_list.append(any_edge_chi)
        all_edge_chi_list.append(all_edge_chi)

        edge_tag = ("  [ALL L EDGE -- no interior peak found anywhere]"
                    if all_edge_chi else
                    "  [some L edge -- fit uses only the non-edge L values]" if any_edge_chi else "")
        print(f"\n--- r={r} ---")
        print(f"  specific heat: C_max ~ L^{slope_pow_C:.4f}"
              f"{'  [ALL L EDGE]' if all_edge_C else '  [some L edge]' if any_edge_C else ''}")
        print(f"  susceptibility: chi_max ~ L^{slope_pow_chi:.4f}, T_c(fit)={Tc_fit_chi:.4f}{edge_tag}")
        for L, t, y in zip(L_here, T_star_chi, chi_max):
            print(f"    L={L:4d}: peak T*={t:.3f}, chi_max={y:.2f}")

    # ---------------- crossover summary ----------------
    r_arr = np.array(R_VALUES, dtype=float)
    growth_exp_C = np.array(growth_exp_C)
    growth_exp_chi = np.array(growth_exp_chi)
    all_edge_chi_arr = np.array(all_edge_chi_list)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(r_arr, growth_exp_C, "o-", color="tab:blue", label="specific heat: C_max ~ L^(this)")
    ax.plot(r_arr[~all_edge_chi_arr], growth_exp_chi[~all_edge_chi_arr], "s-", color="tab:orange",
            label="susceptibility: chi_max ~ L^(this)")
    if all_edge_chi_arr.any():
        ax.plot(r_arr[all_edge_chi_arr], growth_exp_chi[all_edge_chi_arr], "x", color="tab:orange", ms=12,
                markeredgewidth=2, label="susceptibility (no interior peak found)")
    ax.axhline(0.0, color="gray", ls="--", lw=1, label="flat (no transition, strip-like)")
    ax.set_xlabel("aspect ratio r = height / L")
    ax.set_ylabel("peak-height growth exponent (log-log slope vs L)")
    ax.set_title("Experiment 7: crossover-length picture, all r on equal footing\n"
                 "(L=128,256,512, 30 replicas throughout)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "crossover_summary_exp7.png"), dpi=150)
    plt.close()

    print("\n=== Crossover summary (peak-height growth exponent vs r) ===")
    for r, gC, gchi, all_edge in zip(R_VALUES, growth_exp_C, growth_exp_chi, all_edge_chi_list):
        tag = " [NO INTERIOR PEAK AT ANY L]" if all_edge else ""
        print(f"  r={r:6.3f}  C_max~L^{gC:+.4f}  chi_max~L^{gchi:+.4f}{tag}")

    # ---------------- Curie-tail analysis ----------------
    print("\n=== Curie-tail fit (chi ~ C/T, T<=0.20) ===")
    curie_results = curie_tail_analysis(by_rL)
    for r in R_VALUES:
        for L in L_VALUES:
            if (r, L) in curie_results:
                res = curie_results[(r, L)]
                print(f"  r={r:5.3f} L={L:4d}: C={res['C']:8.3f}  free-exponent slope={res['slope_free']:+.3f}")

    print("\nAll figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
