"""
Analysis & plotting for Experiment 9 (clean rectangular strip control).

Reads data/raw_results_study9.csv only -- one dataset, no reused/external
files (unlike exp7, there's no disorder so no need to preserve separate
high-replica follow-up runs).

Peak detection reuses exp6/exp7's quadratic_peak() unchanged, except
T_min is set near the low end of this experiment's T grid (1.8) rather
than exp7's 0.5, since this grid brackets the much higher exact Onsager
T_c~2.269 and has no analog of the porous system's low-T Curie-tail
region to exclude.

The whole point of this analysis is the side-by-side comparison with
exp7: does chi_max ~ L^(gamma/nu)'s LOCAL (successive-doubling) exponent
bend the same way here (no disorder, exact ground truth available) as it
did for the porous r=0.2, 0.3, 0.5 in exp7? See exp7/README.md's
"Theoretical context" section for the full motivation.

IMPORTANT: the original coarse 40-point T grid (data/raw_results_study9.csv)
severely under-resolves the susceptibility peak (spacing 0.0256 vs a true
peak width well under that, worst at L=512 -- see refine_peak_grid.py's
docstring for the specific numbers that exposed this). chi_max/T* for
susceptibility are therefore computed from the FINE per-(r,L) grid
(data/raw_results_refine_peak.csv, 81 points, spacing 0.001, centered on
each combo's own coarse peak estimate) via a separate `by_rL_fine` dict --
NOT from the coarse data. The coarse data is still used for the broad
bulk-observable-vs-T plots (susceptibility_vs_T_r*.png etc, which need
the wide range, not fine resolution) and for the specific-heat peak
scaling (not refined -- specific heat is a much broader, local-correlation
probe, not expected to need this level of resolution).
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
T_MIN_RELIABLE = 1.8  # this experiment's whole T grid brackets T_c~2.269; no low-T exclusion needed

TC_EXACT = 2.0 / np.log(1.0 + np.sqrt(2.0))
GAMMA_OVER_NU_EXACT = 7.0 / 4.0
BETA_OVER_NU_EXACT = 1.0 / 8.0
INV_NU_EXACT = 1.0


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


def bulk_observable_figure(by_rL, r, L_values, obs_key, ylabel, out_name, logy=False):
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(L_values)))
    plt.figure(figsize=(7, 5))
    for L, c in zip(L_values, colors):
        if (r, L) not in by_rL:
            continue
        d = by_rL[(r, L)]
        plt.errorbar(d["T"], d[obs_key + "_mean"], yerr=d[obs_key + "_sem"], fmt="o-",
                     ms=3, lw=0.8, color=c, label=f"L={L}", alpha=0.8)
    plt.axvline(TC_EXACT, color="k", ls=":", lw=1.2, label=f"T_c exact={TC_EXACT:.4f}")
    if logy:
        plt.yscale("log")
    plt.xlabel("Temperature T")
    plt.ylabel(ylabel)
    plt.title(f"r={r} (clean, dense, NN): {ylabel} vs T (30 replicas)")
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
    else:
        L_fit, T_fit, Y_fit = L_arr, T_star, Y_max

    slope_loc, intercept_loc = np.polyfit(1.0 / L_fit, T_fit, 1)
    slope_pow, ln_amp = np.polyfit(np.log(L_fit), np.log(np.clip(Y_fit, 1e-12, None)), 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(1.0 / L_arr[~edge_mask], T_star[~edge_mask], "o", color="tab:blue", label="interior peak")
    if edge_mask.any():
        axes[0].plot(1.0 / L_arr[edge_mask], T_star[edge_mask], "x", color="red", ms=10, label="EDGE")
    x_fit = np.linspace(0, 1.0 / L_arr.min() * 1.1, 50)
    axes[0].plot(x_fit, intercept_loc + slope_loc * x_fit, "r--", alpha=0.5,
                 label=f"linear fit: T_c(fit)={intercept_loc:.4f}")
    axes[0].axhline(TC_EXACT, color="k", ls=":", lw=1.2, label=f"T_c exact={TC_EXACT:.4f}")
    axes[0].set_xlabel("1/L")
    axes[0].set_ylabel(f"T* ({title_prefix} peak location)")
    axes[0].set_title(f"r={r}: {title_prefix} peak location vs 1/L", fontsize=8)
    axes[0].legend(fontsize=7)

    axes[1].loglog(L_arr[~edge_mask], Y_max[~edge_mask], "o", color="tab:blue", label=f"interior {title_prefix}_max(L)")
    if edge_mask.any():
        axes[1].loglog(L_arr[edge_mask], Y_max[edge_mask], "x", color="red", ms=10, label="EDGE")
    L_fine = np.linspace(L_arr.min(), L_arr.max(), 50)
    axes[1].loglog(L_fine, np.exp(ln_amp) * L_fine ** slope_pow, "r--", alpha=0.5,
                   label=f"power-law fit: L^{slope_pow:.3f}")
    if obs_key == "susceptibility":
        axes[1].loglog(L_fine, Y_fit[0] * (L_fine / L_fit[0]) ** GAMMA_OVER_NU_EXACT, "g:",
                       alpha=0.7, label=f"exact gamma/nu={GAMMA_OVER_NU_EXACT:.3f}")
    axes[1].set_xlabel("L")
    axes[1].set_ylabel(f"{title_prefix}_max (peak height, log-log)")
    axes[1].set_title(f"r={r}: {title_prefix} peak height vs L", fontsize=8)
    axes[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()

    all_edge = edge_mask.all()
    return T_star, Y_max, slope_loc, intercept_loc, slope_pow, any_edge, all_edge


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    rows = load_csv(os.path.join(DATA_DIR, "raw_results_study9.csv"))
    by_rL = aggregate(rows)
    fine_path = os.path.join(DATA_DIR, "raw_results_refine_peak.csv")
    rows_fine = load_csv(fine_path)
    by_rL_fine = aggregate(rows_fine)
    print(f"Loaded {len(rows)} coarse rows -> {len(by_rL)} (r,L) groups")
    print(f"Loaded {len(rows_fine)} fine-grid rows -> {len(by_rL_fine)} (r,L) groups "
          f"(used for susceptibility chi_max/T*)")
    print(f"Exact reference: T_c={TC_EXACT:.6f}, gamma/nu={GAMMA_OVER_NU_EXACT}, "
          f"beta/nu={BETA_OVER_NU_EXACT}, 1/nu={INV_NU_EXACT}")

    growth_exp_chi = []
    local_exponents = {}

    print("\n=== Per-r bulk observables + peak scaling (clean, NN, L=128,256,512) ===")
    for r in R_VALUES:
        L_here = [L for L in L_VALUES if (r, L) in by_rL]

        bulk_observable_figure(by_rL, r, L_here, "specific_heat", "Specific heat",
                                f"specific_heat_vs_T_r{r}.png")
        bulk_observable_figure(by_rL, r, L_here, "susceptibility", "Susceptibility",
                                f"susceptibility_vs_T_r{r}.png", logy=True)
        bulk_observable_figure(by_rL, r, L_here, "avg_M", "Magnetization <|M|>",
                                f"magnetization_vs_T_r{r}.png")

        L_here_fine = [L for L in L_VALUES if (r, L) in by_rL_fine]
        (T_star_chi, chi_max, slope_loc_chi, Tc_fit_chi, slope_pow_chi,
         any_edge_chi, all_edge_chi) = peak_scaling_figure(
            by_rL_fine, r, L_here_fine, "susceptibility", "chi",
            f"susceptibility_peak_scaling_r{r}.png")

        growth_exp_chi.append(slope_pow_chi)

        local = []
        for i in range(len(L_here_fine) - 1):
            l1, l2 = chi_max[i], chi_max[i + 1]
            L1, L2 = L_here_fine[i], L_here_fine[i + 1]
            local.append(np.log(l2 / l1) / np.log(L2 / L1))
        local_exponents[r] = local

        print(f"\n--- r={r} ---")
        print(f"  susceptibility (fine grid): chi_max ~ L^{slope_pow_chi:.4f} (global fit), "
              f"T_c(fit)={Tc_fit_chi:.4f} (exact={TC_EXACT:.4f}, "
              f"delta={Tc_fit_chi - TC_EXACT:+.4f})")
        for L, t, y in zip(L_here_fine, T_star_chi, chi_max):
            print(f"    L={L:4d}: peak T*={t:.4f}, chi_max={y:.2f}")
        print(f"  local exponents (successive doublings): "
              + ", ".join(f"{L_here_fine[i]}->{L_here_fine[i+1]}: {local[i]:.3f}" for i in range(len(local))))

    # ---------------- comparison figure: local exponent vs r ----------------
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for r in R_VALUES:
        local = local_exponents[r]
        xs = list(range(len(local)))
        ax.plot(xs, local, "o-", label=f"r={r}")
    ax.axhline(GAMMA_OVER_NU_EXACT, color="k", ls=":", lw=1.2,
               label=f"exact gamma/nu={GAMMA_OVER_NU_EXACT:.3f}")
    ax.set_xticks(range(len(L_VALUES) - 1))
    ax.set_xticklabels([f"{L_VALUES[i]}->{L_VALUES[i+1]}" for i in range(len(L_VALUES) - 1)])
    ax.set_xlabel("successive L doubling")
    ax.set_ylabel("local (finite-L) susceptibility growth exponent")
    ax.set_title("Experiment 9 (clean control): does the local exponent bend\n"
                 "the same way as exp7's porous system, converging toward 7/4?")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "local_exponent_comparison.png"), dpi=150)
    plt.close()

    print("\n=== Summary: global chi_max~L^(this) vs exact gamma/nu=1.75 ===")
    for r, g in zip(R_VALUES, growth_exp_chi):
        print(f"  r={r:6.3f}  chi_max~L^{g:+.4f}  (exact: 1.7500)")

    print("\nAll figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
