"""
Analysis & plotting for Experiment 5 (aspect-ratio crossover study on the
ballistic-deposition multilayer film). Reads data/raw_results.csv +
metadata.json and produces all figures -- no Monte Carlo here.

Unlike Experiment 4 (a single geometry class), this experiment has a second
axis: aspect ratio r = n_layers/L, held fixed while L varies. For EACH r
separately, this runs Experiment 4's exact diagnostic (peak-location vs 1/L,
peak-height vs L log-log) to test whether specific-heat/susceptibility peaks
grow with L (transition-like, at that r) or saturate (still strip-like, no
transition, at that r). The headline "crossover" plot then shows how the
peak-height growth exponent depends on r -- the direct numerical test of
whether/where the system crosses from strip-like (1D, T_c=0) toward
2D-bulk-like (genuine transition) behavior as film height grows in
proportion to lateral width.

Produces, in figures/:
  1. specific_heat_vs_T_r<r>.png, susceptibility_vs_T_r<r>.png (one pair per r,
     all L overlaid) -- the same bulk-observable check Experiment 4 did once.
  2. specific_heat_peak_scaling_r<r>.png, susceptibility_peak_scaling_r<r>.png
     (one pair per r) -- peak location vs 1/L and peak height vs L (log-log).
  3. crossover_summary.png -- the headline plot: peak-height growth exponent
     vs aspect ratio r, for both specific heat and susceptibility, with a
     y=0 reference line (flat/no-transition) to make the crossover visible.
  4. burnin_diagnostic.png -- from the saved burn-in trace.
"""

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
FIG_DIR = os.path.join(HERE, "figures")


def load_metadata():
    with open(os.path.join(DATA_DIR, "metadata.json")) as f:
        return json.load(f)


def load_raw():
    paths = [os.path.join(DATA_DIR, "raw_results.csv")]
    lowT_path = os.path.join(DATA_DIR, "raw_results_lowT_r0125.csv")
    if os.path.exists(lowT_path):
        paths.append(lowT_path)
    rows = []
    for path in paths:
        with open(path, newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                rows.append({
                    "r": float(row["r"]),
                    "L": int(row["L"]),
                    "T": float(row["T"]),
                    "avg_E": float(row["avg_E"]),
                    "avg_M": float(row["avg_M"]),
                    "actual_height": int(row["actual_height"]),
                    "specific_heat": float(row["specific_heat"]),
                    "susceptibility": float(row["susceptibility"]),
                })
    return rows


def aggregate(rows):
    """(r,L) -> dict of T-sorted arrays, mean+SEM per observable."""
    groups = {}
    for row in rows:
        key = (round(row["r"], 10), row["L"], round(row["T"], 10))
        groups.setdefault(key, []).append(row)

    by_rL = {}
    for (r, L, T), items in groups.items():
        d = by_rL.setdefault((r, L), {})
        d.setdefault("T", []).append(T)
        for obs in ["avg_E", "avg_M", "specific_heat", "susceptibility", "actual_height"]:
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


def quadratic_peak(T, y):
    """Sub-grid peak location/height via a quadratic fit around the max.
    Returns (T_peak, Y_peak, is_edge) -- is_edge=True means the maximum
    sits at the T-grid boundary (T[0] or T[-1]), i.e. NOT a genuine
    interior peak. A monotonic low-T divergence with no turnover (the
    exact 1D chain's susceptibility, which diverges smoothly as T->0
    with no interior peak since T_c=0, is the textbook example) would
    show up exactly this way -- naively power-law-fitting an edge
    artifact like this looks like transition-like growth but isn't."""
    i = np.argmax(y)
    is_edge = (i == 0) or (i == len(T) - 1)
    lo, hi = max(0, i - 2), min(len(T), i + 3)
    if hi - lo < 3:
        return T[i], y[i], is_edge
    coeffs = np.polyfit(T[lo:hi], y[lo:hi], 2)
    if coeffs[0] >= 0:
        return T[i], y[i], is_edge
    t_peak = -coeffs[1] / (2 * coeffs[0])
    y_peak = np.polyval(coeffs, t_peak)
    return t_peak, y_peak, is_edge


def bulk_observable_figure(by_rL, r, L_values, obs_key, ylabel, out_name):
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(L_values)))
    plt.figure(figsize=(7, 5))
    for L, c in zip(L_values, colors):
        d = by_rL[(r, L)]
        plt.errorbar(d["T"], d[obs_key + "_mean"], yerr=d[obs_key + "_sem"], fmt="o",
                     ms=3, color=c, label=f"L={L}", alpha=0.8)
    if obs_key == "susceptibility":
        plt.yscale("log")
    plt.xlabel("Temperature T")
    plt.ylabel(ylabel)
    plt.title(f"r={r} (aspect ratio h/L): {ylabel} vs T")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def peak_scaling_figure(by_rL, r, L_values, obs_key, title_prefix, out_name):
    L_arr = np.array(L_values, dtype=float)
    T_star, Y_max, is_edge = [], [], []
    for L in L_values:
        d = by_rL[(r, L)]
        t_peak, y_peak, edge = quadratic_peak(d["T"], d[obs_key + "_mean"])
        T_star.append(t_peak)
        Y_max.append(y_peak)
        is_edge.append(edge)
    T_star = np.array(T_star)
    Y_max = np.array(Y_max)
    any_edge = any(is_edge)

    slope_loc, intercept_loc = np.polyfit(1.0 / L_arr, T_star, 1)
    slope_pow, ln_amp = np.polyfit(np.log(L_arr), np.log(np.clip(Y_max, 1e-12, None)), 1)

    warn = " [CAUTION: peak at T-grid edge for some L -- NOT a genuine interior peak, do not trust this fit]" if any_edge else ""

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    edge_mask = np.array(is_edge)
    axes[0].plot(1.0 / L_arr[~edge_mask], T_star[~edge_mask], "o", color="tab:blue", label="interior peak")
    if edge_mask.any():
        axes[0].plot(1.0 / L_arr[edge_mask], T_star[edge_mask], "x", color="red", ms=10,
                     label="EDGE (not a real peak)")
    x_fit = np.linspace(0, 1.0 / L_arr.min() * 1.1, 50)
    axes[0].plot(x_fit, intercept_loc + slope_loc * x_fit, "r--", alpha=0.5,
                 label=f"linear fit (caution if edge pts): T_c(fit)={intercept_loc:.4f}")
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
                   label=f"power-law fit (caution if edge pts): L^{slope_pow:.3f}")
    axes[1].set_xlabel("L")
    axes[1].set_ylabel(f"{title_prefix}_max (peak height, log-log)")
    axes[1].set_title(f"r={r}: {title_prefix} peak height vs L{warn}", fontsize=8)
    axes[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()

    return T_star, Y_max, slope_loc, intercept_loc, slope_pow, any_edge


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    meta = load_metadata()
    rows = load_raw()
    by_rL = aggregate(rows)

    R_VALUES = meta["R_VALUES"]
    L_VALUES = meta["L_VALUES"]

    growth_exp_C, growth_exp_chi = [], []
    Tc_fit_C_list, Tc_fit_chi_list = [], []
    edge_C_list, edge_chi_list = [], []

    for r in R_VALUES:
        bulk_observable_figure(by_rL, r, L_VALUES, "specific_heat", "Specific heat",
                                f"specific_heat_vs_T_r{r}.png")
        bulk_observable_figure(by_rL, r, L_VALUES, "susceptibility", "Susceptibility",
                                f"susceptibility_vs_T_r{r}.png")

        T_star_C, C_max, slope_loc_C, Tc_fit_C, slope_pow_C, edge_C = peak_scaling_figure(
            by_rL, r, L_VALUES, "specific_heat", "C", f"specific_heat_peak_scaling_r{r}.png")
        T_star_chi, chi_max, slope_loc_chi, Tc_fit_chi, slope_pow_chi, edge_chi = peak_scaling_figure(
            by_rL, r, L_VALUES, "susceptibility", "chi", f"susceptibility_peak_scaling_r{r}.png")

        growth_exp_C.append(slope_pow_C)
        growth_exp_chi.append(slope_pow_chi)
        Tc_fit_C_list.append(Tc_fit_C)
        Tc_fit_chi_list.append(Tc_fit_chi)
        edge_C_list.append(edge_C)
        edge_chi_list.append(edge_chi)

        print(f"\n=== r={r} ===")
        print(f"  specific heat: C_max ~ L^{slope_pow_C:.4f}, T_c(fit,L->inf)={Tc_fit_C:.4f}"
              f"{'  [EDGE -- not a real peak, ignore]' if edge_C else ''}")
        print(f"  susceptibility: chi_max ~ L^{slope_pow_chi:.4f}, T_c(fit,L->inf)={Tc_fit_chi:.4f}"
              f"{'  [EDGE -- not a real peak, ignore]' if edge_chi else ''}")
        for L in L_VALUES:
            d = by_rL[(r, L)]
            avg_h = d["actual_height_mean"][0]
            print(f"    L={L:4d} avg_actual_height~{avg_h:.1f}")

    # ---------------- headline crossover summary plot ----------------
    r_arr = np.array(R_VALUES, dtype=float)
    growth_exp_C = np.array(growth_exp_C)
    growth_exp_chi = np.array(growth_exp_chi)
    edge_C_arr = np.array(edge_C_list)
    edge_chi_arr = np.array(edge_chi_list)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.plot(r_arr[~edge_C_arr], growth_exp_C[~edge_C_arr], "o-", color="tab:blue",
            label="specific heat: C_max ~ L^(this)")
    if edge_C_arr.any():
        ax.plot(r_arr[edge_C_arr], growth_exp_C[edge_C_arr], "x", color="tab:blue", ms=12,
                markeredgewidth=2, label="specific heat (EDGE, not a real peak)")
    ax.plot(r_arr[~edge_chi_arr], growth_exp_chi[~edge_chi_arr], "s-", color="tab:orange",
            label="susceptibility: chi_max ~ L^(this)")
    if edge_chi_arr.any():
        ax.plot(r_arr[edge_chi_arr], growth_exp_chi[edge_chi_arr], "x", color="tab:orange", ms=12,
                markeredgewidth=2, label="susceptibility (EDGE, not a real peak)")
    ax.axhline(0.0, color="gray", ls="--", lw=1, label="flat (no transition, strip-like)")
    ax.set_xlabel("aspect ratio r = height / L")
    ax.set_ylabel("peak-height growth exponent (log-log slope vs L)")
    ax.set_title("Experiment 5 headline: does the peak-growth exponent\n"
                 "rise above zero as film height grows relative to L?\n"
                 "(X markers = no interior peak found -- exponent is not meaningful there)")
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "crossover_summary.png"), dpi=150)
    plt.close()

    # ---------------- burn-in diagnostic ----------------
    burnin_path = os.path.join(DATA_DIR, "burnin_trace.csv")
    if os.path.exists(burnin_path):
        sweeps, energies = [], []
        with open(burnin_path, newline="") as f:
            r_ = csv.DictReader(f)
            for row in r_:
                sweeps.append(int(row["sweep"]))
                energies.append(float(row["energy_per_site"]))
        plt.figure(figsize=(7, 4))
        plt.plot(sweeps, energies, lw=0.7)
        plt.axvline(meta["EQ_SWEEPS"], color="r", ls="--",
                    label=f"end of equilibration ({meta['EQ_SWEEPS']} sweeps)")
        plt.xlabel("sweep (Swendsen-Wang)")
        plt.ylabel("energy per site")
        plt.title("Burn-in diagnostic, worst-case combo (largest L, largest r, coldest T)")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "burnin_diagnostic.png"), dpi=150)
        plt.close()

    print("\nAll figures written to", FIG_DIR)
    print("\n=== Crossover summary (peak-height growth exponent vs r) ===")
    for r, gC, gchi in zip(R_VALUES, growth_exp_C, growth_exp_chi):
        print(f"  r={r:6.3f}  C_max~L^{gC:+.4f}  chi_max~L^{gchi:+.4f}")


if __name__ == "__main__":
    main()
