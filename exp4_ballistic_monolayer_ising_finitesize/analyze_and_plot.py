"""
Analysis & plotting for Experiment 4 (finite-size Ising scaling on a
ballistic-deposited monolayer). Reads data/raw_results.csv + metadata.json
and produces all figures -- no Monte Carlo here.

Unlike Experiments 1-2, there's no exact theory to validate against (random
geometry, no closed-form solution), so this script computes BOTH possible
diagnostic signatures without presupposing which one the data will show:
  - peak-LOCATION extrapolation: T*(L) vs 1/L -> does it drift to a finite
    T_c (Experiment-2-style signature of a genuine transition), or scatter/
    stay near the low-T edge (Experiment-1-style, no transition)?
  - peak-HEIGHT scaling: Y_max(L) vs L, log-log -> does it grow with L
    (transition) or saturate (no transition, Experiment-1-style)?
for both specific heat and susceptibility.

Produces, in figures/:
  1. energy_vs_T.png, specific_heat_vs_T.png, magnetization_vs_T.png,
     susceptibility_vs_T.png -- all L overlaid.
  2. specific_heat_peak_scaling.png, susceptibility_peak_scaling.png --
     each a 2-panel figure: peak location vs 1/L (with a linear fit/
     extrapolated T_c), and peak height vs L (log-log, with a power-law fit).
  3. burnin_diagnostic.png -- from the saved burn-in trace.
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
    path = os.path.join(DATA_DIR, "raw_results.csv")
    rows = []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append({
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
        key = (row["L"], round(row["T"], 10))
        groups.setdefault(key, []).append(row)

    by_L = {}
    for (L, T), items in groups.items():
        by_L.setdefault(L, {}).setdefault("T", []).append(T)
        for obs in ["avg_E", "avg_M", "specific_heat", "susceptibility"]:
            vals = np.array([it[obs] for it in items])
            mean = vals.mean()
            sem = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
            by_L.setdefault(L, {}).setdefault(obs + "_mean", []).append(mean)
            by_L.setdefault(L, {}).setdefault(obs + "_sem", []).append(sem)

    for L, d in by_L.items():
        order = np.argsort(d["T"])
        for k in list(d.keys()):
            d[k] = np.array(d[k])[order]
    return by_L


def quadratic_peak(T, y):
    """Sub-grid peak location/height via a quadratic fit around the max."""
    i = np.argmax(y)
    lo, hi = max(0, i - 2), min(len(T), i + 3)
    if hi - lo < 3:
        return T[i], y[i]
    coeffs = np.polyfit(T[lo:hi], y[lo:hi], 2)
    if coeffs[0] >= 0:
        return T[i], y[i]
    t_peak = -coeffs[1] / (2 * coeffs[0])
    y_peak = np.polyval(coeffs, t_peak)
    return t_peak, y_peak


def peak_scaling_figure(by_L, L_values, obs_key, title_prefix, out_name):
    L_arr = np.array(L_values, dtype=float)
    T_star, Y_max = [], []
    for L in L_values:
        d = by_L[L]
        t_peak, y_peak = quadratic_peak(d["T"], d[obs_key + "_mean"])
        T_star.append(t_peak)
        Y_max.append(y_peak)
    T_star = np.array(T_star)
    Y_max = np.array(Y_max)

    slope_loc, intercept_loc = np.polyfit(1.0 / L_arr, T_star, 1)
    slope_pow, ln_amp = np.polyfit(np.log(L_arr), np.log(np.clip(Y_max, 1e-12, None)), 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(1.0 / L_arr, T_star, "o", label="simulated T*(L)")
    x_fit = np.linspace(0, 1.0 / L_arr.min() * 1.1, 50)
    axes[0].plot(x_fit, intercept_loc + slope_loc * x_fit, "r-",
                 label=f"linear fit: T_c(fit)={intercept_loc:.4f}")
    axes[0].set_xlabel("1/L")
    axes[0].set_ylabel(f"T* ({title_prefix} peak location)")
    axes[0].set_title(f"{title_prefix} peak location vs 1/L\n"
                       "(drifts to finite T_c => transition; else no transition)")
    axes[0].legend(fontsize=8)

    axes[1].loglog(L_arr, Y_max, "o", label=f"simulated {title_prefix}_max(L)")
    L_fine = np.linspace(L_arr.min(), L_arr.max(), 50)
    axes[1].loglog(L_fine, np.exp(ln_amp) * L_fine ** slope_pow, "r-",
                   label=f"power-law fit: L^{slope_pow:.3f}")
    axes[1].set_xlabel("L")
    axes[1].set_ylabel(f"{title_prefix}_max (peak height, log-log)")
    axes[1].set_title(f"{title_prefix} peak height vs L\n"
                       "(grows => transition; saturates/flat => no transition)")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()

    return T_star, Y_max, slope_loc, intercept_loc, slope_pow


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    load_metadata()
    rows = load_raw()
    by_L = aggregate(rows)
    L_values = sorted(by_L.keys())
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(L_values)))

    # ---------------- 1. Bulk observables vs T ----------------
    plot_specs = [
        ("avg_E", "Energy per site", "energy_vs_T.png"),
        ("specific_heat", "Specific heat", "specific_heat_vs_T.png"),
        ("avg_M", "<|M|> per site", "magnetization_vs_T.png"),
        ("susceptibility", "Susceptibility", "susceptibility_vs_T.png"),
    ]
    for obs, ylabel, fname in plot_specs:
        plt.figure(figsize=(7, 5))
        for L, c in zip(L_values, colors):
            d = by_L[L]
            plt.errorbar(d["T"], d[obs + "_mean"], yerr=d[obs + "_sem"], fmt="o",
                         ms=3, color=c, label=f"L={L}", alpha=0.8)
        if obs == "susceptibility":
            plt.yscale("log")
        plt.xlabel("Temperature T")
        plt.ylabel(ylabel)
        plt.title(f"Ballistic monolayer (NNN): {ylabel} vs T")
        plt.legend(fontsize=8, ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, fname), dpi=150)
        plt.close()

    # ---------------- 2. Peak scaling: specific heat & susceptibility ----------------
    T_star_C, C_max, slope_loc_C, Tc_fit_C, slope_pow_C = peak_scaling_figure(
        by_L, L_values, "specific_heat", "C", "specific_heat_peak_scaling.png")
    T_star_chi, chi_max, slope_loc_chi, Tc_fit_chi, slope_pow_chi = peak_scaling_figure(
        by_L, L_values, "susceptibility", "chi", "susceptibility_peak_scaling.png")

    # ---------------- burn-in diagnostic ----------------
    burnin_path = os.path.join(DATA_DIR, "burnin_trace.csv")
    if os.path.exists(burnin_path):
        sweeps, energies = [], []
        with open(burnin_path, newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                sweeps.append(int(row["sweep"]))
                energies.append(float(row["energy_per_site"]))
        plt.figure(figsize=(7, 4))
        plt.plot(sweeps, energies, lw=0.7)
        plt.axvline(2000, color="r", ls="--", label="end of equilibration (2000 sweeps)")
        plt.xlabel("sweep (vectorized 4-color Metropolis)")
        plt.ylabel("energy per site")
        plt.title("Burn-in diagnostic at lowest T (hardest equilibration point)")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "burnin_diagnostic.png"), dpi=150)
        plt.close()

    print("All figures written to", FIG_DIR)
    print("\nSpecific-heat peak summary:")
    for L, t, c in zip(L_values, T_star_C, C_max):
        print(f"  L={L:4d}  T*={t:.4f}  C_max={c:.4f}")
    print(f"  location fit: T_c(L->inf) = {Tc_fit_C:.4f}")
    print(f"  height fit:   C_max ~ L^{slope_pow_C:.4f}")
    print("\nSusceptibility peak summary:")
    for L, t, x in zip(L_values, T_star_chi, chi_max):
        print(f"  L={L:4d}  T*={t:.4f}  chi_max={x:.4f}")
    print(f"  location fit: T_c(L->inf) = {Tc_fit_chi:.4f}")
    print(f"  height fit:   chi_max ~ L^{slope_pow_chi:.4f}")


if __name__ == "__main__":
    main()
