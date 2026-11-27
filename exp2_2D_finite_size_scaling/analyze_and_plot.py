"""
Analysis & plotting for the 2D Ising finite-size scaling experiment.

Deliberately separate from the simulation script: reads the saved raw data
(data/raw_results.csv, data/metadata.json) and produces all figures, so
plots can be regenerated / re-analyzed without rerunning any Monte Carlo.

Produces, in figures/:
  1. energy_vs_T.png              - E(T) for every L, overlaid with the exact
                                     Onsager solution (infinite lattice).
  2. specific_heat_vs_T.png       - C(T) for every L, overlaid with the exact
                                     curve. Key check, OPPOSITE of Experiment 1:
                                     the peak SHOULD sharpen/grow with L here
                                     (genuine transition, alpha=0 log
                                     divergence), not saturate.
  3. magnetization_vs_T.png       - <|M|>/site for every L, overlaid with the
                                     exact Onsager-Yang spontaneous
                                     magnetization (0 above T_c, the sharp
                                     jump rounds off with finite L).
  4. susceptibility_vs_T.png      - chi(T) for every L (log scale). No simple
                                     closed form exists for chi(T) in 2D, so
                                     this is validated via critical-exponent
                                     finite-size scaling instead (see below).
  5. specific_heat_peak_scaling.png - T*(L) -> T_c as L^-1, and C_max(L) grows
                                     ~ln(L) (alpha=0 log divergence -- the
                                     genuine-transition counterpart of
                                     Experiment 1's saturating C_max).
  6. susceptibility_peak_scaling.png - T*(L) -> T_c as L^-1, and chi_max(L)
                                     grows as a power law L^(gamma/nu) with
                                     gamma/nu=7/4 (exact Onsager exponent).
  7. magnetization_scaling.png    - m(T_c, L) ~ L^(-beta/nu), beta/nu=1/8
                                     (exact Onsager exponent), evaluated
                                     exactly AT T_c via interpolation.
  8. data_collapse_magnetization.png / data_collapse_susceptibility.png -
                                     universal finite-size scaling collapse
                                     using the EXACTLY KNOWN Onsager exponents
                                     (beta=1/8, gamma=7/4, nu=1): plotting
                                     m*L^(beta/nu) vs (T-T_c)*L^(1/nu) and
                                     chi*L^(-gamma/nu) vs the same scaling
                                     variable collapses all L onto one curve
                                     -- the 2D analogue of Experiment 1's
                                     C/C_bulk vs L/xi(T) collapse.

Note on susceptibility: unlike Experiment 1 (where the exact infinite-chain
chi(T) has a simple closed form), no simple closed-form chi(T) exists for the
2D Onsager solution. Validation here instead uses the exactly known critical
exponents directly (peak power-law scaling + data collapse) -- arguably a
*stronger* test than a raw-curve overlay, since it must hold simultaneously
across all L with a single global set of (T_c, beta, gamma, nu).
"""

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ellipe, ellipk

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
FIG_DIR = os.path.join(HERE, "figures")

# exact Onsager critical exponents (2D Ising universality class)
BETA = 1.0 / 8.0
GAMMA = 7.0 / 4.0
NU = 1.0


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
    """Group by (L, round(T,10)); return dict[L] -> sorted arrays of
    T, mean/sem for each observable."""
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


# ---------------- exact 2D Ising (Onsager, infinite lattice) ----------------
def exact_tc(J=1.0, K=1.0):
    return 2.0 * J / (K * np.log(1.0 + np.sqrt(2.0)))


def exact_energy(T, J=1.0, K=1.0):
    Kb = J / T
    k = 2 * np.sinh(2 * Kb) / np.cosh(2 * Kb) ** 2
    m = k ** 2
    return -J / np.tanh(2 * Kb) * (1 + (2 / np.pi) * (2 * np.tanh(2 * Kb) ** 2 - 1) * ellipk(m))


def exact_specific_heat(T, J=1.0, K=1.0):
    Kb = J / T
    k = 2 * np.sinh(2 * Kb) / np.cosh(2 * Kb) ** 2
    m = k ** 2
    t2 = np.tanh(2 * Kb) ** 2
    return (2 / np.pi) * (Kb / np.tanh(2 * Kb)) ** 2 * (
        2 * ellipk(m) - 2 * ellipe(m) - (1 - t2) * (np.pi / 2 + (2 * t2 - 1) * ellipk(m)))


def exact_magnetization(T, J=1.0, K=1.0):
    T = np.asarray(T, dtype=float)
    Tc = exact_tc(J, K)
    Kb = J / np.where(T > 0, T, np.nan)
    with np.errstate(invalid="ignore"):
        m = (1.0 - np.sinh(2 * Kb) ** -4) ** (1.0 / 8.0)
    return np.where(T < Tc, m, 0.0)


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


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    meta = load_metadata()
    J, K = meta["J"], meta["K"]
    TC = exact_tc(J, K)
    rows = load_raw()
    by_L = aggregate(rows)
    L_values = sorted(by_L.keys())
    L_arr = np.array(L_values, dtype=float)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(L_values)))

    T_ref = np.linspace(min(meta["T_VALUES"]), max(meta["T_VALUES"]), 800)
    T_ref_c = T_ref[np.abs(T_ref - TC) > 1e-3]  # exact formulas singular exactly at Tc

    # ---------------- 1. Energy ----------------
    plt.figure(figsize=(7, 5))
    for L, c in zip(L_values, colors):
        d = by_L[L]
        plt.errorbar(d["T"], d["avg_E_mean"], yerr=d["avg_E_sem"], fmt="o",
                     ms=3, color=c, label=f"L={L}", alpha=0.8)
    plt.plot(T_ref_c, exact_energy(T_ref_c, J, K), "k--", lw=1.5, label="exact (Onsager, L=inf)")
    plt.axvline(TC, color="gray", ls=":", lw=1, label=f"T_c={TC:.4f}")
    plt.xlabel("Temperature T")
    plt.ylabel("Energy per site")
    plt.title("2D Ising: energy vs T")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "energy_vs_T.png"), dpi=150)
    plt.close()

    # ---------------- 2. Specific heat ----------------
    plt.figure(figsize=(7, 5))
    for L, c in zip(L_values, colors):
        d = by_L[L]
        plt.errorbar(d["T"], d["specific_heat_mean"], yerr=d["specific_heat_sem"],
                     fmt="o", ms=3, color=c, label=f"L={L}", alpha=0.8)
    plt.plot(T_ref_c, exact_specific_heat(T_ref_c, J, K), "k--", lw=1.5,
              label="exact (Onsager, L=inf)")
    plt.axvline(TC, color="gray", ls=":", lw=1, label=f"T_c={TC:.4f}")
    plt.xlabel("Temperature T")
    plt.ylabel("Specific heat per site")
    plt.title("2D Ising: specific heat vs T\n(peak GROWS/sharpens with L -> genuine transition, unlike Exp.1)")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "specific_heat_vs_T.png"), dpi=150)
    plt.close()

    # ---------------- 3. Magnetization ----------------
    plt.figure(figsize=(7, 5))
    for L, c in zip(L_values, colors):
        d = by_L[L]
        plt.errorbar(d["T"], d["avg_M_mean"], yerr=d["avg_M_sem"], fmt="o",
                     ms=3, color=c, label=f"L={L}", alpha=0.8)
    plt.plot(T_ref, exact_magnetization(T_ref, J, K), "k--", lw=1.5,
              label="exact (Onsager-Yang, L=inf)")
    plt.axvline(TC, color="gray", ls=":", lw=1, label=f"T_c={TC:.4f}")
    plt.xlabel("Temperature T")
    plt.ylabel("<|M|> per site")
    plt.title("2D Ising: magnetization vs T\n(sharp T_c jump rounds off at finite L, sharpens as L grows)")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "magnetization_vs_T.png"), dpi=150)
    plt.close()

    # ---------------- 4. Susceptibility ----------------
    plt.figure(figsize=(7, 5))
    for L, c in zip(L_values, colors):
        d = by_L[L]
        plt.errorbar(d["T"], d["susceptibility_mean"], yerr=d["susceptibility_sem"],
                     fmt="o", ms=3, color=c, label=f"L={L}", alpha=0.8)
    plt.axvline(TC, color="gray", ls=":", lw=1, label=f"T_c={TC:.4f}")
    plt.yscale("log")
    plt.xlabel("Temperature T")
    plt.ylabel("Susceptibility per site (log scale)")
    plt.title("2D Ising: susceptibility vs T\n(no simple exact curve in 2D -- validated via exponents below)")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "susceptibility_vs_T.png"), dpi=150)
    plt.close()

    # ---------------- 5. Specific-heat peak scaling ----------------
    T_star_C, C_max = [], []
    for L in L_values:
        d = by_L[L]
        t_peak, c_peak = quadratic_peak(d["T"], d["specific_heat_mean"])
        T_star_C.append(t_peak)
        C_max.append(c_peak)
    T_star_C = np.array(T_star_C)
    C_max = np.array(C_max)

    # T*(L) = T_c + a/L  (nu=1): fit intercept as an independent check of T_c
    slope_c, intercept_c = np.polyfit(1.0 / L_arr, T_star_C, 1)
    # C_max(L) ~ A ln(L) + B  (alpha=0 log divergence)
    slope_lnC, intercept_lnC = np.polyfit(np.log(L_arr), C_max, 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(1.0 / L_arr, T_star_C, "o", label="simulated T*(L)")
    x_fit = np.linspace(0, 1.0 / L_arr.min() * 1.1, 50)
    axes[0].plot(x_fit, intercept_c + slope_c * x_fit, "r-",
                 label=f"fit: T_c(fit)={intercept_c:.4f} (exact={TC:.4f})")
    axes[0].axhline(TC, color="k", ls="--", lw=1, label="exact T_c")
    axes[0].set_xlabel("1/L")
    axes[0].set_ylabel("T* (specific-heat peak location)")
    axes[0].set_title("Specific-heat peak DRIFTS to T_c as L^-1 (nu=1)")
    axes[0].legend(fontsize=8)

    axes[1].plot(L_arr, C_max, "o", label="simulated C_max(L)")
    L_fine = np.linspace(L_arr.min(), L_arr.max(), 50)
    axes[1].plot(L_fine, intercept_lnC + slope_lnC * np.log(L_fine), "r-",
                 label=f"fit: {slope_lnC:.3f}*ln(L) + {intercept_lnC:.3f}")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("L")
    axes[1].set_ylabel("C_max (peak specific heat)")
    axes[1].set_title("Peak height GROWS ~ln(L) (alpha=0 log divergence)")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "specific_heat_peak_scaling.png"), dpi=150)
    plt.close()

    # ---------------- 6. Susceptibility peak scaling ----------------
    T_star_chi, chi_max = [], []
    for L in L_values:
        d = by_L[L]
        t_peak, chi_peak = quadratic_peak(d["T"], d["susceptibility_mean"])
        T_star_chi.append(t_peak)
        chi_max.append(chi_peak)
    T_star_chi = np.array(T_star_chi)
    chi_max = np.array(chi_max)

    slope_chi, intercept_chi = np.polyfit(1.0 / L_arr, T_star_chi, 1)
    # chi_max(L) ~ L^(gamma/nu): fit slope of ln(chi_max) vs ln(L)
    gamma_nu_fit, ln_amp = np.polyfit(np.log(L_arr), np.log(chi_max), 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(1.0 / L_arr, T_star_chi, "o", label="simulated T*(L)")
    axes[0].plot(x_fit, intercept_chi + slope_chi * x_fit, "r-",
                 label=f"fit: T_c(fit)={intercept_chi:.4f} (exact={TC:.4f})")
    axes[0].axhline(TC, color="k", ls="--", lw=1, label="exact T_c")
    axes[0].set_xlabel("1/L")
    axes[0].set_ylabel("T* (susceptibility peak location)")
    axes[0].set_title("Susceptibility peak DRIFTS to T_c as L^-1 (nu=1)")
    axes[0].legend(fontsize=8)

    axes[1].loglog(L_arr, chi_max, "o", label="simulated chi_max(L)")
    axes[1].loglog(L_fine, np.exp(ln_amp) * L_fine ** gamma_nu_fit, "r-",
                    label=f"fit: L^{gamma_nu_fit:.3f} (exact gamma/nu=1.750)")
    axes[1].set_xlabel("L")
    axes[1].set_ylabel("chi_max (peak susceptibility, log-log)")
    axes[1].set_title("Susceptibility peak GROWS as power law L^(gamma/nu)")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "susceptibility_peak_scaling.png"), dpi=150)
    plt.close()

    # ---------------- 7. Magnetization scaling AT T_c ----------------
    m_at_tc = np.array([np.interp(TC, by_L[L]["T"], by_L[L]["avg_M_mean"]) for L in L_values])
    beta_nu_fit, ln_amp_m = np.polyfit(np.log(L_arr), np.log(m_at_tc), 1)

    plt.figure(figsize=(6, 5))
    plt.loglog(L_arr, m_at_tc, "o", label="simulated m(T_c, L)")
    plt.loglog(L_fine, np.exp(ln_amp_m) * L_fine ** beta_nu_fit, "r-",
               label=f"fit: L^{beta_nu_fit:.3f} (exact -beta/nu=-0.125)")
    plt.xlabel("L")
    plt.ylabel("<|M|>(T_c) per site, log-log")
    plt.title("Magnetization at T_c decays as L^(-beta/nu)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "magnetization_scaling.png"), dpi=150)
    plt.close()

    # ---------------- 8a. Data collapse: magnetization ----------------
    plt.figure(figsize=(7, 5))
    for L, c in zip(L_values, colors):
        d = by_L[L]
        x = (d["T"] - TC) * L ** (1.0 / NU)
        y = d["avg_M_mean"] * L ** (BETA / NU)
        plt.plot(x, y, "o", ms=3, color=c, label=f"L={L}", alpha=0.8)
    plt.xlim(-30, 30)
    plt.xlabel(r"scaling variable  $x = (T-T_c)\,L^{1/\nu}$   ($\nu=1$, exact)")
    plt.ylabel(r"$\langle|M|\rangle \cdot L^{\beta/\nu}$   ($\beta/\nu=1/8$, exact)")
    plt.title("Finite-size data collapse: magnetization (exact Onsager exponents)")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "data_collapse_magnetization.png"), dpi=150)
    plt.close()

    # ---------------- 8b. Data collapse: susceptibility ----------------
    plt.figure(figsize=(7, 5))
    for L, c in zip(L_values, colors):
        d = by_L[L]
        x = (d["T"] - TC) * L ** (1.0 / NU)
        y = d["susceptibility_mean"] * L ** (-GAMMA / NU)
        plt.plot(x, y, "o", ms=3, color=c, label=f"L={L}", alpha=0.8)
    plt.xlim(-30, 30)
    plt.xlabel(r"scaling variable  $x = (T-T_c)\,L^{1/\nu}$   ($\nu=1$, exact)")
    plt.ylabel(r"$\chi \cdot L^{-\gamma/\nu}$   ($\gamma/\nu=7/4$, exact)")
    plt.title("Finite-size data collapse: susceptibility (exact Onsager exponents)")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "data_collapse_susceptibility.png"), dpi=150)
    plt.close()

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
        plt.axvline(meta["EQ_SWEEPS"], color="r", ls="--",
                    label=f'end of equilibration ({meta["EQ_SWEEPS"]} sweeps)')
        plt.xlabel("sweep (Swendsen-Wang)")
        plt.ylabel("energy per site")
        plt.title("Burn-in diagnostic at T_c (hardest equilibration point)")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "burnin_diagnostic.png"), dpi=150)
        plt.close()

    print("All figures written to", FIG_DIR)
    print(f"\nExact T_c (Onsager) = {TC:.6f}")
    print("\nSpecific-heat peak summary (T* should drift to T_c as 1/L; C_max should GROW ~ln L):")
    for L, t, c in zip(L_values, T_star_C, C_max):
        print(f"  L={L:5d}  T*={t:.4f}  C_max={c:.4f}")
    print(f"  fit: T_c(L->inf) = {intercept_c:.4f}  (exact {TC:.4f})")
    print(f"  fit: C_max ~ {slope_lnC:.3f} * ln(L) + {intercept_lnC:.3f}")
    print("\nSusceptibility peak summary (T* should drift to T_c as 1/L; chi_max should grow as L^1.75):")
    for L, t, x in zip(L_values, T_star_chi, chi_max):
        print(f"  L={L:5d}  T*={t:.4f}  chi_max={x:.4f}")
    print(f"  fit: T_c(L->inf) = {intercept_chi:.4f}  (exact {TC:.4f})")
    print(f"  fit: gamma/nu = {gamma_nu_fit:.4f}  (exact 1.750)")
    print(f"\nMagnetization at T_c: fit -beta/nu = {beta_nu_fit:.4f}  (exact -0.125)")


if __name__ == "__main__":
    main()
