"""
Analysis & plotting for Experiment 14, Step 0 (3D bulk validation control).

Mirrors exp2_2D_finite_size_scaling and exp9_clean_rectangular_strip_control's
analysis pattern: locate the susceptibility peak per L (quadratic fit around
the grid max), extrapolate T*(L) = T_c + a/L^(1/nu) to get a fitted T_c,
fit chi_max(L) ~ L^(gamma/nu) and M(T_c, L) ~ L^(-beta/nu) via log-log
regression, and compare all three against the literature 3D Ising values.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
FIG_DIR = os.path.join(HERE, "figures")


def quadratic_peak(T, y):
    """Fit a quadratic through the 5 points around the grid max and return
    the vertex (T*, y*). Falls back to the raw grid max if the vertex fit
    is degenerate."""
    i = int(np.argmax(y))
    lo, hi = max(0, i - 2), min(len(T), i + 3)
    Tw, yw = T[lo:hi], y[lo:hi]
    if len(Tw) < 3:
        return T[i], y[i]
    coeffs = np.polyfit(Tw, yw, 2)
    a, b, _ = coeffs
    if a >= 0:
        return T[i], y[i]
    Tstar = -b / (2 * a)
    if Tstar < Tw.min() or Tstar > Tw.max():
        return T[i], y[i]
    ystar = np.polyval(coeffs, Tstar)
    return Tstar, ystar


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    df = pd.read_csv(os.path.join(DATA_DIR, "raw_results_study14.csv"))
    with open(os.path.join(DATA_DIR, "metadata_study14.json")) as f:
        meta = json.load(f)
    TC_LIT = meta["TC_LIT"]
    GAMMA_OVER_NU_LIT = meta["GAMMA_OVER_NU_LIT"]
    BETA_OVER_NU_LIT = meta["BETA_OVER_NU_LIT"]
    INV_NU_LIT = meta["INV_NU_LIT"]

    stats = df.groupby(["L", "T"]).agg(
        chi_mean=("susceptibility", "mean"), chi_sem=("susceptibility", "sem"),
        C_mean=("specific_heat", "mean"),
        M_mean=("avg_M", "mean"),
    ).reset_index()

    L_values = sorted(stats["L"].unique())

    # --- susceptibility curves ---
    fig, ax = plt.subplots(figsize=(6.5, 5))
    peak_data = []
    for L in L_values:
        g = stats[stats["L"] == L].sort_values("T")
        ax.errorbar(g["T"], g["chi_mean"], yerr=g["chi_sem"], marker="o", ms=3,
                     lw=1, label=f"L={L}")
        Tstar, chi_star = quadratic_peak(g["T"].values, g["chi_mean"].values)
        peak_data.append((L, Tstar, chi_star))
    ax.axvline(TC_LIT, color="gray", ls="--", lw=1, label=f"T_c (lit.) = {TC_LIT}")
    ax.set_xlabel("T")
    ax.set_ylabel("susceptibility")
    ax.set_title("Experiment 14: 3D bulk susceptibility vs. T")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "susceptibility_vs_T.png"), dpi=150)
    plt.close(fig)

    peak_df = pd.DataFrame(peak_data, columns=["L", "Tstar", "chi_star"])

    # --- T_c(L) = T_c + a/L^(1/nu) extrapolation ---
    x = 1.0 / peak_df["L"].values ** INV_NU_LIT
    y = peak_df["Tstar"].values
    a_fit, Tc_fit = np.polyfit(x, y, 1)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(x, y, "o", ms=6)
    xx = np.linspace(0, x.max() * 1.1, 50)
    ax.plot(xx, Tc_fit + a_fit * xx, "-", lw=1,
             label=f"fit: T_c={Tc_fit:.4f}")
    ax.axhline(TC_LIT, color="gray", ls="--", lw=1, label=f"T_c (lit.) = {TC_LIT}")
    ax.set_xlabel(f"1/L^(1/nu), nu={1/INV_NU_LIT:.4f} (lit.)")
    ax.set_ylabel("T*(L) (peak location)")
    ax.set_title("Experiment 14: T_c extrapolation")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "Tc_extrapolation.png"), dpi=150)
    plt.close(fig)

    # --- chi_max(L) ~ L^(gamma/nu) ---
    logL = np.log(peak_df["L"].values)
    log_chi = np.log(peak_df["chi_star"].values)
    gamma_over_nu_fit, logA = np.polyfit(logL, log_chi, 1)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(peak_df["L"], peak_df["chi_star"], "o", ms=6)
    LL = np.linspace(peak_df["L"].min(), peak_df["L"].max(), 50)
    ax.plot(LL, np.exp(logA) * LL ** gamma_over_nu_fit, "-", lw=1,
             label=f"fit: gamma/nu={gamma_over_nu_fit:.3f}")
    ax.plot(LL, np.exp(logA) * LL ** GAMMA_OVER_NU_LIT, "--", lw=1, color="gray",
             label=f"lit. gamma/nu={GAMMA_OVER_NU_LIT:.3f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("L")
    ax.set_ylabel("chi_max")
    ax.set_title("Experiment 14: susceptibility peak-height scaling")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "chi_max_scaling.png"), dpi=150)
    plt.close(fig)

    # --- M(T_c, L) ~ L^(-beta/nu) ---
    M_at_Tc = []
    for L in L_values:
        g = stats[stats["L"] == L].sort_values("T")
        M_interp = np.interp(Tc_fit, g["T"], g["M_mean"])
        M_at_Tc.append(M_interp)
    M_at_Tc = np.array(M_at_Tc)
    neg_beta_over_nu_fit, logB = np.polyfit(logL, np.log(M_at_Tc), 1)
    beta_over_nu_fit = -neg_beta_over_nu_fit

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(L_values, M_at_Tc, "o", ms=6)
    ax.plot(LL, np.exp(logB) * LL ** neg_beta_over_nu_fit, "-", lw=1,
             label=f"fit: beta/nu={beta_over_nu_fit:.3f}")
    ax.plot(LL, np.exp(logB) * LL ** (-BETA_OVER_NU_LIT), "--", lw=1, color="gray",
             label=f"lit. beta/nu={BETA_OVER_NU_LIT:.3f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("L")
    ax.set_ylabel("M(T_c fit)")
    ax.set_title("Experiment 14: magnetization-at-T_c scaling")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "M_at_Tc_scaling.png"), dpi=150)
    plt.close(fig)

    print(f"T_c(fit) = {Tc_fit:.4f}  (lit. {TC_LIT})")
    print(f"gamma/nu(fit) = {gamma_over_nu_fit:.4f}  (lit. {GAMMA_OVER_NU_LIT:.4f})")
    print(f"beta/nu(fit) = {beta_over_nu_fit:.4f}  (lit. {BETA_OVER_NU_LIT:.4f})")
    print("Figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
