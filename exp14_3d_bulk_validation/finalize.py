"""
Final analysis for Experiment 14 Step 0: combines the well-resolved coarse
data (L=8,12 -- grid spacing was already narrower than the peak width
there) with the fine-grid-corrected data (L=16,24,32 -- see
refine_peak_grid.py) into one finite-size-scaling fit, and produces a
before/after comparison figure documenting the same grid-resolution
artifact exp9 and exp10 already caught, now found (and fixed) on the very
first 3D run.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_and_plot import quadratic_peak

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
FIG_DIR = os.path.join(HERE, "figures")

with open(os.path.join(DATA_DIR, "metadata_study14.json")) as f:
    meta = json.load(f)
TC_LIT = meta["TC_LIT"]
GAMMA_OVER_NU_LIT = meta["GAMMA_OVER_NU_LIT"]
BETA_OVER_NU_LIT = meta["BETA_OVER_NU_LIT"]
INV_NU_LIT = meta["INV_NU_LIT"]


def peaks_from(df):
    stats = df.groupby(["L", "T"]).agg(
        chi_mean=("susceptibility", "mean"), M_mean=("avg_M", "mean")).reset_index()
    out = {}
    for L in sorted(stats["L"].unique()):
        g = stats[stats["L"] == L].sort_values("T")
        Tstar, chi_star = quadratic_peak(g["T"].values, g["chi_mean"].values)
        out[L] = dict(Tstar=Tstar, chi_star=chi_star, stats=g)
    return out


def fit_all(peaks):
    Ls = sorted(peaks.keys())
    logL = np.log(Ls)
    log_chi = np.log([peaks[L]["chi_star"] for L in Ls])
    gamma_over_nu_fit, logA = np.polyfit(logL, log_chi, 1)

    x = 1.0 / np.array(Ls) ** INV_NU_LIT
    y = np.array([peaks[L]["Tstar"] for L in Ls])
    a_fit, Tc_fit = np.polyfit(x, y, 1)

    M_at_Tc = []
    for L in Ls:
        g = peaks[L]["stats"]
        M_at_Tc.append(np.interp(Tc_fit, g["T"], g["M_mean"]))
    neg_beta_over_nu_fit, logB = np.polyfit(logL, np.log(M_at_Tc), 1)

    local_exp = [np.log(peaks[L2]["chi_star"] / peaks[L1]["chi_star"]) / np.log(L2 / L1)
                 for L1, L2 in zip(Ls[:-1], Ls[1:])]

    return dict(Ls=Ls, Tc_fit=Tc_fit, gamma_over_nu_fit=gamma_over_nu_fit,
                beta_over_nu_fit=-neg_beta_over_nu_fit, local_exp=local_exp)


def main():
    coarse = pd.read_csv(os.path.join(DATA_DIR, "raw_results_study14.csv"))
    fine = pd.read_csv(os.path.join(DATA_DIR, "raw_results_study14_fine.csv"))

    peaks_before = peaks_from(coarse)  # all-coarse, for comparison
    combined = pd.concat([coarse[coarse.L.isin([8, 12])], fine], ignore_index=True)
    peaks_after = peaks_from(combined)  # coarse (L=8,12) + fine (L=16,24,32)

    fit_before = fit_all(peaks_before)
    fit_after = fit_all(peaks_after)

    print("BEFORE (all-coarse grid):")
    print(f"  T_c(fit)={fit_before['Tc_fit']:.4f}  gamma/nu={fit_before['gamma_over_nu_fit']:.4f}  "
          f"beta/nu={fit_before['beta_over_nu_fit']:.4f}")
    print(f"  local exponents: {[f'{v:.3f}' for v in fit_before['local_exp']]}")
    print("AFTER (fine grid for L=16,24,32):")
    print(f"  T_c(fit)={fit_after['Tc_fit']:.4f}  gamma/nu={fit_after['gamma_over_nu_fit']:.4f}  "
          f"beta/nu={fit_after['beta_over_nu_fit']:.4f}")
    print(f"  local exponents: {[f'{v:.3f}' for v in fit_after['local_exp']]}")
    print(f"Literature: T_c={TC_LIT}  gamma/nu={GAMMA_OVER_NU_LIT:.4f}  beta/nu={BETA_OVER_NU_LIT:.4f}")

    # before/after local-exponent comparison figure
    fig, ax = plt.subplots(figsize=(6.5, 5))
    Ls = fit_before["Ls"]
    pair_labels = [f"{L1}->{L2}" for L1, L2 in zip(Ls[:-1], Ls[1:])]
    x = np.arange(len(pair_labels))
    ax.plot(x, fit_before["local_exp"], "o-", label="BEFORE (coarse grid)", color="#d62728")
    ax.plot(x, fit_after["local_exp"], "s-", label="AFTER (fine grid, L>=16)", color="#1f77b4")
    ax.axhline(GAMMA_OVER_NU_LIT, color="gray", ls="--", lw=1,
                label=f"literature gamma/nu={GAMMA_OVER_NU_LIT:.3f}")
    ax.set_xticks(x)
    ax.set_xticklabels(pair_labels)
    ax.set_xlabel("L doubling pair")
    ax.set_ylabel("local gamma/nu")
    ax.set_title("Experiment 14: fine-grid fix, local exponent before/after")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "local_exponent_before_after.png"), dpi=150)
    plt.close(fig)

    # T_c extrapolation -- OVERWRITES analyze_and_plot.py's stale coarse-grid
    # version so the figures directory only ever has one, current version of
    # each named plot (see project rule: always update ALL figures when an
    # experiment's data is corrected, not just the ones directly discussed).
    fig, ax = plt.subplots(figsize=(6, 5))
    Ls_arr = np.array(fit_after["Ls"])
    x = 1.0 / Ls_arr ** INV_NU_LIT
    y = np.array([peaks_after[L]["Tstar"] for L in fit_after["Ls"]])
    ax.plot(x, y, "o", ms=6)
    xx = np.linspace(0, x.max() * 1.1, 50)
    coeffs = np.polyfit(x, y, 1)
    ax.plot(xx, np.polyval(coeffs, xx), "-", lw=1, label=f"fit: T_c={fit_after['Tc_fit']:.4f}")
    ax.axhline(TC_LIT, color="gray", ls="--", lw=1, label=f"T_c (lit.) = {TC_LIT}")
    ax.set_xlabel(f"1/L^(1/nu), nu={1/INV_NU_LIT:.4f} (lit.)")
    ax.set_ylabel("T*(L) (peak location, fine-grid corrected)")
    ax.set_title("Experiment 14: T_c extrapolation (fine-grid corrected)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "Tc_extrapolation.png"), dpi=150)
    plt.close(fig)

    # susceptibility curves -- overwrites the stale coarse-grid version
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for L in Ls:
        g = peaks_after[L]["stats"]
        ax.plot(g["T"], g["chi_mean"], "o-", ms=3, lw=1, label=f"L={L}")
    ax.axvline(TC_LIT, color="gray", ls="--", lw=1, label=f"T_c (lit.) = {TC_LIT}")
    ax.set_xlabel("T")
    ax.set_ylabel("susceptibility")
    ax.set_title("Experiment 14: 3D bulk susceptibility (fine-grid corrected)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "susceptibility_vs_T.png"), dpi=150)
    plt.close(fig)

    # chi_max(L) ~ L^(gamma/nu) -- overwrites the stale coarse-grid version
    # (analyze_and_plot.py's original had gamma/nu=1.807; corrected=2.014)
    logL_arr = np.log(Ls_arr)
    log_chi_arr = np.array([np.log(peaks_after[L]["chi_star"]) for L in fit_after["Ls"]])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(Ls_arr, np.exp(log_chi_arr), "o", ms=6, label="simulated chi_max(L)")
    LL = np.linspace(Ls_arr.min(), Ls_arr.max(), 50)
    logA = log_chi_arr[0] - fit_after["gamma_over_nu_fit"] * logL_arr[0]
    ax.plot(LL, np.exp(logA) * LL ** fit_after["gamma_over_nu_fit"], "-", lw=1,
             label=f"fit: gamma/nu={fit_after['gamma_over_nu_fit']:.3f}")
    ax.plot(LL, np.exp(logA) * LL ** GAMMA_OVER_NU_LIT, "--", lw=1, color="gray",
             label=f"lit. gamma/nu={GAMMA_OVER_NU_LIT:.3f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("L"); ax.set_ylabel("chi_max")
    ax.set_title("Experiment 14: susceptibility peak-height scaling (fine-grid corrected)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "chi_max_scaling.png"), dpi=150)
    plt.close(fig)

    # M(T_c, L) ~ L^(-beta/nu) -- overwrites the stale coarse-grid version
    # (original had beta/nu=0.436; corrected=0.445 -- barely moved, since
    # M(T) is smooth and wasn't grid-under-resolved the way chi(T) was, but
    # regenerated anyway for consistency with the corrected T_c(fit) used
    # to interpolate M at, and per the "always update all figures" rule)
    M_at_Tc_arr = []
    for L in fit_after["Ls"]:
        g = peaks_after[L]["stats"]
        M_at_Tc_arr.append(np.interp(fit_after["Tc_fit"], g["T"], g["M_mean"]))
    M_at_Tc_arr = np.array(M_at_Tc_arr)
    logB = np.log(M_at_Tc_arr[0]) - (-fit_after["beta_over_nu_fit"]) * logL_arr[0]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(Ls_arr, M_at_Tc_arr, "o", ms=6, label="simulated M(T_c fit, L)")
    ax.plot(LL, np.exp(logB) * LL ** (-fit_after["beta_over_nu_fit"]), "-", lw=1,
             label=f"fit: beta/nu={fit_after['beta_over_nu_fit']:.3f}")
    ax.plot(LL, np.exp(logB) * LL ** (-BETA_OVER_NU_LIT), "--", lw=1, color="gray",
             label=f"lit. beta/nu={BETA_OVER_NU_LIT:.3f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("L"); ax.set_ylabel("M(T_c fit)")
    ax.set_title("Experiment 14: magnetization-at-T_c scaling (fine-grid corrected)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "M_at_Tc_scaling.png"), dpi=150)
    plt.close(fig)

    print("All figures (chi_max_scaling, M_at_Tc_scaling, susceptibility_vs_T, "
          "Tc_extrapolation, local_exponent_before_after) written/overwritten "
          "with fine-grid-corrected data.")


if __name__ == "__main__":
    main()
