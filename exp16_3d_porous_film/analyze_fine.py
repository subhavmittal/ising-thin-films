"""
Analysis for exp16's fine-grid finite-size push (L=16,24,32,40).
Tests: (1) does T_c(r) converge across r as L grows (expected, mirrors
exp9/exp10's 2D finding), (2) do exponents match exp14's pure 3D Ising
values (Harris criterion predicts NOT, see
the project notes on the Harris criterion in 3D).
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "../exp14_3d_bulk_validation")
from analyze_and_plot import quadratic_peak

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
FIG_DIR = os.path.join(HERE, "figures")

TC_LIT_PURE = 4.5115
GAMMA_OVER_NU_LIT_PURE = 1.9635
INV_NU_LIT_PURE = 1.0 / 0.6301
L_VALUES = [16, 24, 32, 40]
R_VALUES = [0.125, 0.5]


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    df = pd.read_csv(os.path.join(DATA_DIR, "raw_results_study16_fine.csv"))
    stats = df.groupby(["r", "L", "T"]).agg(
        chi_mean=("susceptibility", "mean"), chi_sem=("susceptibility", "sem")).reset_index()

    results = {}
    for r in R_VALUES:
        peaks = {}
        for L in L_VALUES:
            g = stats[(stats.r == r) & (stats.L == L)].sort_values("T")
            Tstar, chi_star = quadratic_peak(g["T"].values, g["chi_mean"].values)
            peaks[L] = dict(Tstar=Tstar, chi_star=chi_star, stats=g)

        x = 1.0 / np.array(L_VALUES, dtype=float) ** INV_NU_LIT_PURE
        y = np.array([peaks[L]["Tstar"] for L in L_VALUES])
        a_fit, Tc_fit = np.polyfit(x, y, 1)

        logL = np.log(L_VALUES)
        log_chi = np.log([peaks[L]["chi_star"] for L in L_VALUES])
        gamma_over_nu_fit, logA = np.polyfit(logL, log_chi, 1)

        local_exp = [np.log(peaks[L2]["chi_star"] / peaks[L1]["chi_star"]) / np.log(L2 / L1)
                     for L1, L2 in zip(L_VALUES[:-1], L_VALUES[1:])]

        results[r] = dict(peaks=peaks, Tc_fit=Tc_fit, gamma_over_nu_fit=gamma_over_nu_fit,
                           logA=logA, local_exp=local_exp)

    # susceptibility curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, r in zip(axes, R_VALUES):
        for L in L_VALUES:
            g = results[r]["peaks"][L]["stats"]
            ax.errorbar(g["T"], g["chi_mean"], yerr=g["chi_sem"], marker="o", ms=3,
                         lw=1, label=f"L={L}")
        ax.axvline(results[r]["Tc_fit"], color="gray", ls="--", lw=1,
                    label=f"T_c(fit)={results[r]['Tc_fit']:.3f}")
        ax.set_xlabel("T"); ax.set_ylabel("susceptibility")
        ax.set_title(f"r={r}")
        ax.legend(fontsize=8)
    fig.suptitle("Experiment 16 (fine grid): 3D porous-film susceptibility")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "susceptibility_vs_T_fine.png"), dpi=150)
    plt.close(fig)

    # T_c(r) convergence check
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for r, color in zip(R_VALUES, ["#1f77b4", "#d62728"]):
        x = 1.0 / np.array(L_VALUES, dtype=float) ** INV_NU_LIT_PURE
        y = np.array([results[r]["peaks"][L]["Tstar"] for L in L_VALUES])
        ax.plot(x, y, "o", ms=6, color=color, label=f"r={r} data")
        xx = np.linspace(0, x.max() * 1.1, 50)
        a_fit = np.polyfit(x, y, 1)
        ax.plot(xx, np.polyval(a_fit, xx), "-", lw=1, color=color,
                 label=f"r={r} fit: T_c={results[r]['Tc_fit']:.4f}")
    ax.set_xlabel(f"1/L^(1/nu), nu={1/INV_NU_LIT_PURE:.4f} (pure 3D lit., assumed)")
    ax.set_ylabel("T*(L)")
    ax.set_title("Experiment 16: T_c(r) convergence check across r")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "Tc_r_convergence.png"), dpi=150)
    plt.close(fig)

    # local exponent stability check, both r vs. pure 3D reference
    fig, ax = plt.subplots(figsize=(6.5, 5))
    pair_labels = [f"{L1}->{L2}" for L1, L2 in zip(L_VALUES[:-1], L_VALUES[1:])]
    xpos = np.arange(len(pair_labels))
    for r, color, marker in zip(R_VALUES, ["#1f77b4", "#d62728"], ["o", "s"]):
        ax.plot(xpos, results[r]["local_exp"], marker + "-", color=color, label=f"r={r}")
    ax.axhline(GAMMA_OVER_NU_LIT_PURE, color="gray", ls="--", lw=1,
                label=f"pure 3D Ising gamma/nu={GAMMA_OVER_NU_LIT_PURE:.3f}")
    ax.set_xticks(xpos); ax.set_xticklabels(pair_labels)
    ax.set_xlabel("L doubling-ish pair")
    ax.set_ylabel("local gamma/nu")
    ax.set_title("Experiment 16: local exponent stability, porous 3D vs. pure 3D")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "local_exponent_vs_pure_3d.png"), dpi=150)
    plt.close(fig)

    print(f"{'r':>8} {'Tc_fit':>10} {'gamma/nu(global)':>18}")
    for r in R_VALUES:
        print(f"{r:>8} {results[r]['Tc_fit']:>10.4f} {results[r]['gamma_over_nu_fit']:>18.4f}")
    print(f"Pure 3D reference: T_c={TC_LIT_PURE}, gamma/nu={GAMMA_OVER_NU_LIT_PURE}")
    print("Figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
