"""
Analysis & plotting for Experiment 16, 3D Step 3 (full 3D porous film).
First-pass scoping run -- only 2 L per r, so this reports peak locations
and qualitative growth, not a finite-size-extrapolated T_c(r) or fitted
exponents (would need a 3rd L point at minimum, same lesson as every
earlier extrapolation in this project).
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
FIG_DIR = os.path.join(HERE, "figures")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    df = pd.read_csv(os.path.join(DATA_DIR, "raw_results_study16.csv"))
    stats = df.groupby(["r", "L", "T"]).agg(
        chi_mean=("susceptibility", "mean"), chi_sem=("susceptibility", "sem"),
        M_mean=("avg_M", "mean")).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = {16: "#1f77b4", 24: "#d62728"}
    for ax, r in zip(axes, [0.125, 0.5]):
        for L in [16, 24]:
            g = stats[(stats.r == r) & (stats.L == L)].sort_values("T")
            ax.errorbar(g["T"], g["chi_mean"], yerr=g["chi_sem"], marker="o", ms=3,
                         lw=1, color=colors[L], label=f"L={L}")
        ax.set_xlabel("T")
        ax.set_ylabel("susceptibility")
        ax.set_title(f"3D porous film, r={r}")
        ax.legend(fontsize=8)
    fig.suptitle("Experiment 16: 3D porous-film susceptibility (first-pass scoping grid)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "susceptibility_vs_T.png"), dpi=150)
    plt.close(fig)

    print("Peak summary:")
    for r in [0.125, 0.5]:
        for L in [16, 24]:
            g = stats[(stats.r == r) & (stats.L == L)].sort_values("T")
            i = g["chi_mean"].values.argmax()
            print(f"  r={r} L={L}: T*={g['T'].values[i]:.3f}  "
                  f"chi_max={g['chi_mean'].values[i]:.2f}+/-{g['chi_sem'].values[i]:.2f}")
    print("Figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
