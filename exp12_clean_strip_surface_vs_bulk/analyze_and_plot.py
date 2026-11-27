"""
Analysis & plotting for Experiment 12 (clean-strip surface vs. bulk
magnetization), mirroring exp11_interface_vs_bulk_magnetization/
analyze_and_plot.py for direct side-by-side comparison.

Produces, per r:
  1. magnetization_surface_vs_bulk_r{r}.png -- <|m|> vs T for surface,
     bulk, and system total, replica-averaged with SEM error bars.
  2. row_profile_r{r}.png -- <|m|> vs. distance from the NEAREST edge
     (folds top/bottom symmetry together), at 0.8/1.0/1.4 x T_c(exact).
     No sparse-row cutoff needed here (unlike exp11) -- every row has
     exactly Lx particles by construction, no roughness-driven sparsity.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
FIG_DIR = os.path.join(HERE, "figures")

TC_EXACT = 2.0 / np.log(1.0 + np.sqrt(2.0))

COLORS = {"total": "#444444", "bulk": "#1f77b4", "surface": "#d62728"}


def plot_magnetization_curves(summary):
    os.makedirs(FIG_DIR, exist_ok=True)
    for r, g in summary.groupby("r"):
        stats = g.groupby("T").agg(
            M_mean=("avg_M_total", "mean"), M_sem=("avg_M_total", "sem"),
            surf_mean=("m_surface", "mean"), surf_sem=("m_surface", "sem"),
            bulk_mean=("m_bulk", "mean"), bulk_sem=("m_bulk", "sem"),
        ).reset_index().sort_values("T")

        band_width = g["band_width"].iloc[0]
        fig, ax = plt.subplots(figsize=(6.5, 5))
        ax.errorbar(stats["T"], stats["M_mean"], yerr=stats["M_sem"],
                     marker="o", ms=4, lw=1.5, color=COLORS["total"],
                     label="system total")
        ax.errorbar(stats["T"], stats["bulk_mean"], yerr=stats["bulk_sem"],
                     marker="s", ms=4, lw=1.5, color=COLORS["bulk"],
                     label=f"bulk (>{band_width:.1f} rows from both edges)")
        ax.errorbar(stats["T"], stats["surf_mean"], yerr=stats["surf_sem"],
                     marker="^", ms=4, lw=1.5, color=COLORS["surface"],
                     label=f"surface (<={band_width:.1f} rows from either edge)")
        ax.axvline(TC_EXACT, color="gray", ls="--", lw=1,
                    label=f"T_c (exact Onsager) = {TC_EXACT:.4f}")
        ax.set_xlabel("T")
        ax.set_ylabel("<|m|> per particle")
        ax.set_title(f"Surface vs. bulk magnetization, clean strip, r={r}, L=256")
        ax.legend(fontsize=8)
        ax.set_ylim(-0.02, 1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f"magnetization_surface_vs_bulk_r{r}.png"), dpi=150)
        plt.close(fig)


def plot_row_profiles(profile):
    os.makedirs(FIG_DIR, exist_ok=True)
    for r, gr in profile.groupby("r"):
        Ts = sorted(gr["T"].unique())
        target_factors = [0.8, 1.0, 1.4]
        chosen = [min(Ts, key=lambda t: abs(t - f * TC_EXACT)) for f in target_factors]

        fig, ax = plt.subplots(figsize=(7, 5))
        for T, color in zip(chosen, ["#2ca02c", "#9467bd", "#ff7f0e"]):
            sub = gr[gr["T"] == T]
            grouped = sub.groupby("dist_from_edge")["avg_row_abs_m"].mean()
            ax.plot(grouped.index, grouped.values, marker=".", ms=3, lw=1,
                     color=color, label=f"T={T:.3f} (T/T_c={T/TC_EXACT:.2f})")

        ax.set_xlabel("distance from nearest edge (0 = at either boundary)")
        ax.set_ylabel("<|m|> per particle, row-local")
        ax.set_title(f"Row-resolved magnetization profile, clean strip, r={r}, L=256\n"
                      f"(top/bottom folded together by symmetry)")
        ax.legend(fontsize=8)
        ax.set_ylim(-0.02, 1.05)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f"row_profile_r{r}.png"), dpi=150)
        plt.close(fig)


def main():
    summary = pd.read_csv(os.path.join(DATA_DIR, "summary_surface_bulk.csv"))
    profile = pd.read_csv(os.path.join(DATA_DIR, "profile_surface_bulk.csv"))
    plot_magnetization_curves(summary)
    plot_row_profiles(profile)
    print("Figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
