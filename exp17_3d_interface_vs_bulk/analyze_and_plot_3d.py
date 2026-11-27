"""
Analysis & plotting for Experiment 17 (3D interface vs. bulk magnetization).
Direct 3D generalization of exp11's analyze_and_plot.py.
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

TC_FIT = {0.125: 1.251, 0.5: 1.210}
MIN_POOLED_N_ROW = 50

COLORS = {"total": "#444444", "bulk": "#1f77b4", "interface": "#d62728"}


def plot_magnetization_curves(summary):
    os.makedirs(FIG_DIR, exist_ok=True)
    for r, g in summary.groupby("r"):
        stats = g.groupby("T").agg(
            M_mean=("avg_M_total", "mean"), M_sem=("avg_M_total", "sem"),
            int_mean=("m_interface", "mean"), int_sem=("m_interface", "sem"),
            bulk_mean=("m_bulk", "mean"), bulk_sem=("m_bulk", "sem"),
        ).reset_index().sort_values("T")

        fig, ax = plt.subplots(figsize=(6.5, 5))
        ax.errorbar(stats["T"], stats["M_mean"], yerr=stats["M_sem"],
                     marker="o", ms=4, lw=1.5, color=COLORS["total"], label="system total")
        ax.errorbar(stats["T"], stats["bulk_mean"], yerr=stats["bulk_sem"],
                     marker="s", ms=4, lw=1.5, color=COLORS["bulk"],
                     label="bulk (>std_h from both edges)")
        ax.errorbar(stats["T"], stats["int_mean"], yerr=stats["int_sem"],
                     marker="^", ms=4, lw=1.5, color=COLORS["interface"],
                     label="interface (<=std_h)")
        ax.axvline(TC_FIT[r], color="gray", ls="--", lw=1, label=f"T_c(r={r}) fit = {TC_FIT[r]:.3f}")
        ax.set_xlabel("T"); ax.set_ylabel("<|m|> per particle")
        ax.set_title(f"3D: interface vs. bulk magnetization, r={r}, L=40")
        ax.legend(fontsize=8)
        ax.set_ylim(-0.02, 1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f"magnetization_interface_vs_bulk_r{r}.png"), dpi=150)
        plt.close(fig)


def plot_row_profiles(profile, summary):
    os.makedirs(FIG_DIR, exist_ok=True)
    std_h_by_r = summary.drop_duplicates(["r", "replica"]).groupby("r")["std_h"].mean()
    for r, gr in profile.groupby("r"):
        Ts = sorted(gr["T"].unique())
        target_factors = [0.8, 1.0, 1.4]
        chosen = [min(Ts, key=lambda t: abs(t - f * TC_FIT[r])) for f in target_factors]

        fig, ax = plt.subplots(figsize=(7, 5))
        for T, color in zip(chosen, ["#2ca02c", "#9467bd", "#ff7f0e"]):
            sub = gr[gr["T"] == T].copy()
            sub["rel_y_bin"] = sub["rel_y"].round().astype(int)
            binned = sub.groupby("rel_y_bin")
            pooled_N = binned["N_row"].sum()
            grouped = binned.apply(lambda d: np.average(d["avg_row_abs_m"], weights=d["N_row"]))
            keep = pooled_N >= MIN_POOLED_N_ROW
            grouped = grouped[keep]
            ax.plot(grouped.index, grouped.values, marker=".", ms=3, lw=1,
                     color=color, label=f"T={T:.3f} (T/T_c={T/TC_FIT[r]:.2f})")

        std_h = std_h_by_r[r]
        ax.axvspan(-std_h, std_h, color="red", alpha=0.08,
                    label=f"interface band (+/-{std_h:.1f})")
        ax.set_xlabel("rel_y = y - mean surface height")
        ax.set_ylabel("<|m|> per particle, row-local")
        ax.set_title(f"3D row-resolved magnetization profile, r={r}, L=40\n"
                      f"(bins with <{MIN_POOLED_N_ROW} pooled particles trimmed)")
        ax.legend(fontsize=8)
        ax.set_ylim(-0.02, 1.05)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f"row_profile_r{r}.png"), dpi=150)
        plt.close(fig)


def main():
    summary = pd.read_csv(os.path.join(DATA_DIR, "summary_interface_bulk_3d.csv"))
    profile = pd.read_csv(os.path.join(DATA_DIR, "profile_interface_bulk_3d.csv"))
    plot_magnetization_curves(summary)
    plot_row_profiles(profile, summary)

    print(summary.groupby(["r", "T"])[["avg_M_total", "m_interface", "m_bulk"]].mean().to_string())
    print("Figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
