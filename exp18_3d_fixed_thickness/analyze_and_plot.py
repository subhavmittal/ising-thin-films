"""
Analysis & plotting for Experiment 18 (fixed-thickness T_c(h) sweep,
dense vs. porous). Porous uses mean_height (recovered separately in
recover_mean_height.py, NOT the actual_height=max logged during the run)
as the real thickness axis -- see conversation for why max height is the
wrong classification (dominated by a single roughness outlier).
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

TC_2D_EXACT = 2.0 / np.log(1.0 + np.sqrt(2.0))
TC_3D_LIT = 4.5115
TC_POROUS_BULK = 1.25  # exp16 fine-grid push, approximate


def dense_peaks():
    df = pd.read_csv(os.path.join(DATA_DIR, "raw_results_dense.csv"))
    stats = df.groupby(["h", "T"]).agg(chi_mean=("susceptibility", "mean"),
                                         chi_sem=("susceptibility", "sem")).reset_index()
    out = []
    for h in sorted(stats["h"].unique()):
        g = stats[stats["h"] == h].sort_values("T")
        i = g["chi_mean"].values.argmax()
        out.append(dict(h=h, thickness=h, Tstar=g["T"].values[i],
                         chi=g["chi_mean"].values[i], edge=(i <= 1 or i >= len(g) - 2),
                         curve=g))
    return out


def porous_peaks():
    df = pd.read_csv(os.path.join(DATA_DIR, "raw_results_porous.csv"))
    mh = pd.read_csv(os.path.join(DATA_DIR, "mean_height_porous.csv"))
    mean_h_by_h = mh.groupby("h_nominal")["mean_height"].mean()
    stats = df.groupby(["h_nominal", "T"]).agg(
        chi_mean=("susceptibility", "mean"), chi_sem=("susceptibility", "sem")).reset_index()
    out = []
    for h in sorted(stats["h_nominal"].unique()):
        g = stats[stats["h_nominal"] == h].sort_values("T")
        i = g["chi_mean"].values.argmax()
        out.append(dict(h=h, thickness=mean_h_by_h[h], Tstar=g["T"].values[i],
                         chi=g["chi_mean"].values[i], edge=(i <= 1),
                         curve=g))
    return out


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    dp = dense_peaks()
    pp = porous_peaks()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    ax = axes[0]
    thick = [d["thickness"] for d in dp]
    tstar = [d["Tstar"] for d in dp]
    ax.plot(thick, tstar, "o-", ms=7, color="#1f77b4", label="dense T*(h)")
    ax.axhline(TC_2D_EXACT, color="gray", ls=":", lw=1, label=f"exact 2D T_c={TC_2D_EXACT:.3f}")
    ax.axhline(TC_3D_LIT, color="gray", ls="--", lw=1, label=f"lit. 3D bulk T_c={TC_3D_LIT}")
    ax.set_xlabel("thickness h (exact, dense)")
    ax.set_ylabel("T*(h)")
    ax.set_title("Dense: T_c(h), monotonic, always positive")
    ax.legend(fontsize=8)

    ax = axes[1]
    thick_p = [d["thickness"] for d in pp]
    tstar_p = [d["Tstar"] for d in pp]
    edge_p = [d["edge"] for d in pp]
    colors = ["#d62728" if e else "#1f77b4" for e in edge_p]
    ax.scatter(thick_p, tstar_p, s=60, c=colors, zorder=3)
    ax.plot(thick_p, tstar_p, "-", color="#1f77b4", lw=1, zorder=2, alpha=0.5)
    ax.axhline(TC_POROUS_BULK, color="gray", ls="--", lw=1, label=f"exp16 porous bulk T_c~{TC_POROUS_BULK}")
    ax.set_xlabel("mean_height (recovered, NOT actual_height=max)")
    ax.set_ylabel("T*(h) or grid-edge value")
    ax.set_title("Porous: red = no interior peak (grid-edge/Curie-tail),\nblue = genuine peak")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "Tc_vs_thickness.png"), dpi=150)
    plt.close(fig)

    # susceptibility curves, porous, all tested thicknesses
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(pp)))
    for d, color in zip(pp, colors):
        g = d["curve"]
        ax.plot(g["T"], g["chi_mean"], "o-", ms=3, lw=1, color=color,
                 label=f"h_nom={d['h']} (mean_h={d['thickness']:.2f})")
    ax.set_xlabel("T"); ax.set_ylabel("susceptibility")
    ax.set_title("Porous: susceptibility across all tested thicknesses")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "porous_onset_curves.png"), dpi=150)
    plt.close(fig)

    print("Dense:")
    for d in dp:
        print(f"  h={d['h']:2d}  T*={d['Tstar']:.3f}  chi={d['chi']:.2f}")
    print("Porous:")
    for d in pp:
        flag = " <-- grid-edge/no peak" if d["edge"] else ""
        print(f"  h_nom={d['h']:2d}  mean_h={d['thickness']:6.2f}  T*={d['Tstar']:.3f}  chi={d['chi']:.2f}{flag}")
    print("Figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
