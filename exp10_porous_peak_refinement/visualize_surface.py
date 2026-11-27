"""
Visualizes the actual ballistic-deposition film geometry this experiment's
Ising simulations run on -- something this project has computed and
scaled up (exp3-exp10) but never actually pictured. Uses the exact same
`(r, L, replica)` deposition geometries as the rest of exp10 (replayed via
geometry_seeds.py), so these are real geometries from the dataset, not
illustrative stand-ins.

Two figures:
  1. surface_morphology_r0.125.png -- occupied/void map (the deposited
     surface itself, no spins) at r=0.125 for L=128, 256, 512 stacked, to
     show how the same lateral-sticking growth rule (exp3's BD rule:
     h[site] = max(h[site]+1, h[left], h[right])) produces a rougher,
     taller, more void-riddled film as L grows at fixed aspect ratio.
  2. spin_snapshot_r0.125_L512.png -- the L=512 geometry's actual spin
     configuration after equilibrating (Swendsen-Wang) at this
     experiment's own T_c(fit)~1.298, colored by spin, to show what a
     near-critical configuration on this porous geometry looks like
     (domains threading through the void structure).
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from deposition_multilayer import deposit_multilayer
from ising_mc import assign_spins
from sw_cluster import sw_sweep
from geometry_seeds import build_geom_seed_lookup

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")

R = 0.125
TC_FIT_R0125 = 1.2982  # from analyze_and_plot.py's Tc_extrapolation


def get_geometry(r, L, rep):
    lookup = build_geom_seed_lookup()
    n_layers = max(1, round(r * L))
    geom_rng = np.random.default_rng(lookup[(r, L, rep)])
    _, particles, actual_height = deposit_multilayer(L, n_layers, geom_rng)
    return particles, actual_height


def occupancy_grid(particles, actual_height, L):
    grid = np.zeros((actual_height, L), dtype=bool)
    grid[particles[:, 0], particles[:, 1]] = True
    return grid


def surface_morphology_figure(L_values, rep, out_name):
    fig, axes = plt.subplots(len(L_values), 1, figsize=(10, 7))
    for ax, L in zip(axes, L_values):
        particles, actual_height = get_geometry(R, L, rep)
        grid = occupancy_grid(particles, actual_height, L)
        ax.imshow(grid, origin="lower", cmap=ListedColormap(["white", "black"]),
                  aspect="auto", interpolation="none")
        ax.set_ylabel("height")
        ax.set_title(f"r={R}, L={L} (N={len(particles)} particles, "
                     f"actual_height={actual_height}) -- black=occupied, white=void", fontsize=9)
    axes[-1].set_xlabel("lateral position x")
    fig.suptitle("Ballistic-deposition film cross-sections (exact geometries used in this experiment's replica 0)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def spin_snapshot_figure(L, rep, T, out_name, eq_sweeps=300):
    particles, actual_height = get_geometry(R, L, rep)
    rng = np.random.default_rng(20261013)
    s = assign_spins(particles, actual_height, L, rng)
    for _ in range(eq_sweeps):
        s = sw_sweep(s, T, rng, J=1.0, K=1.0)

    cmap = ListedColormap(["tab:blue", "white", "tab:red"])  # -1, 0(void), +1
    plt.figure(figsize=(10, 3.2))
    plt.imshow(s, origin="lower", cmap=cmap, vmin=-1, vmax=1, aspect="auto", interpolation="none")
    plt.xlabel("lateral position x")
    plt.ylabel("height")
    plt.title(f"r={R}, L={L}: spin configuration after {eq_sweeps} SW sweeps at T={T:.3f} "
              f"(~T_c(fit)) -- red=+1, blue=-1, white=void")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    surface_morphology_figure([128, 256, 512], rep=0, out_name="surface_morphology_r0.125.png")
    spin_snapshot_figure(512, rep=0, T=TC_FIT_R0125, out_name="spin_snapshot_r0.125_L512.png")
    print("Wrote surface_morphology_r0.125.png and spin_snapshot_r0.125_L512.png to", FIG_DIR)


if __name__ == "__main__":
    main()
