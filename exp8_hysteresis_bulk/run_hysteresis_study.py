"""
Experiment 8: bulk hysteresis, 1D chain and 2D square lattice (NN, periodic
BC), as a methodology check before attempting hysteresis on the deposited
porous multilayer films.

The question this answers: is the loop a genuine equilibrium bistability, or
a kinetic artifact of the field-ramp rate? Answered by a rate scan (loop area
vs sweeps_per_step, the number of Metropolis sweeps spent at each field
value before advancing B) at several T:

- 1D, any T>0: T_c=0 exactly (exp1's exact result) -- no real transition, so
  loop area MUST shrink toward 0 as the ramp slows (sweeps_per_step grows).
  A loop that doesn't shrink there would mean the engine is broken.
- 2D: T_c = 2/ln(1+sqrt(2)) ~ 2.269 (Onsager, J=k_B=1, NN). Below T_c, the
  nucleation barrier between the two equilibrium magnetized states grows
  with L and diverges as L->infinity taken before t->infinity -- so a
  genuine, rate-INDEPENDENT loop should survive slow ramps (unlike 1D).
  Above T_c, no broken symmetry -- loop area should collapse to ~0 just
  like 1D, regardless of T being "close" to T_c or not.

Uses hysteresis_engine.py's vectorized checkerboard Metropolis dynamics
(local single-spin-flip -- NOT the Swendsen-Wang cluster algorithm used
elsewhere in this project; see that module's docstring for why cluster
moves would be physically wrong here).
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hysteresis_engine import run_hysteresis_loop, loop_area

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")

TC_2D = 2.0 / np.log(1 + np.sqrt(2))  # ~2.269, Onsager NN square lattice

B_MAX = 2.0
DB = 0.05
RATES = [1, 5, 20, 100]
SEED = 42

CONFIGS = {
    1: dict(size=200, T_values=[0.5, 1.0, 2.0]),
    2: dict(size=40, T_values=[1.5, round(TC_2D, 3), 3.5]),
}


def run_all():
    results = {}
    for dim, cfg in CONFIGS.items():
        for T in cfg["T_values"]:
            for rate in RATES:
                key = (dim, T, rate)
                B_up, M_up, B_down, M_down = run_hysteresis_loop(
                    dim, cfg["size"], T, B_MAX, DB, rate, J=1.0, seed=SEED)
                area = loop_area(B_up, M_up, B_down, M_down)
                results[key] = dict(B_up=B_up, M_up=M_up, B_down=B_down,
                                     M_down=M_down, area=area)
                print(f"dim={dim} T={T:.3f} rate={rate:4d}  loop_area={area:.4f}")
    return results


def plot_loops(results, dim, out_name):
    cfg = CONFIGS[dim]
    fig, axes = plt.subplots(1, len(cfg["T_values"]), figsize=(5 * len(cfg["T_values"]), 4.2),
                              sharey=True)
    if len(cfg["T_values"]) == 1:
        axes = [axes]
    for ax, T in zip(axes, cfg["T_values"]):
        for rate in RATES:
            r = results[(dim, T, rate)]
            ax.plot(r["B_up"], r["M_up"], '-', lw=1.3, label=f"sweeps/step={rate}")
            ax.plot(r["B_down"], r["M_down"], '-', lw=1.3, color=ax.lines[-1].get_color())
        ax.set_xlabel("B")
        ax.set_title(f"T={T:.3f}" + (f" (T_c~{TC_2D:.3f})" if dim == 2 else " (T_c=0)"))
        ax.axhline(0, color='gray', lw=0.5)
        ax.axvline(0, color='gray', lw=0.5)
    axes[0].set_ylabel("Magnetization per site")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"{dim}D bulk Ising hysteresis loops vs. field-ramp rate")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close(fig)


def plot_area_convergence(results, dim, out_name):
    cfg = CONFIGS[dim]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for T in cfg["T_values"]:
        areas = [results[(dim, T, rate)]["area"] for rate in RATES]
        ax.plot(RATES, areas, 'o-', label=f"T={T:.3f}")
    ax.set_xscale("log")
    ax.set_xlabel("sweeps per field step (slower ramp ->)")
    ax.set_ylabel("hysteresis loop area")
    ax.set_title(f"{dim}D: loop area vs. ramp rate " +
                 ("(expect -> 0, T_c=0)" if dim == 1
                  else f"(expect ->0 above T_c~{TC_2D:.2f}, persists below)"))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    results = run_all()
    plot_loops(results, 1, "hysteresis_loops_1d.png")
    plot_loops(results, 2, "hysteresis_loops_2d.png")
    plot_area_convergence(results, 1, "loop_area_convergence_1d.png")
    plot_area_convergence(results, 2, "loop_area_convergence_2d.png")
    print("Done. Figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
