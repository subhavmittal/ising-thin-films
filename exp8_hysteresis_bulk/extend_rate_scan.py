"""
Follow-up to run_hysteresis_study.py: does pushing sweeps_per_step much
higher (300, 1000, 3000) actually collapse the 2D T=1.5 (well below T_c)
loop toward zero, or does it plateau as the nucleation-barrier argument
predicts (barrier ~ sigma(T)*L, Arrhenius activation time ~exp(sigma*L/T),
astronomically larger than any reachable sweep count for L=40 this deep
below T_c)? T=2.269 (near T_c, small sigma) included as contrast -- expect
continued real shrinkage there, unlike T=1.5.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hysteresis_engine import run_hysteresis_loop, loop_area
from run_hysteresis_study import B_MAX, DB, SEED, TC_2D, FIG_DIR, CONFIGS, RATES as ORIG_RATES

L2D = CONFIGS[2]["size"]
EXTRA_RATES = {
    1.5: [300, 1000, 3000],
    round(TC_2D, 3): [300, 1000],
}


def main():
    extended = {}
    for T, rates in EXTRA_RATES.items():
        for rate in rates:
            B_up, M_up, B_down, M_down = run_hysteresis_loop(
                2, L2D, T, B_MAX, DB, rate, J=1.0, seed=SEED)
            area = loop_area(B_up, M_up, B_down, M_down)
            extended[(T, rate)] = area
            print(f"T={T:.3f} rate={rate:5d}  loop_area={area:.4f}")

    # reconstruct original T=1.5 / T_c points from run_hysteresis_study's
    # printed values (re-run them here too so the merged plot is self-consistent)
    all_points = {T: [] for T in EXTRA_RATES}
    for T in EXTRA_RATES:
        for rate in ORIG_RATES:
            B_up, M_up, B_down, M_down = run_hysteresis_loop(
                2, L2D, T, B_MAX, DB, rate, J=1.0, seed=SEED)
            all_points[T].append((rate, loop_area(B_up, M_up, B_down, M_down)))
        for rate in EXTRA_RATES[T]:
            all_points[T].append((rate, extended[(T, rate)]))
        all_points[T].sort()

    fig, ax = plt.subplots(figsize=(7, 5))
    for T, pts in all_points.items():
        rates, areas = zip(*pts)
        label = f"T={T:.3f}" + (" (~T_c)" if abs(T - TC_2D) < 0.01 else " (well below T_c)")
        ax.plot(rates, areas, 'o-', label=label)
    ax.set_xscale("log")
    ax.set_xlabel("sweeps per field step (slower ramp ->)")
    ax.set_ylabel("hysteresis loop area")
    ax.set_title("2D: does pushing the ramp rate to 1000-3000 collapse the loop?")
    ax.legend()
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "loop_area_convergence_2d_extended.png")
    fig.savefig(out, dpi=150)
    print("Saved", out)


if __name__ == "__main__":
    main()
