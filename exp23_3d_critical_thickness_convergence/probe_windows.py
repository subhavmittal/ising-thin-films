"""
Reads data/probe_raw_results.csv (coarse probe) and prints, per (theta, L),
the guarded chi peak (analyze_and_plot.guarded_peak) and the mean chi curve,
which were used to place the production windows hard-coded in
run_study.T_GRIDS. Prints only; writes nothing.
"""

import os

import numpy as np

from analyze_and_plot import DATA_DIR, guarded_peak, load_raw, mean_sem, table


def main():
    tab = table(load_raw(os.path.join(DATA_DIR, "probe_raw_results.csv")))
    for (th, L) in sorted(tab):
        d = tab[(th, L)]
        m, s = mean_sem(d["chi"])
        tp, yp, edge, why = guarded_peak(d["T"], m, s)
        # half-maximum points (on the grid) for window sizing
        above = d["T"][m >= 0.5 * m.max()]
        print(f"theta={th} L={L} n={len(d['reps'])} P={d['giant_fraction'].mean():.3f} "
              f"T*={'EDGE' if edge else f'{tp:.3f}'} chi_max={yp:.1f} ({why}); "
              f"half-max range {above.min():.2f}-{above.max():.2f}")
        print("    " + " ".join(f"{T:.2f}:{v:.0f}" for T, v in zip(d["T"], m)))


if __name__ == "__main__":
    main()
