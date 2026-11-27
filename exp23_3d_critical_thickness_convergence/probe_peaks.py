"""
exp23 coarse peak probe: locates the susceptibility peak of every (theta, L)
on one wide shared grid so production can use per-(theta, L) fine windows
(the project guidelines grid under-resolution pitfall, exp9/exp10/exp14).

Independent geometries (own master seed), fewer replicas and shorter runs
than production; these data are only used to place the production windows
(and are shown in the README as such), never for quoted T* values.

Usage: python3 probe_peaks.py [--quick]
Writes data/probe_raw_results.csv and data/probe_metadata.json.
"""

import os
import sys

from run_study import DATA_DIR, L_VALUES, THETAS, _grid, build_units, run_campaign

PROBE_SEED = 20261127
N_REP = 5
EQ, MEAS = 100, 300      # tau_int <~ 2 sweeps (burnin_probe.py); enough to place windows
T_LOW = _grid(0.1, 1.5, 0.05)    # theta <= 2: fragmented / near-threshold films, peaks expected low
T_HIGH = _grid(0.5, 1.7, 0.05)   # theta >= 3: exp18 L=32 peaks at 0.99-1.17, rising with L


def main():
    quick = "--quick" in sys.argv
    if quick:
        thetas, Ls, n_rep, eq, meas, T = [1.8], [32, 48], 2, 20, 40, _grid(0.3, 1.2, 0.3)
    else:
        thetas, Ls, n_rep, eq, meas, T = THETAS, L_VALUES, N_REP, EQ, MEAS, None
    grids = {(th, L): (T if T is not None else (T_LOW if th <= 2.0 else T_HIGH))
             for th in thetas for L in Ls}
    units = build_units(thetas, Ls, n_rep, grids, PROBE_SEED, use_exp18_seeds=False)
    pre = "quick_probe_" if quick else "probe_"
    meta = dict(purpose="coarse peak probe for window placement only", PROBE_SEED=PROBE_SEED,
                THETAS=thetas, L_VALUES=Ls, N_REP=n_rep, EQ_SWEEPS=eq, MEASURE_SWEEPS=meas,
                T_GRIDS={f"{th}_{L}": g for (th, L), g in grids.items()})
    el = run_campaign(units, eq, meas, os.path.join(DATA_DIR, pre + "raw_results.csv"),
                      os.path.join(DATA_DIR, pre + "metadata.json"), meta)
    print(f"Done. probe {len(units)} units, {el:.0f}s")


if __name__ == "__main__":
    main()
