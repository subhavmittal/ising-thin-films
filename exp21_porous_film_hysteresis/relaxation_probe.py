"""
Experiment 21 follow-up probe: zero-field magnetisation relaxation of the
porous r = 0.3 film under the production Metropolis dynamics.

Why: above T_c the loop area falls more slowly than the linear-response
expectation (area ∝ 1/sweeps_per_step) even at 4096 sweeps per field step.
Linear response sets in only once a field step lasts longer than the
relaxation time, so this measures that relaxation time directly: start all
+1 at B = 0 and record m(t) for every production temperature (stacked, as
in run_study.py), on fresh geometries.

Writes data/relaxation_probe.npz (t, m[rep, T, t], T_over_Tc, L, seeds).
"""

import os
import sys
import time

import numpy as np

from porous_hysteresis import StackedMetropolis
from run_study import TC, T_OVER_TC, make_geometry

HERE = os.path.dirname(os.path.abspath(__file__))
MASTER_SEED = 20261125
QUICK = "--quick" in sys.argv
L = 32 if QUICK else 128
N_REP = 2 if QUICK else 6
N_SWEEPS = 500 if QUICK else 30000


def main():
    t0 = time.time()
    geom_ss, mc_ss = np.random.SeedSequence(MASTER_SEED).spawn(2)
    geoms = geom_ss.spawn(N_REP)
    mcs = mc_ss.spawn(N_REP)
    t_rec = np.unique(np.round(np.logspace(0, np.log10(N_SWEEPS), 80)).astype(int))
    m = np.empty((N_REP, len(T_OVER_TC), len(t_rec)))
    for rep in range(N_REP):
        _, H, nbr, classes, giant = make_geometry(L, geoms[rep])
        eng = StackedMetropolis(nbr, classes, [f * TC for f in T_OVER_TC],
                                np.random.default_rng(mcs[rep]), init=1)
        eng.set_field(0.0)
        k = 0
        for t in range(1, N_SWEEPS + 1):
            eng.sweep()
            if t == t_rec[k]:
                m[rep, :, k] = eng.magnetisation()
                k += 1
        print(f"[{rep + 1}/{N_REP}] L={L} giant={giant:.3f} m(t_end)="
              + " ".join(f"{x:+.3f}" for x in m[rep, :, -1])
              + f" elapsed={time.time() - t0:.0f}s", flush=True)
    name = "relaxation_probe_quick.npz" if QUICK else "relaxation_probe.npz"
    np.savez(os.path.join(HERE, "data", name), t=t_rec, m=m, T_over_Tc=np.array(T_OVER_TC),
             L=L, master_seed=MASTER_SEED)
    print(f"Done. relaxation probe written to data/{name} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
