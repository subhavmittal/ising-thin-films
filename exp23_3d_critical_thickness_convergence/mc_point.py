"""
exp23: one equilibrium Swendsen-Wang measurement at a single temperature on a
frozen porous geometry (bond list from sw_cluster_3d_porous.build_bond_list).

Shared by validate.py, burnin_probe.py, probe_peaks.py and run_study.py so
every stage uses exactly the same estimator definitions:

    m = M/N, e = E/N per sweep (E = -J sum_bonds s_i s_j)
    chi = N (<m^2> - <|m|>^2) / T          (project convention, brief.md)
    C   = N (<e^2> - <e>^2) / T^2

Each call starts from an independent random spin configuration (as exp18),
runs `eq` SW sweeps that are discarded, then `meas` measured sweeps.
"""

import numpy as np

from sw_cluster_3d_porous import sw_sweep_bonds

J = 1.0


def measure(bi, bj, N, T, eq, meas, rng, return_trace=False):
    p = 1.0 - np.exp(-2.0 * J / T)
    s = rng.choice(np.array([-1, 1], dtype=np.int8), size=N)
    bi64 = bi  # index arrays
    for _ in range(eq):
        s = sw_sweep_bonds(s, bi64, bj, p, rng)
    m = np.empty(meas)
    e = np.empty(meas)
    for k in range(meas):
        s = sw_sweep_bonds(s, bi64, bj, p, rng)
        m[k] = s.sum(dtype=np.int64) / N
        e[k] = -J * np.dot(s[bi64].astype(np.int64), s[bj]) / N
    am = np.abs(m)
    abs_m, m2, m4 = am.mean(), (m * m).mean(), (m ** 4).mean()
    e1, e2 = e.mean(), (e * e).mean()
    half = meas // 2
    out = dict(abs_m=abs_m, m2=m2, m4=m4, e=e1, e2=e2,
               chi=N * (m2 - abs_m ** 2) / T,
               C=N * (e2 - e1 ** 2) / T ** 2,
               abs_m_h1=am[:half].mean(), abs_m_h2=am[half:].mean())
    if return_trace:
        return out, m, e
    return out
