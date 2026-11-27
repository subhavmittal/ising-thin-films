"""
Spin dynamics on a porous 3D ballistic-deposition film, with an external field
(exp22). New module; the frozen copies of the code it is derived from sit next
to it unchanged:

  hysteresis_engine.py     (exp8)  checkerboard Metropolis + field ramp protocol
  sw_cluster_3d_porous.py  (exp18) Swendsen-Wang on the porous 3D NN graph, B = 0
  cluster_stats.py         (exp20) connected clusters of the exchange graph
  growth_rules_3d.py       (exp20) BD at continuous coverage theta

Changes relative to those copies
--------------------------------
1. The film is stored as a list of its N occupied sites with a fixed
   neighbour table nbr[N, 6] (+x, -x, +z, -z periodic; +y, -y open). Voids,
   the substrate and the open top/bottom point at a sentinel index N (no
   site), so they contribute J_ij = 0 (same edge set as
   sw_cluster_3d_porous.py and cluster_stats.py). For Metropolis the
   neighbour table of each colour class is stored as a sparse matrix A_c.
2. Metropolis (exp8 engine generalised from the 2D square lattice to the
   porous 3D graph). Colour classes are the cubic-lattice parity
   (x + y + z) % 2. With even L and periodic x, z, every NN bond joins
   opposite parities, so each class is an independent set and updating a
   whole class at once is identical to sequential single-spin Metropolis
   (validated on the actual graph in validate.py, check V1).
3. Several independent chains on the SAME geometry are run as columns of one
   array S[N, R] (chain r has its own temperature T[r]; all rows share the
   field B of the current ramp step). Pure vectorisation; rows never interact.
4. Swendsen-Wang in an external field (equilibrium m(B) only): bonds between
   equal NN spins are activated with p = 1 - exp(-2J/T); conditional on the
   bonds, each SW cluster c (all spins equal, size n_c) gets a new absolute
   orientation by heat bath, P(sigma = +1) = 1 / (1 + exp(-2 B n_c / T)).
   This is the Edwards-Sokal joint measure with the Zeeman term, which
   factorises over clusters, so detailed balance holds exactly. At B = 0 it
   reduces to the exp18 sw_sweep. Rows (chains with their own T, B) are run
   in one connected_components call via a block-diagonal graph.

Never use the SW routine for loops or ZFC/FC: cluster moves erase metastability
(exp8). Those use Metropolis only.
"""

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components


# ---------------------------------------------------------------- geometry
def build_lattice(occ):
    """occ[y, x, z] boolean (y = height, open; x, z periodic).

    Returns dict with N, coords (N,3) as (y,x,z), nbr (N,6) (sentinel N),
    edges (E,2) (each NN bond once), classes [idx_even, idx_odd]."""
    Ly, Lx, Lz = occ.shape
    N = int(occ.sum())
    idx = np.full(occ.shape, N, dtype=np.int64)
    idx[occ] = np.arange(N)
    coords = np.argwhere(occ)                      # row-major order = idx order
    y, x, z = coords[:, 0], coords[:, 1], coords[:, 2]
    nbr = np.empty((N, 6), dtype=np.int64)
    nbr[:, 0] = idx[y, (x + 1) % Lx, z]
    nbr[:, 1] = idx[y, (x - 1) % Lx, z]
    nbr[:, 2] = idx[y, x, (z + 1) % Lz]
    nbr[:, 3] = idx[y, x, (z - 1) % Lz]
    up = np.where(y + 1 < Ly, idx[np.minimum(y + 1, Ly - 1), x, z], N)
    dn = np.where(y - 1 >= 0, idx[np.maximum(y - 1, 0), x, z], N)
    nbr[:, 4] = up
    nbr[:, 5] = dn
    # each bond once: +x, +z, +y directions
    e = []
    for k in (0, 2, 4):
        ok = nbr[:, k] < N
        e.append(np.stack([np.arange(N)[ok], nbr[ok, k]], axis=1))
    edges = np.concatenate(e, axis=0)
    par = (x + y + z) % 2
    classes = [np.flatnonzero(par == 0), np.flatnonzero(par == 1)]
    A_cls = []
    for c in classes:
        nb = nbr[c]
        r = np.repeat(np.arange(len(c)), 6)
        q = nb.ravel()
        ok = q < N
        A_cls.append(csr_matrix((np.ones(int(ok.sum()), dtype=np.float32), (r[ok], q[ok])),
                                shape=(len(c), N)))
    return dict(N=N, coords=coords, nbr=nbr, edges=edges, classes=classes,
                class_nbr=[nbr[c] for c in classes], A_cls=A_cls)


def cluster_sizes_from_edges(N, edges):
    g = coo_matrix((np.ones(len(edges), dtype=np.uint8), (edges[:, 0], edges[:, 1])), shape=(N, N))
    _, lab = connected_components(g, directed=False)
    return np.bincount(lab)


def tanh_prediction(sizes, B, T):
    """Frozen-superspin equilibrium magnetisation per site:
    m = (1/N) sum_c s_c tanh(s_c B / T). Vectorised over B (array) at scalar T."""
    sizes = np.asarray(sizes, dtype=np.float64)
    B = np.atleast_1d(np.asarray(B, dtype=np.float64))
    return (sizes[None, :] * np.tanh(np.outer(B, sizes) / T)).sum(axis=1) / sizes.sum()


# -------------------------------------------------------------- Metropolis
def new_state(R, N, value=None, rng=None):
    """Spin array S[N, R] (float32 holding +-1; site-major so that the class
    neighbour sums are one sparse mat-mat product over all R chains)."""
    if value is None:
        return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(N, R))
    return np.full((N, R), float(value), dtype=np.float32)


def metropolis_sweep(S, lat, invT, B, rng, J=1.0):
    """One checkerboard sweep of all R chains (columns of S).
    invT: (R,) inverse temperatures; B: scalar field shared by all chains.
    dE = 2 s (J h_nb + B); accept with probability min(1, exp(-dE/T)).
    Neighbour sums h_nb = A_c @ S are exact (integers in float32). Uniforms
    are float64, so a move with p = 0 (exp underflow) is never accepted and
    no spurious acceptances come from a coarse random grid. Colour order is
    randomised every sweep (the project guidelines rule; harmless for a 2-colouring)."""
    it = np.asarray(invT, dtype=np.float32)[None, :]
    for c in rng.permutation(2):
        sites = lat["classes"][c]
        hn = lat["A_cls"][c] @ S
        s = S[sites]
        p = np.exp(np.minimum((-2.0 * s) * (J * hn + B) * it, 0.0))
        flip = rng.random(s.shape) < p
        S[sites] = np.where(flip, -s, s)
    return S


def magnetisation(S, N):
    return S.sum(axis=0, dtype=np.float64) / N


# ------------------------------------------------------------ field ramps
def field_schedule(B_max, dB):
    n = int(round(2 * B_max / dB))
    up = -B_max + dB * np.arange(n + 1)
    down = up[::-1].copy()
    return up, down


def run_loops(lat, Ts, B_max, dB, sweeps_per_step, rng, J=1.0):
    """exp8 protocol on all temperatures Ts at once (one row per T, same
    geometry): start saturated at s = -1, B = -B_max; ramp up to +B_max and
    back, carrying the configuration over; record m at the end of each step."""
    N = lat["N"]
    R = len(Ts)
    S = new_state(R, N, value=-1)
    up, down = field_schedule(B_max, dB)
    M_up = np.empty((R, len(up)))
    M_down = np.empty((R, len(down)))
    invT = 1.0 / np.asarray(Ts, dtype=np.float64)
    for Bs, M in ((up, M_up), (down, M_down)):
        for k, B in enumerate(Bs):
            for _ in range(sweeps_per_step):
                metropolis_sweep(S, lat, invT, float(B), rng, J)
            M[:, k] = magnetisation(S, N)
    return up, M_up, down, M_down


def loop_observables(up, M_up, down, M_down):
    """Per row: signed area = int (M_down - M_up) dB on the common grid,
    coercive field H_c = (B_c,up - B_c,down)/2 from zero crossings,
    remanence M_r = (M_down(0) - M_up(0))/2, plus M at +B_max (saturation)."""
    Md = M_down[:, ::-1]                  # down branch on the ascending grid
    diff = Md - M_up
    area = np.trapezoid(diff, up, axis=1) if hasattr(np, "trapezoid") else np.trapz(diff, up, axis=1)
    i0 = int(np.argmin(np.abs(up)))
    Mr = 0.5 * (Md[:, i0] - M_up[:, i0])

    def crossing(B, M, last):
        """B where M crosses from <= 0 to > 0 on the ascending grid; first such
        crossing (up branch) or last one (down branch, i.e. the first met while
        descending). Linear interpolation."""
        out = np.full(M.shape[0], np.nan)
        for r in range(M.shape[0]):
            j = np.flatnonzero((M[r, :-1] <= 0) & (M[r, 1:] > 0))
            if len(j):
                j = j[-1] if last else j[0]
                m0, m1 = M[r, j], M[r, j + 1]
                out[r] = B[j] + (B[j + 1] - B[j]) * (-m0) / (m1 - m0)
        return out

    Bc_up = crossing(up, M_up, last=False)
    Bc_down = crossing(up, Md, last=True)
    Hc = 0.5 * (Bc_up - Bc_down)
    return dict(area=area, Hc=Hc, Bc_up=Bc_up, Bc_down=Bc_down, Mr=Mr,
                M_sat_up=M_up[:, -1], M_sat_down=-M_down[:, -1])


def run_zfc_fc(lat, T_grid, B_small, sweeps_per_T, n_hist, rng, T_start=None, J=1.0):
    """ZFC: random (infinite-T) state, quench to T_grid[0] in B = 0 and hold
    sweeps_per_T sweeps, switch on B_small, then warm through T_grid measuring
    m (mean over the sweeps of each step and end-of-step snapshot).
    FC: random state, cool through T_grid[::-1] in B_small, measuring m.
    n_hist independent thermal histories run as rows."""
    N = lat["N"]
    T_grid = np.asarray(T_grid, dtype=np.float64)
    out = {}
    # ZFC
    S = new_state(n_hist, N, rng=rng)
    for _ in range(sweeps_per_T):
        metropolis_sweep(S, lat, np.full(n_hist, 1.0 / T_grid[0]), 0.0, rng, J)
    m_zfc0 = magnetisation(S, N)
    mz = np.empty((n_hist, len(T_grid)))
    mz_avg = np.empty_like(mz)
    for k, T in enumerate(T_grid):
        invT = np.full(n_hist, 1.0 / T)
        tot = np.zeros(n_hist)
        for _ in range(sweeps_per_T):
            metropolis_sweep(S, lat, invT, B_small, rng, J)
            tot += magnetisation(S, N)
        mz[:, k] = magnetisation(S, N)
        mz_avg[:, k] = tot / sweeps_per_T
    # FC (cooling)
    S = new_state(n_hist, N, rng=rng)
    Tc = T_grid[::-1]
    mf = np.empty((n_hist, len(T_grid)))
    mf_avg = np.empty_like(mf)
    for k, T in enumerate(Tc):
        invT = np.full(n_hist, 1.0 / T)
        tot = np.zeros(n_hist)
        for _ in range(sweeps_per_T):
            metropolis_sweep(S, lat, invT, B_small, rng, J)
            tot += magnetisation(S, N)
        mf[:, k] = magnetisation(S, N)
        mf_avg[:, k] = tot / sweeps_per_T
    out.update(m_zfc_quench=m_zfc0, zfc=mz, zfc_avg=mz_avg,
               fc=mf[:, ::-1], fc_avg=mf_avg[:, ::-1])   # FC re-ordered onto ascending T_grid
    return out


# ------------------------------------------------------ SW in a field
def sw_field_sweep(S, lat, Ts, Bs, rng, J=1.0):
    """One SW sweep in a field for all rows. S[R, N] int8 (no sentinel)."""
    R, N = S.shape
    e0, e1 = lat["edges"][:, 0], lat["edges"][:, 1]
    p = 1.0 - np.exp(-2.0 * J / np.asarray(Ts, dtype=np.float64))
    act = (S[:, e0] == S[:, e1]) & (rng.random((R, len(e0))) < p[:, None])
    rr, ee = np.nonzero(act)
    off = rr.astype(np.int64) * N
    rows = e0[ee] + off
    cols = e1[ee] + off
    g = coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(R * N, R * N))
    nc, lab = connected_components(g, directed=False)
    size = np.bincount(lab, minlength=nc)
    crow = np.empty(nc, dtype=np.int64)
    crow[lab] = np.repeat(np.arange(R), N)
    x = 2.0 * np.asarray(Bs, dtype=np.float64)[crow] * size / np.asarray(Ts, dtype=np.float64)[crow]
    p_up = 0.5 * (1.0 + np.tanh(0.5 * x))          # = 1/(1+exp(-x)), overflow-safe
    sig = np.where(rng.random(nc) < p_up, 1, -1).astype(np.int8)
    return sig[lab].reshape(R, N)


def sw_field_measure(lat, Ts, Bs, n_eq, n_meas, rng, J=1.0, S0=None):
    """Equilibrium m for each row (T[r], B[r]): returns mean m, the per-sweep
    standard deviation, and the integrated autocorrelation-corrected SEM
    (batch means, 10 batches)."""
    N = lat["N"]
    R = len(Ts)
    S = S0 if S0 is not None else rng.choice(np.array([-1, 1], dtype=np.int8), size=(R, N))
    for _ in range(n_eq):
        S = sw_field_sweep(S, lat, Ts, Bs, rng, J)
    ms = np.empty((n_meas, R))
    for t in range(n_meas):
        S = sw_field_sweep(S, lat, Ts, Bs, rng, J)
        ms[t] = S.sum(axis=1, dtype=np.int64) / N
    nb = 10
    bm = ms[: (n_meas // nb) * nb].reshape(nb, -1, R).mean(axis=1)
    return ms.mean(axis=0), ms.std(axis=0, ddof=1), bm.std(axis=0, ddof=1) / np.sqrt(nb), S
