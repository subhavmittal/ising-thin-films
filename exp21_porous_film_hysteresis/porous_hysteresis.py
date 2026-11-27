"""
Experiment 21: local-Metropolis hysteresis engine for the porous
ballistic-deposition film (NNN, periodic x, open y).

Same physics and protocol as exp8's hysteresis_engine.py (copied verbatim
into this folder for reference), generalised from the clean NN ring/square
lattice to an arbitrary occupied-site graph:

- Single-spin-flip Metropolis, acceptance min(1, exp(-dE/T)) with
  dE = 2 s_i (J h_i + B), h_i = sum of the (up to 8) occupied king-move
  neighbours. Voids carry no spin and no bonds (same convention as
  ising_mc.py / sw_cluster.py, which define the same bond set: right
  [periodic x], down, down-left, down-right [open y]).
- Sweeps are vectorised with the exp4 4-colouring: sites are split into
  classes by (row%2, col%2). Two sites in the same class differ by an even
  amount in both row and column, so they are never king-adjacent; updating a
  whole class at once (others frozen) is an exact Metropolis update. The
  colour order is reshuffled every sweep (exp4: a fixed order biased <E> by
  4-6 sigma on sparse geometries because zero-field sites flip
  deterministically). Requires even L so the parity classes stay valid
  across the periodic seam; `colour_classes` asserts there are no
  intra-class bonds on the actual graph.
- NEVER Swendsen-Wang here: cluster moves erase metastability (exp8).

Speed: instead of ising_mc.vectorized_4color_sweep's full-grid np.roll
stencil (which recomputes 8 rolled copies of the whole padded grid for each
of the 4 colours, voids included), the occupied sites are compiled once into
a neighbour table nbr[N, 8] (missing entries point at a sentinel index N)
and from it one sparse int8 adjacency block per colour class, so a
colour update is a single sparse product h = A_c @ S. Several independent systems that share one
geometry (here: the different temperatures of one replica) are stacked as
rows of one spin array and updated together, so the per-sweep Python
overhead is paid once. The acceptance probability is read from a table
indexed by (system, s_i, h_i) that is rebuilt whenever B changes.
Equivalence with the verbatim ising_mc sweep and with exact enumeration is
checked in validate.py.
"""

import numpy as np
from scipy.sparse import csr_matrix

KING_OFFSETS = [(0, 1), (0, -1), (1, 0), (-1, 0),
                (1, 1), (1, -1), (-1, 1), (-1, -1)]
NN_OFFSETS = [(0, 1), (0, -1), (1, 0), (-1, 0)]


def build_graph(occ, offsets=KING_OFFSETS, periodic_y=False):
    """Compile an occupancy grid (Ly, Lx bool) into a neighbour table.

    Returns (rows, cols, nbr) where rows/cols are the grid coordinates of the
    N occupied sites (row-major order) and nbr is an (N, len(offsets)) int64
    array of neighbour site indices, with the value N (sentinel) for any
    neighbour that is a void or lies outside the open y boundary.
    x is always periodic."""
    Ly, Lx = occ.shape
    rows, cols = np.nonzero(occ)
    N = len(rows)
    site_index = -np.ones((Ly, Lx), dtype=np.int64)
    site_index[rows, cols] = np.arange(N)
    nbr = np.full((N, len(offsets)), N, dtype=np.int64)
    for k, (dy, dx) in enumerate(offsets):
        rr = rows + dy
        cc = (cols + dx) % Lx
        if periodic_y:
            rr = rr % Ly
            inside = np.ones(N, dtype=bool)
        else:
            inside = (rr >= 0) & (rr < Ly)
        idx = np.full(N, -1, dtype=np.int64)
        idx[inside] = site_index[rr[inside], cc[inside]]
        nbr[:, k] = np.where(idx >= 0, idx, N)
    return rows, cols, nbr


def colour_classes(rows, cols, nbr, Lx, Ly=None, periodic_y=False):
    """(row%2, col%2) 4-colouring; asserts it is a proper colouring of the
    actual graph (no bond inside any class). Returns a list of 4 index
    arrays (empty classes dropped)."""
    assert Lx % 2 == 0, "4-colouring across the periodic x seam needs even L"
    if periodic_y:
        assert Ly is not None and Ly % 2 == 0
    N = len(rows)
    colour = (rows % 2) * 2 + (cols % 2)
    colour_ext = np.append(colour, -1)  # sentinel has no colour
    nb_colour = colour_ext[nbr]
    clash = (nb_colour == colour[:, None])
    n_clash = int(clash.sum())
    assert n_clash == 0, f"{n_clash} intra-class bonds in 4-colouring"
    classes = [np.nonzero(colour == c)[0] for c in range(4)]
    classes = [c for c in classes if len(c) > 0]
    assert sum(len(c) for c in classes) == N
    return classes


def n_bonds(nbr):
    N = nbr.shape[0]
    return int((nbr < N).sum()) // 2


class StackedMetropolis:
    """n_sys independent Metropolis chains on one shared graph, each at its
    own temperature. Spins are int8 in an (N, n_sys) array (one column per
    system). For each colour class c the neighbour sums of all its sites in
    all systems are one sparse product h = A_c @ S, with A_c the (n_c, N)
    0/1 adjacency rows of that class (int8 is exact: |h| <= 8)."""

    def __init__(self, nbr, classes, T_values, rng, J=1.0, init=-1, order="random"):
        # order="random": colour order reshuffled every sweep (production).
        # order="fixed": classes always in the given order -- validation
        # only, to reproduce exp8's fixed even/odd checkerboard exactly.
        assert order in ("random", "fixed")
        self.order = order
        self.N = nbr.shape[0]
        self.zmax = nbr.shape[1]
        self.T = np.asarray(T_values, dtype=float)
        self.n_sys = len(self.T)
        self.J = J
        self.rng = rng
        if init == "random":
            S = rng.choice(np.array([-1, 1], dtype=np.int8), size=(self.N, self.n_sys))
        else:
            S = np.full((self.N, self.n_sys), init, dtype=np.int8)
        self.S = S
        self.classes = classes
        self.A = []
        for c in classes:
            sub = nbr[c]
            ri = np.repeat(np.arange(len(c)), sub.shape[1])
            cj = sub.ravel()
            m = cj < self.N
            self.A.append(csr_matrix((np.ones(int(m.sum()), dtype=np.int8), (ri[m], cj[m])),
                                     shape=(len(c), self.N)))
        self.A_full = csr_matrix(
            (np.ones(int((nbr < self.N).sum()), dtype=np.int8),
             (np.repeat(np.arange(self.N), nbr.shape[1])[(nbr < self.N).ravel()],
              nbr.ravel()[(nbr < self.N).ravel()])),
            shape=(self.N, self.N))
        # table key = sys*(2*nh) + (s>0)*nh + (h+z),  nh = 2z+1
        self.nh = 2 * self.zmax + 1
        assert self.n_sys * 2 * self.nh < 32767
        self.sys_base = (np.arange(self.n_sys) * 2 * self.nh + self.zmax).astype(np.int16)[None, :]
        self.B = None
        self.set_field(0.0)

    def set_field(self, B):
        if self.B is not None and B == self.B:
            return
        self.B = float(B)
        h = np.arange(-self.zmax, self.zmax + 1, dtype=float)
        s = np.array([-1.0, 1.0])
        dE = 2.0 * s[None, :, None] * (self.J * h[None, None, :] + self.B)
        p = np.minimum(1.0, np.exp(-dE / self.T[:, None, None]))
        # float32 table vs float32 uniforms: p is resolved to ~6e-8, far
        # below any statistical error here
        self.ptab = p.ravel().astype(np.float32)  # (n_sys, 2, nh) flattened

    def sweep(self):
        S = self.S
        nh = np.int16(self.nh)
        if self.order == "random":
            seq = self.rng.permutation(len(self.classes))
        else:
            seq = range(len(self.classes))
        for c in seq:
            idx = self.classes[c]
            sc = S[idx]
            h = self.A[c] @ S
            key = self.sys_base + (sc > 0) * nh + h
            acc = self.rng.random(sc.shape, dtype=np.float32) < self.ptab[key]
            S[idx] = np.where(acc, -sc, sc)

    def magnetisation(self):
        """Per-spin magnetisation of each stacked system."""
        return self.S.sum(axis=0, dtype=np.int64) / self.N

    def energy(self):
        """Total energy per system: -J sum_bonds s_i s_j - B sum_i s_i."""
        S = self.S.astype(np.int64)
        h = self.A_full.astype(np.int64) @ S
        return -0.5 * self.J * (S * h).sum(axis=0) - self.B * S.sum(axis=0)


def field_schedule(B_max, dB):
    n = int(round(2 * B_max / dB)) + 1
    B_up = -B_max + dB * np.arange(n)
    B_down = B_max - dB * np.arange(n)
    return B_up, B_down


def run_loops(nbr, classes, T_values, B_max, dB, sweeps_per_step, rng, J=1.0, order="random"):
    """One full loop per stacked temperature, exp8 protocol: start saturated
    (all -1) at -B_max, ramp up to +B_max, back down to -B_max, running a
    fixed number of Metropolis sweeps at each field step and carrying the
    configuration over (never reset). M is recorded after the last sweep of
    each step. Returns B_up, M_up (n_T, n), B_down, M_down (n_T, n)."""
    eng = StackedMetropolis(nbr, classes, T_values, rng, J=J, init=-1, order=order)
    B_up, B_down = field_schedule(B_max, dB)
    M_up = np.empty((len(T_values), len(B_up)))
    M_down = np.empty((len(T_values), len(B_down)))
    for Bs, Ms in ((B_up, M_up), (B_down, M_down)):
        for k, B in enumerate(Bs):
            eng.set_field(B)
            for _ in range(sweeps_per_step):
                eng.sweep()
            Ms[:, k] = eng.magnetisation()
    return B_up, M_up, B_down, M_down


def loop_area(B_up, M_up, B_down, M_down):
    """Shoelace area of the closed loop (same formula as exp8's
    hysteresis_engine.loop_area), for 1D M arrays."""
    B = np.concatenate([B_up, B_down])
    M = np.concatenate([M_up, M_down])
    return 0.5 * abs(np.sum(B * np.roll(M, -1) - np.roll(B, -1) * M))


def _first_crossing(B, M, level=0.0, direction=+1):
    """Field at which M first crosses `level` going in `direction`
    (+1 upward, -1 downward), by linear interpolation. NaN if none."""
    d = direction * (M - level)
    idx = np.nonzero((d[:-1] < 0) & (d[1:] >= 0))[0]
    if len(idx) == 0:
        return np.nan
    i = idx[0]
    return float(B[i] + (B[i + 1] - B[i]) * (-d[i]) / (d[i + 1] - d[i]))


def _value_at(B, M, B0=0.0):
    order = np.argsort(B)
    return float(np.interp(B0, B[order], M[order]))


def loop_observables(B_up, M_up, B_down, M_down):
    """Area, coercive fields (up branch +, down branch -), remanence
    (M at B=0 on each branch) and saturation-closure diagnostics."""
    area = loop_area(B_up, M_up, B_down, M_down)
    Hc_up = _first_crossing(B_up, M_up, 0.0, +1)
    Hc_down = _first_crossing(B_down, M_down, 0.0, -1)
    Mr_down = _value_at(B_down, M_down, 0.0)
    Mr_up = _value_at(B_up, M_up, 0.0)
    return dict(
        area=area,
        Hc_up=Hc_up, Hc_down=Hc_down,
        Hc=0.5 * (Hc_up - Hc_down) if np.isfinite(Hc_up) and np.isfinite(Hc_down) else np.nan,
        Mr_down=Mr_down, Mr_up=Mr_up,
        Mr=0.5 * (Mr_down - Mr_up),
        M_top_up=float(M_up[-1]), M_top_down=float(M_down[0]),
        M_end_down=float(M_down[-1]),
        closure_top=float(abs(M_up[-1] - M_down[0])),
    )
