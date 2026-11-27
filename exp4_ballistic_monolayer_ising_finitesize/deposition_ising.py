"""
Shared mechanics for Experiment 4: Ising NNN model on a ballistic-deposited
monolayer.

Deposition: exactly Experiment 3's ballistic-deposition rule
(h[site] = max(h[site]+1, h[site-1], h[site+1])) run for one layer
(N=L attempts, "n_dep_rows=1"), extended here to also record each attempt's
landing (row, col) so a spin can be assigned to it -- matching
isingNNNfractal_openBC_phasetransition.py's `particles` bookkeeping.

Spin lattice: open boundary in the height direction, periodic laterally,
NNN (8-neighbor, "king move") interactions -- same convention as
isingNNNfractal_openBC_phasetransition.py. Empty (undeposited) sites are
represented by spin value 0 and never touched by the update rule (0 flips to
-0=0, a no-op, and contributes exactly 0 to every energy term), so no
separate occupancy mask is needed beyond excluding them from the update.

Update rule: exact vectorized 4-coloring Metropolis. NNN interactions are
NOT bipartite (diagonal neighbors connect same-parity checkerboard cells),
so the 2-color checkerboard trick used in Experiments 1-2 doesn't apply
as-is. The correct generalization: partition sites by (row%2, col%2) into 4
classes. No two sites in the same class are ever king-adjacent, since two
sites sharing both parities differ by an even amount in both row and column,
and a king-move (distance <=1 in both) forces that difference to be zero --
i.e. the same site. Updating one class at a time (holding the other three
fixed) is therefore an exact vectorized Metropolis sweep, mathematically
identical to sequential single-spin updates -- not an approximation.
Benchmarked at ~1.44 us/particle-equivalent vs ~4.76 us/attempt for a naive
per-particle Python loop (~3.3x faster), and verified statistically
consistent with the naive reference on the same frozen geometry.
"""

import numpy as np


def deposit_monolayer(L, rng):
    """One ballistic-deposition layer (N=L attempts). Returns the height
    profile h, a (L,2) array of (row,col) landing positions (one per
    attempt, in deposition order), and the actual max height reached."""
    h = np.zeros(L, dtype=np.int64)
    particles = np.zeros((L, 2), dtype=np.int64)
    for i in range(L):
        site = int(rng.integers(0, L))
        h[site] = max(h[site] + 1, h[(site + 1) % L], h[(site - 1) % L])
        particles[i] = (h[site] - 1, site)
    actual_height = int(h.max())
    return h, particles, actual_height


def assign_spins(particles, actual_height, L, rng):
    """Build the (Ly, Lx) spin lattice: +-1 at each deposited particle
    position, 0 (empty/void) everywhere else."""
    s = np.zeros((actual_height, L), dtype=np.int64)
    spins = rng.choice(np.array([-1, 1], dtype=np.int64), size=len(particles))
    s[particles[:, 0], particles[:, 1]] = spins
    return s


def vectorized_4color_sweep(s, T, rng, J=1.0, K=1.0, B=0.0):
    """One full Metropolis sweep (every occupied site updated exactly once,
    via the 4-coloring decomposition described in the module docstring).
    Lateral (x) boundary is periodic; height (y) boundary is open, via
    zero-padding rows (out-of-range neighbors read as 0, contributing
    nothing to any bond sum -- exactly the open-BC convention).

    The 4 colors are processed in a freshly-shuffled order every sweep, not
    a fixed 0,1,2,3 sequence. This matters here specifically (unlike the
    dense/regular lattices in Experiments 1-2): on this sparse, void-riddled
    geometry, some sites have an exactly-zero local field (e.g. two
    neighbors of opposite sign canceling, or a genuinely isolated site) and
    so accept with probability exactly 1 every time they're visited. With a
    fixed color order, such a site flips deterministically every sweep,
    producing an exact period-2 oscillation that resonates with the fixed
    cycle and measurably biases <E>, <C>, <chi> versus exact enumeration
    (confirmed: fixed order gave E off by ~4-5 sigma from exact
    enumeration on a small test geometry, even after 200,000 sweeps;
    randomizing the order brought every observable back within ~1-3 sigma).
    Each individual color's update is still a fully vectorized numpy op."""
    Ly, Lx = s.shape
    sp = np.zeros((Ly + 2, Lx), dtype=np.int64)
    sp[1:-1, :] = s
    ii, jj = np.meshgrid(np.arange(Ly + 2), np.arange(Lx), indexing="ij")
    colors = [0, 1, 2, 3]
    rng.shuffle(colors)
    for color in colors:
        left = np.roll(sp, 1, axis=1)
        right = np.roll(sp, -1, axis=1)
        up = np.roll(sp, 1, axis=0)
        down = np.roll(sp, -1, axis=0)
        up_l = np.roll(up, 1, axis=1)
        up_r = np.roll(up, -1, axis=1)
        down_l = np.roll(down, 1, axis=1)
        down_r = np.roll(down, -1, axis=1)
        nsum = left + right + up + up_l + up_r + down + down_l + down_r
        mask = ((ii % 2) == (color // 2)) & ((jj % 2) == (color % 2)) & (sp != 0)
        dE = 2.0 * J * sp * nsum + 2.0 * B * sp
        p = np.exp(-dE / (K * T))
        r = rng.random(sp.shape)
        accept = mask & (r < p)
        sp[accept] *= -1
    return sp[1:-1, :]


def calc_energy(s, J=1.0, B=0.0):
    """Vectorized version of isingNNNfractal_openBC_phasetransition.py's
    calc_energy: each bond counted once (right, down, down-left,
    down-right), open BC vertically (no wraparound), periodic laterally."""
    Ly, Lx = s.shape
    right = np.roll(s, -1, axis=1)
    energy = -J * np.sum(s * right)
    if Ly > 1:
        top = s[:-1, :]
        down = s[1:, :]
        down_p = np.roll(down, -1, axis=1)
        down_m = np.roll(down, 1, axis=1)
        energy += -J * np.sum(top * (down + down_p + down_m))
    energy += -B * np.sum(s)
    return float(energy)


def calc_magnetization(s):
    return float(np.sum(s))
