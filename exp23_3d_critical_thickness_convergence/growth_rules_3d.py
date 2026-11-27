"""
3D film growth rules at continuous coverage, for comparing fragmentation
statistics across growth processes (exp20).

Geometry convention (same as exp18): occupancy array occ[y, x, z], with
y = height (open; y=0 sits on the non-magnetic substrate) and x, z = lateral
(periodic). h[x, z] = height of the column top (index of the highest occupied
site + 1).

Rules
-----
BD          : 4-neighbour lateral-sticking ballistic deposition. Identical to
              deposit_multilayer_3d (exp18): the particle lands at
              y = max(h[x,z], max_n h[n] - 1).
BDSTICK(p)  : the particle falls down column (x,z). At every level y >= h[x,z]
              where a lateral neighbour is occupied, it sticks with probability
              p (checked from the top down). If it never sticks, it lands on
              its own column top, y = h[x,z]. p = 1 reproduces BD exactly.
MIX(q)      : each particle does BD with probability q, otherwise random
              deposition (y = h[x,z]). q = 1 is BD; q = 0 is RD.
RAND(H)     : uncorrelated control; each site of an H x L x L slab is occupied
              independently with probability rho = theta / H.
"""

import numpy as np


def _grow(occ, need):
    """Return occ enlarged along the height axis so that index need-1 exists."""
    H = occ.shape[0]
    if need <= H:
        return occ
    new = np.zeros((max(need, 2 * H), occ.shape[1], occ.shape[2]), dtype=bool)
    new[:H] = occ
    return new


def deposit(L, theta, rule, param, rng):
    """Grow one film. Returns (occ trimmed to max height, h, N)."""
    if rule == "RAND":
        H = int(param)
        rho = theta / H
        if rho > 1:
            raise ValueError(f"RAND H={H}: theta={theta} exceeds full occupancy")
        occ = rng.random((H, L, L)) < rho
        h = np.where(occ.any(axis=0), H - np.argmax(occ[::-1], axis=0), 0)
        return occ, h, int(occ.sum())

    n = int(round(theta * L * L))
    xs = rng.integers(0, L, size=n)
    zs = rng.integers(0, L, size=n)
    h = np.zeros((L, L), dtype=np.int64)
    occ = np.zeros((max(8, int(4 * theta) + 8), L, L), dtype=bool)

    stick_p = float(param) if rule == "BDSTICK" else 1.0
    bd_q = float(param) if rule == "MIX" else 1.0
    if rule not in ("BD", "BDSTICK", "MIX"):
        raise ValueError(f"unknown rule {rule}")

    for x, z in zip(xs.tolist(), zs.tolist()):
        xp, xm, zp, zm = (x + 1) % L, (x - 1) % L, (z + 1) % L, (z - 1) % L
        hc = h[x, z]
        if bd_q < 1.0 and rng.random() >= bd_q:
            y = hc                                   # RD move
        else:
            hn = max(h[xp, z], h[xm, z], h[x, zp], h[x, zm])
            if stick_p >= 1.0:
                y = max(hc, hn - 1)                  # BD (exact exp18 rule)
            else:
                y = hc
                for lev in range(hn - 1, hc - 1, -1):   # top-down past neighbours
                    if (occ[lev, xp, z] or occ[lev, xm, z]
                            or occ[lev, x, zp] or occ[lev, x, zm]):
                        if rng.random() < stick_p:
                            y = lev
                            break
        occ = _grow(occ, y + 2)
        occ[y, x, z] = True
        h[x, z] = y + 1

    return occ[: int(h.max())], h, n


# ---------------------------------------------------------------------------
# exp23 addition (the code above is a verbatim copy of exp20's module).
# ---------------------------------------------------------------------------
def deposit_bd_layered(L, theta, rng):
    """BD at continuous coverage theta, drawing landing columns in per-layer
    chunks so that, at integer theta and for the same rng, the film is
    IDENTICAL to exp18's deposit_multilayer_3d (which draws xs[L*L] then
    zs[L*L] once per layer). exp20's `deposit(.., "BD", ..)` draws all xs then
    all zs at once, so it matches exp18 exactly only at theta = 1 (the two
    are the same random process, only the RNG consumption order differs).

    For non-integer theta the last (partial) layer still draws a full
    L*L chunk of xs and zs and uses only the first m = n - floor(theta)*L*L
    of them, so a film grown to theta is exactly the initial segment of the
    film grown to ceil(theta) with the same seed.

    The growth rule itself is exp20's BD line, y = max(h[x,z], max_n h[n]-1),
    which is algebraically the same as exp18's
    h[x,z] = max(h[x,z]+1, max_n h[n]).

    Returns (h, particles, actual_height) in exp18's format: particles is an
    (N, 3) int array of (y, x, z) landing sites in deposition order.
    """
    LL = L * L
    n = int(round(theta * LL))
    n_chunks = -(-n // LL)
    h = np.zeros((L, L), dtype=np.int64)
    particles = np.zeros((n, 3), dtype=np.int64)
    idx = 0
    for c in range(n_chunks):
        xs = rng.integers(0, L, size=LL)
        zs = rng.integers(0, L, size=LL)
        m = min(LL, n - c * LL)
        for x, z in zip(xs[:m].tolist(), zs[:m].tolist()):
            hn = max(h[(x + 1) % L, z], h[(x - 1) % L, z],
                     h[x, (z + 1) % L], h[x, (z - 1) % L])
            y = max(h[x, z], hn - 1)
            h[x, z] = y + 1
            particles[idx] = (y, x, z)
            idx += 1
    return h, particles, int(h.max())
