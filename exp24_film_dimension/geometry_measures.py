"""
Geometry measurements for exp24 (film dimension). Pure geometry, no spins.

All functions take boolean occupancy arrays whose axis 0 is the film-height
direction (open) and whose remaining axes are lateral. `periodic=True` means
the lateral axes wrap around (BD films, matched random controls); the
fractal controls (percolation cluster, Sierpinski carpet) are not periodic.

Measures
--------
box_count       N(l): number of l x l (x l) boxes containing >= 1 occupied
                site, on a tiling of the array cropped to a multiple of l.
sandbox_mass    M(l): mean number of occupied sites in an l x l (x l) box
                centred on an occupied site (mass-radius / sandbox method).
                Boxes must lie inside the array along every open axis.
pore_stats      connected components of the EMPTY set inside the window
                (4- or 8-connectivity in 2D); pores touching any window edge
                are excluded (minus-sampling: the window edges cut them).
corr_x          normalised two-point function along a lateral axis,
                G(r) = (<n(x) n(x+r)> - rho^2) / (rho - rho^2),  G(0) = 1.
corr_y          the same along the height axis (open, direct sum).

Controls
--------
random_site     uncorrelated site dilution at density rho (D = 2 or 3 above
                the lattice scale).
percolation_cluster  largest 4-connected cluster of square-lattice site
                percolation at p_c = 0.592746 (D_f = 91/48 = 1.8958).
sierpinski_carpet    deterministic carpet, D = log 8 / log 3 = 1.8928.
"""

import numpy as np
from scipy import ndimage

P_C_SQUARE_SITE = 0.592746          # Newman & Ziff (2000)


# ---------------------------------------------------------------- box counting
def box_count(occ, ells):
    """Return list of (ell, n_boxes_total, n_boxes_occupied)."""
    out = []
    for ell in ells:
        n = [s // ell for s in occ.shape]
        if min(n) < 1:
            continue
        crop = occ[tuple(slice(0, k * ell) for k in n)]
        shp = []
        for k in n:
            shp += [k, ell]
        blocks = crop.reshape(shp).any(axis=tuple(range(1, 2 * occ.ndim, 2)))
        out.append((ell, int(blocks.size), int(blocks.sum())))
    return out


# ------------------------------------------------------------------ sandbox
def _integral(a):
    """Summed-area table with a leading zero plane on every axis (int32 is
    enough: every array here has < 2^31 sites)."""
    s = a.astype(np.int32)
    for ax in range(a.ndim):
        s = np.cumsum(s, axis=ax, dtype=np.int32)
    return np.pad(s, [(1, 0)] * a.ndim)


def sandbox_mass(occ, ells, rng, periodic=True, n_centers=200_000):
    """Return list of (ell, mean_mass, n_centers_used).

    Centres are a uniform random sample of occupied sites. For each ell the
    box spans [c - ell//2, c - ell//2 + ell) along every axis; along open
    axes only centres whose box lies fully inside are used, along periodic
    (lateral) axes the array is padded by wrap-around."""
    ells = [e for e in ells if e <= min(occ.shape)]
    if not ells:
        return []
    pad = max(ells) // 2 + 1
    if periodic:
        pw = [(0, 0)] + [(pad, pad)] * (occ.ndim - 1)
        arr = np.pad(occ, pw, mode="wrap")
        offs = np.array([0] + [pad] * (occ.ndim - 1))
    else:
        arr = occ
        offs = np.zeros(occ.ndim, dtype=np.int64)
    S = _integral(arr)
    sites = np.argwhere(occ)
    if len(sites) > n_centers:
        sites = sites[rng.choice(len(sites), n_centers, replace=False)]
    out = []
    nd = occ.ndim
    corners = np.array(np.meshgrid(*[[0, 1]] * nd, indexing="ij")).reshape(nd, -1).T
    for ell in ells:
        a = ell // 2
        lo = sites - a
        ok = (lo[:, 0] >= 0) & (lo[:, 0] + ell <= occ.shape[0])
        if not periodic:
            for ax in range(1, nd):
                ok &= (lo[:, ax] >= 0) & (lo[:, ax] + ell <= occ.shape[ax])
        lo = lo[ok] + offs
        if len(lo) == 0:
            continue
        tot = np.zeros(len(lo), dtype=np.int64)
        for c in corners:
            idx = tuple(lo[:, ax] + c[ax] * ell for ax in range(nd))
            sign = (-1) ** (nd - int(c.sum()))
            tot += sign * S[idx]
        out.append((ell, float(tot.mean()), int(len(lo))))
    return out


# -------------------------------------------------------------------- pores
def pore_stats(occ, conn):
    """Empty-set components inside a 2D window. conn = 4 or 8.

    Returns dict with interior-pore size and bounding-box extent histograms
    (bincount arrays; extent = max(height, width), extent_y = height along
    the growth direction, extent_x = lateral width), counts, and the fraction of empty sites
    that sit in edge-touching (excluded) components."""
    empty = ~occ
    struct = ndimage.generate_binary_structure(2, 1 if conn == 4 else 2)
    lab, n = ndimage.label(empty, structure=struct)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    edge = np.zeros(n + 1, dtype=bool)
    for border in (lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]):
        edge[np.unique(border)] = True
    edge[0] = True                          # label 0 = occupied sites
    interior = np.flatnonzero(~edge)
    # bounding boxes, vectorised (find_objects is too memory-hungry for the
    # ~10^6 components of a 4096-wide window)
    flat = lab.ravel()
    nz = np.flatnonzero(flat)
    order = nz[np.argsort(flat[nz], kind="stable")]
    labs_sorted = flat[order]
    starts = np.flatnonzero(np.r_[True, labs_sorted[1:] != labs_sorted[:-1]])
    ids = labs_sorted[starts]
    rows, cols = np.divmod(order, lab.shape[1])
    ey = np.zeros(n + 1, dtype=np.int64)
    ex = np.zeros(n + 1, dtype=np.int64)
    ey[ids] = np.maximum.reduceat(rows, starts) - np.minimum.reduceat(rows, starts) + 1
    ex[ids] = np.maximum.reduceat(cols, starts) - np.minimum.reduceat(cols, starts) + 1
    s_int = sizes[interior]
    ey_int, ex_int = ey[interior], ex[interior]
    e_int = np.maximum(ey_int, ex_int)
    n_empty = int(empty.sum())
    edge_empty = int(sizes[1:][edge[1:]].sum())
    return dict(
        size_hist=np.bincount(s_int) if len(s_int) else np.zeros(1, int),
        extent_hist=np.bincount(e_int) if len(e_int) else np.zeros(1, int),
        extent_y_hist=np.bincount(ey_int) if len(e_int) else np.zeros(1, int),
        extent_x_hist=np.bincount(ex_int) if len(e_int) else np.zeros(1, int),
        n_pores=int(len(s_int)),
        mean_size=float(s_int.mean()) if len(s_int) else np.nan,
        max_size=int(s_int.max()) if len(s_int) else 0,
        max_extent=int(e_int.max()) if len(e_int) else 0,
        frac_empty_edge=edge_empty / n_empty if n_empty else np.nan,
        largest_edge_component=int(sizes[1:][edge[1:]].max()) if edge[1:].any() else 0,
    )


# -------------------------------------------------------------- correlations
def corr_x(occ, rmax, axis=1):
    """Normalised two-point function along a periodic lateral axis (FFT)."""
    n = occ.astype(np.float64)
    rho = n.mean()
    f = np.fft.rfft(n, axis=axis)
    ac = np.fft.irfft(f * np.conj(f), n=occ.shape[axis], axis=axis)
    ac = ac.mean(axis=tuple(a for a in range(occ.ndim) if a != axis))
    ac = ac / occ.shape[axis]
    g = np.full(rmax + 1, np.nan)
    m = min(rmax, occ.shape[axis] // 2) + 1
    g[:m] = (ac[:m] - rho ** 2) / (rho - rho ** 2)
    return g


def corr_y(occ, rmax):
    """Normalised two-point function along the (open) height axis."""
    n = occ.astype(np.float64)
    rho = n.mean()
    g = np.full(rmax + 1, np.nan)
    for r in range(min(rmax, n.shape[0] - 1) + 1):
        g[r] = (np.mean(n[: n.shape[0] - r] * n[r:]) - rho ** 2) / (rho - rho ** 2)
    return g


# ------------------------------------------------------------------ controls
def random_site(shape, rho, rng):
    return rng.random(shape) < rho


def percolation_cluster(Lp, rng, p=P_C_SQUARE_SITE):
    """Largest 4-connected cluster at p_c on an Lp x Lp open lattice.
    Returns (cluster mask, spans_vertically, spans_horizontally)."""
    occ = rng.random((Lp, Lp)) < p
    lab, n = ndimage.label(occ)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    big = int(np.argmax(sizes))
    cl = lab == big
    span_v = bool(cl[0].any() and cl[-1].any())
    span_h = bool(cl[:, 0].any() and cl[:, -1].any())
    return cl, span_v, span_h


def sierpinski_carpet(level):
    c = np.ones((1, 1), dtype=bool)
    k = np.ones((3, 3), dtype=bool)
    k[1, 1] = False
    for _ in range(level):
        c = np.kron(k, c).astype(bool)
    return c
