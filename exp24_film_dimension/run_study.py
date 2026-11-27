"""
Experiment 24: is the ballistic-deposition (BD) film fractal, or porous but
d-dimensional in bulk?  Pure geometry, no spins, no Monte Carlo.

Systems (all written to data/; analyze_and_plot.py reads only data/)
  BD2D     1+1D BD films from exp10's deposition_multilayer.py (verbatim),
           L in {256, 1024, 4096}, n_layers = L/2 (aspect ratio r = 0.5, the
           largest r used for the Ising films), 20 replicas per L.
  RAND2D   uncorrelated site dilution, one per BD2D replica, same window
           shape and same density as that replica's bulk window.
  PERC2D   spanning (incipient infinite) cluster of square-lattice site
           percolation at p_c on a 2048 x 2048 open lattice: lattices are
           redrawn until the largest cluster spans top-to-bottom; 10 replicas
           (D_f = 91/48).
  CARPET   Sierpinski carpet, level 7 (2187 x 2187), D = log8/log3.
  BD3D     2+1D BD films from exp20's deposition_3d_multilayer.py (verbatim,
           same rule as exp18), L in {64, 128}, n_layers = L, 10 replicas.
  RAND3D   matched uncorrelated control for each BD3D replica.

Bulk window (BD films): rows y_lo <= y < y_hi with y_lo = Y_LO (fixed
substrate margin) and y_hi = min(min(h) - 2W, mean(h) - 5W), W = std(h),
so the window lies wholly below every column top and at least five
interface widths below the mean surface.

Usage: python3 run_study.py [--quick]
"""

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from deposition_multilayer import deposit_multilayer, occupancy_grid
from deposition_3d_multilayer import deposit_multilayer_3d
import geometry_measures as gm

MASTER_SEED = 20261124
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

ELLS_2D = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256,
           384, 512, 768, 1024]
ELLS_3D = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48]
ELLS_CARPET_EXTRA = [9, 27, 81, 243, 729]
RMAX_CORR = 64

CFG_FULL = dict(L2=[256, 1024, 4096], reps2=20, r2=0.5, Y_LO2=32,
                Lp=2048, reps_p=10, carpet_level=7,
                L3=[64, 128], reps3=10, r3=1.0, Y_LO3=16, prefix="")
CFG_QUICK = dict(L2=[128, 256], reps2=2, r2=0.5, Y_LO2=16,
                 Lp=256, reps_p=2, carpet_level=4,
                 L3=[32], reps3=2, r3=1.0, Y_LO3=8, prefix="quick_")


def _window_bounds(h, y_lo):
    W = float(np.std(h))
    y_hi = int(np.floor(min(h.min() - 2 * W, h.mean() - 5 * W)))
    return W, y_hi


def _ells_for(win, ells):
    return [e for e in ells if e <= min(win.shape) // 4]


def _measure(system, L, rep, win, rng, periodic, ells, do_pores, extra):
    """Common measurement block. Returns dict of row-lists."""
    ells = _ells_for(win, ells)
    bc = gm.box_count(win, ells)
    sb = {e: (m, n) for e, m, n in gm.sandbox_mass(win, ells, rng, periodic=periodic)}
    box_rows = [dict(system=system, L=L, replica=rep, ell=e, n_boxes_total=nt,
                     n_boxes_occupied=no, sandbox_mass=sb.get(e, (np.nan, 0))[0],
                     n_sandbox_centers=sb.get(e, (np.nan, 0))[1])
                for e, nt, no in bc]
    summ = dict(system=system, L=L, replica=rep, win_height=win.shape[0],
                win_width=win.shape[1], bulk_density=float(win.mean()))
    summ.update(extra)
    pore_rows, corr_rows = [], []
    if do_pores:
        for conn in (4, 8):
            ps = gm.pore_stats(win, conn)
            for k in ("n_pores", "mean_size", "max_size", "max_extent",
                      "frac_empty_edge", "largest_edge_component"):
                summ[f"pore{conn}_{k}"] = ps[k]
            for kind in ("size", "extent", "extent_y", "extent_x"):
                hist = ps[f"{kind}_hist"]
                for v in np.flatnonzero(hist):
                    pore_rows.append(dict(system=system, L=L, replica=rep, conn=conn,
                                          kind=kind, value=int(v), count=int(hist[v])))
    if periodic:
        gx = gm.corr_x(win, RMAX_CORR, axis=win.ndim - 1)
        gy = gm.corr_y(win, RMAX_CORR)
        for r in range(RMAX_CORR + 1):
            corr_rows.append(dict(system=system, L=L, replica=rep, r=r,
                                  G_lateral=gx[r], G_height=gy[r]))
    return dict(box=box_rows, summary=[summ], pores=pore_rows, corr=corr_rows)


def task_bd2d(L, rep, n_layers, y_lo, seed_bd, seed_rand, snapshot_path):
    t0 = time.time()
    rng = np.random.default_rng(seed_bd)
    h, particles, H = deposit_multilayer(L, n_layers, rng)
    occ = occupancy_grid(particles, H, L)
    W, y_hi = _window_bounds(h, y_lo)
    win = occ[y_lo:y_hi]
    prof = occ.mean(axis=1)
    extra = dict(n_layers=n_layers, mean_h=float(h.mean()), min_h=int(h.min()),
                 max_h=int(H), W=W, y_lo=y_lo, y_hi=y_hi,
                 overall_density=float(occ.sum() / (L * h.mean())))
    if snapshot_path:
        np.savez_compressed(snapshot_path, occ_packed=np.packbits(occ, axis=1),
                            shape=np.array(occ.shape), h=h, y_lo=y_lo, y_hi=y_hi, L=L)
    m_rng = np.random.default_rng(seed_bd.spawn(1)[0])
    out = _measure("BD2D", L, rep, win, m_rng, True, ELLS_2D, True, extra)
    out["profile"] = [dict(system="BD2D", L=L, replica=rep, y=y, density=float(prof[y]))
                      for y in range(len(prof))]
    # matched uncorrelated control: same window shape, same density
    rng_r = np.random.default_rng(seed_rand)
    rwin = gm.random_site(win.shape, float(win.mean()), rng_r)
    outr = _measure("RAND2D", L, rep, rwin, rng_r, True, ELLS_2D, True,
                    dict(target_density=float(win.mean())))
    for k in outr:
        out.setdefault(k, []).extend(outr[k])
    out["msg"] = f"BD2D L={L} rep={rep} rho={win.mean():.4f} win={win.shape} ({time.time()-t0:.1f}s)"
    return out


def task_bd3d(L, rep, n_layers, y_lo, seed_bd, seed_rand):
    t0 = time.time()
    rng = np.random.default_rng(seed_bd)
    h, particles, H = deposit_multilayer_3d(L, n_layers, rng)
    occ = np.zeros((H, L, L), dtype=bool)
    occ[particles[:, 0], particles[:, 1], particles[:, 2]] = True
    W, y_hi = _window_bounds(h, y_lo)
    win = occ[y_lo:y_hi]
    prof = occ.mean(axis=(1, 2))
    extra = dict(n_layers=n_layers, mean_h=float(h.mean()), min_h=int(h.min()),
                 max_h=int(H), W=W, y_lo=y_lo, y_hi=y_hi,
                 overall_density=float(occ.sum() / (L * L * h.mean())))
    m_rng = np.random.default_rng(seed_bd.spawn(1)[0])
    out = _measure("BD3D", L, rep, win, m_rng, True, ELLS_3D, False, extra)
    out["profile"] = [dict(system="BD3D", L=L, replica=rep, y=y, density=float(prof[y]))
                      for y in range(len(prof))]
    rng_r = np.random.default_rng(seed_rand)
    rwin = gm.random_site(win.shape, float(win.mean()), rng_r)
    outr = _measure("RAND3D", L, rep, rwin, rng_r, True, ELLS_3D, False,
                    dict(target_density=float(win.mean())))
    for k in outr:
        out.setdefault(k, []).extend(outr[k])
    out["msg"] = f"BD3D L={L} rep={rep} rho={win.mean():.4f} win={win.shape} ({time.time()-t0:.1f}s)"
    return out


def task_perc(Lp, rep, seed):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    # incipient infinite cluster: redraw until the largest cluster spans
    # top-to-bottom (at p_c this happens about half the time)
    for attempt in range(1, 101):
        cl, sv, sh = gm.percolation_cluster(Lp, rng)
        if sv:
            break
    out = _measure("PERC2D", Lp, rep, cl, rng, False, ELLS_2D, False,
                   dict(cluster_size=int(cl.sum()), spans_v=sv, spans_h=sh, n_draws=attempt))
    out["msg"] = (f"PERC2D Lp={Lp} rep={rep} M={cl.sum()} span=({sv},{sh}) draws={attempt} "
                  f"({time.time()-t0:.1f}s)")
    return out


def task_carpet(level, seed):
    rng = np.random.default_rng(seed)
    c = gm.sierpinski_carpet(level)
    ells = sorted(set(ELLS_2D) | set(ELLS_CARPET_EXTRA))
    out = _measure("CARPET", c.shape[0], 0, c, rng, False, ells, False,
                   dict(level=level))
    out["msg"] = f"CARPET level={level} size={c.shape} density={c.mean():.4f}"
    return out


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    cfg = CFG_QUICK if args.quick else CFG_FULL
    pre = cfg["prefix"]
    os.makedirs(DATA, exist_ok=True)

    # Seed layout: 6 top-level streams, fixed order; each spawns per (L, rep).
    ss_bd2, ss_r2, ss_p, ss_c, ss_bd3, ss_r3 = np.random.SeedSequence(MASTER_SEED).spawn(6)
    bd2_L = ss_bd2.spawn(len(cfg["L2"]))
    r2_L = ss_r2.spawn(len(cfg["L2"]))
    bd3_L = ss_bd3.spawn(len(cfg["L3"]))
    r3_L = ss_r3.spawn(len(cfg["L3"]))

    tasks = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, L in enumerate(cfg["L2"]):
            nl = int(round(cfg["r2"] * L))
            sb, sr = bd2_L[i].spawn(cfg["reps2"]), r2_L[i].spawn(cfg["reps2"])
            for rep in range(cfg["reps2"]):
                snap = (os.path.join(DATA, f"{pre}snapshot_bd2d_L{L}.npz")
                        if rep == 0 else None)
                tasks.append(ex.submit(task_bd2d, L, rep, nl, cfg["Y_LO2"], sb[rep], sr[rep], snap))
        sp = ss_p.spawn(cfg["reps_p"])
        for rep in range(cfg["reps_p"]):
            tasks.append(ex.submit(task_perc, cfg["Lp"], rep, sp[rep]))
        tasks.append(ex.submit(task_carpet, cfg["carpet_level"], ss_c))
        for i, L in enumerate(cfg["L3"]):
            nl = int(round(cfg["r3"] * L))
            sb, sr = bd3_L[i].spawn(cfg["reps3"]), r3_L[i].spawn(cfg["reps3"])
            for rep in range(cfg["reps3"]):
                tasks.append(ex.submit(task_bd3d, L, rep, nl, cfg["Y_LO3"], sb[rep], sr[rep]))

        acc = {}
        t0 = time.time()
        for done, fut in enumerate(as_completed(tasks), 1):
            out = fut.result()
            msg = out.pop("msg")
            for k, v in out.items():
                acc.setdefault(k, []).extend(v)
            el = time.time() - t0
            print(f"[{done}/{len(tasks)}] {msg} elapsed={el:.0f}s "
                  f"eta_naive={el / done * (len(tasks) - done):.0f}s", flush=True)

    sort_key = lambda r: (r["system"], r["L"], r["replica"])
    write_csv(os.path.join(DATA, f"{pre}box_counting.csv"),
              sorted(acc.get("box", []), key=lambda r: (*sort_key(r), r["ell"])))
    write_csv(os.path.join(DATA, f"{pre}summary.csv"), sorted(acc.get("summary", []), key=sort_key))
    write_csv(os.path.join(DATA, f"{pre}pore_hist.csv"),
              sorted(acc.get("pores", []), key=lambda r: (*sort_key(r), r["conn"], r["kind"], r["value"])))
    write_csv(os.path.join(DATA, f"{pre}correlation.csv"),
              sorted(acc.get("corr", []), key=lambda r: (*sort_key(r), r["r"])))
    write_csv(os.path.join(DATA, f"{pre}density_profile.csv"),
              sorted(acc.get("profile", []), key=lambda r: (*sort_key(r), r["y"])))

    meta = dict(experiment="exp24_film_dimension", master_seed=MASTER_SEED,
                seed_layout="SeedSequence(MASTER_SEED).spawn(6) -> [BD2D, RAND2D, PERC2D, "
                            "CARPET, BD3D, RAND3D]; BD/RAND streams spawn(len(L)) then "
                            "spawn(reps) per L; BD measurement rng = child.spawn(1)[0]",
                quick=args.quick, config=cfg, ells_2d=ELLS_2D, ells_3d=ELLS_3D,
                ells_carpet_extra=ELLS_CARPET_EXTRA, rmax_corr=RMAX_CORR,
                window_rule="y_lo = Y_LO; y_hi = floor(min(min(h) - 2W, mean(h) - 5W))",
                box_size_rule="ell <= min(window shape) // 4",
                sandbox="200k random occupied centres per replica; box [c-ell//2, c-ell//2+ell)",
                pores="empty-set components inside the bulk window, 4- and 8-connectivity, "
                      "edge-touching components excluded",
                p_c_square_site=gm.P_C_SQUARE_SITE,
                deposition_modules={"deposition_multilayer.py": "verbatim copy of exp10",
                                    "deposition_3d_multilayer.py": "verbatim copy of exp20"},
                runtime_s=time.time() - t0)
    with open(os.path.join(DATA, f"{pre}metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Done. {len(tasks)} tasks in {time.time() - t0:.0f}s, data in {DATA}", flush=True)


if __name__ == "__main__":
    main()
