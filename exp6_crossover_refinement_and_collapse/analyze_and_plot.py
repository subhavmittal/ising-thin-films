"""
Analysis & plotting for Experiment 6 (crossover refinement + data collapse).
Reads three data sources -- no Monte Carlo here:
  1. data/raw_results_exp5_reference.csv (+ _lowT_r0125.csv) -- exp5's
     UNMODIFIED original results for r=0.125, 0.5, 1, 2 at L=16,32,64,128,
     copied verbatim (not recomputed) for continuity/comparability.
  2. data/raw_results_newr.csv -- exp6 part A, new intermediate aspect
     ratios r=0.2, 0.25, 0.3 at the same L=16,32,64,128 grid.
  3. data/raw_results_L256.csv -- exp6 part B, L=256 extension at exp5's
     confirmed transition-like r=0.5, 1, 2 (narrow T grid around exp5's
     fitted peak locations).

This produces four kinds of results, matching exp5's README "Future work"
list plus the user's new request to plot magnetization:

  A. Narrowed crossover: per-r bulk-observable plots now include
     magnetization (not just specific heat / susceptibility), and the
     headline crossover_summary.png spans the finer r grid
     [0.125, 0.2, 0.25, 0.3, 0.5, 1, 2] using a consistent L=16..128 range
     for every r (fair comparison, matches exp5's convention).
  B. L=256 saturation check: for r=0.5, 1, 2, compares the susceptibility
     peak-height power-law exponent fit with L=16..128 (exp5-only) against
     L=16..256 (with the new point) -- if the exponent is unchanged the
     growth is persisting; if it visibly drops, the crossover length is
     being approached.
  C. Magnetization vs T plots per r (order parameter) -- expect a smoothly
     broad decay with no L-dependence at r=0.125 (T_c=0, matches exp1's
     exact chain) vs an increasingly sharp drop with growing L at
     transition-like r (order-parameter finite-size rounding sharpening
     toward a true discontinuity in the L->infinity limit).
  D. Data collapse for every r with a confirmed genuine interior
     susceptibility peak: exponents are FITTED from this data (no exact
     theory exists for this disordered/porous medium), not assumed --
     gamma/nu from the chi peak-height log-log slope (already computed for
     the peak-scaling plots), 1/nu from a log-log fit of |T*(L)-T_c(fit)|
     vs L (T_c(fit) itself from the existing linear 1/L extrapolation),
     and beta/nu from a log-log fit of M(T_c(fit), L) vs L. Susceptibility
     and magnetization are both overlaid in rescaled form against
     (T-T_c)*L^(1/nu); a good collapse (curves for different L falling on
     one curve near T_c) is a stronger confirmation than the peak-scaling
     exponents alone, mirroring Experiments 1-2's methodology.
"""

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
FIG_DIR = os.path.join(HERE, "figures")

L_HEADLINE = [16, 32, 64, 128]
R_ALL = [0.125, 0.2, 0.25, 0.3, 0.5, 1, 2]
R_L256 = [0.5, 1, 2]
L256 = 256

R0125_EXT_FILES = [
    "raw_results_replica_check_r0125.csv",       # L=128, 256, 30 replicas
    "raw_results_replica_check_r0125_L512.csv",  # L=512, 30 replicas
]


def load_csv(path):
    rows = []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append({
                "r": float(row["r"]),
                "L": int(row["L"]),
                "T": float(row["T"]),
                "avg_E": float(row["avg_E"]),
                "avg_M": float(row["avg_M"]),
                "actual_height": int(row["actual_height"]),
                "specific_heat": float(row["specific_heat"]),
                "susceptibility": float(row["susceptibility"]),
            })
    return rows


def load_all_raw():
    rows = []
    rows += load_csv(os.path.join(DATA_DIR, "raw_results_exp5_reference.csv"))
    lowT_path = os.path.join(DATA_DIR, "raw_results_exp5_reference_lowT_r0125.csv")
    if os.path.exists(lowT_path):
        rows += load_csv(lowT_path)
    rows += load_csv(os.path.join(DATA_DIR, "raw_results_newr.csv"))
    lowT_newr_path = os.path.join(DATA_DIR, "raw_results_lowT_newr.csv")
    if os.path.exists(lowT_newr_path):
        rows += load_csv(lowT_newr_path)
    rows += load_csv(os.path.join(DATA_DIR, "raw_results_L256.csv"))
    return rows


def aggregate(rows):
    """(r,L) -> dict of T-sorted arrays, mean+SEM per observable."""
    groups = {}
    for row in rows:
        key = (round(row["r"], 10), row["L"], round(row["T"], 10))
        groups.setdefault(key, []).append(row)

    by_rL = {}
    for (r, L, T), items in groups.items():
        d = by_rL.setdefault((r, L), {})
        d.setdefault("T", []).append(T)
        for obs in ["avg_E", "avg_M", "specific_heat", "susceptibility", "actual_height"]:
            vals = np.array([it[obs] for it in items])
            mean = vals.mean()
            sem = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
            d.setdefault(obs + "_mean", []).append(mean)
            d.setdefault(obs + "_sem", []).append(sem)

    for key, d in by_rL.items():
        order = np.argsort(d["T"])
        for k in list(d.keys()):
            d[k] = np.array(d[k])[order]
    return by_rL


T_MIN_RELIABLE = 0.5


def quadratic_peak(T, y, sem, T_min=T_MIN_RELIABLE):
    """Sub-grid peak location/height via a quadratic fit around the max.
    Returns (T_peak, Y_peak, is_edge); is_edge=True means the maximum is
    NOT a genuine, statistically resolved interior peak (see exp5's README
    for the original grid-boundary version of this pitfall).

    Two guards, both found empirically in exp6:

    1. T_min excludes T<0.5 from the argmax search. At low T on small/cold
       quenched-disorder geometries, the per-replica susceptibility has
       enormous replica-to-replica variance (SEM approaching or exceeding
       the mean -- e.g. one geometry's percolating cluster happens to be
       unusually large/small; only 5 replicas sample this) -- real
       quenched-disorder sampling noise, not a bug, but it can produce a
       raw mean that spuriously beats a genuine, well-resolved interior
       peak at T~1-2. T_min=0.5 sits well below every confirmed genuine
       peak location (T*~1.1-1.5) so nothing real is cut out.
    2. Even after excluding T<0.5, the T=T_min boundary point itself can
       still be noisy enough to spuriously outrank a real interior bump
       (seen at r=0.125, L=128 and r=0.2, L=32) -- a candidate interior
       max only counts if its 1-sigma lower bound clears the boundary
       point's 1-sigma upper bound; otherwise it's statistically
       indistinguishable from the noisy edge and treated as edge too.

    Both checks operate on the raw grid values (not the quadratic
    sub-fit), which is only used afterward to refine the location/height
    of a candidate that already passed both guards."""
    mask = T >= T_min
    T_r, y_r, sem_r = T[mask], y[mask], sem[mask]
    i = np.argmax(y_r)
    at_boundary = (i == 0) or (i == len(T_r) - 1)
    significant = (y_r[i] - sem_r[i]) > (y_r[0] + sem_r[0])
    is_edge = at_boundary or not significant
    lo, hi = max(0, i - 2), min(len(T_r), i + 3)
    if hi - lo < 3:
        return T_r[i], y_r[i], is_edge
    coeffs = np.polyfit(T_r[lo:hi], y_r[lo:hi], 2)
    if coeffs[0] >= 0:
        return T_r[i], y_r[i], is_edge
    t_peak = -coeffs[1] / (2 * coeffs[0])
    y_peak = np.polyval(coeffs, t_peak)
    return t_peak, y_peak, is_edge


def bulk_observable_figure(by_rL, r, L_values, obs_key, ylabel, out_name, logy=False):
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(L_values)))
    plt.figure(figsize=(7, 5))
    for L, c in zip(L_values, colors):
        if (r, L) not in by_rL:
            continue
        d = by_rL[(r, L)]
        plt.errorbar(d["T"], d[obs_key + "_mean"], yerr=d[obs_key + "_sem"], fmt="o",
                     ms=3, color=c, label=f"L={L}", alpha=0.8)
    if logy:
        plt.yscale("log")
    plt.xlabel("Temperature T")
    plt.ylabel(ylabel)
    plt.title(f"r={r} (aspect ratio h/L): {ylabel} vs T")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def peak_scaling_figure(by_rL, r, L_values, obs_key, title_prefix, out_name):
    L_arr = np.array(L_values, dtype=float)
    T_star, Y_max, is_edge = [], [], []
    for L in L_values:
        d = by_rL[(r, L)]
        t_peak, y_peak, edge = quadratic_peak(d["T"], d[obs_key + "_mean"], d[obs_key + "_sem"])
        T_star.append(t_peak)
        Y_max.append(y_peak)
        is_edge.append(edge)
    T_star = np.array(T_star)
    Y_max = np.array(Y_max)
    edge_mask = np.array(is_edge)
    any_edge = edge_mask.any()

    # Fit using only genuinely-interior (non-edge) points when there are
    # enough of them (>=2) -- mixing an edge-contaminated small-L point
    # into the same regression as clean, high-SNR interior points biases
    # the exponent. This is exp6's fix for a second peak-detection pitfall
    # (see quadratic_peak's docstring): a peak can be genuinely interior
    # and well-resolved at some L while still edge-flagged at smaller L
    # where it hasn't separated from the low-T region yet.
    clean = ~edge_mask
    if clean.sum() >= 2:
        L_fit, T_fit, Y_fit = L_arr[clean], T_star[clean], Y_max[clean]
        fit_note = "" if clean.all() else f" (fit uses only the {clean.sum()} non-edge L values)"
    else:
        L_fit, T_fit, Y_fit = L_arr, T_star, Y_max
        fit_note = ""

    slope_loc, intercept_loc = np.polyfit(1.0 / L_fit, T_fit, 1)
    slope_pow, ln_amp = np.polyfit(np.log(L_fit), np.log(np.clip(Y_fit, 1e-12, None)), 1)

    warn = f" [CAUTION: peak at T-grid edge for some L{fit_note}]" if any_edge else ""

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(1.0 / L_arr[~edge_mask], T_star[~edge_mask], "o", color="tab:blue", label="interior peak")
    if edge_mask.any():
        axes[0].plot(1.0 / L_arr[edge_mask], T_star[edge_mask], "x", color="red", ms=10,
                     label="EDGE (not a real peak)")
    x_fit = np.linspace(0, 1.0 / L_arr.min() * 1.1, 50)
    axes[0].plot(x_fit, intercept_loc + slope_loc * x_fit, "r--", alpha=0.5,
                 label=f"linear fit: T_c(fit)={intercept_loc:.4f}")
    axes[0].set_xlabel("1/L")
    axes[0].set_ylabel(f"T* ({title_prefix} peak location)")
    axes[0].set_title(f"r={r}: {title_prefix} peak location vs 1/L{warn}", fontsize=8)
    axes[0].legend(fontsize=7)

    axes[1].loglog(L_arr[~edge_mask], Y_max[~edge_mask], "o", color="tab:blue", label=f"interior {title_prefix}_max(L)")
    if edge_mask.any():
        axes[1].loglog(L_arr[edge_mask], Y_max[edge_mask], "x", color="red", ms=10,
                       label="EDGE (not a real peak)")
    L_fine = np.linspace(L_arr.min(), L_arr.max(), 50)
    axes[1].loglog(L_fine, np.exp(ln_amp) * L_fine ** slope_pow, "r--", alpha=0.5,
                   label=f"power-law fit: L^{slope_pow:.3f}")
    axes[1].set_xlabel("L")
    axes[1].set_ylabel(f"{title_prefix}_max (peak height, log-log)")
    axes[1].set_title(f"r={r}: {title_prefix} peak height vs L{warn}", fontsize=8)
    axes[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()

    all_edge = edge_mask.all()
    return T_star, Y_max, slope_loc, intercept_loc, slope_pow, any_edge, all_edge


def l256_saturation_check(by_rL):
    """For r=0.5,1,2: compare the susceptibility peak-height growth exponent
    fit with L=16-128 (exp5 only) vs L=16-256 (with the new point). If the
    exponent barely moves, growth is persisting past L=128; if it visibly
    drops, the crossover length is being approached."""
    fig, axes = plt.subplots(1, len(R_L256), figsize=(5 * len(R_L256), 4.5), sharey=True)
    summary = []
    for ax, r in zip(axes, R_L256):
        L_old = [16, 32, 64, 128]
        L_new = [16, 32, 64, 128, 256]

        def peak_series(L_values):
            L_arr, T_star, Y_max, edges = [], [], [], []
            for L in L_values:
                d = by_rL[(r, L)]
                t_peak, y_peak, edge = quadratic_peak(d["T"], d["susceptibility_mean"], d["susceptibility_sem"])
                L_arr.append(L)
                T_star.append(t_peak)
                Y_max.append(y_peak)
                edges.append(edge)
            return np.array(L_arr, dtype=float), np.array(T_star), np.array(Y_max), np.array(edges)

        # same edge-exclusion rule as peak_scaling_figure/fit_collapse_exponents
        L_old_arr, T_old, Y_old, edge_old = peak_series(L_old)
        L_new_arr, T_new, Y_new, edge_new = peak_series(L_new)
        clean_old = ~edge_old if (~edge_old).sum() >= 2 else np.ones_like(edge_old, dtype=bool)
        clean_new = ~edge_new if (~edge_new).sum() >= 2 else np.ones_like(edge_new, dtype=bool)
        slope_old, amp_old = np.polyfit(np.log(L_old_arr[clean_old]), np.log(Y_old[clean_old]), 1)
        slope_new, amp_new = np.polyfit(np.log(L_new_arr[clean_new]), np.log(Y_new[clean_new]), 1)

        ax.loglog(L_old_arr[clean_old], Y_old[clean_old], "o", color="tab:blue", ms=8, label="L=16-128 (exp5)")
        if (~clean_old).any():
            ax.loglog(L_old_arr[~clean_old], Y_old[~clean_old], "x", color="tab:blue", ms=10,
                       label="excluded (edge)")
        ax.loglog([256], [Y_new[-1]], "*", color="tab:red", ms=14, label="L=256 (exp6, new)")
        L_fine = np.linspace(L_old_arr[clean_old].min(), 128, 30)
        ax.loglog(L_fine, np.exp(amp_old) * L_fine ** slope_old, "b--", alpha=0.6,
                   label=f"fit L<=128: L^{slope_old:.3f}")
        L_fine2 = np.linspace(L_new_arr[clean_new].min(), 256, 30)
        ax.loglog(L_fine2, np.exp(amp_new) * L_fine2 ** slope_new, "r--", alpha=0.6,
                   label=f"fit L<=256: L^{slope_new:.3f}")
        ax.set_xlabel("L")
        ax.set_title(f"r={r}", fontsize=9)
        ax.legend(fontsize=7)
        summary.append((r, slope_old, slope_new))
    axes[0].set_ylabel("chi_max (peak height, log-log)")
    fig.suptitle("Experiment 6 part B: does susceptibility peak growth persist past L=128?\n"
                 "(exponent from L<=128 vs L<=256 fits -- unchanged = still growing, "
                 "dropping = approaching saturation)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "l256_saturation_check.png"), dpi=150)
    plt.close()
    return summary


def load_r0125_extended():
    """r=0.125's high-replica follow-up (30 replicas vs. the main run's 5),
    L=128, 256, 512 -- see README "A correction". Kept as a SEPARATE dataset
    from the main by_rL (different T grid, different replica count) rather
    than merged in, same convention as l256_saturation_check's L=256 point
    for r=0.5,1,2: an independent check, not silently folded into the
    headline L=16..128 fit."""
    rows = []
    for fname in R0125_EXT_FILES:
        path = os.path.join(DATA_DIR, fname)
        if os.path.exists(path):
            rows += load_csv(path)
    if not rows:
        return None
    return aggregate(rows)


def r0125_extended_check(by_rL_ext):
    """Does r=0.125's fast-growing interior peak (found via the high-replica
    check after the main analysis missed it at 5 replicas) hold up as L is
    pushed further? Same peak-scaling logic as peak_scaling_figure, applied
    to this separate high-replica dataset."""
    L_values = sorted({L for (r, L) in by_rL_ext.keys() if r == 0.125})
    if len(L_values) < 2:
        print(f"  r=0.125 extended check: only {len(L_values)} L value(s) available, skipping")
        return None

    bulk_observable_figure(by_rL_ext, 0.125, L_values, "susceptibility",
                            "Susceptibility (30 replicas)",
                            "r0125_replica_check_susceptibility_vs_T.png", logy=True)

    (T_star, chi_max, slope_loc, Tc_fit, slope_pow,
     any_edge, all_edge) = peak_scaling_figure(
        by_rL_ext, 0.125, L_values, "susceptibility", "chi",
        "r0125_replica_check_peak_scaling.png")

    print(f"\n=== r=0.125 extended check (L={L_values}, 30 replicas each) ===")
    print(f"  susceptibility: chi_max ~ L^{slope_pow:.4f}, T_c(fit)={Tc_fit:.4f}"
          f"{'  [ALL L EDGE]' if all_edge else '  [some L edge]' if any_edge else ''}")
    for L, t, y in zip(L_values, T_star, chi_max):
        print(f"    L={L:4d}: peak T*={t:.3f}, chi_max={y:.2f}")

    # Does the L=128->256 growth rate (~1.79 measured before L=512 existed)
    # hold once L=512 is added, or bend over? Same before/after comparison
    # style as l256_saturation_check, applied to this dataset.
    if 512 in L_values and len(L_values) >= 3:
        L_arr_all = np.array(L_values, dtype=float)
        chi_arr = np.array(chi_max)
        L_before = L_arr_all[L_arr_all <= 256]
        chi_before = chi_arr[L_arr_all <= 256]
        slope_before, amp_before = np.polyfit(np.log(L_before), np.log(chi_before), 1)
        slope_after, amp_after = np.polyfit(np.log(L_arr_all), np.log(chi_arr), 1)

        fig, ax = plt.subplots(figsize=(6.5, 5))
        ax.loglog(L_before, chi_before, "o", color="tab:blue", ms=9, label="L=128,256")
        ax.loglog([512], [chi_arr[-1]], "*", color="tab:red", ms=16, label="L=512 (new)")
        L_fine = np.linspace(L_before.min(), 256, 30)
        ax.loglog(L_fine, np.exp(amp_before) * L_fine ** slope_before, "b--", alpha=0.6,
                   label=f"fit L<=256: L^{slope_before:.3f}")
        L_fine2 = np.linspace(L_before.min(), 512, 30)
        ax.loglog(L_fine2, np.exp(amp_after) * L_fine2 ** slope_after, "r--", alpha=0.6,
                   label=f"fit L<=512: L^{slope_after:.3f}")
        ax.set_xlabel("L")
        ax.set_ylabel("chi_max (peak height, log-log)")
        ax.set_title("r=0.125: does the L=128->256 growth rate hold at L=512?", fontsize=10)
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "r0125_L512_growth_check.png"), dpi=150)
        plt.close()

        print(f"  growth check: chi_max~L^{slope_before:.4f} (L<=256) vs "
              f"L^{slope_after:.4f} (L<=512), delta={slope_after - slope_before:+.4f}")

    return dict(L_values=L_values, slope_pow=slope_pow, Tc_fit=Tc_fit, all_edge=all_edge)


def data_collapse_figure(by_rL, r, L_values, T_c, inv_nu, gamma_over_nu, beta_over_nu, out_name):
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(L_values)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    # The smallest L compresses the least in rescaled units, so its T-range
    # sets a natural "shared" window every larger L already covers and then
    # some -- zooming to it (with padding) keeps the near-T_c collapse
    # visible instead of it being squashed flat by the largest L's much
    # wider rescaled tails.
    # T<T_MIN_RELIABLE is excluded here too, same reasoning as quadratic_peak:
    # it's dominated by low-T quenched-disorder replica-variance noise, not
    # informative signal, and otherwise dominates the plot's y-scale.
    L_min = min(L_values)
    d_min = by_rL[(r, L_min)]
    mask_min = d_min["T"] >= T_MIN_RELIABLE
    x_min_arr = (d_min["T"][mask_min] - T_c) * (L_min ** inv_nu)
    xlim = (1.3 * x_min_arr.min(), 1.3 * x_min_arr.max())
    for L, c in zip(L_values, colors):
        d = by_rL[(r, L)]
        mask = d["T"] >= T_MIN_RELIABLE
        x = (d["T"][mask] - T_c) * (L ** inv_nu)
        y_chi = d["susceptibility_mean"][mask] * (L ** (-gamma_over_nu))
        y_M = d["avg_M_mean"][mask] * (L ** beta_over_nu)
        axes[0].plot(x, y_chi, "o-", ms=3, lw=0.8, color=c, label=f"L={L}")
        axes[1].plot(x, y_M, "o-", ms=3, lw=0.8, color=c, label=f"L={L}")
    axes[0].set_xlim(xlim)
    axes[1].set_xlim(xlim)
    axes[0].set_xlabel(r"$(T-T_c)\,L^{1/\nu}$")
    axes[0].set_ylabel(r"$\chi\,L^{-\gamma/\nu}$")
    axes[0].set_title("susceptibility collapse", fontsize=9)
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel(r"$(T-T_c)\,L^{1/\nu}$")
    axes[1].set_ylabel(r"$M\,L^{\beta/\nu}$")
    axes[1].set_title("magnetization collapse", fontsize=9)
    axes[1].legend(fontsize=7)
    fig.suptitle(f"r={r}: fitted data collapse "
                 f"(T_c={T_c:.4f}, 1/nu={inv_nu:.3f}, gamma/nu={gamma_over_nu:.3f}, "
                 f"beta/nu={beta_over_nu:.3f})", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def fit_collapse_exponents(by_rL, r, L_values, T_c):
    """Fit 1/nu, gamma/nu, beta/nu for a given r from its own T*/chi_max/M(T_c)
    data (no exact theory available for this disordered medium -- all three
    exponents come from this dataset, not assumed). Excludes any L whose
    susceptibility peak is edge-flagged (see quadratic_peak) from all three
    fits -- same reasoning as peak_scaling_figure's clean-points-only fit."""
    L_arr = np.array(L_values, dtype=float)

    T_star, chi_max, edge = [], [], []
    for L in L_values:
        d = by_rL[(r, L)]
        t_peak, y_peak, e = quadratic_peak(d["T"], d["susceptibility_mean"], d["susceptibility_sem"])
        T_star.append(t_peak)
        chi_max.append(y_peak)
        edge.append(e)
    T_star = np.array(T_star)
    chi_max = np.array(chi_max)
    clean = ~np.array(edge)
    if clean.sum() >= 2:
        L_arr, T_star, chi_max = L_arr[clean], T_star[clean], chi_max[clean]

    dist = np.abs(T_star - T_c)
    dist = np.clip(dist, 1e-6, None)
    inv_nu, _ = np.polyfit(np.log(L_arr), np.log(dist), 1)
    inv_nu = -inv_nu

    gamma_over_nu, _ = np.polyfit(np.log(L_arr), np.log(np.clip(chi_max, 1e-12, None)), 1)

    M_at_Tc = []
    for L in L_arr:
        d = by_rL[(r, int(L))]
        M_at_Tc.append(np.interp(T_c, d["T"], d["avg_M_mean"]))
    M_at_Tc = np.array(M_at_Tc)
    beta_over_nu_slope, _ = np.polyfit(np.log(L_arr), np.log(np.clip(M_at_Tc, 1e-12, None)), 1)
    beta_over_nu = -beta_over_nu_slope

    return inv_nu, gamma_over_nu, beta_over_nu, [int(L) for L in L_arr]


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    rows = load_all_raw()
    by_rL = aggregate(rows)

    # r=0.125's high-replica follow-up, run first so its corrected growth
    # exponent can be overlaid on the headline crossover summary below --
    # see README "A correction": the main L=16..128/5-replica analysis
    # below still (correctly, for that data) finds no resolvable peak at
    # r=0.125, but a separate 30-replica check at L=128,256,512 found a
    # real, fast-growing one that the main run's statistics couldn't
    # resolve.
    by_rL_r0125_ext = load_r0125_extended()
    r0125_ext_result = r0125_extended_check(by_rL_r0125_ext) if by_rL_r0125_ext else None

    growth_exp_C, growth_exp_chi = [], []
    Tc_fit_chi_list = []
    any_edge_chi_list = []
    all_edge_chi_list = []

    print("=== Per-r bulk observables + peak scaling (L=16..128, consistent range) ===")
    for r in R_ALL:
        L_here = [L for L in L_HEADLINE if (r, L) in by_rL]

        bulk_observable_figure(by_rL, r, L_here, "specific_heat", "Specific heat",
                                f"specific_heat_vs_T_r{r}.png")
        bulk_observable_figure(by_rL, r, L_here, "susceptibility", "Susceptibility",
                                f"susceptibility_vs_T_r{r}.png", logy=True)
        bulk_observable_figure(by_rL, r, L_here, "avg_M", "Magnetization <|M|>",
                                f"magnetization_vs_T_r{r}.png")

        _, _, _, _, slope_pow_C, any_edge_C, all_edge_C = peak_scaling_figure(
            by_rL, r, L_here, "specific_heat", "C", f"specific_heat_peak_scaling_r{r}.png")
        (T_star_chi, chi_max, slope_loc_chi, Tc_fit_chi, slope_pow_chi,
         any_edge_chi, all_edge_chi) = peak_scaling_figure(
            by_rL, r, L_here, "susceptibility", "chi", f"susceptibility_peak_scaling_r{r}.png")

        growth_exp_C.append(slope_pow_C)
        growth_exp_chi.append(slope_pow_chi)
        Tc_fit_chi_list.append(Tc_fit_chi)
        any_edge_chi_list.append(any_edge_chi)
        all_edge_chi_list.append(all_edge_chi)

        edge_tag = ("  [ALL L EDGE -- no interior peak found anywhere, not a real transition]"
                    if all_edge_chi else
                    "  [some L edge -- fit uses only the non-edge L values]" if any_edge_chi else "")
        print(f"\n--- r={r} ---")
        print(f"  specific heat: C_max ~ L^{slope_pow_C:.4f}"
              f"{'  [ALL L EDGE]' if all_edge_C else '  [some L edge]' if any_edge_C else ''}")
        print(f"  susceptibility: chi_max ~ L^{slope_pow_chi:.4f}, T_c(fit)={Tc_fit_chi:.4f}{edge_tag}")

    # ---------------- headline crossover summary (finer r grid) ----------------
    # A point counts as "no genuine transition" only if EVERY L's susceptibility
    # peak is edge-flagged (all_edge) -- exp6 found that a peak can be
    # genuinely interior and well-resolved at larger L while still edge-
    # flagged at the smallest L (r=0.2,0.25,0.3 here), so "any edge" alone
    # is not the right gate (see quadratic_peak / peak_scaling_figure docs).
    r_arr = np.array(R_ALL, dtype=float)
    growth_exp_C = np.array(growth_exp_C)
    growth_exp_chi = np.array(growth_exp_chi)
    all_edge_chi_arr = np.array(all_edge_chi_list)

    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    ax.plot(r_arr, growth_exp_C, "o-", color="tab:blue", label="specific heat: C_max ~ L^(this)")
    ax.plot(r_arr[~all_edge_chi_arr], growth_exp_chi[~all_edge_chi_arr], "s-", color="tab:orange",
            label="susceptibility: chi_max ~ L^(this), L=16..128")
    if all_edge_chi_arr.any():
        ax.plot(r_arr[all_edge_chi_arr], growth_exp_chi[all_edge_chi_arr], "x", color="tab:orange", ms=12,
                markeredgewidth=2, label="susceptibility (no interior peak found, L=16..128, 5 replicas)")
    # Corrected r=0.125 point from the separate high-replica check (see
    # README "A correction") -- NOT part of the L=16..128 fit above (that
    # verdict, "no peak", is still accurate for THAT L range/replica count),
    # but overlaid here so the figure doesn't visually misrepresent r=0.125
    # as categorically different from r=0.2+ once better statistics show it
    # isn't.
    if r0125_ext_result is not None and not r0125_ext_result["all_edge"]:
        ax.plot([0.125], [r0125_ext_result["slope_pow"]], "*", color="tab:red", ms=20,
                markeredgecolor="k", markeredgewidth=0.5, zorder=5,
                label=f"susceptibility, r=0.125 CORRECTED "
                      f"(L={r0125_ext_result['L_values']}, 30 replicas)")
        ax.annotate("", xy=(0.125, r0125_ext_result["slope_pow"]), xytext=(0.125, growth_exp_chi[0]),
                    arrowprops=dict(arrowstyle="->", color="tab:red", alpha=0.5, lw=1.2))
    ax.axhline(0.0, color="gray", ls="--", lw=1, label="flat (no transition, strip-like)")
    ax.set_xlabel("aspect ratio r = height / L")
    ax.set_ylabel("peak-height growth exponent (log-log slope vs L)")
    ax.set_title("Experiment 6: narrowed crossover -- peak-growth exponent vs r\n"
                 "(red star = corrected r=0.125 result; see README \"A correction\" --\n"
                 "no evidence of a genuine boundary r_c in the range tested)")
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "crossover_summary_refined.png"), dpi=150)
    plt.close()

    print("\n=== Refined crossover summary (peak-height growth exponent vs r) ===")
    for r, gC, gchi, all_edge in zip(R_ALL, growth_exp_C, growth_exp_chi, all_edge_chi_list):
        tag = " [NO INTERIOR PEAK AT ANY L]" if all_edge else ""
        print(f"  r={r:6.3f}  C_max~L^{gC:+.4f}  chi_max~L^{gchi:+.4f}{tag}")

    # ---------------- L=256 saturation check ----------------
    print("\n=== L=256 saturation check (r=0.5,1,2) ===")
    summary = l256_saturation_check(by_rL)
    for r, slope_old, slope_new in summary:
        print(f"  r={r}: chi_max~L^{slope_old:.4f} (L<=128) vs L^{slope_new:.4f} (L<=256), "
              f"delta={slope_new - slope_old:+.4f}")

    # ---------------- data collapse ----------------
    # Exponents are always fit from the L=16..128 range (consistent T-grid
    # resolution across L, same grid exp5 used) even for r=0.5,1,2 where
    # L=256 is available -- the L=256 extension used a narrower/finer T grid
    # (20 pts in [0.4,3.0] vs the original 30 pts in [0.2,10.0]), and mixing
    # grid resolutions inside quadratic_peak()'s +/-2-point window biases the
    # location/height fit. Instead L=256 is plotted on TOP of the collapse
    # curve as an out-of-sample check: if it falls on the same collapsed
    # curve using exponents it had no part in fitting, that's a strictly
    # stronger test than including it in the fit.
    print("\n=== Data collapse (fitted exponents, r's with a genuine interior chi peak) ===")
    for r, all_edge, Tc_fit in zip(R_ALL, all_edge_chi_list, Tc_fit_chi_list):
        if all_edge:
            print(f"  r={r}: skipped (no interior susceptibility peak at any L)")
            continue
        L_candidates = [L for L in L_HEADLINE if (r, L) in by_rL]
        inv_nu, gamma_over_nu, beta_over_nu, L_used = fit_collapse_exponents(
            by_rL, r, L_candidates, Tc_fit)
        L_plot = [16, 32, 64, 128, 256] if r in R_L256 else L_HEADLINE
        L_plot = [L for L in L_plot if (r, L) in by_rL]
        data_collapse_figure(by_rL, r, L_plot, Tc_fit, inv_nu, gamma_over_nu, beta_over_nu,
                              f"data_collapse_r{r}.png")
        excl_note = "" if L_used == L_candidates else f" (excluded L={sorted(set(L_candidates)-set(L_used))} as edge)"
        print(f"  r={r}: T_c={Tc_fit:.4f}  1/nu={inv_nu:.4f}  gamma/nu={gamma_over_nu:.4f}  "
              f"beta/nu={beta_over_nu:.4f}  (exponents fit on L={L_used}{excl_note}, plotted L={L_plot})")

    print("\nAll figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
