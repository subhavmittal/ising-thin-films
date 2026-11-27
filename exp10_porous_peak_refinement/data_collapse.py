"""
Finite-size data collapse for the porous ballistic-deposition film, using
this experiment's own FITTED exponents (no exact theory exists for this
disordered geometry, unlike exp1/exp2/exp9's exactly-solvable controls --
see the project's experiment methodology). Mirrors exp2's collapse method
(same functional form, `M*L^(beta/nu)` and `chi*L^(-gamma/nu)` vs.
`(T-T_c)*L^(1/nu)`) but every exponent here is measured, not looked up.

Exponents used, per r:
  - T_c(fit): from analyze_and_plot.tc_extrapolation_figure's linear-in-1/L
    fit on the fine-grid peak locations (already computed/reported there).
  - 1/nu = 1 (ASSUMED, not fit): this is the same assumption already
    baked into the T_c(fit) extrapolation itself (T*(L)=T_c+a/L implicitly
    assumes 1/nu=1) -- kept consistent rather than introducing a
    second, independently-fit nu with only 3-4 L points to constrain it.
    exp9's dense control found this system's clean analog lands very
    close to the exact 2D value nu=1, which is the motivating precedent
    for the assumption here.
  - gamma/nu(fit): global log-log slope of chi_max(L) across all
    available L per r (4 points for r=0.125 incl. L=1024, 3 points
    otherwise) -- NOT the local/successive-doubling exponent (which is
    noisier and was the subject of the before/after analysis), since a
    collapse needs one single working exponent.
  - beta/nu(fit): global log-log slope of M(T_c(fit), L) vs L, where
    M(T_c(fit), L) is linearly interpolated from the fine T grid (same
    method as exp2's "magnetization scaling at T_c" step) -- requires
    T_c(fit) to fall inside each L's fine-grid T window, checked before
    interpolating.

A clean collapse (all L falling on one curve) is a STRONGER cross-check
than the individual peak-scaling fits, since one single exponent set must
work simultaneously across every L and every T near the peak, not just at
the peak location itself.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import analyze_and_plot as ap

FIG_DIR = ap.FIG_DIR
DATA_DIR = ap.DATA_DIR
R_VALUES = ap.R_VALUES
INV_NU = 1.0  # assumed, see module docstring


def load_all_fine():
    rows = ap.load_csv(os.path.join(DATA_DIR, "raw_results_study10.csv"))
    l1024_path = os.path.join(DATA_DIR, "raw_results_r0125_L1024.csv")
    if os.path.exists(l1024_path):
        rows += ap.load_csv(l1024_path)
    return ap.aggregate(rows)


def L_here_for(r):
    pool = ap.L_VALUES_R0125 if r == 0.125 else ap.L_VALUES
    return pool


def gamma_over_nu_fit(by_rL_fine, r, L_values):
    L_here = [L for L in L_values if (r, L) in by_rL_fine]
    _, chi_max, _ = ap.peak_table(by_rL_fine, r, L_here)
    L_arr = np.array(L_here, dtype=float)
    slope, ln_amp = np.polyfit(np.log(L_arr), np.log(chi_max), 1)
    return slope, L_here


def beta_over_nu_fit(by_rL_fine, r, L_values, tc):
    L_here = [L for L in L_values if (r, L) in by_rL_fine]
    m_at_tc = []
    for L in L_here:
        d = by_rL_fine[(r, L)]
        if not (d["T"].min() <= tc <= d["T"].max()):
            raise ValueError(f"T_c(fit)={tc:.4f} outside fine-grid range for r={r}, L={L} "
                              f"({d['T'].min():.4f}-{d['T'].max():.4f})")
        m_at_tc.append(np.interp(tc, d["T"], d["avg_M_mean"]))
    m_at_tc = np.array(m_at_tc)
    L_arr = np.array(L_here, dtype=float)
    slope, ln_amp = np.polyfit(np.log(L_arr), np.log(m_at_tc), 1)  # slope = -beta/nu
    return slope, m_at_tc, L_here


def scaling_plots(by_rL_fine, r, L_here, tc, gamma_nu, beta_nu, m_at_tc, chi_max):
    L_arr = np.array(L_here, dtype=float)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(L_here)))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    L_fine = np.linspace(L_arr.min(), L_arr.max(), 50)
    axes[0].loglog(L_arr, m_at_tc, "o", color="tab:blue")
    axes[0].loglog(L_fine, m_at_tc[0] * (L_fine / L_arr[0]) ** (-beta_nu), "r--",
                   label=f"fit: L^-{beta_nu:.3f}")
    axes[0].set_xlabel("L")
    axes[0].set_ylabel("<|M|>(T_c(fit), L)")
    axes[0].set_title(f"r={r}: magnetization at T_c(fit) ~ L^(-beta/nu)", fontsize=9)
    axes[0].legend(fontsize=8)

    axes[1].loglog(L_arr, chi_max, "o", color="tab:blue")
    axes[1].loglog(L_fine, chi_max[0] * (L_fine / L_arr[0]) ** gamma_nu, "r--",
                   label=f"fit: L^{gamma_nu:.3f}")
    axes[1].set_xlabel("L")
    axes[1].set_ylabel("chi_max")
    axes[1].set_title(f"r={r}: susceptibility peak ~ L^(gamma/nu)", fontsize=9)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"exponent_fits_r{r}.png"), dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for L, c in zip(L_here, colors):
        d = by_rL_fine[(r, L)]
        x = (d["T"] - tc) * L ** INV_NU
        y_m = d["avg_M_mean"] * L ** beta_nu  # M ~ L^(-beta/nu) at T_c, so M*L^(+beta/nu) collapses
        y_chi = d["susceptibility_mean"] * L ** (-gamma_nu)
        axes[0].plot(x, y_m, "o-", ms=3, lw=0.7, color=c, label=f"L={L}", alpha=0.8)
        axes[1].plot(x, y_chi, "o-", ms=3, lw=0.7, color=c, label=f"L={L}", alpha=0.8)
    axes[0].set_xlabel(r"$(T-T_c)\,L^{1/\nu}$  ($1/\nu=1$, assumed)")
    axes[0].set_ylabel(r"$\langle|M|\rangle \cdot L^{\beta/\nu}$" + f"  (beta/nu={beta_nu:.3f}, fit)")
    axes[0].set_title(f"r={r}: magnetization collapse", fontsize=9)
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel(r"$(T-T_c)\,L^{1/\nu}$  ($1/\nu=1$, assumed)")
    axes[1].set_ylabel(r"$\chi \cdot L^{-\gamma/\nu}$" + f"  (gamma/nu={gamma_nu:.3f}, fit)")
    axes[1].set_title(f"r={r}: susceptibility collapse", fontsize=9)
    axes[1].legend(fontsize=7)
    fig.suptitle(f"r={r}: data collapse using T_c(fit)={tc:.4f}, fitted exponents "
                 f"(1/nu=1 assumed) -- {len(L_here)} L values: {L_here}")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"data_collapse_r{r}.png"), dpi=150)
    plt.close()


def main():
    by_rL_fine = load_all_fine()

    def fine_L_here(r):
        return [L for L in L_here_for(r) if (r, L) in by_rL_fine]

    tc_fit = ap.tc_extrapolation_figure(by_rL_fine, fine_L_here, "Tc_extrapolation.png")

    print("=== Data collapse: fitted exponents per r ===")
    for r in R_VALUES:
        L_here = fine_L_here(r)
        gamma_nu, _ = gamma_over_nu_fit(by_rL_fine, r, L_here)
        beta_nu, m_at_tc, _ = beta_over_nu_fit(by_rL_fine, r, L_here, tc_fit[r])
        _, chi_max, _ = ap.peak_table(by_rL_fine, r, L_here)

        scaling_plots(by_rL_fine, r, L_here, tc_fit[r], gamma_nu, -beta_nu, m_at_tc, chi_max)

        print(f"\n--- r={r} (L values: {L_here}) ---")
        print(f"  T_c(fit)={tc_fit[r]:.4f}  1/nu=1 (assumed)  "
              f"gamma/nu(fit)={gamma_nu:.4f}  beta/nu(fit)={-beta_nu:.4f}")
        print(f"  (dense-strip reference: gamma/nu=1.750, beta/nu=0.125)")

    print("\nAll figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
