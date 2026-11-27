"""
Analysis & plotting for the 1D Ising finite-size scaling experiment.

Deliberately separate from the simulation script: this reads the saved raw
data (data/raw_results.csv, data/metadata.json) and produces all figures, so
plots can be regenerated / re-analyzed without rerunning any Monte Carlo.

Produces, in figures/:
  1. energy_vs_T.png        - E(T) for every L, overlaid with the exact
                               infinite-chain solution.
  2. specific_heat_vs_T.png - C(T) for every L, overlaid with the exact curve.
                               Key check: peaks should NOT sharpen/diverge as
                               L grows -- they should converge toward the
                               bounded exact bulk curve.
  3. susceptibility_vs_T.png- chi(T) for every L, overlaid with the exact
                               curve (valid away from the lowest T -- see
                               note below and in the README).
  4. magnetization_vs_T.png - <|M|>/site for every L (order parameter; should
                               shrink toward 0 as L grows, at any fixed T>0).
  5. peak_scaling.png       - two panels: T*(L) (pseudo-critical peak
                               location of C) vs L, with the theoretical
                               T* ~ 2J/(K ln(2L)) trend overlaid; and
                               C_max(L) vs L, saturating to the exact bulk
                               peak height (NOT diverging -- the actual
                               signature of "no phase transition").
  6. data_collapse.png      - specific heat C(T,L) plotted against the
                               scaling variable x = L / xi(T), where xi(T) is
                               the *exact* correlation length of the 1D Ising
                               chain. If curves from different L collapse
                               onto one curve, that's strong quantitative
                               evidence the finite-size behavior is governed
                               entirely by L vs. the (exactly known) bulk
                               correlation length -- exactly what "no
                               finite-T transition, only a T=0 one" predicts.

Note on susceptibility at low T: the susceptibility here is built from
<|M|> (not <M>), matching the convention used throughout this project (needed
because <M>=0 exactly by symmetry at zero field). At very low T, for finite L,
single-spin-flip Metropolis dynamics get trapped in one of the two symmetric
ground states for the entire measurement window (the correlation length
exceeds the system size by orders of magnitude there), which makes this
|M|-based estimator saturate back down toward zero rather than continuing to
track the exact infinite-chain divergence. This is a real, expected finite-L
finite-time effect (not a bug) and is discussed in the README.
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


def load_metadata():
    with open(os.path.join(DATA_DIR, "metadata.json")) as f:
        return json.load(f)


def load_raw():
    path = os.path.join(DATA_DIR, "raw_results.csv")
    rows = []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append({
                "L": int(row["L"]),
                "T": float(row["T"]),
                "avg_E": float(row["avg_E"]),
                "avg_M": float(row["avg_M"]),
                "specific_heat": float(row["specific_heat"]),
                "susceptibility": float(row["susceptibility"]),
            })
    return rows


def aggregate(rows):
    """Group by (L, round(T,10)); return dict[L] -> sorted arrays of
    T, mean/sem for each observable."""
    groups = {}
    for row in rows:
        key = (row["L"], round(row["T"], 10))
        groups.setdefault(key, []).append(row)

    by_L = {}
    for (L, T), items in groups.items():
        by_L.setdefault(L, {}).setdefault("T", []).append(T)
        for obs in ["avg_E", "avg_M", "specific_heat", "susceptibility"]:
            vals = np.array([it[obs] for it in items])
            mean = vals.mean()
            sem = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
            by_L.setdefault(L, {}).setdefault(obs + "_mean", []).append(mean)
            by_L.setdefault(L, {}).setdefault(obs + "_sem", []).append(sem)

    # sort every field by T
    for L, d in by_L.items():
        order = np.argsort(d["T"])
        for k in list(d.keys()):
            d[k] = np.array(d[k])[order]
    return by_L


# ---------------- exact 1D Ising chain (transfer matrix, infinite chain) ----------------
def exact_energy(T, J=1.0, K=1.0):
    return -J * np.tanh(J / (K * T))


def exact_specific_heat(T, J=1.0, K=1.0):
    x = J / (K * T)
    return x ** 2 / np.cosh(x) ** 2


def exact_susceptibility(T, J=1.0, K=1.0):
    x = J / (K * T)
    t = np.tanh(x)
    return (1.0 / (K * T)) * (1.0 + t) / (1.0 - t)


def exact_correlation_length(T, J=1.0, K=1.0):
    x = J / (K * T)
    return -1.0 / np.log(np.tanh(x))


def quadratic_peak(T, y):
    """Sub-grid peak location/height via a quadratic fit around the max."""
    i = np.argmax(y)
    lo, hi = max(0, i - 2), min(len(T), i + 3)
    if hi - lo < 3:
        return T[i], y[i]
    coeffs = np.polyfit(T[lo:hi], y[lo:hi], 2)
    if coeffs[0] >= 0:  # not concave down -> fall back to grid max
        return T[i], y[i]
    t_peak = -coeffs[1] / (2 * coeffs[0])
    y_peak = np.polyval(coeffs, t_peak)
    return t_peak, y_peak


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    meta = load_metadata()
    J, K = meta["J"], meta["K"]
    rows = load_raw()
    by_L = aggregate(rows)
    L_values = sorted(by_L.keys())
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(L_values)))

    T_ref = np.geomspace(0.1, max(meta["T_VALUES"]), 400)

    # ---------------- 1. Energy ----------------
    plt.figure(figsize=(7, 5))
    for L, c in zip(L_values, colors):
        d = by_L[L]
        plt.errorbar(d["T"], d["avg_E_mean"], yerr=d["avg_E_sem"], fmt="o",
                     ms=3, color=c, label=f"L={L}", alpha=0.8)
    plt.plot(T_ref, exact_energy(T_ref, J, K), "k--", lw=1.5, label="exact (L=inf)")
    plt.xlabel("Temperature T")
    plt.ylabel("Energy per site")
    plt.title("1D Ising chain: energy vs T")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "energy_vs_T.png"), dpi=150)
    plt.close()

    # ---------------- 2. Specific heat ----------------
    plt.figure(figsize=(7, 5))
    for L, c in zip(L_values, colors):
        d = by_L[L]
        plt.errorbar(d["T"], d["specific_heat_mean"], yerr=d["specific_heat_sem"],
                     fmt="o", ms=3, color=c, label=f"L={L}", alpha=0.8)
    plt.plot(T_ref, exact_specific_heat(T_ref, J, K), "k--", lw=1.5, label="exact (L=inf)")
    plt.xlabel("Temperature T")
    plt.ylabel("Specific heat per site")
    plt.title("1D Ising chain: specific heat vs T\n(no sharpening with L = no phase transition)")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "specific_heat_vs_T.png"), dpi=150)
    plt.close()

    # ---------------- 3. Susceptibility ----------------
    plt.figure(figsize=(7, 5))
    for L, c in zip(L_values, colors):
        d = by_L[L]
        plt.errorbar(d["T"], d["susceptibility_mean"], yerr=d["susceptibility_sem"],
                     fmt="o", ms=3, color=c, label=f"L={L}", alpha=0.8)
    T_ref_hi = T_ref[T_ref > 0.3]
    plt.plot(T_ref_hi, exact_susceptibility(T_ref_hi, J, K), "k--", lw=1.5,
             label="exact (L=inf, valid T not too small)")
    plt.yscale("log")
    plt.ylim(bottom=1e-2)
    plt.xlabel("Temperature T")
    plt.ylabel("Susceptibility per site (log scale)")
    plt.title("1D Ising chain: susceptibility vs T\n(low-T downturn = finite-L ground-state trapping, see README)")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "susceptibility_vs_T.png"), dpi=150)
    plt.close()

    # ---------------- 4. Magnetization ----------------
    plt.figure(figsize=(7, 5))
    for L, c in zip(L_values, colors):
        d = by_L[L]
        plt.errorbar(d["T"], d["avg_M_mean"], yerr=d["avg_M_sem"], fmt="o",
                     ms=3, color=c, label=f"L={L}", alpha=0.8)
    plt.xlabel("Temperature T")
    plt.ylabel("<|M|> per site")
    plt.title("1D Ising chain: magnetization vs T\n(order parameter shrinks toward 0 as L grows, any T>0)")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "magnetization_vs_T.png"), dpi=150)
    plt.close()

    # ---------------- 5a. Specific-heat peak scaling ----------------
    # The exact infinite-chain c(T) has its OWN finite-T maximum (a smooth
    # "Schottky-like" hump, not a singularity): solving d(c)/dT=0 analytically
    # gives x*tanh(x*)=1 with x*=J/(K T0), i.e. T0 is a fixed number, not a
    # function of L. So the correct check for specific heat is: does T*(L) and
    # C_max(L) CONVERGE to that fixed bulk value as L grows, rather than run
    # off to T=0. (Contrast with susceptibility below, whose bulk divergence
    # really is at T=0, so its peak SHOULD drift with L.)
    T_star, C_max = [], []
    for L in L_values:
        d = by_L[L]
        t_peak, c_peak = quadratic_peak(d["T"], d["specific_heat_mean"])
        T_star.append(t_peak)
        C_max.append(c_peak)
    T_star = np.array(T_star)
    C_max = np.array(C_max)
    L_arr = np.array(L_values, dtype=float)

    T_fine = np.geomspace(0.1, 5, 20000)
    c_fine = exact_specific_heat(T_fine, J, K)
    bulk_T0 = T_fine[np.argmax(c_fine)]
    bulk_C_max = c_fine.max()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(L_arr, T_star, "o-", label="simulated T*(L)")
    axes[0].axhline(bulk_T0, color="k", ls="--",
                     label=f"exact bulk peak location T0={bulk_T0:.3f} (fixed, not ->0)")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("L")
    axes[0].set_ylabel("T* (specific-heat peak location)")
    axes[0].set_title("Specific-heat peak CONVERGES to a fixed T\n(no shift toward T=0 -> no real transition)")
    axes[0].legend(fontsize=8)

    axes[1].plot(L_arr, C_max, "o-", label="simulated C_max(L)")
    axes[1].axhline(bulk_C_max, color="k", ls="--", label="exact bulk C_max (L=inf)")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("L")
    axes[1].set_ylabel("C_max (peak specific heat)")
    axes[1].set_title("Peak height SATURATES (not diverges) with L")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "specific_heat_peak_scaling.png"), dpi=150)
    plt.close()

    # ---------------- 5b. Susceptibility peak scaling ----------------
    # Unlike specific heat, the exact susceptibility's divergence sits AT
    # T=0 (chi_exact(T) -> inf as T -> 0, there is no finite-T bulk peak).
    # For a finite chain, the peak forms where the correlation length xi(T)
    # becomes comparable to L; solving xi(T*)~L with the exact xi(T) gives
    # the leading-order prediction T*(L) ~ 2J / (K ln 2L) -> 0 as L -> inf.
    # This IS the right observable to check for a T=0-only "transition".
    Tc_star, chi_max = [], []
    for L in L_values:
        d = by_L[L]
        t_peak, chi_peak = quadratic_peak(d["T"], d["susceptibility_mean"])
        Tc_star.append(t_peak)
        chi_max.append(chi_peak)
    Tc_star = np.array(Tc_star)
    chi_max = np.array(chi_max)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(L_arr, Tc_star, "o-", label="simulated T*(L) (susceptibility peak)")
    axes[0].plot(L_arr, 2 * J / (K * np.log(2 * L_arr)), "k--",
                 label=r"$2J / (K \ln 2L)$ (leading-order prediction)")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("L")
    axes[0].set_ylabel("T* (susceptibility peak location)")
    axes[0].set_title("Susceptibility peak DRIFTS toward T=0 with L\n(consistent with a T_c=0 divergence)")
    axes[0].legend(fontsize=8)

    axes[1].plot(L_arr, chi_max, "o-", label="simulated chi_max(L)")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("L")
    axes[1].set_ylabel("chi_max (peak susceptibility, log scale)")
    axes[1].set_title("Susceptibility peak GROWS (not saturates) with L")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "susceptibility_peak_scaling.png"), dpi=150)
    plt.close()

    # ---------------- 6. Data collapse ----------------
    # Scaling ansatz for a system with a single diverging length xi(T):
    #   C(T,L) = C_bulk(T) * f(L/xi(T))
    # with f(x)->1 for x>>1 (L >> xi, bulk-like) and f(x)->0 for x<<1
    # (L << xi, fully finite-size-rounded). Plotting the RATIO C/C_bulk
    # (not raw C) against x=L/xi(T) isolates f(x) and should collapse data
    # from every L onto one universal curve if the ansatz holds.
    plt.figure(figsize=(7, 5))
    for L, c in zip(L_values, colors):
        d = by_L[L]
        xi = exact_correlation_length(d["T"], J, K)
        x = L / xi
        ratio = d["specific_heat_mean"] / exact_specific_heat(d["T"], J, K)
        plt.plot(x, ratio, "o", ms=3, color=c, label=f"L={L}", alpha=0.8)
    plt.xscale("log")
    plt.axhline(1.0, color="gray", ls=":", lw=1)
    plt.xlabel(r"scaling variable  $x = L / \xi(T)$   ($\xi$ = exact correlation length)")
    plt.ylabel(r"$C(T,L) / C_{\rm bulk}(T)$")
    plt.title("Finite-size data collapse: C(T,L)/C_bulk(T) vs L/xi(T)")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "data_collapse.png"), dpi=150)
    plt.close()

    # ---------------- burn-in diagnostic ----------------
    burnin_path = os.path.join(DATA_DIR, "burnin_trace.csv")
    if os.path.exists(burnin_path):
        sweeps, energies = [], []
        with open(burnin_path, newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                sweeps.append(int(row["sweep"]))
                energies.append(float(row["energy_per_site"]))
        plt.figure(figsize=(7, 4))
        plt.plot(sweeps, energies, lw=0.7)
        plt.axvline(meta["EQ_SWEEPS"], color="r", ls="--",
                    label=f'end of equilibration ({meta["EQ_SWEEPS"]} sweeps)')
        plt.xlabel("sweep")
        plt.ylabel("energy per site")
        plt.title("Burn-in diagnostic (equilibration check)")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "burnin_diagnostic.png"), dpi=150)
        plt.close()

    print("All figures written to", FIG_DIR)
    print("\nSpecific-heat peak summary (should converge to fixed bulk values):")
    for L, t, c in zip(L_values, T_star, C_max):
        print(f"  L={L:5d}  T*={t:.4f}  C_max={c:.4f}")
    print(f"  exact bulk: T0={bulk_T0:.4f}  C_max={bulk_C_max:.4f}")
    print("\nSusceptibility peak summary (should drift toward T=0, grow with L):")
    for L, t, x in zip(L_values, Tc_star, chi_max):
        print(f"  L={L:5d}  T*={t:.4f}  chi_max={x:.4f}")


if __name__ == "__main__":
    main()
