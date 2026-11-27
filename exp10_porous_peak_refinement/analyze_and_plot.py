"""
Analysis & plotting for Experiment 10 (porous-film susceptibility-peak
fine-grid refinement).

Reads:
  1. data/raw_results_study10.csv -- this experiment's fine per-(r,L) T
     grid (31 points, spacing ~0.027, window +/-0.4 around each combo's
     coarse peak estimate).
  2. exp7's raw data (coarse, 20-point global grid) -- for the "BEFORE"
     comparison: does the local growth exponent actually change once the
     peak is properly resolved?

The central question: exp7 found the local (successive-doubling)
susceptibility growth exponent chi_max~L^(gamma/nu) bends sharply DOWNWARD
for r=0.2,0.3,0.5 going L:256->512 (most dramatically r=0.5: 1.194->0.538),
while r=0.125 stayed flat (~1.51 both doublings). exp9's clean-strip
control showed an analogous bend was a pure T-grid under-resolution
artifact (fixed grid can't resolve a peak that narrows as L grows) --
after fixing it there, every r's exponent instead correctly INCREASED
toward the exact 7/4. This experiment applies the same fix to the actual
disordered system and checks whether the same reversal happens here.

Unlike exp9, there is no closed-form exact theory for this disordered
geometry (see the project's experiment methodology) -- gamma/nu=7/4 is
plotted only as a qualitative reference (the value a same-universality-
class dense system converges to), not a target this system is guaranteed
to hit.

Peak detection reuses exp6/exp7's quadratic_peak() unchanged (T_min=0.5
guard excluding the low-T Curie-tail region + statistical-significance
guard against the boundary point).

Also loads data/raw_results_r0125_L1024.csv -- a follow-up push (see
push_r0125_L1024.py) of r=0.125 (this project's slowest-converging aspect
ratio, largest surface-to-volume finite-size correction) out to L=1024,
straight to a fine grid (predicted-center window) since exp7/exp9 already
established the peak location trend. Only r=0.125 has an L=1024 point;
exp7 never ran L=1024 at all, so it's excluded from the coarse-vs-fine
BEFORE/AFTER comparison (no coarse baseline to compare against) but
included in every fine-grid-only figure (T_c extrapolation, magnetization,
local-exponent-after).
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
FIG_DIR = os.path.join(HERE, "figures")
EXP7_DATA_DIR = os.path.join(HERE, "..", "exp7_refined_crossover", "data")

R_VALUES = [0.125, 0.2, 0.3, 0.5]
L_VALUES = [128, 256, 512]  # coarse-vs-fine BEFORE/AFTER scope (exp7 never ran L=1024)
L_VALUES_R0125 = [128, 256, 512, 1024]  # fine-grid-only scope for r=0.125
T_MIN_RELIABLE = 0.5  # same as exp6/exp7: excludes the low-T Curie-tail region
GAMMA_OVER_NU_REFERENCE = 7.0 / 4.0  # exp9's dense-strip result, qualitative only

EXP7_COARSE_FILES = [
    "raw_results_study7.csv",
    "raw_results_replica_check_r0125.csv",
    "raw_results_replica_check_r0125_L512.csv",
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
                "specific_heat": float(row["specific_heat"]),
                "susceptibility": float(row["susceptibility"]),
            })
    return rows


def load_exp7_coarse():
    rows = []
    for fname in EXP7_COARSE_FILES:
        path = os.path.join(EXP7_DATA_DIR, fname)
        if os.path.exists(path):
            rows += load_csv(path)
    return rows


def aggregate(rows):
    groups = {}
    for row in rows:
        key = (round(row["r"], 10), row["L"], round(row["T"], 10))
        groups.setdefault(key, []).append(row)

    by_rL = {}
    for (r, L, T), items in groups.items():
        d = by_rL.setdefault((r, L), {})
        d.setdefault("T", []).append(T)
        for obs in ["avg_E", "avg_M", "specific_heat", "susceptibility"]:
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


def quadratic_peak(T, y, sem, T_min=T_MIN_RELIABLE):
    """Unchanged from exp6/exp7 -- T_min exclusion + statistical-significance
    guard against the boundary point. See the project's experiment methodology."""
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


def peak_table(by_rL, r, L_values, obs_key="susceptibility"):
    T_star, Y_max, is_edge = [], [], []
    for L in L_values:
        d = by_rL[(r, L)]
        t, y, edge = quadratic_peak(d["T"], d[obs_key + "_mean"], d[obs_key + "_sem"])
        T_star.append(t)
        Y_max.append(y)
        is_edge.append(edge)
    return np.array(T_star), np.array(Y_max), np.array(is_edge)


def local_exponents(L_values, Y_max):
    out = []
    for i in range(len(L_values) - 1):
        out.append(np.log(Y_max[i + 1] / Y_max[i]) / np.log(L_values[i + 1] / L_values[i]))
    return out


def susceptibility_fine_figure(by_rL_fine, r, L_values, out_name):
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(L_values)))
    plt.figure(figsize=(7, 5))
    for L, c in zip(L_values, colors):
        if (r, L) not in by_rL_fine:
            continue
        d = by_rL_fine[(r, L)]
        plt.errorbar(d["T"], d["susceptibility_mean"], yerr=d["susceptibility_sem"],
                     fmt="o-", ms=3, lw=0.8, color=c, label=f"L={L}", alpha=0.8)
    plt.xlabel("Temperature T")
    plt.ylabel("Susceptibility (fine grid)")
    plt.title(f"r={r}: susceptibility near the peak, fine T grid (30 replicas)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def before_after_figure(r, L_values, chi_max_coarse, chi_max_fine, out_name):
    L_arr = np.array(L_values, dtype=float)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.loglog(L_arr, chi_max_coarse, "s--", color="tab:red", label="coarse grid (exp7, spacing 0.2)")
    ax.loglog(L_arr, chi_max_fine, "o-", color="tab:blue", label="fine grid (exp10, spacing ~0.027)")
    ax.set_xlabel("L")
    ax.set_ylabel("chi_max (peak height, log-log)")
    ax.set_title(f"r={r}: coarse vs fine-grid chi_max -- does refinement change chi_max?")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def tc_extrapolation_figure(by_rL_fine, L_here_fn, out_name):
    """T*(L) = T_c + a/L linear-in-1/L extrapolation per r, using the
    fine-grid (properly-resolved) susceptibility peak locations -- same
    method as exp7/exp9's peak_scaling_figure. Returns {r: T_c(fit)}."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(R_VALUES)))
    tc_fit = {}
    for r, c in zip(R_VALUES, colors):
        L_here = L_here_fn(r)
        T_star, _, edge = peak_table(by_rL_fine, r, L_here)
        L_arr = np.array(L_here, dtype=float)
        slope, intercept = np.polyfit(1.0 / L_arr, T_star, 1)
        tc_fit[r] = intercept
        ax.plot(1.0 / L_arr, T_star, "o", color=c, label=f"r={r}: T_c(fit)={intercept:.4f}")
        x_fit = np.linspace(0, 1.0 / L_arr.min() * 1.1, 50)
        ax.plot(x_fit, intercept + slope * x_fit, "--", color=c, alpha=0.5)
    ax.set_xlabel("1/L")
    ax.set_ylabel("T* (susceptibility peak location, fine grid)")
    ax.set_title("Experiment 10: T_c(r) extrapolation from properly-resolved peak locations")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()
    return tc_fit


def magnetization_figure(by_rL_coarse, by_rL_fine, r, L_values, tc, out_name):
    """Merges the coarse (wide-range, exp7) and fine (near-peak, exp10)
    grids into one magnetization-vs-T curve per L -- coarse data gives the
    full T range (magnetization is a much smoother observable than
    susceptibility, doesn't need fine resolution away from T_c), fine data
    adds density right where the curve drops fastest."""
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(L_values)))
    plt.figure(figsize=(7.5, 5.5))
    for L, c in zip(L_values, colors):
        Ts, Ms, Ss = [], [], []
        for by_rL in (by_rL_coarse, by_rL_fine):
            if (r, L) not in by_rL:
                continue
            d = by_rL[(r, L)]
            Ts.append(d["T"])
            Ms.append(d["avg_M_mean"])
            Ss.append(d["avg_M_sem"])
        T_all = np.concatenate(Ts)
        M_all = np.concatenate(Ms)
        S_all = np.concatenate(Ss)
        order = np.argsort(T_all)
        plt.errorbar(T_all[order], M_all[order], yerr=S_all[order], fmt="o-",
                     ms=3, lw=0.8, color=c, label=f"L={L}", alpha=0.8)
    plt.axvline(tc, color="k", ls=":", lw=1.2, label=f"T_c(fit)={tc:.4f}")
    plt.xlabel("Temperature T")
    plt.ylabel("Magnetization <|M|>")
    plt.title(f"r={r}: magnetization vs T (coarse full range + fine near-peak, 30 replicas)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def local_exponent_comparison_figure(local_before, local_after, out_name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    doubling_labels = [f"{L_VALUES_R0125[i]}->{L_VALUES_R0125[i+1]}"
                       for i in range(len(L_VALUES_R0125) - 1)]
    for r in R_VALUES:
        xs = list(range(len(local_before[r])))
        axes[0].plot(xs, local_before[r], "o-", label=f"r={r}")
        xs_after = list(range(len(local_after[r])))
        axes[1].plot(xs_after, local_after[r], "o-", label=f"r={r}")
    for ax, title, labels in zip(
            axes, ["BEFORE (exp7 coarse grid)", "AFTER (exp10 fine grid; r=0.125 extends to L=1024)"],
            [doubling_labels[:len(L_VALUES) - 1], doubling_labels]):
        ax.axhline(GAMMA_OVER_NU_REFERENCE, color="k", ls=":", lw=1.2,
                   label=f"dense-strip reference={GAMMA_OVER_NU_REFERENCE:.3f}")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_xlabel("successive L doubling")
        ax.set_ylabel("local susceptibility growth exponent")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    rows_fine = load_csv(os.path.join(DATA_DIR, "raw_results_study10.csv"))
    l1024_path = os.path.join(DATA_DIR, "raw_results_r0125_L1024.csv")
    if os.path.exists(l1024_path):
        rows_fine += load_csv(l1024_path)
        print(f"Loaded r=0.125, L=1024 follow-up data ({l1024_path})")
    by_rL_fine = aggregate(rows_fine)
    print(f"Loaded {len(rows_fine)} fine-grid rows -> {len(by_rL_fine)} (r,L) groups")

    rows_coarse = load_exp7_coarse()
    by_rL_coarse = aggregate(rows_coarse)
    print(f"Loaded {len(rows_coarse)} exp7 coarse rows -> {len(by_rL_coarse)} (r,L) groups")

    def fine_L_here(r):
        pool = L_VALUES_R0125 if r == 0.125 else L_VALUES
        return [L for L in pool if (r, L) in by_rL_fine]

    tc_fit = tc_extrapolation_figure(by_rL_fine, fine_L_here, "Tc_extrapolation.png")
    print("\n=== T_c(r) extrapolation (fine-grid peak locations, T*(L)=T_c+a/L) ===")
    for r in R_VALUES:
        print(f"  r={r:6.3f}  T_c(fit)={tc_fit[r]:.4f}  (L values used: {fine_L_here(r)})")

    local_before, local_after = {}, {}
    print("\n=== Per-r: coarse (BEFORE) vs fine (AFTER) peak table ===")
    for r in R_VALUES:
        L_here = [L for L in L_VALUES if (r, L) in by_rL_fine]
        L_here_ext = fine_L_here(r)

        susceptibility_fine_figure(by_rL_fine, r, L_here_ext, f"susceptibility_fine_vs_T_r{r}.png")
        magnetization_figure(by_rL_coarse, by_rL_fine, r, L_here_ext, tc_fit[r],
                              f"magnetization_vs_T_r{r}.png")

        T_star_c, chi_max_c, edge_c = peak_table(by_rL_coarse, r, L_here)
        T_star_f, chi_max_f, edge_f = peak_table(by_rL_fine, r, L_here)
        T_star_f_ext, chi_max_f_ext, edge_f_ext = peak_table(by_rL_fine, r, L_here_ext)

        before_after_figure(r, L_here, chi_max_c, chi_max_f, f"before_after_chi_max_r{r}.png")

        local_before[r] = local_exponents(L_here, chi_max_c)
        local_after[r] = local_exponents(L_here_ext, chi_max_f_ext)

        print(f"\n--- r={r} ---")
        for L, tc, yc, ec, tf, yf, ef in zip(L_here, T_star_c, chi_max_c, edge_c,
                                              T_star_f, chi_max_f, edge_f):
            print(f"  L={L:4d}: COARSE T*={tc:.4f} chi_max={yc:9.2f} edge={ec}   "
                  f"|   FINE T*={tf:.4f} chi_max={yf:9.2f} edge={ef}")
        if r == 0.125:
            print(f"  L=1024: FINE T*={T_star_f_ext[-1]:.4f} chi_max={chi_max_f_ext[-1]:9.2f} edge={edge_f_ext[-1]}")
        print(f"  local exponent BEFORE: "
              + ", ".join(f"{L_here[i]}->{L_here[i+1]}: {local_before[r][i]:+.3f}" for i in range(len(local_before[r]))))
        print(f"  local exponent AFTER (fine-grid only, extended L where available):  "
              + ", ".join(f"{L_here_ext[i]}->{L_here_ext[i+1]}: {local_after[r][i]:+.3f}" for i in range(len(local_after[r]))))

    local_exponent_comparison_figure(local_before, local_after, "local_exponent_before_after.png")

    print("\n=== r=0.125 4-point global fit (128,256,512,1024) ===")
    L_arr = np.array(L_VALUES_R0125, dtype=float)
    _, chi_max_r0125, _ = peak_table(by_rL_fine, 0.125, L_VALUES_R0125)
    slope, ln_amp = np.polyfit(np.log(L_arr), np.log(chi_max_r0125), 1)
    print(f"  chi_max ~ L^{slope:.4f} (dense-strip reference: 1.7500)")

    print("\nAll figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
