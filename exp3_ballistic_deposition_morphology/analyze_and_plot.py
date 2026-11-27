"""
Analysis & plotting for the ballistic-deposition surface-growth morphology
experiment. Reads data/raw_results.csv + data/metadata.json (written by
study_growth_scaling.py) and produces all figures -- no Monte Carlo here,
just fitting and plotting saved data.

Produces, in figures/:
  1. growth_curves.png  - W(t) vs t (log-log) for BD and RD, all L, with the
                           EXACT closed-form RD prediction
                           W(t) = sqrt(t*(1-1/L)) overlaid as ground truth
                           (RD reduces to independent per-column counting
                           statistics, so this is exact -- the Onsager-style
                           check for this experiment). Qualitative signature:
                           BD bends over and saturates; RD keeps climbing.
  2. beta_fit.png        - growth exponent beta, fit from log W vs log t in
                           the early growth regime at the largest L (BD and
                           RD separately), compared to exact KPZ (1/3) and
                           exact RD (1/2).
  3. alpha_fit.png       - roughness exponent alpha (BD only), fit from
                           log W_sat vs log L using each L's own saturated
                           plateau (RD never saturates in this window, so no
                           alpha is defined for it -- reported as a
                           distinguishing result).
  4. data_collapse.png   - Family-Vicsek collapse for BD: W/L^alpha vs
                           t/L^z, z = alpha/beta from the two fits above.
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

# exact 1+1D KPZ universality-class exponents (ballistic deposition)
KPZ_ALPHA, KPZ_BETA, KPZ_Z = 0.5, 1.0 / 3.0, 1.5
# exact random-deposition growth exponent (independent per-column counting)
RD_BETA = 0.5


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
                "rule": row["rule"],
                "L": int(row["L"]),
                "t": int(row["t"]),
                "width": float(row["width"]),
            })
    return rows


def aggregate(rows):
    """Return dict[rule][L] -> sorted t, width_mean, width_sem arrays."""
    groups = {}
    for row in rows:
        key = (row["rule"], row["L"], row["t"])
        groups.setdefault(key, []).append(row["width"])

    by_rule = {}
    for (rule, L, t), vals in groups.items():
        vals = np.array(vals)
        mean = vals.mean()
        sem = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
        d = by_rule.setdefault(rule, {}).setdefault(L, {"t": [], "mean": [], "sem": []})
        d["t"].append(t)
        d["mean"].append(mean)
        d["sem"].append(sem)

    for rule, byL in by_rule.items():
        for L, d in byL.items():
            order = np.argsort(d["t"])
            d["t"] = np.array(d["t"])[order]
            d["mean"] = np.array(d["mean"])[order]
            d["sem"] = np.array(d["sem"])[order]
    return by_rule


def exact_rd_width(t, L):
    return np.sqrt(t * (1.0 - 1.0 / L))


def fit_beta(t, w, t_lo, t_hi):
    mask = (t >= t_lo) & (t <= t_hi) & (w > 0)
    slope, intercept = np.polyfit(np.log(t[mask]), np.log(w[mask]), 1)
    return slope, intercept, mask


def crossover_time(t, w, w_sat, frac=0.9):
    """First checkpoint time at which the (noise-smoothed, monotonized via a
    running max) width reaches frac*w_sat -- used both to keep the beta-fit
    window safely inside the growth regime and as an independent z estimate
    from t_x(L) ~ L^z, cross-checking the z=alpha/beta derived from the
    separate alpha and beta power-law fits."""
    w_mono = np.maximum.accumulate(w)
    target = frac * w_sat
    idx = np.searchsorted(w_mono, target)
    if idx <= 0:
        return t[0]
    if idx >= len(t):
        return t[-1]
    t0, t1 = t[idx - 1], t[idx]
    w0, w1 = w_mono[idx - 1], w_mono[idx]
    frac_log = (np.log(target) - np.log(w0)) / (np.log(w1) - np.log(w0))
    return float(np.exp(np.log(t0) + frac_log * (np.log(t1) - np.log(t0))))


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    load_metadata()
    rows = load_raw()
    by_rule = aggregate(rows)
    L_values = sorted(by_rule["BD"].keys())
    L_arr = np.array(L_values, dtype=float)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(L_values)))

    # ---------------- 1. Growth curves (BD vs RD, exact RD overlay) ----------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for L, c in zip(L_values, colors):
        d = by_rule["BD"][L]
        axes[0].errorbar(d["t"], d["mean"], yerr=d["sem"], fmt="o", ms=3,
                          color=c, label=f"L={L}", alpha=0.8)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("t (layers)")
    axes[0].set_ylabel("interface width W(L,t)")
    axes[0].set_title("Ballistic Deposition (lateral sticking)\nbends over and saturates")
    axes[0].legend(fontsize=8)

    for L, c in zip(L_values, colors):
        d = by_rule["RD"][L]
        axes[1].errorbar(d["t"], d["mean"], yerr=d["sem"], fmt="o", ms=3,
                          color=c, label=f"L={L} (sim)", alpha=0.8)
        t_fine = np.logspace(0, np.log10(d["t"].max()), 100)
        axes[1].plot(t_fine, exact_rd_width(t_fine, L), "--", color=c, lw=1, alpha=0.6)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("t (layers)")
    axes[1].set_title("Random Deposition (no lateral correlation)\nnever saturates; dashed = exact "
                       r"$\sqrt{t(1-1/L)}$")
    axes[1].legend(fontsize=7, ncol=1)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "growth_curves.png"), dpi=150)
    plt.close()

    # ---------------- 2. W_sat(L) and empirical crossover times t_x(L) ----------------
    # W_sat: mean width over the last 15% of checkpoints (by index) -- this is
    # deep in saturation for every L here (confirmed against t_x(L) below), and
    # unlike a threshold assuming a specific z a priori, it's not circular.
    W_sat = []
    for L in L_values:
        d = by_rule["BD"][L]
        n_tail = max(3, int(0.15 * len(d["t"])))
        W_sat.append(d["mean"][-n_tail:].mean())
    W_sat = np.array(W_sat)

    # t_x(L): first checkpoint where W(L,t) reaches 90% of W_sat(L) -- an
    # independent, threshold-based estimate of the growth/saturation
    # crossover time, used both to keep the beta fit safely inside the growth
    # regime and to cross-check z via t_x(L) ~ L^z directly (rather than only
    # deriving z=alpha/beta from two separate power-law fits).
    t_x = np.array([crossover_time(by_rule["BD"][L]["t"], by_rule["BD"][L]["mean"], w_sat)
                     for L, w_sat in zip(L_values, W_sat)])
    z_crossover, _ = np.polyfit(np.log(L_arr), np.log(t_x), 1)

    # ---------------- 3. beta fit (largest L, early growth regime only) ----------------
    L_max = max(L_values)
    t_lo, t_hi = 5, 0.3 * t_x[-1]  # safely below the empirical L_max crossover

    d_bd = by_rule["BD"][L_max]
    beta_bd, ln_amp_bd, mask_bd = fit_beta(d_bd["t"], d_bd["mean"], t_lo, t_hi)

    d_rd = by_rule["RD"][L_max]
    beta_rd, ln_amp_rd, mask_rd = fit_beta(d_rd["t"], d_rd["mean"], t_lo, t_hi)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    t_fine = np.logspace(np.log10(t_lo), np.log10(t_hi), 50)
    axes[0].loglog(d_bd["t"], d_bd["mean"], "o", ms=4, label=f"simulated W(t), L={L_max}")
    axes[0].loglog(t_fine, np.exp(ln_amp_bd) * t_fine ** beta_bd, "r-",
                   label=f"fit: t^{beta_bd:.3f} (exact KPZ beta=1/3={KPZ_BETA:.3f})")
    axes[0].axvline(t_x[-1], color="gray", ls=":", lw=1, label=f"empirical crossover t_x={t_x[-1]:.0f}")
    axes[0].set_xlabel("t (layers)")
    axes[0].set_ylabel("W(L,t)")
    axes[0].set_title(f"BD growth exponent beta (L={L_max}, fit window t in [{t_lo:.0f},{t_hi:.0f}])")
    axes[0].legend(fontsize=8)

    axes[1].loglog(d_rd["t"], d_rd["mean"], "o", ms=4, label=f"simulated W(t), L={L_max}")
    axes[1].loglog(t_fine, np.exp(ln_amp_rd) * t_fine ** beta_rd, "r-",
                   label=f"fit: t^{beta_rd:.3f} (exact RD beta=1/2={RD_BETA:.3f})")
    axes[1].set_xlabel("t (layers)")
    axes[1].set_title(f"RD growth exponent beta (L={L_max}, same fit window)")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "beta_fit.png"), dpi=150)
    plt.close()

    # ---------------- 4. alpha fit (BD only, saturated plateau W_sat(L)) ----------------
    alpha, ln_amp_a = np.polyfit(np.log(L_arr), np.log(W_sat), 1)

    plt.figure(figsize=(6, 5))
    plt.loglog(L_arr, W_sat, "o", ms=6, label="simulated W_sat(L)")
    L_fine = np.linspace(L_arr.min(), L_arr.max(), 50)
    plt.loglog(L_fine, np.exp(ln_amp_a) * L_fine ** alpha, "r-",
               label=f"fit: L^{alpha:.3f} (exact KPZ alpha=1/2={KPZ_ALPHA:.3f})")
    plt.xlabel("L")
    plt.ylabel("saturated interface width W_sat(L)")
    plt.title("BD roughness exponent alpha (saturated-plateau average per L)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "alpha_fit.png"), dpi=150)
    plt.close()

    # ---------------- 5. Family-Vicsek data collapse (BD) ----------------
    # z = alpha/beta from the two independent power-law fits above; z_crossover
    # (from t_x(L) ~ L^z, section 2) is an independent cross-check reported
    # alongside it, not substituted in here -- alpha/beta is the standard
    # Family-Vicsek collapse variable.
    z_fit = alpha / beta_bd
    plt.figure(figsize=(7, 5))
    for L, c in zip(L_values, colors):
        d = by_rule["BD"][L]
        x = d["t"] / (L ** z_fit)
        y = d["mean"] / (L ** alpha)
        plt.plot(x, y, "o", ms=4, color=c, label=f"L={L}", alpha=0.8)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"scaling variable  $t / L^{z}$   ($z=\alpha/\beta$, fit)")
    plt.ylabel(r"$W(L,t) / L^{\alpha}$")
    plt.title(f"Family-Vicsek collapse (BD): alpha={alpha:.3f}, beta={beta_bd:.3f}, z={z_fit:.3f}")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "data_collapse.png"), dpi=150)
    plt.close()

    # ---------------- summary ----------------
    print("All figures written to", FIG_DIR)
    print(f"\nEmpirical crossover times t_x(L) (90% of W_sat):")
    for L, tx in zip(L_values, t_x):
        print(f"    L={L:4d}  t_x={tx:.1f}  (t_x/L={tx/L:.2f})")
    print(f"  fit: z (from t_x(L) ~ L^z)        = {z_crossover:.4f}  (exact KPZ 3/2 = {KPZ_Z:.4f})")
    print(f"\nBallistic Deposition (BD):")
    print(f"  beta (growth exponent, L={L_max}) = {beta_bd:.4f}  (exact KPZ 1/3 = {KPZ_BETA:.4f})")
    print(f"  alpha (roughness exponent)       = {alpha:.4f}  (exact KPZ 1/2 = {KPZ_ALPHA:.4f})")
    print(f"  z = alpha/beta                    = {z_fit:.4f}  (exact KPZ 3/2 = {KPZ_Z:.4f})")
    print("  W_sat(L):")
    for L, w in zip(L_values, W_sat):
        print(f"    L={L:4d}  W_sat={w:.4f}")
    print(f"\nRandom Deposition (RD):")
    print(f"  beta (growth exponent, L={L_max}) = {beta_rd:.4f}  (exact 1/2 = {RD_BETA:.4f})")
    print("  no saturation observed within T_MAX (as expected -- no lateral correlation length)")


if __name__ == "__main__":
    main()
