"""
Analysis & plotting for Experiment 15 (3D/2+1D ballistic-deposition
morphology). Direct generalization of exp3's analyze_and_plot.py: same five
figures, same fitting methodology (log-log power-law fits, saturated-
plateau alpha, empirical crossover-time cross-check, Family-Vicsek
collapse). The one exact reference that survives unchanged from exp3 is
RD's beta=1/2 (i.i.d. per-site counting statistics don't care about lateral
dimensionality) -- BD's alpha/beta/z no longer have exact values in 2+1D,
only the literature numerical consensus (alpha~0.38, beta~0.24, z~1.58).
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
FIG_DIR = os.path.join(HERE, "figures")

KPZ2P1_ALPHA_LIT, KPZ2P1_BETA_LIT = 0.38, 0.24
KPZ2P1_Z_LIT = KPZ2P1_ALPHA_LIT / KPZ2P1_BETA_LIT
RD_BETA_EXACT = 0.5  # still exact in any dimension (i.i.d. per-site counting)


def aggregate(df):
    g = df.groupby(["rule", "L", "t"]).agg(
        mean=("width", "mean"), sem=("width", "sem")).reset_index()
    by_rule = {}
    for rule in g["rule"].unique():
        by_rule[rule] = {}
        for L in sorted(g[g["rule"] == rule]["L"].unique()):
            gg = g[(g["rule"] == rule) & (g["L"] == L)].sort_values("t")
            by_rule[rule][L] = dict(
                t=gg["t"].values.astype(float),
                mean=gg["mean"].values,
                sem=gg["sem"].fillna(0.0).values,
            )
    return by_rule


def exact_rd_width_3d(t, L):
    N = L * L
    return np.sqrt(t * (1.0 - 1.0 / N))


def fit_beta(t, w, t_lo, t_hi):
    mask = (t >= t_lo) & (t <= t_hi) & (w > 0)
    slope, intercept = np.polyfit(np.log(t[mask]), np.log(w[mask]), 1)
    return slope, intercept, mask


def crossover_time(t, w, w_sat, frac=0.9):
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
    df = pd.read_csv(os.path.join(DATA_DIR, "raw_results_study15.csv"))
    by_rule = aggregate(df)
    L_values = sorted(by_rule["BD"].keys())
    L_arr = np.array(L_values, dtype=float)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(L_values)))

    # 1. growth curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for L, c in zip(L_values, colors):
        d = by_rule["BD"][L]
        axes[0].errorbar(d["t"], d["mean"], yerr=d["sem"], fmt="o", ms=3,
                          color=c, label=f"L={L}", alpha=0.8)
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("t (layers)"); axes[0].set_ylabel("interface width W(L,t)")
    axes[0].set_title("3D Ballistic Deposition\nbends over and saturates")
    axes[0].legend(fontsize=8)

    for L, c in zip(L_values, colors):
        d = by_rule["RD"][L]
        axes[1].errorbar(d["t"], d["mean"], yerr=d["sem"], fmt="o", ms=3,
                          color=c, label=f"L={L} (sim)", alpha=0.8)
        t_fine = np.logspace(0, np.log10(d["t"].max()), 100)
        axes[1].plot(t_fine, exact_rd_width_3d(t_fine, L), "--", color=c, lw=1, alpha=0.6)
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xlabel("t (layers)")
    axes[1].set_title("3D Random Deposition\nnever saturates; dashed = exact "
                       r"$\sqrt{t(1-1/L^2)}$")
    axes[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "growth_curves.png"), dpi=150)
    plt.close()

    # 2. W_sat(L), t_x(L)
    W_sat = []
    for L in L_values:
        d = by_rule["BD"][L]
        n_tail = max(3, int(0.15 * len(d["t"])))
        W_sat.append(d["mean"][-n_tail:].mean())
    W_sat = np.array(W_sat)
    t_x = np.array([crossover_time(by_rule["BD"][L]["t"], by_rule["BD"][L]["mean"], w_sat)
                     for L, w_sat in zip(L_values, W_sat)])
    z_crossover, _ = np.polyfit(np.log(L_arr), np.log(t_x), 1)

    # 3. beta fit (largest L)
    L_max = max(L_values)
    t_lo, t_hi = 5, 0.3 * t_x[-1]
    d_bd = by_rule["BD"][L_max]
    beta_bd, ln_amp_bd, mask_bd = fit_beta(d_bd["t"], d_bd["mean"], t_lo, t_hi)
    d_rd = by_rule["RD"][L_max]
    beta_rd, ln_amp_rd, mask_rd = fit_beta(d_rd["t"], d_rd["mean"], t_lo, t_hi)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    t_fine = np.logspace(np.log10(t_lo), np.log10(t_hi), 50)
    axes[0].loglog(d_bd["t"], d_bd["mean"], "o", ms=4, label=f"simulated W(t), L={L_max}")
    axes[0].loglog(t_fine, np.exp(ln_amp_bd) * t_fine ** beta_bd, "r-",
                   label=f"fit: t^{beta_bd:.3f} (lit. 2+1D KPZ beta~{KPZ2P1_BETA_LIT})")
    axes[0].axvline(t_x[-1], color="gray", ls=":", lw=1, label=f"empirical crossover t_x={t_x[-1]:.0f}")
    axes[0].set_xlabel("t (layers)"); axes[0].set_ylabel("W(L,t)")
    axes[0].set_title(f"BD growth exponent beta (L={L_max})")
    axes[0].legend(fontsize=8)

    axes[1].loglog(d_rd["t"], d_rd["mean"], "o", ms=4, label=f"simulated W(t), L={L_max}")
    axes[1].loglog(t_fine, np.exp(ln_amp_rd) * t_fine ** beta_rd, "r-",
                   label=f"fit: t^{beta_rd:.3f} (exact RD beta=1/2)")
    axes[1].set_xlabel("t (layers)")
    axes[1].set_title(f"RD growth exponent beta (L={L_max})")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "beta_fit.png"), dpi=150)
    plt.close()

    # 4. alpha fit
    alpha, ln_amp_a = np.polyfit(np.log(L_arr), np.log(W_sat), 1)
    plt.figure(figsize=(6, 5))
    plt.loglog(L_arr, W_sat, "o", ms=6, label="simulated W_sat(L)")
    L_fine = np.linspace(L_arr.min(), L_arr.max(), 50)
    plt.loglog(L_fine, np.exp(ln_amp_a) * L_fine ** alpha, "r-",
               label=f"fit: L^{alpha:.3f} (lit. 2+1D KPZ alpha~{KPZ2P1_ALPHA_LIT})")
    plt.xlabel("L"); plt.ylabel("saturated interface width W_sat(L)")
    plt.title("BD roughness exponent alpha (saturated-plateau average per L)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "alpha_fit.png"), dpi=150)
    plt.close()

    # 5. data collapse
    z_fit = alpha / beta_bd
    plt.figure(figsize=(7, 5))
    for L, c in zip(L_values, colors):
        d = by_rule["BD"][L]
        x = d["t"] / (L ** z_fit)
        y = d["mean"] / (L ** alpha)
        plt.plot(x, y, "o", ms=4, color=c, label=f"L={L}", alpha=0.8)
    plt.xscale("log"); plt.yscale("log")
    plt.xlabel(r"scaling variable  $t / L^{z}$   ($z=\alpha/\beta$, fit)")
    plt.ylabel(r"$W(L,t) / L^{\alpha}$")
    plt.title(f"Family-Vicsek collapse (3D BD): alpha={alpha:.3f}, beta={beta_bd:.3f}, z={z_fit:.3f}")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "data_collapse.png"), dpi=150)
    plt.close()

    print(f"alpha(fit)={alpha:.4f}  (lit. ~{KPZ2P1_ALPHA_LIT})")
    print(f"beta(fit, BD, L={L_max})={beta_bd:.4f}  (lit. ~{KPZ2P1_BETA_LIT})")
    print(f"beta(fit, RD, L={L_max})={beta_rd:.4f}  (exact 0.5)")
    print(f"z(fit)=alpha/beta={z_fit:.4f}  (lit. ~{KPZ2P1_Z_LIT:.4f})")
    print(f"z(crossover, independent check)={z_crossover:.4f}")
    print("All figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
