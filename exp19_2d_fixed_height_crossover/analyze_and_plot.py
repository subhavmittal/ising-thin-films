"""
Experiment 19 analysis (corrected 2026-10-05).

chi(T) at fixed h has TWO distinct pieces, which the first-pass analysis
conflated:

1. A low-T FROZEN regime (T <~ 0.4): every connected piece of the film is
   fully ordered and flips as a rigid superspin, so chi follows a pure Curie
   law, chi*T = const. chi*T there is a geometric fragmentation measure:
   (<M^2> - <|M|>^2)/N, which is ~0 for one connected piece and grows as the
   strip breaks into independent pieces. Analysed via chi*T averaged over
   T <= T_FROZEN_MAX, compared directly against Step 0's giant fraction.

2. A possible INTERIOR susceptibility peak above the frozen regime (the
   transient "apparent transition" this experiment is looking for). The
   first pass searched T >= 0.35 with a plain argmax, so the rising Curie
   tail won at the window edge (T=0.40) for 34/45 combos -- the exp5
   grid-edge artifact. Now: only interior local maxima at T >= T_PEAK_MIN
   count, and only as "resolved" if the peak's 1-sigma lower bound clears
   the 1-sigma upper bound of the dip separating it from the Curie tail
   (exp6's guard). Growth exponents are computed only between resolved peaks.
"""

import csv
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
FIG_DIR = os.path.join(HERE, "figures")

T_FROZEN_MAX = 0.30   # chi*T is flat (Curie law) for every combo up to here
T_PEAK_MIN = 0.50     # interior-peak search starts above the frozen regime
T_DIP_MIN = 0.40      # dip is searched between here and the candidate peak


def load_raw():
    rows = list(csv.DictReader(open(os.path.join(DATA_DIR, "raw_results_study19.csv"))))
    for r in rows:
        for k in ["h_nominal", "L", "replica", "N_particles", "actual_height"]:
            r[k] = int(float(r[k]))
        for k in ["T", "mean_height", "avg_E", "avg_M", "avg_E2", "avg_M2",
                  "specific_heat", "susceptibility"]:
            r[k] = float(r[k])
        r["T"] = round(r["T"], 6)
    return rows


def interior_peak(T, chi, err):
    """Highest interior local maximum of chi(T) at T >= T_PEAK_MIN.

    Returns dict(status, T_star, chi_star, chi_err, T_dip, chi_dip) where
    status is "resolved", "marginal" (local max exists but fails the 1-sigma
    separation from the dip below it) or "none". T_star is refined with a
    3-point quadratic vertex when that vertex stays inside the bracket;
    otherwise the grid value is kept (grid spacing ~0.11, so T_star is coarse).
    """
    cand = [i for i in range(1, len(T) - 1)
            if T[i] >= T_PEAK_MIN and chi[i] > chi[i - 1] and chi[i] >= chi[i + 1]]
    if not cand:
        return dict(status="none")
    i = max(cand, key=lambda j: chi[j])
    dip_idx = [j for j in range(len(T)) if T_DIP_MIN <= T[j] < T[i]]
    j = min(dip_idx, key=lambda k: chi[k])
    resolved = chi[i] - err[i] > chi[j] + err[j]

    T_star, chi_star = T[i], chi[i]
    a, b, c = np.polyfit(T[i - 1:i + 2], chi[i - 1:i + 2], 2)
    if a < 0:
        Tv = -b / (2 * a)
        if T[i - 1] <= Tv <= T[i + 1]:
            T_star, chi_star = Tv, np.polyval([a, b, c], Tv)
    return dict(status="resolved" if resolved else "marginal",
                T_star=T_star, chi_star=chi_star, chi_err=err[i],
                T_dip=T[j], chi_dip=chi[j])


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    rows = load_raw()
    meta = json.load(open(os.path.join(DATA_DIR, "metadata_study19.json")))
    H_VALUES, L_VALUES = meta["H_VALUES"], meta["L_VALUES"]
    T_VALUES = np.array(sorted(set(r["T"] for r in rows)))

    chi_by = defaultdict(list)        # (h,L,T) -> per-replica chi
    chiT_rep = defaultdict(list)      # (h,L,rep) -> chi*T over frozen T points
    N_by = defaultdict(list)          # (h,L) -> N_particles per replica
    for r in rows:
        chi_by[(r["h_nominal"], r["L"], r["T"])].append(r["susceptibility"])
        if r["T"] <= T_FROZEN_MAX:
            chiT_rep[(r["h_nominal"], r["L"], r["replica"])].append(
                r["susceptibility"] * r["T"])
            N_by[(r["h_nominal"], r["L"])].append(r["N_particles"])

    curves, peaks, frozen = {}, {}, {}
    for h in H_VALUES:
        for L in L_VALUES:
            m = np.array([np.mean(chi_by[(h, L, T)]) for T in T_VALUES])
            e = np.array([np.std(chi_by[(h, L, T)], ddof=1) / np.sqrt(len(chi_by[(h, L, T)]))
                          for T in T_VALUES])
            curves[(h, L)] = (m, e)
            peaks[(h, L)] = interior_peak(T_VALUES, m, e)
            # frozen-regime chi*T: average over frozen T points per replica,
            # then mean +/- SEM across replicas; also normalised by N
            per_rep = np.array([np.mean(v) for (hh, LL, _), v in chiT_rep.items()
                                if hh == h and LL == L])
            N_mean = np.mean(N_by[(h, L)])
            frozen[(h, L)] = (per_rep.mean(), per_rep.std(ddof=1) / np.sqrt(len(per_rep)),
                              N_mean)

    # ---- Curie-law check: spread of chi*T across the frozen T points ----
    frozen_T = T_VALUES[T_VALUES <= T_FROZEN_MAX]
    worst = 0.0
    for (h, L), (m, e) in curves.items():
        chiT = m[:len(frozen_T)] * frozen_T
        worst = max(worst, chiT.max() / chiT.min() - 1)
    print(f"Curie-law check: max relative spread of chi*T over T<={T_FROZEN_MAX} "
          f"across all (h,L): {100 * worst:.1f}%")

    # ---- Figure 1: chi(T) (log) and chi*T (log) vs T, one column per h ----
    fig, axes = plt.subplots(2, len(H_VALUES), figsize=(3.2 * len(H_VALUES), 6.5),
                             sharex=True)
    for col, h in enumerate(H_VALUES):
        for L in L_VALUES:
            m, e = curves[(h, L)]
            axes[0, col].errorbar(T_VALUES, m, yerr=e, marker="o", ms=2, lw=1, label=f"L={L}")
            axes[1, col].plot(T_VALUES, m * T_VALUES, marker="o", ms=2, lw=1)
            p = peaks[(h, L)]
            if p["status"] == "resolved":
                axes[0, col].plot(p["T_star"], p["chi_star"], "k*", ms=9)
        for row in (0, 1):
            axes[row, col].set_yscale("log")
            axes[row, col].axvspan(0, T_FROZEN_MAX, color="0.9", zorder=0)
        axes[0, col].set_title(f"h_nom={h}")
        axes[1, col].set_xlabel("T")
    axes[0, 0].set_ylabel("chi")
    axes[1, 0].set_ylabel("chi * T  (flat = Curie law)")
    axes[0, -1].legend(fontsize=7)
    fig.suptitle("Shaded: frozen-cluster (Curie) regime.  Stars: resolved interior peaks.",
                 fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "susceptibility_vs_T_all_h.png"), dpi=150)
    plt.close()

    # ---- Interior peaks table + growth exponents between resolved peaks ----
    print(f"\nInterior susceptibility peaks (T >= {T_PEAK_MIN}), "
          f"'resolved' = peak-1sigma > dip+1sigma:")
    print(f"{'h':>3} {'L':>4} {'status':>9} {'T*':>6} {'chi*':>12} {'dip T':>6} {'dip chi':>8}")
    for h in H_VALUES:
        for L in L_VALUES:
            p = peaks[(h, L)]
            if p["status"] == "none":
                print(f"{h:>3} {L:>4} {'none':>9}")
            else:
                print(f"{h:>3} {L:>4} {p['status']:>9} {p['T_star']:>6.3f} "
                      f"{p['chi_star']:>7.2f}+/-{p['chi_err']:<4.2f} "
                      f"{p['T_dip']:>6.3f} {p['chi_dip']:>8.2f}")

    print("\nLocal growth exponent gamma/nu between consecutive RESOLVED peaks:")
    local_exps = defaultdict(list)
    for h in H_VALUES:
        for L1, L2 in zip(L_VALUES[:-1], L_VALUES[1:]):
            p1, p2 = peaks[(h, L1)], peaks[(h, L2)]
            if p1["status"] == p2["status"] == "resolved":
                g = np.log(p2["chi_star"] / p1["chi_star"]) / np.log(L2 / L1)
                local_exps[h].append((L1, L2, g))
        if local_exps[h]:
            print(f"h={h:2d}: " + "  ".join(f"{a}->{b}:{g:+.2f}" for a, b, g in local_exps[h]))

    # ---- Figure 2: resolved interior-peak height and location vs L ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for h in H_VALUES:
        res = [(L, peaks[(h, L)]) for L in L_VALUES if peaks[(h, L)]["status"] == "resolved"]
        if not res:
            continue
        Ls = [L for L, _ in res]
        ax1.errorbar(Ls, [p["chi_star"] for _, p in res], yerr=[p["chi_err"] for _, p in res],
                     marker="o", label=f"h={h}")
        ax2.plot(Ls, [p["T_star"] for _, p in res], "o-", label=f"h={h}")
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlabel("L"); ax1.set_ylabel("interior peak chi*")
    ax1.set_title("Resolved interior peaks only (missing L = no resolved peak)")
    ax2.set_xscale("log")
    ax2.set_xlabel("L"); ax2.set_ylabel("T* (coarse grid, spacing ~0.11)")
    ax2.set_title("Interior peak location vs L")
    ax1.legend(fontsize=7); ax2.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "chi_max_vs_L_by_h.png"), dpi=150)
    plt.close()

    # ---- Figure 3: local exponent between resolved peaks ----
    plt.figure(figsize=(6.5, 5))
    for h in H_VALUES:
        if local_exps[h]:
            plt.plot([np.sqrt(a * b) for a, b, _ in local_exps[h]],
                     [g for _, _, g in local_exps[h]], "o-", label=f"h={h}")
    plt.axhline(1.75, color="k", ls="--", lw=1, label="dense 2D Onsager 7/4")
    plt.axhline(0, color="gray", ls=":", lw=1)
    plt.xscale("log")
    plt.xlabel("L (geometric mean of successive pair)")
    plt.ylabel("local gamma/nu")
    plt.title("Interior-peak growth exponent (resolved pairs only)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "local_exponent_vs_L_by_h.png"), dpi=150)
    plt.close()

    # ---- Frozen regime: chi*T vs L, and vs Step 0 giant fraction ----
    print(f"\nFrozen-regime chi*T (mean over T<={T_FROZEN_MAX}, +/- SEM over replicas), "
          f"and chi*T/N:")
    for h in H_VALUES:
        print(f"h={h:2d}: " + "  ".join(
            f"L={L}:{frozen[(h, L)][0]:.1f}+/-{frozen[(h, L)][1]:.1f}"
            f"({frozen[(h, L)][0] / frozen[(h, L)][2]:.3f})" for L in L_VALUES))

    perc_path = os.path.join(DATA_DIR, "percolation_fixed_height.csv")
    gf = defaultdict(list)
    for r in csv.DictReader(open(perc_path)):
        gf[(int(r["h_nominal"]), int(r["L"]))].append(float(r["giant_fraction"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    cmap = plt.get_cmap("viridis")
    for k, h in enumerate(H_VALUES):
        color = cmap(k / max(1, len(H_VALUES) - 1))
        v = np.array([frozen[(h, L)][0] / frozen[(h, L)][2] for L in L_VALUES])
        ve = np.array([frozen[(h, L)][1] / frozen[(h, L)][2] for L in L_VALUES])
        ax1.errorbar(L_VALUES, v, yerr=ve, marker="o", color=color, label=f"h={h}")
        common = [L for L in L_VALUES if (h, L) in gf]
        if common:
            ax2.errorbar([np.mean(gf[(h, L)]) for L in common],
                         [frozen[(h, L)][0] / frozen[(h, L)][2] for L in common],
                         yerr=[frozen[(h, L)][1] / frozen[(h, L)][2] for L in common],
                         marker="o", ls="-", color=color, label=f"h={h}")
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlabel("L"); ax1.set_ylabel("chi*T / N  (frozen regime)")
    ax1.set_title("Frozen-cluster fragmentation measure vs L")
    ax2.set_yscale("log")
    ax2.set_xlabel("Step 0 giant-component fraction (same h, L)")
    ax2.set_ylabel("chi*T / N  (frozen regime)")
    ax2.set_title("MC frozen regime vs pure geometry")
    ax1.legend(fontsize=7, ncol=2); ax2.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "frozen_chiT_vs_percolation.png"), dpi=150)
    plt.close()

    print(f"\nFigures saved to {FIG_DIR}/")


if __name__ == "__main__":
    main()
