"""
Experiment 5, Step 0: percolation-threshold sanity check.

Before running any Monte Carlo, check whether the ballistic-deposition bulk
interior is even geometrically capable of supporting macroscopic
connectivity -- a necessary (not sufficient) condition for a finite-T
Ising transition, since exchange only acts between occupied NNN
(8-neighbor, king-move) sites, and buried voids/overhangs (confirmed in
Experiments 3-4) remove bonds.

Part A validates the spanning-cluster detection methodology against
i.i.d. Moore-neighbor (8-neighbor) site percolation on the square lattice,
via finite-size-scaling extrapolation of the spanning-probability p=0.5
crossing point p*(L) -> p_c as L -> infinity (exact 2D percolation
correlation-length exponent nu=4/3), and compares the extrapolated value
against the value implied by the square lattice's exact self-matching
duality relation p_c(4-neighbor) + p_c(8-neighbor) = 1, using the
numerically established (no closed form exists) p_c(4-neighbor) = 0.592746
(Newman & Ziff; originally Sykes & Essam 1964 for the duality relation
itself).

Part B measures the ballistic-deposition rule's actual bulk occupation
density (row-wise density profile of a thick deposited film; the flat
plateau region well below the growing surface and above the substrate is
"bulk"), and directly tests whether that bulk geometry -- spatially
correlated by the growth dynamics, NOT i.i.d. -- spans laterally (periodic
BC, matching the real simulation's boundary conditions) via the same
8-neighbor connectivity, rather than only inferring an answer from a
density-vs-iid-threshold comparison (correlated disorder can percolate at
a different density than i.i.d. disorder does).
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from deposition_multilayer import deposit_multilayer, occupancy_grid

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
FIG_DIR = os.path.join(HERE, "figures")

MASTER_SEED = 20260807

# ---- exact/known reference values ----
PC_4NEIGHBOR = 0.592746  # numerically established (Newman & Ziff), no closed form
PC_8NEIGHBOR_DUALITY = 1.0 - PC_4NEIGHBOR  # exact self-matching-duality relation
NU_2D_PERCOLATION = 4.0 / 3.0  # exact 2D percolation correlation-length exponent


# ------------------------- Part A: i.i.d. validation -------------------------

def spans(occ):
    """True if any 8-connected component touches both the top and bottom row."""
    labels, n = ndimage.label(occ, structure=np.ones((3, 3)))
    if n == 0:
        return False
    top_labels = set(labels[0, :][labels[0, :] > 0])
    bottom_labels = set(labels[-1, :][labels[-1, :] > 0])
    return len(top_labels & bottom_labels) > 0


def run_iid_validation(L_values, p_values, n_samples, rng):
    results = {}
    for L in L_values:
        span_frac = np.zeros(len(p_values))
        for ip, p in enumerate(p_values):
            count = 0
            for _ in range(n_samples):
                occ = rng.random((L, L)) < p
                if spans(occ):
                    count += 1
            span_frac[ip] = count / n_samples
        results[L] = span_frac
        print(f"[Part A] L={L} done")
    return results


def crossing_point(p_values, span_frac):
    """Linear interpolation of the p where span_frac first crosses 0.5."""
    above = np.where(span_frac >= 0.5)[0]
    if len(above) == 0 or above[0] == 0:
        return np.nan
    i = above[0]
    p0, p1 = p_values[i - 1], p_values[i]
    f0, f1 = span_frac[i - 1], span_frac[i]
    return p0 + (0.5 - f0) * (p1 - p0) / (f1 - f0)


# ------------------- Part B: ballistic-deposition bulk -------------------

def label_periodic_lateral(occ):
    """8-connected component labels of occ (H,L), periodic in the lateral
    (axis=1) direction: tile the array once laterally so components that
    wrap across the L-1/0 seam are correctly merged (any real adjacency is
    within distance 1, so one extra copy is always enough), then keep only
    the labels restricted to the original L-wide window."""
    H, L = occ.shape
    tiled = np.concatenate([occ, occ], axis=1)
    labels, n = ndimage.label(tiled, structure=np.ones((3, 3)))
    return labels[:, :L]


def spans_periodic(occ):
    labels = label_periodic_lateral(occ)
    top_labels = set(labels[0, :][labels[0, :] > 0])
    bottom_labels = set(labels[-1, :][labels[-1, :] > 0])
    return len(top_labels & bottom_labels) > 0


def run_bd_bulk_check(L_values, n_layers_factor, n_replicas, rng):
    profiles = {}
    bulk_densities = {}
    span_results = {}
    for L in L_values:
        n_layers = n_layers_factor * L
        densities_this_L = []
        spanned = 0
        profile_accum = []
        for rep in range(n_replicas):
            _, particles, actual_height = deposit_multilayer(L, n_layers, rng)
            occ = occupancy_grid(particles, actual_height, L)
            row_density = occ.mean(axis=1)
            profile_accum.append((row_density, actual_height))

            lo, hi = int(0.25 * actual_height), int(0.75 * actual_height)
            bulk_slice_density = row_density[lo:hi].mean()
            densities_this_L.append(bulk_slice_density)

            bulk_slab = occ[lo:hi, :]
            if spans_periodic(bulk_slab):
                spanned += 1

        bulk_densities[L] = (
            float(np.mean(densities_this_L)),
            float(np.std(densities_this_L, ddof=1) / np.sqrt(n_replicas)),
        )
        span_results[L] = spanned / n_replicas
        profiles[L] = profile_accum
        print(f"[Part B] L={L} bulk_density={bulk_densities[L][0]:.4f}"
              f"+-{bulk_densities[L][1]:.4f} span_frac={span_results[L]:.2f}")
    return profiles, bulk_densities, span_results


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    ss = np.random.SeedSequence(MASTER_SEED)
    rng_a, rng_b = [np.random.default_rng(s) for s in ss.spawn(2)]

    # ---- Part A ----
    L_values_A = [32, 64, 128, 256, 512]
    p_values = np.round(np.arange(0.30, 0.50 + 1e-9, 0.005), 4)
    n_samples_A = 200

    span_curves = run_iid_validation(L_values_A, p_values, n_samples_A, rng_a)

    crossings = {L: crossing_point(p_values, span_curves[L]) for L in L_values_A}
    x = np.array([L ** (-1.0 / NU_2D_PERCOLATION) for L in L_values_A])
    y = np.array([crossings[L] for L in L_values_A])
    slope, intercept = np.polyfit(x, y, 1)
    pc_extrapolated = intercept

    print(f"\n[Part A] p*(L) crossings: {crossings}")
    print(f"[Part A] extrapolated p_c (L->inf) = {pc_extrapolated:.5f}")
    print(f"[Part A] duality-derived reference  = {PC_8NEIGHBOR_DUALITY:.5f}")
    print(f"[Part A] absolute difference = {abs(pc_extrapolated - PC_8NEIGHBOR_DUALITY):.5f}\n")

    # ---- Part B ----
    L_values_B = [64, 128, 256]
    profiles, bulk_densities, span_results = run_bd_bulk_check(
        L_values_B, n_layers_factor=4, n_replicas=5, rng=rng_b)

    overall_bulk = np.mean([bulk_densities[L][0] for L in L_values_B])
    print(f"\n[Part B] mean bulk occupation density across L = {overall_bulk:.4f}")
    print(f"[Part B] percolation threshold: {pc_extrapolated:.4f} (measured, Part A) / "
          f"{PC_8NEIGHBOR_DUALITY:.4f} (duality reference)")
    if overall_bulk > pc_extrapolated:
        print("[Part B] Bulk density is ABOVE the i.i.d. percolation threshold: "
              "a percolating cluster is plausible (the BD medium is spatially "
              "correlated, not i.i.d., so this is necessary evidence, not proof "
              "-- see the direct spanning check below).")
    else:
        print("[Part B] Bulk density is BELOW the i.i.d. percolation threshold: "
              "an i.i.d. medium at this density would not percolate. Correlated "
              "disorder (like this growth process) can percolate at a different "
              "density than i.i.d. -- see the direct spanning check below, not "
              "just this density comparison.")
    print(f"[Part B] direct periodic-spanning fractions by L: {span_results}")

    # ---- save data ----
    out = dict(
        PC_4NEIGHBOR=PC_4NEIGHBOR,
        PC_8NEIGHBOR_DUALITY=PC_8NEIGHBOR_DUALITY,
        NU_2D_PERCOLATION=NU_2D_PERCOLATION,
        L_values_A=L_values_A,
        p_values=p_values.tolist(),
        span_curves={str(L): span_curves[L].tolist() for L in L_values_A},
        crossings={str(L): crossings[L] for L in L_values_A},
        pc_extrapolated=pc_extrapolated,
        L_values_B=L_values_B,
        bulk_densities={str(L): bulk_densities[L] for L in L_values_B},
        span_results={str(L): span_results[L] for L in L_values_B},
        MASTER_SEED=MASTER_SEED,
    )
    with open(os.path.join(DATA_DIR, "percolation_check.json"), "w") as f:
        json.dump(out, f, indent=2)

    # ---- plots ----
    plt.figure(figsize=(6, 4.5))
    for L in L_values_A:
        plt.plot(p_values, span_curves[L], marker="o", ms=3, label=f"L={L}")
    plt.axvline(PC_8NEIGHBOR_DUALITY, color="k", ls="--",
                label=f"duality p_c={PC_8NEIGHBOR_DUALITY:.4f}")
    plt.axhline(0.5, color="gray", ls=":", lw=1)
    plt.xlabel("occupation probability p")
    plt.ylabel("spanning probability")
    plt.title("i.i.d. 8-neighbor site percolation: spanning probability vs p")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "percolation_spanning_curves.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4.5))
    plt.plot(x, y, "o", label="p*(L) crossings")
    xf = np.linspace(0, x.max() * 1.1, 20)
    plt.plot(xf, slope * xf + intercept, "-", label=f"fit, intercept={intercept:.4f}")
    plt.axhline(PC_8NEIGHBOR_DUALITY, color="k", ls="--",
                label=f"duality p_c={PC_8NEIGHBOR_DUALITY:.4f}")
    plt.xlabel(r"$L^{-1/\nu}$  ($\nu=4/3$)")
    plt.ylabel("p*(L)")
    plt.title("Finite-size extrapolation of the percolation threshold")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "percolation_threshold_extrapolation.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4.5))
    for L in L_values_B:
        row_density, actual_height = profiles[L][0]  # first replica per L, representative
        depth_frac = np.arange(len(row_density)) / actual_height
        plt.plot(depth_frac, row_density, label=f"L={L} (rep 0)")
    plt.axhline(overall_bulk, color="k", ls="--", label=f"measured bulk density={overall_bulk:.3f}")
    plt.axhline(pc_extrapolated, color="r", ls=":", label=f"percolation threshold={pc_extrapolated:.3f}")
    plt.xlabel("height / actual_height (0=substrate, 1=growth front)")
    plt.ylabel("row occupation density")
    plt.title("Ballistic-deposition density profile vs. height")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "bd_density_profile.png"), dpi=150)
    plt.close()

    print(f"\nSaved data to {DATA_DIR}/percolation_check.json")
    print(f"Saved figures to {FIG_DIR}/")


if __name__ == "__main__":
    main()
