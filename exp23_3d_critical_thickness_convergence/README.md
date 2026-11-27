# Experiment 23: Is the 3D critical thickness converged in L?

Feeds manuscript Sec. IV.A (percolation and a critical thickness) and Sec.
IV.C (T_c(h) and the porous bulk). Scope: T*(θ, L), the critical-thickness
window, and percolation of the same films. **No critical exponents are
measured or claimed** (brief.md constraint 4). The higher moments
(⟨m⁴⟩, ⟨E²⟩) are recorded for later use only.

## Motivation

exp18 (porous 3D BD film, L = 32 only, 20 replicas) found:
- no χ peak at h_nominal = 1 (mean height 1.35, giant fraction 17%, Curie law);
- a clear peak from h_nominal = 2 (mean height 3.51, giant fraction 93%);
- T*(h) rising 0.78 → ~1.20.

With a single L we cannot tell whether that window and T*(h) are converged
in L. exp20 located the BD percolation coverage θ_c = 1.615 ± 0.008 (mean
height 2.61). This run repeats exp18's question at L = 32, 48, 64 and 96
with coverages bracketing θ_c.

## Method

- **Films.** BD at continuous coverage θ = N/L² (exp20's rule, copied in
  `growth_rules_3d.py`). The exp23 addition `deposit_bd_layered` draws the
  landing columns in per-layer chunks, exactly as exp18's
  `deposit_multilayer_3d` does. So at integer θ, for the same seed, the film
  is *identical* to exp18's. exp20's `deposit` matches exp18 only at θ = 1;
  the random process is the same, but the RNG is consumed in a different
  order. A film grown to non-integer θ is the exact initial segment of the
  film grown to ⌈θ⌉.
- **Spins.** Nearest-neighbour Ising (J = 1) on the occupied sites. x and z
  are periodic, the height y is open, and the substrate is non-magnetic.
- **Monte Carlo.** Swendsen–Wang. `sw_cluster_3d_porous.py` is exp18's
  module verbatim, plus `build_bond_list` / `sw_sweep_bonds`. These build
  the bond list once per frozen geometry and give the same Markov chain as
  exp18's box version. The box version spends most of its work on voids; the
  bond list is about 3x faster.
- **Design.** Each unit is one frozen geometry (θ, L, replica). Every T of
  that (θ, L) grid runs on the same geometry, so samples are paired across T.
  Each T starts from independent random spins. EQ = 200 sweeps are
  discarded, then MEASURE = 1000 sweeps are measured. There are 20 replicas.
- **Recorded per row** (`data/raw_results.csv`):
  - geometry of that exact film: N, mean height, max height, giant fraction,
    number of components, S′ (finite-fragment Σs²/N), Σs²/N;
  - ⟨|m|⟩, ⟨m²⟩, ⟨m⁴⟩, ⟨e⟩, ⟨e²⟩;
  - χ = N(⟨m²⟩−⟨|m|⟩²)/T and C = N(⟨e²⟩−⟨e⟩²)/T²;
  - ⟨|m|⟩ over the first and second half of the measurement, as an
    equilibration check.
- **Seeding.** `SeedSequence(20261124).spawn(2)` gives a geometry root and an
  MC root. Unit k = (i_θ·4 + i_L)·20 + rep takes child k of each.
  **Exception:** at L = 32 and integer θ, the geometry seed is exp18's own,
  `SeedSequence(20260817+1).spawn(160)[h_idx·20+rep]`. Those 100 films are
  exp18's films (`geom_source = exp18`).
- **Workers.** At most 3, because the machine is shared (exp21, exp22).

## Files

| File | Role |
|---|---|
| `deposition_3d_multilayer.py`, `sw_cluster_3d_porous.py` | exp18 core modules (verbatim, plus exp23 additions at the end of the SW module) |
| `growth_rules_3d.py` | exp20 module (verbatim) + `deposit_bd_layered` |
| `percolation_check_3d.py` | exp18's `giant_component_fraction` (verbatim) + `fragment_stats`; exp18's `main()` removed |
| `mc_point.py` | one SW measurement at one T (shared estimator definitions) |
| `validate.py` | V1–V5 below → `data/validation.json`, `validate.log` |
| `burnin_probe.py` | burn-in / τ_int probe at the largest L → `data/burnin_probe.*`, `burnin_probe.log` |
| `probe_peaks.py`, `probe_windows.py` | coarse peak probe (window placement only) → `data/probe_*`, `probe_peaks.log` |
| `run_geometry.py` | geometry-only percolation scan (θ = 0.6–3.0, step 0.1, 100 replicas, all L) → `data/geometry_scan.csv` |
| `run_study.py` | production → `data/raw_results.csv`, `data/metadata.json`, `run_study.log` (`--quick`, `--resume`) |
| `analyze_and_plot.py` | reads `data/` (plus exp18's data for the comparison), writes `figures/` and `figures/summary.json` |

## Validation (`validate.py`, all passed, 2026-11-24)

| ID | Check | Result |
|---|---|---|
| V1 | `deposit_bd_layered` vs exp18 `deposit_multilayer_3d`, same seed, integer θ (7 cases, L = 32/48/64); prefix property | identical; PASS |
| V2 | Replaying exp18's geometry spawn (θ = 1, 2, 3, 4, 6; 20 replicas each) | per-replica mean height and giant fraction identical to exp18's `percolation_porous.csv` (max difference 0). Means: P = 0.174 / 0.926 / 0.969 / 0.979 / 0.988; h = 1.35 / 3.51 / 6.15 / 9.06 / 15.11 |
| V3 | Bond-list graph = exp18 box graph (15 films, L = 8/32/48, θ = 0.6–4) | energy and number of components identical; PASS |
| V4 | Exact enumeration on a frozen film (L = 4, θ = 1.125, N = 18, 2¹⁸ states), T = 0.5/1/1.5/3, observables ⟨\|m\|⟩, ⟨m²⟩, ⟨m⁴⟩, ⟨e⟩, χ, C | max \|z\| = 2.9 over 24 comparisons (20 runs × 10⁴ sweeps); exp18 box SW on the same film z = −2.5; PASS |
| V5 | exp18 MC reproduced: exp18 geometries and exp18 protocol (EQ 300 / MEAS 800, 20 replicas) at 7 (θ, T) points of exp18's grid, independent MC streams | e.g. θ = 2, T = 0.7825: χ = 90.5 vs exp18 90.0; θ = 4, T = 1.0975: 81.4 vs 82.9; θ = 1, T = 0.205: 97.5 vs 97.0. Max \|z\| = 0.28, rms z = 0.13 (14 comparisons); PASS |

V4 note: the `--quick` run (8 runs × 4000 sweeps) produced one z = 5.4 at
T = 1. A rerun at 40 × 20000 gave z = 0.86, and the full V4 passes. With
only 8 runs, the SEM estimate itself is noisy.

`--quick` smoke tests of every script ran end to end; their outputs carry a
`quick_` prefix. `analyze_and_plot.py` was also run end to end on the probe
data, in a scratch copy, before launch.

## Burn-in probe (`burnin_probe.py`)

Setup: L = 96 (the largest), 8 independent geometries per combination,
3000 sweeps each from a random start.

| θ, T | N | burn-in (\|m\|, e) | τ_int (\|m\|, e) |
|---|---|---|---|
| 6, 0.80 (coldest point of θ=6 window) | 55,296 | 10, 10 | 1.30, 1.51 |
| 6, 1.20 (near peak) | 55,296 | 10, 10 | 0.80, 1.76 |
| 1.8, 0.20 | 16,589 | 10, 20 | 0.50, 1.60 |
| 1.8, 0.60 (near peak) | 16,589 | 10, 10 | 1.44, 1.48 |
| 1.6, 0.40 | 14,746 | 10, 10 | 1.01, 1.42 |

Burn-in is the end of the initial run of 10-sweep blocks whose mean differs
from the second-half plateau by more than 3σ. Two earlier versions of this
rule were dominated by isolated 3σ excursions among about 150 blocks (a
multiple-comparison artifact). They were replaced before any decision was
based on them; the history is in the docstring. The block tables confirm
that only the first block deviates.

Decision: EQ = 200, which is at least 10× the burn-in and more than 100
τ_int. MEASURE = 1000 gives about 300 or more independent samples per
(replica, T). Replica-to-replica variance dominates the error bars anyway.

## Grid design

**Coarse probe.** `probe_peaks.py` used 5 replicas, EQ 100 / MEAS 300, a
0.05 grid, and its own seeds. Its output is used only to place the
production windows; no quoted number comes from it.

| | Probe result |
|---|---|
| θ = 1.0, 1.4, 1.6 | χ rises monotonically down to T = 0.1 at every L (Curie tail of the fragments). θ = 1.6 shows a shoulder at T ≈ 0.35–0.6 for L = 64 and 96 |
| θ = 1.8 | peak at 0.60–0.68, with a low-T upturn below T ≈ 0.2 |
| θ ≥ 2 | clean peaks. Probe T* for L = 32/48/64/96: θ=2: –/0.79/0.78/0.73; θ=3: 1.02/1.01/0.96/0.96; θ=4: 1.10/1.09/1.09/1.07; θ=6: 1.18/1.17/1.15/1.16. T* does not rise with L at fixed θ, and drifts slightly down |

**Production grids** (`run_study.T_GRIDS`):

- **θ = 1.0 and 1.4:** 0.06–0.30 in steps of 0.03, then 0.35–1.50 in steps
  of 0.05 (33 points). Used for the Curie check.
- **θ = 1.6:** 0.06–0.24 / 0.03, 0.26–0.80 / 0.02, 0.85–1.50 / 0.05
  (49 points).
- **θ = 1.8:** 0.10–0.30 / 0.05, 0.32–0.90 / 0.02, 0.95–1.30 / 0.05
  (43 points).
- **θ = 2, 3, 4, 6:** a window centred on the probe peak (for L = 32, on
  exp18's 20-replica T* found with the same guarded finder):
  - L ≥ 64: core ±0.08 in steps of 0.01, plus 0.05-step wings out to ±0.30
    (27 points);
  - L ≤ 48: core ±0.12 in steps of 0.02, plus wings out to ±0.35
    (23 points);
  - θ = 2 also gets T = 0.1, 0.2, 0.3, so the noisy-boundary guard is tested
    against the real low-T tail.

**Production size.** 8 θ × 4 L × 20 replicas = 640 units.

## Cost and ETA

The probe ran at an effective 187 ns per site-sweep per worker under the
shared load of the time. At that rate production is 2.5 × 10¹¹ site-sweeps,
or 4.4 h on 3 workers. By lateral size: L = 96 2.5 h, L = 64 1.1 h,
L = 48 0.6 h, L = 32 0.25 h.

Applying exp16's ×2–3 rule for sustained parallel load gives **9–13 h**,
inside the 16 h target, so nothing was trimmed. The design was *extended*
beyond the original brief:
- L = 96 was added (L spans a factor of 3, not 2);
- θ = 1.6 was added (at θ_c).

The benchmarks showed that both fit. **Actual: 16,047 s (4.46 h), 640/640
units, finished cleanly.** Production was launched 2026-11-25
01:25 IST as PID 78032 (main process), with `nohup python3 run_study.py > run_study.log 2>&1 &`
and EXP23_WORKERS=3. If it is interrupted, `python3 run_study.py --resume`
skips completed units.

## Analysis (`analyze_and_plot.py`, output in `analyze.log`, `figures/summary.json`)

**Peak finder for T\*(θ, L)** (`guarded_peak`):
- A maximum at either end of the grid is flagged as an edge.
- An interior maximum counts only if its 1σ lower bound clears the 1σ upper
  bound of *both* endpoints (exp6 noisy-boundary guard).
- The location comes from a quadratic sub-grid fit.
- The error on T\* is the standard deviation over 400 bootstrap resamples of
  whole replicas.

**χT diagnostic, added after viewing the production curves.** Below and near
threshold, frozen finite fragments give a Curie tail χ ≈ C/T. That tail
dominates the raw χ maximum at the lowest T, so the guard flags such curves
as edges even when a cooperative bump sits at finite T. Frozen fragments make
χT *flat* at low T, so a cooperative bump shows up as an interior maximum of
χT. The same guarded finder is applied to χT. This is a peak-vs-shoulder
diagnostic only. The quoted T\* is the raw-χ peak wherever that peak is
resolved; for θ ≥ 2 the χT and χ peaks agree to within 0.02.

**Curie window.** The Curie log-log slope is fitted for T ≤ 0.3, where the
χT plateau holds; T ≤ 0.5 values are given for comparison with exp18. All
data are read from `data/`; the exp18 L = 32 porous and dense data are read
from `../exp18_3d_fixed_thickness/data` for comparison.

| Figure | Content |
|---|---|
| `figures/chi_vs_T.png` | χ(T) per θ, one curve per L (log y) |
| `figures/chiT_vs_T.png` | χT(T) per θ, one curve per L |
| `figures/C_vs_T.png` | C(T) per θ, one curve per L |
| `figures/tstar_vs_mean_height.png` | top: T\* vs mean height per L (filled = χ peak, open = χT bump only, × = neither) with exp18 L=32; bottom: giant fraction vs mean height per L; dashed line = θ_c (h = 2.61) |
| `figures/tstar_vs_L.png` | T\* vs 1/L per θ |
| `figures/tstar_dense_vs_porous.png` | porous T\*(h), all L, vs exp18's dense slab T\*(h) (L = 32), with the pure 3D bulk, 2D Onsager and exp16 porous T_c band |
| `figures/giant_fraction_window.png` | P vs θ and vs mean height per L (geometry scan lines, MC films as circles) |
| `figures/chimax_vs_giant.png` | per replica: left max_T χ vs P; right T at the max of χT vs P |
| `figures/curie_check.png` | χT vs T and log-log χ(T) for θ < θ_c |
| `figures/equilibration_check.png` | first-half vs second-half ⟨\|m\|⟩ z-scores |

## Results (2026-11-25)

**Equilibration.** Over 1,044 (θ, L, T) points, the drift of ⟨|m|⟩ between
the first and second half of the measurement has rms z = 1.06. Only 0.3% of
points have |z| > 3, which is what pure noise would give
(`equilibration_check.png`).

### R1. T\*(θ, L)

Values are χ-peak T\* ± bootstrap error. "EDGE" means no resolved
interior χ peak. The χT column gives the χT bump location, its height, and
the low-T plateau of χT.

| θ | mean h | L | P | T\* (χ) | χ_max | χT bump: T, max / low-T plateau |
|---|---|---|---|---|---|---|
| 1.0 | 1.35 | 32 / 48 / 64 / 96 | 0.174 / 0.112 / 0.080 / 0.037 | EDGE (all L) | 333 / 438 / 473 / 468 (at T=0.06) | none (flat plateau 20 / 26 / 28 / 28, then decreasing) |
| 1.4 | 2.13 | 32 / 48 / 64 / 96 | 0.483 / 0.443 / 0.395 / 0.331 | EDGE (all L) | 863 / 1820 / 2452 / 3871 (at T=0.06) | not resolved: 54/52±6, 110/109±18, 159/147±21, 264/232±25 |
| 1.6 | 2.57 | 32 | 0.778 | EDGE | 346 (T=0.06) | **0.659 ± 0.026**, 60 / 21±5 |
| | | 48 | 0.707 | EDGE | 1043 | **0.574 ± 0.047**, 111 / 63±23 |
| | | 64 | 0.706 | EDGE | 1493 | **0.540 ± 0.027**, 219 / 90±34 |
| | | 96 | 0.619 | EDGE | 4246 | **0.505 ± 0.017**, 404 / 255±80 |
| 1.8 | 3.04 | 32 | 0.819 | EDGE (noisy low-T upturn) | 197 | 0.726 ± 0.034, 60 / 20±9 |
| | | 48 | 0.865 | 0.657 ± 0.014 | 209 ± 17 | 0.674 |
| | | 64 | 0.860 | 0.658 ± 0.015 | 330 ± 21 | 0.671 |
| | | 96 | 0.859 | 0.638 ± 0.007 | 786 ± 37 | 0.644 |
| 2.0 | 3.51 | 32 / 48 / 64 / 96 | 0.926 / 0.921 / 0.921 / 0.917 | 0.792±0.016 / 0.765±0.014 / 0.750±0.013 / 0.728±0.005 | 91 / 176 / 311 / 746 | agrees within 0.02 |
| 3.0 | 6.15 | 32 / 48 / 64 / 96 | 0.969 / 0.969 / 0.970 / 0.972 | 1.003±0.015 / 1.004±0.010 / 0.981±0.005 / 0.967±0.005 | 75 / 156 / 286 / 598 | agrees |
| 4.0 | 9.07 | 32 / 48 / 64 / 96 | 0.979 / 0.980 / 0.981 / 0.981 | 1.089±0.010 / 1.085±0.006 / 1.074±0.006 / 1.063±0.003 | 83 / 172 / 263 / 593 | agrees |
| 6.0 | 15.2 | 32 / 48 / 64 / 96 | 0.988 / 0.987 / 0.987 / 0.987 | 1.164±0.008 / 1.167±0.004 / 1.157±0.006 / 1.145±0.002 | 92 / 181 / 275 / 640 | agrees |

**Check against exp18 at L = 32** (same films, finer grid, independent MC
streams). Rerunning our guarded finder on exp18's coarse-grid L = 32 data
gives T\* = 0.787 / 1.012 / 1.100 / 1.166 and χ_max = 90 / 72 / 80 / 86 at
θ = 2 / 3 / 4 / 6. Our values agree within about 1σ of our bootstrap error
plus exp18's ±0.026 grid spacing.

For every θ ≥ 1.8 with a resolved peak, χ_max grows strongly with L, by a
factor of 7.0–8.2 from L = 32 to 96 (θ = 2–6). The peaks are growing, not saturating.
We do not extract an exponent.

### R2. Is T\*(h) converged in L?

**Not completely, but the remaining L-dependence is small compared with the
h-dependence.** At fixed θ, T\* *decreases* with L. From L = 32 to 96 the
shift is:

| θ | ΔT\* (L = 32 → 96) |
|---|---|
| 2 | −0.064 |
| 3 | −0.036 |
| 4 | −0.026 |
| 6 | −0.019 |

The shift is smaller for thicker films. At the largest step (64 → 96) T\*
still moves by −0.011 to −0.022. Each shift is only 1.2–2σ, but all five θ
(1.8–6) move the same way, so T\* is not yet stationary at L = 96. By contrast, across the same films T\*(θ) changes by 0.51, from
0.638 at θ = 1.8 to 1.145 at θ = 6 (L = 96).

The drift is downward. That is the same direction as the usual
periodic-film behaviour of the χ′ peak: exp18's dense h = 1 slab, a clean 2D
torus, has T\*(L = 32) = 2.356, which is 0.087 above Onsager's 2.269. So the
L = 96 values are best read as upper estimates of T_c(h), probably within a
few hundredths. No ν-based extrapolation is made (brief constraint 4).

At L = 96, T\* against mean height is 0.638 (h = 3.0), 0.728 (3.5),
0.967 (6.2), 1.063 (9.1) and 1.145 (15.2). It is still rising at h = 15
toward exp18's L = 32 plateau of about 1.20 (h ≥ 21) and exp16's porous
r-family T_c of 1.21–1.25.

### R3. Critical-thickness window and percolation

**Where the first resolved peak appears, at each L.**

| L | first interior χ peak | first χT bump | no structure at all |
|---|---|---|---|
| 32 | θ = 2.0 (h = 3.51) | θ = 1.6 (h = 2.57) | θ ≤ 1.4 (h ≤ 2.13) |
| 48, 64, 96 | θ = 1.8 (h = 3.03) | θ = 1.6 | θ ≤ 1.4 |

- At L = 32 the χ peak at θ = 1.8 is edge-flagged only because of a noisy
  low-T Curie upturn; the χT bump at θ = 1.8 is at 0.726.
- At θ ≤ 1.4, χ is a Curie tail plus at most a shoulder, at every L.

So at every L the onset of cooperative order lies between θ = 1.4 and 1.6
(mean height 2.13–2.57). That brackets the BD percolation threshold
θ_c = 1.615 ± 0.008 (h = 2.61) from exp20. A clean χ peak, free of a
competing Curie tail, appears by θ = 1.8 (h = 3.0) for L ≥ 48. exp18's
L = 32 window was mean height 1.35–3.51; it is now narrowed to 2.1–3.0, and
the narrowing holds at every L up to 96.

**Percolation window sharpens with L** (`giant_fraction_window.png`;
geometry scan, 100 films per point):

| θ | P at L = 32 / 48 / 64 / 96 |
|---|---|
| 1.0 | 0.19 / 0.11 / 0.07 / 0.04 |
| 1.4 | 0.58 / 0.44 / 0.38 / 0.27 |
| 1.5 | 0.64 / 0.59 / 0.53 / 0.43 |
| 1.6 | 0.75 / 0.70 / 0.70 / 0.66 |
| 1.7 | 0.83 / 0.81 / 0.80 / 0.78 |
| ≥ 1.8 | 0.87 / 0.86 / 0.86 / 0.86, independent of L |

- Below θ_c, P falls with L toward zero.
- Above, P is L-independent.
- The curves for different L meet between θ = 1.6 and 1.8, consistent with
  θ_c = 1.615.
- Mean height depends on θ only, not on L, so the window in mean height is
  2.4–3.0, sharpening.

The magnetic onset tracks the window: every θ whose P decreases with L
(θ ≤ 1.6) lacks a clean χ peak, and every θ whose P is L-independent
(θ ≥ 1.8) has one at L ≥ 48.

**Peak vs shoulder at θ = 1.6. This is ambiguous, and we say so.**
θ = 1.6 is 2σ below θ_c, and P still falls with L there (0.78 → 0.62).
- **For a real peak:** the χT bump is resolved at every L, and its height
  grows strongly, from 60 to 404 (×6.7).
- **Against:**
  - the bump location drifts *down* with L: 0.659 → 0.574 → 0.540 → 0.505;
  - the low-T plateau also grows: 21 → 255;
  - so the bump-to-plateau ratio does not grow (2.9, 1.8, 2.4, 1.6).
- **Raw χ:** the curve is never peaked, only a shoulder at T ≈ 0.45–0.6 on
  top of the Curie tail.

Two readings fit, and 20 replicas cannot separate them:
1. ordering of the incipient (fractal) spanning cluster, whose ordering
   temperature goes to 0 at θ_c, as for diluted magnets at p_c;
2. a finite-size effect of a sub-threshold film whose large finite clusters
   still order collectively.

Neither reading changes the conclusion: θ = 1.6 lies at the edge of the
window, and a clean transition is present from θ = 1.8.

### R4. Curie law below threshold (`curie_check.png`)

**θ = 1.0** (mean h = 1.35, P → 0.04):

| L | log-log slope, T ≤ 0.3 (per-replica) | slope, T ≤ 0.5 | χT plateau, T ≤ 0.3 |
|---|---|---|---|
| 32 | −1.001 (−0.997 ± 0.008) | −1.048 | 19.7–20.2 |
| 48 | −1.012 (−1.010 ± 0.006) | −1.091 | 25.4–26.6 |
| 64 | −1.013 (−1.013 ± 0.008) | −1.103 | 27.4–28.6 |
| 96 | −1.015 (−1.013 ± 0.007) | −1.113 | 27.5–28.9 |

- The T ≤ 0.5 slopes are steeper because fragments start to disorder
  internally above T ≈ 0.3. exp18's −1.049 used a T ≤ 0.5-type window.
- The plateau is L-independent at L ≥ 48. It matches the frozen-superspin
  estimate (1 − 2/π) Σs²/N = 26.3 / 28.4 / 30.5 / 29.0, which holds for many
  comparable independent fragments. At L = 32 the largest fragment carries
  17% of the spins, so the estimate is too high there.
- No χT bump at any L. This is a pure superparamagnet.

**θ = 1.4** (mean h = 2.13):
- Slopes for T ≤ 0.3 are −1.000 / −0.997 / −0.985 / −0.973.
- χT is flat at low T: 50–52, 107–109, 145–153 and 229–248.
- The plateau grows with L, tracking the growing finite-cluster moments
  (S′ = 58 → 321). The percolation correlation length at θ_c − 0.2 still
  exceeds these L.
- A weak, unresolved shoulder at T ≈ 0.4 comes from the largest clusters
  ordering collectively.
- Curie law at low T, no transition.

**θ = 1.6** (for reference): slopes −0.90 to −0.99. Per replica the slopes
are flatter (−0.69 to −0.93), because the cooperative bump sits close to the
fit window.

### R5. Per replica: χ_max and ordering temperature vs giant fraction (`chimax_vs_giant.png`)

- **Left panel.** At P < 0.8 the per-replica max_T χ is a low-T Curie value.
  It is largest, 10³–2 × 10⁴, at P ≈ 0.2–0.5, where the largest
  *finite* fragments are biggest.
  - Within θ = 1.4 and 1.6 at fixed L, Spearman ρ(P, χ_max) is −0.3 to
    −0.9: the less connected the film, the larger its Curie response.
  - At θ = 1.0 the sign is positive, +0.5 to +0.8, because there the largest
    fragment is itself a finite superspin.
  - At θ ≥ 2 there is no correlation (|ρ| ≲ 0.5, no consistent sign).
- **Right panel.** The temperature of each film's χT maximum rises
  monotonically with that film's P, and the films from different θ and L
  fall on one curve:
  - films with P < 0.3 have no cooperative bump (their maximum sits at the
    grid start);
  - films with P ≈ 0.5–0.8 order at T ≈ 0.4–0.7;
  - films with P > 0.95 order at 1.0–1.2.
  - Within θ = 1.4 and 1.6, ρ(P, T_peak) = +0.57 to +0.78.

  The ordering temperature of an individual film is set by its connectivity.

### R6. Dense vs porous (`tstar_dense_vs_porous.png`)

exp18's dense slab (L = 32), with our finder:

| h | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| dense T\* | 2.356 | 3.282 | 3.928 | 4.303 | 4.449 |

- The dense slab orders at every thickness: h = 1 is the 2D torus, just
  above Onsager. It climbs toward the pure 3D bulk at 4.51 and has no
  critical thickness.
- The porous film at matched thickness orders far lower: T\*(L = 96) =
  0.73 at h = 3.5, 0.97 at h = 6.2, 1.06 at h = 9.1, 1.15 at h = 15.2.
  That is 3.9–5.4 times below the dense slab at comparable thickness
  (dense 3.93 at h = 4, 4.30 at h = 8, 4.45 at h = 16).
- The porous film has no transition at all below mean height about 2.1–2.6.
- The porous curve heads to its own bulk (≈ 1.2, exp16 and exp18), not to
  4.51.

### R7. Specific heat (`C_vs_T.png`)

C(T) shows a broad hump that does not depend on L. Only θ = 4 and 6 show a
small cusp near T\*, and it barely grows with L. C is therefore not used to
locate T_c. No exponent statement is made.

## Things that were unexpected or ambiguous

1. **T\*(L) at fixed θ decreases with L** at every θ ≥ 1.8, and is still
   moving between L = 64 and 96: 1.2–2σ per θ, with the same sign for all
   five θ. This was not anticipated in the
   design. The probe already showed it, and the production data confirm it.
2. **Peak vs shoulder at θ = 1.6** (R3) is unresolved. The χT bump is real
   at every L, but it drifts to lower T and does not outgrow the Curie
   plateau.
3. **χ_max below threshold grows with L.** At θ = 1.4 it rises from 863 to
   3871 between L = 32 and 96. This is the finite-fragment Curie term at
   T = 0.06 growing with cluster size near θ_c, not a transition. The guard
   correctly flags these curves as edges; quoting max χ there would be wrong.
4. **The raw-χ guard alone misses cooperative bumps** that sit on a Curie
   tail (θ = 1.6 at every L, θ = 1.8 at L = 32). The χT diagnostic was added
   after viewing the data to address this. It is a post-hoc analysis choice,
   documented as such. It does not change any T\* quoted for θ ≥ 1.8,
   L ≥ 48, or θ ≥ 2.

## Caveats

- **Single growth rule (BD), NN coupling.** Mean height is the thickness
  label. h_nominal (= θ) understates the thickness at large θ: θ = 6 gives
  h = 15.2.
- **The largest L = 96 has N up to 55k spins.** T\* is still drifting at
  the 0.01–0.02 level per step.
- **θ = 8–16 (h ≥ 21) were not rerun.** The approach of T\*(h) to about 1.2
  at large h rests on exp18's L = 32 data. Since L = 32 overestimates T\*
  by 0.02–0.06 at θ ≤ 6, the true plateau is probably slightly below 1.20.
- **No critical exponents.** The growth of χ_max is reported only as
  evidence that the peaks are genuine.
