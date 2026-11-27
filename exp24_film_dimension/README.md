# Experiment 24: Dimension of the ballistic-deposition film

## Question

Is the 1+1D ballistic-deposition (BD) film that carries the Ising spins in
exp5–exp10 a fractal (1 < D < 2), or a porous but genuinely two-dimensional
object whose only self-affine part is the KPZ top surface? The manuscript
(Sec. III.A, framing constraint 1 in `manuscript/brief.md`) needs this
settled with numbers, not intuition: "porous and rough" is often read as
"fractal", and if the bulk were fractal the Harris/2D-Ising reading of exp10
would not apply. The same question is asked of the 2+1D BD film (exp16–exp20),
where the answer should be D → 3.

No spins and no Monte Carlo: pure geometry. Runtime about 5 minutes.

## Method

**Films.** 1+1D BD films grown with exp10's `deposition_multilayer.py`
(copied verbatim; rule `h[i] = max(h[i]+1, h[i-1], h[i+1])`, periodic in x),
L ∈ {256, 1024, 4096}, n_layers = L/2 (aspect ratio r = 0.5, the largest r of
the Ising films), 20 replicas per L. 2+1D BD films grown with exp20's
`deposition_3d_multilayer.py` (copied verbatim; the exp18 4-neighbour rule),
L ∈ {64, 128}, n_layers = L, 10 replicas.

**Bulk window.** Rows y_lo ≤ y < y_hi with y_lo = 32 (2D) / 16 (3D) above the
substrate and y_hi = floor(min(min h − 2W, ⟨h⟩ − 5W)), W = std(h). The window
lies below every column top and at least five interface widths below the
mean surface, so it contains no vacuum and no surface region. Window heights:
202 / 998 / 4252 rows for L = 256 / 1024 / 4096, and 153 / 360 layers for the
3D films.

**Measures** (all in `geometry_measures.py`):

- *Box counting.* N(ℓ) = number of occupied ℓ×ℓ (×ℓ) boxes on a tiling of the
  window. The local slope is computed from the occupied-box fraction f(ℓ),
  D_box(ℓ) = d − d ln f / d ln ℓ. This equals −d ln N / d ln ℓ and removes the
  jitter from cropping the window to a multiple of ℓ. ℓ runs over
  1, 2, 3, 4, 6, 8, …, up to min(window)/4 (1024 for L = 4096).
- *Sandbox (mass–radius).* M(ℓ) = mean number of occupied sites in an ℓ×ℓ box
  centred on an occupied site (200k random centres per replica; periodic
  laterally, boxes must lie inside the window vertically). Local slope
  d ln M / d ln ℓ. This measure has no trivial ceiling: it stays below d as
  long as the density around a particle differs from the mean.
- *Fitted D.* Per-replica least-squares slope over ℓ ∈ [16, ℓ_max] (2D BD and
  random; also over the top decade [ℓ_max/16, ℓ_max]), [8, ℓ_max] (3D),
  [4, 128] (percolation, ≤ L_p/16), ℓ = 3^k (carpet). Mean ± SEM over replicas.
- *Crossover scale* ℓ_×: the smallest ℓ beyond which the replica-mean local
  slope stays within 0.05 of d.
- *Density.* Bulk-window mean, row-density profile ρ(y), and whole-film
  N/(L⟨h⟩).
- *Two-point function* G(r) = (⟨n(x)n(x+r)⟩ − ρ²)/(ρ − ρ²), laterally and
  vertically.
- *Pores.* Connected components of empty sites inside the 2D window, with 4-
  connectivity (primary: the dual of the 8-connected NNN spin lattice) and
  8-connectivity. Pores touching any window edge are dropped (minus-sampling).
  The script records area, bounding-box extent (vertical and lateral), and the
  fraction of empty sites in dropped edge-touching components.

**Controls.**

- RAND2D / RAND3D: uncorrelated site dilution with the same window shape and
  the same density as each BD replica (one control per replica). Expected
  D = d above the lattice scale.
- PERC2D: the spanning cluster of square-lattice site percolation at
  p_c = 0.592746 on a 2048² open lattice. Lattices are redrawn until the
  largest cluster spans top-to-bottom (1–5 draws each), 10 replicas.
  Expected D_f = 91/48 = 1.8958.
- CARPET: Sierpinski carpet, level 7 (2187²). D = ln 8/ln 3 = 1.8928.

**Reproducibility.** `SeedSequence(20261124).spawn(6)` → [BD2D, RAND2D, PERC2D,
CARPET, BD3D, RAND3D]. Each BD/RAND stream spawns per L and then per replica.
Everything is recorded in `data/metadata.json`. Raw outputs: `summary.csv`
(one row per replica), `box_counting.csv`, `pore_hist.csv` (per-replica
histograms), `correlation.csv`, `density_profile.csv`, and
`snapshot_bd2d_L*.npz` (replica-0 occupancy). Files prefixed `quick_` come
from the `--quick` smoke run.

## Validation

- Measures checked against brute force before the run: the periodic 2D and 3D
  sandbox sums against direct summation over every centre (exact match),
  vectorised pore bounding boxes against `scipy.ndimage.find_objects` (exact
  match), full lattices giving M(ℓ) = ℓ^d, and the carpet giving N = 8^k.
- **Known-fractal and random controls** (fitted D, mean ± SEM):

| control | measure, range | D measured | exact | deviation |
|---|---|---|---|---|
| Sierpinski carpet | box, ℓ = 3^k | 1.8928 | 1.8928 | exact (expected by construction) |
| Sierpinski carpet | box, generic ℓ grid [3, 729] | 1.8908 | 1.8928 | −0.1% |
| Sierpinski carpet | sandbox [3, 729] | 1.8875 | 1.8928 | −0.3% |
| percolation cluster | box [4, 128] | 1.8675 ± 0.0031 | 1.8958 | −1.5% |
| percolation cluster | sandbox [4, 128] | 1.8832 ± 0.0014 | 1.8958 | −0.7% |
| percolation cluster | sandbox [8, 128] | 1.8884 ± 0.0017 | 1.8958 | −0.4% |
| random 2D, L = 4096 window | sandbox [16, 1024] | 1.99933 ± 0.00001 | 2 | −0.03% |
| random 2D, L = 4096 window | box [16, 1024] | 2 (every box occupied for ℓ ≥ 6) | 2 | 0 |
| random 3D, L = 128 window | sandbox [8, 32] | 2.99706 ± 0.00005 | 3 | −0.1% |

  Both methods pick up D < 2 when it is present and return d for an
  uncorrelated medium. The validation passes (all within 1.5%).
  Box counting on the percolation cluster comes out low, as is usual at this
  size. The sandbox estimate is better.

## Results

### 1. The bulk is two-dimensional above a scale of about 10 sites (`fig_film_dimension.png` (b), `dimension_supplement.png`)

| system | D_box, ℓ ∈ [16, ℓ_max] | D_sandbox, ℓ ∈ [16, ℓ_max] | D_sandbox, top decade | ℓ_× box | ℓ_× sandbox | all boxes occupied for ℓ ≥ |
|---|---|---|---|---|---|---|
| BD L = 256 | 2.00000 | 1.9867 ± 0.0008 ([16, 48]) | same | 4.9 | 13.9 | 12 |
| BD L = 1024 | 2.00000 | 1.99366 ± 0.00011 ([16, 192]) | same | 6.9 | 13.9 | 16 |
| BD L = 4096 | 2.00000 | 1.99681 ± 0.00002 ([16, 1024]) | 1.99927 ± 0.00003 ([64, 1024]) | 6.9 | 13.9 | 24 |
| random, L = 4096 window | 2.00000 | 1.99933 ± 0.00001 | 1.99993 ± 0.00001 | 3.5 | 6.9 | 6 |
| BD 2+1D L = 64 | 3.00000 | 2.9702 ± 0.0010 ([8, 16]) | same | 3.5 | 9.8 | 6 |
| BD 2+1D L = 128 | 3.00000 | 2.9818 ± 0.0003 ([8, 32]) | same | 4.9 | 9.8 | 6 |
| random 3D, L = 128 | 3.00000 | 2.99706 ± 0.00005 | same | 3.5 | 6.9 | 4 |

(ℓ_× values are midpoints of consecutive box sizes, e.g. 13.9 = √(12·16).)

The BD sandbox local slope at L = 4096 rises steadily with ℓ:
1.43 (ℓ ≈ 1.4), 1.83 (4.9), 1.932 (9.8), 1.961 (13.9), 1.988 (27.7),
1.996 (55), 1.999 (111), and 2.000 for ℓ ≳ 300. It never settles on a plateau
below 2. A fractal would hold a constant slope D < 2 over decades, as the
percolation cluster and the carpet do in the same panel. The residual
2 − D_sandbox in the fits only reflects how slowly the curve approaches 2
from below (roughly ∝ 1/ℓ). It falls from 0.013 (ℓ ≤ 48) to 0.0007 (top
decade at L = 4096), and fits over larger windows sit closer to 2.

**At small ℓ the apparent D is well below 2:** 1.23 (box) and 1.43 (sandbox)
for the first octave. This is a lattice-scale effect of any porous medium and
not evidence of fractality. The uncorrelated control at the same density
shows the same dip (1.03 / 1.27) and reaches 2 about twice as fast. In BD the
crossover is pushed out to ℓ ≈ 7 (box) and ≈ 14 (sandbox) because its pores
are larger and elongated (Sec. 3). The pore/crossover scale is therefore
ℓ_× ≈ 7–14 lattice spacings in 1+1D and ≈ 5–10 in 2+1D.

Empty-box probability P_empty(ℓ), pooled. BD L = 4096: 2.5e-2 (ℓ = 4),
4.6e-4 (8), 7.1e-6 (12), 7.4e-7 (16), 0 (24). Random: 4.2e-5 (4), 0 (6).
The largest fully empty box grows slowly with window area (all boxes are
occupied from ℓ = 12, 16, 24 for L = 256, 1024, 4096). This is an
extreme-value effect of the largest pore (Sec. 3), not a scaling regime.

The two-point function confirms a short correlation length. G(1), G(2), G(3)
= 0.167, 0.059, 0.015 laterally and 0.354, 0.155, 0.068 vertically
(L = 4096). |G| < 0.01 from r = 4 laterally and r = 5 vertically, the same
for every L. The 2+1D film behaves alike (|G| < 0.01 from r = 4 laterally,
r = 3 vertically).

### 2. Bulk density (`density_profile_and_vs_L.png`)

| L | ρ, bulk window | lower / upper half of window | whole film N/(L⟨h⟩) |
|---|---|---|---|
| 256 | 0.4728 ± 0.0011 | 0.4748 / 0.4708 | 0.4792 |
| 1024 | 0.4704 ± 0.0004 | 0.4716 / 0.4692 | 0.4718 |
| 4096 | 0.4690 ± 0.0001 | 0.4698 / 0.4682 | 0.4694 |
| 2+1D, 64 | 0.3058 ± 0.0014 | 0.3075 / 0.3041 | 0.3115 |
| 2+1D, 128 | 0.3036 ± 0.0005 | 0.3047 / 0.3025 | 0.3069 |

The density is independent of L to within 1% but drifts slightly. The cause
is a function of height, not of L. The row density ρ(y) is the same curve for
every L (e.g. [128, 256): 0.4718 ± 0.0008 at L = 1024 and 0.4723 ± 0.0004 at
L = 4096). It decays from 0.596 on the substrate row to an asymptote, and
larger L simply puts the window higher up this curve. Fits to the log-binned
ρ(y), y ≥ 32, L = 4096:

| model | parameters | χ²/dof |
|---|---|---|
| ρ_∞ + A y^(−2/3) | ρ_∞ = 0.46752 ± 0.00011, A = 0.160 ± 0.006 | 0.87 |
| ρ_∞ + A y^(−q) | ρ_∞ = 0.46748 ± 0.00027, q = 0.66 ± 0.06 | 0.91 |
| A y^(−(2−D)) (fractal form, ρ → 0) | 2 − D = 0.0040 ± 0.0002 | 6.21 |

The density converges to **ρ_∞ = 0.4675 ± 0.0001**, a finite value that agrees
with exp5's 0.468 ± 0.002. The data reject the fractal form, and even that
form would give D = 1.996. The free exponent q = 0.66 ± 0.06 matches 2/3, the
finite-time correction to the growth velocity expected from KPZ scaling
(⟨h⟩ − v_∞t ∝ t^β, so dh/dt − v_∞ ∝ t^(β−1) = t^(−2/3); here density ≈ 1/velocity).
We note this as an observation and do not test it further.

2+1D: ρ_∞ = 0.2999 ± 0.0004 with q fixed at 2/3 (χ²/dof 0.99), or
0.2984 ± 0.0018 with q free (q = 0.53 ± 0.12). The fractal form gives
χ²/dof = 2.0. The 3D height range is short (y ≤ 360), so the fits separate
the models less sharply than in 2D. The 3D bulk density (≈0.30) is lower than
the ≈0.33 quoted in exp20 for thin films (θ = 6). That is the same height
transient: thin films are denser.

### 3. Pores have a finite size cutoff (`fig_film_dimension.png` (c), `pore_supplement.png`)

4-connected pores, pooled over replicas:

| system | ⟨s⟩ | ⟨s²⟩/⟨s⟩ | s* (tail fit, 1e-4 ≤ P ≤ 0.02) | largest pore (mean ± SEM) | tail extent scale, vertical / lateral | empty sites in edge-touching components |
|---|---|---|---|---|---|---|
| BD L = 256 | 12.4 | 129 | 131 | 681 ± 48 | 11.7 / 7.6 | 17.5% |
| BD L = 1024 | 14.0 | 177 | 209 | 1946 ± 93 | 16.8 / 9.6 | 4.2% |
| BD L = 4096 | 14.4 | 190 | 234 | 3245 ± 111 | 17.8 / 10.0 | 1.1% |
| random L = 256 | 8.6 | 109 | 121 | 591 ± 33 | 8.9 / 8.8 | 15.2% |
| random L = 1024 | 9.8 | 137 | 152 | 1325 ± 59 | 9.9 / 10.0 | 3.8% |
| random L = 4096 | 10.1 | 148 | 163 | 2002 ± 82 | 10.4 / 10.4 | 0.9% |

- **The distribution is L-independent once edge effects are small.**
  P(S ≥ s) at s = 10, 30, 100, 300 is 0.224 / 0.095 / 0.028 / 0.0052 at
  L = 1024 and 0.226 / 0.097 / 0.029 / 0.0057 at L = 4096. The L = 256 window
  (202 rows tall) loses large pores to edge exclusion. The remaining small
  drift of ⟨s²⟩/⟨s⟩ and s* with L is the same in the random control (+7.5% and
  +7.8% in ⟨s²⟩/⟨s⟩ from L = 1024 to 4096). That control has a finite cutoff
  for certain: its empty phase, at 0.531, is below the 4-connected threshold
  0.593. So the drift is a property of the estimator, not of BD.
- **The tail is cut off, not a power law.** The local log-log slope
  −d ln P / d ln s of the BD tail (L = 4096) steepens continuously:
  1.49 (s = 100–300), 2.55 (300–1000), 4.38 (1000–2000), 6.33 (2000–4000).
  A scale-free distribution would hold it constant. The exponential scale
  grows from 234 (mid tail) to 407 in the far tail (3e-7 ≤ P ≤ 1e-4); for the
  random control the values are 163 and 203. The largest pore grows by ×1.67
  for a 17× larger window (random: ×1.51), as expected from extreme-value
  statistics of a cut-off distribution. A power law with this growth would
  need a tail exponent τ − 1 ≈ 5.5, which is a cutoff in all but name.
- **BD pores are larger than random ones and elongated along the growth
  direction.** Mean extents are 4.45 (vertical) × 3.06 (lateral) against
  2.98 × 2.98 for random. The tail extent scale is 17.8 vs 10.0 sites. The
  largest pore in a window spans 227 sites (random: 135).
- **Growth closes pores.** With 8-connectivity, BD's empty space still forms
  closed pores: only 1.6% of empty sites lie in edge-touching components at
  L = 4096 (⟨s⟩ = 27, s* = 380). The uncorrelated control at the same density
  has an 8-connected empty network spanning the window (99.3% of empty sites
  in edge-touching components, i.e. in one percolating component). Each BD
  particle sticks laterally and seals the void beneath it.

### Bottom line

The 1+1D BD film is a porous two-dimensional solid, not a fractal. Above
about 10 lattice spacings every measure gives D = 2. Box counting is 2
exactly for ℓ ≥ 24. The sandbox gives 1.99927 ± 0.00003 over [64, 1024] and a
local slope of 2.000 for ℓ ≳ 300. The density converges to a finite
ρ_∞ = 0.4675 ± 0.0001, approached as y^(−2/3) from the substrate. Density
correlations die out within 4–5 sites, and pores have a finite size cutoff
(s* ≈ 200–400 sites, extents ≈ 18 × 10 sites). The same methods return 1.88–1.89
for a percolation cluster and a Sierpinski carpet. Below the pore scale the
apparent dimension is < 2 (1.2–1.4 at ℓ ≈ 1–2), as it is for any porous medium
including uncorrelated dilution. The 2+1D BD film is likewise three-dimensional
in bulk: D_box = 3 for ℓ ≥ 6, D_sandbox = 2.982 ± 0.0003 over [8, 32] and
rising (local slope 2.995 at ℓ ≈ 28), with ρ_∞ ≈ 0.30. Only the top surface is
self-affine (KPZ, exp3).

## Caveats

- **Box counting saturates trivially** in a dense-enough medium: once every
  box is occupied, D_box = d exactly, with zero variance. So the box-counting
  D = 2.00000 is a statement that no empty box of size ≥ 24 exists. The
  informative measures are the sandbox slope, the density profile, and the
  pore cutoff.
- The fitted sandbox D is slightly below d (by 0.0007–0.013 in 2D, 0.018 in
  3D) because the approach to d is slow. The 3D film at L = 128 only reaches
  ℓ_max = 32, so its fit sits in the approach region. The trend with L and
  with fit range is toward d in both dimensions.
- The bulk window excludes the substrate transient (y < 32) and the rough
  surface. Within it the density still drifts by about 0.3% (ρ(y) ∝ y^(−2/3)
  correction). This is a slow approach to a constant, not scale dependence.
- Pore statistics use minus-sampling (edge-touching pores dropped), which
  under-counts large pores in small windows (17% of empty sites at L = 256,
  1% at L = 4096). The L = 1024 vs 4096 comparison and the random control
  account for this. The reported s* depends on the tail window chosen
  (234 mid tail, 407 far tail). Quote it as a scale, not a precise number.
- Pore connectivity is 4-connected for the empty phase (the dual of the
  8-connected NNN spin lattice). 8-connected pores are larger (⟨s⟩ = 27 vs 14)
  but still finite.
- One aspect ratio (r = 0.5 in 2D, n_layers = L in 3D). Since the density
  depends on height y, not on L or r, other r give the same bulk up to the
  height window they cover.
- **Attribution note for the manuscript:** the 0.468 ± 0.002 bulk density is
  measured in exp5 (`percolation_check.py`, README "Part B"), not in exp3,
  which measured only interface widths. `manuscript/brief.md` (C1 and framing
  constraint 1) cites exp3. This experiment provides an independent value,
  ρ_∞ = 0.4675 ± 0.0001.

## Figures

- `figures/fig_film_dimension.png/.pdf`: main figure. (a) L = 256 film:
  particles blue, pores white, vacuum above the surface grey, bulk window
  dashed. (b) Local box-counting slope D(ℓ) for BD (L = 4096), random control,
  percolation cluster, carpet, plus the BD sandbox slope. (c) Pore-area CCDF
  (4-connected) for BD at three L and the random control, with the mid-tail
  exponential fit.
- `figures/density_profile_and_vs_L.png`: ρ(y) for all L with the
  ρ_∞ + A y^(−2/3) fit; bulk and whole-film density vs L.
- `figures/dimension_supplement.png`: box-counting slopes at all L, sandbox
  slopes with controls, 2+1D box and sandbox slopes.
- `figures/pore_supplement.png`: vertical vs lateral pore extents;
  8-connected pore areas.
- `figures/*_table.csv`: density, dimension and pore tables printed by the
  analysis. `analyze.log` holds the full printout.

## How to reproduce

```
python3 run_study.py --quick      # smoke test, ~1 s, writes data/quick_*
python3 run_study.py              # ~5 min on 6 workers, writes data/*
python3 analyze_and_plot.py       # reads data/ only, writes figures/, prints all numbers
```
