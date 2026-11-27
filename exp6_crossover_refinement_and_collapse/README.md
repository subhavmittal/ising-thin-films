# Experiment 6: Narrowing the crossover, pushing L, and a genuine data collapse

> **Addendum (2026-08-08, see "A correction" at the bottom): the "sharp
> boundary between `r=0.125` and `r=0.2`" conclusion below was overturned**
> by a follow-up high-replica check (`replica_check_r0125.py`,
> `replica_check_r0125_L512.py`). `r=0.125` turns out to have a real,
> fast-growing interior peak too (confirmed out to `L=512`, growth rate
> unchanged from `L=128->256` to `L=256->512`), just at larger `L` than
> this experiment's `L<=128`/5-replica setup could resolve. Read the main
> body for the methodology (still valid), but treat the "boundary between
> 0.125 and 0.2" framing as superseded -- see the addendum.

## Question

Experiment 5 found that the ballistic-deposition multilayer film crosses
from strip-like (no finite-T transition, `T_c=0`) to genuinely
transition-like behavior somewhere between aspect ratio `r=0.125` and
`r=0.5`, using susceptibility peak growth with `L` as the discriminating
signature. Its "Future work" section flagged three follow-ups, all tackled
here, plus a new request to plot magnetization (never plotted in exp5
despite being computed all along):

1. **Narrow the crossover boundary** with intermediate aspect ratios
   `r=0.2, 0.25, 0.3` between `0.125` and `0.5`.
2. **Push `L` higher** at fixed `r=0.5, 1, 2` (up to `L=256`) to check
   whether the susceptibility growth persists rather than saturating --
   exp5's own caveat is that a literal fixed-`r` thermodynamic-limit
   transition is guaranteed *not* to exist (strip theorem), so what exp5
   showed is only that the crossover length already exceeds `L=128` at
   `r>=0.5`.
3. **A genuine data collapse**, using `T_c(r)` and exponents extracted from
   this dataset (no closed-form theory exists for this disordered/porous
   medium), mirroring Experiments 1-2's methodology.
4. **Plot magnetization** `<|M|>` vs `T` -- the order parameter itself, not
   just its fluctuation (susceptibility) and the energy fluctuation
   (specific heat).

## Method

No changes to the physics or update rule from Experiment 5 -- reused
verbatim (`deposition_multilayer.py`, `ising_mc.py`, `sw_cluster.py` copied
unmodified): ballistic-deposition multilayer geometry, NNN (8-neighbor)
interactions, periodic BC laterally / open BC in height, Swendsen-Wang
updates (exp5 validated this against exact enumeration and documented a
genuine Metropolis equilibration failure it fixes -- see exp5's README; not
re-validated here since nothing about the mechanics changed).

- **Part A** (`study_refinement.py`): `r = 0.2, 0.25, 0.3`, `L = 16, 32, 64,
  128` (same grid as exp5, for direct comparability), `T` = 30
  linearly-spaced points in `[0.2, 10.0]` (same broad first-look grid exp5
  used, since it wasn't known a priori whether these intermediate `r`
  behave like `r=0.125`'s monotonic edge case or `r=0.5`'s interior peak),
  5 replicas, `EQ_SWEEPS=300, MEASURE_SWEEPS=1000`.
- **Part B** (`extend_L256.py`): `L=256` at `r = 0.5, 1, 2`, `T` narrowed to
  20 points in `[0.4, 3.0]` around exp5's already-fitted peak locations
  (`T_c(fit) = 1.33, 1.24, 1.16`) rather than repeating the full broad scan
  -- `N = r*L^2` reaches `131072` particles at `r=2, L=256` (4x exp5's
  largest point), so this keeps the added compute targeted.
- **Performance**: both scripts parallelize over independent `(r, L,
  replica)` units with a process pool (8 workers) -- each unit deposits one
  geometry and sweeps it across its full `T` grid, identical math to a
  serial loop, just spread over cores. This was a deliberate addition over
  exp5's serial script, needed to keep the `L=256` block (up to 4x the
  particle count of anything in exp5) tractable.
- Raw data: `data/raw_results_newr.csv` (part A), `data/raw_results_L256.csv`
  (part B), plus exp5's *unmodified* original results copied in as
  `data/raw_results_exp5_reference.csv` / `_lowT_r0125.csv` for `r=0.125,
  0.5, 1, 2` at `L=16..128` (reused, not recomputed -- direct continuity
  with exp5 rather than a fresh, inconsistent set of disorder realizations
  for those `r`). `analyze_and_plot.py` only reads this saved data.

## How to reproduce

```
python3 study_refinement.py    # part A, new intermediate r's (~4 min, 8 workers)
python3 extend_L256.py         # part B, L=256 extension (~3 hr -- see caveat below)
python3 extend_lowT_newr.py    # follow-up, r=0.2,0.25,0.3 down to T=0.02 (~1 min)
python3 analyze_and_plot.py    # writes all figures/*.png
```

`extend_lowT_newr.py` wasn't part of the original plan -- it was added after
`study_refinement.py`'s first pass came back with r=0.2, 0.25, 0.3 *all*
showing their susceptibility maximum at the T-grid boundary (same signature
as r=0.125's confirmed no-transition case), which needed the same low-T
check exp5 gave r=0.125 before it could be trusted (see "A second
peak-detection pitfall" below -- it turned out to be more subtle than a
repeat of exp5's exact pitfall).

## Results

### A second, more subtle peak-detection pitfall

Exp5's README already documents one peak-detection trap: a susceptibility
that's still rising at the coldest grid point has no *interior* maximum, so
naively `argmax`-ing the raw curve grabs the grid edge and can look like a
growing transition when it's actually `T_c=0` (the exact 1D chain's
signature). The first pass of `study_refinement.py` triggered exactly this
alarm for **all three** new aspect ratios (`r=0.2, 0.25, 0.3`) -- their
susceptibility maximum sat at the coldest grid point (`T=0.2`) for every `L`
tested, identical to `r=0.125`.

Extending `T` down to `0.02` (`extend_lowT_newr.py`, mirroring exp5's
`extend_r0125_lowT.py`) did **not** resolve it the way it did for `r=0.125`
-- the maximum stayed pinned to the new `T=0.02` edge. But plotting the full
curve (not just the naive argmax) told a different story: for `L=64` and
`L=128`, there is a **clear, statistically well-resolved local peak** around
`T~1.2-1.6` (e.g. `r=0.3, L=128`: `chi=148.2+/-38.7` at the peak vs.
`chi=4.6+/-2.6` at `T=0.02`) that is *smaller* than an even larger, but
wildly noisy, low-`T` value -- e.g. `r=0.25, L=32`: `chi=480+/-473` at
`T=0.02` (SEM is 98% of the mean). That low-`T` blow-up is genuine
quenched-disorder sampling noise, not a bug: only 5 replicas sample the
low-`T` regime where susceptibility is dominated by the largest percolating
cluster's size, which varies enormously between independent small
deposition geometries (exp5's README already flagged this same effect as
"a real and understood effect at these system sizes"). At small/cold system
sizes this noise can spuriously outrank a real, well-resolved interior
peak, fooling a naive global `argmax` into calling a genuine transition an
edge artifact.

**Fix** (`analyze_and_plot.py`'s `quadratic_peak`): two guards, both needed --
(1) restrict the search to `T>=0.5`, well below every confirmed genuine
peak location (`T*~1.1-1.5`) but above the pathological low-`T` region; (2)
even the `T=0.5` boundary point itself can be noisy enough to spuriously
outrank a real bump, so a candidate interior maximum only counts if its
1-sigma lower bound clears the boundary point's 1-sigma upper bound --
otherwise it's statistically indistinguishable from the noisy edge and
still treated as edge. This also caught a fossil false-positive at
`r=0.125, L=128` (a similar, non-significant wobble around `T~0.9`) that a
significance-blind version of the fix let through -- restored to the
correct "no interior peak" verdict once the check was added. A peak can
also be genuinely interior at larger `L` while still edge-flagged at
smaller `L` (it hasn't statistically separated from the noise floor yet) --
`peak_scaling_figure` and `fit_collapse_exponents` now fit growth exponents
using only the non-edge `L` values when at least two are available, rather
than distrusting the whole aspect ratio just because its smallest `L` isn't
resolved yet.

### The crossover is narrower than exp5 could show

With the corrected peak-finder, **`r=0.2` already shows a genuine, growing
interior susceptibility peak** -- `chi_max ~ L^1.11` using its two clean
points (`L=64, 128`; `L=16, 32` aren't yet statistically resolved at this
`r`). `r=0.25` and `r=0.3` do too (`L^0.81`, `L^1.45`, respectively, same
two-clean-point caveat). Only `r=0.125` shows **no** interior peak at any
`L`, confirmed down to `T=0.02`.

| `r` | susceptibility `chi_max ~ L^(...)` | clean `L` used | interior peak? |
|---|---|---|---|
| 0.125 | -- | none | **no**, monotonic to `T=0.02` (matches exact 1D chain) |
| 0.2 | `+1.11` | 64, 128 | **yes** |
| 0.25 | `+0.81` | 64, 128 | **yes** |
| 0.3 | `+1.45` | 64, 128 | **yes** |
| 0.5 | `+1.22` | 32, 64, 128 | **yes** |
| 1 | `+1.72` | 16, 32, 64, 128 | **yes** |
| 2 | `+1.54` | 16, 32, 64, 128 | **yes** |

**The crossover from strip-like to transition-like behavior happens between
`r=0.125` and `r=0.2`**, not gradually across the whole `0.125-0.5` bracket
exp5 could only bracket loosely. This is a real revision of exp5's picture,
not just a refinement -- exp5's own data never ruled out a transition
already being present as low as `r=0.2`; it simply hadn't been tested.
Specific heat stays flat at every `r` (`C_max` exponents `+0.007` to
`+0.10`, no trend), exactly as in exp5 -- still not tracking a genuine
transition anywhere in this dataset. See `figures/crossover_summary_refined.png`.

The `r=0.2-0.3` exponents (2 clean `L` points each) should be read as
indicative, not precise -- a 2-point log-log "fit" has no residual degrees
of freedom. What's solid is the qualitative verdict (genuine interior peak,
present and growing) at each of them; the exact exponent value would need
more replicas or an `L=256` extension at these `r` too to pin down properly
(see Future work).

### Part B: does the susceptibility growth persist past `L=128`?

Using the same edge-aware fitting, adding `L=256`:

| `r` | `chi_max~L^(...)`, `L<=128` | `chi_max~L^(...)`, `L<=256` | delta |
|---|---|---|---|
| 0.5 | `+1.22` (3 pts) | `+1.55` (4 pts) | `+0.33` |
| 1 | `+1.72` | `+1.69` | `-0.03` |
| 2 | `+1.54` | `+1.52` | `-0.02` |

`r=1` and `r=2` barely move (well within fit noise) -- growth is clearly
persisting past `L=128`, no hint of the crossover length being approached
yet. `r=0.5` actually *strengthens* rather than saturating (its `L=256`
point sits above the `L<=128` extrapolation) -- consistent with `r=0.5`
being closer to the crossover boundary and still building up its
correlation length faster than the smaller `L` suggested. None of the three
show the downward bend that would signal saturation. See
`figures/l256_saturation_check.png`.

### Magnetization

`<|M|>` vs `T` (`figures/magnetization_vs_T_r*.png`) makes the crossover
visible in the order parameter directly, not just its fluctuations: at
`r=0.125` the decay from the fully-ordered state is broad and barely
sharpens between `L=16` and `L=128`; at `r=1` (and `r=2`) it visibly steepens
into an increasingly sharp drop around `T~1.2-1.5` as `L` grows -- finite-size
rounding of what becomes a true discontinuity as `L->infinity`, the textbook
order-parameter signature of an approaching genuine transition.

### Data collapse

Exponents (`1/nu`, `gamma/nu`, `beta/nu`) are fit from this dataset itself
(no closed-form theory exists for this disordered medium) using only the
statistically-clean `L` points identified above, then applied to *every*
available `L` for that `r` in the collapse plot -- including `L=256` for
`r=0.5,1,2`, which had no part in fitting the exponents, making it a
genuine out-of-sample check.

| `r` | `T_c` | `1/nu` | `gamma/nu` | `beta/nu` |
|---|---|---|---|---|
| 0.2 | 1.389 | 1.00 | 1.11 | 0.036 |
| 0.25 | 1.827 | 1.00 | 0.81 | 0.449 |
| 0.3 | 1.052 | 1.00 | 1.45 | 0.110 |
| 0.5 | 1.161 | 0.63 | 1.22 | 0.003 |
| 1 | 1.243 | 1.00 | 1.72 | 0.041 |
| 2 | 1.171 | 0.24 | 1.54 | 0.001 |

`r=1` gives by far the cleanest collapse (`figures/data_collapse_r1.png`) --
magnetization collapses tightly across all 5 `L` (16 through 256, the latter
entirely out-of-sample), and `gamma/nu=1.72`, `1/nu=1.00` land close to the
exact 2D Onsager values (`7/4=1.75`, `1`) that exp2 already confirmed apply
to the *dense* 2D Ising model -- suggestive that the porous medium's global
critical behavior may still sit in the 2D Ising universality class
asymptotically, though `beta/nu` (`0.041` vs. Onsager's `0.125`) doesn't
match as well, likely reflecting that it's fit from a single interpolated
`M(T_c)` value per `L` rather than a genuine peak-region fit, and is
correspondingly the noisiest of the three exponents throughout this table.
`r=0.2-0.5`'s collapses (`figures/data_collapse_r{0.2,0.25,0.3,0.5}.png`)
are visibly looser -- susceptibility peaks don't align in height as well,
and only 2-3 clean `L` points constrain each fit -- consistent with these
aspect ratios sitting closer to the crossover boundary where finite-size
corrections to scaling are largest and least converged at these `L`. `r=2`'s
susceptibility collapse aligns well in peak location but `1/nu=0.24` is an
outlier low value, likely an artifact of `r=2`'s peak *location* barely
drifting with `L` (`T*` values cluster tightly around `1.16-1.25` across all
5 `L`, so the `log|T*-T_c|` vs. `log L` fit that extracts `1/nu` is dividing
by an already-small, noise-dominated quantity) rather than a real
universality-class difference -- the `gamma/nu=1.54` and clean peak-location
alignment are the more trustworthy signal here.

## Bottom line

1. **The crossover boundary is narrower than exp5 could show**: strip-like
   (`T_c=0`) at `r=0.125`, genuinely transition-like already at `r=0.2` --
   not spread gradually across `0.125-0.5`.
2. **The susceptibility growth at `r=0.5, 1, 2` persists past `L=128`**, up
   to `L=256` -- no sign of the crossover length being approached at these
   sizes; `r=0.5` if anything strengthens.
3. **Data collapse works best deep inside the transition-like region**
   (`r=1`'s magnetization collapse is excellent, exponents land near the
   dense-2D-Ising values), and gets progressively noisier approaching the
   crossover boundary from above -- itself a consistency check, since a
   marginal aspect ratio should show exactly this kind of poorly-converged
   finite-size scaling at modest `L`.
4. **Magnetization** now confirms the crossover in the order parameter
   directly: broad, `L`-insensitive decay at `r=0.125` vs. an increasingly
   sharp drop with growing `L` at `r=1, 2`.

## Future work

- Narrow the boundary further: intermediate `r` between `0.125` and `0.2`
  (e.g. `0.15, 0.175`), now that it's known to sit in this tighter window.
- An `L=256` extension at `r=0.2-0.3` (paralleling Part B) would firm up
  their currently 2-clean-point exponent estimates.
- More replicas (10-20 instead of 5) at the smaller `L` would likely resolve
  today's edge-flagged `L=16, 32` points into genuine (if weak) interior
  peaks, rather than needing to exclude them from the fits.
- `beta/nu`'s comparatively poor showing (vs. `gamma/nu`, `1/nu`) suggests it
  would benefit from being extracted the same way as the susceptibility
  exponent -- an actual `M`-based peak/inflection quantity fit across `T`,
  rather than a single interpolated value at `T_c(fit)`.

## A correction: the r=0.125 boundary claim was wrong

The "Future work" item above ("narrow the boundary between 0.125 and 0.2")
was itself based on a false premise, caught by a direct follow-up
(`replica_check_r0125.py`, then `replica_check_r0125_L512.py`): `r=0.125,
L=128` had shown a non-significant susceptibility wobble near `T~0.9` in
the main run above (5 replicas, `chi=157+/-50`, too imprecise to separate
from the noisy low-T region). Re-running `r=0.125` at `L=128, 256, 512`
with 30 replicas instead of 5 resolved it cleanly (peak heights below are
`quadratic_peak`'s sub-grid-refined values, i.e. the same quantity plotted
in `figures/r0125_replica_check_peak_scaling.png` and used for the
growth-exponent fit -- slightly more conservative than the raw grid-point
maxima quoted when this was first found):

| `L` | peak `T*` | `chi_max` (30 replicas, refined) | vs. 5-replica estimate |
|---|---|---|---|
| 64 | -- | no peak, clean monotonic decrease | (unchanged, still no peak) |
| 128 | 0.98 | `122.4` (raw grid max `126.9+/-8.6`, SNR~15) | `157+/-50` (not significant) |
| 256 | 1.21 | `348.2` (raw grid max `438.6+/-19.8`, SNR~22) | (never tested at 5 replicas) |
| 512 | 1.22 | `987.2` (raw grid max, SNR~20+) | (never tested at 5 replicas) |

**`r=0.125` has a real, fast-growing interior peak, confirmed out to
`L=512`**: `chi_max ~ L^1.51` using all three points, and critically the
growth rate barely moves between the first half of the range and the
second -- `L^1.51` fit on `L<=256` vs. `L^1.51` fit on `L<=512`
(`figures/r0125_L512_growth_check.png`, delta `-0.003`, i.e. noise-level).
This is not a fluke 2-point coincidence; it's a stable, confirmed growth
rate, in the same range as `r=0.5`'s `L^1.22-1.55` and comparable to `r=1`
(`1.72`) and `r=2` (`1.54`). **`r=0.125` was never qualitatively different
from `r=0.2` and up**; its dimensional-crossover length `L*(r)` (see
the project notes on the dimensional crossover length in project memory) is simply
larger, sitting somewhere below `L=128`, and this experiment's
`L<=128`/5-replica setup didn't have the resolving power to see it.
**There is likely no genuine "boundary" `r_c` in the range tested at all --
`L*(r)` probably just grows smoothly (steeply) as `r` decreases**, and the
apparent sharp cutoff at `r=0.125` in this document's main results
(`figures/crossover_summary_refined.png`'s orange `X`) was an artifact of
insufficient `L` and insufficient replicas, not a real qualitative
difference in the underlying physics -- the same figure now overlays the
corrected point (red star) sitting right in line with the rest.

A second, unplanned finding from the same check: the low-`T` "divergence"
this whole document attributed to (noisy) `T_c=0` physics **collapsed 288x**
going from `L=128` (`chi=1225+/-553` at `T=0.02`) to `L=256`
(`chi=4.3+/-1.8`), and stayed small at `L=512` (`figures/r0125_replica_check_
susceptibility_vs_T.png` shows all three `L` overlaid). A genuine `T->0`
divergence should grow or at worst saturate with `L`, never fall off a
cliff -- this is much better explained as a rare-outlier statistical
artifact (a small fraction of quenched geometries occasionally forming one
anomalously large percolating cluster with near-deterministic flip
dynamics, producing a spuriously huge susceptibility reading) that becomes
rarer as `L` grows and the system self-averages over more independent
regions. The low-`T` region was noise all along, confirming (for a
different reason than originally known) that excluding it via `T_min` in
`quadratic_peak` was the right call.

**Practical lesson for every future `r` or `L` choice in this project**: a
"no interior peak" verdict is only as strong as the `L` range and replica
count behind it. Report it as "no signature detected up to `L=X` with
`N=Y` replicas," not as a qualitative fact about that aspect ratio -- see
the project notes on the dimensional crossover length for the full writeup.
