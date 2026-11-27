# Experiment 19: 2D fixed-height crossover (h independent of L)

## Motivating question

Every prior aspect-ratio experiment (exp5-exp10) scaled film height with
lateral size, `h = r*L`, and found that this joint limit produces a genuine,
nonzero `T_c(r)` as `L -> infinity` (the "L\*(r) crossover length"
framework, see the project notes on the dimensional crossover length). Separately,
exp4 (single ballistic monolayer, `h~1`, held FIXED while `L` scanned from
16 to 512) found no transition at all -- flat susceptibility-peak growth
exponent across the entire range.

exp4's result is not surprising on its own: at any FIXED finite height,
this project's geometry (periodic laterally, open in height) is exactly
the strip-theorem setup, which rigorously forbids a genuine transition as
`L -> infinity`, independent of disorder. The question this experiment
asks is what happens at a fixed height *larger* than exp4's near-monolayer
case, e.g. `h_nominal = 2..10`: does a transient, apparent-2D-like
susceptibility peak appear at intermediate `L` (mimicking a real
transition, the same "regime 2" already seen throughout the `r`-fixed
work) before an eventual turnover -- and does the onset of that turnover
track geometric percolation, the way exp18 found for the (genuinely
different, NOT strip-theorem-covered) 3D fixed-thickness case?

## Step 0: percolation check (done)

`percolation_check_fixed_height.py` builds the *exact* NNN exchange-bond
graph (same edge set as `sw_cluster.py`: right periodic-in-x, down/
down-left/down-right open-in-y) for fixed `h_nominal in {2,3,4,6,8,10}`
across `L in {32,64,128,256,512}`, 50 replicas, and measures the giant
connected component's fraction of occupied sites.

**Result: giant fraction decays toward 0 as L grows at every single h
tested**, confirming this quasi-1D geometry (one periodic direction, fixed
finite width) can never sustain a genuine percolating cluster at any fixed
h -- the same transfer-matrix/Borel-Cantelli argument behind the Ising
strip theorem applies equally to percolation itself (a "cut" -- an empty
cross-section slice blocking the periodic direction -- has some fixed
positive probability per unit length at any fixed h, so infinitely many
occur almost surely as L -> infinity). This is a clean, independent,
purely-geometric reconfirmation of the strip theorem's conclusion, and it
crucially differs from exp18's 3D fixed-thickness geometry (periodic in
BOTH lateral directions -- a genuine 2D cross-section, NOT covered by the
theorem, which is why exp18 could find a real percolation-driven critical
thickness).

The DECAY RATE, however, varies enormously with h:

| h_nominal | giant_frac(L=32) | giant_frac(L=512) |
|---|---|---|
| 2  | 0.43 | 0.05 |
| 3  | 0.57 | 0.08 |
| 4  | 0.73 | 0.11 |
| 6  | 0.84 | 0.15 |
| 8  | 0.97 | 0.23 |
| 10 | 0.98 | 0.37 |

The local decay exponent (giant_frac ~ L^-gamma between successive L)
climbs with L at every h (accelerating decay, not a clean power law),
consistent with an exponential cutoff `xi_perc(h)` rather than a genuine
percolation transition -- and `xi_perc(h)` clearly grows fast with h
(h=2's decay is already steep by L=64-128; h=10's only starts
accelerating past L=256-512), qualitatively consistent with this
project's existing note that a fixed-height strip's internal correlation
length should grow roughly exponentially with height
(the project notes on the dimensional crossover length).

Also notable: `mean_height` (typical column height, `h_array.mean()`) is
essentially flat with L at fixed h_nominal (e.g. h=8: 14.00-14.15 across
L=64-512), but `actual_height` (the bounding-box max, which sets the grid
the MC/SW code actually runs on) grows slowly with L (e.g. h_nominal=2:
5.7 at L=32 -> 9.0 at L=1024) -- an extreme-value/order-statistics effect
of sampling more independent growth columns, not a genuine bulk height
increase. `actual_height`/`mean_height` are both recorded per unit in
Step 1's raw data.

## Step 1: coarse MC pilot (done)

`run_study.py`: same NNN + Swendsen-Wang engine as exp5-exp10, unchanged.
`h_nominal in {2,3,...,10}` fixed (not scaled with L), `L in
{16,32,64,128,256}`, 30 replicas (per this project's established lesson
that low replica counts previously produced a false "no transition"
verdict at r=0.125 -- see the project notes on the dimensional crossover length), 30
coarse T points (dense near the known Curie-tail region + broad linear
coverage, same design as exp7's original grid). Deliberately capped at
`L=256` for this first pass (cheap: benchmarked at ~20-30 min wall time
with 8 workers) rather than immediately pushing to 512+, mirroring this
project's staged methodology (coarse pilot -> targeted refinement, not
one big expensive run up front).

Planned Step 2 (pending Step 1 results): per-(h,L) fine T-grid refinement
around each combo's coarse peak estimate, proactively applying the
exp9/exp10/exp14 lesson (a coarse grid under-resolves the sharpening
susceptibility peak at larger L, producing a spurious downward-bending
exponent that looks like -- but isn't -- genuine saturation) rather than
rediscovering it a fourth time. Only then will any turnover in the local
growth exponent be trustworthy enough to compare against Step 0's
percolation cutoff length.

## Step 1 results (analysis corrected 2026-10-05)

Run completed 2026-08-21 (1350 units, ~18.6 h, 8 workers; 40,500 rows in
`data/raw_results_study19.csv`). Analysis: `analyze_and_plot.py`.

### Correction to the first-pass analysis

The first-pass peak finder took a plain argmax of chi(T) over T >= 0.35. For
34/45 (h,L) combos it returned T* = 0.400 exactly -- the first grid point
inside the search window -- because chi rises monotonically toward low T.
Those "peaks" were window-edge values (the exp5 grid-edge pitfall), so the
first-pass chi_max-vs-L plot, its local gamma/nu values and the
chi-vs-percolation overlay (now deleted) measured chi(T=0.4, L), not a
susceptibility peak. They should not be used.

### Finding 1: the low-T rise is a frozen-cluster Curie law

`chi*T` is flat from T = 0.02 to 0.30 for every (h,L) (relative spread
<= 5% for all combos except four small-L, h >= 8 ones where chi*T < 1 and
noise dominates, worst 16%). This is a pure Curie law: below T ~ 0.4 every
connected piece of the film is fully ordered and flips as a rigid
superspin. Since chi = (<M^2> - <|M|>^2)/(N T), the frozen-regime value
`chi*T/N` is a purely geometric **fragmentation measure**: ~0 for one
connected piece (h=10, L=16: chi*T = 0.4), 0.25 for two equal pieces, and
~(1-2/pi)/k for k equal independent pieces.

**`chi*T/N` vs Step 0's giant-component fraction collapses onto a single
curve for all h** (`figures/frozen_chiT_vs_percolation.png`, right panel).
It rises from ~0 at giant fraction ~1, peaks at ~0.08 for giant fraction
~0.4-0.65, then falls as the strip shatters into many pieces. The
low-temperature magnetic response at fixed h is therefore set entirely by
the percolation geometry, not by h directly -- an MC-side confirmation of
Step 0. (Step 0 and Step 1 use independent geometry seeds, so this is a
comparison of ensemble averages, not realisation-by-realisation.)

### Finding 2: transient interior peaks exist only at small L

Interior local maxima of chi(T) at T >= 0.5, counted as **resolved** only
if the peak's 1-sigma lower bound clears the 1-sigma upper bound of the
dip separating it from the Curie tail (exp6 guard):

| h | L=16 | L=32 | L=64 | L>=128 |
|---|---|---|---|---|
| 2-4 | none | none | none | none |
| 5 | none | marginal (T~0.93) | none | none |
| 6 | marginal (T~1.37) | marginal (T~0.66) | none | none |
| 7 | **T*=1.48, chi=4.5+/-0.3** | marginal (T~0.88) | none | none |
| 8 | **T*=1.26, chi=5.8+/-0.6** | marginal (T~0.75) | none | none |
| 9 | **T*=1.48, chi=5.1+/-0.4** | **T*=1.19, chi=13.5+/-1.5** | marginal (T~0.77, 46.7+/-5.3) | none |
| 10 | **T*=1.52, chi=5.9+/-0.5** | **T*=1.32, chi=14.0+/-1.1** | marginal (T~0.99, 42.6+/-4.0) | none |

Where resolved, the peak grows with L (gamma/nu_local = 1.41 for h=9 and
1.26 for h=10 between L=16 and 32) and drifts to lower T. That is the
"transient apparent transition" this experiment predicted. By L = 64 it
is only marginally separated from the Curie tail, and at L >= 128 no
interior maximum survives at any h. The bottom row of
`figures/susceptibility_vs_T_all_h.png` shows the same thing as a hump
in chi*T that shrinks into a monotone decay at large L.

**What this grid cannot decide:** whether the peak genuinely disappears at
large L (strip-theorem regime 3 setting in) or is still present but buried
under the growing frozen-cluster tail. The T spacing (~0.11) is too coarse
around T ~ 0.6-1.0, where the L=64 peaks sit and larger-L peaks would be.

### Figures

- `susceptibility_vs_T_all_h.png` -- chi (top) and chi*T (bottom) vs T, all h and L; shaded = frozen regime, stars = resolved interior peaks
- `frozen_chiT_vs_percolation.png` -- frozen chi*T/N vs L, and vs Step 0 giant fraction (the collapse)
- `chi_max_vs_L_by_h.png` -- resolved interior peak height and location vs L
- `local_exponent_vs_L_by_h.png` -- growth exponent between resolved consecutive peaks only

## Status

Step 0 and Step 1 done; Step 1 analysis corrected (see above). Next (not
yet run): Step 2 fine T grids over ~0.5-1.6 for h >= 6, L = 64-256+, to
decide whether the interior peak turns over or is masked by the Curie tail.
Separating the two may need an observable that excludes the frozen
inter-piece contribution (e.g. susceptibility of the largest cluster only).
