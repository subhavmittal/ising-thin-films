# Experiment 18: Fixed-Thickness T_c(h), Dense vs. Porous 3D

**Purpose**: unlike every prior experiment's `r=height/L` aspect-ratio
family (which converges to a thickness-INDEPENDENT bulk T_c), this fixes
an absolute integer height `h` and grows only the lateral `L` -- the
actual geometry real thin-film Curie-temperature literature
(`T_c(t)=T_c(bulk)(1-t0/t)^lambda`) measures, and the first direct test
in this project of whether a genuine critical thickness exists. See
conversation for full motivation and the mechanism distinction (this
tests the equilibrium open-boundary-penalty mechanism only, not
superparamagnetic/kinetic blocking).

**Setup**: `L=32` (single L per h, first-pass scoping), 20 replicas,
`EQ=300/MEASURE=800`. Dense: `h in {1,2,4,8,16}` (exact, no roughness).
Porous: `h_nominal in {1,2,3,4,6,8,12,16}` fed as `n_layers` to the BD
rule. Total wall time: dense 773s (~13min), porous 2882s (~48min).

**Important correction made mid-experiment**: initially logged
`actual_height = h.max()` (the single tallest column) as the porous
thickness label -- wrong, since it's dominated by roughness outliers, not
representative of typical thickness. Fixed via `recover_mean_height.py`,
which replays the exact same geometry seeds (no MC rerun needed) to
recover `mean_height = h.mean()` per `(h_nominal, replica)`. All porous
analysis below uses `mean_height`, not `actual_height`. Also found
`mean_height` itself substantially exceeds `h_nominal` at larger
thickness (e.g. `h_nominal=16` -> `mean_height~47.5`) -- a real
consequence of the lateral-sticking rule (a late-arriving particle jumps
straight up to match already-tall neighbors, not just +1), consistent
with `exp15`'s documented strong lateral-correlation effects for this
rule.

## Result 1: Dense case -- confirmed prediction, no critical thickness

`T_c(h)` rises smoothly and monotonically: `2.35 (h=1) -> 3.26 -> 3.89 ->
4.31 -> 4.45 (h=16)`, from just above the exact 2D Onsager value
(`2.269` -- `h=1` here IS the ordinary 2D torus, no y-bonds when `Ly=1`,
finite-L peak sits above T_c as expected for periodic-BC finite-size
scaling) toward `exp14`'s pure 3D bulk (`4.5115`). **Never approaches
zero -- confirms the predicted "no true critical thickness for the clean
case."** The real-material "ferromagnetic only above critical thickness"
phenomenon is not explained by this mechanism alone in the disorder-free
limit.

## Result 2: Porous case -- a genuine critical thickness, resolved to a narrow window

With proper 20-replica statistics (learned from this project's own
history of noisy small-replica false negatives):

| h_nominal | mean_height | T* | chi_max | interior peak? |
|---|---|---|---|---|
| 1 | 1.35 | (grid edge, T=0.1) | 197 | **NO** -- pure Curie-tail |
| 2 | 3.51 | 0.783 | 90.0 | YES |
| 3 | 6.15 | 0.993 | 72.3 | YES |
| 4 | 9.06 | 1.097 | 82.9 | YES |
| 6 | 15.11 | 1.150 | 89.1 | YES |
| 8 | 21.49 | 1.202 | 93.4 | YES |
| 12 | 34.16 | 1.202 | 145.1 | YES |
| 16 | 47.55 | 1.202 | 195.4 | YES (plateaued at grid resolution) |

`h_nominal=1`'s susceptibility is monotonically decreasing across the
entire tested range (`T=0.1-2.2`), confirmed via log-log slope on the
low-T points: **`-1.049`**, i.e. essentially exact Curie's law
(`chi~C/T`) -- the same non-critical paramagnetic-defect-spin signature
documented elsewhere in this project (`exp6`/`exp7`), NOT evidence of a
transition hiding below the grid. `h_nominal=2` already shows a clean,
unambiguous interior peak, clearly separated from `h_nominal=3,4`'s peaks
(`figures/porous_onset_curves.png`).

**This pins a genuine critical thickness to a narrow window: between
`mean_height~1.35` (no transition) and `mean_height~3.5` (clear
transition).** `T*(h)` then rises smoothly from `0.78` toward `~1.20`,
plateauing near `exp16`'s established porous-bulk estimate (`~1.25`) by
`mean_height~21+`.

## Interpretation

The contrast with the dense case is the headline result: **the clean
film shows no critical thickness at all, while the porous film shows a
real one.**

**Mechanism CONFIRMED directly (`percolation_check_3d.py`), not just
inferred from the T_c(h) shape.** Geometric (spin-independent) NN
connectivity check -- periodic lateral (x,z, matching the actual
simulation's boundary conditions), open height -- on the exact same
quenched geometries the MC run used:

| h_nominal | mean_height | giant-cluster fraction (mean) | (min across replicas) |
|---|---|---|---|
| 1 | 1.35 | **17.4%** | 5.1% |
| 2 | 3.51 | **92.6%** | 76.9% |
| 3 | 6.15 | 96.9% | 92.0% |
| 4-16 | 9-47.5 | 98-99.5% | 96.6%+ |

At `h_nominal=1` the film is geometrically FRAGMENTED -- only ~17% of
particles belong to a single connected cluster (as low as 5% in some
replicas) -- meaning the majority of the film cannot participate in a
spanning ordered state at ANY temperature, regardless of the Ising
coupling. At `h_nominal=2` this jumps to ~93% essentially-fully-connected.
**The percolation transition happens in the exact same window as the
susceptibility transition** (fragmented + no peak at `mean_height=1.35`;
essentially fully connected + clean peak at `mean_height=3.51`) --
direct, mechanistic confirmation that percolation failure, not just
ordinary surface-penalty softening, is what produces the porous film's
critical thickness.

## Next steps (not done this pass)

- Narrower `h_nominal` resolution between 1 and 2 (impossible with
  integer `n_layers`, but could adjust deposition parameters, e.g. sub-
  layer fractional attempts) to pin the percolation/transition threshold
  more precisely.
- L-convergence check (only L=32 used here) to confirm the critical-
  thickness window isn't an L=32-specific finite-size artifact.
- Per-replica correlation between giant-cluster fraction and measured
  susceptibility (done here only at the aggregate/mean level per h).
