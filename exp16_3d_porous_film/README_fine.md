# Experiment 16 push: Fine-Grid Finite-Size Study (L=16,24,32,40)

**Purpose**: extend the first-pass scoping run (`run_study.py`,
`L={16,24}`, `README.md`) with two more `L` points and a per-`(r,L)` fine
T grid applied proactively (lesson from `exp9/10/14`), specifically to
test the Harris-criterion prediction stated in
the project notes on the Harris criterion in 3D before running: `T_c(r)` should converge
across `r` (mirrors `exp9`/`exp10`'s 2D finding), but the critical
exponents should NOT match `exp14`'s pure 3D Ising values, since
`alpha_3D~0.11>0` makes disorder Harris-relevant in 3D (unlike 2D's
marginal `alpha=0` case).

**Setup**: `r in {0.125, 0.5}`, `L in {16,24,32,40}`, 25 replicas,
per-`(r,L)` 41-point fine grid (window `+/-0.35` around a 2-point
linear-in-`1/L` extrapolation from the scoping run's own `L=16,24` peaks).
Total wall time: **2.83 hours** (10172s) -- much longer than the initial
33-minute estimate, which used isolated single-process sweep timing; real
throughput under 8-way parallel load degraded further over the run
(compounding thermal/contention effects, same pattern documented in
`exp5/7/10`'s multi-hour overruns). Estimate this kind of push
conservatively next time -- multiply isolated-timing estimates by at least
2-3x for sustained multi-hour 8-way parallel loads on this machine.

## Result 1: T_c(r) convergence -- suggestive, not yet confirmed

| r | T*(L=16) | T*(L=24) | T*(L=32) | T*(L=40) | T_c(fit) |
|---|---|---|---|---|---|
| 0.125 | 0.771 | 1.008 | 1.086 | 1.140 | 1.251 |
| 0.5   | 1.148 | 1.175 | 1.192 | 1.194 | 1.210 |

`r=0.5` is nearly saturated already (`T*(L)` barely moves `L=24->40`,
fit sits almost on the data). `r=0.125` is still climbing steeply -- its
`T=40` point sits `0.11` below its own fitted asymptote, meaning that
extrapolation is not yet trustworthy. The two fits (`1.251` vs `1.210`)
are closer than the raw `L=40` comparison (`1.140` vs `1.194`), consistent
with convergence, but `r=0.125` needs more `L` before this is confirmed
the way `exp9`/`exp10` confirmed it in 2D.

## Result 2: exponents -- partial evidence FOR the Harris prediction

`r=0.125`'s LOCAL (successive-`L`-pair) `gamma/nu` stabilizes clearly:
`1.937 (16->24) -> 1.718 (24->32) -> 1.717 (32->40)` -- the last two
values agree to 3 decimal places, a genuinely converged number, sitting
well below the pure 3D Ising value (`1.9635`, `exp14`). **This is real,
if preliminary, evidence supporting the Harris-criterion prediction**:
porosity is not just shifting `T_c`, it appears to be shifting the
critical exponent too, unlike the 2D case where `exp9`/`exp10`/`exp12`/
`exp13` found exponents stayed close to the pure value.

`r=0.5`'s local exponent is NOT yet stable: `2.047 -> 2.170 -> 1.857`,
non-monotonic, no clear convergence. Plausibly the same rare-outlier
percolating-cluster contamination the project notes on the dimensional crossover length
documented for the 2D porous system (inflates `chi_max` until it
self-averages away at larger `L`) -- consistent with `r=0.5`'s bigger,
denser film having more room for an anomalously large percolating cluster
at these `L`. Not resolved either way; would need larger `L` or more
replicas specifically for `r=0.5` to settle.

## Status

**Partial confirmation of the Harris-criterion prediction from
`r=0.125`'s stabilized local exponent (~1.72, below pure 3D's 1.964).**
`r=0.5` and the `T_c(r)`-convergence question both remain open, needing
more `L`. Not a final result -- treat `~1.72` as a promising first
number, not the confirmed disordered-universality-class exponent (would
want an independent cross-check, e.g. `beta/nu` from the magnetization
side, and/or a 5th `L` point, before citing it in the manuscript).

Figures: `figures/susceptibility_vs_T_fine.png`, `figures/Tc_r_convergence.png`,
`figures/local_exponent_vs_pure_3d.png`.

## Wrap-up (2026-08-17) -- closing this track for now

Two things are solid enough to state as this experiment's headline
results:

1. **T_c is unambiguously different from pure 3D Ising bulk.** Porous
   `T_c(r)` fits land around `1.2-1.25`, vs. `exp14`'s pure-lattice
   `4.5115` -- a >3.5x reduction from porosity/reduced connectivity, not
   a subtle effect. Not in question regardless of how the r-convergence
   or exponent questions resolve.
2. **Critical exponents need not match pure 3D Ising, and shouldn't be
   assumed to** -- per the Harris criterion (the project notes on the Harris criterion in 3D):
   3D Ising's `alpha~0.11>0` makes quenched disorder RELEVANT, unlike 2D's
   marginal `alpha=0` case where `exp9`-`exp13` found exponents largely
   preserved. `r=0.125`'s stabilized local `gamma/nu~1.72` (vs. pure
   `1.964`) is a first, genuine (if not fully cross-validated) piece of
   evidence for this.

**Deliberately NOT pursued further right now**: pinning down the porous
3D exponents precisely (resolving `r=0.5`, adding a 5th `L`, cross-
validating with `beta/nu`) is real, well-motivated future work, but not
the current priority -- attention is shifting to interface effects (3D
analog of `exp11`-`exp13`) instead. Revisit this track later if/when
precise porous-3D exponents become needed (e.g. for the manuscript's
universality-class discussion).
