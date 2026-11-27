# Experiment 16, 3D Step 3: Full 3D Porous Film (BD + Ising Combined)

**Purpose**: the actual 3D analog of this project's core system (`exp10`'s
2D porous film), combining `exp15`'s 3D ballistic-deposition growth rule
with `exp14`'s validated 3D NN Swendsen-Wang machinery, generalized to a
disordered lattice (voids from the growth process) the same way `exp11`
generalized `exp9`'s dense 2D code. First genuinely 3D version of this
project's central system: two periodic lateral directions + one open
height direction (a real slab), not the 2D work's one-periodic-direction
strip.

**Setup**: `r in {0.125, 0.5}`, `L in {16, 24}` (lateral size -- much
smaller than the 2D work's 16-512/128-512 since total system size here is
`O(r*L^3)`, not `O(r*L^2)`), 25 replicas, 34-point T grid (`0.2-3.5`,
spacing ~0.1). A quick single-replica coarse probe beforehand showed wild
replica-to-replica variance at fixed T (chi=18 vs. 61.8 at the same T,
different quenched geometries) -- the same rare-outlier percolating-cluster
contamination the project notes on the dimensional crossover length already documented
in 2D, now confirmed present in 3D too. Scoped with 25 replicas from the
start (not fewer) and a moderately fine, wide-range grid up front, rather
than trying to pin down a precise coarse center from unreliable
single-shot probes -- this is a first-pass scoping run, matching this
project's tiered-ladder approach, not a final peak-resolution study.

Also noted: the actual deposited film height overshoots `n_layers`
(`r*L`) by ~3-4x at these small `L` (e.g. `r=0.5, L=16`: `n_layers=8`,
`actual_height~29`), a bigger overshoot than the 2D work's ~2-2.3x --
plausibly related to `exp15`'s finding of unusually strong/slow-converging
growth statistics for this specific lateral-sticking rule in 2+1D. Doesn't
block this experiment (actual_height is measured post-hoc and used
directly, same convention as every 2D experiment), but worth keeping in
mind when interpreting "r" here as a nominal, not literal, aspect ratio at
small L.

## Result: genuine, growing interior susceptibility peaks at both r

| r | L | T* | chi_max |
|---|---|---|---|
| 0.125 | 16 | 0.900 | 23.0 +/- 1.0 |
| 0.125 | 24 | 1.000 | 44.5 +/- 2.8 |
| 0.5   | 16 | 1.100 | 44.6 +/- 5.0 |
| 0.5   | 24 | 1.200 | 98.3 +/- 5.5 |

Clean, unambiguous interior peaks (`figures/susceptibility_vs_T.png`) that
roughly double in height going `L=16->24` at both `r`, with `T*` also
shifting up with `L` -- the same qualitative "approaching `T_c(r)` from
below" signature seen throughout the 2D work (`exp7-10`). This is the
first time this project has seen transition-like behavior in a genuinely
3D (two-periodic-lateral-direction) porous film, not just the 2D strip.
`r=0.5`'s peak sits notably higher in both `T*` and `chi_max` than
`r=0.125`'s at matched `L` -- with only 2 `L` points per `r`, too early to
say whether they'll converge to a common `T_c` at large `L` (as the 2D
dense/porous cases did) or stay separated; needs a 3rd `L` point at
minimum before any finite-size extrapolation is meaningful.

## Status and next steps

First-pass scoping result only -- confirms the combined 3D machinery
produces genuine, growing critical behavior (not just noise), but does NOT
yet include: a finite-size-extrapolated `T_c(r)` (needs 3+ `L`), exponent
fits (`gamma/nu`, `beta/nu`), a T-grid fine enough to resolve the peak
shape precisely at larger `L` (same lesson as `exp9/10/14` -- worth
applying proactively next time rather than waiting to rediscover it a
4th time), or a comparison to the 2D porous film's `T_c(r)~1.28-1.31`
(interesting since 3D's peaks already sit in a similar `T` range despite
the added dimension and different, larger, disorder). All open for a
follow-up run once/if this becomes a priority.
