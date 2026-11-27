# Experiment 9: Clean rectangular strip control

## Question

Direct test of the correction made in exp7's README ("Theoretical
context"): does the same susceptibility-peak growth-exponent bending seen
in exp7's porous `r=0.2, 0.3, 0.5` data at `L=128->256->512` also show up
on a fully dense, non-disordered rectangular Ising strip of the same
shape? If yes, that confirms it's ordinary finite-size corrections-to-
scaling on the way to a real `T_c`, not a disorder/percolation-specific
effect. See the project notes on the dimensional crossover length and
`exp7_refined_crossover/README.md` for the full background.

## Method

- `r in {0.125, 0.2, 0.3, 0.5}`, `L in {128, 256, 512}`, 30 replicas each
  -- same grid as exp7, for direct comparison.
- **Dense, no ballistic deposition, no disorder** -- every site occupied.
  Each "replica" is an independent Swendsen-Wang thermal trajectory on the
  identical lattice (no quenched-disorder averaging needed here, unlike
  exp7 -- 30 kept anyway for exact methodological parity).
- **NN (nearest-neighbor) coupling only**, not NNN/8-neighbor like the
  disordered films -- deliberate trade: sacrifices an exact
  interaction-range match in exchange for an EXACT, closed-form ground
  truth to check convergence against: Onsager's solution,
  `T_c = 2J/(K ln(1+sqrt(2))) ~ 2.269185`, `gamma/nu=7/4`, `beta/nu=1/8`,
  `1/nu=1`.
- Boundary conditions: periodic laterally (`x`, matching every other
  experiment in this project), **open** in height (`y`, `Ly=round(r*L)`)
  -- same convention as the disordered films, not exp2's fully-periodic
  torus.
- Swendsen-Wang cluster dynamics (needed near a genuine `T_c` to avoid
  critical slowing down, same reasoning as exp2).
- `run_study.py`: coarse pass, `T` in `linspace(1.8, 2.8, 40)` (spacing
  0.0256) bracketing `T_c` -- ~2.5h wall time (360 units), affected by
  intermittent system contention along the way.
- `refine_peak_grid.py`: **follow-up, in progress as of this writeup.**
  The coarse grid badly under-resolves the susceptibility peak -- e.g.
  `r=0.5, L=512` jumps `chi=50.9 -> 1335 -> 432` across three *adjacent*
  grid points, meaning the true peak is far narrower than the grid
  spacing and the coarse `chi_max` is a severe underestimate (worse at
  larger `L`, since the true peak width shrinks as `L^(-1/nu)=L^-1` while
  the grid stays fixed). Fix: a per-`(r,L)` fine grid (81 points, spacing
  0.001, `T*_coarse +/- 0.04`) targeted at each combo's own peak.
  `chi_max`/growth-exponent conclusions below are deferred until this
  finishes.

## Results so far (from the coarse run)

### T_c(fit) matches the exact Onsager value for every r -- confirms the correction

| r | T_c(fit) | exact T_c | delta |
|---|---|---|---|
| 0.125 | 2.2623 | 2.269185 | -0.0069 |
| 0.2 | 2.2647 | 2.269185 | -0.0044 |
| 0.3 | 2.2755 | 2.269185 | +0.0063 |
| 0.5 | 2.2673 | 2.269185 | -0.0019 |

All four land within `0.007` of the exact bulk value, via the standard
`T*(L) = T_c + a/L` linear-in-`1/L` extrapolation -- direct confirmation
that this system (dense, any fixed `r`, `L->infinity`) converges to the
**same, genuine, nonzero** transition temperature regardless of `r`,
exactly as the corrected theory in exp7's README predicts. This number is
NOT sensitive to the coarse grid's peak-height resolution problem (it only
needs the peak *location*, which is much less demanding to resolve than
the peak *height*).

### Why does T*(L) approach T_c from *below*, not above?

Raw peak locations, all four `r`:

| r | T*(L=128) | T*(L=256) | T*(L=512) |
|---|---|---|---|
| 0.125 | 2.0822 | 2.1690 | 2.2189 |
| 0.2 | 2.1824 | 2.2225 | 2.2447 |
| 0.3 | 2.2246 | 2.2483 | 2.2636 |
| 0.5 | 2.2631 | 2.2668 | 2.2654 |

`T*(L)` increases monotonically toward `2.269` as `L` grows, for every
`r` -- the opposite direction from the commonly-cited textbook expectation
that finite-size pseudocritical temperatures decrease toward `T_c` as `L`
grows. That expectation is specifically calibrated to a system that is
**periodic in every direction** (like `exp2_2D_finite_size_scaling`'s
plain `L x L` torus): periodic wraparound adds a bit of "extra"
correlation that isn't present in the true infinite bulk, slightly
*enhancing* apparent order at finite size, so `T*(L) > T_c`, decreasing
toward `T_c` from above as `L->infinity` (the classic reference for this
sign is Ferdinand & Fisher, "Interfacial, Boundary, and Size Effects at
Critical Points," Phys. Rev. Lett. 23, 169 (1969), which derives it
explicitly for the 2D Ising torus).

This experiment, like every disordered-film experiment in this project,
is **periodic laterally but open in height** -- not fully periodic. Open/
free boundaries have the opposite effect: spins on the top/bottom rows
have fewer neighbors (no wraparound partner), so local coupling is weaker
there than in the bulk. This *suppresses* order near the free surfaces
relative to the fully-periodic case, pulling the apparent finite-size
`T_c` **down** -- `T*(L) < T_c`, increasing toward `T_c` from below as
`L->infinity`, exactly what's observed. The sign of the finite-size shift
is boundary-condition-dependent, not universal; Ferdinand & Fisher's own
paper already contrasts periodic vs. free boundaries and gets opposite
signs, and this is a standard topic in the surface-critical-phenomena
literature more broadly (e.g. K. Binder, "Critical Behaviour at
Surfaces," in Domb & Lebowitz, *Phase Transitions and Critical
Phenomena*, Vol. 8).

This also explains the `r`-dependence of how far below `T_c` each curve
starts: smaller `r` means a thinner film (`h=r*L` smaller relative to
`L`), so the two open free-surface layers make up a *larger fraction* of
the total height at any fixed `L` -- more of the system is "handicapped"
by the open boundary. That's exactly why `r=0.125` starts furthest below
`2.269` at `L=128` (`T*=2.082`) while `r=0.5` is already very close
(`T*=2.263`) -- smaller `r` has a bigger surface-to-volume penalty to
shrink away as `L` grows. This is independent, structural support for the
correction in exp7's README: all four `r` converge to the *same* `T_c`
from the *same* direction with an `r`-dependent rate governed by ordinary
boundary-condition finite-size corrections -- not evidence of anything
heading toward `T_c=0`.

## Growth exponents (fine-grid, resolved) -- confirms the theoretical correction decisively

`refine_peak_grid.py` finished (360 units, ~8.7h, badly slowed by
intermittent system contention along the way, not the computation
itself). Fine per-`(r,L)` grid: 81 points, spacing 0.001, `T*_coarse
+/- 0.04`.

| r | chi_max~L^(this) | L:128->256 local | L:256->512 local | T_c(fit) | delta from exact |
|---|---|---|---|---|---|
| 0.125 | 1.7027 | 1.698 | 1.708 | 2.2610 | -0.0082 |
| 0.2 | 1.7073 | 1.690 | 1.725 | 2.2666 | -0.0026 |
| 0.3 | 1.7408 | 1.738 | 1.744 | 2.2666 | -0.0026 |
| 0.5 | 1.7445 | 1.744 | 1.745 | 2.2695 | +0.0003 |

**The local exponent now increases toward the exact `gamma/nu=1.75` for
every single `r`** (see `figures/local_exponent_comparison.png`) -- the
exact opposite of the coarse grid's spurious downward bend. `r=0.5` is
already almost perfectly converged at `L=512` (`1.745` vs. `1.750`,
`T_c(fit)` matching the exact value to within `0.0003`); `r=0.125` is
further from convergence but unambiguously moving the right direction,
consistent with it having the largest surface-to-volume finite-size
correction (see the boundary-condition discussion above -- smaller `r`
means a proportionally bigger open-boundary penalty to shrink away as `L`
grows, so it needs more `L` to fully converge).

**This decisively confirms exp7's theoretical correction**: the bending
seen in exp7's porous system is generic finite-size-scaling
corrections-to-scaling on the way to a real, nonzero `T_c(r)` in the SAME
universality class as pure 2D Ising (`gamma/nu=7/4`) -- not a crossover
toward `T_c=0`. It also delivers an important, independent methodology
lesson: **exp7's porous-system exponents (measured on a 20-point grid
covering `T=0.02-3.0`, never designed to finely resolve a sharpening
peak) are likely suffering from the same under-resolution artifact**,
at least at `L=512` where exp7 also saw the exponent bend *downward*
(e.g. `r=0.5`: local exponent `1.194 -> 0.538`, the same qualitative
signature as this experiment's coarse-grid run before refinement). This
should be re-examined with an analogous fine per-`(r,L)` follow-up grid
on the porous system before trusting its `L=512` exponents at face value.
Flagged in the project notes on the dimensional crossover length and
`exp7_refined_crossover/README.md`.

## Future work

- **Apply the same fine-grid-refinement fix to exp7's porous data** --
  the under-resolution artifact identified and fixed here likely
  contaminates exp7's `L=512` growth exponents too (see above). This is
  probably higher priority than any new run.
- Push `L` further (`1024`?) for `r=0.125` specifically, to directly
  observe its local exponent closing the remaining gap to `1.75`.
- A full data collapse (all three exponents `1/nu`, `gamma/nu`,
  `beta/nu`, all fitted from this dataset) as an even stronger
  cross-check, mirroring Experiments 1--2's methodology.
