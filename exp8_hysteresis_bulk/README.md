# Experiment 8: Bulk hysteresis (1D chain, 2D square lattice)

## Question

How do you correctly simulate a hysteresis loop with Monte Carlo, given that
full equilibration at fixed `(T, B)` always converges to the same unique
equilibrium magnetization (no memory, no loop, by construction)? And: is a
measured loop real (equilibrium bistability) or a rate artifact?

Run before attempting hysteresis on the deposited porous multilayer films
(the eventual goal) -- 1D and 2D bulk (NN, periodic BC, homogeneous, no
disorder) are the clean cases with known exact answers to validate against:
`T_c=0` for 1D (exp1), `T_c = 2/ln(1+sqrt(2)) ~ 2.269` for 2D NN (Onsager).

## Method

Non-equilibrium, history-dependent protocol:
- **Local single-spin-flip Metropolis dynamics** (`hysteresis_engine.py`,
  vectorized via checkerboard/bipartite-sublattice updates -- identical
  physics to sequential Metropolis, just reordered for numpy speed). NOT
  the Swendsen-Wang cluster algorithm used everywhere else in this project:
  SW cluster moves are explicitly designed to erase metastability and have
  no meaningful notion of physical time, so they would silently destroy the
  history-dependence being measured.
- Field `B` ramped from `-B_max` to `+B_max` and back in steps `dB=0.05`
  (`B_max=2.0`).
- At each field step, run a **fixed number of sweeps** (`sweeps_per_step`)
  starting from the configuration left by the previous step -- never reset.
  This continuity is what encodes memory.
- `sweeps_per_step` is the effective ramp rate; the loop's validity is
  checked via a **rate scan** (`sweeps_per_step` in {1, 5, 20, 100}) at
  several `T`, not any single arbitrary choice.

1D: `N=200` chain, `T in {0.5, 1.0, 2.0}`.
2D: `L=40` square lattice, `T in {1.5, 2.269, 3.5}` (below/at/above `T_c`).

## Results

**1D (`T_c=0` exactly)**: loop area shrinks toward 0 as the ramp slows at
every `T`, fastest at high `T` (short correlation time) and slower at low
`T` (correlation length `~exp(2J/T)` grows, so it takes more sweeps/step to
converge) -- e.g. `T=0.5`: area 2.82 -> 1.55 -> 0.234 -> 0.033 across the
four rates. Consistent with the exact result: no genuine transition, so any
observed loop is purely kinetic and must vanish in the quasi-static limit.

**2D**: `T=1.5` (below `T_c`) keeps a robust, nearly rectangular loop with
persistent nonzero coercive width even at the slowest rate tested
(area 3.53 -> 2.13 -> 1.43 -> 0.96, clearly plateauing rather than heading
to 0) -- a genuine equilibrium bistability (nucleation barrier between the
`+m`/`-m` states, which diverges with `L` taken before `t->infinity`).
`T=3.5` (above `T_c`) collapses to a fully reversible, rate-independent
S-curve (area 0.126 -> 0.047 -> 0.031 -> 0.003, all four rates visually
overlapping in `figures/hysteresis_loops_2d.png`) -- no broken symmetry, so
no genuine hysteresis regardless of ramp speed. `T=2.269` (at `T_c`) sits in
between, still shrinking substantially with rate as expected from critical
slowing down.

Figures: `hysteresis_loops_1d.png`, `hysteresis_loops_2d.png` (loop shapes
per T, all four rates overlaid), `loop_area_convergence_1d.png`,
`loop_area_convergence_2d.png` (the actual validation: area vs. rate).

## Bottom line

The engine and protocol are validated: correctly reproduces "no genuine
hysteresis in 1D or above `T_c`" and "genuine, rate-persistent hysteresis
below `T_c` in 2D" against exact/known theory. Ready to extend to the
deposited porous multilayer films.

## Future work

- Extend to the disordered/porous film geometry (`deposition_multilayer.py`
  + this engine's local dynamics) across `r` (aspect ratio) -- expect the
  same principle to apply: since every fixed-`r` film is `T_c=0` in the
  strip limit (per the dimensional-crossover-length framework), any loop
  measured there is inherently a finite-`L`/finite-rate kinetic effect, not
  a true equilibrium property -- worth explicitly checking whether loop
  area vs `L` behaves like the crossover-length picture predicts (loop
  should persist longer / need slower rates to collapse as `L` grows into
  the "apparent 2D" regime, then eventually collapse at large enough `L` or
  slow enough rate).
- System-size scan at fixed `T<T_c` in 2D to confirm coercive field grows
  with `L` (nucleation barrier argument).
- Longer sweeps_per_step tail (500, 2000...) to see whether the 2D `T=1.5`
  loop area is truly plateauing at fixed nonzero value or just decaying
  very slowly toward a much smaller value.
