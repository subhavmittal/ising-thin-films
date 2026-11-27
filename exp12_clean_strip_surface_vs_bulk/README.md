# Experiment 12: Clean-Strip Surface vs. Bulk Magnetization (control for exp11)

**Motivation**: `exp11` found the porous ballistic-deposition film's growth
interface is clearly less ordered than its bulk below `T_c`. Open question:
how much of that is generic open-boundary surface-critical-phenomena (would
happen in any finite-thickness film, disorder or not) vs. something specific
to the porous/rough growth interface? This experiment reruns the identical
row-decomposition analysis on `exp9`'s clean, dense, non-disordered NN
rectangular strip (exact Onsager ground truth, `T_c~2.269`) to isolate the
generic part.

**Setup**: physics engine copied verbatim from `exp9`'s `run_study.py`
(dense NN, periodic-lateral/open-height Swendsen-Wang). Same `r={0.125,0.5}`,
`L=256`, 15 replicas, 11 T points (`0.4-2.0 x T_c`) as `exp11`'s pilot, for
direct comparison. No roughness here (every column has exactly the same
height, no ballistic deposition), so "surface" is a **free parameter**
(band width in rows from either edge), defaulted to `exp11`'s own
replica-averaged `std_h` at matched `(r, L=256)` — `4.4` rows for `r=0.125`,
`6.4` rows for `r=0.5` — so both experiments compare the same absolute
row-count band. Both edges (`y=0`, `y=Ly-1`) are physically identical by
top-bottom symmetry (no substrate/interface distinction like exp11's rough
case), so "surface" = within the band of *either* edge, folded together.
Total run time: ~2 min (cheaper than exp11's ~8 min pilot — no voids, so
the lattice arrays are smaller for the same particle count).

## Results

**1. The generic (disorder-free) surface effect is real but small — roughly
4-7x weaker than what exp11 found.** Suppression of surface vs. bulk
`<|m|>` at `T=0.8 T_c`:

| r | clean strip (this exp) | porous film (exp11) |
|---|---|---|
| 0.125 | 5.1% | 19.3% |
| 0.5 | 3.8% | 27.4% |

**Most of exp11's interface suppression is a genuine disorder/roughness
effect, not just "any open boundary does this."** The clean case confirms
ordinary surface-critical-phenomena (missing bonds at an open boundary
locally suppress order, Binder's "ordinary transition") is present and
real, but it's a modest baseline — the porous system's growth interface is
suppressed several times more strongly on top of that baseline.

**2. Opposite r-trend between the two cases.** Clean-strip suppression is
essentially r-independent (~4-5% either way). Porous suppression *grows*
with r (19%->27%, r=0.125->0.5) — i.e., in the disordered film, a thicker
bulk makes the interface *relatively* more distinct from it, not less. Not
yet explained; worth a closer look (plausibly the bulk itself gets closer
to its saturation/plateau value at larger r since it's further from BOTH
boundaries in absolute row terms, while the interface's own local disorder
statistics don't change with r — widening the gap. Not confirmed.)

**3. No above-T_c crossover, no artifact spike — confirms exp11's crossover
and spike were specific to the porous case's sparse growth-tip rows.** The
clean row profile (`figures/row_profile_r{r}.png`) rises smoothly and
monotonically from each edge to a flat bulk plateau, with bulk staying `>=`
surface at every T tested including `1.4 x T_c` (no crossover). This is
exactly what's expected given exp11's crossover was traced to `N=1`-particle
rows at the sparse tip of the tallest deposited columns — a purely
disorder/roughness-driven artifact that has no counterpart here, since
every row in this clean lattice has exactly `Lx=256` particles.

**4. System total still collapses well below both bulk and surface above
`T_c`, confirming that part IS generic** (not disorder-specific): e.g.
`r=0.125, T=4.53 (~2xT_c)`: total `~0.014` vs. bulk/surface both `~0.06-0.07`.
Same sign-decorrelation mechanism discussed for exp11 (rows/regions
decorrelate once `T>T_c`, so summing the whole system before taking `|.|`
loses signal to cancellation that a per-row abs average doesn't) — this is
a property of finite-size measurement, unrelated to porosity.

## Caveats

- `SURFACE_BAND_WIDTH` is a free parameter matched to exp11's `std_h` by
  choice, not derived independently here — a sensitivity check (e.g. half
  or double the band width) would confirm the ~4-7x gap isn't an artifact
  of that specific choice.
- Same pilot-scope caveats as exp11: `L=256` only, 2 of the project's 4
  standard `r`, 15 replicas, 11-point T grid.
