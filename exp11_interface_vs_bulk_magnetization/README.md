# Experiment 11: Interface vs. Bulk Magnetization

**Motivation** (professor feedback, point 4 — see the supervisor feedback notes):
every prior experiment's magnetization is a single system-wide average.
Does the bulk mask a distinct interface effect? Defined per the professor's
suggestion: "interface" = the band of rows within one standard deviation of
the mean surface height (`h.mean() +/- h.std()`, the same roughness measure
from `exp3`).

**Setup**: reuses the exact quenched deposition geometries `exp10` already
used (same seeds, via `geometry_seeds.py`), same Swendsen-Wang engine.
Pilot scope: `r in {0.125, 0.5}` (thin vs. thick film contrast), `L=256`,
15 replicas (half of exp10's 30), 11 T points spanning `0.4-2.0 x T_c(r)`
(shape comparison, not exponent fitting — doesn't need exp10's fine
near-peak grid). `T_c(r)` fits reused from `exp10`'s data-collapse table
(`0.125: 1.288`, `0.5: 1.284`). Total run time: ~8 min (330 units, 8-way
parallel).

**Methodology note caught during the pilot**: an initial "bulk = everything
below the interface band" definition was wrong — it silently included the
substrate boundary at `y=0`, which is *also* an open boundary (own surface
penalty, see the project notes on the dimensional crossover length) and is independently
suppressed. This dragged the "bulk" average down toward the interface value,
hiding the real plateau. Fixed: `bulk = rows more than 1 std_h away from
BOTH the interface (top) and the substrate (bottom)`. See
`run_interface_bulk.py`'s `run_one()` for the corrected masks.

## Results

`figures/magnetization_interface_vs_bulk_r{r}.png`: interface, bulk, and
system-total `<|m|>` vs. `T`, replica-averaged (SEM error bars), `T_c(r)`
marked.

`figures/row_profile_r{r}.png`: row-resolved `<|m|>` vs. `rel_y = y - mean
surface height`, at `T/T_c=0.8` and `T/T_c=1.0`, pooled (particle-weighted)
across replicas — shows the raw three-region structure directly.

**1. Below `T_c`, interface is clearly less ordered than bulk, at both `r`.**
E.g. `r=0.125, T=1.03 (0.8 T_c)`: bulk `<|m|>=0.844` vs. interface `0.682`.
`r=0.5` shows an even larger gap (bulk `0.932` vs. interface `0.676` at the
same `T/T_c`) — the thicker film's bulk is closer to full saturation while
its interface is not, consistent with the interface being a genuinely
distinct, less-ordered region rather than just "a smaller version of the
same bulk." This matches the textbook surface-critical-phenomena picture
(open boundary -> missing bonds -> locally suppressed order, an "ordinary"
surface transition in Binder's classification) — now demonstrated directly
for this disordered geometry rather than inferred from `T*(L)` shifts.

**2. The row profile shows THREE regions, not two**: magnetization dips near
the substrate (`y=0`), rises to a genuine flat plateau in the interior, then
dips again approaching the growth interface. Both boundaries independently
suppress order; only the interior plateau reflects the "real" bulk value —
confirms the methodology fix above was necessary, not cosmetic.

**3. The system-wide total tracks bulk closely, numerically swamping the
interface signal — this directly answers the "is bulk masking the
interface" question: yes.** Interface particles are only `7.6%` of the film
at `r=0.125` and `2.6%` at `r=0.5` (bulk: `83%` and `94%` respectively, rest
in transitional rows). A bulk-weighted total average could never surface
the interface's much lower ordering on its own — decomposing by row was
necessary to see it at all. Thicker films (`r=0.5`) mask the interface
*more*, not less, since the interface is a proportionally smaller sliver
of an even bigger bulk.

**4. Above `T_c`, interface `<|m|>` crosses ABOVE bulk — a finite-N
statistical bias, not a physical inversion, CONFIRMED (not just plausible).**
E.g. `r=0.125, T=1.80`: interface `0.205` vs. bulk `0.195`. Traced to source:
a row with only `N` occupied sites has `<|row sum|>/N` systematically biased
upward as `N` shrinks, purely from the abs-value estimator having less to
average over — the extreme case, `N=1`, gives `<|m|>=1.000000` EXACTLY,
every single sweep, regardless of temperature (a lone `+-1` always has
`|value|=1`; nothing physical about it). Confirmed against the exact
combinatorial `<|sum of N iid +-1|>/N` curve for small `N` (`N=1:1.0,
N=2:0.5, N=3:0.5, N=5:0.375, N=10:0.246, ...`), which the real (correlated,
not iid) data tracks qualitatively as `N_row` collapses toward the sparse
tip of the tallest deposited columns. Same mechanism as `exp7`'s "Curie
tail" finding, just appearing spatially (vs. row sparsity) here instead of
thermally (vs. low T).

`analyze_and_plot.py`'s `plot_row_profiles()` now drops any `rel_y` bin with
fewer than `MIN_POOLED_N_ROW=50` particles pooled across all 15 replicas,
which removes the most extreme artifact (the trivial exact-1.0 point at
`N=1`). **This is a partial fix, not a full one** — the bias is a smooth
function of `N`, not a step function, so points just above the 50-particle
cutoff still carry a smaller residual upward bias (visible as a milder
uptick right past the interface band edge in the trimmed figures, e.g.
`r=0.125` climbing back from `~0.57` to `~0.77` over its last few plotted
points). The genuine physical trough near the interface band itself sits
well within the good-statistics region and is unaffected; only the
outermost few points of each curve should be read cautiously.

## Caveats / next steps

- Pilot scope only: `L=256` alone, 2 of the project's 4 standard `r` values,
  15 replicas (vs. exp10's 30), 11 T points (shape only, not fine-grid peak
  resolution). Good enough to establish the qualitative interface-vs-bulk
  effect; would need scaling up (more replicas, more `r`, possibly `L=512`)
  before treating exact numbers as final.
- The `+/- 1 std_h` interface/bulk threshold is a single natural choice
  (matches the professor's suggested definition) but somewhat coarse; a
  sensitivity check with `+/-1.5 std_h` or `+/-2 std_h` would confirm the
  qualitative gap isn't threshold-dependent.
- No susceptibility/exponent analysis here yet — this experiment only
  checked whether interface and bulk *magnetization* differ, not whether
  the interface has its own distinct effective `T_c` or critical exponent.
  A natural follow-up given point 1's universality-class finding.
