# Experiment 5: Aspect-ratio crossover on the ballistic-deposition multilayer film

## Question

Experiment 4 found that a ballistic-deposition monolayer (`n_layers=1`) shows
**no** finite-temperature transition -- its specific-heat/susceptibility
peaks were flat across a 32x range in lateral width `L`. The natural
follow-up is "does a *thicker* film eventually show a transition?" -- but
that question needs a careful reframing before it can be tested honestly.

The film geometry used throughout this project (one periodic lateral axis +
open-BC height) is a **strip**, not a slab. A rigorous transfer-matrix
argument (the same reasoning behind Experiment 1's flat 1D chain having
`T_c=0`) guarantees that **any strip of fixed finite height `h` has
`T_c=0` as `L->infinity`** -- its transfer matrix has a finite-dimensional
Hilbert space, so the free energy stays analytic no matter how tall the
strip is, as long as it's a *fixed* height. Simply testing larger and
larger `n_layers` at some fixed `L` (or vice versa) can never reveal a
genuine transition -- it's guaranteed to look flat eventually regardless of
height, for the same underlying reason as Experiment 1.

A genuine 2D-bulk-like transition can only emerge in the **joint** limit
where height and `L` grow together -- this is the discrete-lattice analog
of Nightingale's phenomenological strip-width renormalization for
extracting 2D critical behavior from finite-width strips. The natural
control parameter is therefore the **aspect ratio `r = n_layers/L`**, held
fixed while both height and `L` increase together. This experiment tests,
at several fixed `r`, whether specific-heat/susceptibility peaks **grow**
with `L` (transition-like, at that `r`) or **saturate** (still strip-like,
no transition, at that `r`) -- the direct numerical test of whether/where
the ballistic-deposition film crosses from 1D-like (strip) toward
2D-bulk-like (genuine order) behavior as film height grows in proportion to
lateral width.

Because the ballistic-deposition rule leaves real buried voids/overhangs
(confirmed in Experiments 3-4), the `r->infinity, L->infinity` limit isn't
the clean dense 2D lattice from Experiment 2 -- it's a 2D Ising model on a
**quenched, spatially-correlated porous medium**. A necessary geometric
precondition for any order to be possible at all is that this medium
actually percolates.

## Step 0: percolation sanity check (`percolation_check.py`)

Before any Monte Carlo: does the ballistic-deposition bulk even have a
spanning connected cluster? Two parts:

- **Part A** validates the spanning-cluster-detection methodology against
  i.i.d. Moore-neighbor (8-neighbor/king-move) site percolation on the
  square lattice, via finite-size-scaling extrapolation of the `p=0.5`
  spanning-probability crossing point (`L=32..512`, exact 2D percolation
  exponent `nu=4/3`). Extrapolated `p_c = 0.4066`, compared against the
  value implied by the square lattice's **exact self-matching duality**
  relation `p_c(4-neighbor) + p_c(8-neighbor) = 1` using the numerically
  established (no closed form exists) `p_c(4-neighbor) = 0.592746`
  (Newman & Ziff; duality relation itself due to Sykes & Essam 1964):
  `p_c(8-neighbor) = 0.4073`. Agreement: `0.07%`.
- **Part B** measures the ballistic-deposition rule's actual bulk
  occupation density (row-wise density profile of a thick deposited film;
  the flat plateau region away from the growing surface is "bulk") and
  directly tests whether that bulk geometry -- spatially correlated by the
  growth dynamics, *not* i.i.d. -- spans laterally (periodic BC, matching
  the real simulation) via the same 8-neighbor connectivity, rather than
  only inferring an answer from a density-vs-threshold comparison.

**Result**: bulk density `= 0.468 +/- 0.002` (consistent across
`L=64,128,256`, confirming a genuine bulk/local property), comfortably
above the `0.407` percolation threshold, and the direct spanning check
confirmed **100% spanning** across all replicas and `L` tested. A
percolating, potentially-ordering medium is geometrically possible --
worth running the main study.

## Update rule: Swendsen-Wang, not Metropolis

Before committing a parameter grid, `burnin_probe.py` measured
equilibration at the most demanding planned combo (`L=128, r=2, T=0.2`).
**Metropolis showed a genuine equilibration failure**: energy was still
steadily drifting after 4000 sweeps, never settling. This isn't a "needs
more sweeps" issue -- it's curvature-driven domain coarsening from a random
initial spin configuration (domain size grows only as `~sqrt(t)`), which
gets slower as the system grows, unlike Experiment 4's smaller/heavily
disordered monolayer where quenched pinning apparently prevented large
domains from forming in the first place.

**Fix: Swendsen-Wang** (`sw_cluster.py`), generalized to this disordered
(void-containing) geometry -- bonds only exist between occupied neighbor
pairs (voids simply contribute no edges, exactly `J_ij=0`); each candidate
bond is activated with probability `1-exp(-2J/(K T))` if the two spins
already agree (standard Fortuin-Kasteleyn for the `B=0` ferromagnetic
Ising model); clusters found via `scipy.sparse.csgraph.connected_components`
(the same tool Experiment 2 used for SW on the dense lattice, and this
experiment's own Step 0 used for periodic-lateral spanning clusters); each
cluster flipped independently with probability 1/2.

- **Validated against exact enumeration** (`exact_enumeration_check.py`,
  `L=6, n_layers=3`, `N=18` particles, `2^18` configurations): SW matches
  exact `E, M, C, chi` closely across `T=0.3-4.0`, *including at the
  coldest point where Metropolis measurably failed* (Metropolis:
  `M=0.624+/-0.14` vs. exact `0.9989`; SW: `M=0.9987+/-0.0002` vs. exact
  `0.9989`).
- **Re-running the burn-in probe with SW** (`burnin_probe_sw.py`) on the
  same worst-case combo: energy reaches its final value within ~50 sweeps
  and stays flat for the remaining 450 -- decisively fixed.

## Method

- **Geometry**: multilayer ballistic deposition (`deposition_multilayer.py`,
  generalizing Experiment 4's single-layer rule to `n_layers = round(r*L)`
  rows of `L` attempts each), NNN (8-neighbor) interactions, open BC in
  height, periodic laterally.
- **Aspect ratios**: `r = n_layers/L = 0.125, 0.5, 1, 2`.
- **Lattice sizes**: `L = 16, 32, 64, 128` at each `r` (finite-size scaling
  along the fixed-aspect-ratio line).
- **Temperature grid**: 30 linearly-spaced points, `T in [0.2, 10.0]`
  (broad, no prior `T_c` hypothesis).
- **Replicas**: 5 independent deposition geometries per `(r,L,T)` point,
  each measured across the full `T` range for that geometry (standard
  disordered-system convention, same as Experiment 4).
- **Update rule**: Swendsen-Wang, `EQ_SWEEPS=300, MEASURE_SWEEPS=1000`
  (generous margin over the ~50-sweep settling time measured above).
- Raw per-replica data in `data/raw_results.csv` + `data/metadata.json`;
  `analyze_and_plot.py` only reads this saved data.

## How to reproduce

```
python3 percolation_check.py          # ~1 min, Step 0
python3 exact_enumeration_check.py    # ~3 min, validates SW
python3 burnin_probe.py               # optional, reproduces the Metropolis failure
python3 burnin_probe_sw.py            # optional, reproduces the SW fix
python3 study_crossover.py            # ~2.3 hr, writes data/raw_results.csv
python3 extend_r0125_lowT.py          # ~1 min, r=0.125 only, T down to 0.02
python3 analyze_and_plot.py           # writes all remaining figures/*.png
```

## Results

### A peak-detection pitfall, caught and fixed

The first pass of this analysis reported "growing" susceptibility peaks at
*every* tested `r`, including `r=0.125`, with exponents suspiciously close
to Experiment 2's confirmed genuine-transition value. Looking at the actual
`chi(T)` curves revealed why: `r=0.125`'s susceptibility rises
*monotonically* as `T` decreases across the entire original grid, with
**no interior peak** -- the naive "take `argmax`, fit a quadratic" peak
finder had simply grabbed the grid boundary and power-law-fit an edge
artifact. This is structurally the same phenomenon as the *exact* 1D
chain's susceptibility (Experiment 1): `chi` diverges smoothly as `T->0`
because the correlation length itself only diverges in that limit (`T_c=0`
exactly), so there's no interior maximum to find in the first place.

`quadratic_peak()` now explicitly flags when the maximum sits at a T-grid
boundary (`is_edge`), and every figure/printed summary marks such cases
instead of silently fitting them. `extend_r0125_lowT.py` re-ran `r=0.125`
down to `T=0.02` (five points, reusing the *exact same* deposition
geometries as the main run via deterministic `SeedSequence` replay) to
check whether a real peak was hiding just below the original `T=0.2`
floor. It wasn't: `chi` keeps rising smoothly all the way to `T=0.02` with
no turnover, for every `L` tested. (This low-`T`/small-system corner also
showed extreme replica-to-replica variance -- including several exact-zero
values, from geometries small/cold enough that the *entire* lattice froze
into one rigid Swendsen-Wang cluster with zero internal fluctuation, a
real and understood effect at these system sizes, not a bug. Checked
against the main dataset's actual operating point (`r=1,2` near their real
peaks, larger `L`): replica spread there is a normal 2-5x, not this
heavy-tailed pathology, so it doesn't undermine the main result.)

### The crossover (`crossover_summary.png`)

| `r` | specific heat `C_max ~ L^(...)` | susceptibility `chi_max ~ L^(...)` | interior chi peak? |
|---|---|---|---|
| 0.125 | `+0.10` | edge artifact, not meaningful | **no** -- monotonic to `T=0.02` |
| 0.5 | `+0.03` | `+1.65` | **yes**, `T*(fit) ~ 1.33` |
| 1 | `+0.05` | `+1.72` | **yes**, `T*(fit) ~ 1.24` |
| 2 | `+0.01` | `+1.55` | **yes**, `T*(fit) ~ 1.16` |

Specific heat is flat (exponent consistent with zero) at **every** tested
`r` -- its peak *height* barely moves at all (`C_max` stays in a narrow
`0.51-0.57` band regardless of `L`). This alone means specific heat is
**not tracking a genuine transition anywhere in this dataset**, and its
peak-*location* extrapolation should not be read as an independent `T_c`
estimate alongside susceptibility's. Checking `C`'s peak location directly
against `L` makes this concrete: at `r=0.5` and `r=2` it's essentially flat
noise (`T*` scattering non-monotonically across a `~0.1` band, e.g.
`r=0.5`: `2.44, 2.44, 2.52, 2.42` for `L=16,32,64,128` -- `L=128` gives the
*smallest* value, not the expected finite-size trend); at `r=1` it happens
to show a smooth, nearly-linear drift (`2.44 -> 2.48 -> 2.49 -> 2.53`), but
since the peak height there is *also* flat, a real second-order transition
needs both signatures together (growing height **and** converging
location) -- a smoothly-drifting-but-non-growing peak is consistent with an
ordinary, non-critical finite-size correction to a broad thermal feature,
not evidence of criticality on its own. **None of the four `C`-based
`T_c(fit)` numbers should be treated as transition-temperature estimates**;
they mark where a generic, local thermal feature sits, not a singularity.

Physically, this split between `C` and `chi` makes sense on a disordered,
porous medium (unlike Experiment 2's *clean, dense* lattice, where both
observables are pinned to the same single `T_c`): specific heat is mostly a
**local** probe -- it tracks short-range pairwise bond energetics, which
correlate on a scale set by the coupling strength itself (`J=K=1`, up to 8
NNN bonds per site), regardless of whether those local correlations ever
link into a macroscopic ordered structure. Susceptibility, by contrast,
only grows large once the system develops genuine long-range order, which
on a porous/disordered medium requires the *percolating backbone* to
actually order -- a strictly harder condition that sets in at a lower `T`.
This separation between a "local correlation crossover" (`C`, `T~2.4-2.5`,
essentially set by the raw coupling scale and roughly `r`-independent) and
the true "global ordering temperature" (`chi`, `T~1.2-1.3`, suppressed
below the local scale by the medium's porosity) is well documented for
dilute/disordered ferromagnets, and is exactly what's seen here.

Susceptibility is therefore the sole discriminating signature in this
experiment: `r=0.125` shows no interior peak at all (matches the exact 1D
chain's `T_c=0` behavior exactly), while `r=0.5, 1, 2` **all** show a clean
interior peak that grows sharply with `L`, with growth exponents
(`1.55-1.72`) landing in the *same range* as Experiment 2's confirmed real
transition (`L^1.68` there, vs. the exact Onsager value `1.75`). Peak
locations extrapolate to `T_c(fit) = 1.33, 1.24, 1.16` for `r=0.5,1,2`
respectively -- reasonably consistent given the location fit is noisier
than the height fit (only 5 replicas and a `30`-point, `~0.34`-spaced `T`
grid), but the height growth is the load-bearing evidence here, not the
location numbers.

## Bottom line

**The crossover from strip-like (no transition) to genuinely
transition-like behavior happens somewhere between `r=0.125` and `r=0.5`**
-- a surprisingly modest aspect ratio (height comparable to half the
lateral width) is already enough, at these system sizes, to produce a
susceptibility signature statistically indistinguishable from Experiment
2's confirmed genuine 2D transition. This does *not* contradict the
rigorous strip theorem (`T_c=0` at every *fixed* finite height as
`L->infinity`) -- growing height *in proportion to* `L`, rather than
holding it fixed, is exactly the regime the theorem doesn't cover, and was
the reason this experiment was designed around the aspect ratio `r` rather
than height alone.

Caveats worth carrying forward: (1) formally, an arbitrarily large but
*fixed* `r` still describes a family of strips, and the strip theorem does
apply to each one individually as `L->infinity` alone -- what this
experiment shows is that the crossover length at `r>=0.5` already exceeds
`L=128`, not that a literal thermodynamic-limit transition exists at fixed
`r`; distinguishing those two would require pushing `L` substantially
higher at fixed `r`. (2) The growth exponent is not obviously monotonic in
`r` (`1.65 -> 1.72 -> 1.55` for `r=0.5,1,2`) -- plausibly within
statistical/systematic scatter (Experiment 2's own single measurement was
already `~4%` off the exact value), but a finer `r` grid would be needed to
resolve whether there's real non-monotonicity or a well-defined crossover
boundary between `r=0.125` and `r=0.5`.

## Future work

- Narrow the crossover boundary with intermediate aspect ratios
  (`r=0.2, 0.25, 0.3, ...`) between `0.125` and `0.5`.
- Push `L` higher at fixed `r=0.5-2` (the strip-theorem caveat above) to
  check the susceptibility growth persists rather than eventually
  saturating at some much larger `L`.
- A genuine data collapse (once a consistent `T_c(r)` and effective
  exponents are pinned down) would be a stronger confirmation than the
  peak-scaling exponents alone, mirroring Experiments 1-2's methodology.
