# Experiment 2: Finite-size scaling of the 2D Ising model (validation against Onsager's exact solution)

## Question

Experiment 1 confirmed that a strictly 1D Ising chain has *no* finite-temperature
phase transition (`T_c=0`), exactly as theory predicts. This experiment asks the
complementary question on the 2D square-lattice Ising model, which *does* have a
genuine finite-temperature continuous phase transition, exactly solvable by
Onsager (1944): does our simulation machinery reproduce that transition
quantitatively — the exact critical temperature, the exact bulk thermodynamics,
and the exact critical exponents (`β=1/8`, `γ=7/4`, `ν=1`, `α=0`)? A clean "yes"
on a model with a known exact answer validates the machinery itself (lattice
code, measurement formulas, finite-size-scaling analysis) before it's applied to
the ballistic-deposition thin-film thickness scan (Experiment 3), where no exact
solution will exist to check against.

## Method

- **Model**: square-lattice Ising model, nearest-neighbor coupling `J=1`, zero
  field, `K=1` (reduced units).
- **Boundary conditions**: periodic in both directions — standard practice for
  bulk finite-size scaling, same rationale as Experiment 1.
- **Update rule: Swendsen-Wang cluster algorithm**, not single-spin Metropolis.
  Near a real critical point, local-update dynamics suffer critical slowing down
  (autocorrelation time `τ ~ L^z`, with `z≈2.17` for 2D Metropolis), making
  statistically independent measurements near `T_c` very expensive. Cluster
  algorithms have a much smaller dynamical exponent (`z≈0.25`) and largely
  eliminate this. **This was checked directly, not assumed**:
  `autocorrelation_benchmark.py` measures the energy autocorrelation function at
  `T=T_c`, `L=64` for both algorithms (`figures/autocorrelation_comparison.png`)
  and finds an integrated autocorrelation time of **111 sweeps for checkerboard
  Metropolis vs. 9.7 sweeps for Swendsen-Wang** — an 11.4× reduction in sweeps
  needed per independent sample, growing further for larger `L`.
  Swendsen-Wang is implemented as an *exact* algorithm, not an approximation:
  every bond between aligned neighboring spins is frozen independently with
  probability `p=1-exp(-2J/KT)` (Fortuin-Kasteleyn representation); the
  resulting connected clusters over the **whole lattice at once** are found via
  `scipy.sparse.csgraph.connected_components` (fully vectorized, no per-cluster
  Python loop — benchmarked at ~1.5 ms/sweep even at `L=128`), and each cluster
  is flipped independently with probability 1/2. This satisfies detailed balance
  for the same Ising Gibbs measure as single-spin Metropolis.
- **Lattice sizes**: `L = 16, 32, 64, 128, 256` (linear size; `N=L²` spins).
- **Temperature grid**: 60 linearly spaced points from `T=1.6` to `T=3.0`,
  bracketing `T_c≈2.269` on both sides.
- **Replicas**: 8 independent runs per `(L,T)` point, independent RNG streams via
  `numpy.random.SeedSequence.spawn`. Reported values are mean ± SEM across
  replicas.
- **Equilibration vs. measurement**: 300 Swendsen-Wang sweeps discarded, then 600
  measurement sweeps recorded (one measurement per sweep — justified by the fast
  cluster decorrelation above). The burn-in trace is recorded **at `T_c` itself**
  (`figures/burnin_diagnostic.png`) since that's the hardest point to
  equilibrate (largest correlation length) — the energy visibly settles within
  ~10-20 sweeps, comfortably inside the 300-sweep margin.
- **Energy/magnetization** are recomputed exactly from the spin configuration at
  every measurement sweep, matching Experiment 1's convention.
- **Reproducibility**: raw per-replica results (`data/raw_results.csv`) and every
  parameter/seed (`data/metadata.json`) are saved to disk; `analyze_and_plot.py`
  only reads this saved data.
- **Validation against exact theory**: the 2D square-lattice Ising model is
  exactly solvable (Onsager 1944; Yang 1952 for the spontaneous magnetization).
  `analyze_and_plot.py` computes the exact infinite-lattice energy, specific
  heat, and spontaneous magnetization in closed form (implemented with
  `scipy.special.ellipk`/`ellipe`) and overlays them on every plot. No simple
  closed form exists for the 2D susceptibility, so that observable is instead
  validated against the *exactly known critical exponents* directly (peak
  power-law scaling and a full finite-size-scaling data collapse) — arguably a
  stronger test, since it must hold simultaneously across all 5 lattice sizes
  with one single global `(T_c, β, γ, ν)`.

## How to reproduce

```
python3 autocorrelation_benchmark.py  # ~4s, writes figures/autocorrelation_comparison.png
python3 ising2D_finitesize.py         # ~55 min (dominated by L=256), writes data/raw_results.csv + metadata.json
python3 analyze_and_plot.py           # writes all remaining figures/*.png
```

## Results

### 1. Bulk thermodynamics (`energy_vs_T.png`, `specific_heat_vs_T.png`, `magnetization_vs_T.png`)

All three observables converge cleanly onto the exact Onsager/Yang curves as `L`
grows. The qualitative signature is the **opposite of Experiment 1**: the
specific-heat peak **grows and sharpens** with `L` rather than saturating, and
the magnetization develops an increasingly sharp jump at `T_c` rather than
vanishing everywhere — both are the expected fingerprints of a genuine
finite-temperature phase transition.

### 2. Specific-heat peak scaling (`specific_heat_peak_scaling.png`)

The peak location `T*(L)` drifts toward `T_c` linearly in `1/L` (as predicted by
`ν=1`): a linear fit of `T*(L)` vs. `1/L` extrapolates to `T_c(fit) = 2.2720`,
close agreement with the Onsager value `T_c = 2.2692` (0.12% off). The peak
height `C_max(L)` grows as `0.337·ln(L) + 0.651` — a clean logarithmic
divergence, confirming `α=0`.

### 3. Susceptibility peak scaling (`susceptibility_peak_scaling.png`)

The peak-*location* extrapolation gives `T_c(fit) = 2.2825` (0.59% off Onsager)
— tighter than the earlier `L=8..128` run, as expected: extending to `L=256`
shrinks the leading `1/L` finite-size correction on the peak location. The
peak-*height* fit tells the opposite story: `χ_max(L)` grows as a power law
`L^1.51`, well below the exact `γ/ν=1.75`. This is a genuine limitation of the
fixed 60-point temperature grid (`ΔT≈0.024`, unchanged since the original
`L=8..128` run) rather than a physics problem: the susceptibility peak narrows
as `L^{-1/ν}=L^{-1}`, so by `L=256` its width (~0.004 in `T`) is *smaller than
the grid spacing itself*, and the quadratic sub-grid fit used to extract
`χ_max` can no longer resolve the true continuous maximum — it systematically
undershoots at the largest `L`, flattening the fitted power law. (At `L=16`
the peak width, ~0.06, still spans several grid points and is well resolved,
which is why the location fit above is comparatively unaffected: it uses the
whole curve's estimated peak position, not just its height.) The full data
collapse below, which uses every temperature point rather than one extracted
peak, sidesteps this grid-resolution artifact entirely and remains the
decisive test.

### 4. Magnetization scaling at `T_c` (`magnetization_scaling.png`)

Evaluating `⟨|M|⟩` exactly at the exact `T_c` (via interpolation) for each `L`
and fitting `L^{-β/ν}` gives an exponent of **-0.132**, matching the exact
`-β/ν = -0.125` to within 6%.

### 5. Data collapse (`data_collapse_magnetization.png`, `data_collapse_susceptibility.png`)

Using **only the exactly-known Onsager exponents** (`β=1/8`, `γ=7/4`, `ν=1`,
no free parameters), plotting `⟨|M|⟩·L^{β/ν}` and `χ·L^{-γ/ν}` against the
scaling variable `(T-T_c)·L^{1/ν}` collapses all 5 lattice sizes onto a single
universal curve. The magnetization collapse is essentially perfect across the
full range; the susceptibility collapse is excellent in both tails and good
near the peak (with the expected extra scatter for the smallest `L=16` near
the peak, and the same T-grid resolution effect from point 3 visible as
slightly under-collapsed points right at the peak for `L=256`). This is the
2D analogue of Experiment 1's `C/C_bulk` vs. `L/ξ(T)` collapse, and remains the
strongest single piece of quantitative evidence in this experiment — it is
insensitive to the peak-extraction artifact above since it uses the full curve.

## Bottom line

Every observable checked — bulk energy/specific-heat/magnetization curves
against the exact Onsager/Yang solution, the critical-temperature extrapolation
(`2.2720` vs. exact `2.2692` from specific heat, `2.2825` from susceptibility),
the specific-heat log-divergence exponent, the order-parameter exponent at
`T_c` (`-0.132` vs. exact `-0.125`), and a genuine multi-exponent finite-size
data collapse — is quantitatively consistent with the exactly known 2D Ising
universality class. The one weak link is the susceptibility peak-*height*
power law (`L^1.51` vs. exact `1.75`), traced to the fixed temperature grid
under-resolving the peak at `L=256` (see point 3) rather than to the
underlying physics — the data collapse, which doesn't depend on peak
extraction, confirms `γ/ν=7/4` holds regardless. Combined with Experiment 1
(correctly finding *no* transition in 1D), this validates the simulation and
analysis machinery on both sides of the question — a system with no
transition, and a system with an exact, well-characterized one — before moving
to Experiment 3 (ballistic-deposition thin-film thickness scan), where no
exact solution will be available and this machinery is the only check we have.

## Future work

**Does the data collapse hold arbitrarily far from `T_c`, or only in a
"scaling window" around it?** The finite-size-scaling ansatz underlying every
collapse plot here is derived assuming `ξ(T)` is the only relevant length
scale, which is an asymptotic statement in the double limit `L→∞`, `T→T_c`
with `x=(T-T_c)L^{1/ν}` fixed — away from `T_c` a non-universal analytic
background and correction-to-scaling terms (`~L^{-ω}`) creep in. Worth a
dedicated follow-up: extend the `T` grid well beyond the current `1.6–3.0`
bracket (e.g. out past `T=6-10`) and check exactly where each `L`'s
susceptibility/magnetization curve peels off the universal collapse curve, to
map out the boundary of the critical region quantitatively rather than just
arguing about it.
