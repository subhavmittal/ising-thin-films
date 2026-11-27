# Experiment 1: Finite-size scaling of the 1D Ising chain

## Question

Does a strictly 1D Ising chain show a finite-temperature phase transition?
Classical theory says no: a domain wall costs only O(1) energy in 1D (unlike
O(L) in 2D), so entropy destroys long-range order at any T>0 in the
thermodynamic limit (Peierls' argument fails in 1D). This experiment tests
that prediction computationally, as a control before running the ballistic-
deposition thin-film thickness scan (Experiment 2).

## Method

- **Model**: periodic 1D Ising chain (the `Ly=1` limit of `ising2D_openBC.py`),
  nearest-neighbor coupling `J=1`, zero field, `K=1` (reduced units).
- **Boundary conditions**: periodic along the chain. This is standard practice
  for finite-size scaling studies — it removes open-boundary corrections so
  that the L-dependence we measure reflects bulk finite-size physics, not
  edge effects.
- **Chain lengths**: `L = 16, 32, 64, 128, 256, 512, 1024` (7 sizes spanning
  two decades).
- **Temperature grid**: 50 log-spaced points from `T=0.15` to `T=4.0` (log
  spacing gives more resolution at low T, where the interesting finite-size
  structure sits).
- **Replicas**: 8 independent runs per `(L, T)` point, each with an
  independent RNG stream (via `numpy.random.SeedSequence.spawn`, seeded from
  a single recorded master seed for full reproducibility). Reported values
  are **mean ± SEM across replicas**, not a single-run estimate — this is the
  primary source of every error bar in the plots.
- **Equilibration vs. measurement**: 2000 equilibration sweeps discarded,
  then 2000 measurement sweeps recorded. A burn-in trace
  (`figures/burnin_diagnostic.png`) confirms the chain equilibrates in well
  under 100 sweeps even at low T, so 2000 is a comfortable margin.
- **Update rule**: exact checkerboard (even/odd sublattice) decomposition of
  single-spin-flip Metropolis dynamics. In a 1D nearest-neighbor chain every
  even site's neighbors are odd sites and vice versa, so updating all sites
  of one color simultaneously (using the currently-fixed opposite sublattice)
  is *mathematically identical* to flipping them one at a time in any order —
  not an approximation, just vectorized for speed (benchmarked at 0.02-0.05
  ms/sweep, which is what makes L=1024 with 8 replicas × 50 T-points tractable
  in ~6 minutes).
- **Energy/magnetization** are recomputed exactly from the spin configuration
  at every measurement sweep (not accumulated incrementally), eliminating any
  risk of incremental-bookkeeping drift over long runs.
- **Reproducibility**: raw per-replica results (`data/raw_results.csv`) and
  every parameter/seed (`data/metadata.json`) are saved to disk. Plotting is
  a fully separate script (`analyze_and_plot.py`) that only reads this saved
  data — figures can be regenerated or re-analyzed without rerunning any
  Monte Carlo.
- **Validation against exact theory**: the 1D Ising chain is exactly solvable
  by transfer matrix. `analyze_and_plot.py` computes the exact infinite-chain
  energy, specific heat, susceptibility, and correlation length in closed
  form and overlays them on every plot — this checks the simulation against
  ground truth, not just "the peak looks broad."

## How to reproduce

```
python3 ising1D_finitesize.py    # ~6 min, writes data/raw_results.csv + metadata.json
python3 analyze_and_plot.py      # writes all figures/*.png
```

## Results

### 1. Specific heat vs. T (`specific_heat_vs_T.png`)

All `L` curves converge onto the exact bulk curve as `L` grows; smaller `L`
only shows rounding below the peak. Critically, **the peak does not sharpen
or grow without bound** — it converges to the exact, finite, bulk maximum.

### 2. Specific-heat peak scaling (`specific_heat_peak_scaling.png`)

The exact infinite-chain specific heat has its own intrinsic maximum at a
**fixed** finite temperature (a smooth "Schottky-like" hump, not a
singularity): solving `d(c)/dT = 0` analytically gives `x* tanh(x*) = 1` with
`x* = J/(K T0)`, i.e. `T0 ≈ 0.834` — a number independent of `L`. Both the
simulated peak location `T*(L)` and height `C_max(L)` converge to this fixed
exact value as `L` grows (`C_max`: 0.29 → 0.43, approaching the exact 0.439),
rather than drifting toward `T=0`. This is the correct check for this
observable, and it comes out exactly as theory predicts.

### 3. Susceptibility vs. T (`susceptibility_vs_T.png`, log scale) and its peak scaling (`susceptibility_peak_scaling.png`)

Unlike specific heat, the exact susceptibility's divergence really does sit
at `T=0` (no finite-T bulk peak). For a finite chain, a peak forms where the
correlation length `ξ(T)` becomes comparable to `L`; the leading-order
prediction is `T*(L) ≈ 2J / (K ln 2L) → 0`. This is exactly what we see:
`T*(L)` drifts down from 0.81 (L=16) to 0.32 (L=1024), tracking the predicted
curve, while `chi_max(L)` **grows** (not saturates) from 1.4 to 158 over the
same range. Note: the susceptibility used here is built from `⟨|M|⟩` (needed
since `⟨M⟩=0` exactly by symmetry at zero field, same convention as the rest
of this project). At very low T, single-spin-flip dynamics get trapped in one
of the two symmetric ground states for the whole measurement window (`ξ(T)`
there exceeds `L` by orders of magnitude), which makes this particular
estimator turn back down toward zero rather than continuing to track the
exact infinite-chain divergence — a real, expected finite-L/finite-time
effect, not a bug, and the reason the low-T tail in the plot departs from the
dashed exact curve.

### 4. Magnetization vs. T (`magnetization_vs_T.png`)

The most direct, intuitive result: at **any** fixed `T>0` shown, `⟨|M|⟩`/site
systematically decreases as `L` grows. There is no sign of a saturating,
L-independent ordered moment developing anywhere in this range — consistent
with zero spontaneous magnetization at any `T>0` in the `L→∞` limit.

### 5. Data collapse (`data_collapse.png`)

The scaling ansatz for a system with a single diverging length `ξ(T)` is
`C(T,L) = C_bulk(T) · f(L/ξ(T))`. Plotting the ratio `C(T,L)/C_bulk(T)`
(bulk from the exact solution) against `x = L/ξ(T)` (ξ also exact) collapses
**all seven system sizes onto a single universal curve**, rising from 0
(`L≪ξ`, fully finite-size-limited) to 1 (`L≫ξ`, bulk-like) around `x ~
O(1)-O(10)`. This is the strongest quantitative result in the experiment: it
confirms the finite-size behavior is governed entirely by `L` vs. the
*exactly known* bulk correlation length, exactly as predicted for a system
whose only transition is at `T_c=0`.

## Bottom line

Every observable — peak location, peak height, order parameter, and a
genuine data collapse against the exact correlation length — is quantitatively
consistent with the 1D Ising chain having **no finite-temperature phase
transition**, and where a real crossover exists (susceptibility's `T=0`
divergence), the finite-size peak behaves exactly as the exact theory
predicts. This validates both the physics conclusion and the simulation code
itself (via direct agreement with the exact transfer-matrix solution) before
moving to Experiment 2 (ballistic-deposition thin-film thickness scan).
