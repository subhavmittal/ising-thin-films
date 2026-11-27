# Experiment 3: Ballistic-deposition surface-growth morphology

## Question

The thin-film thesis eventually needs an Ising model coupled to a
ballistically-deposited film's morphology (the growth rule from
`isingNNNfractal_openBC_phasetransition.py`: a particle sticks to
`max(h[site]+1, h[site-1], h[site+1])`, the standard lateral-sticking
Ballistic Deposition, BD). Before adding spins to that film, this experiment
asks a purely geometric question: does this deposition rule actually
reproduce the Kardar-Parisi-Zhang (KPZ) universality class expected for 1+1D
ballistic deposition — exactly known exponents (not just numerically
estimated, via the model's integrable structure) roughness exponent
`α=1/2`, growth exponent `β=1/3`, dynamic exponent `z=3/2` — and do those
exponents meaningfully differ from a simpler growth rule? **Random
Deposition (RD)** — particles just stack straight down, no lateral
correlation between columns — is used as the contrasting control: RD has an
*exact* closed-form prediction for its interface width (it reduces to
independent per-column counting statistics) and never saturates, a
completely different scaling story from BD. Answering this validates the
morphology machinery and directly demonstrates that growth-scaling exponents
can differentiate one film-growth model from another, before any spins are
involved.

## Method

- **Two deposition rules**, both on a 1D lattice of `L` columns with
  periodic (lateral) boundary conditions, implemented spin-free in
  `deposition.py`:
  - **Ballistic Deposition (BD)**: `h[site] = max(h[site]+1, h[site-1],
    h[site+1])`. Inherently sequential within a layer (each of the `L`
    attempts depends on the current state of `h` from the previous attempt),
    implemented as a tight Python loop — benchmarked at ~1.6 µs/attempt.
  - **Random Deposition (RD)**: `h[site] += 1`, no dependence on neighbors.
    Because RD attempts are i.i.d. across columns, the height increment
    accumulated over any number of attempts is exactly a multinomial draw —
    implemented via `rng.multinomial` rather than a loop, making RD
    essentially free and letting checkpoints be computed by jumping directly
    between them (no per-layer simulation needed).
- **Lattice sizes**: `L = 32, 64, 128, 256, 512`.
- **Deposition depth**: up to `T_MAX = 20000` layers (1 layer = `L`
  deposition attempts = 1 particle/site on average), recorded at 90
  log-spaced checkpoints from `t=1` to `T_MAX`.
- **Replicas**: 30 independent runs per `(rule, L)`, independent RNG streams
  via `numpy.random.SeedSequence.spawn`. Reported values are mean ± SEM
  across replicas.
- **Observable**: interface width `W(L,t)` = population standard deviation
  of the height profile at each checkpoint.
- **No spins, no Monte Carlo** in this experiment — pure surface-growth
  geometry, by design (see "Scope" below).
- **Reproducibility**: raw per-replica, per-checkpoint results
  (`data/raw_results.csv`) and every parameter/seed (`data/metadata.json`)
  are saved to disk; `analyze_and_plot.py` only reads this saved data.
- **Runtime**: ~16 minutes (BD-dominated; RD's multinomial implementation
  adds negligible time).

## Scope: why no spins here

This was deliberately split from the eventual Ising-on-a-film study. Spin
dynamics don't affect how the film grows in this model — deposition is
purely geometric, spins would only be assigned/evolved afterward — so the
morphology exponents `(α,β,z)` depend only on the height field. Running full
Ising Monte Carlo at every one of the ~90 checkpoints × 5 `L` × 30 replicas ×
2 rules here would mean thousands of separate MC temperature sweeps for no
physical benefit to the quantities this experiment measures. **Experiment 4**
(planned next) is where spins enter: deposit a single monolayer (`t=1`) with
spins assigned, then run full Ising NNN Monte Carlo while increasing `L` —
a direct analogue of Experiment 1's finite-size study, but on a *rough,
ballistically-grown* monolayer instead of a perfectly flat chain (worth
doing: a ballistic monolayer isn't strictly 1D, since lateral sticking
creates occasional multi-particle-tall columns with real vertical NN/NNN
bonds a flat chain doesn't have — whether that's enough to produce a genuine
finite `T_c`, unlike Experiment 1's flat case, is a real open question tied
to the thesis's "morphology leaves a magnetic fingerprint" idea).

## Results

### 1. Growth curves (`growth_curves.png`)

BD and RD are qualitatively different from the first glance: **BD bends over
and saturates** — every `L` reaches a flat plateau by `t` in the low
hundreds-to-low-thousands — while **RD keeps climbing for the entire run**,
matching its exact prediction `W(t)=√(t·(1-1/L))` (overlaid as dashed curves,
one per `L`) essentially on top of the simulated points throughout. This
alone is already a clean, visual differentiation of the two growth models:
lateral sticking introduces a finite lateral correlation length that caps
the roughness; uncorrelated deposition has none, so nothing ever saturates.

### 2. Empirical crossover times / dynamic exponent `z`

Rather than assume a crossover time from theory, `t_x(L)` — the time at
which `W(L,t)` empirically reaches 90% of its saturated value — was measured
directly for each `L`, then fit as `t_x(L) ~ L^z`:

| L   | t_x   | t_x/L |
|-----|-------|-------|
| 32  | 11.7  | 0.37  |
| 64  | 20.3  | 0.32  |
| 128 | 67.8  | 0.53  |
| 256 | 185.6 | 0.72  |
| 512 | 732.6 | 1.43  |

`z (crossover) = 1.5125` — matching the exact KPZ value `z=3/2` to within
1%. (Note the crossover prefactor is well below 1 — saturation sets in far
earlier than a naive `t_x ~ L^{1.5}` with unit prefactor would suggest, which
is why the `β` fit window below is deliberately kept narrow rather than
extending to the naive `L^{1.5}` estimate.)

### 3. Growth exponent `β` (`beta_fit.png`)

Fit from `log W` vs `log t` at the largest `L=512`, restricted to `t` in
`[5, 220]` — safely inside the growth regime relative to the *empirical*
crossover `t_x=733` (marked on the plot) rather than a theory-assumed one:

- **BD: `β = 0.276`** (exact KPZ `1/3 = 0.333`, ~17% low)
- **RD: `β = 0.500`** (exact `1/2 = 0.500`, essentially exact)

### 4. Roughness exponent `α` (`alpha_fit.png`)

Fit from `log W_sat(L)` vs `log L`, using each `L`'s own late-checkpoint
plateau average (deep in saturation for every `L`, confirmed against the
`t_x(L)` table above): **`α = 0.409`** (exact KPZ `1/2 = 0.500`, ~18% low).
The fit is clean (points sit almost exactly on the power law) — this is a
consistent, systematic offset, not noise.

### 5. Family-Vicsek data collapse (`data_collapse.png`)

Plotting `W(L,t)/L^α` against `t/L^z` (with `z=α/β=1.485` from the two fits
above) collapses all 5 `L` onto a single curve across the **entire** range —
clean power-law rise in the growth regime, then a common flat plateau — this
is the decisive test, and it holds regardless of the individual `α`, `β`
offsets from their asymptotic values (see Bottom line).

## Bottom line

**`z` is confirmed cleanly and independently two different ways** — via the
empirical crossover-time scaling (`z=1.51`) and via `α/β` from two separate
power-law fits (`z=1.49`) — both within ~1-2% of the exact KPZ value `3/2`.
**`α` and `β` individually show a consistent ~15-20% undershoot** from their
asymptotic KPZ values (`0.41` vs `0.5`, `0.28` vs `0.33`) at these lattice
sizes. This is a known effect in discrete on-lattice ballistic-deposition
numerics, not a bug: individual exponents converge slowly with `L` due to
corrections-to-scaling terms, while the *ratio* `z=α/β` and the *shape* of
the Family-Vicsek scaling function are much less sensitive to those
corrections — which is exactly the pattern seen here (clean data collapse
and clean `z`, despite the `α`, `β` offsets). **Random Deposition is
distinguished from Ballistic Deposition on every axis measured**: exact
`β=1/2` vs. BD's suppressed `β`, and RD never saturates within the same
window BD clearly does — a concrete, simulated demonstration (not just a
comparison to literature numbers) that growth-scaling behavior differentiates
one film-growth model from another, which was the point of this experiment.

## Future work

Extending to substantially larger `L` (roughly `2048`–`8192`, with `T_MAX`
scaled by the *empirical* prefactor found here rather than a naive `L^1.5`
guess, since actual crossover times came in well below that) would be the
natural next check on whether `α` and `β` individually converge toward `1/2`
and `1/3` as `L→∞`, bearing out the corrections-to-scaling explanation
quantitatively rather than just asserting it.

## How to reproduce

```
python3 study_growth_scaling.py   # ~16 min, writes data/raw_results.csv + metadata.json
python3 analyze_and_plot.py       # writes all figures/*.png
```
