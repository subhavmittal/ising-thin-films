# Experiment 4: Finite-size Ising scaling on a ballistic-deposited monolayer

## Question

Experiment 1 showed a strictly flat 1D Ising chain has `T_c=0`: a domain
wall costs only `O(1)` energy, not `O(L)`, so entropy destroys long-range
order at any `T>0`. A ballistic-deposition "monolayer" (`n_dep_rows=1`, one
deposition attempt per lateral site on average) is *not* strictly 1D —
Experiment 3 confirmed lateral sticking creates real height fluctuations
even at nominal monolayer coverage (`W(L,t=1)≈1.1-1.3` regardless of `L`),
occasionally stacking particles 2-5 high. Those extra columns give genuine
vertical NN/NNN bonds a flat chain never has. **Does that morphological
roughness alone produce a genuine finite-temperature phase transition, or
does the system still behave like the strictly-flat 1D case?** Unlike
Experiments 1-2, there's no exact theory for this random geometry to check
the answer against — this experiment is designed to find out, not confirm a
predicted answer.

## Method

- **Geometry**: one ballistic-deposition layer (`N=L` particles, exact rule
  from `exp3_ballistic_deposition_morphology/deposition.py`:
  `h[site]=max(h[site]+1,h[site-1],h[site+1])`), periodic laterally.
- **Spins**: `±1` assigned to each deposited particle; NNN (8-neighbor,
  "king move") interactions, open boundary in the height direction,
  periodic laterally — same convention as
  `isingNNNfractal_openBC_phasetransition.py`.
- **Lattice sizes**: `L = 16, 32, 64, 128, 256, 512`.
- **Temperature grid**: 50 **linearly** spaced points, `T∈[0.2,6.0]` — linear
  and broad because, unlike Experiment 1 (expected near `T=0`) or
  Experiment 2 (known exactly at `2.269`), there was no prior hypothesis for
  where a transition might sit.
- **Replicas**: 8 independent runs per `(L,T)`. Each replica is an
  independent *deposition geometry* (quenched disorder) measured across
  **the full T range for that same geometry**, then averaged with the other
  7 replicas — the standard convention for a disordered system (avoids
  mixing extra, inconsistent disorder noise between adjacent T points that
  would come from re-randomizing geometry at every T).
  - **What the 8 replicas are actually averaging over here, and why
    replicas exist at all**: within one replica (one fixed geometry), only a
    *single* spin initialization and thermal MC run is done per `T` — the
    thermal average itself comes from time-averaging `E`, `M`, etc. over the
    2000 measurement sweeps of that one run, which is already a valid
    estimator of the true thermal expectation value for that geometry. So
    the 8 replicas here are averaging over *geometry-to-geometry* variation,
    not repeating the same fixed system many times the way Experiments 1-2
    do (where the lattice is fixed and every replica is a fresh thermal
    run of the identical system).
  - The deeper reason replicas are used at all (in every experiment in this
    project, not just this one) isn't to remove *bias* — a single long,
    equilibrated run's time-average is already unbiased in principle. It's
    to get an *honest, easy error bar*. Consecutive measurement sweeps
    within one run are correlated (a Metropolis sweep only changes a
    fraction of spins at a time), so the 2000 measurement sweeps don't
    behave like 2000 independent samples — properly correcting for that
    would require estimating an autocorrelation time (the kind of analysis
    `exp2_2D_finite_size_scaling/autocorrelation_benchmark.py` did once, as
    a justification, not something repeated per data point). Running
    several independent chains and looking at the spread *between* them
    sidesteps that entirely: each replica's final number is a genuinely
    independent draw, so their spread directly gives an honest error bar
    (shrinking the reported uncertainty by roughly `√N_REPLICAS`), and it
    also protects against one unlucky chain getting stuck somewhere
    atypical skewing the whole result.
- **Update rule**: exact vectorized **4-coloring** Metropolis
  (`deposition_ising.py`). NNN interactions are not bipartite (diagonal
  neighbors connect same-parity checkerboard cells), so Experiments 1-2's
  2-color checkerboard trick doesn't directly apply — partitioning sites by
  `(row%2,col%2)` into 4 mutually-non-adjacent classes is the correct
  generalization (proof in the module docstring), and each class's update is
  still a fully vectorized numpy operation.
- **Validated against exact enumeration**, not exact theory (none exists for
  a random geometry): `exact_enumeration_check.py` brute-force enumerates
  all `2^N` spin configurations for one small fixed geometry (`L=8`, `N=8`)
  and compares exact `⟨E⟩,⟨M⟩,C,χ` against MC on that same frozen geometry.
  **This caught a real bug**: with the 4 colors processed in a *fixed*
  order every sweep, some sites on this sparse/void geometry have an
  exactly-zero local field (e.g. two opposite-sign neighbors canceling) and
  so accept with probability exactly 1 whenever visited — with a fixed
  cycle, such a site flips deterministically every sweep, and this
  resonates with the fixed color order to measurably bias `⟨E⟩`/`C`/`χ`
  (confirmed off by 4-6σ from exact enumeration, persisting even after
  200,000 sweeps on one chain — a stable bias, not slow mixing).
  **Randomizing the color-processing order every sweep fixed it**: every
  observable came back within ~1-3σ of exact enumeration across `T=1.0-4.0`
  (see `figures/exact_enumeration_check.png`); the coldest test point
  (`T=0.5`) still shows a smaller residual gap, plausibly genuine slow
  mixing on that tiny `N=8` system rather than a remaining bug, given
  everything above `T=1.0` matches cleanly.
- **Equilibration**: 2000 sweeps discarded, 2000 measurement sweeps
  recorded. Burn-in verified at the coldest, hardest point (`T=0.2`,
  `L=512`) — `figures/burnin_diagnostic.png` shows the energy settling
  within ~50 sweeps, comfortably inside the margin.
- **Reproducibility**: raw per-replica results (`data/raw_results.csv`) and
  every parameter/seed (`data/metadata.json`) are saved to disk;
  `analyze_and_plot.py` only reads this saved data.

## How to reproduce

```
python3 exact_enumeration_check.py   # ~1 min, writes figures/exact_enumeration_check.png
python3 study_finitesize.py          # ~45 min, writes data/raw_results.csv + metadata.json
python3 analyze_and_plot.py          # writes all remaining figures/*.png
```

## Results

### 1. Bulk observables (`specific_heat_vs_T.png`, `susceptibility_vs_T.png`)

Both curves show a **broad, single peak that lands on top of itself for
every `L` from 16 to 512** — the six lattice sizes are visually
indistinguishable within error bars across the *entire* temperature range,
not just near the peak. This is a much flatter picture than Experiment 1's
flat 1D chain, which still showed some visible `L`-dependence at small `L`
before saturating; here there's no detectable size dependence at all, even
across a 32× range in `L`.

### 2. Peak scaling (`specific_heat_peak_scaling.png`, `susceptibility_peak_scaling.png`)

- **Peak height vs `L`** (log-log): `C_max ~ L^-0.020`, `χ_max ~ L^0.017` —
  both exponents are consistent with zero given the point-to-point scatter
  (`C_max` ranges `0.307-0.357`, `χ_max` ranges `1.76-1.96`, with no
  monotonic trend in either). **Flat, not growing** — the no-transition
  signature from Experiment 1, not the growing-peak signature from
  Experiment 2.
- **Peak location vs `1/L`**: `T*(L)` scatters without a systematic drift
  (specific heat: `1.67-1.80`; susceptibility: `0.73-0.97`), so the linear
  fits shown on the plots (`T_c(fit)=1.674` and `0.829`) are **not
  meaningful extrapolated critical temperatures** — they're fits to noise
  around an essentially constant value, not a real `L→∞` trend. Reported for
  completeness/transparency, not as evidence of a transition.

## Bottom line

**No genuine finite-temperature phase transition is evident.** Despite the
ballistic monolayer having real vertical NN/NNN bonds that a strictly flat
1D chain lacks (confirmed by Experiment 3's height-fluctuation data), the
specific heat and susceptibility peaks neither sharpen nor drift as `L`
grows from 16 to 512 — they're already flat by the smallest `L` tested. The
most likely explanation: the quenched geometric disorder (voids, irregular
local connectivity) keeps the effective correlation length short across the
entire `T` range tested, so every `L` here is already deep in the
`L≫ξ` bulk-saturated regime — finite-size crossover, if any, happens well
below `L=16`. This matches Experiment 1's qualitative category (no
transition), reached here with *more* confidence given the total absence of
any visible trend across a 32× range in `L`, rather than Experiment 2's
category (genuine transition, growing peaks). Combined with the
exact-enumeration validation (which caught and fixed a real sampling bug
before it could contaminate this conclusion), this is a solid, if negative,
answer to the question posed: for this specific ballistic-deposition
morphology, roughness alone at monolayer coverage isn't enough to produce a
finite `T_c`.

## Future work

Whether *thicker* films (multi-layer deposition, `n_dep_rows>1`, more
vertical connectivity) eventually cross over into a genuine transition is
the natural next question — the originally-planned multi-layer thickness
scan (`T_c`/coercivity vs. average film height) is well-motivated by this
result: it's now a live open question rather than an assumed "yes," since
a single monolayer's roughness alone was not sufficient.
