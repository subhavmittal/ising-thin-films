# Experiment 7: Refined crossover-length study

> **A correction (2026-08-09), prompted by the user asking "why would there
> be an upper boundary, and is it the same for a clean rectangular strip":**
> the premise inherited from exp5 -- "a strip of fixed r still has T_c=0 as
> L->infinity, the strip theorem covers each fixed r individually" -- is
> wrong. See "Theoretical context" below. The *data* in this experiment
> (the tables, the bending pattern, the Curie-tail fits) are unaffected;
> what changes is the interpretation of what the bending means.

## Question

Apply every methodological lesson from exp6 from the start: does the
dimensional-crossover-length picture (`L*(r)`, see
the project notes on the dimensional crossover length) hold up when every aspect ratio
is measured on truly equal footing -- same `L` range (128, 256, 512, no
uninformative `L<=64`), same replica count (30, not 5), same T grid?

## Method

- `r in {0.125, 0.2, 0.3, 0.5}`, `L in {128, 256, 512}`, 30 replicas each.
- `r=0.125` reused unchanged from exp6's `replica_check_r0125[_L512].py`
  (same seeds, same T grid) -- not rerun.
- `r=0.2, 0.3, 0.5` run fresh (`run_study.py`, 270 units, ~10.24h wall
  time on 8 cores -- badly affected partway through by unrelated heavy
  system contention, load average briefly exceeding 100 on an 8-core
  machine; throughput recovered once the contention cleared).
- T grid: 20 points (6 dense in `[0.02, 0.20]` + 14 linear in
  `[0.4, 3.0]`), identical across all four `r` -- directly comparable.
- Peak detection: exp6's `quadratic_peak()` reused unchanged (`T_min=0.5`
  exclusion + statistical-significance guard against the boundary point --
  see the project's experiment methodology).
- New: a Curie-tail fit (`chi ~ C/T`) on the six `T<=0.20` points per
  `(r,L)`, to check whether the paramagnetic-defect-spin low-T tail found
  for `r=0.125` in exp6 (see the project notes on the dimensional crossover length)
  generalizes to the other `r` values.

## Results

### 1. The susceptibility growth exponent now visibly bends over for r>=0.2

| r | chi_max~L^(this), L=128-512 | L=128 | L=256 | L=512 |
|---|---|---|---|---|
| 0.125 | **1.506** | 122.4 | 348.2 | 987.2 |
| 0.2 | 1.099 | 137.7 | 347.7 | 631.5 |
| 0.3 | 1.079 | 136.5 | 361.8 | 609.5 |
| 0.5 | 0.867 | 194.3 | 445.0 | 646.4 |

This *reverses* exp6's original `L=16..128` finding, where the growth
exponent *increased* with `r` (`r=0.5`: ~1.22, rising toward `r=1,2`'s
~1.5-1.7). The resolution is that exp6 and exp7 are sampling different
windows of `L` relative to each `r`'s crossover length(s). Computing the
*local* (successive-doubling) exponent makes this explicit:

| r | local exponent, L:128->256 | local exponent, L:256->512 |
|---|---|---|
| 0.125 | 1.508 | 1.505 (flat -- no bend) |
| 0.2 | 1.336 | 0.861 (bending) |
| 0.3 | 1.407 | 0.752 (bending) |
| 0.5 | 1.194 | 0.538 (bending hard) |

`r=0.125`'s local exponent is essentially identical across both doublings
-- still comfortably inside the "apparent 2D" growing window at `L=512`.
Every other `r` is visibly bending *downward* already, most dramatically
`r=0.5` (see `figures/susceptibility_peak_scaling_r0.5.png`, right panel:
the `L=512` point sits visibly below the straight power-law line fit
through all three points).

**This is evidence of the crossover length picture's third regime** (see
the project notes on the dimensional crossover length): not just an entry point `L*(r)`
into apparent-2D growth, but an *exit* point `L**(r)` where growth must
bend toward the true asymptotic (`T_c=0`, saturating) strip behavior.
`r=0.125`'s `L**` is evidently well past 512; `r=0.5`'s `L**` looks to be
not far past 512 at all. Consistent with the mechanism proposed earlier
(smaller `r` = tighter height-imposed correlation-length cap at fixed
`L`, so it takes more lateral growth before hitting that cap) -- but here
it's the *upper* boundary of the window, not the lower one, showing the
same `r`-dependence in the same direction (larger `r` reaches the exit
sooner in `L`, not just the entry sooner).

Not a firm conclusion yet -- three points per `r` is the minimum to even
detect curvature, and the L=512 point for r=0.2/0.3/0.5 might itself
still be climbing back up beyond a temporary dip. Pushing `L` further
(1024?) or adding intermediate `L` (e.g. 384) for `r=0.2-0.5` is needed to
confirm this is a genuine turnover and locate `L**(r)` properly.

### 2. Curie-tail law confirmed universally, not just for r=0.125

Free-exponent fit of `chi` vs `T` on the `T<=0.20` points gives a slope
within **0.5% of exactly -1.000** for every single `(r, L)` combination
tested (see `figures/curie_tail_analysis.png`, right panel) -- the
paramagnetic-defect-spin explanation from exp6 (a small, dilute population
of weakly-coupled/quasi-isolated spins in the porous geometry, giving an
intensive `chi~C/T` term unrelated to any collective/critical physics)
generalizes cleanly across aspect ratio.

The Curie amplitude `C` itself shows the expected pattern: a large,
spurious `L=128` value contaminated by the same rare-outlier
percolating-cluster artifact documented in exp6 (see
the project notes on the dimensional crossover length), collapsing sharply by `L=256`.
**Bonus finding: the size of that contamination shrinks fast as `r`
increases** -- `r=0.125`'s `L=128` value is ~290x its `L=256` value;
`r=0.5`'s is only ~1.6x. Consistent with taller films (larger `r`) being
less prone to a single system-spanning 2D-like cluster dominating a small
lattice, since the geometry is more genuinely 3D-connected.

## Theoretical context: why would an upper boundary exist at all?

### The correction

Exp5's argument was: the rigorous "no phase transition" theorem for a strip
of *fixed finite height* `h` as `L->infinity` (finite-dimensional transfer
matrix, Perron-Frobenius guarantees an analytic free energy for all `T>0`
-- the same reasoning behind exp1's exact `T_c=0` 1D chain) "still applies
to each fixed `r` individually," since a fixed `r` "still describes a
family of strips."

That doesn't actually follow. The theorem's hypothesis is a cross-section
held **fixed** while the *other* dimension diverges. Here, `h = r*L`, so at
fixed `r`, height grows *with* `L` -- both dimensions diverge together,
not one. That is a structurally different limit: the ordinary **joint 2D
thermodynamic limit at fixed aspect ratio**, exactly how finite-size
scaling is normally done to extract a bulk 2D critical point (grow a box
at fixed shape to `L->infinity`). This project's own exp2 already relies
on this working -- a plain `L x L` square (dense, no disorder) is just the
`r=1` member of the same "fixed shape, `L->infinity`" family, and exp2
found a genuine transition there. Nothing in the mathematics singles out
`r=1` as special versus `r=0.5` or `r=0.125`; shape does not gate
*whether* a transition exists in the `L->infinity` limit, only *how fast,
with what corrections* the finite-`L` data approaches it. This is a
standard, rigorous fact for short-range ferromagnetic models (existence
and shape-independence of the thermodynamic limit -- Ruelle's rigorous
statistical mechanics results; Fisher & Barber, "Scaling Theory for
Finite-Size Effects in the Critical Region," Phys. Rev. Lett. 28, 1516
(1972); Cardy (ed.), *Finite-Size Scaling*, North-Holland (1988)).

**Corrected expectation: every fixed `r` tested here has a genuine,
nonzero `T_c(r)` as `L->infinity`** -- reduced from the dense Onsager value
by the ballistic-deposition porosity, but not zero, as long as the porous
medium percolates (exp5's Step 0 already checked this). Dilute/site-diluted
2D Ising ferromagnets keep a real phase transition above the percolation
threshold, just at a reduced `T_c` (Stinchcombe's dilute-magnetism review
in Domb & Lebowitz, *Phase Transitions and Critical Phenomena*, Vol. 7).
Exp1's `T_c=0` result is correct and is a genuinely different case: `h=1`
held fixed while only `L->infinity` -- the real quasi-1D limit the theorem
actually covers.

### So what is the observed bending?

Almost certainly ordinary **finite-size-scaling corrections-to-scaling**
on the way to a real transition, not a crossover toward `T_c=0`. The
*local* (finite-`L`) effective exponent measured between any two finite
sizes only converges to the true asymptotic `gamma/nu` as `L->infinity`,
and can move non-monotonically along the way because of a subleading
"irrelevant" scaling field with its own correction exponent `omega`
(Wegner, "Corrections to scaling laws," Phys. Rev. B 5, 4529 (1972);
Privman & Fisher, "Universal critical amplitudes in finite-size scaling,"
Phys. Rev. B 30, 322 (1984); Barber's finite-size-scaling review chapter
in Domb & Lebowitz Vol. 8).

A second, more specific candidate mechanism for *this* porous system:
`alpha=0` for 2D Ising is the marginal case of the Harris criterion
(Harris, "Effect of random defects on the critical behaviour of Ising
models," J. Phys. C 7, 1671 (1974)) -- quenched disorder doesn't change
the exponents but produces *multiplicative logarithmic* corrections
(Shankar 1987; Ludwig 1990; Shalaev 1994, random-bond 2D Ising model). If
larger `r` (taller films) means a somewhat less well-connected effective
medium (closer to the percolation threshold), a percolation-to-Ising
crossover effect could layer on top of the generic FSS corrections --
plausibly in the r-dependent direction observed (larger `r` bends
sooner/harder). The current data can't distinguish these two mechanisms.

### Would a clean rectangular strip (no ballistic deposition/disorder) show this too?

Yes -- the same qualitative bending is expected there too, converging
toward the known exact Onsager values (`T_c ~ 2.269`, `gamma/nu = 7/4`)
regardless of `r`, from ordinary corrections-to-scaling alone. It should
actually be a *sharper* test than the porous case: no disorder-averaging
noise, and a known exact answer to check convergence against. If the clean
strip bends the same way, that confirms generic FSS corrections as the
whole story. If the porous system bends more, or differently, that
isolates a genuine percolation/disorder-specific effect layered on top.
Proposed as a control experiment below.

### Curie's law, explained

`chi = C/T` -- the susceptibility of a system of effectively
**independent** (non- or negligibly-interacting) magnetic moments.
Standard derivation (any statistical mechanics text, e.g. Reif; Kittel &
Kroemer): `N` independent spin-1/2 moments of size `mu` in field `B` give
`M = N*mu*tanh(mu*B/kT) ~ N*mu^2*B/(kT)` for small `mu*B/kT`, hence
`chi = C/T` with `C = N*mu^2/k`. Originally Pierre Curie's 1895 empirical
law for paramagnetic salts ("Propriétés magnétiques des corps à diverses
températures," Ann. Chim. Phys. 5).

Applicable whenever spins do **not** cooperatively order: genuinely
dilute/isolated moments, or any interacting system at `T` far above its
own ordering scale (interactions negligible next to `k_B T`). It is the
diagnostic *opposite* of collective/critical behavior -- Curie-**Weiss**
(`chi = C/(T-T_c)`) or genuine critical power-law scaling takes over
instead near a real transition.

Here there's no literal external field or isolated ion, but the
disordered/porous geometry's structural analog: sites with very few
occupied neighbors (near voids/overhangs) have such weak effective local
coupling that thermal energy dominates it at essentially any simulated
`T`, so they behave as free/decoupled spins -- contributing a non-critical
`1/T` term on top of the real collective susceptibility signal. This is
why the fit lands at `slope ~ -1.000` universally across every `(r,L)`
tested here: it is a dilute-defect **density** effect (hence `L`-flat, see
`figures/curie_tail_analysis.png`), structurally unrelated to the
transition itself.

## Bottom line

- All four `r` values show a real, resolvable interior susceptibility
  peak with 30 replicas -- confirms exp6's post-correction conclusion that
  there's no sharp qualitative boundary `r_c` in this range, just a
  smoothly `r`-dependent (reduced) `T_c(r)` and `L`-dependent approach to it.
- The apparent "L\*\*(r)" bending is reinterpreted: most likely ordinary
  finite-size corrections-to-scaling en route to each `r`'s real, nonzero
  `T_c(r)` (see "Theoretical context" above), not a crossover toward
  `T_c=0` as previously framed. Whether disorder/percolation proximity
  contributes an *additional*, r-dependent effect on top of generic
  corrections is still open.
- The low-T Curie paramagnetic tail is a universal, non-critical feature
  of this disordered porous geometry across every `r` tested, cleanly
  separable from the genuine collective transition signature by its
  `L`-independence (density effect) vs. the peak's strong `L`-growth.

## Future work

- **Run the same `r`/`L` grid on a clean, dense (non-porous, no
  deposition) rectangular Ising strip** -- direct test of whether the
  bending is generic finite-size corrections-to-scaling (expect: same
  qualitative bending, converging to the exact Onsager `T_c`/`gamma/nu`)
  or has a disorder/percolation-specific component (expect: porous system
  bends differently from the clean control).
- Confirm the bending direction holds with an intermediate `L` (e.g. 384)
  and/or push to `L=1024` for `r=0.5` specifically (cheapest to check
  since its bend is most pronounced).
- Extend the same check to `r=1, 2` (exp5/exp6's originally "clean"
  transition-like values) at `L=128-512`/30 replicas -- did they already
  pass through the same kind of bending within exp6's `L<=256` data?
- If the percolation-proximity mechanism is suspected to matter, measure
  the actual site-occupation density/connectivity statistics vs `r` (does
  taller deposition really produce a less-connected medium?) rather than
  inferring it indirectly from exponent bending.
