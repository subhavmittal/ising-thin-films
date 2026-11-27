# Experiment 21: hysteresis of the porous 1+1D film across ramp rate and size

Feeds manuscript Sec. III.D ("The transition seen through hysteresis").

## Question

exp9/exp10 located the porous ballistic-deposition (BD) film's transition from
the equilibrium side (susceptibility peaks, T_c(fit) = 1.3046 for r = 0.3).
Does the hysteresis side tell the same story?

In any finite system a loop closes eventually if the field is ramped slowly
enough, so the existence of a loop at one ramp rate proves nothing. The test
is how the loop area depends on ramp rate **and** system size:

- **below T_c**: the area should decay only slowly with ramp rate (roughly
  logarithmically, as nucleation-limited reversal does) and should not
  shrink, or should grow, with L;
- **above T_c**: the area should go to zero with slowing ramp for every L,
  essentially L-independently; once the ramp is slower than the relaxation
  time, linear response gives area ∝ ramp rate, i.e. slope −1 against
  sweeps per field step on log-log axes.

This is complementary kinetic evidence, not proof (brief, constraint 5).

## Method

- **Geometry**: BD on a 1D substrate, n_layers = round(r L) with r = 0.3,
  each layer L deposition attempts, rule h[i] = max(h[i]+1, h[i−1], h[i+1])
  (`deposition_multilayer.py`, copied verbatim from exp10). NNN (8-neighbour)
  coupling J = 1 between occupied sites, voids carry no spin, periodic x,
  open y. Magnetisation is per occupied spin.
- **Dynamics**: single-spin-flip Metropolis only (exp8: Swendsen–Wang erases
  metastability and has no physical time; it is not used for any loop).
  Vectorised with the exp4 4-colouring by (row%2, col%2); the colour order is
  reshuffled every sweep (a fixed order gave a 4–6σ bias on sparse lattices
  in exp4).
- **Protocol** (exp8): start all −1 at −B_max, ramp −B_max → +B_max → −B_max
  in steps dB, run `sweeps_per_step` sweeps at every field step, carry the
  configuration over, never reset; M is recorded after the last sweep of a
  step. `sweeps_per_step` is the (inverse) ramp rate.
- **Observables** per (L, T, rate, replica): loop area (shoelace, m per spin
  × B), coercive fields Hc_up / Hc_down (first zero crossing of each branch,
  linear interpolation), remanence Mr_up / Mr_down (M at B = 0 on each
  branch), the closure |M_up(B_max) − M_down(B_max)| as a saturation check,
  and the giant-cluster fraction of the geometry. Full loop curves of every
  unit are saved (`data/loops/*.npz`).
- **Replicas**: independent BD geometries. One geometry per (L, replica) is
  reused for every T and every rate, so T and rate comparisons are paired.
  Mean ± SEM over replicas.
- **Seeding**: `SeedSequence(20261124).spawn(2)` → [geometry root, MC root],
  with a fixed layout (L, rate, replica slots) recorded in
  `data/metadata_study21.json`, so any extension replays identical geometries.

### Engine (`porous_hysteresis.py`, new module)

exp8's `hysteresis_engine.py` (clean NN lattices) and exp10's `ising_mc.py`
(porous NNN, full-grid `np.roll` stencil) are copied verbatim for reference
and for validation. The production engine compiles the occupied sites into
a neighbour table and one sparse int8 adjacency block per colour class, so a
colour update is one sparse product h = A_c S. The six temperatures of one
replica are stacked as independent columns of S and updated together. The
acceptance probability is read from a (T, s_i, h_i) table rebuilt when B
changes. On this machine (lightly loaded) this costs 1.53 ms per sweep of
all six stacked systems at L = 256 (13 ns per spin update), versus 3.60 ms
per sweep of a single system with the verbatim
`ising_mc.vectorized_4color_sweep` (183 ns per spin update), i.e. ~14×
faster per spin update.

## Validation (`validate.py` → `validate.log`, `data/validation_results.json`)

**V1 – colouring and bond bookkeeping on the real graphs.** For 3 geometries
at each of L = 64, 128, 256 (r = 0.3), the (row%2, col%2) classes have
**zero** intra-class bonds (asserted in `colour_classes`, which every
production unit also calls), class sizes are balanced (e.g. L = 256:
4932/4965/4876/4939 of 19 712 spins), and the engine's energy equals the
verbatim `ising_mc.calc_energy` (B = 0.37, random spins) exactly
(max |ΔE| = 0).

**V2a – exact enumeration in a field.** Frozen BD geometry L = 6,
n_layers = 3, N = 18 spins, 31 bonds, 2¹⁸ states. Fast engine: 32 stacked
chains, 6 × 10⁴ burn-in + 6 × 10⁴ measured sweeps; verbatim `ising_mc`
sweep: 8 chains × 2 × 10⁴. Deviations from exact in units of SEM:

| T | B | exact m | fast m (z) | fast E/N (z) | ising_mc m (z) | ising_mc E/N (z) |
|---|---|---|---|---|---|---|
| 0.652 | +0.30 | 0.99966 | 0.99966 (+0.9) | (+0.4) | 0.99967 (+1.3) | (−0.7) |
| 1.109 | −0.15 | −0.96130 | −0.95846 (+0.6) | (+0.7) | −0.94799 (+0.7) | (+0.8) |
| 1.305 | +0.20 | 0.94981 | 0.94685 (−1.5) | (+2.3) | 0.94860 (−0.1) | (−0.2) |
| 1.957 | +0.50 | 0.89835 | 0.89846 (+0.4) | (+0.0) | 0.89891 (+0.6) | (−0.8) |
| 1.957 | 0 | 0 | 0.00318 (+1.2) | (+2.6) | −0.00745 (−1.7) | (+0.0) |

The two fast-engine E values at 2.3σ and 2.6σ were rerun with 256 chains
× 4 × 10⁴ sweeps (fresh seeds): z = +0.85 (T = 1.305, B = 0.2) and z = +1.24
(T = 1.957, B = 0), i.e. fluctuations. The long burn-in is needed: from all
−1 at 0.5 T_c, B = 0.3, even this 18-spin film takes ~10⁴ sweeps to reverse
(8 of 32 chains still reversed-sign after 10⁴ sweeps), a first look at the
metastability the loops measure.

**V2b – independent algorithm, L = 32.** Frozen r = 0.3 geometry, N = 320,
649 bonds. Fast engine (16 chains, 1.5 × 10⁴ burn-in, 2 × 10⁴ sweeps) vs
Swendsen–Wang with a ghost spin carrying the field (8 chains × 5000) vs
verbatim `ising_mc` (4 chains × 5000):

| T | B | fast m | SW + ghost m | z | ising_mc m | z (fast vs ising_mc) |
|---|---|---|---|---|---|---|
| 1.957 (1.5 T_c) | 0.3 | 0.86784(27) | 0.86724(36) | +1.32 | 0.86910(49) | −2.27 |
| 1.566 (1.2 T_c) | 0.1 | 0.85611(174) | 0.85610(48) | +0.01 | 0.86435(338) | −2.16 |
| 1.109 (0.85 T_c) | 0.3 | 0.98121(6) | 0.98121(12) | +0.01 | 0.98123(18) | −0.10 |

The fast engine agrees with SW at every point; the verbatim-sweep reference
has only 4 chains (SEM poorly estimated) and is consistent with SW at
≤ 2.4σ. With only 10³ burn-in sweeps (first attempt) the 1.2 T_c, B = 0.1
point came out low (0.73 ± 0.04): chain traces showed random-start
Metropolis needs ~8000 sweeps to settle there on L = 32. That is slow
equilibration, not bias, and it is the reason the slowest production rate
was extended to 4096 sweeps per field step.

**V3 – clean-lattice limit vs exp8.** NN 40 × 40 periodic square lattice,
exp8's parameters (B_max = 2, dB = 0.05), 8 seeds per entry, loop area
mean ± SEM:

| T | sweeps/step | exp8 engine | this engine, 2 classes, fixed order (z) | this engine, production (4 classes, random order) | exp8 README (1 seed) |
|---|---|---|---|---|---|
| 1.5 | 1 | 3.576 ± 0.051 | 3.591 ± 0.045 (+0.2) | 3.986 ± 0.027 | 3.53 |
| 1.5 | 5 | 2.167 ± 0.017 | 2.205 ± 0.033 (+1.0) | 2.402 ± 0.049 | 2.13 |
| 1.5 | 20 | 1.444 ± 0.038 | 1.493 ± 0.019 (+1.2) | 1.634 ± 0.043 | 1.43 |
| 1.5 | 100 | 1.038 ± 0.044 | 1.032 ± 0.046 (−0.1) | 1.171 ± 0.018 | 0.96 |
| 3.5 | 1 | 0.120 ± 0.006 | 0.094 ± 0.010 (−2.2) | 0.239 ± 0.011 | 0.126 |
| 3.5 | 5 | 0.027 ± 0.006 | 0.018 ± 0.005 (−1.2) | 0.020 ± 0.003 | 0.047 |
| 3.5 | 20 | 0.020 ± 0.004 | 0.009 ± 0.002 (−2.5) | 0.020 ± 0.006 | 0.031 |
| 3.5 | 100 | 0.011 ± 0.003 | 0.024 ± 0.005 (+2.1) | 0.019 ± 0.006 | 0.003 |

With exp8's update order the engine reproduces exp8. The T = 3.5 entries
are noise-dominated (areas near zero, abs-value shoelace on a noisy loop);
a rerun with 24 seeds gave 0.1131 ± 0.0056 vs 0.1100 ± 0.0044 (z = −0.43)
at 1 sweep/step and 0.0182 ± 0.0026 vs 0.0176 ± 0.0028 (z = −0.15) at 20.
The production update order gives loops ~10–13% wider at T = 1.5 for the
same sweeps_per_step: with the class order reshuffled each sweep,
consecutive sweeps sometimes repeat a class at the boundary, so a flipped
region advances less per sweep than with a strict even/odd alternation.
This only rescales the time unit; equilibrium is unaffected (V2a, V2b). It
is why absolute areas here should not be compared number-for-number with
exp8. The qualitative exp8 result (T = 1.5 area decays slowly, T = 3.5
collapses to ≈ 0.02 by 5–100 sweeps/step) is reproduced by the production
engine.

**V4 – smoke test.** `run_study.py --quick` (L = 16, 32; rates 1, 4, 16;
2 replicas; 12 units) completes in 4 s and writes `data/quick/`;
`analyze_and_plot.py --quick` produces all figures in `figures/quick/`.
Already at these tiny sizes and fast rates, loops shrink with slower ramps
at every T and the decay is steeper at 1.2–1.5 T_c than at 0.5–0.7 T_c.

## Design choices

| parameter | value | reason |
|---|---|---|
| r | 0.3 (T_c = 1.3046) | middle of exp10's r range, cleanest T*(L) drift; nothing found to argue for another r |
| L | 64, 128, 256 | as planned; L = 512 would cost 4× L = 256 per unit |
| T/T_c | 0.5, 0.7, 0.85, 1.0, 1.2, 1.5 | as planned (T = 0.652 … 1.957) |
| sweeps_per_step | 1, 4, 16, 64, 256, 1024, **4096** | 4096 added: the engine is fast enough, and above T_c the area only reaches its linear-response decay once sweeps_per_step exceeds the (slow) Metropolis relaxation time |
| B_max | 3.0 | probe (below) |
| dB | 0.05 | exp8's step; slow-rate coercive fields near T_c are ~0.1, resolved by interpolating between steps |
| field steps | 121 per branch, 242 per loop | |
| replicas | 12 geometries | cost budget (below); 10–20 was the target range |
| workers | 3 processes | machine shared with other simulations |

**B_max probe** (fastest rate, 1 sweep/step, where loops are widest; L = 64
and 128, B_max ∈ {3, 4, 5}): at 0.5 T_c the up branch is within 0.01 of
saturation by B = 2.10–2.25 and both branches reach |m| = 1.0000 at B_max
for every B_max tried; coercive fields at 1 sweep/step are 1.62–1.70 at
0.5 T_c and fall with T (0.70–0.81 at 1.5 T_c). Areas at 1 sweep/step differ
between B_max = 3, 4, 5 by at most 7% at L = 64 and 2% at L = 128, with no
systematic trend in B_max (single loops with different random streams, so
this is single-loop noise). B_max = 3 leaves a
0.75 margin above the saturation field, and every loop's closure at +B_max
is checked again in the analysis (`closure_top`).

**Benchmark and cost.** One unit = one (L, rate, replica) with the six
temperatures stacked. Measured cost per stacked sweep, lightly loaded
machine: 0.134 ms (L = 64), 0.408 ms (L = 128), 1.533 ms (L = 256). Measured
again at the moment of launch, with seven other CPU-bound simulations on the
8-core machine, three concurrent L = 256 benchmark processes ran at
4.39–4.43 ms per sweep: a sustained-load factor of 2.9 (exp16's 2–3×
lesson). Per replica, all rates (5461 sweeps per step summed × 242 steps =
1.32 × 10⁶ sweeps): 177 s + 539 s + 2026 s = 2742 s isolated. 12 replicas →
3.29 × 10⁴ worker-seconds isolated, × 2.9 / 3 workers ≈ 3.2 × 10⁴ s ≈ 8.8 h
wall. 16 replicas would have been ≈ 11.8 h and 20 replicas ≈ 14.7 h, so the
grid was trimmed to 12 replicas to stay under the 12 h target while keeping
the 4096 rate. The largest single unit (L = 256, 4096 sweeps/step) is
≈ 1520 s isolated, ≈ 4400 s under load; units are dispatched largest first.

## Reproduce

```
python3 validate.py            # 1464 s under load; writes data/validation_results.json
python3 run_study.py --quick   # smoke test, data/quick/, seconds
python3 analyze_and_plot.py --quick
nohup python3 run_study.py > run_study.log 2>&1 &     # production
python3 run_study.py --resume  # continue an interrupted run (skips finished units)
python3 relaxation_probe.py    # zero-field m(t) probe, ~2 min
python3 sw_equilibrium_check.py # SW equilibrium |m| reference for the probe, ~1 min
python3 clean_reference.py     # clean 1D/2D exp8-protocol reference, ~9 min, 3 workers
python3 analyze_and_plot.py > analyze.log   # figures/
```

## Results

Production finished 2026-11-25 ("Done ... in 26900 s", 7.5 h, 252 units,
1512 loops). All 1512 loops are closed at +B_max (max
|M_up(B_max) − M_down(B_max)| = 0.0115, thermal-fluctuation level at
L = 64) and all have both coercive crossings. Numbers below are mean ± SEM
over 12 geometries; full tables in `figures/summary_table.csv`,
`figures/local_slopes.csv`, `figures/decay_slopes.csv`; analysis output
in `analyze.log`.

### Area vs ramp rate (L = 256)

| sweeps/step | 0.5 T_c | 0.7 T_c | 0.85 T_c | 1.0 T_c | 1.2 T_c | 1.5 T_c |
|---|---|---|---|---|---|---|
| 1 | 6.272 ± 0.020 | 5.418 ± 0.020 | 4.834 ± 0.022 | 4.308 ± 0.022 | 3.638 ± 0.021 | 2.767 ± 0.016 |
| 4 | 4.725 ± 0.013 | 3.904 ± 0.009 | 3.365 ± 0.008 | 2.905 ± 0.010 | 2.310 ± 0.009 | 1.566 ± 0.010 |
| 16 | 3.710 ± 0.011 | 2.915 ± 0.010 | 2.427 ± 0.008 | 1.988 ± 0.005 | 1.492 ± 0.007 | 0.899 ± 0.006 |
| 64 | 3.008 ± 0.009 | 2.229 ± 0.008 | 1.760 ± 0.009 | 1.372 ± 0.005 | 0.958 ± 0.005 | 0.487 ± 0.004 |
| 256 | 2.474 ± 0.010 | 1.716 ± 0.008 | 1.289 ± 0.007 | 0.955 ± 0.006 | 0.597 ± 0.005 | 0.250 ± 0.003 |
| 1024 | 2.045 ± 0.009 | 1.325 ± 0.007 | 0.941 ± 0.005 | 0.653 ± 0.005 | 0.372 ± 0.003 | 0.115 ± 0.002 |
| 4096 | 1.692 ± 0.008 | 1.022 ± 0.006 | 0.687 ± 0.005 | 0.441 ± 0.004 | 0.219 ± 0.002 | 0.048 ± 0.002 |

L = 64 and 128 give the same numbers to within a few percent at every
rate (`figures/area_vs_rate.png`). From the fastest to the slowest ramp the
area falls by 3.7× at 0.5 T_c, 5.3× at 0.7 T_c, 7.0× at 0.85 T_c, 9.8× at
1.0 T_c, 16.6× at 1.2 T_c and 58× at 1.5 T_c.

### Decay slope and its curvature

Local slope d ln(area)/d ln(sweeps/step) between consecutive rates
(`figures/local_slope_vs_rate.png`), L = 256, first pair (1→4) and last
pair (1024→4096):

| T/T_c | 0.5 | 0.7 | 0.85 | 1.0 | 1.2 | 1.5 |
|---|---|---|---|---|---|---|
| 1→4 | −0.20 | −0.24 | −0.26 | −0.28 | −0.33 | −0.41 |
| 1024→4096 | −0.137 ± 0.005 | −0.187 ± 0.006 | −0.228 ± 0.006 | −0.283 ± 0.009 | −0.385 ± 0.009 | −0.626 ± 0.039 |

Same picture at L = 128 (last pair −0.132, −0.177, −0.219, −0.278, −0.363,
−0.708 ± 0.053) and L = 64 (noisier). The slope varies smoothly and
monotonically with T (`figures/decay_slope.png`); there is no jump at T_c.
What changes across T_c is the curvature of ln(area) vs ln(rate): at 0.5 and
0.7 T_c the slope flattens with slowing ramp (−0.20 → −0.14 and
−0.24 → −0.19), as expected for a slow, roughly logarithmic decay limited
by nucleation; at 0.85 and 1.0 T_c it is constant (a power law with
exponent 0.23 and 0.28); at 1.2 T_c it steepens mildly (−0.33 → −0.38) and
at 1.5 T_c strongly (−0.41 → −0.63), i.e. the loop is collapsing faster
than any power law there. None of the slopes reaches the linear-response
value −1 within 4096 sweeps per step.

### Coercive field and remanence vs rate (L = 256, `figures/hc_mr_vs_rate.png`)

H_c falls with slowing ramp at every T: 1.632 → 0.432 (0.5 T_c),
1.137 → 0.116 (1.0 T_c), 0.774 → 0.018 (1.5 T_c) between 1 and 4096
sweeps/step (SEM ≤ 0.006). The remanence separates the two sides more
cleanly than the area: below T_c it is essentially rate-independent and
equal to the spontaneous magnetisation (0.997 → 0.994 at 0.5 T_c,
0.991 → 0.980 at 0.7 T_c, 0.981 → 0.951 at 0.85 T_c over 3.6 decades of
rate), while above T_c it decays and the decay accelerates (0.934 → 0.764
at 1.2 T_c, 0.863 → 0.321 ± 0.013 at 1.5 T_c). 1.0 T_c is in between
(0.966 → 0.904 ± 0.003).

### Size dependence at the slowest ramp (4096 sweeps/step, `figures/area_vs_L_slowest.png`)

| T/T_c | L | area | H_c | M_r |
|---|---|---|---|---|
| 0.5 | 64 / 128 / 256 | 1.625(40) / 1.701(14) / 1.692(8) | 0.416(10) / 0.432(4) / 0.432(2) | 0.993 / 0.992 / 0.994 |
| 0.7 | 64 / 128 / 256 | 0.965(22) / 1.041(9) / 1.022(6) | 0.246(6) / 0.266(2) / 0.262(2) | 0.977 / 0.975 / 0.980 |
| 0.85 | 64 / 128 / 256 | 0.648(26) / 0.692(7) / 0.687(5) | 0.170(8) / 0.178(1) / 0.177(1) | 0.936 / 0.947 / 0.951 |
| 1.0 | 64 / 128 / 256 | 0.425(20) / 0.444(5) / 0.441(4) | 0.114(5) / 0.118(2) / 0.116(1) | 0.859(18) / 0.888(7) / 0.904(3) |
| 1.2 | 64 / 128 / 256 | 0.198(15) / 0.221(3) / 0.219(2) | 0.056(4) / 0.062(1) / 0.062(1) | 0.701(21) / 0.751(13) / 0.764(3) |
| 1.5 | 64 / 128 / 256 | 0.043(6) / 0.044(3) / 0.048(2) | 0.015(2) / 0.017(1) / 0.018(1) | 0.276(34) / 0.321(18) / 0.321(13) |

Area ratio A(256)/A(128) = 0.995 ± 0.009, 0.982 ± 0.011, 0.993 ± 0.012,
0.993 ± 0.015, 0.988 ± 0.015 and 1.10 ± 0.09 for T/T_c = 0.5 … 1.5. L = 64
is 4–10% lower than L = 256 at every T (A(64)/A(256) = 0.90–0.96). So the
area and H_c are L-independent for L ≥ 128 on **both** sides of T_c. Below
T_c this is what multi-droplet (many independent nucleation sites)
reversal predicts; above T_c it is what a paramagnet predicts. Size does
not discriminate between the two phases in this window. The giant cluster
holds 98.7% (L = 64), 99.5% (L = 128) and 99.8% (L = 256) of the spins, so
detached fragments play no role.

### Why the loop above T_c has not closed: slow paramagnetic relaxation

`relaxation_probe.py` (L = 128, 6 fresh geometries, start all +1 at B = 0,
production dynamics; `figures/relaxation_probe.png`): after 3 × 10⁴ sweeps
m = 0.63 ± 0.05 at 1.2 T_c and 0.20 ± 0.06 at 1.5 T_c, still decaying
roughly linearly in ln t. Swendsen–Wang (`sw_equilibrium_check.py`,
equilibrium only) gives the equilibrium
⟨|m|⟩ at L = 128 as 0.21–0.34 (1.2 T_c) and 0.10–0.13 (1.5 T_c) on three
geometries, so Metropolis has not equilibrated at B = 0 after 3 × 10⁴
sweeps even 50% above T_c. A field step of 4096 sweeps is therefore not
slow compared with the relaxation, which is why the area slope has not
reached −1. A plausible cause, not tested here, is Griffiths-type
dynamics: compact, locally dense regions of the film behave like pieces of
the clean NNN lattice, whose T_c ≈ 5.28 (exp13) is far above 1.3–2.0, so
they stay locally ordered and reverse only by slow activated events. The
clean 2D lattice has no such regions and its loop collapses quickly above
T_c (below).

### Clean-lattice reference (`clean_reference.py`, `figures/clean_reference.png`)

exp8 engine and protocol, 8 seeds, rates 1–1000 (`data/clean_reference_loops.csv`).
2D, L = 40: T = 1.5 (0.66 T_c) 3.633 ± 0.048 → 0.743 ± 0.017, local slope
flattening from −0.31 (1→5) to −0.12 (300→1000), much like the porous film at 0.5–0.7 T_c;
T = 2.269 (T_c) 1.333 → 0.067 by 100 sweeps/step, then flat at ≈ 0.06; T = 3.5 (1.54 T_c)
0.103 → 0.016 ± 0.005 already at 5 sweeps/step. 1D, N = 200 (T_c = 0):
T = 0.5 3.17 → 0.045 by 100 sweeps/step, T = 1.0 and 2.0 at the floor by
5 sweeps/step. Areas of 0.013–0.045 are the thermal-noise floor of the
abs-value shoelace area for 200–1600 spins, not residual hysteresis.

### Against the manuscript claim (brief, constraint 5)

- **Below T_c the area decays only slowly with rate: yes.** Slopes −0.14 to
  −0.23 at the slowest rates, flattening at 0.5–0.7 T_c, with remanence
  rate-independent at the spontaneous value. Same behaviour as the clean
  2D lattice below its T_c.
- **Below T_c the area does not shrink with L: yes, but it does not grow
  either.** It is flat in L for L ≥ 128 (L = 64 is 4–6% lower).
- **Above T_c the area goes to zero for every L: only partly.** The area
  falls 17× (1.2 T_c) and 58× (1.5 T_c) from the fastest ramp, the decay
  accelerates and is the same for every L, and the remanence collapses
  (0.32 at 1.5 T_c). But at 4096 sweeps/step the area is still 0.22 at
  1.2 T_c, and the linear-response regime is not reached at either T.
  "Goes to zero" is an extrapolation of the steepening, not an
  observation.
- **The size criterion does not separate the phases here.** Area and H_c
  are L-independent on both sides of T_c. The separation is in the rate
  dependence: curvature of ln(area) vs ln(rate) (flattening below,
  steepening above) and remanence (rate-independent below, decaying
  above). The change is gradual in T, with 1.0 and 1.2 T_c intermediate.
- **1.0 T_c is ambiguous, as expected.** Constant slope −0.28 at all L
  and a slowly decaying remanence that rises with L (0.859, 0.888, 0.904),
  consistent with sitting on the finite-size peak (exp10: T*(128) = 1.311,
  T*(256) = 1.320).

Suggested wording for Sec. III.D: hysteresis is consistent with the
equilibrium transition (persistent, slowly decaying loop with full
remanence below T_c; accelerating collapse of loop and remanence above),
but the porous film's slow paramagnetic dynamics keeps the high-T loop open
far longer than in the clean lattice, and loop size does not depend on L on
either side at these sizes.

## Caveats

- T/T_c uses the extrapolated T_c(fit) = 1.3046 from exp10. The finite-L
  susceptibility maxima of exp10's raw fine grid for r = 0.3 are at
  T = 1.311 (L = 128) and 1.320 (L = 256), within 1.2% of it, so 1.0 T_c is
  essentially at the finite-size peak for those sizes (L = 64 was not
  measured in exp10 and its peak is likely further off). Expect 1.0 T_c to
  show critical slowing down (area growing with L at fixed rate), not a
  clean answer either way; 0.85 and 1.2 T_c are the nearest clean points.
- The ramp-rate unit is one sweep of a random-colour-order 4-colour
  Metropolis. V3 shows this unit is slightly slower kinetically than exp8's
  fixed even/odd checkerboard, so absolute areas at a given sweeps_per_step
  are not comparable with exp8's numbers; only the trends are.
- Metropolis is slow on this geometry (exp5's burn-in probe; V2 here needed
  ~10⁴ sweeps to equilibrate an L = 32 film from a random start at 1.2 T_c,
  B = 0.1). It is not: the relaxation probe shows zero-field relaxation
  times above 3 × 10⁴ sweeps at 1.2–1.5 T_c (Results), so no slope reaches
  −1 within 4096 sweeps per step.
- Loop areas are absolute-value shoelace areas, which have a positive
  thermal-noise floor (≈ 0.02 for ~10³ spins, clean reference). At
  1.5 T_c the L = 64 slowest-rate area (0.043) is only about twice that.
- 2D strip geometry (periodic x, open y), so this is a 2D-Ising-class
  system; nothing here bears on the 3D films.
