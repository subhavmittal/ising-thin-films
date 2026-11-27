# Experiment 22: Superparamagnetism of fragmented 3D BD films

Feeds manuscript Sec. IV.B. **Framing:** superparamagnetism (SPM) of
fragmented ultrathin films is known physics (e.g. Elmers et al., PRL 73, 898
(1994), Fe/W(110)). This experiment illustrates it on our grown films and
checks that it is consistent with the percolation picture of exp18/exp20. It
is not a novelty claim.

## Question

Below the BD percolation coverage (theta_c = 1.615 +/- 0.008, mean height 2.61;
exp20 Step 2) a 3D film is a set of finite pieces. exp18 found a pure Curie
law for such a film (h_nominal = 1, log-log slope -1.049), and exp19 showed
that below T ~ 0.4 each connected piece is internally ordered and acts as one
rigid superspin. Three questions follow:

1. **Hysteresis.** Does a fragmented film show the kinetic signature of SPM:
   a loop that closes at a blocking temperature T_B, with T_B moving down as
   the field ramp slows? Above percolation the loop should instead survive up
   to about T_c(h) of the connected film, and its collapse should depend less
   on the ramp rate.
2. **ZFC/FC.** Do zero-field-cooled and field-cooled curves show the SPM
   pattern (ZFC peak and ZFC-FC bifurcation at T_B, shifting with rate)?
3. **Equilibrium, parameter-free.** In the frozen regime (T << J) the
   equilibrium magnetisation of a film must be
   m(B) = (1/N) sum_c s_c tanh(s_c B / T),
   with s_c the exact connected-cluster sizes of the same geometry. Does the
   simulated m(B) match this realisation by realisation, and where does it
   stop matching as T rises (domain walls inside thin chain-like pieces; the
   giant cluster's own thermal disorder in percolated films)?

## Method

**Geometry.** 3D ballistic deposition at continuous coverage theta = N/L^2
(`growth_rules_3d.py`, rule `BD`, frozen copy from exp20). Lattice periodic
in x and z, open in y; the substrate is non-magnetic. Exchange graph: NN bonds
between occupied sites, J = 1 (same edge set as exp16-exp18 and exp20).
Coverages theta = 1.0, 1.3 (below theta_c) and 2.0, 3.0 (above). L = 64 is
the main size, L = 32 the size check.

| theta | regime | mean height | P = s_max/N at L=64 (exp20) | T_c of connected film (exp18, L=32 SW chi peak) |
|---|---|---|---|---|
| 1.0 | fragmented | 1.35 | 0.07 | none (Curie law) |
| 1.3 | fragmented, near threshold | 1.93 | 0.23 | none |
| 2.0 | percolated | 3.51 | 0.91 | T* = 0.78 |
| 3.0 | percolated | 6.15 | 0.97 | T* = 0.99 |

**Code.** Core modules copied verbatim (frozen snapshots):
`growth_rules_3d.py`, `cluster_stats.py` (exp20), `sw_cluster_3d_porous.py`
(exp18), `hysteresis_engine.py` (exp8). New physics lives only in
`spm_engine_3d.py`:
- *Metropolis* (loops and ZFC/FC; never SW, which erases metastability,
  exp8). This is the exp8 checkerboard engine moved to the porous 3D graph. The
  colour classes are the cubic parity (x + y + z) % 2. With even L and
  periodic x, z every NN bond joins opposite parities, so updating a whole
  class at once is exact sequential Metropolis (check V1). The colour order is
  randomised every sweep. Independent chains on one geometry (e.g. one per T)
  run as columns of one array. Neighbour sums are a sparse mat-mat product.
- *Swendsen-Wang in a field* (equilibrium m(B) only). Bonds between equal NN
  spins are activated with p = 1 - exp(-2/T). Each SW cluster (size n_c)
  then gets a new orientation by heat bath, P(+) = 1/(1 + exp(-2 B n_c / T)).
  The Zeeman term factorises over clusters in the Edwards-Sokal measure, so
  detailed balance is exact. At B = 0 this is the exp18 sw_sweep (check V5).

**Loop protocol (exp8).** Start from s = -1 at B = -B_max. Ramp
-B_max -> +B_max -> -B_max in steps dB, with `rate` Metropolis sweeps per
step. The state is carried over, never reset. m is the end-of-step snapshot.
Per (L, theta, replica, rate, T) we record: the signed area
int (M_down - M_up) dB; the coercive field H_c = (B_c,up - B_c,down)/2 from
the zero crossings; the remanence M_r = (M_down(0) - M_up(0))/2; and the
saturation values at +/-B_max. Full curves for every unit go to
`data/curves/`.

**ZFC/FC protocol.** ZFC: start from a random (infinite-T) state, quench to
T = 0.10 at B = 0 and hold for `rate` sweeps, then switch on B_small and warm
in steps of 0.05 to T = 1.80, with `rate` sweeps per step. FC: start from a
random state at T = 1.80 in B_small and cool through the same grid. We
record the mean m over each step's sweeps (`m_*_avg`) and the end-of-step
snapshot. Each (geometry, rate) gets 8 independent thermal histories.

**Equilibrium m(B).** Field-SW from an ordered start, 100 + 400 sweeps, on a
grid T in {0.1, 0.2, 0.3, 0.5, 0.8} x B/T in {1e-4 ... 3} (10 values, log
spaced). The SEM comes from 10 batch means. The tanh prediction is computed
from the exact cluster sizes of the same film (`data/cluster_sizes/`).

**Seeding.** Every random stream is `SeedSequence(20261124,
spawn_key=(L, round(100 theta), replica, task[, rate]))`. Task 0 is the
geometry, 1 loops, 2 ZFC/FC, 3 equilibrium SW. This is the same spawn tree
as `SeedSequence(MASTER_SEED).spawn(...)`, keyed by parameter value. So all
units of one (L, theta, replica) see the identical film (paired across T,
rate and protocol), and extending any grid reuses the same disorder. The
master seed and full config are in `data/metadata.json`.

## Validation (`validate.py`, `validate.log`, `data/validation.json`; all passed)

| ID | Check | Result |
|---|---|---|
| V1 | (a) No intra-class bonds for the parity colouring, on all 120 production geometries | 0 intra-class bonds |
| V2 | Edge set: clusters from `build_lattice` = clusters from exp20's `cluster_stats` | identical on all 120 geometries |
| V3 | (d) Deposition reproduces exp20's giant fraction P and mean height (15 production replicas vs exp20's 100) | all within 1.6 sigma: L=64: P = 0.074 / 0.285 / 0.906 / 0.973 (exp20 0.072 / 0.233 / 0.908 / 0.973) at theta = 1.0 / 1.3 / 2.0 / 3.0; L=32: 0.173 / 0.422 / 0.901 / 0.967 (exp20 0.185 / 0.439 / 0.910 / 0.973); mean heights agree to 0.04 |
| V4a | (c) Exact enumeration (2^18 states) on a frozen L=6, theta=0.5 film, N=18, pieces of 8/4/3/2/1 sites: max over B/T in [0.003, 3] of the gap between exact m and sum s tanh(sB/T)/N | 1.8e-15 (T=0.05), 2.8e-9 (0.1), 6.2e-5 (0.2), 1.7e-3 (0.3), 2.4e-2 (0.5), 0.14 (1.0). The formula becomes exact as T -> 0 and fails by T ~ 0.5 |
| V4b | (b) Field-SW vs exact m on the same film, T = 0.1-4, B = 0.05, 0.3 (10 points) | max abs z = 2.07 |
| V4c | Metropolis vs exact m, T = 1, 2, 4 (6 points) | max abs z = 2.28 in the stored run; a rerun with 256 chains x 10^4 sweeps gave max abs z = 1.21, mean z = -0.28 (no bias) |
| V5 | (b) Field-SW vs Metropolis on a larger frozen film (L=16, theta=2.0, N=512; this realisation has P=0.49), T = 1.5, 2.5, B = 0.05, 0.2 | max abs z = 0.68 |
| V5 | B = 0: field-SW <m^2> vs the exp18 `sw_sweep` (frozen copy), T = 1.0 | 0.09717(127) vs 0.09663(85), z = +0.35 |
| (e) | `--quick` smoke test of `run_study.py` and `analyze_and_plot.py` end to end | ran; outputs have the `quick_` prefix |

## Design probes (single geometry per theta, L = 64; scratch runs, not production data)

These probes used one film per coverage, the earlier (functionally identical)
Metropolis implementation, B_max = 3 and dB = 0.05. They set the grid and are
not results.

**Saturation field.** At T = 0.1 (fastest rates, 4 and 32 sweeps/step) the
up branch reaches m > 0.999 by B = 1.8-2.0 for theta = 1.0 and 3.0. So
B_max = 2.5 saturates the coldest loops with margin. The `M_sat_*` columns
record this for every production loop.

**Loop area vs rate** (theta = 1.0 above theta = 3.0, sweeps per step 4 / 16 / 64 / 256):

| T | 0.2 | 0.5 | 0.8 | 1.0 | 1.2 | 1.5 |
|---|---|---|---|---|---|---|
| theta=1.0 | 3.28 / 2.77 / 2.35 / 1.96 | 1.99 / 1.34 / 0.92 / 0.60 | 1.07 / 0.60 / 0.31 / 0.15 | 0.68 / 0.33 / 0.11 / 0.03 | 0.44 / 0.15 / 0.04 / 0.00 | 0.18 / 0.05 / 0.00 / 0.00 |
| theta=3.0 | 3.55 / 3.09 / 2.65 / 2.26 | 2.52 / 1.80 / 1.31 / 0.96 | 1.64 / 1.06 / 0.66 / 0.42 | 1.20 / 0.73 / 0.41 / 0.22 | 0.83 / 0.45 / 0.21 / 0.09 | 0.47 / 0.18 / 0.04 / 0.03 |

What the probes showed (one film each, so only indicative):
- The fragmented film's loop closes (area < 0.05) at about T = 1.35 / 1.15 /
  0.95 for 16 / 64 / 256 sweeps per step. That is a clear downward shift
  with slower ramps. At 4 sweeps per step it is still open at T = 1.5.
- Over the 64x rate range, area(256)/area(4) at T = 0.8 / 1.0 is 0.14 /
  0.045 for theta = 1.0 but 0.25 / 0.19 for theta = 3.0. At T = 0.5 the two
  films are similar (0.30 vs 0.38). At low T both films are blocked, so they
  look alike.
- **At Monte Carlo time scales the fragments' T_B is not "well below" T_c of
  the percolated films.** It reaches about 0.95 only at the slowest rate,
  similar to T_c ≈ 0.8-1.0 (exp18). The fragments are compact multi-site
  chunks (exp20), and their reversal barriers are several J. The production
  run measures how T_B(rate) continues; the 1/T_B vs ln(rate) slope gives the
  effective barrier.
- The percolated film's loop also stays open above its T_c at fast rates
  (dynamic hysteresis in the paramagnet; cf. exp8 2D at T = 3.5). An
  absolute-threshold T_B is therefore above T_c for theta = 2, 3. This is why
  the analysis also plots the paired rate sensitivity area(256)/area(4)
  against T.
- An extra probe at 1024 sweeps/step (theta = 1.0 only) gave areas 0.38 /
  0.06 / 0.003 at T = 0.5 / 0.8 / 1.0, so the loop closes at T ≈ 0.82. The
  fragmented film's probe T_B is therefore 1.35 / 1.15 / 0.95 / 0.82 at
  16 / 64 / 256 / 1024 sweeps per step. It keeps falling as the ramp slows.

**ZFC/FC** (theta = 1.0, 100 sweeps per T step, 8 histories). B_small =
0.01: the ZFC signal (~0.1) was comparable to the history-to-history SEM
(0.02). B_small = 0.03: ZFC peak ≈ 0.31 at T ≈ 1.0, ZFC and FC merge at
T ≈ 1.0-1.1, FC(0.1) = 0.63 (moderately non-linear). Production uses
B_small = 0.02 as a compromise between linearity and signal.

**Cost.** Metropolis cost about 0.05 us per site per chain per sweep under
heavy shared-machine load (load average about 40 on 8 cores). At launch the
load had fallen to about 5 and the first production units ran at about
0.015 us. A rate of 1024 for all 15 replicas would add about 1.6e12
site-sweeps, so it runs on 6 replicas at L = 64 only.

## Production design

| Item | Value |
|---|---|
| Coverages | theta = 1.0, 1.3, 2.0, 3.0 |
| Sizes | L = 64 (main), 32 (size check) |
| Replicas | 15 independent films per (L, theta); every protocol on the same 15 films |
| Loops | T = 0.1-1.2 in steps of 0.1, then 1.35, 1.5, 1.75, 2.0, 2.5 (17 values); rates 4, 16, 64, 256 sweeps/step (all replicas, both L), plus 1024 sweeps/step on replicas 0-5 at L = 64; B_max = 2.5, dB = 0.05 (202 steps per loop) |
| ZFC/FC | L = 64 only; T = 0.10-1.80 in steps of 0.05 (35 values); 100 and 1000 sweeps per T step; B_small = 0.02; 8 thermal histories per film |
| Equilibrium | both L; T in {0.1, 0.2, 0.3, 0.5, 0.8} x B/T in {1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1, 3}; field-SW 100 + 400 sweeps |
| Units | 744 (120 geometry+equilibrium, 504 loop, 120 ZFC/FC); geometry units first, then longest first; 2 worker processes |
| Cost | about 1.6e12 site-sweeps: about 3.5 h wall on 2 workers at the launch speed (0.015 us), up to about 11 h if the machine returns to load about 40 (0.05 us) |
| Master seed | 20261124 |

The run is resumable: `python3 run_study.py --resume` skips the units listed
in `data/done_units.txt`.

**Launch history.** The first launch (`run_study_first_launch.log`) finished
2 units (theta = 3.0, L = 64, rate 256, replicas 0 and 1). It was then
stopped to add the 1024 subset and to put the geometry units first, and
restarted with `--resume`. The seeds are value-keyed, so the 2 finished
units are identical to what the final config would produce.

**Extensions (not run).** Because seeds are keyed by rate value, a slower
rate (e.g. 4096 sweeps/step) or more replicas at 1024 can be added later on
the identical films.

## Results

### 1. Equilibrium tanh check (`figures/eq_tanh_check.png`)

We compare field-SW m against (1/N) sum_c s_c tanh(s_c B/T), computed from
each film's own cluster sizes, at 10 values of B/T in [1e-4, 3] and 15 films
per point. The residual is m_SW - m_tanh and z = residual / batch-means SEM.
The table gives the mean residual, with the median |z| in brackets:

| T | theta=1.0 | theta=1.3 | theta=2.0 | theta=3.0 |
|---|---|---|---|---|
| 0.1 | -0.0000 (0.69) | -0.0002 (0.64) | -0.0004 (0.67) | -0.0012 (0.73) |
| 0.2 | -0.0003 (0.67) | -0.0001 (0.77) | -0.0010 (0.66) | -0.0008 (0.95) |
| 0.3 | -0.0018 (1.29) | -0.0044 (1.33) | -0.0026 (3.37) | -0.0017 (5.08) |
| 0.5 | -0.022 (10.7) | -0.051 (19.6) | -0.035 (27.4) | -0.020 (47.3) |
| 0.8 | -0.080 (41) | -0.158 (66) | -0.231 (76) | -0.113 (102) |

- **T = 0.1-0.2: the formula holds with no free parameter**, film by film.
  The median |z| is 0.64-0.95; a pure Gaussian gives 0.674.
- At T = 0.3 a small systematic deficit appears (0.2-0.4% of m). It is
  resolved first in the percolated films, where the large clusters average
  down the noise.
- By T = 0.5 the deficit is 2-5%, and by T = 0.8 it is 8-23%. Thermal domain
  walls inside pieces lower m below the rigid-superspin value. Below
  percolation, theta = 1.3 (larger, more chain-like pieces) deviates more
  than theta = 1.0. Above it, the giant cluster's own thermal disorder near
  T_c ≈ 0.8-1.0 dominates.
- This matches the exact-enumeration result V4a (formula exact as T -> 0,
  off by 2.4e-2 at T = 0.5). It also confirms that the field-SW code
  equilibrates the fragments.

L = 32 gives the same picture. The mean residual at T = 0.1-0.2 is within
0.0035 of zero for every theta, with median |z| 0.63-0.82. At T = 0.3 the
mean residual is -0.0008 to -0.0037. At T = 0.5 it is -0.016 to -0.038, and at
T = 0.8 it is -0.08 to -0.16.

Production geometry (L = 64, 15 films): P = 0.074 / 0.285 / 0.906 / 0.973;
sum s^2/N = 79 / 659 / 6746 / 11633; S' (finite fragments only) = 53 / 157 /
5.7 / 0.31; singleton share 2.5 / 1.6 / 1.0 / 0.7%.

### 2. Hysteresis loops (`figures/loops_below_vs_above.png`, `loop_area_vs_T.png`, `remanence_rate_sensitivity.png`, `coercivity_remanence.png`)

Run: 744 units in 20,475 s (5.7 h) on 2 workers. Every loop saturates at
the coldest T: M = 1.000 at +/-B_max for T <= 0.2. The smallest saturation
value anywhere is 0.90, at T = 2.5, where equilibrium m(B = 2.5) < 1.

**Blocking temperature vs rate.** T_B is the T where the replica-mean loop
area falls below 0.05. Errors are bootstrap SEMs over films. The 1024 rate
uses 6 films; the other rates use 15.

| L = 64, sweeps/step | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|
| theta = 1.0 | 2.008(30) | 1.487(10) | 1.191(7) | 0.987(5) | 0.846(9) |
| theta = 1.3 | 2.238(26) | 1.649(9) | 1.327(6) | 1.117(11) | 0.952(10) |
| theta = 2.0 | 2.387(15) | 1.750(9) | 1.467(9) | 1.249(6) | 1.095(9) |
| theta = 3.0 | 2.412(12) | 1.855(11) | 1.503(10) | 1.320(5) | 1.156(7) |

**Néel–Arrhenius test** (last panel of `loop_area_vs_T.png`). If blocking
happens when tau_0 exp(E/T_B) equals the time per field step (∝ rate), then
1/T_B = a + ln(rate)/E. We fit 1/T_B with weights and add a quadratic term
to test for curvature.

| theta | E (units of J) | chi^2 / dof | quadratic coefficient | Arrhenius? |
|---|---|---|---|---|
| 1.0 | 8.11 +/- 0.11 | 0.4 / 3 | -0.0000 +/- 0.0011 | yes, straight over 2.4 decades |
| 1.3 | 9.24 +/- 0.14 | 3.3 / 3 | -0.0011 +/- 0.0009 | yes |
| 2.0 | (11.1) | 55.3 / 3 | -0.0037 +/- 0.0006 (6 sigma) | no: 1/T_B bends over |
| 3.0 | (12.2) | 28.8 / 3 | -0.0024 +/- 0.0005 (5 sigma) | no: 1/T_B bends over |

**This is the cleanest discriminator in the run.** The fragmented films
follow Arrhenius blocking with one effective barrier, E ≈ 8-9 J. That is
the superparamagnetic signature: a finite piece reverses over a finite
barrier, so T_B -> 0 logarithmically as the ramp slows. In the percolated
films T_B falls more slowly than Arrhenius as the ramp slows, so it is
heading for a finite floor. That is what a connected film with a real T_c
should do, since its reversal barrier grows with the film's area. The
percolated films' T_B is still 1.10-1.16 at 1024 sweeps/step, above the
exp18 L = 32 estimates of T_c (0.78 and 0.99). So we see only the start of
the bend, not the floor itself.

**Extrapolation to laboratory time scales (fragmented films only; rough).**
- Assumptions:
  1. One Metropolis sweep corresponds to a microscopic attempt time
     tau_0 ≈ 1e-12 to 1e-10 s. Metropolis is not real dynamics, so this
     mapping is the weakest link.
  2. A lab field step lasts 1-100 s, so a lab "rate" is about 1e9 to 1e14
     sweeps per step.
  3. The single effective barrier E stays the same over 8-10 more decades
     of time. In reality a distribution of fragment barriers would make the
     slow end probe the largest pieces.
  4. The field ramp lowers the barriers in the same way at all rates.
  5. T_B keeps the same area-threshold definition.
- Under these assumptions T_B(theta = 1.0) ≈ 0.35 / 0.27 / 0.23 at 1e9 /
  1e12 / 1e14 sweeps per step. For theta = 1.3 it is 0.39 / 0.30 / 0.26.
- So at lab time scales the fragmented film blocks at about 1/3 to 1/4 of
  T_c of the percolated films (0.78-0.99, exp18). This is the textbook SPM
  separation, which the Monte Carlo time window by itself does not reach.
  The same fit must not be applied to theta = 2.0 or 3.0 (non-Arrhenius).

**Paired rate sensitivity.** Each film is compared with itself at the
slowest and fastest rate.
- *Loop area* ratio area(1024)/area(4) at T = 0.5 / 0.8 / 1.0: 0.21 / 0.06 /
  0.016 (theta = 1.0) against 0.28 / 0.16 / 0.10 (theta = 3.0). With 15
  films, area(256)/area(4) at T = 0.8 is 0.140, 0.183, 0.232 and 0.259 for
  theta = 1.0 / 1.3 / 2.0 / 3.0 (all +/- 0.003). The ordering is
  systematic, but the curves look alike because the area is dominated by the
  coercive width. H_c is strongly rate-dependent in every film
  (`coercivity_remanence.png`).
- *Remanence* separates the two regimes much more clearly. The ratio
  M_r(1024)/M_r(4), per film:

| T | 0.5 | 0.7 | 0.8 | 1.0 | 1.1 | 1.2 |
|---|---|---|---|---|---|---|
| theta = 1.0 | 0.83(1) | 0.57(1) | 0.37(3) | 0.12(1) | 0.06(2) | -0.02(4) |
| theta = 1.3 | 0.91(1) | 0.76(1) | 0.67(2) | 0.32(2) | 0.11(4) | 0.02(4) |
| theta = 2.0 | 0.97(0) | 0.89(1) | 0.84(1) | 0.62(2) | 0.48(3) | 0.25(5) |
| theta = 3.0 | 0.98(0) | 0.95(1) | 0.92(0) | 0.80(1) | 0.64(2) | 0.45(3) |

  At T = 0.8 a 256x slower ramp removes 63% of the fragmented film's
  remanence but only 8% of the theta = 3.0 film's. This matches the
  prediction "far less rate-sensitive above percolation".

**Coercivity and remanence trends.**
- At T = 0.1 all films have H_c ≈ 0.94-0.98 (4 sweeps/step) and
  0.68-0.74 (1024), with M_r ≈ 0.99. The pieces are frozen and switch by
  nucleation at low-coordination sites, much the same in every film.
- H_c falls with T and with slower ramps everywhere, and slightly faster
  for the fragmented films. At T = 0.5, 1024 sweeps/step: H_c = 0.111 /
  0.136 / 0.173 / 0.189 for theta = 1.0 / 1.3 / 2.0 / 3.0.
- At T = 1.0, 1024 sweeps/step: M_r = 0.079 / 0.231 / 0.499 / 0.660.
- At slow ramps and T >= 0.8 the fragmented film's loop collapses onto the
  field-SW equilibrium curve (`loops_below_vs_above.png`, row T = 0.8). That
  is reversible superparamagnetic response. The theta = 3.0 loop is still
  open around a step-like equilibrium curve there.

**Size check (`size_check_L32_L64.png`).** Loop areas at L = 32 and 64 agree
within about 2 SEM at every theta, T and rate. The largest gaps (about 2.1
sigma) are at theta = 1.3, the one coverage whose geometry itself changes
with L near threshold (P = 0.42 vs 0.29). Examples at 256 sweeps/step,
T = 0.7: 0.265(10) vs 0.260(6) (theta = 1.0) and 0.557(10) vs 0.566(4)
(theta = 3.0). T_B agrees to 0.045 or better, within 1.5 combined SEM except
theta = 1.3 at 16 sweeps/step (1.616 vs 1.649, 2.3 sigma). For the fragmented films this
is expected, since the pieces are much smaller than L. For the percolated
films it means that, at these rates and sizes, reversal proceeds by
nucleating many droplets. The loop area does not grow with L. The size
dependence of the barrier that sets the percolated films' floor is not
visible between L = 32 and 64.

### 3. ZFC/FC (`figures/zfc_fc.png`)

After the B = 0 quench, m = 0.000 +/- 0.05 for all films: the pieces froze
in random orientations. In every film ZFC rises from ≈ 0.02 at T = 0.1 to a
peak, then merges with FC. FC grows monotonically on cooling and
flattens below T_B.

| L = 64 | ZFC peak, 100 / 1000 sweeps per T | T_irr (FC - ZFC > 2 SEM), 100 / 1000 | FC(T = 0.1), 100 / 1000 |
|---|---|---|---|
| theta = 1.0 | 0.97 / 0.82 | 1.00 / 1.05 | 0.45 / 0.63 |
| theta = 1.3 | 1.05 / 0.92 | 1.20 / 1.05 | 0.57 / 0.75 |
| theta = 2.0 | 1.15 / 1.03 | 1.25 / 1.15 | 0.74 / 0.90 |
| theta = 3.0 | 1.24 / 1.09 | 1.35 / 1.20 | 0.84 / 0.96 |

- The ZFC peak moves down by 0.13-0.15 for a 10x slower T ramp at every
  theta. All peaks are interior and pass the exp6 guard. The grid step is
  0.05, and peaks are refined by a quadratic.
- The fragmented ZFC peaks (0.82-0.97) sit close to the loop T_B at
  comparable observation times. For example, theta = 1.0 at 1000 sweeps per
  T gives 0.82, against 0.85 for loops at 1024 sweeps per step.
- FC(0.1) is higher at the slower rate. Slower cooling lets the pieces
  follow equilibrium polarisation down to a lower freezing T.
- T_irr sits 0.05-0.15 above the ZFC peak. Its rate dependence is not
  monotonic for theta = 1.0 (1.00 -> 1.05). The 2-SEM criterion picks up
  smaller differences in the less noisy 1000-sweep data, so T_irr is the
  less reliable of the two ZFC/FC temperatures.
- **ZFC/FC alone does not separate the regimes at Monte Carlo time scales.**
  The percolated films give the same peak-and-bifurcation shape, with a
  similar rate shift, about 0.2-0.3 higher in T. That is the giant cluster's
  frozen domain state relaxing near and above its T_c. Only the rate
  dependence over several decades (Arrhenius vs bending) distinguishes them.

### What did not come out as expected

1. **At Monte Carlo rates T_B is not "well below" the percolated films'
   T_c.** The fragments are compact chunks (exp20) with effective barriers
   of about 8-9 J, so they stay blocked up to T ≈ 0.85-0.95 even at the
   slowest ramp. The SPM separation T_B << T_c shows up only after the
   Arrhenius extrapolation to lab time scales, with its stated assumptions.
2. **The percolated films' loops and ZFC/FC curves are also rate-dependent
   and also close above their T_c** (dynamic hysteresis plus critical
   slowing down at L = 64). Their absolute-threshold "T_B" lies above every
   fragmented film's at every rate. The loop area and the ZFC peak alone do
   not distinguish the regimes. The discriminators are the curvature of
   1/T_B vs ln(rate) and the rate sensitivity of the remanence.
3. **No L dependence between 32 and 64 even above percolation**, so the
   "barrier grows with L" argument for the percolated films rests on the
   non-Arrhenius curvature, not on a direct size effect.
4. The T_c values quoted for the percolated films come from exp18 (L = 32,
   integer layers). No T_c at L = 64 was measured here.

### Figures for the manuscript (suggested)

- `loop_area_vs_T.png`, last panel (Néel–Arrhenius plot of 1/T_B vs
  ln(rate)): straight for theta < theta_c, bending for theta > theta_c.
- `remanence_rate_sensitivity.png`, right panel (paired
  M_r(1024)/M_r(4) vs T).
- `loops_below_vs_above.png`, theta = 1.0 vs 3.0 columns at T = 0.2 and 0.8
  (blocked loop -> reversible approach to the equilibrium curve), or
  `eq_tanh_check.png` theta = 1.0 panel as the parameter-free equilibrium
  check.
## Caveats

- The "T_B" defined by a loop-area threshold depends on the threshold and on
  the MC time scale (sweeps, not seconds). Only its *shift* with rate, and
  its relation to T_c of the percolated films at the same rates, are
  meaningful.
- In a finite system every loop closes at a slow enough rate (brief framing
  constraint 5). The contrast we test is how strongly the collapse depends on
  the rate, not whether a loop exists.
- theta = 1.3 at L = 64 has a largest piece of about 25% of the film
  (exp20: 0.23). It is below theta_c but close to it, so its blocking
  temperatures are spread widely.
- The percolated films also contain finite fragments (3-9% of sites), so
  their response mixes a ferromagnetic and a small SPM part.
