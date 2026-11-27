# Experiment 20: Do growth rules leave a magnetic fingerprint beyond connectivity?

## Question

Non-percolated films are superparamagnetic. The low-T Curie term counts the
disconnected fragments (report Section 9). The open question is this: **at
the same connectivity, do different growth processes break films into
different fragment-size statistics?** If they do, the low-T magnetic response
carries information about *how* a film grew, beyond how connected it is.

This experiment is **geometry only (no Monte Carlo)**. In the frozen
low-T regime, the Swendsen–Wang result equals exact cluster counting on the
exchange graph; this was verified for exp19. So cluster statistics of the
grown films answer the question directly and cheaply. Monte Carlo is
justified only if this test finds a difference.

## Growth rules (3D films, L x L substrate, periodic laterally, open in height)

All rules deposit a *continuous* coverage theta = N_particles / L^2 (not
integer layers), so connectivity can be swept smoothly through threshold.

| Rule | Description | Porosity |
|---|---|---|
| `BD` | Ballistic deposition, 4-neighbour lateral sticking (exp15/exp18 rule) | highest |
| `BDSTICK p` | Falls down its column; at each level where a lateral neighbour is occupied it sticks with probability p, otherwise keeps falling; lands on its own column top if it never sticks. p=1 reproduces BD exactly | tunable |
| `MIX q` | Each particle does BD with probability q, otherwise random deposition (RD, lands on its own column top) | tunable |
| `RAND H` | Control: uncorrelated random site dilution of a slab of fixed thickness H, density rho = theta/H | none (uncorrelated) |

Production set: `BD`, `BDSTICK 0.5`, `BDSTICK 0.2`, `MIX 0.5`, `RAND 4`.

## Exchange graph

Nearest-neighbour bonds between occupied sites: lateral (x, z) periodic and
vertical (y) open. The substrate is non-magnetic, so a particle resting only
on the substrate is not bonded to anything. This is exactly the graph used by
`sw_cluster_3d_porous.py` (exp16–exp18) and `percolation_check_3d.py`
(exp18).

## Observables (per film)

- N, mean and max column height, density rho = N / (L^2 x mean height), and
  porosity 1 - rho.
- P = s_max / N: the giant-cluster fraction, i.e. connectivity.
- **S' = sum over non-largest clusters of s^2, divided by N.** This is the
  percolation susceptibility, i.e. the mean finite-fragment size.
  **Primary observable.** Physically it is the low-T Curie amplitude of the
  fragments that stay superparamagnetic once the giant cluster has ordered.
- sum of s^2 over all clusters, divided by N. This is the zero-field
  <M^2>-based Curie amplitude. It is reported, but it is approximately
  N P^2 above threshold, so trivially tied to P.
- Number of clusters per substrate site, and the cluster-size distribution
  n_s (log2 bins, accumulated per (rule, theta, L)).

## Decision criteria (pre-registered)

1. **Primary test.** Plot S' against P for each rule at L = 64 and 128, with
   SEM over replicas.
   - If all rules agree within about 2 SEM over P in [0.1, 0.9], the low-T
     response sees **connectivity only**. That is a clean negative result.
   - If they separate by more than 3 SEM, and the separation does not shrink
     as L grows, that is a **fingerprint candidate**.
2. **Interpretation test (universality).** For short-range-correlated
   disorder, percolation scaling predicts that S'/(N P^2), plotted against P,
   is the same curve for all rules **up to a single rescaling of the P axis**
   (a non-universal metric factor b_rule; two-scale-factor universality).
   - Collapse after one rescaling: same universality class. The growth
     fingerprint then lives only in non-universal amplitudes (b_rule) and
     thresholds (theta_c, rho_c). Smaller, but still reportable.
   - No collapse (a shape difference): growth correlations change the
     fragmentation physics. This is the strong result.
3. Thresholds theta_c and rho_c will certainly differ between rules. **That
   alone is not evidence**, since it says nothing beyond connectivity.

## Validation (`validate.py`, must pass before production)

| ID | Check | Pass condition |
|---|---|---|
| V1 | Cluster code on random site percolation: P L^(beta/nu) curves for several L cross at p_c (3D cube: 0.3116, beta/nu = 0.477; 2D monolayer: 0.5927, beta/nu = 5/48) | crossing within about 0.01 of p_c |
| V2 | BD at integer coverage reproduces exp18 (L=32: giant fraction 0.19 / 0.92 / 0.97 and mean height 1.35 / 3.5 / 6.1 at 1 / 2 / 3 layers) | within 3 SEM |
| V3 | Limits: BDSTICK p=1 and MIX q=1 give occupancy *identical* to BD for the same seed; MIX q=0 (RD) has zero porosity | exact |
| V4 | Physical consistency: occupied count = N, and every particle is supported (substrate, the site below, or a lateral neighbour at the same height) | exact |
| V5 | Porosity ordering: BD > BDSTICK 0.5 > BDSTICK 0.2 > RD = 0 at fixed theta | holds |
| V6 | Timing at L=128, theta=3 for each rule, used to project production cost | reported |

## Validation results (2026-10-11): all passed

| ID | Result |
|---|---|
| V1 | 3D cube: crossing at p = 0.3114 (exact 0.3116). 2D monolayer: 0.5898 (exact 0.5927). Both within 0.01 |
| V2 | At theta = 1, same seed: the film is *identical* to exp18's `deposit_multilayer_3d`. At 1 / 2 / 3 layers: P = 0.169 / 0.918 / 0.973 (exp18: 0.174 / 0.926 / 0.969); mean height 1.35 / 3.51 / 6.15 (exp18 values matched exactly) |
| V3 | BDSTICK p=1 and MIX q=1 give occupancy identical to BD; RD porosity is exactly 0 |
| V4 | Occupancy count and support rule hold for every rule |
| V5 | Porosity at theta = 2, L = 64: BD 0.428 > BDSTICK 0.5 0.288 > BDSTICK 0.2 0.142 > RD 0.000 |
| V6 | L = 128, theta = 3: under 0.1 s per film for every rule, so the geometry-only test is cheap |

The full output is in `data/validation.json`. The `--quick` smoke test of
`run_study.py` and `analyze_and_plot.py` ran end to end (outputs have the
`quick_` prefix).

## Production grid

theta = 0.1 to 3.0 in steps of 0.1 (30 points); L in {32, 64, 128, 256}; 100
replicas; 5 rules. That is 600 units, or 60,000 films. Seeds come from
`SeedSequence(20261012).spawn(...)`. The cheap V6 timings allowed raising L
to 256 and the replica count to 100. Estimated cost: about 5–10 minutes on
8 workers.

## Step 1 results: coarse production run (2026-10-12)

The run finished cleanly: 600 units, 60,000 films, 571 s on 8 workers.
Analysis: `analyze_and_plot.py` produces `data/summary.json` and `figures/`.

**The pre-registered primary statistic fired, but it is not trustworthy in
the threshold region.** Every rule separates from BD by a max z of 7–15
combined SEMs at L = 128 and 256. But the coverage grid (step 0.1) badly
under-resolves the threshold:
- at L = 256, P jumps from about 0.05 to about 0.75 within one step for most
  rules;
- so the P = 0.1–0.8 part of the S'(P) curve has only 1–2 real points per
  rule, joined by straight-line interpolation;
- the max-z statistic is therefore dominated by interpolation, not data.

This is the project's known grid under-resolution pitfall (exp9 / exp10 /
exp14). **No conclusion about the near-threshold region is drawn from Step 1.**

**Well-resolved result on the connected side (P > 0.85).**
- At matched P, the uncorrelated `RAND 4` control has about 10x smaller S'
  than every growth rule.
- `BD`, `BDSTICK 0.5`, `BDSTICK 0.2` and `MIX 0.5` nearly coincide with each
  other.
- A diagnostic on L = 128 films at P ≈ 0.94–0.99 shows why: the finite
  fragments of grown films are mostly multi-site chunks (detached overhang
  and column pieces). Only 12–18% are isolated single sites, against 59% for
  random dilution.
- Substrate-layer debris accounts for only about 34–47% of fragment sites,
  and does so in *both* kinds of film.

So on the connected side the signal is **grown vs random**, not one growth
rule vs another.

**The universality-rescale test is not interpretable yet.** It was run on the
same coarse grid and used only a horizontal P-axis rescale. A proper
finite-size-scaling comparison is needed.

## Step 2: design and validation (2026-10-12)

The design was refined during validation:
- **Threshold estimator.** U = S'/(N P^2) (the metric factor cancels, so it
  is Binder-like) locates theta_c correctly. But the per-film U at threshold
  is heavy-tailed (median 0.02, mean 0.16, max 1.6), so U* has a 70% error.
- **Q = <s2/s1> added** (second-largest over largest cluster). It is bounded,
  less noisy, crosses at theta_c, and its crossing value Q* is universal.
  Q* is the primary universality test; U* is kept because it is the
  magnetically meaningful quantity.
- **More replicas instead of larger L.** L in {64, 128, 256} with 400
  replicas, rather than adding L = 512, because Q* precision is limited by
  replicas.

Validation (`validate_step2.py`, `data/validation_step2.json`):

| ID | Result |
|---|---|
| V7 | RAND 1 (2D monolayer, exact 0.5927): theta_c from Q = 0.5951 +/- 0.0021, from U = 0.5953, from P L^(5/48) = 0.5934. PASS (all within 0.005) |
| V8 | RAND 2 (bilayer): theta_c = 0.9523; Q* = 0.114 +/- 0.017 vs monolayer 0.100 +/- 0.033, 0.4 sigma apart, consistent with universality |

## Step 2 results (2026-10-12)

The run finished cleanly: 1,464 units, 585,600 films, about 80 min on 8
workers (`run_step2.py`). Analysis: `analyze_step2.py` produces
`data/step2_summary.json`, `analyze_step2.log` and `figures/step2_*`.

**Sanity.**
- The internal control RAND 1 (2D monolayer) gives theta_c = 0.5923 +/-
  0.0016 (exact 0.5927).
- Three independent threshold estimators (Q, U and P L^(5/48) crossings)
  agree to within about 0.003 for every rule.
- Edge check: every S' peak lies inside its window except BD at L = 64,
  which is the smallest size. The thresholds come from crossings, which are
  interior.

**Thresholds** (Q crossing, L = 128/256):

| Rule | theta_c | density at theta_c | mean height at theta_c | Q* | U* |
|---|---|---|---|---|---|
| BD | 1.615 +/- 0.008 | 0.62 | 2.61 | 0.127 +/- 0.026 | 0.024 +/- 0.008 |
| BDSTICK 0.5 | 1.155 +/- 0.005 | 0.83 | 1.39 | 0.132 +/- 0.029 | 0.026 +/- 0.009 |
| BDSTICK 0.2 | 0.985 +/- 0.005 | 0.94 | 1.05 | 0.103 +/- 0.025 | 0.018 +/- 0.008 |
| MIX 0.5 | 1.109 +/- 0.005 | 0.85 | 1.30 | 0.151 +/- 0.033 | 0.031 +/- 0.011 |
| RAND 1 | 0.592 +/- 0.002 | 1.00* | 0.59 | 0.164 +/- 0.028 | 0.032 +/- 0.010 |
| RAND 2 | 0.950 +/- 0.002 | 0.79* | 1.20 | 0.146 +/- 0.027 | 0.031 +/- 0.007 |
| RAND 3 | 1.280 +/- 0.003 | 0.67* | 1.91 | 0.117 +/- 0.030 | 0.020 +/- 0.010 |
| RAND 4 | 1.597 +/- 0.003 | 0.59* | 2.69 | 0.148 +/- 0.017 | 0.030 +/- 0.006 |

(*For RAND, "density" is N / (L^2 x mean column height), not the slab fill
fraction rho = theta/H.)

**Result 1: same universality class at threshold.** All eight rules have Q*
and U* consistent with one another, within about 1.5 sigma (precision about
20%). There is no evidence that growth changes the fragmentation physics at
threshold. Within this precision, every rule is 2D percolation.

**Result 2: growth vs thickness at matched connectivity** (L = 256, P in
[0.1, 0.9], fine windows):
- BDSTICK 0.5, BDSTICK 0.2 and MIX 0.5 each match an uncorrelated random
  slab of comparable thickness within about 10% (median z = 1.5–1.7):
  BDSTICK 0.5 vs RAND 3 (9%), BDSTICK 0.2 vs RAND 2 (11%), MIX 0.5 vs RAND 3
  (9%). These three rules also agree with each other within 5–11%. So for
  mildly correlated growth, the low-T fragment response is set by
  **connectivity plus thickness only**.
- **BD is the exception.**
  - Its S' at matched P is 1.4–1.5x larger than *both* bracketing controls,
    RAND 3 (h = 1.91) and RAND 4 (h = 2.69), at 100% of the P values.
  - It differs from the other growth rules by 33–49%.
  - No random-slab thickness can reproduce BD's curve. At mid P (0.15–0.6)
    thicker slabs have larger S', so matching would need H > 4. At high P
    (> 0.65) thinner slabs have larger S', so matching would need H < 1.
  - BD's strongly overhang-rich growth leaves **larger detached fragments
    than any uncorrelated slab at the same connectivity**. This is
    consistent with the Step 1 diagnostic: grown fragments are mostly
    multi-site chunks.
  - Because Q* is unchanged, this is a **non-universal amplitude**
    difference, not a new universality class.

**Interpretation against the pre-registered criteria.** This is a
fingerprint candidate of the "same class, different amplitude" type
(criterion 2, first case), and only for the most strongly correlated growth
rule. Mild growth correlations are invisible beyond connectivity and
thickness.

**Open checks before claiming this result:**
1. ~~Random controls with H = 5–8~~ **Done (Step 2b, below).** It refined
   the claim: thickness cannot reproduce BD on the connected side, but can
   on the fragmented side.
2. Q* precision is about 20%. A smaller class difference would need far
   more replicas.
3. ~~An L-dependence check of the BD excess~~ **Done.** The median
   S'(BD)/S'(RAND 3) is 1.57 / 1.40 / 1.46 at L = 64 / 128 / 256, and
   S'(BD)/S'(RAND 4) is 1.52 / 1.33 / 1.37. It settles after L = 64 and does
   not shrink over the last doubling. The milder rules stay at 0.98–1.12x
   their controls at every L.
4. A Monte Carlo confirmation at finite T is only worthwhile if 1–3 hold.

## Step 2b results: thicker random controls, H = 5–8 (2026-10-12)

Run: `run_step2.py --extra-controls` (732 units, 292,800 films, 669 s, seed
20261014). Analysis: `analyze_step2b.py` produces `data/step2b_summary.json`
and `figures/step2b_growth_vs_random_H1_8.png`. The thicknesses at threshold
of RAND 5–8 are h_c = 3.53, 4.41, 5.31 and 6.24.

**The Step 2 claim "no random thickness can reproduce BD" was too strong.
It holds only on the connected side.** Taking S' at fixed P across the full
random family H = 1–8 (L = 256):

| P | Random-slab S' vs thickness | BD S' | Can a random thickness match BD? |
|---|---|---|---|
| 0.3 | rises with H, levelling off at about 2,500 for H >= 5 | about 2,600 | yes, with H about 6–8 (2–3x BD's own thickness) |
| 0.5 | peaks at about 1,300 near H = 3–4, then falls | about 1,750 | **no**: above the maximum over all H |
| 0.75 | falls with H; the thinnest slabs give the most, about 130 | about 270 | **no**: about 2x above every H |

The median ratio S'(BD)/S'(RAND H) falls steadily with H (2.42, 1.65,
1.46, 1.37, 1.28, 1.25, 1.16, 1.14 for H = 1–8). That median is dominated by
the low-P side, where thick slabs do catch up.

**Refined result:**
- **Fragmented side (P below about 0.4).** Every growth rule, including BD,
  is matched by an uncorrelated random slab of *some* thickness. For BD that
  slab must be 2–3x thicker than BD's mean height. But the "thickness" of a
  rough, porous film is ambiguous, so this is not counted as evidence.
- **Connected side (P above about 0.5).** **Every growth rule lies above the
  entire random family H = 1–8.** BD is furthest out (about 2x at P = 0.75);
  the mild rules sit about 1.3–1.5x above. The random family either peaks at
  intermediate H (P = 0.5) or falls with H (P >= 0.7), so no thicker or
  thinner uniform random slab can close the gap. This agrees with the Step 1
  diagnostic: grown films shed multi-site chunks.

**Alternative explanation: vertical density profile (tested in Step 3; it does not explain the excess).** Grown films
are not vertically uniform; their density changes with height, while the
random slabs are uniform. A random film with the *same layer-by-layer
density as the grown film*, but no lateral correlation, could produce part
of this excess. That control isolates the effect of growth's lateral
correlations, and it is the next check (geometry only, cheap).

## Step 3: density-matched shuffle controls (design, 2026-11-06)

**Question.** Is the connected-side S' excess of grown films caused by
growth's spatial correlations, or only by their non-uniform vertical
density profile n(y)?

**Controls.** Each grown film (G) is also measured after two shuffles of
its own sites (`shuffle_controls.py`). Both keep N and n(y) exactly.

| Variant | What it keeps | What it destroys |
|---|---|---|
| G | everything | nothing |
| CSH (column shuffle: permute whole columns laterally) | n(y); every column's vertical pattern, including overhang gaps | correlation between neighbouring columns |
| LSH (layer shuffle: permute sites within each layer) | n(y) only | all spatial correlation |
| RAND H (Step 2/2b) | mean density | n(y) as well |

Ladder: G → CSH isolates inter-column correlation; CSH → LSH isolates
vertical (intra-column) structure; LSH → RAND isolates the density profile.

**Probe finding (L = 128, 6 replicas; it shaped the design).** Shuffled
films are much less connected than the film they came from, and their P
saturates as theta grows:

| Rule | P of G at theta = 3 | CSH plateau | LSH plateau |
|---|---|---|---|
| BD | 0.97 | about 0.73 (theta = 3–8) | about 0.50 (theta = 3–8) |
| BDSTICK 0.5 | 0.99 | about 0.89 | about 0.80 |
| BDSTICK 0.2 | 1.00 | about 0.96 | about 0.87 |
| MIX 0.5 | 1.00 | about 0.91 | about 0.81 |

The reason: BD's bulk layer density is about 0.32–0.33 (theta = 6, L = 128),
essentially the 3D random site-percolation threshold, 0.3116. A random film
at that density is barely connected, yet the grown film has P = 0.97–0.99.
**BD's connectivity therefore comes almost entirely from growth
correlations** (each particle sticks to something), not from its density.
Also, shuffling scatters the sparse top layers into unsupported debris.

Consequence: on the connected side (P above the plateau, i.e. above about
0.5 for BD's LSH and about 0.73 for its CSH), **no density-matched
uncorrelated control exists at any coverage.** The S' comparison is only
defined below each control's plateau. Plateau P is reported as a result in
its own right, with its L dependence.

**Grid.** Each film is measured as G, CSH and LSH. The coverage grid is wide,
because the controls reach a given P only at much larger theta: step 0.02
over the grown film's steep rise, then step 0.05. BD 1.2–2.0–4.0;
BDSTICK 0.5 0.8–1.6–2.0; BDSTICK 0.2 0.7–1.3–1.6; MIX 0.5 0.8–1.5–1.8.
L in {64, 128, 256}, 200 replicas, master seed 20261106. That is 627 units
and 125,400 films, each measured 3 times.

**Validation (`validate_step3.py`, `data/validation_step3.json`): all passed.**

| ID | Check | Result |
|---|---|---|
| V9 | Shuffles keep N and n(y) exactly; CSH keeps the multiset of columns, LSH does not | PASS (3 rules x 3 coverages) |
| V10 | Step 2 seeds put through the Step 3 pipeline give grown-film rows identical to `step2_raw_results.csv` | PASS (4 units x 3 replicas, bit-identical) |
| V11 | Null test: shuffling an already uncorrelated RAND 3 film leaves P and S' unchanged (L = 128, 300 replicas, theta = 1.28 and 1.45) | PASS, max abs z = 0.75 |

The `--quick` smoke test ran end to end.

**Decision criteria (pre-registered before the production run).** Compare
S'(P) at L = 256 on the P range each control covers, using the same
interpolation as Step 2b, and check L = 128 for stability:
1. **LSH ≈ G** (within about 10%, or within 2 SEM) over the covered range:
   the excess is explained by the density profile n(y). The fingerprint
   reduces to n(y). Honest negative.
2. **G above LSH by more than 3 SEM, LSH inside or near the RAND envelope:**
   the profile does not explain the excess; growth correlations do. Then:
   - **G ≈ CSH:** the effect lives in vertical (intra-column) structure,
     e.g. overhang gaps.
   - **G > CSH:** it lives in correlation between neighbouring columns.
3. **The plateau P of the controls, and its L dependence,** is reported
   either way. If CSH/LSH plateaus persist at L = 256, then on the connected
   side "same connectivity" cannot be reached by any density-matched random
   film. That is itself evidence that growth correlations set connectivity.

## Step 3 results (2026-11-06)

The run finished cleanly: 627 units, 125,400 films, each measured 3 times
(376,200 rows), 3,767 s on 8 workers (`run_step3.py`, `run_step3.log`).
Analysis: `analyze_step3.py` produces `analyze_step3.log`,
`data/step3_summary.json` and `figures/step3_*`.

**Result 1: the controls' connectivity plateaus are real and
size-independent.** Plateau P at L = 64 / 128 / 256:

| Rule | G | CSH | LSH |
|---|---|---|---|
| BD | 0.981 / 0.980 / 0.980 | 0.728 / 0.727 / 0.727 | 0.543 / 0.543 / 0.545 |
| BDSTICK 0.5 | 0.984 (all L) | 0.888 / 0.886 / 0.887 | 0.796 (all L) |
| BDSTICK 0.2 | 0.989 (all L) | 0.953 (all L) | 0.854 / 0.855 / 0.855 |
| MIX 0.5 | 0.984 (all L) | 0.900 (all L) | 0.803 / 0.802 / 0.802 |

The plateaus agree to 0.002 across a 4x change in L, so they are not
finite-size effects. With the same particles in the same layers, an
uncorrelated arrangement cannot connect 20–45% of the mass that the grown
film connects. For BD, no density-matched uncorrelated film reaches P above
0.55 (LSH) or 0.73 (CSH) at any coverage, while the grown film reaches 0.98.
**Growth correlations, not density, set the connectivity of grown films**,
most strongly for BD, whose bulk density (about 0.33) sits near the 3D
random-percolation threshold.

**Result 2: the density profile does not explain the S' excess**
(pre-registered criterion 2). At matched P, G lies above its own
layer-shuffled control (L = 256, median ratio over the covered P range):

| Rule | G/LSH | G/CSH | CSH/LSH | LSH vs random-slab envelope |
|---|---|---|---|---|
| BD (P 0.10–0.47) | 1.33, >3 sigma at 62% of P | 1.25 (P 0.10–0.65) | 1.35 | inside at 88%, never above |
| BDSTICK 0.5 (P 0.10–0.72) | 1.57, >3 sigma at 100% | 1.06 (P 0.10–0.82) | 1.62 | inside at 65%, never above |
| BDSTICK 0.2 (P 0.10–0.80) | 1.70, >3 sigma at 100% | 1.07 (P 0.10–0.88) | 1.52 | inside at 66%, never above |
| MIX 0.5 (P 0.10–0.75) | 1.68, >3 sigma at 100% | 1.12 (P 0.10–0.82) | 1.54 | inside at 63%, never above |

L = 128 gives the same picture (G/LSH 1.28–1.62; G/CSH 1.09–1.28).

- **LSH behaves like a uniform random slab.** It lies inside or below the
  random-slab envelope (H = 1–8) and is never above it. So fixing the
  grown film's layer-by-layer density removes the entire excess: n(y)
  contributes nothing beyond what slab thickness already does.
- **The excess sits in the vertical structure of the columns.** For the
  three mild rules, G ≈ CSH (median ratio 1.06–1.12, |z| < 2 at 57–84% of P
  points), while CSH sits 1.5–1.6x above LSH. Keeping each column's
  vertical occupancy pattern, but scrambling which column sits next to
  which, reproduces almost all of the grown film's S'. This is pre-registered
  sub-case "G ≈ CSH".
- **For BD, correlation between neighbouring columns also matters.** G ≈
  CSH only up to P ≈ 0.35. Beyond that, G/CSH grows steadily (about 1.5 at
  P = 0.5).
- **Mechanism (singleton share of fragment mass, L = 256, P = 0.3 / 0.5).**
  Grown films: 0.02 / 0.02–0.03 for every rule. CSH: 0.04–0.11 /
  0.06–0.15. LSH: 0.17–0.19 / 0.24–0.26. Grown fragments are compact
  multi-site pieces, mostly contiguous vertical runs of columns. The column
  shuffle keeps those runs; the layer shuffle breaks them into single sites.

S' at fixed P (L = 256):

| Rule | P = 0.3 (G / CSH / LSH) | P = 0.5 (G / CSH / LSH) |
|---|---|---|
| BD | 2325 / 2371 / 1684 | 1773 / 1189 / – |
| BDSTICK 0.5 | 1633 / 1666 / 1327 | 1296 / 1207 / 588 |
| BDSTICK 0.2 | 1489 / 1417 / 1102 | 1171 / 1093 / 612 |
| MIX 0.5 | 1622 / 1464 / 1084 | 1286 / 1162 / 642 |

**Caveat: do not quote the large ratios near a control's plateau.** As a
control approaches its own plateau, its S'(P) drops steeply, so G/LSH reaches
20–57x and G/CSH 5–7x right below the plateau (see
`figures/step3_ratio_grown_over_shuffled.png`). There the comparison mixes
the fragment-size question with each film's distance from its own saturation.
The robust numbers are the medians above and the values at P = 0.3–0.5, where
every control is far from its plateau. Matching is by mean P per coverage
point, as in Step 2b.

**Interpretation against the pre-registered criteria.**
- **Criterion 2 holds.** The connected-side S' excess of grown films is a
  growth-correlation effect, not a density-profile effect.
- **Its main carrier is vertical structure within columns:** detached column
  segments, cut off by overhang gaps.
- **Inter-column correlation adds to it** for BD above P ≈ 0.35, and for every
  rule at high P.
- **Criterion 3:** the plateaus show that on the connected side, matched
  connectivity cannot be reached by any density-matched uncorrelated film.
  That is the cleanest "beyond connectivity" signature in exp20.

**What this does and does not establish.**
- **Not a new universality class.** Step 2's Q\* and U\* stand.
- **Geometry only.** The magnetic statement rests on the frozen-limit
  identity (S' = T·χ of the fragments), so it holds only for T ≪ J.
- **What a finite-T Swendsen–Wang check would show:** how far up in T the
  difference survives. That check is now justified by the README's own
  criterion (point 4 of "Open checks").

## Step 2 plan (as originally written)

1. Use fine coverage windows centred on each rule's threshold. From the S'
   peaks: BD 1.4–1.6, BDSTICK 0.5 1.0–1.2, BDSTICK 0.2 0.8–1.0, MIX 0.5
   0.9–1.1, RAND 4 1.5–1.7. Use step 0.005, L in {64, 128, 256}, and 100
   replicas.
2. Per rule, locate theta_c from P L^(beta/nu) crossings (a finite-thickness
   slab is in the 2D percolation class, beta/nu = 5/48). Then compare the
   S' and P scaling functions across rules: same class means collapse after
   rescaling with non-universal metric factors.
3. Add a random-dilution control whose slab thickness H matches each growth
   rule's mean height at threshold. That separates growth *correlations*
   from mere *thickness*.

## Status

Steps 1, 2, 2b and 3 are complete. Step 3 rules out the vertical density profile: the S' excess comes from growth correlations, mainly vertical column structure (plus inter-column correlation for BD), and the shuffled controls cannot reach the grown films' connectivity at all. Candidate next steps: a finite-T Swendsen–Wang check of the fragment Curie tail (BD vs CSH/LSH at P = 0.3–0.5), and the coercivity pilot (supervisor feedback point 2).
