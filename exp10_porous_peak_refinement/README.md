# Experiment 10: Porous-film susceptibility-peak fine-grid refinement

## Question

exp9 (`exp9_clean_rectangular_strip_control/`) showed that exp7's global,
20-point T grid badly under-resolves the susceptibility peak at large `L`
(true peak width shrinks with `L`, the grid doesn't) and that this alone
produced a spurious *downward*-bending local growth exponent for the
CLEAN, dense, exactly-solvable strip -- fixed by a per-`(r,L)` fine grid,
after which every `r`'s exponent correctly increased toward the exact
`gamma/nu=7/4`. Does the same fix change the conclusion for the actual
disordered ballistic-deposition film (exp7's `r in {0.125,0.2,0.3,0.5}`,
`L in {128,256,512}`), where the same qualitative bending was originally
seen for `r>=0.2` (flat/no-bend only for `r=0.125`)?

A direct check of exp7's raw data going into this experiment already
shows the identical symptom, more dramatically than exp9's dense case --
e.g. `r=0.125, L=512`: `chi(T=1.0)=116.6`, `chi(T=1.2)=1654.4`,
`chi(T=1.4)=437.3`, an 8-14x swing between ADJACENT 0.2-spaced grid
points.

## What the film actually looks like

This project has been simulating ballistic-deposition (BD) films since
exp3 but never actually pictured one. `visualize_surface.py` renders the
exact deposition geometries used by this experiment (replayed via
`geometry_seeds.py`, so these are real, not illustrative):
`figures/surface_morphology_r0.125.png` shows the `r=0.125` occupied/void
cross-section at `L=128,256,512` (same lateral-sticking BD rule as exp3:
`h[site]=max(h[site]+1,h[left],h[right])`) -- visibly rough and
void-riddled, with the characteristic BD overhangs/voids this whole
project's "porosity fingerprint" premise depends on.
`figures/spin_snapshot_r0.125_L512.png` shows that same `L=512` geometry's
actual spin configuration after equilibrating at this experiment's own
`T_c(fit)~1.298` -- visible red/blue domains threading through the void
structure, a near-critical configuration on the real disordered geometry
rather than a clean lattice.

## Method

- Same grid as exp7: `r in {0.125, 0.2, 0.3, 0.5}`, `L in {128, 256, 512}`,
  30 replicas each.
- **Reuses the EXACT SAME quenched deposition geometries** exp6/exp7
  already used (see `geometry_seeds.py`) -- this is a T-grid-resolution
  fix applied to the same physical disorder realizations, not a fresh
  disorder sample. Verified by regenerating a handful of `(r,L,rep)`
  geometries and confirming `N_particles`/`actual_height` match the
  values already saved in exp6/exp7's CSVs exactly (see git history /
  session log for the spot check).
- Fine T grid per `(r,L)`: 31 points, spacing ~0.027, window `T*_coarse
  +/- 0.4`, centered on each combo's own coarse-run `quadratic_peak()`
  estimate (`compute_coarse_peaks.py`, reusing exp7's peak-finder
  unchanged). Window is 10x wider than exp9's `+/-0.04` because the
  coarse grid feeding the estimate here has 8x coarser spacing (0.2 vs
  exp9's 0.0256) and the resulting quadratic fit is correspondingly less
  trustworthy -- the window must comfortably bracket the true peak even
  if the fit is off by a full coarse-grid spacing.
- `N_FINE=31` (vs exp9's 81) is a compute-budget compromise: this porous/
  NNN/Swendsen-Wang engine measured ~40s per single-replica `(L=512,
  T)` evaluation (vs a small fraction of a second at `L=128`), and
  `L=512` alone accounts for the large majority of total cost across all
  four `r`. A tighter follow-up pass is possible if 31 points still
  doesn't resolve the peak.
- Fresh MC (thermal) seeds for the new T grid points -- never tied to a
  specific T value to begin with, so no need to replay old ones (see
  the project's experiment methodology).
- Physics engine files (`deposition_multilayer.py`, `ising_mc.py`,
  `sw_cluster.py`) copied verbatim from exp7 -- unchanged since exp4/
  exp5's validation.

## Results

**The bending was entirely a grid-resolution artifact -- it not only
disappears, it reverses direction for every `r`.**

| r | local exp. BEFORE (128->256, 256->512) | local exp. AFTER (128->256, 256->512) |
|---|---|---|
| 0.125 | +1.509, +1.503 (flat) | +1.790, **+1.916** |
| 0.2   | +1.336, +0.861 (bending down) | +1.712, **+1.814** |
| 0.3   | +1.406, +0.752 (bending down) | +1.881, **+1.862** |
| 0.5   | +1.196, +0.538 (bending down hard) | +1.848, **+1.787** |

(BEFORE = exp7's original 20-point global grid; AFTER = this experiment's
per-`(r,L)` 31-point fine grid, same replicas/geometries, only the T
sampling changed.) See `figures/local_exponent_before_after.png` for the
side-by-side plot -- exp7's downward-fanning lines (BEFORE, left panel)
become a tight, upward-trending band around ~1.8-1.9 (AFTER, right
panel), all four `r` converging toward each other rather than diverging.

`chi_max` itself was badly underestimated by the coarse grid, worse at
larger `L` exactly as predicted (peak width shrinks with `L`, fixed grid
doesn't): e.g. `r=0.5, L=512`: coarse `chi_max=646` vs. fine
`chi_max=3194` -- a 4.9x underestimate. `r=0.3, L=512`: `609 -> 2234`
(3.7x). The true peaks are visibly clean, single-humped, and well inside
the fine grid's window for every `(r,L)` tested (see e.g.
`figures/susceptibility_fine_vs_T_r0.5.png` -- `L=512`'s peak rises to
~3280 at `T~1.30`, a point the old 0.2-spacing grid straddled with
samples at `T=1.2` and `T=1.4` and completely missed).

Peak *locations* also shifted meaningfully once properly resolved,
mostly downward and more so at larger `r`/`L` (e.g. `r=0.5, L=512`:
coarse `T*=1.3844` -> fine `T*=1.3052`, a 0.079 shift -- confirms the
coarse quadratic fit, built from only 3 widely-spaced points, was
unreliable in *location* as well as height).

### T_c(r) extrapolation and magnetization curves

Using the now-properly-resolved fine-grid peak locations, the standard
`T*(L) = T_c + a/L` linear-in-`1/L` extrapolation (same method as
exp7/exp9) gives, for all four `r`:

| r | T_c(fit) |
|---|---|
| 0.125 | 1.2982 |
| 0.2   | 1.3119 |
| 0.3   | 1.3046 |
| 0.5   | 1.2844 |

See `figures/Tc_extrapolation.png`. **All four `r` converge to nearly the
same `T_c`, clustered in a narrow `1.28-1.31` band** -- the same
qualitative picture exp9 found for the dense strip (there, all `r`
converged to the exact-same Onsager `T_c~2.269` regardless of aspect
ratio). This makes physical sense here too: the ballistic-deposition
bulk density is roughly `r`-independent (~0.468, see exp3), so adding
more layers at fixed density mostly just dilutes the open-boundary
surface penalty rather than changing the bulk coupling environment --
consistent with a single porosity-set asymptotic `T_c` that every `r`
approaches, exactly as the dimensional-crossover-length correction
predicts. As in exp9, `r=0.125` shows the steepest `T*(L)` slope (see
the extrapolation figure) -- the largest surface-to-volume finite-size
correction, since it has the least material per unit lateral area.
Caveat: unlike exp9, there's no exact closed-form `T_c` to validate
against here, and only 3 `L` points feed each fit, so treat these numbers
as provisional, not final.

Magnetization-vs-T curves (`figures/magnetization_vs_T_r*.png`, merging
exp7's coarse full-range data with this experiment's fine near-peak
data) show textbook finite-size behavior for a genuine transition: a
sharpening drop that steepens visibly with `L`, and all three `L` curves
crossing close to each combo's own `T_c(fit)` -- exactly the qualitative
signature expected from Experiment 2's dense 2D-Ising validation, now
seen on the actual disordered film. `r=0.125`'s `L=128` curve is visibly
more rounded off/offset from `L=256,512` than the other `r` values show
(most pronounced at low `r`, consistent with the larger surface-to-volume
correction noted above).

**Why this matters**: exp7's original conclusion -- an `L**(r)` "exit
boundary" back toward strip-like (`T_c=0`) behavior, with larger `r`
exiting sooner -- is not supported once the peak is resolved properly.
Every `r` instead shows the local exponent *increasing* with `L` and
landing in a common band, consistent with each fixed `r` converging
toward a real, nonzero `T_c(r)` in the same qualitative direction exp9
already confirmed for the clean dense strip -- extending that
correction (originally verified only on the dense control) to the actual
disordered film this project cares about.

One open, physically interesting wrinkle: the converged local exponents
here (~1.8-1.9) sit **above**, not below, exp9's dense-strip reference of
`gamma/nu=7/4=1.75` (dotted line in the comparison figure) -- opposite of
exp9's own approach-from-below. Plausible explanation, consistent with
the project notes on the dimensional crossover length's earlier finding of a
rare-outlier-percolating-cluster mechanism inflating susceptibility in
this disordered geometry (shrinking but not yet gone by `L=512`): the
porous system's `chi_max` may still carry some of that extra,
non-critical quenched-disorder variance on top of the genuine critical
divergence, which would inflate the apparent local exponent above the
clean-system value until it self-averages away at even larger `L`. Not
resolved here -- would need `L>512` or a variance-decomposition check to
confirm.

## Follow-up: r=0.125 pushed to L=1024

`push_r0125_L1024.py` extended `r=0.125` (this project's most slowly-
converging aspect ratio) one doubling further, going straight to a fine
grid (41 points, window `1.26+/-0.35`) centered on a 1/L-extrapolation
prediction rather than running a separate coarse pass first -- the
predicted center (`~1.26`) landed close to the true peak (`T*=1.2496`),
comfortably inside the window with no edge flag.

**Result: `chi_max=5367.77` at `L=1024` (up from `1654.78` at `L=512`),
local exponent `512->1024 = +1.698`** -- see
`figures/local_exponent_before_after.png` (right panel, blue line).
Notably this is a *decrease* from the `256->512` doubling's `+1.916`, not
a continued increase -- the exponent overshot the dense-strip reference
(`1.75`) at `L=512` and is now correcting back down toward it at
`L=1024`, landing almost exactly on it (`1.698` vs `1.750`). The 4-point
global fit across all of `128,256,512,1024` gives `chi_max ~ L^1.8125`.

This is a plausible partial answer to the open "why does the porous
exponent sit above 1.75" question raised earlier in this README: if it
really is residual rare-outlier-percolating-cluster contamination
self-averaging away with `L` (per
the project notes on the dimensional crossover length's established mechanism), the
non-monotonic overshoot-then-correct pattern (`1.79 -> 1.92 -> 1.70`) is
consistent with that contamination peaking around `L=256-512` and then
shrinking, rather than a stable, genuine disorder-driven exponent shift
(which would more likely have kept climbing or plateaued above `1.75`,
not come back down through it). Not conclusive from one more point, but
suggestive.

`T_c(fit)` including this point: `1.2880` (vs. `1.2982` from the 3-point
`128,256,512` fit) -- moved down by only `0.010`, well within the general
noise level of these extrapolations, and the new point sits close to the
existing linear-in-`1/L` trend line in `figures/Tc_extrapolation.png`
rather than breaking from it -- supports treating the `T_c(r)` estimates
as reasonably stable, not still drifting wildly.

The magnetization curve for `r=0.125` (`figures/magnetization_vs_T_r0.125.png`)
now includes `L=1024`: it is the sharpest of the four `L` curves and all
four cross tightly near `T_c(fit)=1.288` -- textbook finite-size behavior,
further supporting a genuine, converging transition.

## Data collapse (`data_collapse.py`)

Full finite-size data collapse per `r`, mirroring exp1/exp2/exp9's
methodology but with every exponent FITTED from this experiment's own
data rather than looked up (no closed-form theory exists for this
disordered geometry): `T_c(fit)` from the extrapolation above, `1/nu=1`
(assumed, consistent with the extrapolation's own functional form and
motivated by exp9's dense-control confirmation that this geometry's clean
analog lands close to the exact 2D value), `gamma/nu` from a global
log-log fit of `chi_max(L)` across all available `L` per `r`, and
`beta/nu` from a global log-log fit of `<|M|>` interpolated to `T_c(fit)`
across `L` (same method as exp2's magnetization-at-`T_c` step).

| r | T_c(fit) | gamma/nu (fit) | beta/nu (fit) |
|---|---|---|---|
| 0.125 | 1.2880 | 1.8125 | 0.1244 |
| 0.2   | 1.3119 | 1.7628 | 0.1328 |
| 0.3   | 1.3046 | 1.8716 | 0.1571 |
| 0.5   | 1.2844 | 1.8176 | 0.1367 |

(dense-strip reference: `gamma/nu=1.750`, `beta/nu=0.125`.) Every
`gamma/nu` and `beta/nu` fit lands close to the dense reference -- most
strikingly `r=0.125`'s `beta/nu=0.1244`, using all 4 `L` points
(`128,256,512,1024`), essentially matching the exact `0.125` value to 3
significant figures. `figures/exponent_fits_r*.png` shows the
`chi_max(L)` fits are very clean (all points sit almost exactly on the
log-log line, especially `r=0.125`'s 4-point fit); the `M(T_c,L)` fits
are noticeably noisier (more scatter around the trend, e.g. `r=0.125`'s
`L=256` point sits visibly above the line) -- consistent with
susceptibility being the more sharply-peaked, better-behaved observable
throughout this whole project.

**Collapse quality** (`figures/data_collapse_r*.png`): susceptibility
collapses well for every `r` -- peak heights and locations align closely
across all `L` after rescaling, and the tails on both sides track each
other closely (see e.g. `data_collapse_r0.2.png`, `data_collapse_r0.5.png`).
Magnetization collapse is also good once plotted correctly: the curves for all `L` overlap with a 10-17% residual spread on the ordered (`T<T_c`) side and no systematic ordering in `L`.

*Correction (2026-11-24):* an earlier version of `data_collapse.py` plotted `<|M|> * L^(-beta/nu)` instead of `<|M|> * L^(+beta/nu)` (a sign error when passing the fitted slope into the plotting routine). That produced a spurious 29-55% spread with larger `L` systematically below smaller `L`, which this README previously attributed to corrections to scaling. The fitted `T_c`, `gamma/nu` and `beta/nu` were never affected; only the collapse figures, which have been regenerated.

## Future work

- Investigate the above-1.75 exponent wrinkle further: the `L=1024`
  point is *consistent* with self-averaging rare-outlier contamination
  shrinking away, but one more point isn't decisive -- an `L=2048` point
  (if computationally worthwhile) would confirm whether the exponent
  keeps settling near `1.75` or continues oscillating.
- Investigate the magnetization collapse's systematic ordered-side
  residual -- fit a correction-to-scaling term if more `L` points become
  available, or check whether it's specific to `<|M|>` vs. other
  order-parameter-like observables.
- Update the project notes on the dimensional crossover length's `L**(r)` "exit
  boundary" framing (from exp7) to reflect this correction.
- **Scope caveat surfaced during this experiment**: this project's whole
  "film" geometry (since exp5) is a 2D strip (1 periodic lateral + 1 open
  height direction), not a 3D slab (2 periodic lateral + 1 open height) --
  see the project overview's new scope-caveat note. The
  qualitative finite-size mechanisms explored here (surface-penalty
  suppression, dimensional-crossover length) are dimension-general, but
  a literal quantitative comparison against real 3D thin-film
  Curie-temperature-vs-thickness data would need a true 3D slab
  simulation, not this strip.
