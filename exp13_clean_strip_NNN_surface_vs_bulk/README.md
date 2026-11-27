# Experiment 13: Clean-Strip Surface vs. Bulk, NNN Coupling (2nd control for exp11)

**Motivation**: `exp12` found the disorder-free surface suppression (NN
coupling, matching exp9's exact Onsager reference) is only ~4-5% at
`0.8 T_c`, vs. `exp11`'s porous interface suppression of 19-27% (NNN
coupling, matching exp5-11 throughout). That comparison confounds two
things at once: disorder AND interaction range differ simultaneously
between exp11 and exp12. Bond-counting argument raised while reviewing
exp12: an open-height boundary removes 1 of 4 NN bonds (25%) but 3 of 8 NNN
bonds (37.5%) -- so NNN coupling alone could produce stronger generic
surface suppression, independent of porosity. This experiment reruns
exp12's exact methodology with NNN coupling on the same dense,
disorder-free strip, to isolate interaction-range from disorder.

**Setup**: `sw_cluster.py` copied verbatim from `exp11` (already NNN,
already handles a fully-occupied/no-void array correctly). Same
`r={0.125,0.5}`, `L=256`, 15 replicas, 11 T-factor grid, same
`SURFACE_BAND_WIDTH` (4.4 / 6.4 rows) as `exp12`, for a clean 3-way
comparison. No closed-form `T_c` exists for this coupling -- calibrated via
a coarse susceptibility scan (`L=96`, `r=1` proxy, periodic-lateral/open-
height dense NNN strip): peak located around `T~5.25-5.30`, used as
`T_C_APPROX=5.28`. This is a rough centering value, not a precision fit.
Run time: ~4 min.

## Result: interaction range matters, but doesn't close the gap

Suppression of surface vs. bulk `<|m|>` at `T=0.8 T_c`, three-way:

| r | NN clean (exp12) | NNN clean (this exp) | NNN porous (exp11) |
|---|---|---|---|
| 0.125 | 5.1% | **8.3%** | 19.3% |
| 0.5 | 3.8% | **6.0%** | 27.4% |

Switching NN->NNN in the clean control raises the generic surface
suppression (confirms the bond-counting hypothesis has real merit -- NNN's
larger fractional bond loss at an open boundary does produce more
suppression even with zero disorder), but only by ~1.5-1.6x (5.1%->8.3%,
3.8%->6.0%). The porous film's interface is still suppressed **2.3-4.6x
more** than the matched NNN-clean control (19.3/8.3=2.33x at r=0.125,
27.4/6.0=4.57x at r=0.5). **Conclusion: interaction range is a real,
measurable, but secondary contributor. Disorder/roughness remains the
dominant driver of exp11's interface suppression** -- the effect is a
genuine porosity signature, not an artifact of this project's choice to
use NNN coupling throughout the ballistic-deposition experiments.

Row profile and above-T_c behavior (`figures/`) look qualitatively
identical to exp12's NN case: smooth monotonic rise from edge to bulk
plateau, no crossover, no artifact spike (dense lattice, no sparse rows) --
confirms exp11's crossover/spike are still disorder-specific, not
NNN-specific.

## Caveats

- `T_C_APPROX=5.28` is a coarse single-L calibration, not a finite-size
  extrapolated fit (unlike exp9's exact NN value or even exp11's fitted
  porous `T_c(r)`) -- the 0.8x/1.0x/1.4x T-factor points are correspondingly
  less precisely centered than in exp11/exp12. Shouldn't affect the
  qualitative suppression-percentage comparison much (all three experiments
  use the same well-below/at/above-Tc factor convention), but exact
  percentages should be treated as approximate.
- Same pilot-scope caveats as exp11/exp12: 2 of 4 standard `r`, `L=256`
  only, 15 replicas.
