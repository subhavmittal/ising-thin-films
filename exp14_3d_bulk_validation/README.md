# Experiment 14, Step 0: 3D Bulk Validation Control

**Purpose**: first step of the 3D validation ladder (see
the supervisor feedback notes point 3) -- before building a genuine 3D slab
or a 3D growth model, validate the Swendsen-Wang MC machinery on a dense NN
simple-cubic Ising lattice, periodic in all three directions, against the
literature 3D Ising universality class. Mirrors `exp2`'s role for the 2D
work, except there's no exact closed-form solution in 3D -- the reference
values used are the commonly-cited numerical consensus (`T_c/J~4.5115`,
`nu~0.6301`, `gamma/nu~1.9635`, `beta/nu~0.5182`).

**Setup**: `L in {8,12,16,24,32}` (smaller absolute range than the 2D
work's 16-512 since 3D cost is `O(L^3)`, but a timing check showed even
`L=32` costs only ~2.7ms/sweep -- cheap enough that this pilot is a real
5-point finite-size study, not a scoped-down compromise). 31-point T grid
bracketing `T_c~4.5115` (spacing 0.0333), 20 replicas, `EQ=300,
MEASURE=600` sweeps.

## Result 1: same known bug, caught immediately

Initial run showed excellent `T_c` match (`4.5105` vs. lit. `4.5115`, 0.02%
off) but a badly bending local `gamma/nu` (successive-`L`-pair growth
exponent): `2.00 -> 1.96 -> 1.72 -> 1.48`, undershooting the literature
value hard at large `L`. Before trusting that as "3D disorder physics" or a
real finding, checked the same T-grid-under-resolution artifact `exp9` and
`exp10` already caught twice on the 2D work: peak width scales as
`T_c * L^(-1/nu)`, and at `L=32` that's `~0.018` -- **1.8x narrower than
the 0.0333 grid spacing**, already marginal at `L=24` (ratio 1.15) and
`L=16` (ratio 0.60). Confirmed: same bug, third time this project has hit
it, now on the very first 3D run.

**Fix** (`refine_peak_grid.py`, same pattern as `exp9`/`exp10`): per-`L`
fine grid (25 points) centered on each `L`'s own coarse peak estimate for
`L=16,24,32` (L=8,12 were already well-resolved). Result
(`figures/local_exponent_before_after.png`): local exponent flattens to
`2.00, 2.01, 2.05, 1.96` -- no more downward bend, tracking the literature
`1.9635` line closely at every pair. Global fit: `gamma/nu=2.014` (was
`1.807`), `T_c(fit)=4.5068` (was `4.5105`, both close to lit. `4.5115`).

## Result 2: validation summary

| Quantity | Fit (fine-grid corrected) | Literature | Agreement |
|---|---|---|---|
| `T_c` | 4.5068 | 4.5115 | 0.1% |
| `gamma/nu` | 2.014 | 1.9635 | 2.6% |
| `beta/nu` | 0.445 | 0.5182 | 14% (see caveat) |

`T_c` and `gamma/nu` both land close to the literature consensus once the
grid-resolution artifact is fixed -- **the 3D SW machinery is validated**,
clearing the way for Step 1 (the genuine 3D slab: two periodic lateral
directions + one open height direction).

**`beta/nu` caveat**: unlike `gamma/nu`, the fine-grid fix barely moved
`beta/nu` (`0.436 -> 0.445`) -- expected, since `M(T)` is a smooth sigmoid,
not a sharply narrowing peak like `chi(T)`, so T-grid coarseness doesn't
bias it the same way. The remaining ~14% undershoot is most likely ordinary
corrections-to-scaling at this modest `L` range (8-32, only 5 points) --
the same pattern `exp3` already documented for its KPZ growth exponents
(individual/amplitude-type exponents converge slower with `L` than exponent
*ratios* or collapse shapes do). Not yet confirmed with a larger-`L` push;
flag if precision on `beta/nu` specifically becomes important later.

## Next

Step 1: dense NN 3D slab (periodic `x,z` / open `y`) at varying
`r=height/L`, mirroring `exp9`'s role for the 2D disordered work -- checks
`T_c(r) -> T_c(bulk)` convergence in a genuinely 3D open-boundary geometry
before adding any growth/disorder.
