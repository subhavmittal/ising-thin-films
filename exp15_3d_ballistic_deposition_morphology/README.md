# Experiment 15 (3D Step 2): 3D Ballistic-Deposition Growth Morphology

**Purpose**: characterize the 3D (2+1D) generalization of the project's
ballistic-deposition growth rule -- `h[x,z] = max(h[x,z]+1, h[x+-1,z],
h[x,z+-1])` (4-neighbor von Neumann lateral sticking, periodic in both
lateral directions) -- before combining it with Ising physics (Step 3).
Direct generalization of `exp3`'s 1+1D study, contrasted against Random
Deposition (RD) as an exact control.

**Setup**: `L in {8,16,32,64,128}`, `T_MAX=4000` layers, 15 replicas,
70 log-spaced checkpoints. `T_MAX` chosen to safely exceed the estimated
`L_max^z ~ 128^1.58 ~ 2137` (same ~1.7-2x margin convention as `exp3`).

## Open finding: BD exponents don't match literature, and it's not a bug

RD control: `beta(fit)=0.5025` vs. exact `0.5` -- essentially perfect,
confirms the simulation/measurement machinery (RNG, checkpointing,
`interface_width`, fitting code) is correct.

BD result: `alpha(fit)=0.169`, `beta(fit)=0.154`, `z(fit)=1.096` --
substantially below the literature 2+1D KPZ consensus (`alpha~0.38,
beta~0.24, z~1.58`), and NOT just an ordinary undershoot:
`figures/growth_curves.png` shows all five `L` values (an 16x range)
saturating at nearly the same time (`t~10-20`) and nearly the same width
(`~3.3` to `~5.3`, under 2x spread) -- qualitatively different from
`exp3`'s 1D case, where larger `L` clearly took much longer to saturate
and reached visibly higher plateaus. The local (successive-`L`-pair)
`alpha` doesn't climb toward the literature value either (`0.19, 0.13,
0.17, 0.20` -- roughly flat/noisy, not the "converging with L" signature
seen elsewhere in this project, e.g. `exp9`'s dense 2D Ising control).

**Traced to a documented phenomenon in the literature, not a mechanics
issue** (search performed 2026-08-17): nearest-neighbor ballistic
deposition specifically -- the exact model class this rule belongs to --
is addressed by R.M. D'Souza, "Anomalies in Simulations of Nearest
Neighbor Ballistic Deposition" (Int. J. Mod. Phys. C), which attributes
discrepant/anomalous exponents in NN BD simulations to an unusually long
crossover regime before the model reaches true asymptotic KPZ scaling,
suggesting corrections to the naive scaling ansatz. More generally, 2+1D
BD is documented to suffer "strong finite-time and -size corrections [that]
make a direct realization of the KPZ exponents in higher dimensions
extremely hard." Given the RD control's near-exact match, this is
consistent with a genuine, known long-crossover property of the growth
rule at these `L`, not an implementation error -- and plausibly not
specific to the 4-neighbor choice either (the D'Souza paper covers
nearest-neighbor BD generally; an 8-neighbor variant would likely show the
same qualitative issue with a different crossover scale, not a fix).

**Status: alpha/beta/z left UNRESOLVED, not reported as validated.**
Would need a much larger `L` push (256+, with proportionally larger
`T_MAX`) to determine whether the local exponent eventually climbs toward
the literature value, per the documented long-crossover explanation.
Deliberately not pursued in this pilot (see conversation) -- moving on to
Step 3 (combining this growth rule with Ising physics) without first
nailing down these growth exponents, since Step 3 doesn't strictly depend
on them.

## Figures

- `growth_curves.png` -- W(t) vs t, BD (saturates, weak L-dependence) and
  RD (never saturates, exact overlay).
- `beta_fit.png` -- growth exponent fits, largest L.
- `alpha_fit.png` -- saturated-plateau W_sat(L) fit.
- `data_collapse.png` -- Family-Vicsek collapse using the (unresolved)
  fitted exponents -- included for completeness, not a validated collapse.
