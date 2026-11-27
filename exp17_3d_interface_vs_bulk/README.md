# Experiment 17: Interface vs. Bulk Magnetization, 3D Porous Film

**Purpose**: direct 3D generalization of `exp11` -- does the growth
interface show a distinct, less-ordered signature from the bulk in a
genuine 3D slab (two periodic lateral directions), the same way it did in
the 2D strip?

**Setup**: reuses `exp16`'s validated 3D BD+Ising engine
(`deposition_3d_multilayer.py`, `sw_cluster_3d_porous.py`) unchanged.
`r in {0.125, 0.5}`, `L=40` (chosen for maximum bulk/interface separation
room -- average `actual_height~20.7` at r=0.125, `~70.6` at r=0.5), 20
replicas, 3 T points (`0.8/1.0/1.4 x T_c(fit)`, using `exp16`'s fine-grid
`T_c(fit)` values: `1.251` for r=0.125, `1.210` for r=0.5 -- same
"provisional" reference `exp16` itself flagged). Interface/bulk masks
identical definition to `exp11` (interface = within `std_h` of mean
surface height; bulk = beyond `std_h` from BOTH the interface and the
substrate). Total run time: 110s -- much cheaper than `exp16`'s multi-hour
push, since this only needs 3 T points and 1 L, not a fine peak-resolving
grid across 4 L values.

## Result: the 2D finding replicates cleanly in 3D

Row-resolved profiles (`figures/row_profile_r*.png`) show the identical
three-region structure `exp11` found in 2D: substrate-suppressed near
`y=0`, a flat bulk plateau in the interior, a dip approaching the growth
interface, then the same sparse-tail upward artifact past the interface
band (small-N statistical bias, same mechanism `exp11` diagnosed -- not
refit with a pooled-particle cutoff here since the qualitative point was
already established in 2D and this run's purpose was replication, not a
fresh methodological check).

**Suppression magnitude at `T=0.8 T_c`**: `24.4%` (r=0.125), `24.0%`
(r=0.5) -- both landing in the middle of 2D's range (`19.3%`-`27.4%` from
`exp11`), and notably closer to each other than the 2D case's r-values
were. Whether that reduced r-dependence is a genuine 3D-vs-2D difference
or just this pilot's coarser sampling (3 T points, 1 L, vs. exp11's
11-point sweep) isn't resolved here -- worth a note, not a claim.

**Conclusion**: the interface-suppression effect is not an artifact of
the 2D strip geometry -- it survives, essentially unchanged in character
and comparable in magnitude, in a genuine 3D slab. Combined with `exp12`/
`exp13`'s finding that most of the 2D effect is disorder-specific (not
generic surface physics), this strengthens the case that interface
suppression is a real, dimension-independent porosity signature -- a
solid result for the manuscript.

## Caveats

- Single pilot run: `L=40` only, 3 T points, 20 replicas -- matches
  `exp11`'s original pilot scope, not `exp12`/`exp13`'s deeper follow-up
  (no clean-vs-porous 3D control run yet, no NN-vs-NNN check in 3D).
- Uses `exp16`'s `T_c(fit)` values, including `r=0.125`'s not-fully-
  converged extrapolation -- same caveat inherited from that experiment.
