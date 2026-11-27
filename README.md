# Magnetic order on grown thin films

Monte Carlo study of how the way a film **grows** shapes its **magnetism**.
Films are grown with a ballistic-deposition model, which leaves them porous
and rough, and Ising spins are then simulated on the resulting morphology.
The questions: does such a film order magnetically, how does its transition
compare with a perfect crystal, and what happens in films too thin to hold
together?

Research project at IIT Delhi with Prof. Sujin Babu. A manuscript is in
preparation for *Physical Review E*.

## Main results

**1. How the films are made.** A particle falls down a random column and sticks
at the first site it touches. Sticking to the side of a taller neighbour seals
the sites below it, so the film fills with closed pores (about half the sites
stay empty). In bulk the film is an ordinary two-dimensional solid with holes,
not a fractal.

![Ballistic deposition](docs/figures/fig_bd_schematic.png)

**2. A porous film still has a genuine phase transition.** A film grown on a
line orders once its thickness grows with its width. The susceptibility peak
keeps growing with system size (42-fold from L = 128 to 1024) and all routes to
the bulk give one critical temperature, T_c = 1.30, four times below the
perfect lattice with the same couplings. The critical exponent ratios stay
close to the 2D Ising values (γ/ν ≈ 1.82 vs 7/4, β/ν ≈ 0.14 vs 1/8), as the
Harris criterion predicts for this kind of disorder: the pores move T_c but
not the universality class.

![Finite-size scaling](docs/figures/fig_2d_fss.png)

**3. Hysteresis sees the same transition.** A hysteresis loop is a
non-equilibrium object and in a finite system it eventually closes, so a
single loop proves nothing. Slowing the field ramp 4096-fold does: below T_c
the remanence stays at the spontaneous magnetization (0.997 → 0.994 at 0.5 T_c),
above T_c it decays (0.86 → 0.32 at 1.5 T_c).

![Hysteresis](docs/figures/fig_hysteresis_2d.png)

**4. Films grown on a plane have a critical thickness set by percolation.**
A dense slab orders at every thickness. A porous film orders only once its
particles form a connected network across the film, at a mean thickness of
about 2.6 layers; below that it is a set of separate pieces and cannot order
at any temperature. Each film's ordering temperature follows its own
connectivity.

![Critical thickness](docs/figures/fig_critical_thickness_concept.png)

**5. Below the critical thickness the film is superparamagnetic.** Each piece
aligns internally and flips as one large "superspin". Its equilibrium
magnetization follows from the piece sizes alone, with no free parameter, and
its blocking temperature falls with observation time in the straight
Néel–Arrhenius way (energy barrier ≈ 8 J), unlike connected films. The model
predicts what a sweep-rate-resolved Kerr (MOKE) measurement during growth
should see at the onset of ferromagnetism.

![Superparamagnetism](docs/figures/fig_spm.png)

Where growth leaves its mark: not in the critical exponents, but in the
critical thickness, the connectivity of the film and the sizes of its
fragments. At the same density, a randomly arranged film is barely connected
(54–73% of its sites in the largest cluster, against 98% for the grown film).

## Methods

- **Growth:** ballistic deposition on 1D and 2D substrates (1+1D and 2+1D films),
  with random-deposition and randomly diluted controls.
- **Equilibrium:** vectorized Swendsen–Wang cluster Monte Carlo
  (`scipy.sparse.csgraph`), chosen over Metropolis from measured
  autocorrelation times; independent disorder realizations, mean ± SEM.
- **Dynamics:** single-spin Metropolis with colour-class updates for
  hysteresis, ramp-rate scans and zero-field-cooled / field-cooled protocols.
- **Analysis:** finite-size scaling, data collapse, peak finding with
  safeguards against grid-edge and under-resolution artifacts, percolation
  cluster statistics.
- **Validation before trusting a new system:** exact 1D transfer-matrix
  results, Onsager's 2D solution, literature 3D values and exact enumeration
  of small frozen films; the later studies fix their pass/fail criteria
  before the production run.

## Repository layout

Each `expN_*` folder is one self-contained study: the simulation script writes
raw per-replica data and a metadata file (all parameters plus the master
random seed) to `data/`; `analyze_and_plot.py` reads `data/` only and writes
`figures/`; the physics modules used are frozen copies inside the folder; the
`README.md` gives motivation, method, validation, results and caveats.

| Folder | Study |
|---|---|
| `exp1`–`exp2` | Validation: 1D chain and 2D lattice against exact results |
| `exp3`, `exp15` | Ballistic-deposition morphology in 1+1D and 2+1D |
| `exp4` | Ising model on a single deposited layer |
| `exp5`–`exp7`, `exp9`–`exp10` | Phase transition of porous films grown on a line, with clean controls |
| `exp8`, `exp21` | Hysteresis: clean lattices, then the porous film |
| `exp11`–`exp13`, `exp17` | Ordering at the growth surface versus the bulk |
| `exp14`, `exp16` | 3D validation and the porous 3D film |
| `exp18`, `exp23` | Critical thickness of films grown on a plane |
| `exp19` | Films of fixed thickness on a line |
| `exp20` | Growth rules, percolation and fragment statistics |
| `exp22` | Superparamagnetism of fragmented films |
| `exp24` | Dimension, density and pore statistics of the films |

## Running

Python 3 with `numpy`, `scipy`, `matplotlib` and `pandas`. Inside an
experiment folder:

```bash
python3 run_study.py --quick     # smoke test at small size (where available)
python3 run_study.py             # full run (minutes to hours)
python3 analyze_and_plot.py      # figures from data/
```

Raw data is included in the experiments' `data/` folders, so the analysis
scripts run without repeating the simulations.

## Author

Subhav Mittal, IIT Delhi. Supervised by Prof. Sujin Babu.
