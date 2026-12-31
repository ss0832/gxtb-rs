# Periodic systems (3D cells)

gxtb-rs extends the g-xTB model to 3D periodic boundary conditions:
Γ-point Born–von-Kármán SCF with every production term periodized (Ewald
monopole electrostatics, AES multipole Ewald, image-folded overlap/H0/ACP/
anisotropy, minimum-image exchange, real-space repulsion/CN/D4 lattice
sums), Γ-centered k-point sampling via an exact BvK supercell engine,
analytic forces, an **analytic stress tensor** (single SCF; the CLI/Python/ASE
paths all route through it, with a finite-difference fallback only for the rare
open-shell partial-exchange case), and combined geometry + cell relaxation.

The unrestricted periodic analytic Cartesian Hessian uses commutator DIIS
(CDIIS) for its electronic reference when no mixer is specified. Set
`--mixer` in the CLI or `mixer` in the Python and ASE settings to select an
explicit algorithm. [Pulay (1980)](https://doi.org/10.1016/0009-2614(80)80396-4).

**Note — no oracle.** The official g-xTB code is molecular-only, so
there is no reference implementation to compare periodic numbers against.
The PBC path is validated exclusively by internal machine-precision
consistency gates (NaCl Madelung constant vs the analytic 1.747565,
supercell size-extensivity, molecular limits in large boxes, k-grid vs
supercell folding identities, analytic forces vs central finite differences
at 2.5e-7 Eh/bohr, mirror/symmetry covariance — see
`src/periodic/THEORY.md`). Treat periodic *physics* (lattice constants,
surface energies) with the same qualitative caution as any tight-binding
model, and converge your k-grid: Γ-only sampling of small cells carries a
large band-sampling error.

## Input format, and the periodic CLI flags

Input is extended XYZ — add ASE-convention lattice row vectors to the
comment line (same unit as the coordinates):

```text
3
Lattice="5.29 0.0 0.0  0.0 5.29 0.0  0.0 0.0 5.29" pbc="T T T" water box
O 0.000000  0.000000 -0.075791
H 0.000000  0.788259  0.601418
H 0.000000 -0.788259  0.601418
```

```sh
# periodic single point: energy + analytic forces (Γ-point BvK)
target/release/gxtb-rs --params data/parameters crystal.xyz

# stress tensor sigma = (1/V) dE/deps (ANALYTIC: single SCF + per-term
# strain virials) + pressure in GPa
target/release/gxtb-rs --params data/parameters --stress crystal.xyz

# Γ-centered 2x2x2 k-grid (BvK supercell engine; energies/forces are per
# SUPERCELL = 8 primitive cells)
target/release/gxtb-rs --params data/parameters --kpoints 2 2 2 crystal.xyz

# the same for a ferromagnetic crystal with 5 unpaired electrons per primitive
# cell (see "Open shells on a k-point mesh" below)
target/release/gxtb-rs --params data/parameters --uhf 5 --kpoints 2 2 2 mno.xyz

# combined geometry + cell relaxation (analytic forces + analytic stress);
# writes extended XYZ with the relaxed Lattice=
target/release/gxtb-rs --params data/parameters --cell-opt crystal.xyz
```

```python
# native (atomic units): energy / analytic forces / analytic stress
import numpy as np
from gxtb_rs import gxtb_native
res = gxtb_native.periodic_single_point(
    [11, 17],                                          # NaCl primitive fcc
    np.array([[0.0, 0.0, 0.0], [5.33, 5.33, 5.33]]),   # positions, Bohr
    np.array([[0.0, 5.33, 5.33], [5.33, 0.0, 5.33], [5.33, 5.33, 0.0]]),  # cell, Bohr
    params="data/parameters", forces=True, stress=True)   # stress=True -> analytic tensor
print(res["energy_per_cell"], res["forces"], res["charges"])
print(res["stress"])          # (3, 3) sigma in Eh/bohr^3 (ANALYTIC, single SCF), or None

# k-point sampling (Gamma-centered n1xn2xn3; energies/forces are per SUPERCELL
# = n1*n2*n3 primitive cells; uhf= is per primitive cell):
res_k = gxtb_native.periodic_single_point(
    [11, 17],
    np.array([[0.0, 0.0, 0.0], [5.33, 5.33, 5.33]]),
    np.array([[0.0, 5.33, 5.33], [5.33, 0.0, 5.33], [5.33, 5.33, 0.0]]),
    params="data/parameters", forces=True, kpoints=(2, 2, 2))
```

```python
# ASE: periodic cells dispatch automatically on atoms.pbc; stress enables
# cell relaxation through the standard filters
from ase import Atoms
from ase.optimize import BFGS
from ase.filters import FrechetCellFilter
from gxtb_rs.gxtb_ase import GxTB

atoms = Atoms(...)                    # with cell=... and pbc=True
atoms.calc = GxTB(params="data/parameters", kpts=(2, 2, 2))
atoms.get_potential_energy()          # eV (per primitive cell)
atoms.get_forces()                    # analytic, eV/A
atoms.get_stress()                    # Voigt (6,), eV/A^3 — ANALYTIC (single SCF)
BFGS(FrechetCellFilter(atoms)).run(fmax=0.05)   # cell + geometry relaxation
```

## Speed, memory and instruction sets

Energies, forces, stresses and Hessians sum the images of a shell pair in one
kernel and transform the sum once. The gradient is contracted as it is formed,
so a cell needs no matrices of `3N` components in memory. On a k-point grid the
forces take the atom pairs of one cell and repeat the result. The interaction of the
atomic multipoles and the dispersion coefficients is tabulated once per geometry.

The vectorized loops run with AVX2 where the CPU has it, chosen at run time. The
result has the same bits with and without it. The environment variable
`GXTB_RS_SIMD` fixes the route: `baseline`, `avx2` or `auto` (the default).

```python
import gxtb_rs
gxtb_rs.simd_instruction_set()  # "avx2" or "baseline"
```

Two switches restore the former routes for comparison:
`DIAG_GENERAL_IMAGE_INTEGRALS=1` evaluates every image as a molecule, and
`DIAG_MATERIALIZED_GRADIENT=1` stores the derivative matrices. Results agree to
rounding (about 1e-13 relative); a k-point SCF agrees within its convergence
threshold.

## Slabs and chains (per-axis periodicity)

**Per-axis periodicity: 2D slabs and 1D chains.** The `pbc=` key of the
extended-XYZ comment line takes mixed values, `--pbc T T F` says the same
thing on the command line, `periodic_single_point(..., pbc=[True, True,
False])` on the native surface, and ASE's own `atoms.pbc` is honoured per
axis by the energy / forces / stress batch. `T T F` (and permutations) is a
slab, `T F F` a chain, `T T T` the 3D bulk (unchanged, bit for bit), and
`F F F` on a cell means "molecule" — the lattice is dropped. `--pbc` and a
file's `pbc=` disagreeing is an error, not a precedence rule: they name
different systems.

```sh
# a slab: periodic along a1/a2, a3 spans the vacuum
target/release/gxtb-rs --params data/parameters --pbc T T F slab.xyz
# a chain along a1
target/release/gxtb-rs --params data/parameters --pbc T F F chain.xyz
```

What that buys, and what it does not:

- **Exact:** every real-space lattice sum — repulsion, CN, D4, the
  short-range halves of the γ2/AES splits, EEQ-BC, the softmin exchange
  window, the band folds, the Hessian image walks — emits only the `n = 0`
  image along a vacuum axis, so the short-range physics of a slab is the
  slab's. `--kpoints` must be 1 along a vacuum axis and band paths must stay
  in the periodic reciprocal subspace.
- **Approximate, and gated:** the electrostatics stays the 3D Ewald sum over
  the vacuum-padded cell, which is the energy of an infinite *stack* of
  slabs or chains. After the SCF the run prints a rigorous bound on the
  interaction between the copies (exponential in the vacuum for a slab,
  `1/L_vac⁴` for a chain) and refuses when it exceeds 1e-6 Eh per cell,
  naming the thickness that would do.
- **Polar slabs:** a slab with a dipole across it has a uniform field between
  its stacked copies that no vacuum removes. The lattice sum of a slab
  therefore contains the slab dipole term `−(2π/V)(z_i − z_j)²` for every pair
  of charges, dipoles and quadrupoles
  ([Yeh and Berkowitz 1999](https://doi.org/10.1063/1.479595)). It enters the
  energy, the orbital energies, the forces, the stress, the Hessian and the
  third derivatives, and what remains falls off exponentially with
  the vacuum. The report gives the size of the term
  (`stack.depolarization_energy`) and the step of the electrostatic potential
  from one side of the slab to the other (`stack.vacuum_potential_step`; in
  Python `vacuum_potential_step`), which is the difference of the work
  functions of the two faces. Orbital energies are measured from the middle of
  the two vacuum levels. A slab without a dipole has the same energy, forces
  and stress as without the term; its orbital energies shift by a constant and
  its Hessian changes for motion along the normal, because such motion makes a
  dipole. `pbc="T T T"` over the same cell is the plain stack.
- **Refused:** a chain with a dipole across it (its term is not implemented); a
  charged slab or chain (the neutralizing background would fill the vacuum);
  `--cell-opt` / `--elastic` / `--toec` / `--foec` / `--gruneisen`, which need
  every lattice vector to be a cell degree of freedom (strain response); and the
  phonon non-analytic correction `--nac`, whose 3D `q → 0` limit is finite and
  direction-dependent while a slab's vanishes linearly in `|q|` — a different
  limit, not an approximation a thicker vacuum fixes (the Ewald structure-factor route). `--phonons`
  itself works, on the points of its grid. Between them a band path uses the
  dipole sum of the stack, so close to Γ the branches polarized along the normal
  are approximate until the grid is dense.
- **Reported, with a caveat printed next to it:** `--stress` on a slab or
  chain is the exact affine-strain derivative `(1/V) ∂E/∂ε` of the computed
  energy, all nine components — but `V` includes the vacuum and the
  components along a non-periodic axis are the affine virial there, not a
  lattice property. The stress report says so.

## Stress

**Stress API — the CLI, native and ASE front-ends all share one analytic
tensor.** The periodic stress `σ_αβ = (1/V) ∂E/∂ε_αβ` is assembled from a
Single converged SCF plus per-term strain virials (band + Pulay, unified
exchange, every charge order, AES multipoles, repulsion, D4 two-body/ATM, ACP,
H0-anisotropy, and the open-shell spin channel) — it is *not* the old 12-SCF
finite difference. The three entry points reach it identically:

- **CLI**: `--stress` prints the (3×3) tensor + pressure; `--cell-opt` calls it
  once per optimizer evaluation (so cell relaxation no longer pays 12 SCFs/step).
- **native**: `periodic_single_point(..., stress=True)` → `result["stress"]`, a
  `(3, 3)` `ndarray` in Hartree/Bohr³ (or `None` when `stress=False`).
- **ASE**: `atoms.get_stress()` → the 6-component Voigt vector in eV/Å³, which
  also drives `FrechetCellFilter` / `UnitCellFilter` cell relaxation.

Closed-shell cells (crystals) and the full-physics open-shell case are always
analytic; a finite-difference fallback (`strain_step`, default 1e-4) is used
Only for open-shell cells whose exchange is *partial* (MFX enabled but BOCORR +
OFX not both on). The analytic tensor reproduces the finite-difference reference
to `< 5e-5`. Cost scales with the periodic-image count, so it is very fast for
isolated/large-cell systems and heavier (image-sum dominated) for dense crystals.

## Periodic excited states, and what PBC does not support

Periodic TD excited states work at the Γ point (`--td N` on a periodic
input; the Γ-BvK linear response reuses the molecular TDA/RPA machinery on
the periodic state). Transition intensities use the **velocity gauge**
(`f_vel`) because the length-gauge position operator is ill-defined under
PBC, so the length-gauge transition dipoles and `--td-spectrum` are
disabled for cells, and the printed `f_vel` column is the meaningful
oscillator strength.

The analytic gradient (`--td-state K`) and Hessian (`--td-hessian K`) of an
isolated root and the excited-state optimizer (`--opt-excited K`) work at the Γ
point as well, for singlets, triplets and open shells, TDA and RPA. The
optimizer moves the atoms at fixed lattice; there is no excited-state stress.
With `--kpoints` these functions treat the Born–von Kármán supercell, and an
excitation then belongs to the whole supercell. Its energy is not a quantity
per primitive cell, and the gradient, Hessian and optimized positions list all
supercell atoms.

`--exafs` takes the Debye–Waller factors of a crystal from its phonons on a q
grid, `--exafs-qgrid N1 N2 N3`.

Not available under PBC (clear errors, no silent fallback): uniform
electric fields and static polarizabilities (both need the position
operator).

## Open shells on a k-point mesh

`--uhf N` or `--multiplicity M` with `--kpoints` (Python `uhf=` with
`kpoints=`, ASE `uhf=` with `kpts=`) runs the unrestricted SCF on the mesh. `N`
counts the unpaired electrons of one primitive cell, and all cells of the mesh
are parallel: an antiferromagnet needs a cell that holds its order. Each spin
channel has its own Fermi level, and both spin densities carry the translations
of the primitive cell. Energies, forces, stress and charges are those of the
Born–von Kármán supercell at Γ in that symmetry.

The single point, forces, stress, `--opt`, `--cell-opt`, `--hessian`, `--bands`
and `--dos` run on the mesh. `--bands` and `--dos` report the alpha channel and
then the beta channel, one state per band; a saved file holds the two tables one
after the other, headed `# spin alpha` and `# spin beta`, and the Python report
holds the second channel under `beta`. The response properties with their own
torus (`--phonons`, `--dielectric-tensor`, `--dielectric-q`, `--born-charges`,
`--elph` and the others) converge their open-shell reference on the mesh of that
torus. D(q) of a gapped open shell is solved per q, for both spins at once; a
smeared open shell folds the analytic Hessian of the supercell instead.

Things to know before trusting a number:

- A crystal with a partly filled d or f shell has several SCF solutions.
  Ferromagnetic NiO on a 2×2×1 mesh first converges to a metal that fills the
  beta e_g shell evenly, 0.018 Eh per cell above the insulating state. The
  default run therefore restarts from a turned start on the supercell and keeps
  a lower state. It cannot prove that no lower state exists. Two warnings
  remain: one when the supercell holds a lower state whose order differs from
  cell to cell, and one when a band is filled at some k points only at zero
  temperature. `--etemp` is the remedy for a metal.
- The derived properties that take `kpoints=` in Python (relaxation, equation
  of state, elastic constants) run the supercell at Γ, not the mesh. An open
  shell is not held to the translations of the primitive cell there, and can
  settle in the state of the first warning.
- The check costs SCF time; `--keep-degenerate-state` turns it off and says so.
- The mesh is Γ-centred. Shifted meshes, which include the Monkhorst–Pack
  meshes with even divisions, are not available, for closed shells either. The
  ASE calculator refuses a `kpts` that is not three positive integers.
- The supercell holds at most 254 unpaired electrons, which limits the mesh of a
  strongly magnetic cell (50 cells at 5 per cell).
- Third and fourth derivatives of an open shell run at Γ of an explicit
  supercell only.

## The d/dk-DFPT field response: dielectric tensor, Born charges, polarization

The periodic `d/dk`-DFPT field response that replaces the position operator
under PBC — the dielectric tensor ε∞, the first-principles Born charges and
the Wilson-loop polarization — is on **all three surfaces** as of the periodic electric-field response
plus its report-level drivers (`dfpt::report::{dielectric_tensor_report,
born_charges_dfpt_report, berry_polarization_report}`):

```sh
gxtb-rs --dielectric-tensor 3 1 1 --dielectric-tensor-save eps.txt crystal.xyz
gxtb-rs --born-charges 3 1 1 --born-charges-source dfpt crystal.xyz
gxtb-rs --berry-polarization 3 1 1 crystal.xyz
# and its strain derivative — the PROPER piezoelectric tensor (the piezoelectric response)
gxtb-rs --piezo 3 1 1 --piezo-columns xx,yy,zz --piezo-save e.txt crystal.xyz
```

Three things about them, each of which is a real trap:

- **ε∞ here is not `--nac-epsilon`.** The phonon band path still takes ε∞ as
  an input from you and does *not* consume the computed tensor. Asking for
  `--dielectric-tensor` changes nothing about what `--nac` uses; connecting
  the two is a separate decision that has not been taken.
- **`--nac` consumes `Z_model`, not the DFPT `Z*`.** The first-principles
  charges are a *selectable source* (`--born-charges-source dfpt`,
  `born_charges(source="dfpt")`, `get_born_charges(source="dfpt")`) beside the
  unchanged default `model`; every result carries a `source` field.
  A converged DFPT calculation uses analytic `F_R` columns, including the
  periodic AES contribution, and reports `Analytic` provenance. The
  `DIAG_PERIODIC_AES_FR_FD` diagnostic replaces the AES part of those columns
  with cell-preserving finite differences and reports `FiniteDifference`
  provenance when those rows are used.
- **The Berry polarization is defined only modulo the quantum `a_α/V`.** Only
  a difference along an adiabatic path, reduced to the nearest quantum, is
  physical. `total` therefore never comes back without `quantum`, `sampled`
  (which lattice directions carried a string at all — a direction with fewer
  than three BvK divisions carries none) and `determined`, and there is no
  convenience that reduces it to one branch for you. It is deliberately not
  the ASE `polarization` property for the same reason.
- **The piezoelectric tensor inherits that bookkeeping.** `--piezo` differences
  the reduced phase (so the branch cancels), but a component whose lattice
  direction carries no string stays undetermined: `column_determined` (3 × 6)
  says which entries are real and which are zero by omission, and reading
  `clamped` without it cannot tell the two apart. Its AES atomic-dipole leg is
  printed separately from the Berry-phase leg because a route that drops it
  passes every symmetry gate — on the LiH chain it is 60 % of the tensor.

These converge in the BvK replication you pass, not in `--kpoints`: ε∞
measures 95 on a `[1,1,1]` torus and 12 on `[3,1,1]` for NaCl.

## v0.4.8 overlap interpolation and relaxation

The finite BvK SCF grid and off-grid interpolation are separate numerical operations. Moving folded overlap blocks to shortest-image translations agrees on the original grid but need not retain the positive Gram metric between its points. Band and off-grid topology consumers now reconstruct unaliased Gaussian overlap images and verify agreement at the original grid. The Fock interpolation still depends on the SCF grid; a positive overlap alone does not establish a resolved gap or k convergence.

For a finite Berry link, the midpoint expression has the intended first derivative but may fail to transport the endpoint metric consistently. Let the endpoint metrics be `S_l` and `S_r`, and the midpoint AO link be `B`. The off-grid path forms `O=S_l^(-1/2) B S_r^(-1/2)`, uses its polar unitary `Q`, and returns `S_l^(1/2) Q S_r^(1/2)`. It therefore satisfies `B_fixed^H S_l^(-1) B_fixed=S_r`. When `B(0)=S` and `B'(0)+B'(0)^H=S'`, this changes the link only at second order. The procedure discretizes the model connection; it is not an exact finite-wavevector Gaussian position matrix element. Nonpositive endpoint metrics and singular transport are errors, with no eigenvalue floor.

The field, polarization and geometry-response routes retain their matched original overlap derivatives. Their results must be assessed at their own replication and response tolerances. Substituting the off-grid metric into those derivatives without deriving its geometry dependence would be inconsistent. Independent force/stress and response regression tests accompany the optimization change; an optimizer's accepted-density history is not reused in standalone linear response.

Periodic atomic and cell optimizers use the same converged state for their objective and derivatives and carry density only between accepted points. Line-search trial collisions, excessive image enumeration, SCF failure and exchange-window failure trigger a smaller trial when the starting point is valid. These numerical domain checks are not physical repulsive potentials. A force/stress convergence flag does not certify a stable or experimentally reproduced crystal phase.

`validation/lif-sampling-v048` preserves the Gamma/222/333 energy comparison. `validation/lif-kopt-natural-v048` preserves the independent, time-unlimited 222 relaxation results. `validation/crystal-system-v048` and its geometry audit preserve seven real phases, including refusals, time limits and phase changes. Historical calculations retain their executable hashes.

### Insulating-manifold and phase-resolution requirements

The molecular static and dynamic polarizability APIs and their RPA electric
transition spectrum require an isolated system. For a periodic cell, the
electric response uses the covariant k derivative and is available through
the periodic dielectric tensor. [Nunes and Gonze](https://doi.org/10.1103/PhysRevB.63.155107)
give the homogeneous-field perturbation in periodic insulators.

The crystal Chern/Wannier manifold checks the occupied/virtual gap at evaluated k points, using an explicit 1e-8 Eh band-degeneracy resolution with a roundoff scale. Degeneracy within the occupied block remains supported. A gap closing across its occupation boundary does not define the insulating projector needed by this route. A phase step at half a quantum, or a plaquette on the principal-phase branch cut within 1024 machine epsilons, has an ambiguous orientation and is refused. Chern algorithms that disagree are also refused. A small gap between sampled points can still require finer sampling; these checks are not a proof of a continuum gap.

For macroscopic polarization, the determinant phase of each longitudinal
Wilson loop is continued to its nearest branch on the adjacent transverse
strings. The integer branch shifts must agree on every closure, including
the periodic seams. A half-turn step or inconsistent closure raises an
input error. The reported mean is a representative modulo one complete
turn, independent of the transverse origin when the grid resolves a
periodic continuous lift. A coarse mesh can miss winding between its
samples, so convergence under transverse refinement still matters.
[Crystalline polarization](https://doi.org/10.1103/PhysRevB.47.1651)
and [hybrid Wannier centers](https://doi.org/10.1103/PhysRevB.83.235401)
describe the phase and its transverse evolution.

The band-resolved Berry-dipole estimator is refused when its largest Fermi-window plaquette flux exceeds the existing 0.5 pi resolution criterion. The public constant retains its historical `BERRY_DIPOLE_PHASE_WARNING` name for compatibility. This prevents unresolved tensors from being returned with only a warning; it does not supply a general nodal-metal response algorithm. Finite-temperature filling, SCF replication, interpolation and curvature mesh all require their own convergence assessment.

Standalone off-grid callers can select `BlochImages::of_unaliased_metric(ground, ao_position, state, supercell_molecule)`, matching the band/topology report drivers. `BlochImages::of` selects the original folded geometry-response family. Comparisons between direct and report APIs must select the same metric and finite-step link discretization.

### Momentum derivatives at fixed magnetic flux

`MagneticSupercell::bloch_cartesian_derivative` returns the analytic
Cartesian momentum derivatives of the complex Hamiltonian and overlap of
the commensurate Peierls model. Every derivative along axis `a` multiplies
the ordinary Bloch phase of a magnetic-supercell translation `T` by
`i T_a`. The Peierls phase, magnetic boundary phase and quantized flux are
held fixed. A single axis gives units of Eh·bohr for the Hamiltonian and
bohr for the overlap. With two axes the respective units are Eh·bohr² and
bohr². The model uses the converged field-free Fock image blocks.
[Brown (1964)](https://doi.org/10.1103/PhysRev.133.A1038),
[Zak (1964)](https://doi.org/10.1103/PhysRev.134.A1607).

For periodic H₂ in a tilted cell at one third of a flux quantum, four
independent momentum displacements from 0.012 to 0.0015 bohr⁻¹ compare
all complex components of the three first and six second derivatives.
The largest Richardson differences were `3.42e-8` Eh·bohr and
`5.06e-8` bohr at first order, and `2.05e-7` Eh·bohr² and
`3.03e-7` bohr² at second order. Simultaneous reversal of the flux and
momentum gives the complex conjugate of each derivative with the sign of
its momentum order.

The signed flux is the physical field through the oriented lattice
plane. A directed electron hop acquires phase `−∫ A·dr/c`. In the
symmetric gauge this gives `+B·(R_bra×R_ket)/(2c)`, the same phase used
for molecular London orbitals. The magnetic boundary uses the same
electron charge. An isolated chiral triangle gives a finite-field
moment of `-5.27113265635e-3` a.u. and a separate Hellmann–Feynman
moment of `-5.27113265634e-3` a.u. The flux-reversed Hall response
changes sign.
[Brown (1964)](https://doi.org/10.1103/PhysRev.133.A1038),
[Ditchfield (1974)](https://doi.org/10.1080/00268977400100711).

At zero flux, real g-xTB image blocks retain their original precision and
use the same paired Hermitian fold as the field-free Bloch problem. For
the H₂ test in a cubic cell, all Hamiltonian and overlap entries and all
eight band energies over four points agree bit for bit with that fold.

### Frozen nonorthogonal Peierls response

`MagneticCell::frozen_peierls_response` computes the first and second
magnetic derivatives of the grand potential along the flux-plane normal.
It applies the same centre-to-centre Peierls phase to the Hamiltonian and
the overlap. The field-free image amplitudes are fixed, occupation is
integer in the chosen spin channel, and the sampled gap must contain
the chemical potential. The orbital magnetization is per unit volume.
The magnetizability is per primitive cell in Eh per squared Gaussian
atomic unit of field. Use the two corresponding spin contributions for
a closed-shell reference.

The response solves the right magnetic resolvent of `z S - F`. The
covariant image derivatives act on both `F` and `S`. In the integral over
the Brillouin zone, the trace of the overlap times the magnetic
resolvent equals the trace of their magnetic product. The corresponding
Peierls phases cancel when the product returns to its original AO.
The finite energy contour encloses the occupied spectrum. The reported
contour error and the sampled gap apply to the chosen momentum mesh.
Converge the momentum mesh separately.
[Gonze and Zwanziger (2011)](https://doi.org/10.1103/PhysRevB.84.064445).

For a tilted periodic H₂ cell with a `[2,2,1]` field-free SCF reference,
the `[16,16,1]` response gives `1.28723148e-6` Eh per squared atomic
unit of field. Rediagonalizing the finite generalized pencil at positive
and negative `1/6`, `1/12`, `1/24` and `1/48` flux quanta yields
`1.28723080e-6` after two Richardson steps. The zero-field orbital
magnetization vanishes to `6.9e-23` a.u./bohr³. An independent
nonorthogonal ring with a time-reversal-breaking hopping phase tests
the nonzero magnetic moment and its sign.

`MagneticCell::frozen_peierls_fourth_response` uses the same contours and
an analytic two-variable covariant Taylor recurrence for the resolvent.
It reports the four field coefficients and the axial fourth derivative
`-d⁴Ω/dB⁴` per primitive cell. In the tilted H₂ example the derivative is
`-1.50629367e-7` Eh per fourth power of the atomic unit of field. The
four-flux finite-spectrum extrapolation gives `-1.50529833e-7` in the
same units. The sampled fourth-order particle coefficient is
`-6.93e-3` on the `[16,16,1]` mesh. The contour error is `5.69e-12`.
Assess mesh convergence separately from the reported contour error. The
simple nonorthogonal ring also has an exact quotient of trigonometric
polynomials in the magnetic field, used to test all four coefficients.

Both routines use the field-free g-xTB image amplitudes. With
`MagneticCell::with_pair_midpoint_kinetic` they also include the
paramagnetic and diamagnetic Gaussian integrals in the same model as
the finite-flux pencil. These are the matrix elements of
`b L_n + (b²/2)(r² - (n·r)²)`, with the position referred to each AO
pair midpoint, the field normal `n`, and `b = B/(2c)`. The explicit
kinetic blocks multiply the Peierls phase. Their cross terms with the
phase enter the covariant magnetic Taylor expansion. The g-xTB
exchange response and self-consistent finite-field SCF are separate
extensions of this independent-electron model. The restricted magnetic Γ
SCF below evaluates shell charges and exchange in the field.
[Ditchfield (1974)](https://doi.org/10.1080/00268977400100711).

For H₂O in a `30×31×32` bohr bulk cell with a `[2,2,1]` SCF
replication, the positive and negative unit flux pencils reproduce the
separate molecular London Hamiltonian and overlap in the Landau gauge
to `2.60e-15` Eh and `3.90e-17`. The analytic axial susceptibility
per spin is `-6.27244910e-5` Eh per squared atomic unit of field.
Independent diagonalizations at four signed flux magnitudes agree
within `1.48e-12` in these units.

`MagneticSupercell::primitive_density` folds the occupied complex magnetic
Bloch density back to primitive-cell AO image blocks. It removes the
same parallel-transport phase and applies the inverse magnetic-supercell
Bloch phase. It reports the number of electrons per primitive cell from
both the magnetic Bloch trace and the real-space metric contraction. The
maximum variation between transported magnetic columns reports the
error from averaging a grid that fails to close under a magnetic
translation. The inverse Fourier transform also needs a mesh that resolves
the retained lattice translations. A properly closed magnetic mesh can
still alias distinct AO images if it is too coarse.

For the tilted H₂ cell at one third of a flux quantum, `[1,6,2]`
magnetic sampling gives one occupied electron per primitive cell in a
single spin channel and reproduces primitive covariance to `1.67e-16`.
The corresponding residual on `[1,2,2]` is `3.47e-2`. An imaginary
image element of magnitude `6.59e-3` changes sign under field reversal.
Independent finite orbital energies for real and imaginary image
perturbations reproduce the density contractions within `9.8e-13`.
[Brown (1964)](https://doi.org/10.1103/PhysRev.133.A1038).

`MagneticCell::frozen_peierls_density_derivative` returns the analytic first
derivative of the phase-transported primitive AO density images, per
Gaussian atomic unit of field and for one spin channel. With `A = z S - F`
and `b = B/(2c)`, the coefficient of `b` in the right covariant resolvent is
`G₀ [T₁ + i(Dₓ A G₀ Dᵧ A - Dᵧ A G₀ Dₓ A)] G₀`. Here `T₁` is the optional
Gaussian kinetic block and `D` differentiates the Bloch images including
the intracell AO displacements. An occupied contour gives the density
derivative. Its metric contraction reports the particle response at fixed
chemical potential. Converge the contour and the momentum mesh separately.
[Gonze and Zwanziger (2011)](https://doi.org/10.1103/PhysRevB.84.064445).

### Self-consistent orbital response at magnetic Γ

`magnetic::periodic_magnetic_gamma_scf` uses the unfolded AO core and metric
images of a restricted ordinary Γ reference on the same magnetic
supercell. It checks the reconstruction at zero field before imposing
the electronic Peierls phase, magnetic boundary condition and local
Gaussian magnetic kinetic terms. The complex Γ iteration rebuilds the
shell charges and unified exchange in the field-dependent metric. When the
reference includes atomic correction potentials, the code applies the same
magnetic translation phase to the rectangular Gaussian projector overlaps
and adds their weighted Gram matrix to the one-electron core. The basis
selection, including `ACP_H0BASIS`, is shared with the ordinary periodic
reference. The diagnostic request defaults to no ACP and accepts
`include_acp` to enable it. The model uses a fixed basis and nuclear
geometry at zero electronic temperature. AES and zeroth-order anisotropy
remain outside this model. The reported energy is electronic. General
magnetic momentum sampling requires a separate complex `k`-SCF.

`magnetic::periodic_magnetic_gamma_unrestricted_scf` uses the same AO
operators for collinear open-shell references. It reconverges both densities
with fixed `Nα` and `Nβ`, including the shell spin potential and
same-spin exchange. The orbital field couples to both channels.
[Pople and Nesbet (1954)](https://doi.org/10.1063/1.1740120).

The periodic ACP energy, Cartesian forces, stress and projector-overlap
jets use the same AO basis. With `ACP_H0BASIS` enabled, the jets carry the
scaled exponents and renormalized contraction. In a skew bulk water cell,
all projector elements agree with the ordinary SCF at zero strain.
Central differences with fresh SCFs across four strains give
Richardson discrepancies of `4.94e-12` and `7.53e-10` in the first and
second derivatives of the dimensionless overlap.
[Froitzheim et al.](https://doi.org/10.26434/chemrxiv-2025-bjxvt).

For the tilted H₂ cell, ±1/3 flux quantum on the `3×1×1` magnetic cell
converges in seven cycles with six electrons and a commutator residual
of `2.39e-10`. The full density obeys conjugation under field reversal.
The electronic energy change is `0.1559620066408` Eh per magnetic cell.
The largest imaginary density element is `0.1223136394` and its largest
change from a frozen-core diagonalization is `0.0067115465`. With H₂ in
a `32×33×34` bohr cell at unit flux, the change relative to zero field is
`1.573772694741e-5` Eh. A separately converged molecular London calculation
yields `1.573772694707e-5` Eh. The two entire density matrices agree to
`3.33e-16` in the common gauge.

A tilted NH₂ primitive cell with flux ±1/3 produces an 18-AO magnetic
supercell with 12 α and 9 β electrons. The two field signs give conjugate
densities, with metric idempotency errors below `9e-16` in both channels.
The maximum of the two SCF residuals is `8.92e-11`. For NH₂ in a
`128×132×136` bohr cell at 16 flux quanta, the self-consistent orbital
energy change is `4.1561645081e-5` Eh. An independent molecular
pair-midpoint London calculation gives `4.1561632856e-5` Eh. After gauge
transport and subtraction of the zero-field density difference, the full
induced α and β density discrepancies are `3.83e-9` and `6.70e-9`.
Forcing H₂ through both spin channels reproduces the paired energy and
each half-density within `2.23e-16`.

See the [commensurate magnetic Γ request](response-diagnostics.md)
for the CLI, native Python and ASE entries.
[Brown (1964)](https://doi.org/10.1103/PhysRev.133.A1038),
[Ditchfield (1974)](https://doi.org/10.1080/00268977400100711),
and [Froitzheim et al.](https://doi.org/10.26434/chemrxiv-2025-bjxvt).

### Adjoint orbital shielding in the projected model

`magnetic::periodic::projected_direct_nmr_shieldings` computes the orbital
shielding of an integer-filled bulk reference in the SCF-grid-projected
valence model. Its shielding axes, units and zero-average periodic
nuclear source agree with `converse_nmr_shieldings_with_options`.
The exchange term is assembled with three adjoint responses, one for
each uniform-field direction. The adjoint source is the derivative of
the projected orbital moment with respect to the periodic imaginary
exchange operator. Its contraction with the bare nuclear dipole is
added to the explicitly evaluated nuclear contribution. The cost of
building the adjoint source grows with the number of AO image pairs.

The returned tensor has one row per uniform-field direction and one
column per nuclear-moment direction, in ppm. The projection assumes the
same field-free Gaussian subspace and occupied insulating gap as the
converse orbital moment. The uniform-field GZ-X implementation defines
a separate route with magnetic derivatives of the exchange functional.

For bulk LiH the direct and converse contractions agree over the
eighteen tensor components to `5.69e-14` ppm at Γ and `1.13e-12` ppm
on the `[2,1,1]` SCF grid, with largest components of 34.75 and
25.20 ppm, respectively.
[Public request and Python entries](response-diagnostics.md).
[Thonhauser et al. (2009)](https://doi.org/10.1063/1.3216028).
