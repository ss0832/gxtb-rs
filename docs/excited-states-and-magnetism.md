# Excited states, spin flip and magnetic response

MRSF-g-xTB and RO-g-xTB, then magnetic response and the CD/NMR spectra.

Contents:

- [MRSF-g-xTB and RO-g-xTB](#mrsf-g-xtb-and-ro-g-xtb)
- [Molecular noncollinear spinor g-xTB](molecular-spinor-gxtb.md)
- [Magnetic response and spectra](#magnetic-response-and-spectra)

## MRSF-g-xTB and RO-g-xTB

Two related methods built on one restricted open-shell (ROKS) reference of the
g-xTB Hamiltonian:

- **RO-g-xTB** — the ROKS ground state of an open-shell molecule or cell: one set of
  spatial orbitals shared by both spins, with its analytic gradient and
  Hessian. Use it when you want a spin-pure open-shell reference
  (`⟨S²⟩ = S(S+1)` exactly) instead of the default spin-unrestricted (UHF)
  g-xTB.
- **MRSF-g-xTB** — mixed-reference spin-flip TDA on the ROKS **triplet**. From
  one triplet calculation it gives the singlet and triplet states of the
  molecule, including the ground singlet S0 of diradicals, twisted and
  bond-breaking geometries and S0/S1 conical intersections, which a linear
  response from a closed-shell reference cannot describe. The states come
  with analytic gradients and Hessians.

The derivation is theory §31 (`docs/theory.md`); the status
and gates are design §10b (`docs/design.md`). Both methods are
**experimental** (see [What to trust](#what-to-trust)).

### Which one do I need?

| you want | use |
|---|---|
| the energy, forces, geometry or frequencies of an open-shell molecule without spin contamination | **RO-g-xTB** (`gxtb-rs roks`, `gxtb_native.roks`, `GxTB(roks=True)`) |
| the default open-shell g-xTB (lower energy, spin-polarized) | nothing new: the ordinary UHF (`--multiplicity`, `uhf=`) |
| singlet and triplet excited states of an open-shell or diradical system, the ground singlet of a diradical, S0/S1 crossings | **MRSF-g-xTB** (`gxtb-rs mrsf`, `gxtb_native.mrsf`, `get_mrsf`) |
| excited states of an ordinary closed-shell molecule near its equilibrium | TD-g-xTB (`--td N`, `excitations`); MRSF also works on the closed-shell input directly (below) |
| vertical absorption from a molecular parent into a diffuse ionic attachment channel, or absorption within a bound attachment manifold | [Ionic-core excitation energies, transition dipoles and oscillator strengths](ionic-virtual-orbitals.md#optical-excitations) |

### The input

- **RO-g-xTB** takes any open-shell input: give the multiplicity
  (`--multiplicity 2`, `3`, ...) or the number of unpaired electrons (`--uhf N`
  on the CLI, `uhf=N` in Python and ASE). The reference is the high-spin one.
  A closed-shell input is refused unless you ask for the unrestricted loop
  (`--unrestricted`), whose `n_open = 0` limit is the RHF.
- **MRSF-g-xTB** builds its states from the `M_s = 1` ROKS **triplet** of the
  input's own atoms, charge and electron count. Give either
  - the **singlet** (a closed-shell molecule as it is: the default
    multiplicity 1, `uhf=0`; since 0.4.1), or
  - the **triplet** (`--multiplicity 3`, `uhf=2`).

  Both run on the same triplet reference and give the same states, bit for
  bit; the report says which input it was given (`input_multiplicity`, and a
  `MODEL [mrsf]` line for a singlet). For a closed-shell molecule the MRSF
  singlet **S0 is its ground state** (not the RHF: S0 carries the
  spin-flip configurations), S1, S2, ... its excited singlets, and T0, T1,
  ... its triplets.
- MRSF produces **singlets and triplets only**. An odd electron count
  (a doublet or quartet) has no triplet reference and is refused by name, and
  a quintet reference (`n_O = 4`) is refused too: from a quartet, `M_s = +1/2`
  is one spin flip away from `M_s = +3/2` but not from `−3/2`, so the
  mixed-reference construction does not exist there. Other multiplicities
  would need a different method (a spin-complete or spin-adapted spin flip),
  not this one.
- Molecules and cells. RO-g-xTB runs on a Γ-centered k mesh and gives its
  energy, gradient, stress and Hessian per primitive cell. MRSF runs on a
  cell at Γ, so use a supercell for a denser sampling. Everything out of
  scope is refused by name (see [Scope](#scope)).

State labels are 0-based within their channel: `S0` is the lowest singlet,
`S1` the next; `T0` the lowest triplet-channel root, `T1` the next.

### Command line

The two commands are shorthand for the flags shown under `gxtb-rs --help-all`
(the flag-only syntax `gxtb-rs --roks --multiplicity 3 x.xyz` works too).

```sh
# RO-g-xTB: energy and analytic gradient of the ROKS reference
gxtb-rs roks ch2.xyz --multiplicity 3
# ... plus the analytic Hessian and the harmonic frequencies
gxtb-rs roks ch2.xyz --multiplicity 3 --roks-hessian
# ... geometry optimization on the ROKS surface
gxtb-rs roks ch2.xyz --multiplicity 3 --opt --opt-output ch2_roks.xyz
# ... in a field, or in a solvent
gxtb-rs roks ch2.xyz --multiplicity 3 --efield 0,0,0.002 --roks-hessian
gxtb-rs roks ch2.xyz --multiplicity 3 --alpb water --roks-hessian
# ... a cell (lattice from the extended XYZ) on a 2x1x1 mesh, with its stress
gxtb-rs roks radical_cell.xyz --multiplicity 2 --kpoints 2 1 1 --roks-stress

# MRSF-g-xTB: four singlet and four triplet roots from the ROKS triplet
gxtb-rs mrsf ethylene.xyz --multiplicity 3 --mrsf 4
# the same states from the closed-shell input (the singlet is the default)
gxtb-rs mrsf ethylene.xyz --mrsf 4
# ... plus the analytic gradient of S1 and the analytic Hessian of S0
gxtb-rs mrsf ethylene.xyz --multiplicity 3 --mrsf 4 --mrsf-state S1 --mrsf-hessian S0
# ... with the exchange-only kernel and the union-space CI coupling
gxtb-rs mrsf ethylene.xyz --multiplicity 3 --mrsf 4 --mrsf-kernel exchange --mrsf-coupling ci
```

| flag | meaning |
|---|---|
| `--roks` | the ROKS reference and its analytic gradient |
| `--roks-hessian` | also the analytic ROKS Hessian and projected frequencies (needs `--roks`); a molecule adds the dipole moment, the static polarizability, the atomic polar tensors and the IR intensities |
| `--roks-stress` | also the analytic stress of a cell (needs `--roks`) |
| `--opt --roks` | L-BFGS optimization of a molecule on the ROKS energy with the ROKS gradient |
| `--mrsf N` | MRSF-TDA, `N` roots per channel (singlet and triplet) |
| `--mrsf-state L` | the analytic gradient of state `L` (`S0`, `S1`, ..., `T0`, ...) |
| `--mrsf-hessian L` | the analytic Hessian of state `L` and its projected frequencies |
| `--mrsf-kernel K` | `covariant` (default) or `exchange` — see [Options](#options) |
| `--mrsf-coupling C` | `mrsf` (default, the published MRSF) or `ci` — see [Options](#options) |

#### Reading the output

A run of `gxtb-rs mrsf ch2.xyz --multiplicity 3 --mrsf 2 --mrsf-state S0
--mrsf-hessian S0` on triplet CH2 prints, after the ordinary UHF energy report:

```text
MRSF-TDA [experimental] (theory §31, kernel Covariant, coupling Published): ROKS triplet E_el = -4.2781283633 Eh; converged true
  state   omega (Eh)      omega (eV)   E_el (Eh)          <S^2>   f(S0->)    omega without antisym. exchange (Eh)
  T0       -0.00716400     -0.19494      -4.2852923628  2.0000          -    -0.00715897
  S0       +0.09703063     +2.64034      -4.1810977344  0.0000          -    +0.12313240
  S1       +0.12640542     +3.43967      -4.1517229479  0.0004   0.001462    +0.12652674
  T1       +0.23342598     +6.35184      -4.0447023810  2.0000          -    +0.30580636
  Goldstone identity (theory §31.6): max |A+ X_G - rhs| = 8.674e-17 on a 8.920e-2 right-hand side
MODEL [mrsf] the lowest triplet root is -7.164e-3 Eh relative to the ROKS triplet: ...
MRSF analytic gradient of S0 (theory §31.9): E = -39.0485285074 Eh (omega +0.09703063 Eh), Z-vector 8 iterations (residual 7.147e-16), gap to the nearest root 2.937e-2 Eh
     1     0.0040087151     0.0007636548     0.0665086287
     ...
MRSF analytic Hessian of S0 (theory §31.10) [experimental]: E = -39.0485285074 Eh (omega +0.09703063 Eh), gap to the nearest root of its channel 2.937e-2 Eh
  permutation asymmetry max |H_ab - H_ba| = 4.493e-12 Eh/bohr^2 (measured, never symmetrized); amplitude-response residual 2.572e-12
  internal routes: omega^[a] against the MRSF gradient 3.518e-13, the ROKS Hessian by its two routes 4.594e-12, the Jet frame against K_SF 4.710e-19
  harmonic frequencies / cm^-1 (projected modes of the symmetric part; imaginary as negative):
         1095.81      3117.41      3195.51
  Hessian (Eh/bohr^2; row = the Hellmann-Feynman index, as computed):
  ...
```

- **`omega`** is measured from the ROKS **triplet**, not from S0: a state's
  total energy is `E_ROKS + omega` (the `E_el` column is the electronic part,
  the gradient and Hessian lines print the total). A negative `omega` is a
  state below the triplet (the ground singlet of a diradical, for instance).
  Vertical gaps between states are differences of `omega`.
- **`T0`** is the reference triplet's `M_s = 0` component seen from the
  spin-flip space. It sits at or slightly below zero, never above: the
  reference is not UHF-stationary, so the component is not an exact
  eigenvector; its Rayleigh quotient is exactly zero and the lowest root can
  only be lower. The `MODEL [mrsf]` line reports the value.
- **`<S^2>`** is 0 for pure singlets and 2 for triplets. A singlet with a
  small nonzero value carries some closed→virtual (C→V) character, the one
  block of MRSF that is not spin-complete (a property of the method, not an
  error).
- **`f(S0->)`** is the oscillator strength from S0 (length form); `-` for S0
  itself and for triplets (spin-forbidden).
- **`omega without antisym. exchange`** repeats the root with the
  antisymmetric exchange sector dropped (the TD-g-xTB convention) — a
  diagnostic of how much that sector matters for each state.
- **The Goldstone line** is an identity of the implementation (~1e-16);
  anything larger is a defect worth reporting.
- **The Hessian block** prints the asymmetry and three internal consistency
  checks before the numbers; the frequencies come from its symmetric part.

### Python (native, atomic units)

```python
import numpy as np
from gxtb_rs import gxtb_native

numbers = np.array([6, 1, 1], dtype=np.int64)
positions = np.array([[0.0, 0.0, 0.0],               # BOHR
                      [0.0, 1.8808, 0.7801],
                      [0.0, -1.8808, 0.7801]])

# RO-g-xTB: the ROKS energy (Hartree) and gradient (Hartree/bohr)
ro = gxtb_native.roks(numbers, positions, uhf=2)
ro["energy"], ro["gradient"], ro["energy_electronic"], ro["uhf_energy_electronic"]
# ... and the analytic Hessian (Hartree/bohr^2, as computed, not symmetrized)
ro = gxtb_native.roks(numbers, positions, uhf=2, hessian=True)
ro["hessian"]["hessian"], ro["hessian"]["asymmetry"]
# the same response gives the electric properties and the IR spectrum
ro["dipole"], ro["polarizability"], ro["frequencies_cm"], ro["ir_intensities"]
# a cell (bohr rows) on a k mesh: energy, gradient and stress per primitive cell
cell = np.diag([8.0, 14.0, 14.0])
ro = gxtb_native.roks(numbers, positions, uhf=2, cell=cell, kpoints=[2, 1, 1], stress=True)
ro["energy"], ro["stress"], ro["translation_residual"]

# MRSF-g-xTB: 4 roots per channel. uhf=0 (the default) is the singlet
# input, uhf=2 the triplet; both run on the ROKS triplet, same states
ms = gxtb_native.mrsf(numbers, positions, n_states=4)
ms["input_multiplicity"], ms["reference_multiplicity"]   # 1, 3
for channel, root, omega, s2 in zip(ms["channel"], ms["root"], ms["omega"], ms["spin_squared"]):
    print(channel, root, omega, s2)          # "singlet" 0 ...
# the analytic gradient of S1 and the analytic Hessian of S0
ms = gxtb_native.mrsf(numbers, positions, n_states=4,
                      gradient_state="S1", hessian_state="S0")
ms["gradient"]["gradient"]                    # (N, 3) Hartree/bohr, total energy
ms["hessian"]["hessian"]                      # (3N, 3N) Hartree/bohr^2
```

`roks` keywords: `charge`, `uhf` (unpaired electrons, default 2), `params`,
`tolerance` (the orbital-gradient threshold, default 1e-9), `hessian`,
`stress`, `cell` / `pbc` / `kpoints`, `efield`, the `scf_*` / `mixer` /
`etemp` overrides, `solvent` / `solvent_params`, `cpcmx` / `cpcmx_mode`,
`nn_model` and `masses` (amu, for the modes).
`mrsf` keywords: `charge`, `uhf` (0: a singlet input, the default; 2: the
triplet), `params`, `n_states` (default 3), `kernel`,
`coupling`, `gradient_state`, `hessian_state`, `tolerance` (Davidson
residual), `cell` / `pbc`, `efield`, the `scf_*` / `mixer` overrides,
`solvent` / `solvent_params` and `cpcmx` / `cpcmx_mode`. Every returned key is listed in
[reference/python.md](reference.md#py-roks) and
[#mrsf](reference.md#py-mrsf).

### ASE (eV / Angstrom)

```python
from ase import Atoms
from ase.optimize import BFGS
from gxtb_rs.gxtb_ase import GxTB

atoms = Atoms("CH2", positions=[[0, 0, 0], [0, 0.9953, 0.4128], [0, -0.9953, 0.4128]])

# RO-g-xTB as the calculator: energy and forces come from the ROKS surface,
# so ASE's optimizers, MD and vibrations run on it
atoms.calc = GxTB(uhf=2, roks=True)
BFGS(atoms).run(fmax=0.01)

# The dict-returning getters (eV and angstrom; `ase_units` names each unit)
calc = GxTB(uhf=2)
calc.get_roks(atoms, hessian=True)
calc.get_mrsf(atoms, n_states=4, gradient_state="S1", hessian_state="S0")
```

`GxTB(roks=True)` produces `energy`, `free_energy` and `forces`, the dipole
moment and the polarizability of a molecule, and the stress of a cell on
`kpts`. A molecule accepts `efield`, `solvent`, `cpcmx` and `nn_model`.
`get_hessian()`, `get_frequencies()` and the IR part of
`get_vibrational_spectra()` follow the same surface, and the frequencies use
the masses set on the `Atoms` object. Charges are not produced, and
`excited_state` is refused. `get_mrsf` takes `uhf=0` (a singlet, closed
shell) or `uhf=2` (the triplet) and refuses any other `uhf`. It uses the
calculator's `efield`, `solvent` and `cpcmx`, runs a periodic `Atoms` at Γ,
and refuses an NN model, `etemp`, `unrestricted` and a k grid. There is no
ASE calculator mode that puts forces on an MRSF state in v0.4.0: use
`get_mrsf(..., gradient_state=...)` in your own loop.

### Rust

```rust
use gxtb_rs::integrals::{restricted_open_shell_gradient, RoksDriver};
use gxtb_rs::response::mrsf::gradient::{mrsf_gradient, MrsfGradientRequest};
use gxtb_rs::response::mrsf::hessian::{mrsf_hessian, restricted_open_shell_hessian};
use gxtb_rs::response::mrsf::tda::{mrsf_states, parse_mrsf_state, MrsfRequest};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
let molecule = Molecule::with_charge_and_multiplicity(atoms_in_bohr, 0, 3)?;
let options = GeneratedScfOptions::default();

// RO-g-xTB
let (reference, gradient) =
    restricted_open_shell_gradient(&calc, &molecule, &options, 1e-9, RoksDriver::Both)?;
let hessian = restricted_open_shell_hessian(&calc, &molecule, &options, 1e-9)?;

// MRSF-g-xTB
let report = mrsf_states(&calc, &molecule, &options, &MrsfRequest { n_states: 4, ..Default::default() })?;
let (channel, root) = parse_mrsf_state("S1")?;
let request = MrsfGradientRequest { channel, root, ..Default::default() };
let state_gradient = mrsf_gradient(&calc, &molecule, &options, &request)?;
let state_hessian = mrsf_hessian(&calc, &molecule, &options, &request)?;
```

`MrsfRequest` carries `kernel` (`SfKernelMode::Covariant` / `ExchangeOnly`),
`coupling` (`MrsfCoupling::Published` / `UnionCi`), `n_states`, `tolerance`
and `reference_tolerance`. `MrsfGradientRequest` wraps one in `base` plus the
state and the Z-vector tolerance. The results carry their own diagnostics
(`MrsfHessian::{asymmetry, omega_gradient_mismatch, reference_route_mismatch,
kernel_frame_mismatch, gap, amplitude_residual, warnings}`). The MECI search
and the branching-plane fit (`response::mrsf::meci::{penalty_meci,
branching_plane_fit}`) are test tooling in v0.4.0, used by the validation.

### Options

- **`--mrsf-kernel covariant`** (default) uses the non-collinear exchange with
  the transverse spin polarization: with it the spin-flip Goldstone identity
  holds exactly. **`exchange`** keeps the exchange part only; it is there for
  comparison, the identity then holds only up to the spin term.
- **`--mrsf-coupling mrsf`** (default) is the published MRSF coupling between
  the open→open configurations and the rest. **`ci`** is the coupling of the
  union-space configuration interaction, larger by `√2` on those rows (theory
  §31, the coupling decision). The published form is the default because it is the one
  the literature's numbers refer to.

### Scope

| | ROKS energy | ROKS gradient | ROKS stress | ROKS Hessian | MRSF states | MRSF gradient / Hessian |
|---|---|---|---|---|---|---|
| molecule | yes | yes | — | yes | yes | yes |
| Γ-point cell | yes | yes | yes | yes | yes | yes |
| k mesh | yes | yes | yes | yes, cell-periodic displacements | refused | refused |
| `--etemp` (kT > 0) | restricted Mermin | yes | yes | yes | refused | refused |
| applied electric field | yes | yes | — | yes | yes | yes |
| ALPB solvent | yes | yes | — | yes | yes | yes |
| CPCM-X `scf`, `electrostatic` | yes | yes | — | yes | yes | yes |
| CPCM-X `post-scf` | yes | yes | — | refused | yes | gradient only |
| NN model | yes | yes, molecules | refused | refused | refused in Python and ASE | refused in Python and ASE |
| divide and conquer, magnetic field | refused | refused | refused | refused | refused | refused |
| multiplicity | any open shell | any | any | any | singlet or triplet input | singlet or triplet input |
| near-degenerate target root (< 1e-6 Eh) | — | — | — | — | computed | Hessian refused (warned < 1e-3 Eh) |

The refusals have these reasons:

- **MRSF at kT > 0:** the spin-flip space needs integer closed, open and
  virtual orbitals.
- **NN Hessian and stress:** they need the second position derivative and the
  strain derivative of the network.
- **Magnetic field:** the London orbitals are complex, and both methods use
  real shared orbitals.

`--opt --roks` optimizes molecules, also under an NN model, whose shifts the
gradient follows. The non-TDA MRSF (MRSF-TD) is planned for a later version.

### What to trust

- **The implementation** is gated against itself and against brute force:
  - a determinant CI on a toy two-body operator (MRSF matrices, transition
    elements and the exact `Ŝ²` agree to 1e-15);
  - the Goldstone identity (~1e-16);
  - the analytic gradients against Richardson differences of the energies
    (ROKS ~1e-12, MRSF 7e-12 to 6e-11);
  - the Hessians against Richardson differences of the analytic gradients
    (~2e-9);
  - rotation / translation / relabelling covariance (≤ 1e-11);
  - the equalities that hold with no closed shell (`E_ROKS = E_UHF`,
    `omega(T0) = 0`, measured to 1e-16);
  - the S0/S1 conical intersection of ethylene, a genuine double cone with a
    two-dimensional branching space.

  The sixteen-molecule run is `tests/mrsf_validation.rs` (ignored by
  default: `cargo test --release --test mrsf_validation -- --ignored`).
- **The model** is g-xTB unchanged: its parameters were fitted for
  spin-unrestricted open shells, not for ROKS or MRSF. Two consequences to
  keep in mind:
  - Singlet–triplet gaps inherit g-xTB's spin-polarization term, which
    stabilizes the triplet strongly. Triplet CH2 above gives S0 at +2.64 eV,
    where experiment puts the ¹A₁ state about 0.4 eV above the ³B₁ ground
    state. Relative energies within a channel and the shapes of the surfaces
    are the more robust quantities.
  - `E_ROKS ≥ E_UHF` must hold. If a run reports `E_ROKS − E_UHF < 0`, the
    UHF it started from is not the lowest UHF solution (seen on TiO). Check
    that UHF with the stability analysis (`gxtb-rs --stab`; `--stab-follow` descends to the
    stable solution; `gxtb_native.stability`) before trusting either number.
- **Convergence.** ROKS starts from the UHF densities, moves with the
  Guest–Saunders Fock and finishes with a trust-region Newton method. At a
  finite temperature the Newton step solves for orbital rotations and
  occupation changes together, in the metric of the Fermi distribution. An
  unconverged UHF start is accepted and reported (`uhf_converged`). A
  smeared reference can have two minima a few 1e-8 Eh apart. A displacement
  or a field can then change between them, which shows as a small step in
  finite differences.
- **The new derivatives** are tested in `tests/restricted_open_scope.rs`
  against differences of the quantity below them. The largest errors were
  5e-11 Eh/bohr for the molecular gradients in a field, in ALPB, in CPCM-X
  and at kT = 0.02 Eh, 2e-9 Eh/bohr on a `[2, 1, 1]` mesh, 5e-10 Eh/bohr²
  for the integer Hessians and 2e-8 Eh/bohr² for the thermal one.
- **Resolved during validation (CHANGELOG):** a displaced SiH2 ROKS whose
  SOSCF found no energy-lowering step now falls back to Guest–Saunders; the
  ALPB gradient's apparent 1e-8 error was the finite-difference reference
  crossing a kink of the surface-area switch, not the gradient.
- **Size consistency is the model's:** a triplet and a closed shell 100 bohr
  apart are additive when the model is (O2 + N2: 1.9e-11 Eh), but g-xTB's
  basis-charge equilibration moves charge between separated fragments on
  some pairs (CH2 + H2: -8.707e-5 Eh at any separation, the same in the
  official g-xTB v2.0.1), and ROKS / MRSF inherit it.

## Magnetic response and spectra

The molecular finite-field SCF checks the energy change, the generalized
commutator, and the density obtained by canonically filling the current
unmixed Fock matrix. The last residual is measured in the orthonormal AO
metric and must pass in both spin channels of an unrestricted calculation.
An occupation cycle can have a vanishing commutator and a stationary energy
while the occupied space changes. At the cycle limit the warning reports all
three residuals. The returned energy, Fock and density remain from the same
evaluated iterate, and the reported Hermitian energy-weighted density is
the Hermitian part of $S^{-1} F P$. This reduces to the occupied orbital
energy-weighted sum at stationarity. The analytic gradient requires a
converged reference.
[Cancès and Le Bris](https://www.numdam.org/item/M2AN_2000__34_4_749_0/) ·
[Pulay](https://doi.org/10.1080/00268976900100941)

For the electric polarizability at fixed magnetic field, the same complex
Fock and London overlap define the occupied and virtual orbitals. At integer
occupation, the Hermitian density derivative has its two orbital-rotation
blocks related by conjugation. The response solves

\[
(\epsilon_a-\epsilon_i) U^{j}_{ai}
+ [C^\dagger K_B[P^j] C]_{ai}
= -[C^\dagger H'_j C]_{ai},
\qquad
\alpha_{ij}=-\operatorname{Re}\operatorname{tr}(H'_i P^j).
\]

The pair-local charge Hessian acts on the London-transformed populations and
the complex exchange derivative acts on the full density. Both metric channels
enter the populations and the applied electric field in the full-operator
phase supported by the finite-field SCF. At finite temperature the fixed
particle number in each spin channel determines the chemical-potential
response, and the static tensor is the curvature of the electronic free
energy with a minus sign.
[Coupled Hartree–Fock response](https://pubs.aip.org/aip/jcp/article-abstract/43/10/S34/83749/Electric-Dipole-Polarizability-of-Atoms-by-the) ·
[Mermin](https://doi.org/10.1103/PhysRev.137.A1441)

Molecular hyperfine calculations use the orbital contractions stored by SCF
for both the spin density at each nucleus and the dipolar integral tensor.
The q-vSZP contraction can depend on the atomic charge and coordination.
The Rust function `hyperfine_couplings_from_state` takes the complete SCF
state, including its basis, and the CLI, Python and ASE use this entry.
[Fermi](https://doi.org/10.1038/125016a0) ·
[g-xTB](https://doi.org/10.26434/chemrxiv-2025-bjxvt)

This chapter combines pure magnetic fourth response, vibrational/electronic
CD and NMR line broadening. Production responses are analytic within their
declared molecular Hamiltonians; absolute accuracy remains experimental.

| Quantity | Width or tensor unit | Entry points |
|---|---|---|
| [Hypermagnetizability](#hypermagnetizability) | Eh / Gaussian magnetic atomic unit^4 | `--hypermagnetizability`, native/ASE hypermagnetizability |
| Nuclear derivative of the magnetizability | Gaussian magnetic a.u. per bohr | `--magnetizability-gradient`, native `magnetizability_gradient`, ASE `get_magnetizability_gradient` |
| [Crystals in a uniform field](#crystals-in-a-uniform-field) | per primitive cell | the shared entry points with `--kpoints`, `cell=` and `kpoints=`, or ASE `kpts` |
| [VCD and continuous ECD](#circular-dichroism) | FWHM in cm^-1 for VCD, eV for ECD | `--vcd-spectrum`, `--ecd-spectrum`, native/ASE spectrum calls |
| [NMR spectra](#nmr-spectra) | Lorentzian FWHM in ppm | `--nmr-fwhm` (`--nmr-broadening` alias), native/ASE NMR spectrum calls |

Model scope, response convergence and warnings accompany the result.
Broadening existing sticks adds no SCF or response calculation. Full API
signatures are in [the reference](interfaces.md#api-reference-every-feature-on-all-three-surfaces); unresolved suite failures are in
[known issues](guide.md#known-numerical-test-failures).


<a id="hypermagnetizability"></a>

<a id="hyper-pure-magnetic-hypermagnetizability"></a>

### Hypermagnetizability

The orbital tensor implemented here is

\[
X_{abcd}=-\left.\frac{\partial^4 E}
 {\partial B_a\partial B_b\partial B_c\partial B_d}\right|_{B=0}.
\]

Its sign convention is fixed by

\[
E(B)=E(0)-\frac12\chi_{ab}B_aB_b
             -\frac1{24}X_{abcd}B_aB_bB_cB_d+O(B^6),
\qquad
M_a=\chi_{ab}B_b+\frac16X_{abcd}B_bB_cB_d+O(B^5).
\]

Repeated Cartesian indices are summed. All 81 entries are returned; complete
index symmetry leaves 15 independent components. The orientation average is
`isotropic_average = (1/5) sum_ab X_aabb`. This pure `B^4` observable differs
from the existing Cotton-Mouton tensor `eta(B,B,F,F)`, which has two magnetic
and two electric derivatives.

The terminology follows G. I. Pagola, M. C. Caputo, M. B. Ferraro and
P. Lazzeretti, *J. Chem. Phys.* **120**, 9556-9560 (2004),
[doi:10.1063/1.1695551](https://doi.org/10.1063/1.1695551)
([bibliographic record](https://pubmed.ncbi.nlm.nih.gov/15267967/)). This is a
reference for the observable, rather than an accuracy certificate for g-xTB.

<a id="hyper-hamiltonian-and-units"></a>

#### Hamiltonian and units

The calculation differentiates the same pair-midpoint London Hamiltonian
used by the existing magnetizability and complex finite-field SCF. It includes
phased overlap and exchange, the charge-dependent onsite exchange chain,
phased ACP projectors, and optionally the declared `Tmag` extension. The
default includes `Tmag`. Setting `tmag=False` in Python or ASE selects London
phase inheritance alone.

Tensor entries have units `Eh / B_au^4`. These are the project's **Gaussian
magnetic atomic units**, with `mu_B = 1/(2c)` and approximately **1715.3 T per
field unit**, as defined in `src/magnetic/field.rs`. They must not be converted
using the usual SI magnetic atomic-unit field value. `magnetizability`, also
returned as a cross check, has units `Eh / B_au^2`.

The response is orbital. The collinear spin-Zeeman term proportional to
`|B|` is excluded because a permanent moment of that form has no fourth
derivative at the origin. Absolute magnetic accuracy remains experimental
for this valence-only Hamiltonian.

<a id="hyper-analytic-calculation"></a>

#### Analytic calculation

For a direction `v`, write `B = t v`. The implementation stores the normalized
Taylor coefficients through order four, including the factorials in the
London exponential. In each spin channel the occupied space is

\[
 V(t)=C_o+i t C_v K_1+t^2 C_v K_2,\qquad
 P(t)=f V(t)[V(t)^\dagger S(t)V(t)]^{-1}V(t)^\dagger.
\]

Here `f=2` for a restricted state and `f=1` per unrestricted spin channel.
The normalized projector enforces the moving overlap metric through fourth
order without discarding its occupied-occupied contributions. The three
first-order imaginary CPSCF responses provide `K1` for every direction.
Stationarity makes first- and second-order orbital responses sufficient for
the fourth energy coefficient.

Time reversal makes the effective pair-local density even in `t`. Its first
variation starts at order two, so the fourth coefficient requires only the
zero-field pair-local Fock and density Hessian. The complex exchange energy,
including its affine shell-charge-dependent lambda, is convolved explicitly
to fourth order. ACP and `Tmag` are contracted in the same polynomial energy.

The coefficient `E4(K2)` is exactly quadratic in the second-order amplitude.
Its linear term is obtained with the algebraic polarization identity

\[
 g_j=\frac{E_4(s e_j)-E_4(-s e_j)}{2s}.
\]

This identity is exact for a quadratic polynomial for any nonzero `s`; it is
not a finite-field derivative or a limit with a small displacement. The real
CPSCF equation solves the stationary `K2`. In unrestricted calculations,
the alpha and beta second-order responses use the coupled charge/spin kernel.
The directional result is `X(v,v,v,v) = -24 E4`.

Fifteen directions reconstruct the symmetric Cartesian tensor. Three separate
directions compare fresh response calculations against that tensor and measure
`reconstruction_residual`, with a `1e-7` relative acceptance gate. Tensor index
symmetry is imposed by the polynomial representation; the independently
computed directional residual is the measured reconstruction check. There
are **21 coupled solves**: three first-order axes and eighteen second-order
directions. The current source-term assembly also evaluates quadratic
polynomials for each occupied-virtual amplitude; its cost grows with the size
of that response space.

<a id="hyper-entry-points"></a>

#### Entry points

```bash
gxtb-rs --params data/parameters --hypermagnetizability data/water.xyz
gxtb-rs --params data/parameters --uhf 1 --hypermagnetizability radical.xyz
```

```python
from gxtb_rs import gxtb_native

# positions are in Bohr; charge and uhf have the usual native meanings.
result = gxtb_native.hypermagnetizability(numbers, positions, uhf=0)
tensor = result["tensor"]  # nested shape (3, 3, 3, 3)

# atoms are ASE Atoms with positions in Angstrom.
result = atoms.calc.get_hypermagnetizability(atoms=atoms)
```

Rust exports `magnetic::hypermagnetizability`,
`magnetic::hypermagnetizability_with_config` and `magnetic::fourth_directional`.
The result includes the tensor, orientation average, maximum component,
second-order magnetizability, maximum response residual, directional
reconstruction residual, solve count, model, reference, convergence status,
route and warnings. Python and ASE preserve the native magnetic units.

The reference must be a converged, zero-magnetic-field SCF with integer
occupations. A periodic insulator uses the route of
[crystals in a uniform field](#crystals-in-a-uniform-field) and reports the
tensor per primitive cell. Finite-temperature occupation response
remains the existing metallic DFPT deferral. Nonvariational onsite settings and the
diagnostic `DIAG_UHF_OFX_TOTAL` exchange functional are rejected explicitly.
Finite-field SCF is used only in independent validation tests.

<a id="hyper-validation"></a>

#### Validation

`tests/hypermagnetizability.rs` checks a nonzero water tensor against separately
converged complex finite-field SCF energies, its quadratic coefficient against
the existing analytic magnetizability, rigid translation and rotation, the
unrestricted closed-shell limit, a genuine doublet reference, and explicit
refusals. The finite-field oracle uses three step sizes and Richardson
extrapolation, verifies the observed second-order truncation ratio, and keeps
a `1e-5` relative accuracy gate for the fourth derivative. Rigid-motion and
spin-limit gates use `1e-7` relative accuracy.

`python/tests/test_hypermagnetizability.py` checks raw-extension, native wrapper,
ASE and CLI parity, both magnetic model choices, doublet dispatch and refusal
propagation. These checks certify implementation consistency for this declared
Hamiltonian; they do not establish agreement with ab initio or experimental
magnetic properties.

The targeted checks passed: 15 optimized-release magnetic integration and
scaffolding tests, 20 response/API/optimizer contract audits, and six Python,
ASE and CLI tests. The Python magnetic tensors match the raw extension
exactly for both model choices on closed-shell and doublet fixtures. This
targeted result does not replace the full-suite issues recorded in
[known issues](guide.md#known-numerical-test-failures).

<a id="crystals-in-a-uniform-field"></a>

### Crystals in a uniform field

`--magnetizability`, `--magnetizability-gradient`, `--hypermagnetizability`,
`--nmr-shielding`, `--mcd` and `--td-ecd-giao`, their Python functions with `cell=` and `kpoints=`, and the ASE getters on a
periodic `Atoms` object accept an insulating crystal. The results are per
primitive cell on the SCF mesh. The commensurate magnetic SCF of
[response diagnostics](response-diagnostics.md) uses the same Hamiltonian at
a finite field.

#### Representation

With pair-midpoint London phases every one-electron operator is
$O_{\mu\nu}=e^{i\theta_{\mu\nu}}\tilde O_{\mu\nu}$, where
$\theta_{\mu\nu}=\mathbf B\cdot(\mathbf R_\mu\times\mathbf R_\nu)/2c$ and
$\tilde O$ repeats with the lattice at any field. The phases combine to

\[
(\tilde A\star\tilde C)_{\mu\nu}=\sum_\lambda \tilde A_{\mu\lambda}\tilde C_{\lambda\nu}
\exp\!\left[\frac{i}{2c}\mathbf B\cdot(\mathbf d_{\mu\lambda}\times\mathbf d_{\lambda\nu})\right],
\]

which contains bond vectors only. No position operator and no gauge origin
appear. The product is associative and its trace is the ordinary trace, so
each step of a molecular derivation keeps its form with matrix products
replaced by $\star$. The phase is expanded in powers of the field.

- **Susceptibility and fourth response.** The idempotency condition
  $P\star S\star P=fP$ fixes the occupied and empty blocks of each density
  order, and the coupled equations fix the mixed block. The first- and
  second-order densities determine the energy through order four.
- **Nuclear derivative of the susceptibility.** The energy is stationary under
  the idempotency condition with the multiplier
  $\Lambda=(S\star P\star F+F\star P\star S)/f-F$, so $\partial\chi/\partial\mathbf R$
  needs the densities through order two and no response to the nuclei. The bond
  vectors in every phase move with the atoms. An atom moves together with its
  lattice images, and the value is per primitive cell.
  The derivation uses the associativity of $\star$, so on a coarse mesh the
  result differs from a difference quotient of $\chi$ at the same mesh by the
  error of the torus described below. Both converge to the same value.
- **Shielding.** The first-order density of the uniform field is contracted
  with the operator of a nuclear moment repeated in every primitive cell. The
  average induced field is left out. Compare shifts between sites, since the
  model has no core shells.
- **Magnetic circular dichroism.** A vertical excitation has a lattice-periodic
  transition density $(1-D\star S)\star Z\star(S\star D)$, $D=P/f$. The
  excitation matrices, their norm and their field derivatives follow from it.
  The dipole operator enters through its commutators, which multiply a matrix
  by the bond vectors.
- **Electronic circular dichroism.** The magnetic vertex of an excitation $n$ is

  \[
  M_a(n)=-\omega_n Z_n\!\cdot\!\left(U_a+\frac{K_a}{2c}\right)
  +\frac{\omega_n}{2c}\sum_{bc}\epsilon_{abc}\sum_{m\ne n}x^b_{nm}d_c(m),
  \qquad
  x_{nm}=\frac{\omega_n D_n\!\cdot\![O,\mathcal R]D_m+\omega_m Z_n\!\cdot\![E,\mathcal R]Z_m}
  {\omega_n^2-\omega_m^2}.
  \]

  $U$ is the orbital rotation of the uniform field and $K$ a product of
  commutators of the position with the overlap and the density. $\mathcal R$
  is the mean position of the electron and the hole. It occurs only in the
  commutators with the excitation matrices $E$ and $O$, their derivatives with
  respect to the wave vector of the excitation. These weigh the matrix
  elements with bond vectors; the Coulomb sums of charges, dipoles and
  quadrupoles are differentiated without the reciprocal zero mode, the
  macroscopic field of a longitudinal wave. The rotatory strength
  $\mathbf d(n)\cdot\mathbf M(n)$ is an average over orientations. A
  degenerate level that a wave vector splits to first order also has the
  coefficient `rotatory_derivative` of $-\partial f/\partial\omega$ for the
  line shape $f$. Close lines can carry large opposite strengths, so compare
  broadened spectra.

On a finite mesh the bond vectors are the minimum images of the Born–von
Kármán torus. The associativity then holds up to matrix elements at the torus
boundary, an error that decreases exponentially with the mesh in an
insulator. Converge the results with the mesh. The converse and
projected-direct shieldings keep the intra-pair dipole of the orbitals in
their orbital magnetization and so belong to a different model; their values
differ from this route by a model difference that the mesh does not remove.

#### Validation

- For molecules, whose bond vectors are additive, the same code reproduces
  the molecular magnetizability and its nuclear derivative, the
  hypermagnetizability, the Faraday terms and the rotatory strengths.
- `tests/pbc_magnetizability_gradient.rs` compares the nuclear derivative with
  differences of the susceptibility as the mesh grows, and for a dilute radical.
- `tests/pbc_uniform_field.rs` compares a dense hydrogen crystal with
  self-consistent energies at three commensurate fluxes, and dilute crystals
  with the molecular susceptibility and shielding.
- `tests/pbc_mcd.rs` compares dilute crystals with the molecule, doubles the
  cell at fixed sampling, and finds the lines among the roots of the ordinary
  spectrum.
- `tests/pbc_giao_ecd.rs` compares dilute crystals with the molecule, moves
  an atom to another lattice image, doubles the cell, and refines the mesh.
  Unit tests compare the commutators with explicit position matrices.
- `tests/pbc_magnetic_momentum_mesh.rs` and
  `tests/pbc_magnetic_complete_model.rs` cover the finite-field SCF.

<a id="circular-dichroism"></a>

<a id="cd-circular-dichroism"></a>

### Circular dichroism

The molecular APIs provide electronic CD sticks, continuous ECD curves, and
analytic harmonic vibrational CD with a continuous VCD curve. The magnetic
coupling is orbital and uses a declared common origin. Absolute strengths are
experimental for the ground-state-parameterized, valence-only g-xTB model.

<a id="cd-vcd-response-and-conventions"></a>

#### VCD response and conventions

`magnetic::vibrational_circular_dichroism` combines an analytic Hessian, the
derivative of the production Mulliken/AES dipole (APT), and Stephens' atomic
axial tensor (AAT). The electronic AAT is the imaginary part of the overlap
between the nuclear and magnetic derivatives of the ground-state determinant:

```text
I[R,b] = sum_spin sum_ia f_i (U_R[ai] + <a|d chi_i/dR>) U_B[b,ai]
J[3A+a,b] = Z_val[A] epsilon[a,b,g] (R_A[g]-O[g]) / (4 c)
AAT = I + J
```

The nuclear wavefunction connection uses the ket-only overlap derivative,
including centre motion and q-vSZP charge/CN coefficient derivatives. Its
transpose is the bra derivative, and their sum is checked against the
production overlap derivative. Half the symmetric overlap derivative cannot
replace this connection. The magnetic amplitudes solve the self-consistent
antisymmetric exchange response to `H_B = L/(2c)`.

Restricted references use occupation two. Collinear unrestricted references
retain separate alpha/beta nuclear amplitudes and orbital magnetic responses,
then sum them. The effective nuclear charge is the sum of the model's neutral
valence shell populations, consistent with its valence-only electronic space.
No spin-Zeeman or relativistic spin contribution is included.

The reference centre of mass is the default common origin. An explicit origin
is in bohr and is held fixed in the response derivatives. Both nuclear and
electronic terms use that same origin. This is a common-origin model, with
finite-basis origin dependence; it does not claim London/GIAO invariance.

For a mass-weighted normal-mode eigenvector `l` and masses in amu:

```text
A_k = sum_R APT[R] l[R,k] / sqrt(mass[R])
I_k = sum_R AAT[R] l[R,k] / sqrt(mass[R])
R_k = dot(A_k,I_k) / 1822.888486209
<0|mu|1> = A_k / sqrt(2 omega_k * 1822.888486209)
Im <1|m|0> = I_k * sqrt(2 omega_k / 1822.888486209)
```

The physical rotatory strength includes `1/c` and is in `(e a0)^2`.
`rotatory_strength_cgs_1e44` is in `10^-44 esu^2 cm^2`. The two transition
moments reproduce the reported strength by their dot product. Rigid-body
modes are identified by the Eckart projection, not a frequency threshold.
Imaginary and rigid-body modes remain in the result but have no positive
fundamental transition and do not enter a broadened absorption curve.
Harmonic fundamentals assume a stationary geometry.

Production calculations are analytic. Restricted VCD reuses the Hessian's
authenticated nuclear-response cache and adds three magnetic solves. The
unrestricted Hessian currently does not export that cache, so VCD also obtains
the coupled nuclear columns. Response convergence, warnings, Hessian
antisymmetry, and the numbers of solved/reused columns are returned.
Periodic, finite-field, NN-shifted, smeared and nonvariational references are
refused rather than routed to a finite-difference fallback.

<a id="cd-continuous-spectra-and-widths"></a>

#### Continuous spectra and widths

`CdBroadening` uses **full width at half maximum (FWHM)**, with either a
unit-area Gaussian or Lorentzian profile. Signs are retained; there is no
clipping, fitted scale factor, or finite-grid renormalization.

```text
rho_R(x) = sum_n R_n g(x-x_n)
Delta_epsilon(x) = C x rho_R(x)
C = 32 pi^3 N_A 10^-40 / (3000 ln(10) h c) = approximately 0.04355
```

Here `R_n` is in `10^-40 esu^2 cm^2` and `Delta_epsilon` is in
`L mol^-1 cm^-1`. ECD uses eV; VCD uses cm^-1. Width and grid must use the same
linear energy unit. Changing that unit rescales the density and leaves
`Delta_epsilon` unchanged. Integrating `Delta_epsilon(x)/x` recovers the signed
rotatory-strength sum times `C` over the full line-profile domain. A finite
positive-frequency grid truncates tails, especially for a Lorentzian.
Companion ECD wavelengths are coordinates, not a density per nanometre.

The legacy `--td-spectrum` columns retain their documented unit-height
Gaussian convention. The new `--ecd-spectrum` output contains normalized
rotatory density and molar differential extinction in both gauges.

<a id="cd-usage"></a>

#### Usage

```bash
gxtb-rs molecule.xyz --vcd-spectrum vcd.csv --cd-fwhm 10 --cd-profile lorentzian
gxtb-rs molecule.xyz --td 20 --ecd-spectrum ecd.csv --cd-fwhm 0.4 --cd-profile gaussian
```

`--cd-range START,STOP` and `--cd-points N` control the inclusive grid.
The ranges are in cm^-1 for VCD and eV for ECD. `--vcd-origin X,Y,Z` supplies
the common origin in bohr.

```python
from gxtb_rs import gxtb_native

vcd = gxtb_native.vcd(numbers, positions_bohr, fwhm=10,
                      start=0, stop=4000, points=2001)
ecd_sticks = gxtb_native.td_ecd(numbers, positions_bohr, n_states=20)
ecd_curve = gxtb_native.ecd_spectrum(ecd_sticks, fwhm=0.4, gauge="length")
# Reuse the same sticks for the other gauge; no second electronic solve.
ecd_velocity = gxtb_native.ecd_spectrum(ecd_sticks, gauge="velocity")

vcd_ase = atoms.calc.get_vcd(atoms=atoms, fwhm=10)
ecd_ase = atoms.calc.get_ecd_spectrum(atoms=atoms, n_states=20, fwhm=0.4)
```

Rust callers use `vibrational_circular_dichroism`, `broaden_vcd`, and
`broaden_ecd` with `CdBroadening` and `EcdGauge`. Broadening already-computed
sticks performs no SCF or response calculation.

<a id="cd-sources-and-verification"></a>

#### Sources and verification

- P. J. Stephens, *Theory of vibrational circular dichroism*, J. Phys. Chem.
  **89**, 748-752 (1985), [doi:10.1021/j100251a006](https://doi.org/10.1021/j100251a006).
- T. D. Crawford and coauthors, *Simulation of Vibrational Circular Dichroism
  Spectra Using Second-Order Moller-Plesset Perturbation Theory and
  Configuration Interaction Doubles*, J. Chem. Theory Comput. **20**,
  7254-7263 (2024), [doi:10.1021/acs.jctc.4c00747](https://doi.org/10.1021/acs.jctc.4c00747).
  Its equations define APT/AAT transition moments and the molar CD convention.
- S. Coriani, A. J. Thorvaldsen, K. Kristensen and P. Jorgensen,
  *Variational response-function formulation of vibrational circular dichroism*,
  Phys. Chem. Chem. Phys. **13**, 4224-4229 (2011),
  [doi:10.1039/C0CP02230F](https://doi.org/10.1039/C0CP02230F).
- [Crawford Group PyCC](https://github.com/CrawfordGroup/pycc): the analytic
  determinant AAT and half-overlap conventions were cross-checked against
  the authors' reference code. No external implementation is required at runtime.

The verification suite includes displaced-SCF wavefunction-overlap tangents
as an independent nuclear-response oracle, a nonzero chiral HOOH fixture,
mirror sign reversal, proper rotation/translation covariance, achiral water,
the unrestricted closed-shell limit, a genuine doublet, transition-moment
units, profile area/FWHM, signed cancellation and energy-unit covariance.
Numerical displacements belong to validation only.

The targeted validation passed 16 library gates and six optimized nextest
integration tests. Python validation passed 17 tests covering the CD/NMR
surfaces, hypermagnetizability regressions, registry imports and typing files.
ECD CLI parity uses tighter SCF convergence to resolve the streamed and
materialized reference rounding before applying the unchanged numerical gate.
This is targeted validation; [known full-suite issues](guide.md#known-numerical-test-failures) remain
documented separately.

<a id="nmr-spectra"></a>

<a id="nmr-nmr-spectrum-width-and-sampling"></a>

### NMR spectra

NMR line width is the Lorentzian **full width at half maximum in ppm**.
`--nmr-fwhm PPM` is the explicit spelling; `--nmr-broadening PPM` remains
an alias with the same meaning. It is neither HWHM nor a Gaussian sigma.
If a measured width is in Hz, divide by the observation frequency in MHz
for that nucleus to obtain ppm; frequencies differ across nuclei.

The previous fixed 2001-point grid could undersample a narrow line when the
axis spanned several elements. The new automatic grid has at least 32
intervals per FWHM, with at least 2001 points. Requested grids that are too
coarse are refused. Coordinates and intensities are written with sufficient
precision to retain narrow widths. The maximum is 2,000,001 points; select
one element, narrow the axis or increase the width when more are needed.

```bash
gxtb-rs molecule.xyz --nmr-spectrum nmr.txt --nmr-fwhm 0.01 --nmr-element H
gxtb-rs molecule.xyz --nmr-spectrum nmr.txt --nmr-fwhm 0.02 --nmr-range 0,12 --nmr-reference H=31.7 --nmr-element H
```

`--nmr-range LOW,HIGH` sets the axis in ppm and `--nmr-points N` supplies an
explicit width-resolving count. Each nucleus contributes one unit-area
Lorentzian; no curve normalization is used to hide a coarse grid. The finite
range truncates tails. Without references, the axis is absolute shielding,
not chemical shift. References must cover every selected element.

```python
from gxtb_rs import gxtb_native

sticks = gxtb_native.nmr_shieldings(numbers, positions_bohr)
curve = gxtb_native.nmr_spectrum(sticks, fwhm_ppm=0.01, element=1,
                                 references={1: 31.7}, start=0, stop=12)
curve_ase = atoms.calc.get_nmr_spectrum(atoms=atoms, fwhm_ppm=0.01,
                                       element=1, references={1: 31.7})
```

Rust uses `magnetic::broaden_nmr` and `NmrSpectrumOptions`. Broadening
already-computed positions performs no electronic calculation. The returned
grid spacing and FWHM make the resolution auditable. The model remains a
density of computed nuclei: isotope abundance, J splitting, relaxation and
nuclear Overhauser effects are not included. These changes address line
sampling, not the existing shielding model's absolute-accuracy limitations.

Verification measures peak centres, peak height and actual FWHM for narrow
lines across widely separated elements, checks unit-area Lorentzian integrals
on finite grids, and refuses zero/nonfinite widths or under-resolved grids.
Rust, raw/native Python, ASE and CLI routes pass the targeted spectrum checks,
including both CLI width spellings. The CLI comparison uses the same geometry
and SCF controls as Python. The full suite's existing unresolved numerical
issues are listed in [known-issues.md](guide.md#known-numerical-test-failures).
