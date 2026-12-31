# Polarizability, Raman activities and excitations with diffuse functions

The valence basis of g-xTB has too few functions to follow an electric field.
Its polarizabilities are about half of the coupled-cluster values. `--diffuse`
adds atom-centred diffuse Gaussians to the *response* only. The ground state,
its energy, the geometry, the frequencies and the IR intensities stay those of
g-xTB. No two-electron integral is computed.

The option is experimental and covers isolated closed-shell molecules of H, C,
N and O in the gas phase at integer occupation. Every other request (a cell, an
open shell, `--efield`, `--etemp`, solvation, iterated basis charges, or
another element) is refused by name.

`--nn model.gxnn` (`nn_model=`) puts the ground state of NN-xTB with the weights
of that file under the polarizability and the excitations. No weights were
trained for this response, and the parameters below were fitted on g-xTB
densities, so these results are likely wrong; every run warns so. The Raman
derivative does not take network weights.

## Use

```bash
gxtb-rs molecule.xyz --polarizability --diffuse
gxtb-rs molecule.xyz --raman --diffuse --raman-spectrum raman.dat
gxtb-rs molecule.xyz --raman --diffuse --diffuse-memory-limit 4096
```

```python
from gxtb_rs import polarizability, vibrational_spectra

alpha = polarizability(numbers, positions_bohr, diffuse=True)["tensor"]      # bohr^3
raman = vibrational_spectra(numbers, positions_bohr, raman=True, diffuse=True)
raman["raman_activities"]                                                    # A^4/amu

from gxtb_rs import GxTB                                                     # ASE

calculator = GxTB()
calculator.get_polarizability(atoms, diffuse=True)                           # A^3
calculator.get_vibrational_spectra(atoms, raman=True, diffuse=True)
```

In Rust, `response::diffuse::diffuse_polarizability` and `diffuse_raman` take a
`DiffuseOptions` with the parameters, the solver settings and
`memory_limit_bytes`. `VibrationalOptions::diffuse` selects the same response for
the Raman part of a vibrational analysis. The excitations are described
[below](#excitation-energies).

`--diffuse-memory-limit MIB`, `memory_limit_mib=` and `memory_limit_bytes` bound
the matrices of the calculation. Without a limit the calculation compares its
estimate with the memory that the system reports as available. There is no fixed
limit on the number of atoms or functions.

## Model

Let `p` be the parent functions, `d` the added ones, `c = S_pp⁻¹ S_pd` and
`d⊥ = d − p c`. For each field direction the first-order orbitals have a part
`Ψ = C_v X` in the parent virtual space and a part `Y` in `d⊥`. The
polarizability is `α = dᵀ G⁻¹ d` with `d = 4 (C_vᵀ r C_o, r_{p⊥}ᵀ C_o)` and the
blocks of `G`:

| Block | Expression |
| --- | --- |
| parent, parent | `4 (ε_a − ε_i)` + the g-xTB response kernel + `c_p` × moment Coulomb energy |
| added, added | `4 (√λ T⊥ √λ − ε_i S⊥)` + moment Coulomb energy |
| parent, added | `4 κ C_vᵀ T_{p⊥}` + moment Coulomb energy |

`T` is the kinetic energy. The moment Coulomb energy acts between the induced
charges and dipoles of the atoms. A parent pair is shared equally by its two
atoms, and a parent-added pair belongs to the atom of the parent function. Each
moment is a Gaussian of width `a` (added) or `a_r a` (parent), so the interaction
is `erf(r/w)/r` with `w² = w_A² + w_B²` and its derivatives, finite at every
distance.

`λ > 0` keeps the one-electron part of the added block positive. If the whole
operator is not positive for a molecule, the calculation stops and says so.

Conjugate gradients solve the three field equations with matrices of size
`O(N²)`. The nuclear derivative needs six more equations of the g-xTB ground
state, whatever the number of atoms. Combinations of added functions whose norm
outside the other functions is below 10⁻⁷ of the largest are dropped, and the
result reports their number.

### Parameters

| Element | l | exponent (bohr⁻²) | λ | κ | a (bohr) |
| --- | --- | --- | --- | --- | --- |
| H | s | 0.100660 | 0.210904 | 0.384306 | 1.712374 |
| | p | 0.106247 | 0.194380 | | |
| C | s | 0.0880195 | 0.690127 | 0.165700 | 3.392060 |
| | p | 0.0227335 | 0.747747 | | |
| | d | 0.3048319 | 0.166274 | | |
| N | s | 0.0940288 | 0.858865 | −0.012044 | 3.783421 |
| | p | 0.0912684 | 0.395579 | | |
| | d | 0.3985356 | 0.329018 | | |
| O | s | 0.0976553 | 0.824280 | 0.060908 | 2.997333 |
| | p | 0.0909237 | 0.429185 | | |
| | d | 0.6152379 | 0.236998 | | |

`a_r` = 0.610714 and `c_p` = 0.302438 for every element. `DiffuseParameters`
takes other values or other elements.

## Accuracy

The parameters were fitted to the polarizabilities and their nuclear derivatives
of H₂, N₂, CO, H₂O, NH₃, CH₄, HCN, C₂H₂, CO₂, H₂CO and C₂H₄. The reference is
frozen-core CCSD(T)/aug-cc-pVDZ plus the MP2 difference between aug-cc-pVTZ and
aug-cc-pVDZ (relaxed finite field, PySCF 2.15). For H₂, N₂, CO, H₂O and NH₃ it
agrees with CCSD(T)/aug-cc-pVTZ within 0.6 %. CH₃OH, C₂H₆ and H₂O₂ were not used.

| Mean difference from the reference | g-xTB | `--diffuse` |
| --- | --- | --- |
| α, 11 fitted molecules | 57 % | 3 % |
| dα/dR, 11 fitted molecules | 48 % | 18 % |
| Raman activity, 32 modes with S > 0.05 (Å⁴/amu) | 22 | 9 |
| α, 3 molecules outside the fit | 57 % | 2 % |

The fitted rows show how well the model can describe the data, not how well it
predicts. Refitting with one of five groups of molecules left out gave mean
differences of 7 % for α and 27 % for dα/dR of the molecules left out. H₂ is
the hardest case: without it in the fit its Raman activity is 427 instead of
147 Å⁴/amu. Use the activities to compare modes and molecules, not as
quantitative intensities.

No ion was used in the fit. The mean polarizability is 4 % below
CCSD(T)/aug-cc-pVDZ for NH₄⁺ and H₃O⁺, and 13 to 21 % below for CN⁻, NO₂⁻ and
HCOO⁻. For anions that hold their highest electrons weakly (OH⁻, NH₂⁻, CH₃⁻) the
response operator is not positive, and the calculation stops with an error.

## Excitation energies

The static operator of the response is `G = 4 (A + B)`, so the same model gives
excitation energies. The excited electron can go into the virtual orbitals of
g-xTB and into the added functions.

```bash
gxtb-rs molecule.xyz --td 10 --diffuse
gxtb-rs molecule.xyz --td 10 --diffuse --td-full --td-triplet
gxtb-rs molecule.xyz --td 10 --diffuse --time-odd-exchange --td-spectrum uv.dat
```

```python
from gxtb_rs import excitations

result = excitations(numbers, positions_bohr, n_states=10, diffuse=True)
result["energies"], result["oscillator_strengths"]                           # Eh, 1
result["added_fraction"]                # part of each state in the added functions

calculator.get_excitations(atoms, n_states=10, diffuse=True)                 # eV
```

In Rust, `response::diffuse::diffuse_excitations` takes the `DiffuseOptions` and
the `TdOptions` of the standard excitations.

**These energies and strengths are likely wrong, and every run warns so.** They
have not been compared with reference data. The parameters were
fitted to static polarizabilities and their nuclear derivatives, which fix the
sum over all states and not the position of one of them.

| Matrix | Expression |
| --- | --- |
| `A + B` | `h + K` |
| `A − B` | `h + 2 K_a` |
| `A` (TDA) | `h + ½ K + K_a` |

`h` is the one-electron part of the table above divided by four: orbital energy
differences, the scaled kinetic energy of the added electron, and the coupling
of the two spaces. For singlets `K` is the g-xTB kernel with the moment Coulomb
energy. For triplets it is the spin and exchange kernel of g-xTB, and no moment
is induced. `K_a` is the exchange of the antisymmetric transition density
between the parent functions, zero unless `--time-odd-exchange`
(`time_odd_exchange=True`) is given. The added functions carry no exchange.

Energies, transition dipoles and length-gauge oscillator strengths of singlets
and triplets are available in TDA and RPA. `--td-hessian`, `--td-ecd`,
`--opt-excited` and `--fc-spectrum` do not take `--diffuse` with `--td`.

The solver iterates on a few vectors, and a second search looks for low states
of a symmetry that no low orbital pair has.

### Gradient of an excited state

`--td-state K` (`gradient_state=K`) adds the analytic nuclear derivative of the
energy of state `K` and the gradient of the excited-state surface. In Rust it is
`response::diffuse::diffuse_excited_gradient`.

```bash
gxtb-rs molecule.xyz --td 4 --diffuse --td-state 1
```

```python
excitations(numbers, positions_bohr, n_states=4, diffuse=True,
            gradient_state=1)["excited_gradient"]["total_gradient"]          # Eh/bohr
```

A normalized state is stationary in its amplitudes, so the derivative needs the
explicit change of the matrices with the structure and one response equation of
the ground state for each state, whatever the number of atoms. `K_a` is
differentiated as well when it is switched on, with the exchange kernel that
follows the charges of the ground state. States closer than 10⁻⁵ Eh to the
selected one are refused, because the energies of degenerate states have no
derivative. `--excitation-shifts` and `--nn` are refused with it. The gradient is
that of the energies above, which are likely wrong.

### Shifts per shell

A correction, for example from a neural network, can enter through five lists of
numbers in hartree. They change the excitations and leave the ground state as it
is. A list that is left out counts as zero.

| List | One number per | Term added |
| --- | --- | --- |
| `particle` | parent shell | `tr(P_p W)` with `W_mn = ½ (w_m + w_n) S_mn` |
| `added` | added shell | `tr(P_a W)` with `W = S⊥^½ diag(w) S⊥^½` |
| `hole` | parent shell | `−tr(P_h W)` with `W_mn = ½ (w_m + w_n) S_mn` |
| `singlet`, `triplet` | parent shell | `Σ_l η_l q_l q_l'` in the integral of two transition densities, `q` their Mulliken populations |

`P_p`, `P_a` and `P_h` are the density matrices of the excited electron in the
two spaces and of the hole. The added functions are almost linearly dependent.
Their populations are therefore taken from the symmetrically orthogonalized
functions, where each lies between 0 and 1, so that no TDA energy moves by more
than the largest shift.

```bash
gxtb-rs molecule.xyz --td 4 --diffuse --excitation-shifts shifts.toml \
    --shift-derivatives-save derivatives.toml
```

```toml
# shifts.toml for water: the shells are O s, O p, H s, H s
particle = [0.0, 0.01, 0.0, 0.0]
singlet = [0.0, 0.05, 0.0, 0.0]
```

`excitations(..., diffuse=True, excitation_shifts={"particle": [...]})` takes the
same lists. Every result holds `shift_derivatives`, the derivative of each energy
with respect to every number, and `parent_shells` and `added_shells` with the
atom (from 0) and the angular momentum of each shell in the order of the lists.

## Checks

- Without added functions and with `c_p = 0` the tensors are those of the
  standard g-xTB response.
- The polarizability of 15 molecules and ions matches an independent dense
  implementation in Python within 10⁻⁵ bohr³.
- The analytic derivative matches five-point differences of the polarizability
  within 4·10⁻⁷ bohr² for nine molecules and ions (largest elements 5 to 16 bohr²).
- Sum rules for translations and rotations, additivity for distant molecules,
  and independence of the origin and of the atom order hold.
- The excitations without added functions and with `c_p = 0` are those of the
  standard g-xTB response, for TDA and RPA, singlets and triplets.
- The sum over all RPA singlets of water and formamide gives the polarizability
  within 4·10⁻¹⁰ bohr³.
- The derivatives with respect to the shifts match five-point differences within
  4·10⁻⁷.
- The gradients of the excitation energies match five-point differences for every
  coordinate of a bent water and a formamide without symmetry, for TDA and RPA,
  singlets and triplets, with and without `K_a`, for the lowest five and four
  states as far as no other state lies within 4·10⁻³ Eh, within 2·10⁻⁷ Eh/bohr. Without added functions and with `c_p = 0` they
  are those of the standard g-xTB excitations.
