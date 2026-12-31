# Effective cores and ionic attachment spectra

The scalar frozen-ion Hamiltonian accepts the H–Lr element list of the
standard molecular g-xTB parameter store. For each site, the sum of its
ECP core, explicitly frozen core and active valence counts must equal the
nuclear charge. The returned `core_electrons` counts all electrons of the
N−1 ionic reference in each spin channel. The returned
`frozen_core_orbitals` counts the explicitly restored closed-shell spatial
orbitals. ECP electrons have no AO coefficients. The Hamiltonian includes
the full nuclear or residual
point attraction, the short-range local and nonlocal ECP, and Coulomb and
same-spin exchange from every explicit occupied orbital. The electrostatic
tail for the ion of a neutral parent is −1/r. Point-probe tests also cover
charged cores from different rows. [Core partition and provenance](../data/ionic_core/README.md).

One-centre ECP matrix elements reduce to a gamma-function radial integral
and conserve l and m. At displaced centres the implementation integrates
the local and angular-projector parts separately. It obtains angular
moments analytically by differentiating the integral of exp(k·u) over the
unit sphere. Gauss–Legendre radial integration is repeated until all
matrix entries agree within 10⁻¹⁰ hartree. For one-centre Coulomb and
exchange, the code evaluates the Laplace expansion analytically, with
radial shell quartets shared across magnetic sublevels. The contraction
retains nonspherical spin densities. Molecular two-electron integrals
use the four-centre Hermite recurrence, including order 12 for ffff.
[McMurchie and Davidson](https://doi.org/10.1016/0021-9991(81)90053-X) and
[Slater](https://doi.org/10.1103/PhysRev.34.1293).

The public attachment calculation ran on all 103 elements with added s and
p functions and an integer-occupied parent and ion. The coverage test uses
neutral Ar and one active parent electron for the other elements. Across the
103 inputs the largest projected eigensolver residual was 2.7 × 10⁻¹³
hartree. Each molecular calculation separately checks SCF and SCC convergence
of its requested states.

The native spherical atomic RHF driver also refines the restored
semicore independently of the molecular diffuse basis. The values below
use 19, 23 and 27 radial primitives per angular momentum, with geometric
meshes from 160 to 0.025 bohr⁻². Each energy entry is the decrease in the
closed-core total RHF energy on refinement. Each orbital entry is the
largest change among the occupied radial eigenvalues. All entries are
in hartree.

| Element | Energy 19→23 | Energy 23→27 | Orbital 19→23 | Orbital 23→27 |
| --- | ---: | ---: | ---: | ---: |
| Fr | 2.214 × 10⁻⁶ | 4.421 × 10⁻⁸ | 2.434 × 10⁻⁷ | 4.569 × 10⁻⁹ |
| Ra | 2.622 × 10⁻⁶ | 7.663 × 10⁻⁸ | 1.039 × 10⁻⁷ | 1.663 × 10⁻⁸ |
| Ce | 2.032 × 10⁻⁴ | 4.098 × 10⁻⁵ | 3.284 × 10⁻⁵ | 4.934 × 10⁻⁶ |
| Yb | 7.019 × 10⁻² | 5.514 × 10⁻² | 4.471 × 10⁻³ | 3.603 × 10⁻³ |
| U | 1.569 × 10⁻³ | 1.350 × 10⁻³ | 1.449 × 10⁻⁴ | 1.107 × 10⁻⁴ |
| Lr | 2.391 × 10⁻¹ | 2.007 × 10⁻¹ | 2.605 × 10⁻² | 2.176 × 10⁻² |

Across these 18 calculations, convergence took six to nine SCF cycles.
The final absolute energy step was at most 7.35 × 10⁻¹³ hartree and
the largest full occupied–virtual gradient was 4.82 × 10⁻⁹ hartree.
At 27 primitives, Lr reached −905.3126299004105 hartree in nine cycles,
with an energy step of 5.13 × 10⁻¹⁵ and an orbital gradient of
5.05 × 10⁻¹¹ hartree. Its smallest overlap eigenvalue was 1.78 × 10⁻¹⁰.
The 23-primitive core matches the independently orthogonalized PySCF
reference within 4.45 × 10⁻¹⁰ hartree over all occupied eigenvalues and
within 1.83 × 10⁻¹¹ in the occupied radial cross-overlap metric. In
particular, numerical stationarity and radial basis convergence are
distinct for Yb and Lr at these dimensions. At 31 primitives, Fr and Ra
converged with maximum occupied shifts of 5.34 × 10⁻⁹ and 1.62 × 10⁻⁸
hartree compared with 27. Lr exhausted 150 cycles with a 2.61 × 10⁻⁹
hartree energy step and 1.59 × 10⁻⁸ hartree orbital gradient. The
31-primitive Lr run supplies no converged extrapolation. The production
frozen-core table uses 19 primitives.
[Native regeneration and thresholds](../data/ionic_core/README.md).

The integral references were generated with PySCF 2.15.1. They include all
s, p, d and f matrix entries for each of the 93 ECP-treated elements,
non-collinear 16-AO Sc and U matrices including the g projector on U, and
a dense nonspherical 16-AO Coulomb/exchange contraction, and all 2,401
magnetic components of a displaced four-centre ffff quartet. All 31 restored
semicore spaces are independently checked in the physical Gaussian overlap
metric. The reference scripts and committed numerical fixtures run offline
with the local potential table. [Matrix generator](../tools/reference_ionic_ecp.py).

The absorption comparison uses the ordinary g-xTB parent and ion Molden
exports and their respective total energies. PySCF supplies overlap,
dipole, kinetic, nuclear, ECP and electron-repulsion integrals. SciPy
diagonalizes the frozen ionic Fock operator and applies the parent
orthogonality constraint independently. The Rust regression compares both
energy conventions and dimensionless oscillator strengths for the first
eight states of Na, Fr and Ra⁺ with three, six and eight diffuse s/p layers.
Complete degenerate multiplets are compared through their Cartesian
line-strength tensor, which is invariant to rotations of the eigenvectors.
[Independent spectrum generator](../tools/reference_ionic_spectra.py).

The following are scalar one-channel results at eight diffuse layers.
The strongest low-lying p multiplet has three magnetic components. f is
the sum over this multiplet. Gaps are in hartree. The parent transition
uses the actual parent determinant and g-xTB ΔSCF threshold. The
attachment-level transition starts in the lowest bound state of the
same frozen attachment operator.

| System | Parent gap | Parent f | Attachment-level gap | Attachment-level f |
| --- | ---: | ---: | ---: | ---: |
| Na | 0.07791682 | 1.217930 | 0.07283152 | 0.994704 |
| Fr | 0.06474074 | 1.057530 | 0.04807510 | 1.249908 |
| Ra⁺ | 0.13266033 | 2.192443 | 0.09851846 | 1.439951 |

Scalar energies do not include the experimental spin-orbit splitting.
For Fr the observed 7p levels are 12237.409 and 13923.998 cm⁻¹. Their
degeneracy-weighted center is 13361.802 cm⁻¹. The parent and attachment
references predict different band positions. The integral comparison
quantifies numerical correctness within each model. The restricted
single-ion channel does not provide a complete many-electron oscillator
strength sum rule. [NIST Fr levels](https://physics.nist.gov/PhysRefData/Handbook/Tables/franciumtable5.htm).

Independent checks of the 26-electron semicore groups also cover Ce³⁺,
U⁵⁺ and Lr¹⁶⁺. With three diffuse s/p layers, the lowest nonzero parent
transitions in Ce³⁺ and U⁵⁺ terminate in fivefold orbital multiplets.
The respective energies and summed oscillator strengths are 0.307453602322
hartree and 0.125427100589, and 0.494856843077 hartree and 0.309514566882.
The Lr¹⁶⁺ case tests a highly charged ion and electric-dipole selection rules.
These ion charges select a one-active-electron channel. Neutral actinide
multiplets and spin-orbit splittings require separate validation.

For singlet NaH at 3.57 bohr, the ion contains one explicit alpha spectator,
and the added electron is beta. One added s/p layer of exponent 0.75 bohr⁻²
per site gives a lowest parent transition near 0.19300964 hartree with
f = 0.01501038. The corresponding transitions between attachment levels
start at 0.07309175 hartree with f = 0.22992814. Across all 12 final states,
the independent calculations agree within 1.1 × 10⁻¹² in hartree or
dimensionless strength. Both calculations used energy, density and
residual SCF thresholds of 10⁻¹², 10⁻¹⁰ and 10⁻¹⁰ respectively.

## Atomic spin-orbit lines

`ionic_spin_orbit_excitations` adds the tabulated semilocal spin-orbit
operator to the scalar frozen-ion Fock Hamiltonian for Fr, Ra⁺ and Lr¹⁶⁺.
Each system has one active electron outside a closed ionic core. For each
orbital angular momentum, the code diagonalizes the radial potential with
the two eigenvalues of `L·S`, `l/2` and `−(l+1)/2`. A spin-independent
electric dipole couples the resulting total angular momentum multiplets.
The line-strength tensor averages over the equal populations of the
initial magnetic sublevels and sums over the final sublevels. The tensor
is in `(e a₀)²`, the gap is in hartree, and oscillator strength is
dimensionless. The reference is the bound ground multiplet of the same
frozen attachment operator. [Spin-orbit ECP provenance](../data/ionic_core/README.md#two-component-atomic-potentials).

```sh
gxtb-rs excited Fr.xyz --uhf 1 --ionic-spin-orbit-excitations 8 --ionic-shells 8 --ionic-exponent 0.75 --ionic-ratio 2.5
```

The native Python function `ionic_spin_orbit_excitations` and
`GxTB.get_ionic_spin_orbit_excitations` in ASE return the full line-strength
tensor for each multiplet. The CLI prints the diagonal Cartesian line
strength, which is isotropic for this ensemble.

The independent two-component reference uses original ECP spin-orbit
files and Gaussian integrals from PySCF 2.15.1. One-dimensional radial
quadrature on a normalized p Gaussian verifies the sign and factor
converting PySCF's raw Pauli integral to the physical spin operator.
SciPy diagonalizes the full projected complex spinor matrix and
contracts the Cartesian dipoles over all magnetic sublevels. The Fr
and Ra⁺ fixture includes eight final multiplets at three, six and eight
diffuse s/p layers, with all nine Cartesian line-strength components.
The Lr¹⁶⁺ fixture includes eight final multiplets at three diffuse s/p
layers. Across the seven calculations the largest differences are
4.18 × 10⁻¹² hartree for the gaps, 4.29 × 10⁻¹² for dimensionless
oscillator strengths, and 3.00 × 10⁻¹⁰ `(e a₀)²` over every Cartesian
line-strength component. These tests also compare the initial and final
angular momenta and the full multiplet sizes.

| System | Layers | j=1/2 gap (Eh) | j=3/2 gap (Eh) | Splitting (cm⁻¹) | f, j=1/2 | f, j=3/2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fr | 3 | 0.04248502 | 0.04919576 | 1472.85 | 0.269452 | 0.611389 |
| Fr | 6 | 0.04401412 | 0.04929760 | 1159.59 | 0.388910 | 0.845929 |
| Fr | 8 | 0.04400116 | 0.04929487 | 1161.83 | 0.388866 | 0.845879 |
| Ra⁺ | 3 | 0.09341175 | 0.10864629 | 3343.59 | 0.477459 | 1.089623 |
| Ra⁺ | 6 | 0.08538009 | 0.10284016 | 3832.04 | 0.419707 | 0.993465 |
| Ra⁺ | 8 | 0.08537951 | 0.10282933 | 3829.79 | 0.419711 | 0.993309 |

The table lists the lowest optically bright p levels. The measured p
splittings are 1686.589 cm⁻¹ for Fr and 4857.66 cm⁻¹ for Ra⁺. At eight
diffuse layers the calculated splittings are lower by about 525 and 1028
cm⁻¹, respectively. These differences measure model errors for the
frozen-core approximation and orbital basis used here. Neutral Lr has
multiple active electrons and lies outside the atomic single-electron
model. [NIST Fr](https://physics.nist.gov/PhysRefData/Handbook/Tables/franciumtable5.htm),
[NIST Ra⁺](https://physics.nist.gov/PhysRefData/Handbook/Tables/radiumtable6.htm).

For Lr¹⁶⁺ at three diffuse layers the initial bound p₃/₂ multiplet has
energy −12.83829718 hartree and four magnetic sublevels. The lowest two
f multiplets have gaps of 0.54365431 and 0.99119645 hartree and zero
electric-dipole strength. The first allowed s₁/₂ gap is 5.30402676
hartree, with oscillator strength 0.98818454 after averaging the four
initial components and summing over both final components.


## Molecular two-component attachment levels

`ionic_two_component_excitations` extends the spin–orbit operator to
molecules that contain Fr, Ra or Lr. The parent must be a doublet whose
ion is a closed-shell singlet. The frozen ionic Fock operator is then the
same for both spins, and the single active electron carries the whole
spin–orbit interaction. In the Pauli-projected attachment space of the
scalar calculation the program diagonalizes

```text
H = F ⊗ 1 − (i/2) Σ_k B^k ⊗ σ_k
B^k_μν = Σ_l ∫ r² U_l(r) Σ_mm' A_μm(r) (Λ_k)_mm' A_νm'(r) dr
```

`U_l` is the tabulated semilocal spin–orbit radial term of each heavy atom,
`A_μm(r)` is the angular projection of AO μ on the normalized real harmonic
m about that nucleus, and `Λ_k` are the real antisymmetric rotation
generators (`ℓ_k = −iΛ_k`) in the same harmonics. The angular projections
use the analytic sphere moments of the scalar ECP projector, so displaced
AOs on other atoms are included. Only the radial integral uses
Gauss–Legendre quadrature, refined until every entry agrees within 10⁻¹⁰.
The Hamiltonian is time-reversal symmetric, so every level is reported as an
even (Kramers) multiplet with its energy, degeneracy, dominant scalar parent
root and the Cartesian line-strength tensor from the lowest bound level.
[Semilocal spin–orbit operator](https://doi.org/10.1021/j100322a011).

```rust
use gxtb_rs::virtual_orbitals::{IonicVirtualOptions, ionic_two_component_excitations};
let levels = ionic_two_component_excitations(&calc, &raf, &scf, &IonicVirtualOptions::default(), 8)?;
```

The command line is `gxtb-rs excited raf.xyz --uhf 1 --ionic-two-component-excitations 8`,
with the usual `--ionic-shells`, `--ionic-exponent`, `--ionic-ratio` and
`--ionic-max-l` controls. Python calls
`gxtb_native.ionic_two_component_excitations(numbers, positions, n_levels=8, uhf=1)`
or `GxTB(uhf=1).get_ionic_two_component_excitations(atoms, n_levels=8)`; the
ASE method reports energies in eV and line strengths in (e Å)².

Numerical checks (`tests/ionic_two_component.rs`, `src/virtual_orbitals/two_component_tests.rs`):

| Check | Result |
| --- | --- |
| Single Fr, Ra⁺ and Lr¹⁶⁺ atoms, three layers, against the separate radial (l, j) route | Levels within 3.1 × 10⁻¹⁴ Eh, oscillator strengths within 3.5 × 10⁻¹⁴, line-strength tensors within 1.2 × 10⁻¹² (e a₀)²; every degeneracy equals 2j+1 |
| Displaced Ra potential, s–f AOs on three centres, against brute-force product quadrature of ⟨P_l χ_μ, (r×∇)_k χ_ν⟩ | Largest entry error 1.2 × 10⁻¹⁵ (largest entry 0.36) |
| Rotation generators l = 1–4 | Harmonic Gram error below 10⁻¹³, [Λx, Λy] = −Λz and ΣΛ² = −l(l+1) |
| RaF rotated by 0.83 rad about (1, 2, 2)/3 | Levels within 1.5 × 10⁻⁹ Eh, line-strength tensors rotate as R S Rᵀ within 2.8 × 10⁻⁹ |
| Spin–orbit operator scaled to zero | Kramers-doubled scalar spectrum within 10⁻¹¹ Eh |

### Comparison with measured lines

`tests/ionic_experiment_comparison.rs` (ignored by default, run with
`--ignored --nocapture`) prints the calculated gaps beside measured lines.
Exponent 0.75 bohr⁻², ratio 2.5, s and p layers. All values in cm⁻¹.

| System | Quantity | 6 layers | 8 layers | Experiment |
| --- | --- | ---: | ---: | ---: |
| Na | 3s–3p centre (scalar) | 15983.2 | 15984.7 | 16967.6 |
| K | 4s–4p centre (scalar) | 11455.5 | 11455.3 | 13023.6 |
| Rb | 5s–5p centre (scalar) | 10835.3 | 10834.7 | 12737.3 |
| Cs | 6s–6p centre (scalar) | 9395.7 | 9394.8 | 11547.6 |
| Fr | 7p₁/₂, 7p₃/₂ | 9660.0, 10819.6 | 9657.1, 10819.0 | 12237.4, 13924.0 |
| Fr | fine-structure splitting | 1159.6 | 1161.8 | 1686.6 |
| Ra⁺ | 7p₁/₂, 7p₃/₂ | 18738.8, 22570.8 | 18738.6, 22568.4 | 21351.2, 26208.9 |
| Ra⁺ | fine-structure splitting | 3832.0 | 3829.8 | 4857.7 |

The alkali centres use the degeneracy-weighted resonance doublet of the
[NIST Atomic Spectra Database](https://physics.nist.gov/asd); Ra⁺ uses the
[NIST Ra II table](https://physics.nist.gov/PhysRefData/Handbook/Tables/radiumtable6.htm).
The gaps are converged in the diffuse basis and lie below experiment by 6 %
(Na) rising to 21 % (Fr) and 12 % (Ra⁺). The fine-structure splittings are
69 % (Fr) and 79 % (Ra⁺) of the measured values. A frozen one-electron
ionic core has no core polarization or valence–core correlation, which
raise both resonance energies and fine-structure splittings in heavy
alkali-like systems, so the deficits are model errors of this operator and
not quadrature or basis errors.

For RaF at 4.23 bohr the two lowest bright Kramers pairs of Π parentage are
compared with the band origins of
[Athanasakis-Kaklamanakis et al. (arXiv:2308.14862), Table I](https://arxiv.org/abs/2308.14862):

| Basis | A²Π₁/₂ | A²Π₃/₂ | Splitting |
| --- | ---: | ---: | ---: |
| 3 s/p layers | 12760.6 | 14223.2 | 1462.6 |
| 6 s/p layers | 12083.8 | 13569.7 | 1485.8 |
| 3 s/p/d layers | 11572.8 | 13061.2 | 1488.4 |
| Experiment (T₀) | 13284.4 | 15335.7 | 2051.3 |

The molecular splitting is 71–73 % of experiment, the same fraction as the
Ra⁺ atomic deficit. The A–X band position moves away from experiment as the
basis grows, as the Ra⁺ atomic lines do. With d layers the two dark Δ pairs
appear at 17374 and 18480 cm⁻¹, above the measured B²Δ₃/₂ (14333) and
B²Δ₅/₂ (15140) levels, so this model does not reproduce the observed ordering
of the A²Π₃/₂ and B²Δ states. Calculated values are vertical orbital gaps;
the measured values are band origins.
