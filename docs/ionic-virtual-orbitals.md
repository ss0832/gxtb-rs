# Ionic-core virtual orbitals

`ionic_virtual_orbitals` computes an electron attachment spectrum at a fixed molecular geometry. It solves g-xTB for the parent and for the ion with one fewer electron and retains their total energies. A frozen ionic Fock operator then acts on the combined ionic q-vSZP and diffuse Gaussian space. The [self-consistent extended-basis TDA and RPA](extended-excitations.md) use a separate energy functional and response. The [atomic spin-orbit calculation](ionic-effective-cores.md#atomic-spin-orbit-lines) extends the one-electron attachment operator for the supported atoms and ions.

## Operator and energy reference

For attachment with spin σ, the program diagonalizes the frozen operator

```text
Fσ = T + Σ_A [−(Z_A − N_ECP,A) / r_A + U_ECP,A] + J[Dα + Dβ] − K[Dσ]
I  = E_gxtb(N−1) − E_gxtb(N)
E_attachment_relative_to_parent = I + εσ
```

The density matrices come from the ion at the parent geometry. Initial and ionic multiplicities fix the removed electron's spin by their highest-weight spin projections. A closed-shell singlet parent and a doublet ion select β attachment. A triplet parent and a doublet ion select α. The result specifies a collinear spin determinant. Spin-pure excited multiplets can require additional configuration coupling.

For the standard parameters, H and He already have all their electrons in the explicit reference. Li through Ne have one missing 1s² pair per atom. For these atoms the program variationally solves a helium-like two-electron atomic RHF problem at the bare nuclear charge. The normalized primitive exponents are `Z² × 2.5^k` with integer `k = −4 … 6`. The occupied spatial orbital is contracted and frozen on its nucleus. In the molecule, the atomic cores are orthonormalized together, and each occupied ionic valence spin space is projected off the core and reorthonormalized. This approximation neglects core relaxation induced by the molecular environment. Na–Lr use the scalar semilocal q-vSZP ECP at each nucleus. Ce–Lu and Ac–Lr additionally retain 26 explicitly frozen semicore electrons per atom, and Fr–Ra retain eight. These orbitals are determined from spherical atomic RHF with the same ECP. The current parameter store’s valence count is checked for each site before either molecular solve. The element mapping, units, source hash, data license and regeneration procedure accompany the data. [Effective core provenance](../data/ionic_core/README.md)

The occupied subspace is taken from each converged ionic spin density. Its rank and occupations are checked against the actual SCF overlap. Gaussian normalization then uses the physical AO overlap without its SCF diagonal regularizer. Given occupied coefficients `O` with `Oᵀ S O = 1`, the Pauli projector is `Q = 1 − O Oᵀ S`. The eigenvectors of `Qᵀ S Q` define the retained metric directions. The program solves the symmetric Fock problem in this orthonormal space and reports its eigenvector residual, the maximum residual overlap with the same-spin core, and the maximum defect of `Cᵀ S C = 1`. Direct Coulomb uses both spin densities. Exchange uses the attachment spin only. For a neutral parent the far-field electrostatic attraction of the remaining ion is −1/r. For a charged parent its coefficient is −(parent charge + 1).

The threshold `I` is a vertical model ionization energy. Every eigenvalue and its corresponding `I + εσ` is reported. Low roots can describe reattachment to the parent or mixtures with valence states. Negative ε indicates a bound level of this operator. Positive roots discretize the continuum in a square-integrable basis. An absorption intensity, a resonance lifetime, or a photoelectron cross section requires additional operators and boundary conditions.

## Inputs and outputs

```python
from gxtb_rs import ionic_virtual_orbitals

levels = ionic_virtual_orbitals(
    [1, 1], [[0, 0, -0.7], [0, 0, 0.7]],
    shells=4, largest_exponent=0.25, ratio=3.0, max_l=1,
)
print(levels["ionization_hartree"], levels["orbital_energies_hartree"])
```

Rust exposes `virtual_orbitals::ionic_virtual_orbitals`. The compiled Python function and `GxTB.get_ionic_virtual_orbitals(atoms)` return the shell definitions, basis coefficients (AO by orbital), spin, threshold, eigenvalues and both SCF residuals. Python coordinates are in bohr. ASE accepts the structure in its usual angstrom units. Both return energies in hartree. CLI `gxtb-rs H2.xyz --ionic-virtuals --ionic-shells 4 --ionic-max-l 1` prints all levels. Use `--bohr` for an XYZ file in bohr.

Each atom receives uncontracted spherical shells from s up to the selected `max_l` (0–2). The kth exponent in inverse square bohr is `largest_exponent / ratio^k`, starting at k = 0. These are numerical basis controls. Vary the exponent range, shell count and metric threshold to assess convergence. The first rows in the coefficient matrix are the original ionic AOs, followed by the restored atomic core shells and then the added shells. Each shell records its zero-based AO offset, bohr centre, exponents and contraction coefficients on individually normalized primitives. The real-harmonic ordering follows the crate's spherical AO transform. `shells=0` gives the ionic operator's result without diffuse basis functions. The two g-xTB total energies are independent of the diffuse basis.

The dense solver supports a field-free isolated molecule of any size that fits the memory (`--ionic-memory-limit MIB`, `memory_limit_mib=` and `memory_limit_bytes` set a limit, and the default is the memory that the system reports as available), with integer occupation and a converged global SCF. It supports valence removal while keeping each frozen core doubly occupied. The possible default ion multiplicity is the lower one accessible by single-electron removal, except that a singlet parent necessarily gives a doublet ion. An explicit `ion_multiplicity` selects another allowed branch.

## Scientific references

- Ionic-core orbital approach. J. Šmydke variationally optimized diffuse functions against ionic HF virtual energies for lithium and calculated correlated Rydberg states. Here the exponent sequence is user-controlled. Using g-xTB for the vertical threshold and ionic valence density, together with reconstructed frozen 1s² cores, is a project-specific approximation. [Šmydke, Phys. Chem. Chem. Phys. (2023)](https://doi.org/10.1039/D2CP04633D)
- Atomic closed-shell variation and the molecular Fock equations. The atomic core generation solves the one-orbital specialization of the finite-basis RHF equations. Atomic He and Li⁺ energies are independent references for this step. [Roothaan (1951)](https://doi.org/10.1103/RevModPhys.23.69), [Harrison, Hartree equations for two-electron atoms](https://www2.chemistry.msu.edu/faculty/harrison/web_docs_He/Hartree_Fock.pdf)
- Gaussian four-centre integrals. The molecular direct and exchange contractions use Hermite pair expansions and Boys-function Coulomb auxiliaries. [McMurchie and Davidson (1978)](https://doi.org/10.1016/0021-9991(78)90092-X)
- Nonorthogonal AO spaces. Spectral metric orthogonalization supplies the basis for the occupied-space normalization and the projected eigenproblem. [Löwdin (1950)](https://doi.org/10.1063/1.1747632)

For atomic Li at four added s/p layers (largest exponent 0.25, ratio 3), the frozen-core calculation gives a lowest ε of −0.195937247456 hartree and a maximum same-spin core overlap of 1.02 × 10⁻¹⁵. The g-xTB vertical ionization threshold is 0.198828771934 hartree. The NIST handbook gives 43,487.150 cm⁻¹, or 0.198142035 hartree. Their difference is 0.000686737 hartree. This measured discrepancy belongs to the g-xTB threshold. [NIST lithium energy levels](https://physics.nist.gov/PhysRefData/Handbook/Tables/lithiumtable5.htm)

The Li 2s–2p orbital separation, using largest exponent 0.75 and ratio 2.5, was 18,144.78, 15,396.87, 14,853.41 and 14,853.40 cm⁻¹ for 3, 4, 6 and 8 added s/p layers. At eight layers the absolute prediction with the g-xTB threshold, `I + ε(2p)`, was 15,413.95 cm⁻¹. The NIST fine-structure lines are 14,903.622 and 14,903.957 cm⁻¹. The separate energy references are significant for interpreting the discrepancy. [NIST lithium energy levels](https://physics.nist.gov/PhysRefData/Handbook/Tables/lithiumtable5.htm)

For LiH at 3 bohr the singlet parent to doublet ion threshold was 0.279852469706 hartree. One additional s shell per atom with exponent 0.25 gave a lowest β attachment energy of −0.155150768537 hartree. The maximum same-spin core overlap was 2.09 × 10⁻¹⁶. Reversing the atom order and rotating and translating the molecule preserved every root within 2 × 10⁻⁸ hartree.

For water with oxygen at the origin and hydrogens at (±1.43, 1.1, 0) bohr, one additional s shell per atom gave a threshold of 0.476836073351 hartree and a lowest β attachment energy of −0.338556409615 hartree. The nine-electron doublet ion included the frozen oxygen 1s² pair. Its four occupied β functions left six attachment states in ten AOs. The projected eigenvector residual was 6.67 × 10⁻¹⁶ hartree. Across all six roots and six relative energies, the standalone CLI and installed-wheel calculation agreed within 4.45 × 10⁻¹⁶ hartree.

Element-resolved core mapping, polarization checks and Na, Fr, Ra⁺ and NaH spectra are documented with their independent reference calculations. [Effective cores and ionic attachment spectra](ionic-effective-cores.md).

## Numerical checks

The Rust unit tests compare the complete same-centre s/p direct and exchange matrices with angular Gaussian moments, measure the screened electrostatic tail 100 bohr from a one-electron helium ion, and compare atomic hydrogen with its 1s and 2s/2p energies. Mixed derivatives of an independently integrated, displaced four-centre s quartet check every p–p orientation. The tests exercise nested diffuse spaces, atomic HF core energies and molecular spin branches. The Python acceptance tests assemble the H₂ s-Gaussian Coulomb and exchange integrals independently from analytic error-function formulas. They also integrate every radial overlap, kinetic and nuclear-attraction component for an s/p/d hydrogen basis. The resulting spectra and eigenvector residuals are checked through the native and ASE interfaces, with CLI comparisons of the H₂ spectrum.

At 1.4 bohr H–H separation, with one added s function of exponent 0.25 per atom, the maximum absolute root errors against the independent integral implementation were 3.58 × 10⁻¹⁴ hartree for singlet H₂ and 2.36 × 10⁻¹⁴ hartree for triplet H₂. The corresponding signed vertical g-xTB thresholds were +0.576397632292 and −0.103418939288 hartree. The negative threshold places the triplet reference above the selected ion at this geometry. Hydrogen with nine radial layers, largest exponent 4 and ratio 3 gave 1s = −0.49995811, 2s = −0.12489644 and each of the three 2p energies = −0.12496116 hartree. The maximum orthonormality error was 6.06 × 10⁻¹³. These comparisons measure the numerical implementation and basis error for the specified inputs.


## Optical excitations

For vertical absorption from the actual g-xTB parent determinant, run
`gxtb-rs excited molecule.xyz --ionic-parent-excitations 6` or call
`ionic_parent_excitations(numbers, positions, n_states=6)`. ASE provides
`get_ionic_parent_excitations`. The final states share the relaxed ionic
spectator determinant. The attachment spin orbital varies in the subspace
orthogonal to the parent determinant. The excitation energy is the vertical
g-xTB ionization energy plus the constrained orbital energy. A negative gap
signals an unstable reference for the chosen channel. The transition dipole
contains the spectator contributions and uses both the parent and ionic AO
bases at their respective electronic states.
[Orthogonality-constrained excited states](https://doi.org/10.1016/S0009-2614(00)00714-4)
and [Burton's nonorthogonal Slater–Condon rules](https://doi.org/10.1063/5.0045442).

The Rust function `ionic_parent_excitation_states` also retains the final
determinants. Use `cross_final_state_overlaps` to follow a state across
reconverged geometries or basis sizes in the same spin channel. Absolute
overlaps are invariant to the arbitrary determinant phase. The planar
ethylene benchmark uses this overlap criterion to define the relevant
branch. [Ethylene and the force expression](extended-excitations.md#planar-ethylene-and-the-ionic-core-force-expression).

For absorption *within* the frozen one-electron spectrum, use
`--ionic-attachment-excitations N`, `ionic_attachment_excitations` or
`get_ionic_attachment_excitations`. The initial electronic ensemble equally
populates the lowest bound attachment manifold. Each final strength is
`(2/3) Σᵢ ΔEᵢₐ |μᵢₐ|² / gᵢ`, where the sum runs over the initial
degeneracy. Both methods include a whole final multiplet when the requested
root count cuts through its unresolved degeneracy. Positive orbital energies
correspond to basis-discretized continuum levels. Their individual line
strengths depend on the diffuse basis.

Both APIs return energies in hartree, electronic length-gauge transition
dipoles in e bohr, and dimensionless oscillator strengths. The parent dipoles
have shape `(final, xyz)` and ensemble dipoles have shape
`(initial, final, xyz)`. Hydrogen provides an absolute check on the energy
gap and the total oscillator strength of the 1s–2p multiplet.
[NBS atomic transition probabilities, hydrogen table](https://nvlpubs.nist.gov/nistpubs/Legacy/NSRDS/nbsnsrds4.pdf).

The [self-consistent augmented-space TDA and RPA](extended-excitations.md)
relax the parent and construct the coupled response in the added space.
The [atomic spin-orbit calculation](ionic-effective-cores.md#atomic-spin-orbit-lines)
resolves the frozen one-electron attachment multiplets of Fr, Ra⁺ and Lr¹⁶⁺.

## Nuclear derivatives

Use `--ionic-attachment-gradient K` or `--ionic-attachment-hessian K`
for the scalar attachment orbital. Use `--ionic-parent-gradient K`
or `--ionic-parent-hessian K` for the parent-orthogonal root. CLI roots
start at one. The Rust and Python functions `ionic_energy_gradient` and
`ionic_energy_hessian` report separate neutral, ionic, attachment,
absolute final and excitation derivatives. ASE provides
`get_ionic_energy_gradient` and `get_ionic_energy_hessian`. The
derivatives use atom-major Cartesian order, in hartree/bohr and
hartree/bohr². The nuclear derivative is defined for an isolated root
and a full-rank projected overlap at the reference geometry.
[Derivative expressions, units and validation](extended-excitations.md#cartesian-hessians-of-the-frozen-ion-surfaces).

### Discarded overlap directions

When the projected overlap has eigenvalues below `metric_cutoff`, the
attachment space keeps a fixed rank and `ionic_energy_gradient`
differentiates that fixed-rank surface. With `M = Qᵀ S Q`, `Q = 1 − O Oᵀ S`
and eigenvectors `v`, retained and discarded eigenvectors give S-orthogonal
functions, so the retained space is the S-orthogonal complement of the
occupied orbitals and of the discarded functions `Q v_d`. These enter the
constrained Lagrangian as extra covectors `S Q v_d`. Contracted with a
retained root, only the retained components of `dv_d`,
`Σ_k v_k (v_kᵀ dM v_d)/(λ_d − λ_k)`, survive; discarded partners are
S-orthogonal to the root and the exact null space of `M` is annihilated by
`Q`. The denominators are bounded by the cutoff gap. The report gives
`discarded_metric_directions` and `metric_cutoff_margin`, the smallest
ratio between a retained (discarded) eigenvalue and the cutoff (and its
inverse). A margin near one means a small displacement can change the
retained rank and the surface. For LiH with five s/p layers, ratio 1.4,
cutoff 10⁻⁵ and eight discarded directions (margin 1.94), the gradients of
the two lowest isolated roots match fourth-order central differences of
reconverged levels within 6.4 × 10⁻¹¹ Eh/bohr, and every displaced
calculation keeps eight discarded directions. The attachment Hessian with
discarded directions needs the second-order transport of the cutoff
subspace and remains a typed unimplemented case.
