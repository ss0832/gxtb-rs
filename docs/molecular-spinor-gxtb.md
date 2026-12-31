<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Noncollinear spinor g-xTB

Generalized Kohn–Sham (GKS) in this interface denotes the covariant g-xTB
spinor functional. It uses complex two-component orbitals with the moving AO
metric `1_spin ⊗ S(R)`. The charge terms
use the real spin trace of the density. Each shell has a three-component
Mulliken magnetization, and the unified exchange couples the full spin
blocks. The reported total energy includes the nuclear and dispersion
contributions of the same calculation.

The zero-temperature spinor Aufbau occupation conserves the total number
of electrons. The molecular multiplicity prepares a collinear guess. An
optional rotation for each atom prepares a spin texture for the iteration.
The rotation changes the guess and leaves the Hamiltonian field-free with
respect to spin. The SCF can reach different stationary determinants from
different initial textures. The returned shell magnetizations specify the
branch reached by the solver.

The analytic gradient contracts explicit geometry derivatives at the
stationary density and the metric response `−Tr(W S_a)`, where `W = P F P`.
The Hessian starts with the frozen Cartesian Lagrangian curvature. The
explicit spinor Fock derivative and forced metric response drive a complex
occupied–virtual coupled-perturbed solve using the covariant kernel. The
derivatives of `P` and `W` complete the relaxed Hessian. The same exchange
stage supplies the forward map and its adjoints. Separating the two bilinear
overlap factors gives its geometry derivative by the product rule. The
dynamic onsite-exchange parameter follows the shell-charge response.

The response solves a real tangent problem over the real and imaginary
occupied–virtual amplitudes. The Hessian checks a positive occupied/virtual
gap, orbital stability and the true response residual. It removes zero
curvatures only when their span agrees with the occupied–virtual projections
of the global SU(2) spin generators. An unexplained degeneracy or a negative
orbital curvature raises an error. The result includes the number of
removed spin rotations, the smallest remaining orbital curvature, and
the antisymmetry measured before Cartesian symmetrization. A linear radical
can also have zero curvatures from a spatial degeneracy, such as the π hole
of OH. The Hessian continues when no perturbation couples to them. The
orbital response uses a dense stability matrix. Iterated basis charges and
orbital magnetic fields are outside the domain.

## Convergence and stability

The fixed-point iteration hands over to a second-order minimization near the
solution. At zero temperature the step is a trust-region Newton step in the
occupied–virtual rotations. At a finite temperature the unknown is one
Hermitian matrix `η`, with the density change `δP = R∘η` given by the Fermi
divided differences `R`. This form needs no division by a vanishing Fermi
slope. The conjugate gradients use the metric of `R`, and an energy increase
or a negative curvature shortens the step.

A converged state can be a saddle point. With `follow_spinor_instabilities`
(`--gks-follow-instabilities`, `follow_instabilities=True`) a Davidson
iteration finds the lowest eigenvalue of the second variation. A value below
`−10⁻⁴` starts a descent along its mode, at most six times. The report gives
the lowest eigenvalue of the final state in Hartree at zero temperature and
in units of the Fermi metric at a finite temperature, and the number of
descents. The option is off by default because it can change the state that
the initial texture selects. It finds the nearest lower state, and a stable
local minimum above the global one stays where it is.

Stretched triplet O₂ (4.2 bohr) moves from −150.04959778 to
−150.16269391 Eh in one descent. A periodic OH chain with spin–orbit
coupling at `kT = 0.02 Eh` on `[2, 1, 1]` converges in 42 cycles, where the
earlier iteration took 314 to 416.

## Fields, solvents and electric response

A static electric field, ALPB and CPCM-X enter through the charge density.
The `scf` and `electrostatic` modes of CPCM-X are variational, so the
gradient and the Hessian include them. The `post-scf` mode adds its
restoring energy at the converged density. Its gradient follows the relaxed
charges, and its Hessian is refused because it needs the second-order charge
response.

A molecular reference reports its dipole moment. The Hessian solve carries
the three field directions as further right-hand sides. It returns the static
polarizability, the atomic polar tensors `dμ/dR` and the harmonic IR
intensities of the same reference, also with spin–orbit coupling and at a
finite temperature.

## Electronic temperature and spin–orbit coupling

Each spinor has capacity one. At nonzero electronic temperature the chemical
potential is solved at the requested electron count and supplies Fermi
occupations `f_i` and hole occupations `h_i = 1 − f_i`. The report separates
internal energy `E`, the electronic contribution `kT Σ_i(f_i ln f_i + h_i ln h_i)`,
and their sum `A = E − TS_el`. The gradient and Hessian differentiate `A` at
fixed temperature and electron count.

The stationary response uses the Fermi divided difference `L_ij` with the
coincident-energy limit `−f_i h_i / kT`. The chemical-potential direction is
removed by enforcing `Σ_i δf_i = 0`. In the positive square-root factors of
`−L` the stability matrix is dimensionless. The reported response residual
is in Hartree to the one-half in that basis. At finite temperature
`W = C diag(f_i ε_i) C†`. The Hessian includes the response of both factors
of `f_i ε_i`, the moving AO metric, and the spinor SCC kernel.

Spin–orbit coupling adds the on-site angular operator `ζ L·S` at every SCF
iteration. The constants come from an explicitly supplied element and shell
table or the named unscreened-hydrogenic reference. The latter is an
unfitted model without screening. For the implemented on-site operator,
the constants and angular matrices are geometry independent in the fixed AO
angular convention. Its explicit Cartesian derivatives therefore vanish.
The SOC Fock still enters orbital, occupation and weighted-density response.
With a nonzero operator the solver uses the resulting physical curvatures
without projecting out a global spin rotation by assumption.

## Periodic cells

The full Γ-centered mesh is represented by a finite Born–von Kármán torus.
The primitive spin texture repeats on the torus. Each SCF cycle solves the
complex spinor Bloch Fock using the geometry-fixed Bloch overlap at each
`k`. All equally weighted sectors share one chemical potential. A
zero-temperature filling that cuts a degenerate band group requires a finite
temperature. The lattice and all nonperiodic axes are respected, including
the vacuum separation requirement for reduced periodicity.

The convergence checks use the unmixed spectral density error in addition
to the energy and Fock residual. The maximum spin-block density difference
must be no larger than the specified tolerance, capped at `10⁻⁸`. For a
magnetic periodic seed, the optional Pulay history extrapolates the full
complex Fock using the unmixed fixed-point residual. A Bloch solve of the
trial Fock preserves Hermiticity, translation and electron count throughout
the extrapolation.

The analytic stress `σ = (1/V) dA/dε` differentiates the energy at a fixed
set of lattice images. The orbitals respond only through the metric term
`−Tr(W S_ε)`. The dispersion energy ends at sharp radii, as in the reference
program, so a strain that moves an image across a radius changes the energy
by a small step. A finite difference over such a step differs from the
analytic value by about `10⁻⁹` to `10⁻⁸ Eh/bohr³`.

Energies and Cartesian derivatives are per primitive cell. The derivatives
hold the lattice fixed and repeat each requested atomic displacement in
every cell of the torus. The returned band energies and occupations are in
`k` order. Periodic full-spin analysis refers to the entire finite torus,
with no division by the replica count. Its output can depend on the mesh.

### Projected orbital magnetization

The orbital magnetization uses a converged, zero-temperature bulk spinor
reference with a global insulating gap and a constant occupied rank across
the full mesh. The Gaussian position and overlap use unfolded periodic
images. The actual complex SCF Fock determines the sampled energy operator,
with analytic momentum derivatives of its interpolation. The local kinetic
angular momentum and the Berry term from the Gaussian basis contribute to
the same Cartesian moment per primitive volume. The energy term is projected
to the represented spinor basis. [Modern orbital magnetization](https://doi.org/10.1103/PhysRevB.74.024408)

Use `--gks-orbital-magnetization` with the input cell, `--kpoints` and the
same `--gks-soc`, `--soc-zeta` or `--soc-model` controls as periodic GKS.
The corresponding APIs are `periodic_gks_orbital_magnetization` in Rust,
`gxtb_native.gks_orbital_magnetization` with bohr coordinates, and
`GxTB.get_gks_orbital_magnetization` with ASE coordinates. The cell volume
is in bohr³ and the three magnetization components are in atomic units of
magnetic moment per bohr³. The chemical potential is in Hartree and defaults
to the gap midpoint. `--gks-orbital-mu` and the equivalent API argument
select another value inside the gap. A finite mesh can produce a small
in-gap slope from its sampled Berry curvature. The reported value uses the
reported chemical potential and full electronic mesh.

For a periodic neutral OH doublet with a 1.85 bohr bond, cell
`9 × 9 × 10 bohr`, and an explicit on-site oxygen SOC coefficient of
`0.015 Eh`, the projected z component at `[2,1,1]` was
`−5.40214835986e−6` in atomic units with dispersion disabled. Independent
projector differences at momentum steps `0.008, 0.004, 0.002, 0.001 bohr⁻¹`
gave a maximum Richardson error of `5.52e−18` in the same units.
At two explicit in-gap chemical potentials per mesh, the largest
independent error was `1.21e−17` across the Γ and `[2,1,1]` grids. Spin
reversal reverses the moment. With SOC disabled, the maximum absolute
moment on these grids was `2.72e−30`. The in-gap z slopes were
`−3.227342955e−7` and `−1.580073157e−7` magnetization units per Hartree
and agreed with independent momentum differences on each finite mesh.

## Total-spin weights

The optional spin analysis resolves the converged determinant into total-spin
subspaces. Each fraction sums over all magnetic components of its multiplet.
This scalar is invariant under global rotation of the determinant and
characterizes the determinant before any variation with spin projection.

Let `A_k = C_occ† (σ_k ⊗ S) C_occ`, where `σ_k` is a Pauli matrix.
The spinor overlap determinant for a rotation of axis `n` and SU(2) angle
`t` is `det[cos(t) I − i sin(t) n·A]`. The character projector integrates
this determinant against `(2S+1) sin[(2S+1)t]/sin(t)` with normalized Haar
measure `(2/π) sin²(t) dt dΩ/(4π)`. The allowed `2S` values have the parity
of the electron count `N`.

The determinant has degree `N` in the four unit-quaternion coordinates.
Exactly `N+1` uniform azimuth points remove its nonzero angular harmonics.
The remaining polar polynomial has degree at most `N`, so the code uses
`floor(N/2)+1` Gauss–Legendre points. The direction average removes odd
powers of `sin(t)` and converts each even power to a polynomial in
`x = cos(t)`. Multiplying by the character leaves maximum degree `2N`,
so the `N+1` Gauss–Chebyshev points for `sqrt(1−x²)` integrate every spin
channel to this degree in exact arithmetic. One dense eigensolve per axis
gives the determinant product at every angle. The number of axes scales
as `O(N²)` and their dense eigensolves cost `O(N⁵)` overall.

The report includes the occupied metric residual, raw weight normalization,
largest discarded imaginary part, minimum raw weight, quadrature size and
independent spin-squared error. The independent determinant formula is
`⟨S²⟩ = 3N/4 + Σ_k[(Tr A_k)² − Tr(A_k²)]/4`. A negative weight beyond
`10⁻⁹` or a normalization or reality defect beyond `10⁻⁹` causes an
error. Within that tolerance, negative weights are clipped and fractions
are normalized. The reported spin-squared value must also agree with the
independent determinant formula to `10⁻⁹ max(1,N)`.

At finite temperature, the spin spectrum is that of the number-`N` sector
of the independent Fermi occupational ensemble at the converged Fock. It
reports the probability of that sector before conditioning. The trace of a
spin rotation is the coefficient of `z^N` in
`det[diag(h) + z diag(f) C†(U ⊗ S)C]`. The code extracts this coefficient
using `M+1` roots of unity for `M` spinors, divides by the independently
computed sector probability, and integrates against the same SU(2)
characters. An independent occupation convolution and spin contraction
check `⟨S²⟩`. These fractions describe the auxiliary quasifree ensemble
after number conditioning. The SCF free energy uses the original Fermi
occupation entropy. Each projection quadrature point requires the full
basis polynomial trace.

## Public entry points

- Rust exposes `spin::generalized_ks::molecular_gks` and
  `spin::generalized_ks::molecular_gks_hessian`, including `_with_soc`
  variants. `MolecularGksHessian::electric` holds the electric response.
  `periodic_gks_with_stress` adds the stress. `periodic_gks` takes the primitive `Molecule` with a lattice,
  an optional grid in `GeneratedScfOptions`, and `GksDerivativeOrder`.
  Call `result.spin_weights()` on the molecular reference or
  `result.supercell_spin_weights()` for the finite periodic system.
- CLI `--gks`, `--gks-gradient`, and `--gks-hessian` select the
  corresponding spinor report. Each `--gks-spin X,Y,Z,A` is a spin
  rotation in input atom order. Its angle `A` is in degrees. Add
  `--gks-spin-weights` to report total-spin fractions and quality checks.
  `--etemp K` is in kelvin. `--gks-soc` takes an explicit SOC source via
  `--soc-zeta` or `--soc-model`. Periodic cells accept `--kpoints NX NY NZ`.
  Use `--pbc` to supply or confirm the periodic axes of the XYZ lattice.
  `--gks-stress` adds the stress of a cell, `--gks-follow-instabilities` the
  stability analysis, and `--gks --opt` optimizes a molecule on this surface.
  `--mixer` selects the collinear SCF mixer used to prepare the spinor seed.
- Python `gxtb_native.gks(numbers, positions, order=2)` accepts positions
  in bohr. Orders 0, 1, and 2 return the total energy, gradient, and Hessian
  through that order. `spin_rotations` is a sequence of axis-angle rows.
  Pass `spin_weights=True` for the fraction and quality fields. Use `etemp`
  in kelvin and one of `soc_zeta` with `soc_provenance` or `soc_model`.
  Periodic input uses `cell` in bohr, `pbc`, and `kpoints`, and
  `stress=True` adds the stress. `efield`, `solvent` and `cpcmx` select the
  environment of a molecule, and `follow_instabilities=True` the stability
  analysis.
- ASE `GxTB().get_gks(atoms, order=2)` accepts positions through an ASE
  `Atoms` object and returns the report in eV and angstrom, with the unit of
  each converted field in `ase_units`. The same `spin_weights=True`,
  `stress=True` and `follow_instabilities=True` flags apply. Periodic axes and
  the lattice come from `Atoms`, the k mesh from `GxTB(kpts=...)`, and the
  field and solvents from the calculator.

```python
from ase import Atoms
from gxtb_rs.gxtb_ase import GxTB

atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.75]])
report = GxTB().get_gks(atoms, order=2, spin_weights=True)
print(report["energy"], report["hessian"], report["spin_weights"])
```

## Cartesian validation

The tests use independently reconverged spinor densities displaced along
every Cartesian coordinate. The four-point energy gradient and
Richardson Hessian use fine steps of 0.004, 0.002, 0.001 and 0.0005 bohr.
The following are the maximum component errors at the smallest step.

| Reference | Largest gradient error (Eh/bohr) | Largest Hessian error (Eh/bohr²) |
| --- | ---: | ---: |
| H₂ closed shell | 4.69 × 10⁻¹³ | 8.07 × 10⁻¹³ |
| H₂O⁺ collinear doublet | 5.16 × 10⁻¹¹ | 6.35 × 10⁻¹² |
| H₃ equilateral noncollinear determinant, side 4 bohr | 6.26 × 10⁻¹² | 5.68 × 10⁻¹⁰ |
| H₂, kT = 0.25 Eh | 4.95 × 10⁻¹³ | 6.33 × 10⁻¹³ |
| H₂⁺, kT = 0.25 Eh | 6.49 × 10⁻¹³ | 4.33 × 10⁻¹³ |
| HCl with explicit on-site SOC, zero temperature | 1.22 × 10⁻¹⁰ | 1.66 × 10⁻¹² |
| HCl with explicit on-site SOC, kT = 0.20 Eh | 7.36 × 10⁻¹¹ | 7.54 × 10⁻¹³ |
| H₂ chain at Γ, zero temperature | 9.39 × 10⁻¹³ | 8.29 × 10⁻¹³ |
| H₂ chain on `[2, 1, 1]`, zero temperature | 1.32 × 10⁻¹² | 9.54 × 10⁻¹³ |
| H₂ chain at Γ, kT = 0.20 Eh | 8.76 × 10⁻¹³ | 6.64 × 10⁻¹³ |
| H₂ chain on `[2, 1, 1]`, kT = 0.20 Eh | 1.40 × 10⁻¹² | 1.24 × 10⁻¹² |

The test verifies energy and gradient agreement with the collinear reference
for H₂ and H₂O⁺, translational sum rules and Cartesian Hessian symmetry.
For H₂ the free energy and Hessian at `kT = 10⁻⁴ Eh` agree with their
zero-temperature values within `10⁻¹¹ Eh` and `10⁻⁹ Eh/bohr²`.
H₃ starts from 120° site rotations. Its maximum local moment cross product
is 0.724 e², it has three spin rotation zero modes, and its smallest physical
orbital curvature is 0.0194 Eh. Both spin rotations and rigid spatial
rotations are tested. The OH doublet is a control with a separate orbital
degeneracy.

`tests/gks_scope.rs` checks the stress, the electric response, the solvents,
the convergence of difficult cases and the descent from an unstable state.
The largest errors were `8 × 10⁻¹¹ e bohr` for the dipole moment,
`4 × 10⁻⁹ bohr³` for the polarizability, `9 × 10⁻¹⁰ e` for the polar tensors
and `2 × 10⁻¹¹ Eh/bohr` for the gradient with post-SCF CPCM-X. The Hessian with
post-SCF CPCM-X equals the collinear one without spin–orbit coupling to
`5 × 10⁻¹² Eh/bohr²` (`tests/cpcmx_post_references.rs`).

The spin projection recovers the exact weights of a closed-shell singlet,
a one-electron doublet, two orthogonal antiparallel spins (half singlet and
half triplet), and three orthogonal 120° local spins (three quarters doublet
and one quarter quartet). The self-consistent H₃ determinant has doublet
weight 0.820230066836200 and quartet weight 0.179769933163800.
Its projected `⟨S²⟩ = 1.289309799491400` agrees with the determinant
contraction within `2.22 × 10⁻¹⁶`. The 32-point quadrature has raw
normalization error `4.44 × 10⁻¹⁶` and largest imaginary component
`1.36 × 10⁻¹⁷`. The spin weights are tested across Rust, the CLI, native
Python and ASE.

The H₂ thermal number-sector test also checks the singlet and triplet weights
against independent combinatorics of the two doubly degenerate bands. At
79000 K for an H–H vector `(0.25, −0.10, 1.45)` bohr, `P(N = 2)` is
0.550282339115198. The conditional singlet and triplet weights are
0.888235893371380 and 0.111764106628620. The spin-squared and normalization
residuals are `8.60 × 10⁻¹⁶` and `2.22 × 10⁻¹⁶`.

The `[1, 1, 1]` and `[3, 1, 1]` meshes of a hydrogen chain were compared to
the standard closed-shell calculation at zero temperature and `kT = 0.2`
Eh. The energies agree within `10⁻⁸` Eh per cell in all four cases.
The full mesh returns two electrons per cell, nonzero band dispersion and
equal energies in time-reversed sectors. At `kT = 0.2` Eh, its free energies
are −1.328404911884161 Eh at Γ and −1.283380029589850 Eh on `[3, 1, 1]`.
The fixed-lattice Hessian was checked over all 36 Cartesian components on
both Γ and `[2, 1, 1]`. The acoustic sum rule and the solver's response
residual were checked before the separate CLI, native Python and ASE
comparison of the free energy, gradient, Hessian and units.

A periodic H₃ triangle at a 4 bohr side length with initial spin angles
0°, 120° and 240° exercises the magnetic Bloch fixed point. Damping alone
left an unmixed density error above `10⁻⁶` after 600 iterations. The joint
spinor Pulay iteration converges at the default tolerance in 15 iterations
at Γ and 14 iterations on `[2, 1, 1]`. The converged local spin cross
products have magnitudes 0.548821 and 0.771174 electron². The analytic
forces sum to zero within `10⁻⁸` Eh/bohr on both meshes.
A uniform 40° spin rotation on `[2, 1, 1]` leaves the energy and force
components invariant within `7 × 10⁻¹⁶` Eh and `2 × 10⁻¹⁶` Eh/bohr. The
local magnetic moments rotate within `4 × 10⁻¹⁵` electron.

A three-dimensional periodic HCl cell at `kT = 0.20 Eh` with supplied
chlorine `ζ = 0.07 Eh` gives SOC expectation values of −0.07570519469 and
−0.07411867291 Eh per cell at Γ and `[2, 1, 1]`. The maximum splitting
within Kramers pairs is below `3 × 10⁻¹⁵` Eh. The four-point free-energy
derivative for the hydrogen `z` coordinate differs from the analytic
gradient by `1.66 × 10⁻¹⁰` and `5.01 × 10⁻¹¹` Eh/bohr. The six elements
of its analytic Γ Hessian column agree with the Richardson derivative of
reconverged analytic gradients to `5.20 × 10⁻¹²` Eh/bohr². The computed
SOC energy shifts depend on the supplied constants.

## References

- A. Seidl, A. Görling, P. Vogl, J. A. Majewski, and M. Levy,
  generalized Kohn–Sham variational schemes. [Phys. Rev. B **53**, 3764 (1996)](https://doi.org/10.1103/PhysRevB.53.3764)
- P. Pulay, moving-basis derivatives of the energy. [Mol. Phys. **17**, 197–204 (1969)](https://doi.org/10.1080/00268976900100941)
- P. Pulay, SCF convergence acceleration by iterative subspace extrapolation. [Chem. Phys. Lett. **73**, 393–398 (1980)](https://doi.org/10.1016/0009-2614(80)80396-4)
- J. Gerratt and I. M. Mills, coupled-perturbed orbital response and force
  constants. [J. Chem. Phys. **49**, 1719–1729 (1968)](https://pubs.aip.org/aip/jcp/article-abstract/49/4/1719/779891/Force-Constants-and-Dipole-Moment-Derivatives-of)
- Y. Cui, I. W. Bulik, C. A. Jiménez-Hoyos, T. M. Henderson, and G. E. Scuseria,
  orbital Hessian zero modes of broken continuous symmetries. [J. Chem. Phys. **139**, 154107 (2013)](https://doi.org/10.1063/1.4824905)
- C. A. Jiménez-Hoyos, T. M. Henderson, T. Tsuchimochi, and G. E. Scuseria,
  spin projection of general determinants. [J. Chem. Phys. **136**, 164109 (2012)](https://doi.org/10.1063/1.4705280)
- N. D. Mermin, finite-temperature variational density theory. [Phys. Rev. **137**, A1441 (1965)](https://doi.org/10.1103/PhysRev.137.A1441)
- S. de Gironcoli, lattice response with varying occupation numbers. [Phys. Rev. B **51**, 6773 (1995)](https://doi.org/10.1103/PhysRevB.51.6773)
- F. Bloch, translation eigenstates in a crystal lattice. [Z. Phys. **52**, 555–600 (1929)](https://doi.org/10.1007/BF01339455)
- J. K. Desmarais, A. Erba, and J.-P. Flament, analytic two-component forces including SOC in spin-current DFT. [arXiv:2306.04309 (2023)](https://arxiv.org/abs/2306.04309)
- I. Klich, determinant formula for traces in fermionic Fock space. [Quantum Noise in Mesoscopic Physics (2003)](https://arxiv.org/abs/cond-mat/0209642)
