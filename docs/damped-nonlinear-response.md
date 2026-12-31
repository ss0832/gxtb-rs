# Damped molecular electric response

The dynamic first and second hyperpolarizabilities return Cartesian dipole
derivatives in atomic units. The units are e³a₀³/Eₕ² for β and e⁴a₀⁴/Eₕ³
for γ. The output index comes first.
For an applied field proportional to `exp(-i ωt)`, the complex derivative
is `tensor + i tensor_imaginary`. A positive imaginary linear
polarizability at a positive transition frequency denotes absorption.
The sign of an individual nonlinear component depends on the transition
moments, geometry and frequency combination.

## Time-dependent exchange model

B. J. Orr and J. F. Ward, *Molecular Physics* **20**, 513–526 (1971), derived the perturbative frequency combinations of the electric polarization through third order. P. Norman, D. M. Bishop, H. J. A. Jensen and J. Oddershede, *Journal of Chemical Physics* **123**, 194103 (2005), derived complex second-order response with relaxation. These provide the nonlinear frequency convention and a comparison for resonant broadening. This implementation solves its g-xTB density hierarchy using adiabatically switched fields. An independent incoming field has argument `ω + iη`. Products therefore carry the sum of the incoming widths, including `2η` for SHG and `3η` for THG. Such a prescription does not fit measured population or coherence lifetimes. [Orr and Ward](https://doi.org/10.1080/00268977100100481) · [Norman et al.](https://doi.org/10.1063/1.2107627).

The molecular electric polarizability and hyperpolarizabilities use the same
symmetric-density extension of the ground-state energy, `E(P) = E_g(Sym P)`,
where `Sym P = (P + Pᵀ)/2` in the real atomic-orbital basis. The transpose-odd
part of the density evolves through the commutator with the reference Fock
matrix. Its induced exchange Fock matrix is zero in this model. Damping
changes the frequency arguments of the resolvents and preserves the exchange
model. The `include_antisym_exchange` option belongs to the separate TD
excitation calculation.

A complex-Hermitian exchange energy used in a magnetic or driven-density
calculation can agree with this energy on every real symmetric density and
still have a different derivative along imaginary, antisymmetric densities.
For a finite-field comparison of dynamic α, β or γ, select the `real_symmetric`
kernel in the self-consistent Floquet calculation, use the same reference state and frequencies,
and convert Fourier coefficients to field derivatives with the matching
factorial and field-amplitude convention. A closed-system periodic calculation
provides a lossless benchmark away from resonances. A broadened response also
requires the same causal switching convention.

## Width convention

Supply a positive finite width η in Hartree per incident field. The incident
amplitude at time t is proportional to `exp(-i ωt + ηt)` for t ≤ 0. The
continuation is therefore z = ω + iη for each incident field. A propagator
driven by m fields sees their signed frequency sum plus i mη. This specifies
the line shape, including for difference frequencies and internal resonances.
The result does not model independent microscopic dephasing times for
individual excited states. Omitting the width gives a lossless response
below the first excitation. A nonstatic lossless calculation uses a
collisionless fixed-occupation limit even when a signed sum vanishes.
An entirely static request takes the isothermal derivative. The same
order dependence follows from the switched-field density equation in Section II.B of
[Mandal et al., Phys. Rev. B 110, 195131 (2024)](https://doi.org/10.1103/PhysRevB.110.195131), [preprint, section II](https://arxiv.org/html/2310.19092v3#S2.SS2).

## Equations and diagnostics

The response differentiates the time-dependent mean-field equation
`i dP/dt = [F[P] + E·V, P]` in the converged molecular orbital basis.
For each nonempty set of field labels S the energy-functional derivatives
`K δP`, `G(δP,δP)` and `H(δP,δP,δP)` generate the mixed Fock derivatives.
Each unordered partition contributes once, including when two labels have
the same axis and frequency. The density commutator contains every ordered
bipartition. For an integer reference the equal-occupation blocks follow
from the scaled projector identity, with f = 2 for a restricted reference
and f = 1 in each unrestricted spin channel. A fractional reference uses
the occupations of the converged SCF. For any pair with equal occupations,
the occupation difference cancels the induced Fock term. Its ordered density
element is the corresponding commutator source divided by
z − ε_i + ε_j at positive width. The lossless limit uses the fixed
eigenvalues of the density operator. For an occupation f at the reference,
the Schur complement of P − fI vanishes in the f eigenspace because the
commutator conserves the nullity of P − fI. Expanding this identity fixes
the equal-occupation block through third order from lower-order density
coefficients. Only first-order elements are divided by occupation gaps
because they are proportional to those gaps. The same identity gives the
population response at zero signed frequency sums in rectification and
Kerr processes. The observable contracts the completed mixed density with
the negative field Hamiltonian derivative. [Kubo](https://doi.org/10.1143/JPSJ.12.570).

For a pair with unequal occupations, let Δ = ε_a − ε_i and d = f_i − f_a.
The transpose-even and transpose-odd halves of its mixed density are u and v.
With the known source B, the paired equations are

```text
z u - Δ v         = B_even
z v - (Δ + dK) u  = B_odd
(Δ² + Δ dK - z²) u = -Δ B_odd - z B_even
```

The integer solver builds the coupled pair matrix and reuses its
partial-pivoted LU factorization at each distinct complex sum frequency. Its
memory scales quadratically with the number of pairs per factorization.
The fractional solver uses matrix-free restarted GMRES and measures the
relative residual in both coupled equations before elimination. It applies
the analytic density kernel to both spin channels in the same solve. The
solver converts the requested tolerance to its preconditioned coordinates
using a bound on the reconstruction residual. At zero width the eliminated
equation is divided by max(Δ, |z|) instead of its free diagonal. A bare
transition pole therefore leaves the coupled solve well defined whenever
the response operator itself is invertible.
The complex norm also enters
the reported Cartesian permutation diagnostics. Intrinsic permutations
exchange input axis-frequency pairs. Exchanging a damped output and an input
need not preserve the tensor.

The molecular implementation supports restricted and unrestricted collinear
states within the molecular response scope. The test suite compares the two
occupation regimes to independent time-ordered state sums. The fractional
gas-phase tests also compare the full β and γ tensors of water and amidogen
to a dense, ordered Liouville solve with finite-density derivatives of the
ordinary SCF Fock. The fixed ensemble evolves by the causal commutator.
For undamped SHG and THG at 0.006 Eh and 20,000 K, four density steps
give maximum Richardson discrepancies of 1.41e-10 and 1.17e-7 a.u. for
water, and 8.04e-9 and 1.99e-6 a.u. for amidogen, across all 27 and 81
Cartesian components.
For undamped optical rectification and optical Kerr at the same incident
frequency, the independent ordered Liouville reference takes four
adiabatic widths from 0.0008 to 0.0001 Eh to zero after extrapolating the
ordinary Fock density differences. The maximum β and γ differences are
1.57e-10 and 1.89e-7 a.u. for water, and 1.51e-8 and 3.77e-6 a.u. for
amidogen. In a mixed-frequency calculation, a static leg belongs to this
collisionless limit and carries the conserved eigenoccupations.

An exactly static request with no damping gives the equilibrated derivative
at fixed temperature and fixed particle count in each spin channel. The
Fermi matrix function of the self-consistent Fock operator gives the
second and third density derivatives. Repeated orbital energies use Hermite
divided differences. At each derivative order, the chemical potential
enforces zero trace of the density change in the orthonormal orbital basis.
The remaining coupled response uses the same thermal CPHF equations as
the static polarizability. [Mermin](https://doi.org/10.1103/PhysRev.137.A1441) · [Rubensson](https://doi.org/10.1137/23M1580589).

The static calculation solves nine distinct field-density directions for β
and nineteen for γ. For water and amidogen at 20,000 K, a four-step
comparison with independently reconverged isothermal polarizabilities gives
maximum Richardson differences of 2.28e-8 and 3.12e-5 a.u. for water, and
6.78e-8 and 6.59e-5 a.u. for amidogen, over all 27 and 81 Cartesian
components. The maximum relative solver residual is 9.62e-11.

## Reference fields and the environment

A static bias selects a self-consistent starting density. The electric dipole couples linearly to the applied field at fixed geometry. The analytic molecular fourth derivative therefore uses the same field operators and the response of the biased Fock matrix. Geometry-dependent NN predictions also remain fixed under a pure electric-field derivative. Their values enter the ground state and the response kernels. For ALPB and bare CPCM the fixed-geometry electrostatic energy is quadratic in the shell charges. Its first density-to-Fock derivative contributes to every screened response. Its higher density-to-Fock derivatives vanish. The self-consistent CPCM-X response also includes the third and fourth charge derivatives of its restoring chemical potential. The static and dynamic calculations use the same fixed-cavity charge functional. [Solvation model and derivatives](solvation.md#4-derivatives--the-order-actually-reached).

The experimental iterated q-vSZP basis has a separate fixed-point response.
β and γ require second- and third-order relaxation of its charges and AO
metric, respectively. Requests on that basis receive a diagnostic naming
the needed response order.

Post-SCF CPCM-X adds its restoring free energy to α, β and γ of a collinear
conductor reference at integer or thermal occupation. Without a frequency or
width the field Taylor coefficients of the converged conductor charges give the
derivatives of the static free energy. With one, the added term is the
derivative of the time-averaged restoring free energy over the driven conductor
density, evaluated through one more static response leg. Both agree as the
frequency and the width vanish at integer occupation. [Solvation model and derivatives](solvation.md#4-derivatives--the-order-actually-reached).

The continuum models follow the charge-response constructions of G. Sigalov, P. Scheffel and A. Onufriev, *J. Chem. Phys.* **122**, 094511 (2005), and M. Cossi, N. Rega, G. Scalmani and V. Barone, *J. Comput. Chem.* **24**, 669–681 (2003). The conclusion about higher field derivatives follows from the quadratic charge functional in this implementation at fixed geometry and dielectric constant. The displaced-field checks differentiate independently converged first hyperpolarizabilities. [Sigalov et al.](https://doi.org/10.1063/1.1857811) · [Cossi et al.](https://doi.org/10.1002/jcc.10189).

The xTB ALPB functional and its solvent parameterization are described by S. Ehlert, M. Stahn, S. Spicher and S. Grimme, *J. Chem. Theory Comput.* **17**, 4250–4261 (2021). The distributed parameters were fitted with GFN charges. Their use with the g-xTB charge density here is a model transfer. The component checks measure derivatives of that transferred model. [Ehlert et al.](https://doi.org/10.1021/acs.jctc.1c00471).

For the distorted water geometry given in [Molecular response numerics](molecular-response-numerics.md), the test applies a bias (0.012, −0.009, 0.007) a.u. and differentiates β at additional fields ±0.001, ±0.0005 and ±0.00025 a.u. along each Cartesian axis. For static and dc-Kerr γ at 0.06 Eh, respectively, the largest errors across all 81 components after Richardson extrapolation are:

| Environment | Static γ error (a.u.) | dc-Kerr γ error (a.u.) |
| --- | ---: | ---: |
| Gas | 2.02×10⁻¹⁰ | 2.10×10⁻¹⁰ |
| ALPB water | 5.71×10⁻⁸ | 5.71×10⁻⁸ |
| Electrostatic CPCM water | 2.00×10⁻⁸ | 2.05×10⁻⁸ |
| Fixed nonzero NN parameter shifts | 1.95×10⁻¹⁰ | 2.06×10⁻¹⁰ |

All four models change the electronic state or the response relative to their controls. The maximum γ response residual across the eight cases is 9.40×10⁻¹¹. A separate public-interface test uses the MACE compatibility checkpoint in `tests/fixtures/nn` and checks every static tensor component on the native Python, ASE and command-line interfaces.
