# Molecular response solvers and spectroscopy checks

## Projected electronic response

The molecular excited-state amplitude equation is solved in the orthogonal complement of the selected normalized eigenvector. CG applies to a positive projected operator. MINRES applies to a symmetric indefinite projected operator, including higher isolated roots. C. C. Paige and M. A. Saunders derived MINRES from Lanczos tridiagonalization. [SIAM J. Numer. Anal. **12**, 617–629 (1975)](https://doi.org/10.1137/0712047).

Here both the input and output are projected, the right-hand side is normalized before iteration, and the solution and directly computed residual are returned at the physical amplitude. These choices preserve a small forcing whose projection is amplified by a small energy denominator. The implemented exchange kernel polarizes an affine or quadratic density polynomial. Each weak density direction is scaled by a power of two before its exact polynomial polarization and restored afterwards, including each of the two spin channels and both inputs to a bilinear derivative. Independent checks use a known two-level gap and analytic polynomial slope, then check linearity on a molecular Fock operator down to a density factor of 10⁻²⁵. The frequency-response model is described in [Damped molecular electric response](damped-nonlinear-response.md).

## Singular subspaces and quadratic fits

G. H. Golub and C. Reinsch developed a direct singular-value decomposition and its application to least squares. The implementation calls the project's pinned faer dependency to factor the rectangular matrix directly, preserving orthogonal left and right null spaces. A rank-deficient test checks both null equations, both Gram matrices, all reconstruction entries and a singular-value spectrum obtained independently from an outer product. The branching-plane quadratic fit uses scaled, dimensionless design columns at the actual sampled radii, then restores the coefficients to physical units. Its oracle is a prescribed cone and curvature sampled on two rings. [Numer. Math. **14**, 403–420 (1970)](https://doi.org/10.1007/BF02163027).

## Normal coordinates and vibrational spectra

The analytic Hessian and atomic polar tensor can share density-response
columns calculated for the same spin-resolved Fock and overlap reference,
geometry, parameters, and response controls. An altered orbital gap changes
the coupled-perturbed response even when the occupied density is identical.
[Coupled-perturbed force constants and dipole derivatives](https://pubs.aip.org/aip/jcp/article-abstract/49/4/1719/779891/Force-Constants-and-Dipole-Moment-Derivatives-of).

C. Eckart derived the conditions for removing rigid translations and rotations before describing molecular vibrations. The full zero-point contribution uses all positive projected vibrational frequencies of the two states, including genuine modes below the reporting cutoff. The analytic displaced-oscillator and thermal coordinate-insertion checks are given with the [vibronic absorption model](vibronic-absorption.md). [Phys. Rev. **47**, 552–558 (1935)](https://doi.org/10.1103/PhysRev.47.552).

G. Placzek's Raman model expresses the isotropic and anisotropic contributions in terms of the polarizability derivative. Powder depolarization depends only on the tensor direction, so the implementation evaluates it after rescaling the input tensor. The dimensional activity remains proportional to the squared amplitude. A pure traceless tensor has depolarization 3/4 even when the dimensional activity underflows. [G. Placzek, *Rayleigh-Streuung und Raman-Effekt*, Akademische Verlagsgesellschaft (1934)](https://books.google.com/books?id=jPwWAQAAMAAJ).

V. Barone described second-order vibrational perturbation theory and the treatment of anharmonic force fields. Energy resonance diagnostics here propagate through the intensity report, including when mechanical intensity corrections are disabled. A separable oscillator with zero coupling retains its two independent perturbative energy corrections even at a commensurate frequency ratio. For the Hessian-difference force field, the report records each full-step and half-step directional Hessian's convergence and residual. These are independent bookkeeping and validation properties of this implementation. [J. Chem. Phys. **122**, 014108 (2005)](https://doi.org/10.1063/1.1824881).

## Static polarizability with fractional occupations

At positive electronic temperature the equilibrium dipole derivative at fixed nuclei is `αᵢⱼ = −Tr[(∂P/∂Fⱼ) (∂H/∂Fᵢ)]` in bohr³. The self-consistent field derivative includes the Fermi-Dirac populations and a chemical-potential derivative constrained by `∑ₙ δfₙ = 0`. The unrestricted calculation uses the same independently fixed spin populations as the ground-state SCF. The electronic temperature in `--etemp`, Python and ASE is in kelvin. The Rust SCF option `electronic_kt` uses Hartree. This is the equilibrium static observable. The occupied-virtual amplitude export and the frequency-dependent or nonlinear derivatives require separate occupation equations.

N. D. Mermin established the stationary finite-temperature density functional. S. de Gironcoli derived the smeared-state perturbation formalism. The present implementation applies those principles to the molecular shell-charge and atomic-dipole field operators with the g-xTB density kernel. The independent test solves fresh self-consistent ground states at three pairs of positive and negative fields in every direction and differentiates their dipoles. [Mermin, *Phys. Rev.* **137**, A1441 (1965)](https://doi.org/10.1103/PhysRev.137.A1441) · [de Gironcoli, *Phys. Rev. B* **51**, 6773 (1995)](https://doi.org/10.1103/PhysRevB.51.6773).

An isolated two-level check uses two electrons, orbital energies ±0.1 Eh, `kT = 0.1` Eh and a diagonal field operator with entries −2 and +1. There is no orbital mixing. Writing `f = 1/(1 + exp(1))`, the fixed-number dipole susceptibility is `4.5 × 2f(1−f)/kT = 17.69507399173337` bohr³. The chemical-potential derivative is −0.5. Adding 10 to both diagonal entries shifts the derivative to 9.5 and leaves the susceptibility invariant. Freezing occupations gives zero.

For the molecular tests the central O or N is at (0.03, 0.05, 0.10) bohr, and the two H atoms are at (1.45, 1.10, −0.20) and (−1.52, 1.04, 0.17) bohr. Water is a neutral singlet and NH₂ a neutral doublet. Both use 20,000 K. A second independent check evaluates the Mermin free energy in six Cartesian and mixed directions at field steps 0.008, 0.004, 0.002, 0.001 and 0.0005 a.u. Richardson extrapolation from the central pair uses 0.004 and 0.002 a.u. The test also records the finest-pair result because second differences amplify absolute errors in the SCF energies as the step decreases.

The SCF uses the tblite-compatible occupation Newton loop. It stores the populations from the last evaluated level and accepts a particle-count error of `sqrt(machine epsilon)` per spin. The response tests retain those reported populations and compare each orbital's finite-field derivative with a separate, high-accuracy bisection at the same orbital energies. At field steps 0.001, 0.0005 and 0.00025 a.u. the largest raw count defects were 5.32×10⁻¹² electrons for H₂O and 4.19×10⁻¹⁰ for NH₂. The measured `|dN/dF|` reached 3.82×10⁻¹⁰ and 2.12×10⁻⁸, respectively. A fixed 10⁻⁸ derivative cutoff failed on NH₂. For each field pair the test bounds the measured defect by `(|N₊−N| + |N₋−N| + εsum)/(2h)`, including floating-point summation error, and checks both nominal spin counts. The independently refilled totals have derivative defects below 1.6×10⁻¹² in both molecules.

The maximum errors in the nine analytic tensor components against the dipole Richardson limit are 6.06×10⁻¹⁰ bohr³ for H₂O and 6.74×10⁻⁸ bohr³ for NH₂. The six central-pair free-energy curvatures agree to 4.35×10⁻⁸ and 4.74×10⁻⁷ bohr³. The largest response residuals are 4.05×10⁻¹¹ and 9.38×10⁻¹¹.

For isolated atoms at the origin and 20,000 K, He (`numbers=[2], charge=0, uhf=0`) returns a zero 3×3 tensor and zero residual in the supplied fully filled basis. H (`numbers=[1], charge=0, uhf=1`) has an empty β channel. H⁺ (`numbers=[1], charge=1, uhf=0`) has no electrons. The initial finite-temperature implementation rejected both cases because the SCF returns an undefined chemical potential for an empty channel. For exactly zero particles at fixed spin population the canonical response has zero density and zero occupation derivatives. The molecular response represents this as the Fermi–Dirac limit μ → −∞. A populated partner still responds to its field and to the self-consistent kernel. The H₂⁺ regression compares that response to the curvature of the ion’s field-dependent free energy.

## Time-odd exchange in the dynamic response

The frequency-dependent α(ω), β and γ use the real-symmetric extension `E(Sym P)` of the g-xTB functional by default. A field that oscillates also creates an imaginary, antisymmetric density response. The complex g-xTB Hamiltonian, which the finite-field magnetic SCF and the `full_complex` Floquet solver use, answers it through the unified exchange, `F_x(S, R + iA) = F_x(S, R) + i K_x[A]`. The option `time_odd_exchange` in `DynamicPolarizabilityOptions`, `DynamicBetaOptions` and `DynamicGammaOptions` includes this term. The default is `false` and leaves every result unchanged. The command line turns it on with `--time-odd-exchange` beside `--alpha-omega`, `--beta` or `--gamma`, and Python with `time_odd_exchange=True` on `dynamic_polarizability`, `hyperpolarizability`, `second_hyperpolarizability` and the matching ASE methods. A static `--beta` (or `process="static"`) with the option runs the dynamic driver at the static arguments, where the kernel has no effect. [Surface tests](../python/tests/test_time_odd_and_ionic_surfaces.py)

With the option the Casida difference matrix becomes `(A−B) = Δ + K⁻`, with `K⁻` the antisymmetric-sector exchange kernel. The paired equation `[(A+B) − ω²(A−B)⁻¹]Z = −V` is solved with an inner conjugate-gradient inverse of `(A−B)`, and the odd half of every leg is `D = ω (A−B)⁻¹ Z`. The resonance test uses the lowest root of the same paired problem, found from the symmetric pencil `(A−B)(A+B)(A−B) x = ω² (A−B) x`. The first and second hyperpolarizabilities add the terms of the odd energy `E_A = Σ_σ (w_σ/2) Tr(P_A K_x(q) P_A)` in the ket/bra continuation, where `P_A` is the antisymmetric density and `q` the shell charges. In β these are the antisymmetric halves of the rotation products and of the constraint cross, and the charge dependence of `K_x`. In γ the second-order pairs gain the antisymmetric first- and second-order Focks, the symmetric shell potential of the odd energy and `(A−B)` in their odd half. The second-order multipliers take the full Focks, and the `2n+2` table adds the fourth derivative and the pairing terms of `E_A`. The closed shell uses `w = 1` on the total density and the collinear open shell `w = 2` per spin, as the complex Fock builders do.

Smeared references, damped response, iterated basis charges and post-SCF CPCM-X are refused with the option, each with its reason. The open-shell response is supported.

For distorted ammonia at ω = 0.05 Eh and the polarization (1, 2, 3)/√14, the self-consistent `full_complex` Floquet coefficients (Richardson-extrapolated from field amplitudes 0.008 and 0.004) agree with the response route as follows.

| Quantity | Floquet − response | Time-odd shift | Shift against the Floquet kernel difference |
| --- | ---: | ---: | ---: |
| α·p | 1.0 × 10⁻⁹ | 1.5 × 10⁻³ | 9.5 × 10⁻¹¹ |
| SHG β:pp | 1.3 × 10⁻⁸ | 1.4 × 10⁻² | 3.1 × 10⁻⁹ |
| THG γ:ppp | 2.0 × 10⁻⁴ | 2.0 × 10⁻¹ | 2.9 × 10⁻⁵ |

The last column compares the time-odd shift of the response route with the `full_complex` minus `real_symmetric` Floquet difference, where most of the amplitude-extrapolation error cancels. The γ difference of 2.0 × 10⁻⁴ is the same size as the real-symmetric Floquet comparison of the default route (1.8 × 10⁻⁴).

The overall permutation identities `β_ijk(0; ω, −ω) = β_kji(−ω; ω, 0)`, `β_abc(−ω; 2ω, −ω) = β_bac(−2ω; ω, ω)`, `γ_abcd(0; ω, −ω, 0) = γ_cbad(−ω; ω, 0, 0)` and `γ_abcd(−ω; 3ω, −ω, −ω) = γ_bacd(−3ω; ω, ω, ω)` hold with the option to 2 × 10⁻¹⁵ for β and 1.3 × 10⁻⁹ for γ in ammonia and the amino radical. A singlet forced into the unrestricted solver reproduces the closed-shell α, β and γ to 6 × 10⁻¹¹, 3 × 10⁻¹⁰ and 2 × 10⁻⁹. The lowest paired root equals a dense diagonalization of the same pencil, and without `K⁻` it equals the RPA root. For ammonia the lowest root moves from 0.630 to 0.551 Eh and for the amino radical to 0.084 Eh, so the resonance windows of the option are narrower than those of the default. [Tests](../tests/time_odd_exchange.rs)

<a id="lanczos-spectrum"></a>

## The spectrum from one Krylov space

A solve per frequency costs one coupled linear system for every point of a spectrum, and excitation energies one eigenvector for every line. `--lanczos-spectrum FILE` (Python `lanczos_spectrum`, ASE `get_lanczos_spectrum`) gives the coupled polarizability at every complex frequency `z = ω + iγ` from one recursion. In the occupied–virtual amplitudes, with `D = A − B`, `K = A + B` and the three field operators `V`,

```text
α(z) = 2 s² V† D (K D − z²)⁻¹ V        s² = 2 closed shell, 1 open shell
```

`K D` is symmetric in the inner product `x† D y`. A block Lanczos recursion in that product, reorthogonalized, reduces it to a small matrix whose eigenvalues and weights give `α_m(z) = Σ_k w_k w_kᵀ/(θ_k − z²)`. The weights are nonnegative for any number of vectors, so the absorption is, and the oscillator-strength sum `2 s² V† D V` is exact from the first vectors on. The recursion stops when the relative residual of every requested frequency is below `--lanczos-tolerance`, or at `--lanczos-vectors`; the output gives the residual. Real frequencies close to a pole need more vectors than broadened ones.

`tests/lanczos_spectrum.rs` compares it with the sum over the complete set of excitations, with the time-odd kernel against the solve per frequency, and follows the static polarizability upwards through every number of vectors. The same file tests the damped solve per frequency, which knows nothing of poles, for causality: `ω = tan(φ/2)` maps the upper half plane to the unit disk, so the sine series of `Im α(ω + iγ)` must give the cosine series of `Re α(ω + iγ)`; and `∫₀^∞ ω Im α(ω + iγ) dω = (π/2) Σ f` for every width. In a finite basis `Σ f` is not the number of electrons, because the basis is not complete and the exchange does not commute with the position.

<a id="quantum-metric"></a>

## The quantum metric of the occupied bands

`--quantum-metric N1 N2 N3` (Python `quantum_metric`, ASE `get_quantum_metric`) evaluates `g_ab(k) = Re Σ_{v,c} Ω^a_cv* Ω^b_cv` of an insulator from the position matrix elements `Ω^a_cv(k) = i⟨u_ck|∂_a u_vk⟩` of the periodic field response, closed or open shell, and its zone average, the spread of the electrons. The atomic dipoles that a uniform field couples to are part of the matrix elements; the report gives the metric without them as well, and the Berry curvature at each `k` point. For transitions between these bands

```text
∫₀^∞ dω Re σ_ab(ω)/ω = (π/V) f Σ_k w_k g_ab(k)        (e = ħ = 1)
```

([Souza, Wilkens and Martin](https://doi.org/10.1103/PhysRevB.62.1666)). `--quantum-metric-save` writes the conductivity and both sides. The coupled response mixes the transitions and has its own inverse moment, so its spectrum does not integrate to this metric. `tests/quantum_metric.rs` compares the metric of a molecule in a large box with the fluctuation of its dipole operator, and the two sides of the sum rule at four widths.
