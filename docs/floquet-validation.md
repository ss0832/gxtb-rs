# Molecular Floquet response

The molecular solvers follow a restricted singlet in a periodic electric field. Their reference is the converged zero-temperature g-xTB Fock operator, AO overlap and three components of the electric-field perturbation. The frozen calculation holds the field-free Fock operator fixed. The SCC calculation updates it from the driven density at each phase. Energy, angular frequency, dipole, field and time use atomic units. Native Python coordinates are in bohr. ASE obtains coordinates in angstrom and converts them before calling the same solver.

## Reproduce the water calculation

```sh
cargo run --release --example floquet_model -- data/water.xyz data/parameters 0.12 > water.json
OPENBLAS_NUM_THREADS=1 python tools/scripts/validate_floquet.py water.json --omega .12 --field .005 --polarization 1 2 3 --cutoff 5 --steps 512
cargo test --release --test floquet
cargo test --release --test floquet_geometry_scc
RAYON_NUM_THREADS=1 cargo run --release --example floquet_scc_response > scc-rays.csv
python tools/scripts/floquet_scc_components.py scc-rays.csv water.json scc-components.csv
RAYON_NUM_THREADS=1 python -W error tools/scripts/floquet_nuclear_audit.py > scc-hessian.csv
RAYON_NUM_THREADS=1 python -W error tools/scripts/floquet_nuclear_audit.py --molecule water > water-hessian.csv
OPENBLAS_NUM_THREADS=1 python -W error -m pytest -q tests/test_floquet_validation.py tests/test_floquet_scc_components.py
GXTB_RS_BIN=target/release/gxtb-rs python -W error -m pytest -q python/tests/test_floquet*.py
```

The Python validation script requires NumPy and SciPy. The public API test also uses the built Python extension, pytest, ASE and Hypothesis. Reproduce the reference with neutral water at the coordinates in `data/water.xyz`, multiplicity 1, zero electronic temperature and SCF energy/density/residual tolerances of 1e−12/1e−10/1e−10. The optional final exporter argument requests independent screened dynamic polarizability, SHG and THG at that frequency. The deposited fixture contains all AO matrices, molecular geometry, charge, spin, electron count and screened tensors. [Water reference](../validation/floquet/water.json)

```python
from ase.io import read
from gxtb_rs.gxtb_ase import GxTB

atoms = read("data/water.xyz")
calc = GxTB()
spectrum = calc.get_floquet_spectrum(
    0.12, 0.005, atoms, polarization=(1, 2, 3), cutoff=5,
    harmonic_order=3, phase=0.37, ramp_steps=8,
)
print(spectrum["quasienergy_shifts"], spectrum["virtual_population"])
print(spectrum["rectified_dipole"], spectrum["harmonics"])
```

## Occupations, sign and metric

With \(W_j=\partial F/\partial E_j\) evaluated at the reference density and normalized polarization \(p\), the electric-field perturbation is \(+A\cos(\omega t+\phi)W_p\). The electronic dipole is \(-\mathrm{Tr}(P W_j)\). The fixed nuclear dipole changes only the absolute zeroth harmonic and cancels in the reported optical rectification.

Using \(u_a(t)=\sum_n c_{an}e^{in\omega t}\) gives diagonal photon blocks \(F+n\omega S\), off-diagonal blocks \(A W_p e^{\pm i\phi}/2\) and metric \(I\otimes S\). The Rust solver diagonalizes the generalized zero-field pencil first. For one common drive phase, the diagonal photon-sector phase transformation maps the resulting Sambe matrix to a real symmetric problem. Reinsert the phase \(e^{il\phi}\) in each complex dipole coefficient. Absolute quasienergies are unfolded by following one representative per field-free MO as the amplitude increases. Replicas differing by an integer multiple of \(\omega\) describe the same state.

Each ramp step maximizes the sum of squared mode overlaps subject to a one-to-one assignment. The minimum singular value of the occupied-subspace overlap must exceed 0.70, and the time-dependent occupied Gram matrix must stay within 0.01 of the identity at the sampled phases. Inspect the diagnostic values and repeat with a finer amplitude ramp or larger photon cutoff near a crossing. A zero-field occupied–virtual gap equal to a multiple of the drive frequency within 1e−9 Hartree makes the reference branch labeling ambiguous. The stationary operation returns an error there. Finite detunings on either side resolve the avoided crossing. Degenerate field-free MOs can rotate within their subspace, so sum their individual orbital weights before assigning an excitation.

`field_free_energies` and `all_quasienergies` include virtual branches. Compare two dressed eigenvalues modulo \(\omega\) when locating an avoided crossing. `quasienergies` and `quasienergy_shifts` concern only the occupied continuation. `sideband_weights[a,n+M]` gives branch a's photon-sector weight. `orbital_weights[a,j]` gives its cycle-averaged projection onto field-free MO j. Each row sums to one. The spin-summed virtual projection sums the virtual columns over occupied branches with a factor of two. Assigning an absolute excitation probability or an absorption rate requires specifying preparation and observation time. A periodically dressed pure state can have virtual character throughout its cycle without irreversible absorption.

## Optical harmonics

The positive-frequency coefficient is

\[
\mu_{l,j}=-2\sum_{a\in\mathrm{occ},n} c_{an}^{\dagger}W_j c_{a,n+l}.
\]

For real dipoles the negative coefficient is its conjugate. At finite amplitude the fundamental contains linear response and higher odd orders, including the Kerr contribution. The field-induced change in the zeroth component gives optical rectification. The second and third harmonics contain SHG and THG. Orders four and higher give the corresponding dipole harmonics of the model. A radiation or absorption measurement needs its own observable and normalization. Increase the Fourier cutoff independently of the requested harmonic (allowed through \(2M\)).

For phase zero and the Taylor convention with factorials, \(2\mu_1/A\), \(8\mu_2/A^2\), and \(48\mu_3/A^3\) tend to the projected independent-particle \(\alpha,\beta,\gamma\) for degenerate SHG and THG input frequencies. Extrapolate across field amplitudes to isolate an order. A single finite-amplitude fundamental includes cubic and higher terms. Independent incident polarizations are needed to recover mixed tensor components. Under the same convention the rectification coefficient is the zero-field intercept of $4[\mu_0(A)-\mu_0(0)]/A^2$. The Kerr coefficient is 16 times the slope of $\mu_1(A)/A$ with respect to $A^2$ at zero. The factors count the two ways to combine $+\omega,-\omega$ for rectification and the three ways to combine $+\omega,+\omega,-\omega$ for Kerr.

## Numerical evidence

### Multiple fields, pulses and initial states

`floquet_multitone` accepts a positive fundamental angular frequency, integer-multiple drive frequencies, one linear polarization and phase per tone, and a static Cartesian bias. Duplicate harmonics add coherently. Each positive complex Fourier block has a Hermitian-adjoint negative-frequency partner. Sample the dipole at the sum and difference of two frequencies for SFG and DFG, and at a probe frequency in a DC bias for the Pockels response. Recover the mixed coefficient by comparing all four signs of two fields and extrapolating their amplitudes. In a noncentrosymmetric two-level example, four-amplitude extrapolations for SFG, DFG and Pockels agree with the independently expanded Liouville equation within 5e−8 positive-harmonic units. The frozen-Fock nonlinear helper `floquet_nonlinear` uses the returned amplitude-fit residuals and separates the projected linear, optical rectification, SHG, Kerr and THG coefficients.

`floquet_dynamics` propagates a specified field-free determinant in an isolated molecule. Each initial orbital index selects a doubly occupied mode. Tones may have unrelated frequencies, individual phases, and continuous or finite sin² envelopes, with an optional static bias. The endpoints, time-dependent populations, dipoles, and finite-window Fourier projections are returned. This route works at exact resonance and for pulses or incommensurate fields. The finite observation window sets the spectral resolution and can cause leakage. On an independent nonorthogonal two-level pulse benchmark with an irrational frequency ratio and DC bias, halving the time step reduces the terminal population error by a factor within 0.05 of four against a separate fourth-order Runge–Kutta integration.

```python
import numpy as np

pulse = calc.get_floquet_dynamics(
    [0.12, 0.12 * np.sqrt(2)], [0.002, 0.001], [[1, 0, 0], [0, 0, 1]],
    atoms=atoms, duration=100.0, steps=1000, envelopes=["sin2", "continuous"],
    dc_field=[0, 0.0001, 0], analysis_frequencies=[0.12, 0.12 * (1 + np.sqrt(2))],
)
print(pulse["times"][-1], pulse["orbital_populations"][-1])
```

| Test | Result |
| --- | --- |
| Nonorthogonal two-level model | Basis congruence, photon-zone shift, uniform scalar energy shift, and phase covariance agree within 5e−14 in the stated test units. |
| One-photon avoided crossing | Four positive/negative detunings at peak field 4e−4. Gap error below 4e−8 Eh and virtual orbital weight error below 5e−5 against the rotating-wave limit. |
| Two-photon avoided crossing | Nonzero permanent dipole difference produces a second-order coupling. Four fields from .016 to .002 follow an independently derived effective two-level gap including both light shifts and the interfering virtual paths. |
| Prepared one-photon resonance | A sudden switch-on from the field-free lower level at resonance follows the coherent Rabi populations within 2e−5 electrons for 225 periods. The verification propagates a specified initial state with 1,024 time intervals per period. |
| Water with peak field .005, frequency .12, polarization (1,2,3) | At M=5, the occupied AO residual including excluded neighboring photon sectors is 4.41e−14 Eh. The maximum sampled electron-count error is 3.61e−13 electrons. The maximum boundary weight is 5.66e−22. |
| Independent time propagation | At 512 time intervals per period, water's four quasienergies differ by at most 1.43e−10 Eh. Maximum first/second/third harmonic errors are 2.74e−8, 1.27e−10 and 1.50e−13 dipole units. Four time grids test the quadratic exponential-midpoint error. |
| Weak-field Cartesian components | Four field amplitudes (.032 to .004), 13 polarizations and a separate density-commutator recurrence cover 9 linear, 18 SHG and 30 THG components. The largest Richardson errors in the positive-harmonic coefficients are 2.98e−9, 2.08e−9 and 3.42e−8. Noise-limited coefficients use absolute tests. |
| Finite strong drive in the synthetic pair | At amplitude .18 and frequency .17, the fourth and fifth x dipole harmonics are −6.2913e−4 and −8.6404e−5, respectively. The finite-amplitude fundamental differs from the linear prediction by 2.21%. An independent one-period propagator reproduces both higher harmonics. |

Per-component errors, fitted orders, fit quality and cutoff diagnostics are available in [weak-field.csv](../validation/floquet/weak-field.csv), [realtime.csv](../validation/floquet/realtime.csv) and [photon-cutoff.csv](../validation/floquet/photon-cutoff.csv). The RT procedure constructs the unitary one-period propagator with exponential-midpoint steps, follows its eigenvectors as the amplitude increases and Fourier transforms the dipole sampled on those periodic densities. The pulse preparation check starts instead in a specified field-free state and directly propagates it.

Frozen water has static polarizability diagonal (5.16409194, 0.02674680, 2.14155534) bohr³. The same state's self-consistent screened response gives (4.47644686, 0.03282429, 1.49828905) bohr³. Electronic relaxation of the g-xTB potential changes the physical response. Compare against perturbative response with the same Hamiltonian before interpreting discrepancies as solver errors.

The stationary matrix has dimension \((2M+1)N_\mathrm{AO}\). This dense validation implementation admits dimensions up to 2048. The convergence flag requires AO residual ≤1e−8 Eh, boundary weight ≤1e−8 and electron-count error ≤1e−8. Increasing the cutoffs independently remains necessary for small nonlinear coefficients, and branch-resolved empty-state energies need their own cutoff comparison.

### Unrestricted references

`UnrestrictedFloquetModel` treats an open-shell (or forced-unrestricted)
zero-temperature molecular determinant. Each spin channel is a separate
frozen Sambe problem with its own spin Fock operator and one electron per
occupied spin orbital; the external coupling `+dF/dE` is the same for both
spins. Harmonics, rectification and virtual population add over the
channels, and the spin-resolved spectra are returned beside them. The
restricted model is the same code with two electrons per orbital and is
unchanged bit for bit. Checks (`tests/floquet_unrestricted.rs`): a
forced-unrestricted water determinant reproduces the restricted harmonics
within 4.9 × 10⁻¹² and the quasienergies within 1.6 × 10⁻¹²; for the OH
radical at ω = 0.07, two amplitudes extrapolate 2μ₁/A to the independently
assembled spin-resolved sum-over-states polarizability of the same spin Fock
operators within 10⁻¹⁰; the single-tone multicolor solver equals the
monochromatic one within 2 × 10⁻¹⁵. The self-consistent periodic solver and
the frozen nuclear derivatives remain restricted.

The command line uses this model when `--floquet` runs on an unrestricted
reference (`--uhf N`), and prints each spin channel followed by the
spin-summed harmonics. In Python, `floquet_spectrum` and `floquet_multitone`
with `uhf > 0` return `spin = "unrestricted"`, the spin-summed harmonics,
rectified dipole and virtual population at the top level, and the arrays of
each channel under `alpha` and `beta`.

### Weak-field limits against the frequency-domain response

`tests/floquet_reference_response.rs` repeats the water comparison above for
a distorted ammonia molecule at ω = 0.05, cutoff 4, 25 phase samples and
amplitudes 0.008 and 0.004, projected on two drive polarizations. No
independent g-xTB program provides reference polarizabilities, so the
comparison is with this repository's TD α(ω), SHG β(−2ω; ω, ω) and THG
γ(−3ω; ω, ω, ω).

| Density kernel | α | SHG β | THG γ |
| --- | ---: | ---: | ---: |
| Real symmetric, max abs. difference | 5.2 × 10⁻⁹ | 5.1 × 10⁻⁸ | 1.8 × 10⁻⁴ (relative 1.8 × 10⁻⁵) |
| Full complex, max abs. difference | 3.0 × 10⁻³ | 2.2 × 10⁻² | 2.3 × 10⁻¹ |

The real-symmetric kernel is the time-dependent extension of the
perturbative implementation and agrees to the amplitude-extrapolation
accuracy. The full-complex kernel adds the time-odd exchange response, which
changes α by about 0.06 %, β by 0.4 % and γ by 2 % for this molecule.

The dense SCC Hessian now evaluates the independent mixed second
derivatives of the periodic action in parallel and assembles them in the
serial order, so its values are unchanged.

## Scope of the reference

### Nuclear derivatives and an illuminated molecular profile

`floquet_geometry` accepts a Cartesian displacement pattern and evaluates the derivatives of the generalized Floquet pencil along that pattern. The zero-field Fock derivatives include the relaxed field-free SCC density as a function of geometry. The nuclear Jet produces the AO overlap derivatives and mixed field–density–geometry derivatives of the electric-dipole operator. For a simple eigenvalue, the first derivative is the expectation of $H'-\epsilon S'$. The second derivative includes $H''-\epsilon S''$, normalization of the metric and coupling to all other retained Floquet eigenvectors. Degenerate eigenvalues require a subspace treatment.

For weak-field susceptibility gradients, the electric dipole matrices, molecular orbital energies and orbital rotations are differentiated analytically through the density commutator recursion. Outputs contain all three dipole directions for the chosen incident polarization. A normal-mode displacement gives a directional dynamic Raman or hyper-Raman tensor derivative. Absolute intensities additionally depend on experimental polarizations, mode normalization, optical frequencies and thermal factors.

For water and the displacement pattern in `python/tests/test_floquet_geometry_scc.py`, 13 independent incident polarizations give 117 projected susceptibility derivatives. Independently reconverged differences at displacements 0.04, 0.02, 0.01 and 0.005 used four amplitudes per geometry to isolate each response order. The largest extrapolated absolute errors for α, SHG β and THG γ were 9.78e−10, 2.09e−7 and 2.34e−4 in atomic units per unit displacement, respectively. [Optical-gradient measurements](../validation/floquet/optical-gradients.csv)

`floquet_hessian` constructs the full Cartesian curvature from these analytic quadratic forms by polarization identity. Its cost grows with the number of coordinate pairs. `floquet_path` evaluates an explicit set of molecular geometries and tangents. Its frozen surface is $E_\mathrm{gxtb}(R) + 2\sum_{a\in\mathrm{occ}}[\epsilon_a(R,A)-\epsilon_a(R,0)]$. This choice anchors the surface to the field-free ground-state total energy and adds the occupied independent-particle light shifts. Along curved paths, the returned tangent curvature requires the additional gradient dotted with the path's second derivative to give the full path second derivative. State preparation, branch changes and nonadiabatic effects matter for interpreting an illuminated reaction pathway.

For oriented H₂ at positions (0,0,0) and (0.21,0.14,1.37) bohr, ω=0.13, field=0.004 and polarization (0.1,0.4,1), four displacements from 0.02 to 0.0025 bohr compared the analytic derivatives to independently evaluated energies. Across the occupied quasienergy and the molecular frozen total surface, all 12 gradient entries and all 72 Cartesian Hessian entries agreed within 1.03e−10 Eh/bohr and 1.13e−9 Eh/bohr². [Full Cartesian evidence](../validation/floquet/frozen-hessian.csv)

### Illuminated geometry optimization

The scalar frozen-surface solver matches the continued wavefunctions to the eigenvectors used for differentiation. With the reference metric transformed to the identity, let $A(R)=S(R)^{-1/2}H(R)S(R)^{-1/2}$. For a selected set $I$ of occupied Floquet states, the first derivative of its eigenvalue sum is $\sum_{a\in I} A'_{aa}$. Its second derivative along a nuclear displacement is

$$
\sum_{a\in I} A''_{aa}
+ 2\sum_{a\in I}\sum_{b\notin I}\frac{|A'_{ba}|^2}{\epsilon_a-\epsilon_b}.
$$

The trace formula follows by differentiating the spectral projector of an isolated group. It includes both orders of the moving-metric transformation. An internal degeneracy leaves the sum differentiable when the group stays separated from its complement. A single orbital touching an unselected state requires a degenerate-subspace treatment. Applying this projector formula to the molecular Sambe pencil and subtracting the field-free light-shift reference are project derivations. [Kato, *Perturbation Theory for Linear Operators*, Chapter II](https://doi.org/10.1007/978-3-642-66282-9) · [Pulay, 1969](https://doi.org/10.1080/00268976900100941)

Axial N₂ at 2.08 bohr provides a degenerate test. With ω=0.117, field=0.001 along the bond and M=4, the two occupied π quasienergies (indices 2 and 3) differed by 2.45e−15 Eh or less. Centered differences of separately evaluated scalar energies at 0.032, 0.016, 0.008 and 0.004 bohr tested six first derivatives and 36 second derivatives on each surface. For the frozen molecular total, the maximum extrapolated deviations were 1.94e−10 Eh/bohr and 4.94e−9 Eh/bohr². For the isolated lowest orbital they were 4.42e−11 Eh/bohr and 1.23e−9 Eh/bohr². On each surface two gradient and twelve Hessian entries had fitted orders between 1.9 and 2.1 with R² above 0.99. The remaining Cartesian entries are symmetry-forbidden in this geometry. Requesting the scalar Hessian of one π member raises an unresolved-degeneracy error. [All 84 Cartesian comparisons](../validation/floquet/degenerate-nitrogen.csv) · [Geometry and independent finite differences](../python/tests/test_floquet_degenerate_surfaces.py)

Starting from a 1.21710759 Å N₂ bond in the same field, the ASE optimizer reduced the frozen molecular energy by 0.951815 eV in five accepted steps. One nitrogen and the transverse coordinates of the other were fixed. At the final bond length of 1.08915455 Å, the axial force magnitude was 1.91e−5 eV/Å and the axial curvature was 151.26 eV/Å². The minimum occupied-subspace overlap was 0.99637. A separate zero-field H₂ calculation compared all six force components and all 36 Hessian entries against the ground-state analytic g-xTB implementation. The maximum gradient and Hessian differences were 2.36e−16 Eh/bohr and 3.41e−16 Eh/bohr² on the frozen surface, and 2.43e−17 Eh/bohr and 1.74e−16 Eh/bohr² on the full-complex SCC action. [Reproducible public-interface tests](../python/tests/test_floquet_degenerate_surfaces.py)

The analytic weak-field optical gradients use the transported field-free density projector. Only occupied-to-empty energy gaps enter its geometry derivative. The differentiated Liouville equation then includes the commutator of the transported Hamiltonian derivative with each harmonic density. Individual orbital basis rotations within a fully occupied or empty degenerate subspace cancel. The scalar molecular energy and its gradient and Hessian can be evaluated independently of the weak-field susceptibility poles.

For optimization, `floquet_surface` exposes the scalar surface energy, its Cartesian force and its complete analytic Hessian. The default `surface="frozen_total"` contains the converged ground-state total energy, including nuclear repulsion and electronic double-counting contributions, plus twice the sum of occupied frozen-Fock light shifts. At each geometry the field-free SCC state is relaxed before the driven frozen-Fock problem is solved. Alternatively, `surface="orbital", orbital=i` selects a single occupied orbital's quasienergy. This mathematical surface excludes the molecular nuclear energy and the other electrons.

`GxTB.optimize_floquet` uses analytic Cartesian gradients and Hessians, controls its nuclear step, and follows the occupied Floquet states between geometries. The cross-state metric uses contracted AO integrals between the independently adapted bases at the old and new positions. Overlaps include all retained photon sectors. One-to-one assignment with a separate photon shift for each branch unfolds the energies. The optimizer shortens a proposed step when the selected subspace overlap is small, a branch becomes ambiguous, or the energy fails to decrease. It returns optimized atoms, forces, the Hessian and the full accepted-step history. Each step reports the geometry, unfolded quasienergies, integer photon shifts, state overlaps, maximum force and lowest curvature. The convergence condition requires the requested free-coordinate force tolerance and no resolved negative curvature in those coordinates. FixAtoms and FixCartesian constraints are supported. Nonadiabatic passages and degenerate derivative subspaces require a separate coupled-state treatment.

```python
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian
from gxtb_rs.gxtb_ase import GxTB

h2 = Atoms("H2", positions=[(0, 0, 0), (0, 0, 0.9)])
h2.set_constraint([FixAtoms(indices=[0]), FixCartesian(1, mask=(True, True, False))])
result = GxTB(etemp=0.).optimize_floquet(
    0.13, 0.006, (0, 0, 1), atoms=h2, cutoff=5, fmax=0.001, maxstep=0.04,
)
for point in result["history"]:
    print(point["step"], point["energy"], point["max_force"], point["minimum_subspace_overlap"])
print(result["converged"], result["reason"], result["atoms"].positions)
```

### Self-consistent periodic density

`floquet_scc` evaluates the fixed-basis adiabatic molecular g-xTB Fock functional on the complex occupied density at each phase. Complex exchange, charge and multipole terms enter through the production zero-magnetic-field complex Fock builder. Density-to-Fock updates are mixed in time, transformed into Fourier blocks and rediagonalized. Branches continue from the occupied field-free determinant over an amplitude ramp. The implementation checks convergence of the full Fock update and evaluates $H[P(t),t]u-i\partial_t u-\epsilon u$ between the collocation phases, including harmonic content outside the retained Sambe space.

The `kernel` argument chooses the time-dependent extension of the field-free functional. The default `full_complex` evaluates complex Hermitian densities including time-odd exchange. The `real_symmetric` option evaluates the Fock functional at the real symmetric part of the density as in the repository's perturbative TD implementation. Both propagate complex orbitals and use identical field operators, occupations and nuclear positions.

The SCC result's `total_quasienergy` evaluates the many-electron periodic action. Add the nuclear and density-independent terms from the reference total energy to the cycle average of the density functional, its field coupling and the kinetic phase term $2\sum_a\langle u_a|-i\partial_t|u_a\rangle$. This uses the electronic energy functional itself, which counts the density-dependent interactions once. The nuclear coupling to a purely oscillating uniform field averages to zero.

The individual SCC orbital quasienergies are occupied-mode normalization multipliers. Their geometry dependence includes the derivative of the self-consistent Fock operator. The SCC nuclear gradient and Hessian returned here differentiate the total action. A separately relaxed Hessian of one SCC orbital multiplier would require higher-order density response. The single-orbital surface exposed by the optimizer uses the frozen-Fock Hamiltonian.

`floquet_scc(nuclear_gradient=True)` requests the periodic action's analytic Cartesian gradient. Each phase uses the instantaneous exchange, charge and electric-field geometry derivatives. The overlap derivative contracts against a multiplier containing the occupied quasienergies and the photon derivative of each periodic mode. At a stationary solution the first variation of the electronic action vanishes. Its nuclear Hessian additionally requires the first-order relaxation of the periodic density at each geometry.

`floquet_scc(nuclear_hessian=True)` requests both derivatives. The action is differentiated in a moving orthonormal frame with independent occupied-to-complement rotations of the periodic orbitals. The nuclear block, nuclear–orbital mixed block and orbital rotation block include the field, the geometry-adapted AO functions, the metric and the occupied determinant normalization. The full-complex action includes the time-odd exchange contribution. The electronic linear system gives the implicit density response entering the nuclear Hessian. The residual and nullity of this linear system are returned. A near-zero electronic eigenvalue with a resolved nuclear coupling makes the derivative ambiguous and the operation raises an error. The dense implementation supports up to 256 combined nuclear and orbital rotation variables and requires a monochromatic, time-reversal-symmetric singlet solution. Cost grows quadratically with the number of these variables in addition to the phase quadrature cost.

Use `surface="scc_total"` in `floquet_surface` or `optimize_floquet` to select the periodic SCC action. The field-free-connected SCC modes and the declared density kernel determine the energy, derivatives and inter-geometry branch overlaps. `floquet_branch_overlap(kernel=None)` tracks frozen states. Passing `full_complex` or `real_symmetric` tracks the states of the specified SCC functional. The native numerical interfaces use atomic units. The ASE surface and optimization interfaces use eV and Å.

In local orbital rotation coordinates $z$, stationarity gives $Q_z=0$. Differentiating this equation gives $z_R=-Q_{zz}^{+}Q_{zR}$ on the resolved electronic subspace. The relaxed nuclear force constant matrix is $Q_{RR}-Q_{Rz}Q_{zz}^{+}Q_{zR}$. The implementation checks the remaining electronic linear-system residual and raises an error if a nuclear perturbation has a significant projection on an unresolved null mode. A finite-difference force constant matrix appears only in the independent verification.

For H₂ at (0,0,0) and (0.23,0.34,1.4) bohr, ω=0.12, field=0.01, polarization (1,2,3), M=4 and 25 time samples, both SCC action surfaces were independently reconverged on either side of every nuclear coordinate. Central differences of the actions test each force, and central differences of the independently evaluated analytic gradients test each Hessian column. Four displacements (0.016, 0.008, 0.004 and 0.002 bohr) gave a fitted order between 1.9 and 2.1 with R² above 0.99 for all 84 entries. Maximum extrapolated errors for the full-complex kernel were 3.59e−11 Eh/bohr and 4.54e−11 Eh/bohr². The real-symmetric kernel gave 3.60e−11 Eh/bohr and 4.54e−11 Eh/bohr². [All component values and fits](../validation/floquet/scc-hessian.csv)

The four occupied orbitals of water exercise orbital relaxation and a changing multi-orbital oxygen basis. At ω=0.12, field=0.0003, polarization (1,2,3), M=2 and 13 phase samples, the same four-step protocol covered all nine nuclear gradients and all 81 Hessian entries for each density kernel. The largest gradient and Hessian errors were 3.89e−11 Eh/bohr and 1.67e−11 Eh/bohr² for the full-complex kernel, and 3.01e−11 Eh/bohr and 1.69e−11 Eh/bohr² for the real-symmetric kernel. The largest orbital-response linear equation residuals were 4.22e−15 and 2.89e−15, respectively. Both electronic response systems had zero nullity. Of 90 components per model, 49 full-complex and 50 real-symmetric components showed order 2±0.1 with R²>0.99. The table records the absolute error and the fitted order wherever resolvable for every component. [Water component values and fits](../validation/floquet/water-hessian.csv)

In the ASE tests, the first H and both transverse coordinates of the second H were fixed. The field polarized along the bond had ω=0.13. Both optimized structures passed an independent four-step check of the force and curvature from the scalar energy at the final geometry.

| Surface | Field (a.u.) | Initial and final H–H distance (Å) | Accepted steps | Final free-coordinate force (eV/Å) | Curvature (eV/Å²) | Minimum occupied overlap |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Frozen total | 0.006 | 0.8996013 → 0.7332391 | 6 | 1.67e−5 | 28.64985 | 0.999448 |
| Full-complex SCC action | 0.001 | 0.8300000 → 0.7330788 | 4 | 8.51e−4 | 28.72028 | 0.999469 |

At the initial SCC optimization geometry, M=2 gave an off-grid equation residual of 2.00e−8 Eh and an electron-count error of 4.38e−8. M=3 reduced these values to 2.55e−11 and 3.68e−11. The optimizer used M=3 and 15 phase samples. The finite molecular examples test numerical consistency within the defined surfaces.

For water at 0.12 Hartree, 13 polarizations, amplitudes 0.016, 0.008, 0.004 and 0.002, photon cutoff 5 and 25 collocation points give the following maximum absolute differences. Each row includes every output direction and every independent permutation of identical input frequencies. The independent Liouville calculation differentiates the production Fock functional with phase-resolved density probes, solves its linearized density equation at the first three harmonics, and contracts each solution with the molecular dipoles. The frequency-domain TD values come from the separate perturbative response implementation.

| Density kernel | Observable | Components | Floquet vs. Liouville (a.u.) | Floquet vs. conventional TD (a.u.) |
| --- | --- | ---: | ---: | ---: |
| Full complex | α | 9 | 2.16e−9 | 8.68e−3 |
| Full complex | SHG β | 18 | 3.74e−8 | 6.07e−2 |
| Full complex | THG γ | 30 | 2.47e−5 | 4.53e−1 |
| Real symmetric | α | 9 | 1.72e−9 | 1.72e−9 |
| Real symmetric | SHG β | 18 | 1.91e−8 | 1.91e−8 |
| Real symmetric | THG γ | 30 | 1.74e−5 | 1.76e−5 |

The largest full-complex TD differences occur in αxx, βxxz and γxxzz. Across the scans the largest off-grid equation residual was 1.15e−9 Hartree and the largest electron-count error was 3.21e−9. The component table preserves the four estimates, extrapolation, separate reference values, fitted order, prefactor and R². Only 16 of 17 resolved full-complex responses and 14 of 17 resolved real-symmetric responses exhibit a fitted power within 0.2 of two with R² above 0.99. Symmetry-forbidden components and numerical floors should be assessed using their absolute errors. [Raw amplitudes](../validation/floquet/scc-rays.csv) and [component comparison](../validation/floquet/scc-components.csv)

The optional `rt_steps` independently evolves the reported initial periodic determinant for one period with a self-consistent exponential-midpoint integrator. The returned `rt_harmonics`, density-recurrence error and maximum dipole-harmonic error compare this initial-value trajectory against the Floquet solution. A periodic fixed point need not be unique, dynamically stable under arbitrary perturbations or reachable by every pulse. The SCC solver holds nuclei and basis functions fixed and uses coherent closed-system dynamics. The separate frozen-Hamiltonian `floquet_dynamics` operation also accepts an explicit ground-state reset time and a field-free MO pure-dephasing time. These phenomenological channels preserve particle number and require user-specified time scales.

The g-xTB minimal valence basis limits physical predictions for strong fields, diffuse Rydberg states, ionization and continuum electrons. A periodic electric field alone does not establish that the SCC density of a prepared state has the same period. Periodic crystals require a Berry-phase or equivalent gauge-consistent coupling.

## Equations and primary sources

| Implemented quantity | Literature basis and project-specific derivation |
| --- | --- |
| Ground-state energy and field-free Fock operator | Froitzheim, Müller, Hansen and Grimme define the molecular g-xTB energy and parameterization. This project evaluates a periodic action with two explicit adiabatic density extensions. The model paper concerns the field-free method. [Froitzheim et al., ChemRxiv 2025](https://doi.org/10.26434/chemrxiv-2025-bjxvt) |
| Quasienergies, photon replicas and multiphoton resonances | Shirley develops the Fourier-matrix treatment of a periodic Hamiltonian. Sambe defines the time-averaged inner product and quasienergy operator. In the present convention a Fourier basis function exp(inωt) gives +nωS. The single-tone matrix element is AW exp(±iφ)/2. The commensurate multitone code adds one such block per harmonic. [Shirley, Phys. Rev. 138, B979 (1965)](https://doi.org/10.1103/PhysRev.138.B979) · [Sambe, Phys. Rev. A 7, 2203 (1973)](https://doi.org/10.1103/PhysRevA.7.2203) |
| Stationary versus prepared optical excitation | The coherent two-level benchmark uses Rabi's analytic population oscillations in the weak near-resonant limit. Actual real-time trajectories use exponential-midpoint propagation and can start in a specified determinant. Reset and dephasing times are optional phenomenological inputs. [Rabi, Phys. Rev. 51, 652 (1937)](https://doi.org/10.1103/PhysRev.51.652) · [Castro, Marques and Rubio, J. Chem. Phys. 121, 3425 (2004)](https://doi.org/10.1063/1.1774980) |
| Harmonics and optical susceptibilities | Orr and Ward derive molecular nonlinear polarization by perturbation theory. Alliati and Grüning compare independent-particle Floquet and real-time nonlinear optics for extended systems using dynamical Berry phases. Here the molecular observable is the length-gauge dipole. The factors of 2, 8 and 48 for the linear, SHG and THG derivatives follow by expanding the two Fourier coefficients of a cosine and including Taylor factorials. The g-xTB Liouville recurrence and its phase-probed density derivatives are independent project checks. [Orr and Ward, Mol. Phys. 20, 513 (1971)](https://doi.org/10.1080/00268977100100481) · [Alliati and Grüning, Electron. Struct. 5, 017001 (2023)](https://doi.org/10.1088/2516-1075/acbc5e) |
| Self-consistency and periodicity | Kapoor, Ruggenthaler and Bauer show that a prepared interacting system can have an effective potential with frequencies outside the driving period. Here the SCC fixed point is a selected periodic solution. The off-grid residual and independently propagated density test that solution under the chosen g-xTB model. [Kapoor et al., Phys. Rev. A 87, 042521 (2013)](https://doi.org/10.1103/PhysRevA.87.042521) |
| Forces and Hessians | Pulay derives forces in a moving atomic basis. Gerratt and Mills derive self-consistent orbital response for analytic force constants. For the present periodic action the metric multiplier is obtained by applying the photon derivative to the occupied modes. Its relaxed Hessian follows by eliminating the Sambe orbital rotations from the second variation. The time-odd exchange term is differentiated by exact polarization of the production energy in Im(P) and S. The frozen optical derivatives differentiate the molecular density recurrence in the moving basis. These Floquet–g-xTB formulas are project derivations. [Pulay, Mol. Phys. 17, 197 (1969)](https://doi.org/10.1080/00268976900100941) · [Gerratt and Mills, J. Chem. Phys. 49, 1719 (1968)](https://doi.org/10.1063/1.1670299) |
| Branch overlaps and optimization | Gilbert, Besley and Gill use maximum orbital overlap to follow an SCF solution. Kuhn gives the optimal one-to-one assignment algorithm. Björck and Golub derive subspace principal angles from singular values. This implementation evaluates cross-geometry AO overlaps, tests independent photon translations and checks the whitened occupied subspaces at every accepted nuclear step. The illuminated molecular surfaces, physical overlap thresholds and step acceptance criteria are project choices. [Gilbert et al., J. Phys. Chem. A 112, 13164 (2008)](https://doi.org/10.1021/jp801738f) · [Kuhn, Nav. Res. Logist. Q. 2, 83 (1955)](https://doi.org/10.1002/nav.3800020109) · [Björck and Golub, Math. Comp. 27, 579 (1973)](https://doi.org/10.1090/S0025-5718-1973-0348991-3) |

The native bindings use the keyword and positional signature rules of PyO3 0.23.5. ASE uses eV and Å for physical structure data. The public surface functions convert gradients, Hessians and optimized geometries using these units. The field arguments remain in atomic units on both interfaces. [PyO3 0.23.5 signatures](https://pyo3.rs/v0.23.5/function/signature) · [ASE units](https://docs.ase-lib.org/ase/units.html) · [Larsen et al., J. Phys. Condens. Matter 29, 273002 (2017)](https://doi.org/10.1088/1361-648X/aa680e)

The reported numbers above come from this repository's molecular calculations and synthetic checks. The source articles supply the indicated theoretical ingredients.
