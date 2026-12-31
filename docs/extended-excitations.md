# Self-consistent augmented-space excitations

The augmented g-xTB/HF model relaxes the occupied orbitals in a space that
contains the parent q-vSZP span and extra even-tempered Gaussian functions.
It uses the base g-xTB parameters, the scalar core partition shared with
the ionic attachment calculation, and explicit first-principles kinetic,
attraction and electron repulsion integrals. All calculations use a fixed
nuclear geometry.

## Energy and response

The generated parent SCF fixes the geometry-dependent q-vSZP contractions.
Let `Pσ` be the active spin density in an orthonormal basis. The first
block spans the parent Gaussian functions after projection off the frozen
core. The remaining block spans the independent added Gaussian directions
orthogonal to both the parent and the core. `Q₀` selects the parent block.
`R` maps those coordinates into the original g-xTB AO metric with its
symmetric inverse overlap square root. It satisfies `Rᵀ S_gx R = Q₀`.
Write `Pσ⁰ = Q₀ Pσ Q₀`, and let `C_f` be the fixed occupied
core density for either spin. The energy at fixed geometry is

```text
E(Pα,Pβ) = E_gx(R Pα Rᵀ, R Pβ Rᵀ)
         + E_HF(Pα+C_f, Pβ+C_f)
         − E_HF(Pα⁰+C_f, Pβ⁰+C_f).
```

The HF terms use the same physical AO basis, nuclear/ECP attraction and
frozen core. They evaluate the projected density at its actual trace. They
use exact one- and two-electron Gaussian integrals, with `J[Pα + Pβ]`
and `−K[Pσ]`. For the original subspace, the HF terms cancel identically
at every density. In the augmented space the difference supplies the
first-principles couplings to and between the added directions. The
reference's geometry-only energy offset is fixed by the parent result.
This is a project-specific density projection inspired by subtractive
energy models. The physical AO overlap and g-xTB overlap are transported
separately to their orthonormal coordinates. [Roothaan RHF](https://doi.org/10.1103/RevModPhys.23.69), [Svensson et al. ONIOM](https://doi.org/10.1021/jp962071j).

The first derivative of this energy supplies the self-consistent Fock
operators. The coupled analytic density kernel combines the fixed-basis
g-xTB charge and spin response with the linear Coulomb and exchange response
of the HF difference. The g-xTB contribution acts on the symmetric
density according to its standard TD convention. The full HF exchange
acts on a one-sided transition density, so its symmetric and antisymmetric
responses can differ.

TDA diagonalizes the `A` block. Full RPA solves both resonant and
antiresonant blocks,

```text
A X + B Y = ω X
B X + A Y = −ω Y
XᵀX − YᵀY = I.
```

For stable states, with `A−B = L Lᵀ`, diagonalizing `Lᵀ (A+B) L`
gives the squared RPA frequencies. The coupled
residual is evaluated in the original `X,Y` equations. Real negative
curvatures or singular modes give an error. A restricted reference returns
singlet states. An unrestricted reference includes both spin-preserving
particle–hole blocks and couples them through the spin-dependent kernel.
[Thouless stability and RPA](https://doi.org/10.1016/0029-5582(61)90364-9),
[Hirata and Head-Gordon TDA](https://doi.org/10.1016/S0009-2614(99)01149-5).

The effective electric dipole is the physical electronic length-gauge
operator in the full frozen-core-orthogonal space. The transition moment
contracts the dipole with `X+Y`, including the `√2` factor for
restricted singlets. The energy `ω` is in hartree, the dipole `μ` is in
`e a₀`, and `f = (2/3) ω (μx² + μy² + μz²)` is dimensionless.
[Olsen and Jørgensen response properties](https://doi.org/10.1063/1.448223).

For water with H atoms at `(±1.432, 0, 1.107)` bohr and O at the origin,
central differences along a dense symmetric density perturbation check
every entry of the analytic Fock response. At steps from 0.002 to
0.00025 the largest absolute energy-slope error was 1.36 × 10⁻¹¹
hartree and the largest Fock-kernel entry error was 3.48 × 10⁻⁹ hartree.
An independent direct two-mode resolvent with noncommuting A and B
agrees with every Cartesian spectral-sum component to 2 × 10⁻¹³ across
four frequencies. The check also exercises a genuine backwards amplitude
and the rejection of an undamped pole.

At that same water geometry, reconverging the variational model at
positive and negative fields independently checks the static RPA tensor.
For fourth-order dipole differences at field steps from 0.002 to 0.00025
atomic units, the largest error over all nine components and all steps
is 7.77 × 10⁻⁷ `e² a₀²/Eh`. The error is 3.92 × 10⁻⁷ at the
0.0005 atomic-unit step used in the regression. The fixed contractions
and the physical length-gauge dipole match those of the RPA calculation.

## Usage and limits

```sh
gxtb-rs excited H2.xyz --extended-rpa 8 --ionic-shells 1 --ionic-exponent 0.12
gxtb-rs excited H2.xyz --extended-tda 8 --ionic-shells 1 --ionic-exponent 0.12
```

```python
from gxtb_rs import extended_excitations

result = extended_excitations(
    [1, 1], [[0, 0, -0.7], [0, 0, 0.7]], method="rpa",
    n_states=8, shells=1, largest_exponent=0.12,
)
```

Rust exposes `virtual_orbitals::extended::extended_excitations` and ASE
exposes `GxTB.get_extended_excitations(atoms, ...)`. Python coordinates
are in bohr. ASE accepts angstrom coordinates and also returns the listed
energies and dipoles in atomic units. With RPA,
`ExtendedExcitations::polarizability(frequency_hartree)` gives the
undamped real Cartesian tensor in `e² a₀²/Eh`, formed from every
retained mode irrespective of the output line count. Use frequency zero for
the clamped-nuclei static tensor. Frequencies on an undamped pole give an
error. Python and ASE return `polarizabilities_au` with shape
`(number_of_frequencies, 3, 3)`. Supply `frequencies_hartree=[...]` to
choose the frequencies. RPA defaults to the static tensor and the CLI
prints its three Cartesian rows. [Linear response](https://doi.org/10.1063/1.448223).

The dense integral and response implementation supports isolated gas-phase
systems with integer occupations. Its size is bounded by memory alone. The
packed integrals over `n` AOs take about `n⁴` bytes (17 MB for 64 AOs,
0.27 GB for 128, 4.3 GB for 256), a Hessian keeps one further copy for each
Cartesian coordinate and each worker thread, and RPA adds square matrices
over the occupied–virtual pairs. The estimate is compared with the available
memory before the integrals start, or with a limit of your choice:
`--ionic-memory-limit MIB` on the command line, `memory_limit_mib=` in Python
and ASE, `memory_limit_bytes` in Rust. Where the system does not report the
available memory (Windows and macOS), only your limit applies, and an
allocation that the system refuses ends in an error. `shells=0` gives the g-xTB energy and kernel limit in the parent
space. At 1.4 bohr H₂, the zero-layer TDA and RPA gaps are 0.83481142
and 0.82653269 hartree. The public Rust regression compares both gaps,
length-gauge moments, oscillator strengths and the ground energy with
the standard g-xTB entry points. For atoms with restored semicore, the
physical dipole uses parent orbitals projected off that core. The H–Lr scalar core partition,
restored atomic cores and ECP provenance are described separately.
[Scalar core table](ionic-effective-cores.md).

Gaussian functions follow a fixed exponent sequence `ζ(k) = ζ(0)/ratio^k`
in inverse square bohr. The metric cutoff acts on
the extra directions. Near-degenerate lines are included together if the
requested count crosses their common frequency. These are model excitation
energies. Square-integrable continuum pseudostates and states near an
instability can depend substantially on the basis. The frozen ionic-core
absorption calculation uses the frozen `N−1` ion and an independent
attachment Hamiltonian. Its spectra use different initial and final states.
[Ionic attachment model](ionic-virtual-orbitals.md).

Each state also reports its strongest occupied–virtual component and
the squared norm of the particle-side transition density in the
extra Gaussian directions, divided by the total transition-density norm.
The diagnostic uses `X+Y` and the orthonormal core-projected
basis. It follows diffuse mixing without labelling a state as Rydberg
from its excitation energy alone. Rust and Python use zero-based
orbital indices. The CLI prints those indices starting at one.

The scalar unrestricted path also runs for one-active-electron H, Li, Na,
Fr and Lr¹⁶⁺. With one s/p layer at 0.25 bohr⁻², the lowest TDA and RPA
gaps are respectively 0.53454942 and 0.53454942 hartree for H,
0.18080207 and 0.18036334 for Li, 0.26352209 and 0.26220247 for Na,
and 0.12902725 and 0.12871302 for Fr. The Fr case includes the 78-electron
ECP and eight explicitly frozen semicore electrons. All four atomic
ground residuals are at most 6.6 × 10⁻¹⁰ hartree. Lr¹⁶⁺ uses one
s/p layer at 0.75 bohr⁻² with the standard SCF thresholds. Its lowest
gaps are 0.26555562 and 0.01195584 hartree, with negligible dipole
strength and a ground residual of 6.7 × 10⁻⁸ hartree. The generated
g-xTB parent for that ion exhausted 500 SCF cycles when its density and
residual thresholds were tightened to 10⁻¹⁰. The scalar atomic results
use the same spin-preserving response as the molecular calculations.

## Nuclear derivatives of the augmented energy

The stationary ground gradient differentiates the projected g-xTB energy
and the two Hartree–Fock terms. Both the physical Gaussian frame and the
q-vSZP map move with the nuclei. The diffuse directions are transported in
their core- and parent-orthogonal span, while the parent span retains its
symmetric metric normalization. The analytic derivative contracts the
moving one- and two-electron integrals, including semilocal ECP terms where
present, and the q-vSZP contraction response. The ground Hessian includes
first-order orbital relaxation through the full `A+B` curvature. The
mixed spin-density occupied and virtual diagonal blocks follow from
idempotency. Stationarity cancels the mixed occupied–virtual block in
the ground-energy Hessian.
[Pulay](https://doi.org/10.1080/00268976900100941),
[analytic HF and hybrid Hessians](https://doi.org/10.1080/00268976.2015.1025114).

For TDA or full RPA, write the eigenproblem in its symmetric form
`L v = ω M v` with `vᵀ M v = 1`. The gradient is `vᵀ Lᵃ v`.
The Hessian entry is `vᵀ Lᵃᵇ v + 2 vᵀ Lᵃ vᵇ`. Here `Lᵃᵇ` includes the
relaxed geometry dependence of the Fock and kernel, with mixed
occupied–virtual ground response from differentiated Fock stationarity.
The RPA amplitude term contains the positive- and negative-frequency
states with their corresponding metric signs. For the g-xTB kernel
contraction, the analytic energy Taylor coefficient of order
`[1, 1, 2]` differentiates twice in the nuclei and twice along the
spin-resolved transition density. The physical HF kernel retains its
separate symmetric and antisymmetric density contributions.
[Furche and Ahlrichs](https://doi.org/10.1063/1.1508368),
[Thouless](https://doi.org/10.1016/0029-5582(61)90364-9).

```sh
gxtb-rs excited H2.xyz --extended-ground-gradient --ionic-shells 1 --ionic-max-l 0
gxtb-rs excited H2.xyz --extended-tda-gradient 1 --ionic-shells 1 --ionic-max-l 0
gxtb-rs excited H2.xyz --extended-rpa-hessian 1 --ionic-shells 1 --ionic-max-l 0
```

The other CLI options are `--extended-ground-hessian`,
`--extended-tda-hessian` and `--extended-rpa-gradient`. Use
`extended_energy_gradient` or `extended_energy_hessian` in native Python
and the corresponding `get_` methods in ASE. Set `root=None` for the
ground energy or use a zero-based `root` and `method="tda"` or
`method="rpa"`. The CLI uses one-based root and Cartesian indices.
The output reports the ground derivative and, for a selected root, both
the gap derivative and the derivative of `E_aug + ω` in hartree/bohr or
hartree/bohr². The Hessian includes the raw antisymmetry and the
translational sums for each complete Cartesian output. Rust also
provides `extended_excitation_states` and
`cross_transition_overlaps` for following a state using its
spin-resolved physical transition density across geometries.

The derivative SCF uses energy, density and residual tolerances at
least as tight as 10⁻¹² hartree, 10⁻¹⁰ and 10⁻¹⁰ hartree, respectively.
The derivative equations require a stable integer-occupation reference,
a fixed full-rank augmented metric and an isolated excited root.
The model supports restricted singlets and collinear unrestricted
spin-preserving response. With zero extra shells the HF correction
vanishes and the ordinary parent model remains.

Tilted H₂ at 1.4 bohr along the normalized direction
`(0.31, −0.46, 0.83)`, with one s layer at 0.13 bohr⁻², gives
`E_aug = −1.16330463046335` hartree. The complete gradient of the
ground energy, gap and total matches reconverged four-point differences
at `h = 0.004, 0.002, 0.001, 0.0005` bohr. At `h = 0.001`, the largest
absolute error across the six components and all three energies is
2.78 × 10⁻¹¹ for TDA and 2.74 × 10⁻¹¹ hartree/bohr for RPA.
At zero augmentation the gradients agree with the ordinary molecular
TDA and RPA at the same geometry to within 10⁻⁷ hartree/bohr, and all
36 Hessian entries agree to within 10⁻⁸ hartree/bohr². The ordinary RPA
one-pair regression also checks the response at zero projected
Casida right-hand side, where the orbital-gap and excitation-energy
derivatives still change the paired-amplitude normalization.
For the nonzero basis, the analytic ground Hessian agrees with the
four-point independently reconverged gradient derivatives in all 36
entries to 5.25 × 10⁻¹² hartree/bohr² at `h = 0.001` bohr.
At that step, the largest gap and total Hessian differences are
5.87 × 10⁻¹¹ and 5.66 × 10⁻¹¹ hartree/bohr² for TDA, and
5.88 × 10⁻¹¹ and 5.67 × 10⁻¹¹ hartree/bohr² for RPA. The maximum
permutation defect is 1.14 × 10⁻¹⁵ hartree/bohr² and the largest
translational sum residual is 3.89 × 10⁻¹⁵ hartree/bohr². The minimum
transition overlaps are 0.99997884 and 0.99997876.
[All Cartesian TDA and RPA Hessian comparisons](../validation/oracle/augmented-h2-td-hessian-differences.tsv).

The distorted unrestricted NH₂ reference uses the doublet at
`N = (0.031, −0.023, 0.082)`, `H = (1.522, 0.093, 1.111)` and
`H = (−1.606, 0.155, 0.919)` bohr. With the same one-layer s
basis, the lowest TDA and RPA gaps are 0.18259060225 and
0.14402164780 hartree. An independent physical AO overlap gives
spin-resolved transition charge defects below 1.23 × 10⁻¹⁵ over the
first eight roots. The lowest root has alpha and beta transition
norm fractions 0.00171589 and 0.99828411 in TDA, and 0.00240732 and
0.99759268 in RPA. The full nine Cartesian components of each of the
three analytic gradients agree with independently reconverged
four-point energy differences at `h = 0.001` bohr to 1.05 × 10⁻⁸ and
5.75 × 10⁻⁹ hartree/bohr for TDA and RPA. The minimum transition
overlaps over the displaced geometries are 0.99984659 and 0.99984691.
The nitrogen z,z curvatures of all three energies
agree with reconverged four-point gradient differences at
`h = 0.002` bohr to 1.36 × 10⁻⁹ and 1.44 × 10⁻⁹ hartree/bohr²,
respectively. The minimum tracked overlap is 0.99993045.
At the same geometry with zero added orbitals, the nitrogen z,z
curvatures match the ordinary unrestricted response within
5.4 × 10⁻¹³ hartree/bohr² for TDA and RPA, including the ground,
excitation and total excited-state energy terms.
[All unrestricted NH₂ Cartesian gradient comparisons](../validation/oracle/augmented-nh2-td-gradient-differences.tsv).

For the nonzero augmented basis, independent reconverged scalar
differences cover all 81 NH₂ Cartesian Hessian positions in both methods.
The scalar comparison uses both diagonal and mixed Cartesian corners and
tracks the same root throughout. At the 0.008 bohr Richardson step,
the maximum errors over the ground, gap and total matrices are
1.70 × 10⁻⁶ for TDA and 1.58 × 10⁻⁶ hartree/bohr² for RPA. The minimum
transition overlaps are 0.99974930 and 0.99974973. The raw antisymmetry
is at most 2.36 × 10⁻¹³ hartree/bohr², the largest gap translational sum
residual is 1.16 × 10⁻¹⁴ hartree/bohr², and the largest total-energy
residual is 1.12 × 10⁻¹³ hartree/bohr². The electronic response residual
is 1.35 × 10⁻¹¹. The raw data retain all four step sizes so the
amplification of incomplete electronic stationarity in the smallest
scalar differences is visible.
[All unrestricted NH₂ Cartesian scalar Hessian comparisons](../validation/oracle/augmented-nh2-td-hessian-scalar-differences.tsv).

A second scalar run tightened the energy threshold to 1 × 10⁻¹³ hartree
and the density and residual thresholds to 2 × 10⁻¹². It reduced the
maximum 0.008 bohr errors to 7.70 × 10⁻⁸ for TDA and 7.10 × 10⁻⁸
hartree/bohr² for RPA, both in the total-state energy at Cartesian
position (5, 0) and its transpose, using zero-based indices. The 0.004,
0.002 and 0.001 bohr estimates give larger errors as energy differences
amplify the remaining scalar uncertainty. All corners keep root 0.
[All tightly reconverged NH₂ scalar Hessian comparisons](../validation/oracle/augmented-nh2-td-hessian-tight-scalar-differences.tsv).

## Electric polarizability benchmarks

The following comparisons vary only the number of diffuse s/p layers.
The exponents start at 0.25 bohr⁻² and decrease by a factor of three per
layer. H₂ has a 1.4 bohr bond along z. H₂O has 0.9578 Å O–H distances and
a 104.4776° angle, with the molecular plane xz and the bisector along z.
The sums include every RPA mode. All nine tensor components were compared
in these axes. The largest absolute off-diagonal entry across these runs
is 2.3 × 10⁻¹² atomic units. The final two columns give the diagonal for
the static and 0.1 hartree photon-energy tensors in `e² a₀²/Eh`.

| System | Layers | Static xx, yy, zz | Dynamic xx, yy, zz |
| --- | ---: | --- | --- |
| H₂ | 0 | 0.00000, 0.00000, 3.88354 | 0.00000, 0.00000, 3.94123 |
| H₂ | 1 | 5.02220, 5.02220, 7.23605 | 5.20416, 5.20416, 7.57199 |
| H₂ | 2 | 6.82347, 6.82347, 8.57203 | 7.48709, 7.48709, 9.32824 |
| H₂ | 3 | 6.46434, 6.46434, 8.42155 | 7.06354, 7.06354, 9.14536 |
| H₂O | 0 | 4.93350, 0.02781, 2.27441 | 4.99899, 0.02847, 2.29828 |
| H₂O | 1 | 9.61106, 4.00535, 8.12645 | 9.85445, 4.06292, 8.30013 |
| H₂O | 2 | 10.92392, 8.00344, 9.94629 | 11.39263, 8.48745, 10.44468 |

The accurate fixed-nuclei H₂ static reference is `(4.578, 4.578, 6.380)`.
The static tensor Frobenius error decreases from 6.939 to 1.062 with one
extra layer and rises to 3.859 and 3.359 with two and three. An independent
aug-cc-pVTZ full configuration-interaction calculation solves the two
shifted Hamiltonian resolvents in the two-electron determinant space.
It gives `(4.60234, 4.60234, 6.40104)` at zero frequency and
`(4.75436, 4.75436, 6.65600)` at 0.1 hartree. Its maximum Cartesian solve
residual is 6.7 × 10⁻¹². The 0.1 hartree tensor errors against that FCI basis
reference are 7.251, 1.115, 4.699 and 4.106 for zero through three layers.
The water static reference is `(9.874, 9.223, 9.520)` in the axes used here.
The static water error decreases from 12.707 to 5.407 and then 1.665. Water
at 0.1 hartree is a model prediction at the same geometry.
[Kolos and Wolniewicz H₂](https://doi.org/10.1063/1.1840870),
[Lao et al. H₂O](https://doi.org/10.1063/1.5051458).

A rigid water rotation with rotation vector `(0.3, −0.4, 0.6)` radians
gives nonzero off-diagonal entries with one diffuse layer. The maximum
absolute component differences from `R α Rᵀ` are 6.08 × 10⁻¹³ at zero
frequency and 6.54 × 10⁻¹³ at 0.1 hartree. The rotated tensors are

| Frequency (Eh) | First row | Second row | Third row |
| ---: | --- | --- | --- |
| 0.0 | 7.49517, 2.47788, 0.88396 | 2.47788, 5.92663, −0.18631 | 0.88396, −0.18631, 8.32106 |
| 0.1 | 7.66687, 2.55785, 0.91823 | 2.55785, 6.04486, −0.18555 | 0.91823, −0.18555, 8.50577 |

## Planar ethylene and the ionic-core force expression

The ethylene input is the authors' all-electron CC3/aug-cc-pVTZ planar
geometry in the QUEST database. The C=C distance is 1.33380738 Å. The
plane is yz and the C=C bond lies along y in this file. Table 7 of the
oscillator-strength benchmark gives complete-basis estimates of
7.42 ± 0.02 eV and 0.076 ± 0.001 for the lowest π→3s Rydberg transition,
and 7.90 ± 0.01 eV and 0.338 ± 0.005 for π→π*. They carry different
symmetries at planarity and have respectively perpendicular-to-plane and
parallel-to-bond polarization. [Geometry](https://github.com/pfloos/QUESTDB/blob/main/geometries/xyz/ethylene.xyz),
[spectral benchmark](https://doi.org/10.1021/acs.jctc.0c01111).

For both models the diffuse sweep uses one s Gaussian per site per
layer, starting at 0.08 bohr⁻² and decreasing the exponent by a factor of
three at each layer. The frozen-ion calculation follows the lowest
out-of-plane bright determinant. An independent Gaussian integral and
determinant-cofactor contraction reproduces the first two rows within
2 × 10⁻¹² in hartree or dimensionless strength. The independent calculation
gives 9.134688, 7.305050, 7.246843 and 7.246094 eV in layers one to four.
The oscillator strengths are 0.00062984, 0.02460672, 0.02241347 and
0.02242433. Layers three to four shift the energy by −0.000749 eV and
increase the oscillator strength by 0.00001086. The resulting low band
has 0.174 eV lower energy and 0.054 smaller oscillator strength than the
complete-basis coupled-cluster estimate.

The augmented response identifies the π→3s candidate by its out-of-plane
dipole, dominant π hole and diffuse particle weight. With one layer the
candidate has 0.699 diffuse particle weight in TDA and 0.664 in RPA. At
three layers those weights reach 0.899 and 0.874.

| s layers | TDA π→3s energy (eV) | TDA f | RPA π→3s energy (eV) | RPA f |
| --- | ---: | ---: | ---: | ---: |
| 1 | 7.78294 | 0.00130454 | 7.71700 | 0.00057211 |
| 2 | 6.81634 | 0.03485348 | 6.78254 | 0.02926196 |
| 3 | 6.77535 | 0.03330036 | 6.74384 | 0.02808411 |

The following rows track the valence branch by its bond polarization
and leading π→π* pair. The weights are the fraction of the full `X+Y`
particle norm in the extra Gaussian directions.

| s layers | TDA π→π* energy (eV) | TDA f | TDA diffuse weight | RPA π→π* energy (eV) | RPA f | RPA diffuse weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 11.58434 | 0.77669 | 0.000 | 11.23710 | 0.74805 | 0.000 |
| 1 | 11.63020 | 0.07304 | 0.303 | 11.28293 | 0.04937 | 0.291 |
| 2 | 10.59876 | 0.51390 | 0.349 | 10.27721 | 0.46525 | 0.323 |
| 3 | 10.76168 | 0.46975 | 0.419 | 10.44702 | 0.45757 | 0.321 |

The leading pair weights are 0.971 and 0.947 without augmentation
and 0.555 and 0.632 at three layers, for TDA and RPA respectively.
The bond-polarized 7.73547 eV RPA root at three layers has diffuse
particle weight 0.888 and a leading HOMO−1 hole. The models reproduce
the orthogonal polarization directions at planarity. The augmented-space
s-layer sweep leaves substantial errors in both the energies and
intensities of the target states.

For a nondegenerate parent-constrained ionic attachment orbital, write the
stationary equation as `Fc − εSc = G λ`, with `cᵀSc = 1` and `Gᵀc = 0`.
The columns of `G` enforce orthogonality to occupied ionic orbitals and to
the actual parent determinant. Differentiation along the symmetric C=C
stretch then gives

```text
ΔE′     = E′_ion − E′_parent + ε′
ε′      = cᵀ (F′ − ε S′) c − 2 cᵀ G′ λ
F′_σ    = h′ + J′[Dα+Dβ] − K′[Dσ]
               + J[D′α+D′β] − K[D′σ]
```

Here the primes on the integral operators act at fixed density. The other
terms require the relaxed ionic density response, including the basis
contraction response. The derivative of the parent constraint also uses
the relaxed parent orbitals and the neutral-to-ion overlap derivative.
Tracking states by the determinant overlap between independently
reconverged displacements resolves the finite-difference comparison when
energy ordering changes. The analytic evaluator transports both
occupied spin densities and the parent determinant through the physical
Gaussian metric. The output includes the separate parent, ion, attachment,
absolute final-state and excitation gradients in hartree/bohr.
[Pulay basis derivatives](https://doi.org/10.1080/00268976900100941),
[nonorthogonal determinant matrix elements](https://doi.org/10.1063/5.0045442).

```sh
gxtb-rs excited H2.xyz --ionic-parent-gradient 1 --ionic-shells 2 --ionic-max-l 0
gxtb-rs excited H2.xyz --ionic-attachment-gradient 1 --ionic-shells 2 --ionic-max-l 0
```

The native `ionic_energy_gradient` and ASE `get_ionic_energy_gradient`
use zero-based `root` and `coordinates` indices. Choose the parent
determinant constraint with `parent_orthogonal=True`. With no coordinate
selection the five gradient vectors have length `3N`, in atom-major
`x, y, z` order. An isolated root and a fixed full-rank projected basis
are required. The Rust entry point is
`virtual_orbitals::derivatives::ionic_energy_gradient`.

For H₂ at 1.4 bohr along the normalized direction `(0.31, −0.46, 0.83)`,
both gradient branches were compared against the independently
reconverged scalar spectra. Two additional s layers start at
0.25 bohr⁻² with ratio three. The four-point checks use atom-centred
displacements with `h = 0.004, 0.002, 0.001, 0.0005` bohr and include all
six Cartesian components of every energy. At `h = 0.001`, the largest
errors in the attachment and parent-orthogonal branches are 1.10 × 10⁻¹²
and 2.82 × 10⁻¹² hartree/bohr, respectively. The whole-determinant overlap
selects the parent-orthogonal root at each displacement.

The derivative comparison uses the four-layer x-polarized determinant.
Both carbons move by half the C=C displacement in opposite directions
and the H coordinates stay fixed. Each point independently reconverges
both the neutral parent and the ion. The independent reference uses
whole-determinant overlaps and evaluates symmetric fourth-order
differences from `±h` and `±2h`. Derivatives are in hartree/bohr.

| h (bohr) | Excitation slope | Attachment slope | ΔSCF slope | Minimum overlap |
| --- | ---: | ---: | ---: | ---: |
| 0.01000 | −0.08888995169 | 0.00113927282 | −0.09002922452 | 0.997649424 |
| 0.00500 | −0.08888995160 | 0.00113927286 | −0.09002922447 | 0.999411604 |
| 0.00250 | −0.08888995132 | 0.00113927277 | −0.09002922410 | 0.999852854 |
| 0.00125 | −0.08888995234 | 0.00113927233 | −0.09002922467 | 0.999963211 |

The analytic C=C excitation slope is −0.0888899515831 hartree/bohr.
The attachment eigenvalue and ionization contributions are
+0.00113927283874 and −0.0900292244219 hartree/bohr, respectively.
Inversion symmetry makes the positive carbon’s y component equal to
the symmetric C=C derivative with fixed hydrogens. The excitation and
attachment slopes agree with the independent `h = 0.01` bohr calculation
to 1.11 × 10⁻¹⁰ and 1.56 × 10⁻¹¹ hartree/bohr, respectively. The relative
density-response residual is 5.83 × 10⁻¹¹. The highly twisted geometry
and conical intersection involve a separate multireference problem.
[Twisted ethylene comparison](https://pmc.ncbi.nlm.nih.gov/articles/PMC11209946/).

### Cartesian Hessians of the frozen-ion surfaces

Differentiate the AO idempotency and stationarity equations, `PSP=P`
and `FPS=SPF`, for each spin. The mixed occupied–occupied and
virtual–virtual density blocks follow from idempotency. The mixed
occupied–virtual block uses the same coupled response operator as the
first-order density. Its source includes the mixed frozen Fock, both
mixed geometry–density kernel contractions, and the density derivative
of the kernel. The physical Gaussian orbitals then use the first and
second derivatives of the inverse square root of their moving Gram
metric. Two differentiations of the constrained eigenproblem include
the orbital and multiplier derivatives and the mixed parent determinant
cofactor. The analytic neutral and ionic reference Hessians enter
`H_final = H_ion + H_ε` and `H_excitation = H_final − H_parent`.
[Roothaan Hartree–Fock](https://doi.org/10.1103/RevModPhys.23.69),
[Pulay basis derivatives](https://doi.org/10.1080/00268976900100941).

```sh
gxtb-rs excited H2.xyz --ionic-parent-hessian 1 --ionic-shells 2 --ionic-max-l 0
gxtb-rs excited H2.xyz --ionic-attachment-hessian 1 --ionic-shells 2 --ionic-max-l 0
```

The Rust and native Python entry points are `ionic_energy_hessian`.
The ASE getter is `get_ionic_energy_hessian`. The root selection and
coordinate ordering follow the gradient. The CLI prints one-based
Cartesian row and column indices. All five Cartesian matrices use
hartree/bohr². The output also reports the absolute maximum
antisymmetry before averaging the two derivative orders and the
acoustic sum residual of the excitation matrix when the complete
coordinate list is requested in its standard order. No acoustic sum
constraint is imposed.

For the tilted H₂ geometry above, reconverging at each Cartesian
displacement and differencing the gradients with four points gives
the following maximum absolute errors across all 36 components of
each of the five energy Hessians. Parent-orthogonal roots are followed
by whole-determinant overlap at each displaced geometry.

| h (bohr) | Attachment-branch maximum (hartree/bohr²) | Parent-orthogonal branch maximum (hartree/bohr²) |
| ---: | ---: | ---: |
| 0.0040 | 2.28 × 10⁻⁹ | 1.79 × 10⁻⁹ |
| 0.0020 | 1.43 × 10⁻¹⁰ | 1.12 × 10⁻¹⁰ |
| 0.0010 | 9.10 × 10⁻¹² | 7.20 × 10⁻¹² |
| 0.0005 | 1.22 × 10⁻¹² | 3.39 × 10⁻¹² |

Both antisymmetry and acoustic sum residual are below 1.45 × 10⁻¹⁵
hartree/bohr². A second check uses only reconverged scalar electronic
energies, independent of the gradient evaluator. Off-diagonal
components use the four mixed Cartesian corners and diagonal
components use three-point energy curvature. Richardson comparisons
at the same four step sizes give both-branch maxima of
1.21 × 10⁻⁸, 1.41 × 10⁻⁹, 1.06 × 10⁻⁸ and 3.47 × 10⁻⁸
hartree/bohr². At 0.002 bohr, the largest attachment-branch error is
7.03 × 10⁻¹⁰ at zero-based entry (5, 2) of the excitation Hessian.
The largest parent-orthogonal error is 1.41 × 10⁻⁹ at (2, 2) of the
excitation Hessian. The scalar differences become sensitive to
energy cancellation at the smallest steps. The physical MO overlap
and the whole-determinant overlap select the two branches, respectively.
[All scalar-difference components](../validation/oracle/ionic-h2-hessian-scalar-differences.tsv).

The published planar QUEST ethylene geometry also has a complete
independent scalar reference for the four-layer π→3s branch. Each
Cartesian displacement reconverges the neutral and ionic SCF and
rebuilds the physical Gaussian attachment operator. An independently
evaluated cross-geometry Gaussian overlap tracks attachment root 1
by its MO and parent-orthogonal root 0 by its whole determinant,
using zero-based root indices. The minimum overlaps at the reported
Richardson steps of 0.010, 0.005, 0.0025 and 0.00125 bohr are
0.9999907507, 0.9999976871, 0.9999994217 and 0.9999998554 for the
attachment root, and 0.9975955432, 0.9993981100, 0.9998494788 and
0.9999623666 for the parent-orthogonal root. Each Richardson estimate
uses that step and twice that step. The table records 12,960 values
covering both branches, all five energy terms and all 324 Cartesian
positions. The independent scalar reference is available for direct
comparison with the analytic gradients and Hessians.
[All planar ethylene scalar Hessian references](../validation/oracle/ionic-ethylene-hessian-scalar-reference.tsv).

The four carbon `y`–`y` Cartesian entries give the symmetric C=C
curvatures 0.689840913032175 for the neutral, 0.753951444646915 for
the ion, −0.00150708324439 for the attachment orbital,
0.75244436140252 for the final state and 0.06260344837035 for the
excitation, in hartree/bohr². Both branches give these curvatures to
the displayed precision. At the 0.010 bohr scalar Richardson step,
the maximum error over the four Cartesian entries and all five terms
is 3.39 × 10⁻⁸ hartree/bohr² in the attachment branch's off-diagonal
final-state curvature and 4.25 × 10⁻⁸ hartree/bohr² in the first carbon's
parent-orthogonal attachment diagonal. The excitation's symmetric C=C
curvature errors at that step are 8.87 × 10⁻⁹ and 1.66 × 10⁻⁸
hartree/bohr². The response residuals are below 6.73 × 10⁻¹¹ and the
raw parent-orthogonal antisymmetry is 1.70 × 10⁻¹² hartree/bohr².
[Both branches of the carbon-axis comparison](../validation/oracle/ionic-ethylene-cc-hessian-differences.tsv).

A tilted NaH calculation at 3.56 bohr with one additional
s layer at 0.1 bohr⁻² also checked the first derivative of the sodium
ECP. The largest error across all six gradient components and four
steps is 1.06 × 10⁻¹⁰ hartree/bohr. The attachment eigenvalue derivative,
which contains the explicit ECP contribution, agrees to
1.29 × 10⁻¹² hartree/bohr.

The internal Coulomb recurrence reaches Hermite order 14 in a twice
differentiated quartet of f functions. For six displaced spherical
`(ff|ff)` components tested against independently differenced
Gaussian integrals, the largest first and mixed derivative differences
are 2.01 × 10⁻¹³ hartree/bohr and 1.21 × 10⁻¹⁰ hartree/bohr².
This comparison uses four noncoincident centers and different
Cartesian velocities for every center. Its independent integral
evaluation uses PySCF only as an offline oracle.
[McMurchie and Davidson](https://doi.org/10.1016/0021-9991(78)90092-X).

## Magnetic shielding

At the same H₂ and H₂O geometries as the polarizability comparison, the
original q-vSZP basis with `LondonPhasePlusTmag` gives the following
shielding tensor entries in ppm. The axes use `σᵢⱼ = ∂²E/∂Bᵢ∂mⱼ`.
Entries consistent with zero below 1.1 × 10⁻¹² ppm are printed as zero.

| Nucleus | xx | xy | xz | yx | yy | yz | zx | zy | zz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H in H₂, either site | 22.40010 | 0 | 0 | 0 | 22.40010 | 0 | 0 | 0 | 27.30766 |
| O in H₂O | −196.97247 | 0 | 0 | 0 | −320.65467 | 0 | 0 | 0 | −423.68046 |
| H at positive x in H₂O | 39.37490 | 0 | −2.79917 | 0 | 26.31805 | 0 | −0.62861 | 0 | 31.56788 |
| H at negative x in H₂O | 39.37490 | 0 | 2.79917 | 0 | 26.31805 | 0 | 0.62861 | 0 | 31.56788 |

Moving each molecule by `(3, −2, 4)` bohr relative to the fixed
computational origin changes at most 2.2 × 10⁻¹⁴ ppm in H₂ and
2.6 × 10⁻¹² ppm in H₂O over all nuclei and components. These are the
original valence-basis model values. The explicitly correlated
fixed-nuclei H₂ reference at 1.40 bohr gives the diagonal
`(26.2737, 26.2737, 27.8943)` ppm and vanishing off-diagonal entries.
The original H₂ model differs by 5.5094 ppm in tensor Frobenius norm.
[Komasa, Rychlewski and Raynes](https://doi.org/10.1016/0009-2614(95)00201-E).

An augmented shielding prediction requires the mixed derivative of the
same energy with respect to a homogeneous magnetic field and a nuclear
magnetic moment. The existing original-basis shielding code provides
paramagnetic and diamagnetic one-electron integrals and its own London
overlap response. Extending that calculation requires London derivatives
of the HF four-centre integrals, transport of the frozen-core and parent
projectors through the moving metric, and the coupled imaginary response.
The field-free extended model supplies no shielding tensor. A comparison
of augmented and original-basis shielding therefore remains pending.
[Ramsey shielding](https://doi.org/10.1103/PhysRev.78.699),
[Ditchfield gauge-including orbitals](https://doi.org/10.1080/00268977400100711).
