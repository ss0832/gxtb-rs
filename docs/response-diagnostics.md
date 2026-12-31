# Response diagnostics

Run `gxtb-rs --response-diagnostic REQUEST.toml` to obtain a TOML report.
The native Python function `gxtb_rs.response_diagnostic(request)` takes the same
TOML text and returns a dictionary. ASE exposes it as
`GxTB.get_response_diagnostic(request)`. The request supplies the complete
model, including its geometry and numerical settings. All three surfaces
retain the units named in the schema.

## Occupation response

```toml
kind = "occupation"
kt_hartree = 0.03
delta_kt_hartree = 0.007
ensemble = { type = "canonical" }

[[channels]]
chemical_potential_hartree = 0.004
f_max = 2.0

[[channels.points]]
weight = 1.0
energies_hartree = [-0.08, -0.012, 0.031, 0.14]
delta_energies_hartree = [0.013, -0.008, 0.024, 0.005]
```

The result carries `delta_mu_hartree` and `delta_particles` per channel,
`fermi_dos_inverse_hartree` per channel, and `delta_f[channel][k][band]` in
electrons. Weights are positive and sum to one in each channel. Use
`f_max = 2.0` for a spin-degenerate spatial band or `1.0` for a spin orbital.
The canonical constraint conserves their total population and requires a
common reference chemical potential. `type = "fixed-channel-populations"`
conserves each separately. For a grand-canonical derivative use
`ensemble = { type = "grand-canonical", delta_mu_hartree = [...] }`.
Band shifts must already include any induced Fock and metric terms of the
chosen model. This equilibrium derivative follows the finite-temperature
ensemble formalism. [Mermin (1965)](https://doi.org/10.1103/PhysRev.137.A1441)

## Bare spectral and screened density

```toml
kind = "spectral"
constraint = "fixed-chemical-potential"
source_hartree = [[[0.03, 0.0], [0.2, -0.07]], [[0.1, 0.08], [-0.02, 0.0]]]
frequency = { type = "retarded", omega_hartree = 0.18, eta_hartree = 0.04 }
reference = { type = "integer", energies_hartree = [-0.2, 0.3], occupations = [1.0, 0.0], f_max = 1.0 }
```

The matrix layout is `[bra][ket][real or imaginary]`. The density response
is dimensionless and uses an orthonormal band basis. The source enters as
`H + lambda V`, with the time dependence `exp(-i omega t)`.
Options for `frequency` also include `{ type = "static" }` and
`{ type = "matsubara", index = 1, kt_hartree = 0.03 }`. An integer reference
takes supplied occupations. A thermal reference takes
`type = "thermal"`, `energies_hartree`, `kt_hartree`,
`chemical_potential_hartree` and `f_max`. Matsubara requires the same
temperature as a thermal reference. `constraint = "fixed-number"` applies the
chemical-potential correction in the uniform isothermal response.

Use the optional `[pair]` table with `transfer_fractional = [q1, q2, q3]` and
`bra_energies_hartree` to obtain a block between different band windows. For
integer filling also supply `bra_occupations`. Rows belong to `k+q` and columns
to `k`. The rectangular result is a single transfer block. Summing over a
Brillouin zone or reconstructing an observable requires the corresponding
weights and vertices. The denominator and occupation difference follow the
independent-particle spectral representation.
[Adler (1962)](https://doi.org/10.1103/PhysRev.126.413),
[Wiser (1963)](https://doi.org/10.1103/PhysRev.129.62)

Use `kind = "screened"` with the same inputs plus `kernel_hartree` to solve
`(I - chi0 K) delta_density = chi0 source`. For an `m` by `n` source, the
kernel is an `m*n` by `m*n` matrix of complex pairs, with both matrix indices
formed as `bra*n+ket`. It maps a dimensionless density change to an induced
one-electron potential in Hartree. Optional `[solver]` keys are `restart`,
`max_iterations` and `tolerance`. The report gives the true relative residual,
the convergence status, iteration and operator counts, and warnings.
The model supplies the kernel and any observable contact terms.
[Saad and Schultz (1986)](https://doi.org/10.1137/0907058)

`kind = "spectral-polarizability"` runs a restricted molecular g-xTB
calculation using the geometry schema below. It transforms its field
operators and analytic SCC kernel into the converged orthonormal band
basis and evaluates both the bare and self-consistently screened static
polarizabilities. The tensors in bohr³ have rows for the measured dipole
axis and columns for the applied field. The solver retains the response
to an equilibrium change of the chemical potential at positive
`electronic_kt_hartree` and reports the measured particle-number response
and residual for each field. The independently implemented standard
molecular polarizability is a numerical comparison path.
[de Gironcoli (1995)](https://doi.org/10.1103/PhysRevB.51.6773)

## Synthetic orbital magnetization

```toml
kind = "synthetic-magnetism"
t1_hartree = 1.0
t2_hartree = 0.15
phase_radian = 1.5707963267948966
mass_hartree = 0.3
mesh = [36, 36]
chemical_potential_hartree = 0.0
```

This verification calculation builds the two-band Haldane point-orbital
model with one occupied band and the built-in honeycomb cell. It reports
magnetic moment per cell volume in atomic units, its chemical-potential
derivative per Hartree, the lattice-link Chern number, and the insulating gap
and chemical-potential margin in Hartree. Increasing the in-plane mesh
checks the continuum limit. Real hoppings give a time-reversal control.
The result identifies its source as `synthetic-haldane`.
[Haldane (1988)](https://doi.org/10.1103/PhysRevLett.61.2015),
[Thonhauser et al. (2005)](https://doi.org/10.1103/PhysRevLett.95.137205)

## Periodic converse NMR

```toml
kind = "converse-nmr"
kpoints = [1, 1, 1]
real_cutoff_bohr = 7.2
reciprocal_cutoff_inverse_bohr = 8.0
[geometry]
atomic_numbers = [3, 1]
positions_bohr = [[0.0, 0.0, 0.0], [1.9, 0.35, -0.24]]
cell_bohr = [[5.3, 0.0, 0.0], [0.21, 5.5, 0.0], [-0.15, 0.32, 5.9]]
```

The result gives the valence orbital shielding per input-cell nucleus.
Tensor rows are the macroscopic magnetization axes and columns are the
applied nuclear moment axes. The shieldings use ppm and the reported cell
volume uses bohr³. The report includes the largest relative response
residual and the total number of operator applications. The projected
Bloch response uses a three-dimensional
insulating bulk reference with integer occupations at zero magnetic field.
The repeated dipole array excludes the macroscopic reciprocal term.
Converge the momentum grid and the real cutoff for each material. The
reciprocal cutoff divides the nuclear field between modes and nearby images
and does not limit the accuracy. The values
above provide a small reference calculation for comparisons between surfaces.

On this LiH cell, the CLI, the native Python extension and ASE agree on
every component at Γ and on a `2 × 1 × 1` SCF grid. At Γ, a rigid translation
changes the components by at most `7.38e-12` ppm. Rotating the cell and its
atoms changes the tensor by at most `1.22e-8` ppm after applying the Cartesian
tensor rotation to the original result. These tests use the cutoffs shown
above and certify the interfaces and transformation laws at those settings.
An independent Γ-point calculation at cutoffs of 7 bohr and 28 bohr⁻¹
compares all 18 components against the orbital magnetization difference
between fully reconverged complex SCF calculations for opposite nuclear
moments. It uses moment steps of 0.16, 0.08, 0.04 and 0.02 atomic units and a
separate centered momentum difference. The largest absolute analytic
component is 31.6158 ppm and the maximum difference from the Richardson
estimate is `2.41e-5` ppm. The component errors level off near this value
as the nuclear-moment step decreases at the fixed momentum step.

Use `gxtb_native.converse_nmr_shieldings(numbers, positions, cell, ...)`
with atomic units, or `GxTB.get_converse_nmr_shieldings(atoms, ...)` with
the geometry and distance cutoffs in ASE units. The ASE method reads the
electronic mesh from `GxTB(kpts=...)` and keeps the named output volume in bohr³.
[Thonhauser et al. (2009)](https://doi.org/10.1063/1.3216028)

## Projected direct NMR

Set `kind = "projected-direct-nmr"` in the same LiH request for the
adjoint form of the projected valence model. The tensor axes and units,
periodic nuclear source, cutoffs, and zero-field reference are the same
as for converse NMR. Three macroscopic moment responses are solved,
one per field direction, and contracted with the nuclear perturbations.
The result reports the `scf-grid-projected-valence-adjoint` model. This
projection retains the SCF-grid approximation to the orbital Fock operator.

Both shielding requests accept a `solver` TOML table. The fields are
`max_iterations`, `tolerance`, `accept_residual`, `divergence_factor`,
`min_denominator`, and `preconditioner_floor`. The last two are in Hartree.
The same controls use the `response_` prefix in native Python and ASE.
Omitted fields use the standard response solver defaults.

Use `gxtb_native.projected_direct_nmr_shieldings(numbers, positions, cell, ...)`
in atomic units or `GxTB.get_projected_direct_nmr_shieldings(atoms, ...)`
with ASE geometry and cutoff units.
[Thonhauser et al. (2009)](https://doi.org/10.1063/1.3216028)

## Self-consistent commensurate magnetic field

```toml
kind = "magnetic-gamma-scf"
flux_numerator = 1
flux_denominator = 3
plane = [0, 1]
[geometry]
atomic_numbers = [1, 1]
positions_bohr = [[0.12, -0.04, 0.01], [1.55, 0.21, 0.25]]
cell_bohr = [[6.0, 0.0, 0.0], [0.35, 6.3, 0.0], [0.0, 0.0, 7.1]]
```

An integer `flux_numerator` is the flux through the ordered
primitive-cell `plane` of two zero-based indices, `[0, 1]` by default.
Three integers are the fluxes through the faces opposite to the three
lattice vectors. They reach every commensurate field direction, and the
report then gives the lattice basis in which one plane carries the whole
flux as `lattice_transform`. `mesh = [n1, n2, n3]` samples the momenta
along the vectors of the magnetic cell.

The signed fraction is reduced to `p/q` before the first axis is repeated
`q` times. The field of a plane request points along the signed
plane normal, and every other face of the magnetic supercell must enclose
integer flux. Use the three-face form for a cell whose third vector is
not normal to the plane.

The magnetic boundary uses the Landau gauge anchored at the input-cell
origin and zero Bloch phase on the magnetic supercell. A rigid shift of
the basis relative to this origin transports the Bloch boundary phase.
Comparing a single magnetic Γ point after such a shift requires the same
transport of the boundary condition.

The calculation first converges a real reference on the magnetic
supercell. It then converges the complex density in the pair-midpoint
Gaussian orbital model, at the electronic temperature of the reference. A closed shell
uses a paired density. With `multiplicity > 1`, the collinear solver keeps
the α and β electron counts fixed, evaluates same-spin exchange
separately, and evaluates shell-charge and spin-polarization potentials
in the common complex metric. The population difference of the magnetic
cell is `q` times the primitive value. The basis and nuclei are fixed.
Set `include_acp = true` to add the
atomic correction potential from the phased projector overlaps, and
`include_multipoles = true` to add the multipole electrostatics and the
zeroth-order anisotropy. Spin Zeeman coupling and dispersion are outside
this orbital model.

The report contains the magnetic field in Gaussian atomic units, the plane
area in bohr², the electronic energy in Hartree per magnetic and primitive
cell, and the matching zero-field electronic energy per magnetic cell.
`density` and `overlap` each contain `[real, imaginary]` AO pairs. The
particle count is `Re Tr(P S)` for all magnetic cells of the mesh. An unrestricted
result also includes `spin` with the separate `alpha_density`,
`beta_density` and their electron counts.
The report gives the SCF iteration counts, commutator
and canonical-occupation residuals, and the separate zero-field check on
the recovered core and metric. When ACP projectors contribute, the report
also gives their maximum zero-field overlap reconstruction error.

Use `gxtb_native.periodic_magnetic_gamma_scf(numbers, positions, cell, p, q, plane)`
for positions and lattice vectors in bohr or
`GxTB.get_periodic_magnetic_gamma_scf(p, q, atoms, plane=(0, 1))`
for ASE geometry. Both return the same atomic-unit report as the CLI.
For a collinear open shell, pass `uhf` as the number of unpaired
electrons in the primitive cell, or use `multiplicity = uhf + 1` in
the CLI geometry. On NH₂ at flux 1/3 with ACP, the electronic energy
is `-16.749474764466548` Eh per magnetic cell. The CLI, PyO3 and
native reports agree on the full output, and ASE agrees on both
18×18 density matrices within `1e-10`.
[Brown (1964)](https://doi.org/10.1103/PhysRev.133.A1038),
[Ditchfield (1974)](https://doi.org/10.1080/00268977400100711),
and [Pople and Nesbet (1954)](https://doi.org/10.1063/1.1740120).

## Taylor coefficients of the g-xTB energy

```toml
kind = "taylor"
order = 3
direction = { type = "field", axes = [0, 2] }
[geometry]
atomic_numbers = [2, 1]
positions_bohr = [[0.0, 0.0, 0.0], [0.1, 0.2, 1.45]]
charge = 1
```

Zero-based axes select molecular uniform electric fields. For a real nuclear
displacement use `type = "nuclear-pattern"` and one dimensionless Cartesian
vector per atom, supplied as `pattern`. Its scalar amplitude is in bohr.
The nuclear path supports orders one through four and also accepts a
closed-shell Γ cell. The field path uses a restricted molecular reference
and carries the full graded multi-index ladder through the requested order.
Both paths require integer occupations and report response convergence.
Each nonzero multi-index has the Taylor-normalized energy coefficient and
the derivative obtained by multiplying by its multi-index factorial.
Their units are Hartree divided by the direction unit to the total order.
The returned residual terms are the contributions before this multiplication.
[Gonze (1995)](https://doi.org/10.1103/PhysRevA.52.1086)

## Third field derivative and streamed gradients

Use `kind = "third-field-derivative"` with the same geometry arguments
to obtain the symmetric analytical `d³E/(dF_a dF_b dF_c)` in atomic units.
All 27 components are returned, with the sign of the energy derivative
(`-beta`), the worst response residual and the number of first-order solves.
This entry uses the restricted molecular 2n+1 assembly.
[Gonze (1995)](https://doi.org/10.1103/PhysRevA.52.1086)

Use `kind = "streamed-gradient"` to request the analytic adjoint streaming
route directly. It reports energy and free energy in Hartree and the gradient
`dE/dR` in Hartree/bohr. The report names the adjoint legs and derivative
families actually evaluated. The engine accepts the eligible restricted
molecular and Γ-cell references. The response uses the stationary energy
and the derivative of the moving orbital basis.
[Pulay (1969)](https://doi.org/10.1080/00268976900100941)

For a periodic request add `cell_bohr` with three Cartesian cell vectors and
optional `periodic_axes = [true, true, true]` to `[geometry]`. The geometry
also accepts `multiplicity`, `parameters` (an explicit parameter file or
directory), `electronic_kt_hartree`, `electric_field_atomic_units`,
`scf_max_cycles`, `scf_energy_tolerance`, `scf_density_tolerance` and
`scf_residual_tolerance`. Physical applicability is checked by each calculation.
