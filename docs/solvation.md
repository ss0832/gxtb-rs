# Implicit solvation: ALPB, CPCM, and CPCM-X in two modes

This page covers the solvation models gxtb-rs ships and — at length, because it
is the part most likely to be misread — **where their fitted constants came
from**.

| model | flag | what it computes | derivatives |
|---|---|---|---|
| ALPB | `--alpb SOLVENT` | Born electrostatics + CDS + hydrogen bonding | energy, analytic gradient, analytic Hessian |
| CPCM (the electrostatic core alone, finite ε) | `--cpcmx eps:VALUE`, or `--cpcmx SOLVENT --cpcmx-mode electrostatic` | apparent surface charges on a SWIG Gaussian cavity | energy, analytic gradient, analytic Hessian |
| **CPCM-X, self-consistent** (the default of `--cpcmx SOLVENT`) | `--cpcmx SOLVENT [--cpcmx-mode scf]` | conductor-limit core + the COSMO-RS restoring free energy **inside the SCF** + SMD/CDS + ring, standard-state, thermostatic and shift terms | energy, analytic gradient and Hessian, analytic molecular β and γ |
| **CPCM-X, post-SCF** (the reference method) | `--cpcmx SOLVENT --cpcmx-mode post-scf` | the conductor SCF, then the same non-electrostatic half on the converged charges, with the electronic charge response carried through the derivatives | energy, analytic gradient and Hessian, dipole moment, IR and Raman tensors, static and frequency-dependent α, β and γ, magnetizability, nuclear shielding, excited-state surfaces; closed and collinear open shells at integer or thermal occupation, and the Hessians of spinor, ROKS and MRSF references |

Molecular only. A periodic cell is a typed refusal on every one of them: the
Born radii, the SASA and the cavity are cluster constructions.

## 0. The two CPCM-X modes are two different methods

CPCM-X (Stahn, Ehlert, Grimme 2023) is defined as a **post-SCF** model: the
SCF sees the conductor electrostatics alone and the restoring free energy is
evaluated on the converged charges. That is `--cpcmx-mode post-scf`, and it is
faithful to `reference/cpcmx` term for term (`cpxcalc.f90:104`,
`ΔG = ΔG_res + ΔG_cc + ΔG_is + ΔG_smd + ΔG_ss + ΔG_shift`). Because the density
is not stationary with respect to the restoring term, its exact derivatives
carry the charge response: the gradient needs `dq/dR` (3N first-order
coupled-perturbed solves), and the Hessian the term `Σ_A v_A d²q_A/dR²` with
`v_A = ∂ΔG/∂q_A`. That last term is not solved pairwise: with the fixed shell
potential `λ Σ_A v_A q_A` added to the SCF functional it is the mixed third
derivative `∂³E_λ/∂R∂R∂λ`, which the symmetric 2n+1 assembly evaluates from
the 3N nuclear legs plus one extra first-order solve (`U^λ`), with the frozen
objects of the tuple `(R, R, λ)` read off the cubic-force-constant density-Jet
functional (`solvation::cpcmx_post`, `PerturbationKind::ShellPotential`). The
pairwise second-order route (`3N(3N+1)/2` pair solves) is kept as the cross
gate of that route. Both are analytic. The dipole moment `−dE/dF` carries the
charge response to the field in the same way, so it is not the moment of the
conductor density.

`--cpcmx-mode scf` — the default — is a **variational variant that the
reference does not have**: `∂G_res/∂q` is added to the SCF charge potential,
so the density relaxes in the presence of the restoring term, the total energy
is stationary with respect to the density, and the derivatives come from the
ordinary Fock-level machinery, with the charge kernel `∂²G_res/∂q²` supplied
to the response equations (the term is not quadratic in the charges, so the
kernel is not the potential of `δq`). The charges, the electrostatic energy and
the restoring energy all move relative to the post-SCF numbers. The two modes
ship side by side so that the size of that move — on solvation free energies,
charges, structures and frequencies — is measured rather than assumed;
`tests/cpcmx_full.rs` pins that they differ and that the difference is second
order on water.

The SMD/CDS, ring, standard-state, thermostatic and shift terms are
charge-independent and identical in both modes. The ideal-screening energy
`E_COSMO − E_gas` of the reference is the solvated minus the gas-phase SCF
energy, exactly as in the reference driver, so a solvation free energy is the
difference of two runs.

---

## 1. Parameter provenance — the short version

The English-only 0.4.10 rebuild audits all 125 solvation assets against the
supplied xtb 6.8.0, CPCM-X 1.1.0 and numsa 0.2.0 sources. Run
`python3 tools/scripts/check_solvation_parameter_sources.py` for the offline source
comparison. The existing [review](license-and-code-provenance-review.md)
records each family, transformations and the density/alias transcription
corrections; [parameter notices](../PARAMETER_NOTICES.md) retain the licenses.
This expands the table review without treating the transferred models as a
new g-xTB parameter fit.

**No CPCM-X constant in this crate was fitted to g-xTB.**

The reference implementation (grimme-lab/CPCM-X v1.1.0, LGPL-3.0-or-later,
which this GPL-3.0-or-later work may absorb — the same route by which the ALPB
tables came from xtb) carries internal parameters for the method `"xtb"`
**alone**. upstream CPCM-X `src/cpcmx/initialize.f90:322` (`load_param`) selects `xtb_water` /
`xtb_other` and `xtb_water_smd` / `xtb_other_smd`, and every other method is

```fortran
Call fatal_error(error,"No internal parameter files for "//method//".")
```

Two sets ship here, and the difference between them is real:

| set | source | fitted against |
|---|---|---|
| `xtb` | `internaldb.f90`'s `xtb_water`/`xtb_other`, byte-identical to `DB/xtb/crs.param_*` | **GFN2-xTB** |
| `gtb` (default) | `DB/gtb/crs.param_h2o`, `DB/gtb/crs.param_ot` | a **TURBOMOLE `ridft` COSMO** surface |

The `gtb` label is not "g-xTB". Upstream CPCM-X `src/cpcmx/qc_calc.f90:134-360` runs the
standalone `gtb` program only to produce a P-gTB guess density, then runs
TURBOMOLE `ridft` with `functional libxc 117` plus `add 1 130`, the vDZP basis,
RI-J and `gridsize 1`, for exactly **two SCF iterations** (`$scfiterlimit 2`,
`$scfdiis maxiter=0`), 2-point extrapolating the energy as
`E₂ + (E₂ − E₁)·scale`, and takes the COSMO surface from that. So the `gtb`
constants were fitted to a hybrid-DFT surface *seeded* by g-xTB. That is closer
to this crate than GFN2-xTB is, which is why it is the default, but it is not
this crate.

**A second, separate provenance: the solvent σ-surfaces.** The 88 solvent
surfaces under `data/parameters/solvation/cosmors/segments/` are CPCM-X's
`DB/gtb/*.cosmo` — the same `ridft`-on-a-P-gTB-density route. They are reported
separately from the constants because they are a different transfer, and
because a future refit could replace one without the other.

**A third thing that is neither:** the solute surface. This crate builds it from
its own SWIG Gaussian cavity at the conductor limit on g-xTB Mulliken charges,
not from a TURBOMOLE COSMO tessellation. The functional form is faithful; the
numbers it is fed are not the ones the constants saw.

Everything downstream of those three facts is marked `[experimental]`, in four
places on purpose: the module documentation of each new module, the `--cpcmx`
CLI help, this page, and the run banner the CLI prints on **every** `--cpcmx`
invocation.

### How to refit

`param_fit` differentiates a dataset loss with respect to arbitrary TSV
entries, and the ten COSMO-RS constants are a TSV:

```
data/parameters/solvation/cosmors/crs_gtb_water.tsv
data/parameters/solvation/cosmors/crs_gtb_other.tsv
data/parameters/solvation/cosmors/crs_xtb_water.tsv
data/parameters/solvation/cosmors/crs_xtb_other.tsv
```

each one `key<TAB>value` over `rav, aprime, fcorr, chb, shb, aeff, lambda,
omega, eta, shift` — the field order of the reference's own `parameter_type`
(upstream `src/cpcmx/type.f90:22`), read in that order by `initialize_param_crs`
(`initialize.f90:219`).

The procedure:

1. assemble a reference set of experimental ΔG_solv values;
2. run `non_electrostatic_free_energy` for each solute at its g-xTB geometry
   and converged Mulliken charges, adding the CPCM electrostatic energy;
3. minimise the loss over the ten constants with `param_fit`'s finite-difference
   gradient (they are not on any analytic-adjoint class, so `param_fit` is the
   right tool rather than `nn::adjoint_analytic`);
4. write the result to a new `crs_<tag>_water.tsv` / `crs_<tag>_other.tsv` pair
   and add a `ParameterProvenance` variant that names what it was fitted to.

Step 4's last clause is the point: a number that came from another method looks
exactly like a number that was fitted to this one once it is in a TSV, so the
provenance has to be carried in the type, not in a comment.

---

## 2. What the restoring free energy is

CPCM-X is a COSMO calculation at **ε = ∞** — an ideal conductor — plus a
restoring free energy that converts the conductor into a real solvent. The
restoring term is a segment-wise COSMO-RS, transcribed from
`reference/cpcmx/src/cpcmx/crs.f90`:

```
  E_dd(1,2) = c_hb·max(0, σ_ac − σ_hb)·min(0, σ_do + σ_hb)          hydrogen bond
            + (α'/2)(σ₁+σ₂)[(σ₁+σ₂) + f_corr(σ₁ᵀ+σ₂ᵀ)]             misfit
  β         = R·T/a_eff
  μ(j)      = −ln[ Σ_i A_i exp(−E_dd(i,j)/β + μ(i)) / Σ_i A_i ]     solvent, self-consistent
  μ_sol(j)  = −ln[ Σ_i A_i exp(−E_dd(j,i)/β + μ(i)) / Σ_i A_i ]     solute, one pass
  Δμ        = β Σ_j A_j μ_sol(j) − λ R T ln Σ_i A_i
  ΔG_res    = (Δμ + ω N_ear)/627.509                                 Eh
```

`σ` and `σᵀ` are the averaged and orthogonalized segment charge densities
(`sigma_av.f90`): `σ` is a Gaussian-weighted average over the radius `r_av`,
`σᵀ = σ(2r_av) − 0.816 σ(r_av)`. `N_ear` is the effective ring-atom count from
`det_rings`.

The `λ` term is the model's ideal-mixing/combinatorial contribution and the
standard-state correction `−R T ln(ρ V_m / M)` (`crs.f90:274`) completes the
1 bar → 1 mol/L conversion.

### Reported σ profiles

CPCM-X evaluates the restoring free energy directly on the original segments.
The reported profile has 51 bins centered at densities in e/Å². Each bin gives
the assigned surface area in Å². Within the grid, linear assignment to the two
neighboring bins preserves the total area and first moment.
Outside the grid, the report assigns the full area to the nearest endpoint,
which preserves total area and nonnegative bin areas.

The Rust functions `single_sigma` and `split_sigma` provide the reference
diagnostic that linearly extrapolates the outer intervals. Its coefficients
outside the grid can be negative. Both functions return a `Result` and report
a dimension error when the numbers of densities, areas, or groups differ.


---

## 3. The SMD/CDS term, and what is missing from it

```
  G_CDS   = Σ_k σ_k A_k^SASA  +  σ^[M] Σ_k A_k^SASA
  σ_k     = σ_{Z_k} + Σ_{k'≠k} σ_{Z_k Z_{k'}} T(k, k')
  T(k,k') = exp[ Δr / (R − r − Δr) ]  for R < r + Δr,  0 otherwise
```

`reference/cpcmx/src/cpcmx/smd.f90` is a **driver, not the model**. The
arithmetic (`init_smd`, `calc_surft`, `calc_cds`) and three of its inputs live
in grimme-lab/numsa v0.2.0, which CPCM-X declares as a meson wrap
(`subprojects/numsa.wrap`) and does not vendor. The three missing inputs:

1. **`get_vdw_rad_smd`**, the SMD intrinsic Coulomb radii. The `.cosmo` files'
   `$coord_rad` column is the COSMO radius set (`get_vdw_rad_cosmo`), a
   different table, and cannot stand in.
2. **The Minnesota solvent descriptors** `n, α, β, γ, φ², ψ²`, which the
   non-aqueous parameter file (`smd_ot`) multiplies through its `#Zk2`, `#Zk3`,
   `#Zkk2`, `#Zkk3` and `#Solvent` blocks. `data.f90` carries only `density`,
   `AtomicMass`, `solvent_name` and `minnesota_eps`.
3. **The `N(C)₃` contraction**, whose three constants are in the file but whose
   functional form is in numsa.

These were gaps in the CPCM-X checkout alone; the current distribution
includes `smd_radii.tsv`, `smd_descriptors.tsv` and both non-aqueous SMD
parameter sets from the separate numsa/CPCM-X inputs. The complete path is
implemented in `smd_complete.rs`. The English-only 0.4.10 rebuild compares
these tables against the supplied numsa 0.2.0 and CPCM-X 1.1.0 archives and
corrects the non-aqueous loader's `#NC3` lookup to match the actual data.
A missing required table still produces a typed error rather than inferred
constants. The source comparison does not certify the physical accuracy of
applying these transferred parameters to g-xTB.

### A data defect worth knowing about

Both shipped water sets contain a pair tension `σ_{O,P}` with a cut-off
**width** of zero (`#rzkk` gives `r_{O,P} = 2.10 Å`, the `#drzkk` O/P cell is
`00.00`). `Δr = 0` is not a narrow switch, it is a step: a discontinuous energy
under a derivative that looks smooth. `cds_energy_with_radii` refuses that pair
by name when a molecule actually contains both O and P, rather than evaluating
it. `SmdParameters::discontinuous_pairs()` lists such entries, and a test pins
that `(O, P)` is the only one, so a future parameter update that adds another is
visible.

---

## 4. Derivatives — the order actually reached

| term | energy | gradient | Hessian |
|---|---|---|---|
| CPCM electrostatics | yes | analytic | analytic |
| ALPB | yes | analytic | analytic |
| CPCM-X SMD/CDS | yes | analytic (Jet through the smooth SASA) | analytic |
| CPCM-X restoring free energy | yes | analytic (Jet through the cavity, the conductor solve and the σ-averaging; `charge_space` for `∂/∂q`) | analytic |
| CPCM-X post-SCF charge response | — | `dq/dR` from first-order CPSCF at the actual occupations | one adjoint solve for all coordinate pairs, including derivatives of the Fermi occupations at positive electronic temperature |

The restoring term is differentiable in closed form because the
self-consistent segment potential `μ_S` is a property of the **solvent** alone
(`converge_solvent_potential` takes the solvent surface and nothing else), so
moving the solute moves no fixed point, and every link from the nuclei to the
solute segment densities — cavity, conductor solve, σ-averaging — is smooth.
The one non-smooth piece, the hydrogen-bond hinges `max(0, ·)·min(0, ·)` of the
pair energy, is smoothed with a width of `1e-2·|σ_hb|` (`HB_SMOOTHING_FRACTION`);
the move this causes is bounded and measured (`the_smoothing_recovers_the_sharp_pair_energy`).
The ring count is a discrete function of the geometry, as in the reference, and
enters every derivative as a constant.

At fixed geometry, each segment's averaged and orthogonalized charge densities
are linear maps of the total Mulliken atomic charges. The self-consistent
electric response differentiates the segment chemical potential through order
four and contracts its two charge coordinates with these maps. The conductor
and averaging correction remain quadratic in charge. Geometry-only terms do
not enter the pure electric derivatives. The resulting AO density kernels
enter both spin channels in the collinear open-shell response. The
frequency-dependent tensor uses the same instantaneous continuum functional
at each field frequency. A solvent relaxation spectrum would require a
frequency-dependent environment model. The post-SCF static electric route
composes the restoring free energy with the conductor's analytic Mulliken
charge Taylor series. The second, third and fourth field derivatives give
the restoring contributions to α, β and γ at fixed geometry, including a
DC bias. Real collinear references with integer or thermal occupations
support this route. Open-shell calculations differentiate the two coupled conductor
spin densities before adding their charge coefficients. Under a finite
frequency or a line width the restoring part is the derivative of the
time-averaged free energy over the driven conductor density. A thermal
ensemble keeps its occupations under those fields, as in the conductor's own
collisionless response. Spinor, ROKS and MRSF references, magnetic fields and
the Raman and polar tensors of thermal and open-shell references take the
slope of the self-consistent model in the strength of the
restoring free energy ([theory](theory.md), §21.6). [CPCM-X](https://doi.org/10.1021/acs.jpca.3c04382) · [COSMO-RS](https://doi.org/10.1021/j100007a062) · [Dykstra and Jasien](https://doi.org/10.1016/0009-2614(84)85607-9).

The magnetizability and the nuclear shielding take the same slope, since the
charges answer a magnetic field in second order. An excited-state surface is
the total energy of the reference plus the excitation energy. The excitation
energies themselves, the orbitals, the spin properties, the g tensor, the
spin–spin couplings and the optical activity describe the conductor density.
Python warns about it, and the command line prints a line that starts with
`MODEL [CPCM-X post-SCF] evaluated on the conductor density` and names the
options. The VCD combines the dipole derivative of the total energy with the
axial tensor of the conductor wave function.

The cavity equations `A(R) σ = −f B(R) q` are solved in the nuclear variables
alone. A joint derivative also seeds fields and density responses, but these
enter through the charges, and `σ` is linear in them: with
`q = Σ_m y^m q_m(R)` each coefficient has its own right-hand side of the same
equations. The operator then carries the Taylor coefficients of at most four
nuclear variables. The surface charges and potentials equal those of the solve
in all variables coefficient by coefficient.

An energy-only calculation evaluates the restoring, surface and constant
terms at the converged conductor charges. It returns the Mermin free
energy when electronic occupations are smeared. A request for Cartesian
derivatives invokes the coupled nuclear-response calculation.

At finite electronic temperature, the analytic gradient differentiates the
conductor Mermin free energy and the restoring correction at the same
converged conductor density. The latter takes both the thermal first-order
AO density response and the derivative of the moving AO overlap in the
Mulliken charges. For water and amidogen in a 110-point water cavity at
20,000 K, the maximum differences for all nine Cartesian components are
1.29e-8 and 5.92e-9 Eh/bohr against four-step reconverged energy differences.
For the Hessian, the inverse square root of the displaced AO overlap in the
reference MO basis brings the Fock into an orthonormal frame. The second-order
Fermi matrix response is solved in that frame at fixed spin particle counts,
then transformed to the moving AO basis. Combining it with the overlap
derivatives gives all four Mulliken charge contributions. For the same
20,000 K water and amidogen fixtures, the maximum differences in the 81
Cartesian Hessian components against four reconverged gradient differences are
3.63e-8 and 4.77e-10 Eh/bohr². Both default 230-point calculations also
agree across the native Python extension, the Python and ASE wrappers,
and the CLI through the Python extension, including analytic provenance
and the Hessian unit conversion.
[Mermin](https://doi.org/10.1103/PhysRev.137.A1441) · [Rubensson](https://doi.org/10.1137/23M1580589) · [CPCM-X](https://doi.org/10.1021/acs.jpca.3c04382).

For the amidogen doublet with a 230-point water cavity, four reconverged
field displacements of 0.001, 0.0005, 0.00025 and 0.000125 a.u. test the
9, 27 and 81 Cartesian components. The independent reference differentiates
the ordinary conductor dipole plus the restoring potential contracted with
the first-order Mulliken charge response. The maximum differences after
two Richardson extrapolations are 1.50e-10 bohr³ for α, 4.69e-7 a.u.
for β and 1.57e-3 a.u. for γ. The maximum relative response residual is
9.12e-11.

At finite electronic temperature the static post-SCF α, β and γ include
the equilibrium changes of the conductor occupations and per-spin chemical
potentials. At 20,000 K and fixed water cavity, the maximum all-component
differences against an independent five-step comparison are 6.78e-8 bohr³
and 4.11e-5 a.u. for water, and 7.37e-9 bohr³ and 1.04e-6 a.u. for the
amidogen doublet. The α and β reference builds the conductor density response from
finite differences of the ordinary SCF Fock and differentiates the resulting
total electric dipole at independently reconverged fields. The γ route uses
the fourth derivative of the Fermi matrix function and the fourth coefficient of
the restoring energy on the conductor charges. With a 110-point cavity, the
maximum differences for all 81 γ components against four independently
reconverged β differences are 8.67e-4 and 1.25e-3 a.u. An energy-only projection
has a larger round-off error from the fourth difference. [Mermin](https://doi.org/10.1103/PhysRev.137.A1441) · [Rubensson](https://doi.org/10.1137/23M1580589).

The molecular cubic and quartic force constants of an integer-occupied
collinear self-consistent CPCM-X reference use coupled spin Taylor
coefficients. Each spin has its own occupied normalization and multiplier,
with the AO metric moving along the nuclear direction. Both spin density
series enter the solvent through the total Mulliken charge. The mixed
Cartesian or mode derivatives come from polarizing directional derivatives
at the reference geometry. [Dykstra and Jasien](https://doi.org/10.1016/0009-2614(84)85607-9) · [Gonze](https://doi.org/10.1103/PhysRevA.52.1086) · [CPCM-X](https://doi.org/10.1021/acs.jpca.3c04382).

For an integer-occupied post-SCF doublet, the two spin series respond to
the conductor. Their summed density and the moving AO metric give each
Mulliken charge coefficient by the Taylor product rule. Composing the
restoring and surface free energy with that same charge series adds the
post-SCF correction to the cubic and quartic coefficients.

For the water-solvated amidogen doublet with a 110-point cavity, four
reconverged Hessian displacements test all four cubic and five quartic
coefficients of two nuclear patterns. The maximum Richardson discrepancies
are 3.67e-11 Eh/bohr³ and 1.58e-7 Eh/bohr⁴ for the self-consistent model,
and 3.95e-11 Eh/bohr³ and 3.38e-7 Eh/bohr⁴ for post-SCF restoration.

The SMD area switch has one continuous derivative at the edge of its
smoothing shell. Cubic and quartic force constants require a reference
geometry on a smooth branch. An exposed SMD quadrature point at a
switching edge is reported as an invalid reference for those tensors.
[Marenich, Cramer and Truhlar](https://doi.org/10.1021/jp810292n) · [numsa v0.2.0](https://github.com/grimme-lab/numsa/tree/3145b756c05883cec9698142b436c057546e2ac7).

Every derivative is gated by Richardson-arbitrated finite differences
(`tests/cpcmx_restoring.rs`, `tests/cpcmx_restoring_charge.rs`,
`tests/cpcmx_full.rs`): the disagreement with a central difference must fall
by four when the step halves, in both modes, for the gradient and for the
Hessian.

Two conventions copied from the reference driver, stated because they look
like unit slips and are not: the SMD probe is **0.4 bohr** (CPCM-X passes
`config%probe = 0.4` unconverted into numsa, whose radii are bohr), and the
α-dependent oxygen radius increment `1.8·(0.43 − α)` is added in bohr. The
SMD SASA uses numsa's 110-point grid regardless of the cavity grid.

---

## 5. Using it

CLI — the full model, both modes, and the core alone:

```bash
gxtb-rs water.xyz --cpcmx water                         # self-consistent (default)
gxtb-rs water.xyz --cpcmx water --cpcmx-mode post-scf   # the reference method
gxtb-rs water.xyz --cpcmx water --cpcmx-mode electrostatic
gxtb-rs water.xyz --cpcmx eps:78.4                      # the core at a bare epsilon
gxtb-rs water.xyz --cpcmx water --hessian               # analytic Hessian, either mode
```

Python and ASE take the same two keywords:

```python
import gxtb_rs
res = gxtb_rs.calculate(numbers, positions, cpcmx="water", cpcmx_mode="post-scf")
hess = gxtb_rs.hessian(numbers, positions, cpcmx="water", cpcmx_mode="scf")

from gxtb_rs.gxtb_ase import GxTB
atoms.calc = GxTB(cpcmx="water", cpcmx_mode="post-scf")
atoms.get_potential_energy(); atoms.get_forces(); atoms.calc.get_hessian()
```

A solvation free energy is the difference between a solvated and a gas-phase
run of the same geometry. The runtime banner states the mode and the parameter
provenance on every run.

The report of the non-electrostatic terms, on a charge set of your choosing,
is still available as a library call:

```rust
use gxtb_rs::solvation::cosmors::{
    DEFAULT_TEMPERATURE, ParameterProvenance, non_electrostatic_free_energy,
};

let report = non_electrostatic_free_energy(
    "data/parameters",
    &model,              // the AlpbModel a SolvationRequest resolved
    &positions_bohr,
    &atomic_numbers,
    110,                 // Lebedev grid
    &mulliken_charges,   // converged
    "water",
    ParameterProvenance::Gtb,
    DEFAULT_TEMPERATURE,
)?;
println!("{}", report.render());
```

`render()` prints every term, the SAC convergence residual against its
tolerance, and the provenance warnings — on every call, by construction.
`report.total()` sums the terms that were computed and is explicitly **not** a
complete ΔG_solv: the ideal-screening leg `E_COSMO − E_gas` needs a
conductor-limit SCF and a gas-phase SCF that the current driver does not run,
and only its thermostatic part `−η R T` is included.

### The solvent database

`data/parameters/solvation/cosmors/solvents.tsv` lists 88 solvents with their
bulk density from `data.f90`'s `density` and their molar mass, followed by
the alias table from `solvent_name`. The English-only 0.4.10 source comparison
corrects five former default-density transcriptions: `carbontet` 1590.0,
`hexadecyliodide` 1121.0, `perfluorobenzene` 1610.0, `tetrachloroethene`
1630.0 and `tetrahydrothiophenedioxide` 1260.0 kg/m³. These solvents are
explicitly named in upstream `data.f90`; the earlier statement that they
were undefined was incorrect. The alias table also restores four complete
names containing commas and removes seven fragments created by splitting
inside quoted names. The per-solvent segment files hold the
COSMO surface: an `atom` block (index, element, x/y/z in Å) and a `segment`
block (owning atom, x/y/z in Å, area in Å², charge density in e/Å²).

---

## 6. Gate policy

Fixed in advance, so that a model-transfer error cannot be mistaken for an
implementation defect.

**Hard gates — identities only.** They must hold whatever the constants are:

* the σ-profile integrates to the cavity area, and its first moment reproduces
  the total surface charge (both exact, including for segments clamped outside
  the ±0.025 e/Å² window, because linear interpolation preserves both);
* the SAC self-consistency residual — the residual of the **equation**,
  `‖g(μ) − μ‖/√N`, not of the iteration step — driven below
  `conv_crit/627.509`;
* the symmetry of the hydrogen-bonding pair term under exchanging its two
  segments (exact, asserted at zero);
* the ideal-mixing limit: a solute identical to the solvent reproduces the
  solvent's own converged potential, and at `λ = 0` the chemical potential is
  exactly the area-weighted segment average;
* the combinatorial term's analytic limits: exactly linear in `λ`, vanishing at
  `λ = 0`, with slope `−R T ln A_solvent`;
* the state correction vanishing at `ρ V_m = M`;
* for the CDS term: exact additivity over atoms, and the analytic gradient
  against a Richardson-arbitrated central difference;
* for the cavity: an isolated atom's segments summing to `4πR²`, a Born ion's
  conductor-limit surface charge summing to `−q`, and the segment solve
  reproducing the existing `CpcmState` operator energy.

**Reported, never gated.** Absolute ΔG_solv against experiment or against xtb.
There is no threshold on an absolute solvation free energy anywhere in the
suite. Tuning a tolerance until an absolute number passes is exactly the failure
the provenance constraint exists to prevent.

`tests/cpcmx_restoring.rs` carries the integration gates; the module unit tests
carry the rest.

`tests/solvation-requirements.md` lists each requirement of the solvent
derivatives with the tests that check it, and the input conditions that change
the route or refuse the request.
