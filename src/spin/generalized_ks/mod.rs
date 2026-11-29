// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Total energy and nuclear derivatives of molecular noncollinear spinor g-xTB.

mod exchange;
mod nuclear;
mod periodic;
mod spin_projection;
mod thermal;

pub use periodic::{
    GksDerivativeOrder, PeriodicGksResult, periodic_gks, periodic_gks_orbital_magnetization,
};
pub use spin_projection::{TotalSpinAnalysis, TotalSpinWeight, spinor_spin_weights};

use super::noncollinear::{
    BlochPencil, NoncollinearExchangeRoute, NoncollinearScfInput, NoncollinearScfResult,
    SpinBlockDensity, SpinRotation, SpinorOccupation, noncollinear_spin_energy_and_fock,
    run_gks_spinor_scf, spinor_operator_energy,
};
use super::{ZetaModel, spin_orbit_operator};
use crate::calculator::{EnergyBreakdown, GxtbCalculator};
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::perturbation::Provenance;

/// Molecular noncollinear spinor g-xTB energy and optional analytic gradient.
#[derive(Clone, Debug)]
pub struct MolecularGksResult {
    /// Total energy components in Hartree.
    pub energy: GksEnergy,
    /// Derivative of the variational free energy in Hartree per bohr, in
    /// input atom and Cartesian order.
    pub gradient: Option<Vec<[f64; 3]>>,
    /// Converged covariant spinor SCF, including the density and local moments.
    pub spinor: NoncollinearScfResult,
    /// Provenance of the assembled total energy and requested derivative.
    pub provenance: Provenance,
    /// The on-site spin–orbit model and operator diagnostics, when requested.
    pub spin_orbit: Option<GksSpinOrbit>,
    overlap: Matrix,
}

/// Total energy and entropy in Hartree for a spinor GKS reference.
#[derive(Clone, Debug)]
pub struct GksEnergy {
    /// The conventional g-xTB energy terms, at the converged spinor density.
    pub components: EnergyBreakdown,
    /// Expectation value of the on-site spin–orbit operator.
    pub spin_orbit: f64,
}

impl GksEnergy {
    /// Internal energy including the on-site spin–orbit contribution.
    pub fn total(&self) -> f64 {
        self.components.total() + self.spin_orbit
    }

    /// Fixed-electron-number Mermin free energy at the electronic temperature.
    pub fn free_energy(&self) -> f64 {
        self.total() + self.components.electronic_entropy
    }
}

/// Provenance and numerical checks for the molecular on-site spin–orbit operator.
#[derive(Clone, Debug)]
pub struct GksSpinOrbit {
    /// Source of the spin–orbit constants.
    pub provenance: String,
    /// Applicability of the source model.
    pub limitation: String,
    /// Largest operator coefficient in Hartree.
    pub max_abs: f64,
    /// Largest deviation from Hermiticity in Hartree.
    pub hermiticity_residual: f64,
}

impl MolecularGksResult {
    /// Resolve the converged determinant or number-conditioned thermal
    /// ensemble into total-spin subspaces.
    ///
    /// # Errors
    /// An unconverged reference or any error from [spinor_spin_weights].
    pub fn spin_weights(&self) -> Result<TotalSpinAnalysis> {
        if !self.spinor.converged {
            return Err(invalid(
                "total-spin projection needs a converged spinor reference",
            ));
        }
        if let Some(thermal) = &self.spinor.thermal {
            return spin_projection::thermal_spin_weights(
                &self.spinor.orbitals,
                &self.spinor.orbital_energies,
                &self.overlap,
                thermal,
            );
        }
        spinor_spin_weights(&self.spinor.orbitals, &self.overlap)
    }
}

/// Relaxed Cartesian Hessian of a stationary molecular spinor determinant.
#[derive(Clone, Debug)]
pub struct MolecularGksHessian {
    /// Total energy, analytic gradient and stationary reference.
    pub reference: MolecularGksResult,
    /// Cartesian Hessian in Hartree per bohr squared, in input atom order.
    pub matrix: Matrix,
    /// Maximum residual of the orbital response, in Hartree at zero
    /// temperature and Hartree to the one-half in the thermal weighted basis.
    pub response_residual: f64,
    /// Number of redundant global spin rotations removed from the response.
    pub spin_rotation_nullity: usize,
    /// Smallest orbital curvature on the physical response space, in Hartree.
    pub smallest_orbital_curvature: Option<f64>,
    /// Lowest positive eigenvalue of the dimensionless, thermally
    /// preconditioned stability matrix.
    pub thermal_stability_floor: Option<f64>,
    /// Maximum antisymmetry of the unaveraged Cartesian Hessian.
    pub asymmetry: f64,
    /// Provenance of the Hessian.
    pub provenance: Provenance,
}

/// Run molecular noncollinear spinor g-xTB with integer Aufbau occupations or
/// finite-temperature Fermi occupations of unit band capacity.
///
/// The input multiplicity prepares the collinear starting determinant. The
/// spinor variational problem conserves total electron count. An optional
/// rotation per atom changes the starting spin directions without adding an
/// operator to the Hamiltonian.
///
/// # Errors
/// Periodic, iterated-basis-charge, finite magnetic field, or CPCM-X
/// input, an input rotation count other than the number of atoms, and an
/// unconverged or inconsistent stationary spinor determinant.
pub fn molecular_gks(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: GeneratedScfOptions,
    site_rotations: Option<&[SpinRotation]>,
    gradient: bool,
) -> Result<MolecularGksResult> {
    let (result, _) = stationary_point(
        calculator,
        molecule,
        options,
        site_rotations,
        gradient,
        None,
        None,
    )?;
    Ok(result)
}

/// Molecular spinor g-xTB with an explicitly selected on-site `ζ L·S` model.
///
/// # Errors
/// Errors from [molecular_gks] or unresolved spin–orbit constants and AO shells.
pub fn molecular_gks_with_soc(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: GeneratedScfOptions,
    site_rotations: Option<&[SpinRotation]>,
    gradient: bool,
    model: &ZetaModel,
) -> Result<MolecularGksResult> {
    let (result, _) = stationary_point(
        calculator,
        molecule,
        options,
        site_rotations,
        gradient,
        Some(model),
        None,
    )?;
    Ok(result)
}

/// Relax the complex spinor orbitals against each Cartesian displacement.
///
/// # Errors
/// Any error from [molecular_gks], an occupied/virtual crossing, a local
/// instability, an unexpected response null space, or a nonanalytic geometry
/// contribution in the selected Hamiltonian.
pub fn molecular_gks_hessian(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    mut options: GeneratedScfOptions,
    site_rotations: Option<&[SpinRotation]>,
) -> Result<MolecularGksHessian> {
    options.need_hessian = true;
    let (reference, point) = stationary_point(
        calculator,
        molecule,
        options,
        site_rotations,
        true,
        None,
        None,
    )?;
    nuclear::relax(calculator, molecule, reference, point)
}

/// Analytic relaxed Cartesian Hessian with an explicitly chosen on-site SOC model.
///
/// # Errors
/// Errors from [molecular_gks_hessian] or [molecular_gks_with_soc].
pub fn molecular_gks_hessian_with_soc(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    mut options: GeneratedScfOptions,
    site_rotations: Option<&[SpinRotation]>,
    model: &ZetaModel,
) -> Result<MolecularGksHessian> {
    options.need_hessian = true;
    let (reference, point) = stationary_point(
        calculator,
        molecule,
        options,
        site_rotations,
        true,
        Some(model),
        None,
    )?;
    nuclear::relax(calculator, molecule, reference, point)
}

struct StationaryPoint {
    generated: GeneratedScfState,
    spin_density: SpinBlockDensity,
    requested_geometry: GeneratedScfOptions,
}

fn stationary_point(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    mut options: GeneratedScfOptions,
    site_rotations: Option<&[SpinRotation]>,
    gradient: bool,
    soc_model: Option<&ZetaModel>,
    grid: Option<[usize; 3]>,
) -> Result<(MolecularGksResult, StationaryPoint)> {
    if molecule.cell().is_some() != grid.is_some() || options.kpoint_grid.is_some() {
        return Err(invalid(
            "requires a molecule with no periodic cell or k-point grid",
        ));
    }
    let kt = options.resolved_electronic_kt();
    if !kt.is_finite() || kt < 0.0 || options.scf.dc.is_some() {
        return Err(invalid(
            "requires a nonnegative finite electronic temperature and a spinor SCF",
        ));
    }
    if options.iterate_qvszp_basis_charges || options.magnetic_field.is_some() {
        return Err(invalid(
            "requires cold basis charges and zero orbital magnetic field",
        ));
    }
    if options
        .solvation
        .as_ref()
        .is_some_and(|solvent| solvent.method == crate::solvation::SolvationMethod::Cpcm)
    {
        return Err(invalid(
            "CPCM and CPCM-X are unavailable for the spinor variational functional",
        ));
    }
    if site_rotations.is_some_and(|rotations| rotations.len() != molecule.len()) {
        return Err(invalid("requires one initial spin rotation per atom"));
    }
    if options.scf.level_shift != 0.0 {
        return Err(invalid("requires an unshifted spinor Fock"));
    }
    if [
        "DIAG_UNIFIED_NO_VSH",
        "DIAG_UHF_OFX_TOTAL",
        "DIAG_UHF_BOCORR_TOTAL",
        "DIAG_SPLIT_KFOCK",
        "DIAG_UNIFIED_SYM",
    ]
    .iter()
    .any(|name| crate::diagnostics::env_flag(name))
    {
        return Err(invalid(
            "requires the standard unified exchange without development overrides",
        ));
    }
    options.include_derivative_buffers = gradient;
    options.derivative_streaming = false;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    let electronic = &generated.electronic_state;
    let total = electronic
        .density
        .as_ref()
        .ok_or_else(|| invalid("the seed has no density"))?;
    let total_electrons = total.trace_product(&generated.overlap)?;
    if (total_electrons - total_electrons.round()).abs() > 1.0e-7 || total_electrons < 0.0 {
        return Err(invalid(
            "the seed does not contain a nonnegative integer electron count",
        ));
    }
    let mut initial = match (&electronic.alpha_density, &electronic.beta_density) {
        (Some(alpha), Some(beta)) => SpinBlockDensity::from_collinear(alpha, beta)?,
        _ => {
            let half = total.scaled(0.5);
            SpinBlockDensity::from_collinear(&half, &half)?
        }
    };
    if let Some(rotations) = site_rotations {
        initial = initial.site_rotated(
            rotations,
            &crate::magnetic::ao_atom_map(&generated.scc_potential),
        )?;
    }
    let input = NoncollinearScfInput {
        h_core: crate::integrals::roks::core_hamiltonian(&generated)?,
        overlap: generated.overlap.clone(),
        occupation: SpinorOccupation::Aufbau {
            electrons: total_electrons.round() as usize,
        },
        initial,
        route: NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder,
    };
    // The molecular spinor solver keeps its single-density damping. The
    // periodic solver has a joint spinor accelerator for a magnetic seed.
    if grid.is_none() {
        options.scf.diis_size = 1;
    }
    let soc = soc_model
        .map(|model| spin_orbit_operator(&generated.scc_potential, model))
        .transpose()?;
    let operator = soc.as_ref().map(|source| &source.operator);
    let grid = grid
        .map(|factors| {
            BlochPencil::new(
                molecule,
                factors,
                &generated.overlap,
                &generated.scc_potential.ao_shell,
                &generated.shell_atoms,
            )
        })
        .transpose()?;
    let spinor = run_gks_spinor_scf(
        &input,
        &mut generated.scc_potential,
        &options.scf,
        operator,
        kt,
        grid.as_ref(),
    )?;
    if !spinor.converged {
        return Err(invalid(format!(
            "spinor SCF failed to converge: {}",
            spinor.warnings.join("; ")
        )));
    }
    let spin_density = match &spinor.thermal {
        Some(thermal) => spinor
            .orbitals
            .density_with_occupations(&thermal.occupations),
        None => spinor.orbitals.density(),
    };
    // The one-center zeta and angular matrices depend on element, shell and
    // the fixed laboratory harmonic convention. In this model both explicit
    // geometry derivatives of H_SO vanish. Its effect on the density and
    // on the Pulay weighted density is kept in the spinor SCF above.
    let soc_energy = operator
        .map(|op| spinor_operator_energy(&spin_density, op))
        .transpose()?
        .unwrap_or(0.0);
    let density_error = spinor.density.max_difference(&spin_density);
    if density_error > 1.0e-7 {
        return Err(invalid(format!(
            "the spinor orbital density differs from the converged density by {density_error:.3e}"
        )));
    }
    let charge = spin_density.charge_density()?;
    let weighted = weighted_charge_density(&spinor);
    let mut charge_state =
        crate::magnetic::electronic_state_at_density(&generated, &charge, weighted)?;
    charge_state.alpha_density = None;
    charge_state.beta_density = None;
    charge_state.alpha_fock = None;
    charge_state.beta_fock = None;
    charge_state.spin_moments = None;
    charge_state.spin_moment_derivatives = None;
    charge_state.spin_coupling = None;
    if !charge_state.uses_unified_exchange()
        || generated
            .scc_potential
            .unified_exchange_kernel_inputs(
                charge_state
                    .charge_shell_charges
                    .as_deref()
                    .unwrap_or_default(),
            )
            .is_none()
    {
        return Err(invalid(
            "requires the unified range-separated exchange functional",
        ));
    }
    let mut assembled = calculator.calculate(molecule, &charge_state)?;
    assembled.energy.fock_mfx = spinor.exchange_energy;
    assembled.energy.spin = spinor.spin_energy;
    if let Some(thermal) = &spinor.thermal {
        assembled.energy.electronic_entropy = thermal.negative_entropy_hartree;
    }
    if gradient {
        let rows = exchange::gradient_correction(&generated, &charge_state, &spin_density)?;
        let overlap_derivatives = charge_state
            .overlap_derivatives
            .as_ref()
            .ok_or_else(|| invalid("the analytic gradient needs overlap derivative buffers"))?;
        let potential = &generated.scc_potential;
        let spin = noncollinear_spin_energy_and_fock(potential, &spin_density)?;
        for (coordinate, (correction, overlap_derivative)) in
            rows.iter().zip(overlap_derivatives.iter()).enumerate()
        {
            let spin_gradient = if let Some(spin) = &spin {
                let response = spin_density.shell_magnetization(
                    overlap_derivative,
                    &potential.ao_shell,
                    potential.shells.len(),
                )?;
                spin.potential
                    .iter()
                    .zip(response.iter())
                    .map(|(v, dm)| (0..3).map(|axis| v[axis] * dm[axis]).sum::<f64>())
                    .sum::<f64>()
            } else {
                0.0
            };
            assembled.gradient[coordinate / 3][coordinate % 3] += correction + spin_gradient;
        }
    }
    generated.electronic_state = charge_state;
    Ok((
        MolecularGksResult {
            energy: GksEnergy {
                components: assembled.energy,
                spin_orbit: soc_energy,
            },
            gradient: gradient.then_some(assembled.gradient),
            spinor,
            provenance: Provenance::Analytic,
            spin_orbit: soc.map(|source| GksSpinOrbit {
                provenance: source.parameters.provenance(),
                limitation: source.parameters.limitation(),
                max_abs: source.max_abs,
                hermiticity_residual: source.hermiticity_residual,
            }),
            overlap: generated.overlap.clone(),
        },
        StationaryPoint {
            generated,
            spin_density,
            requested_geometry: options,
        },
    ))
}

fn weighted_charge_density(spinor: &NoncollinearScfResult) -> Matrix {
    let orbitals = &spinor.orbitals;
    let nao = orbitals.re.nrows() / 2;
    let mut weighted = Matrix::zeros(nao, nao);
    let mut add_band = |level: usize, occupation: f64| {
        let energy = occupation * spinor.orbital_energies[level];
        for spin in 0..2 {
            let offset = spin * nao;
            for i in 0..nao {
                for j in 0..nao {
                    weighted[(i, j)] += energy
                        * (orbitals.re[(offset + i, level)] * orbitals.re[(offset + j, level)]
                            + orbitals.im[(offset + i, level)] * orbitals.im[(offset + j, level)]);
                }
            }
        }
    };
    if let Some(thermal) = &spinor.thermal {
        for (level, &occupation) in thermal.occupations.iter().enumerate() {
            if occupation != 0.0 {
                add_band(level, occupation);
            }
        }
    } else {
        for &level in &orbitals.occupied {
            add_band(level, 1.0);
        }
    }
    weighted
}

fn invalid(message: impl std::fmt::Display) -> GxtbError {
    GxtbError::InvalidInput(format!("molecular noncollinear spinor g-xTB: {message}"))
}
