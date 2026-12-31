// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Static dipole polarizability from coupled-perturbed SCF (ω = 0 linear
//! response), reusing the analytic CPSCF kernel and the unified response
//! solver (`crate::response::solver`, design §2.2).
//!
//! # Operator convention (THEORY.md §4)
//!
//! The perturbation is the PRODUCTION field coupling `H'^κ = ∂F/∂F_κ|_P` —
//! g-xTB couples a uniform field through the Mulliken-charge channel
//! (`−F·R_A` shell potential) and the AES atomic-dipole channel, NOT through
//! the exact AO dipole integrals. Using the same operator for the RHS and the
//! observable makes `α = dμ/dF = −∂²E/∂F²` hold against the production
//! `--efield` path to finite-difference accuracy (asserted by tests):
//!
//! ```text
//!   α_λκ = −Tr( dP^κ · H'^λ ),   (D + K) U^κ = −[Cᵀ H'^κ C]_ov,
//!   dP^κ = amplitudes_to_ao_density(U^κ)
//! ```
//!
//! Both Fock channels of the field are LINEAR in `F` and independent of `P`,
//! so `H'` is built ANALYTICALLY as the production field Fock per unit field
//! (`GeneratedSccPotential::field_coupling_fock`) and the field term
//! contributes nothing to the kernel.
//!
//! For the experimental iterated q-vSZP basis, static polarizability is
//! the derivative of the model's dipole. The moving basis contributes to
//! that derivative through the Mulliken and AES operators. The outer
//! basis-charge constraint is separate from stationarity of the energy.
//!
//! # Convergence report (design §2.2)
//!
//! An unconverged-but-finite response solve is RETURNED: [`Polarizability`]
//! carries `converged` and the `WARNING [cpscf]` lines of its three solves,
//! which are also forwarded to the warning sink (stdout by default). Only a
//! non-finite / diverging solve is an error.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{
    OccVirtResponsePropagator, cpscf_analytic_kernel_apply, refuse_smeared_reference,
};
use crate::hessian::cpscf_uhf::{SpinPair, UcphfSystem, ucphf_analytic_kernel_apply};
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::ResponseSolverConfig;
use crate::response::assembly_2np1::AssemblyOptions;
use crate::response::perturbation::PerturbationId;
use crate::response::solver::{self, Amplitude, Density, ResponseReport, ResponseSystem};

#[path = "thermal_polarizability.rs"]
mod thermal;

/// Static dipole polarizability tensor (a.u.), row = observable axis λ,
/// column = perturbation axis κ.
#[derive(Clone, Debug)]
pub struct Polarizability {
    /// `α_λκ` in atomic units (bohr³).
    pub tensor: [[f64; 3]; 3],
    /// Largest relative CG residual over the three response solves.
    pub max_cg_residual: f64,
    /// Total operator applications (CG steps) over those solves. Reported
    /// alongside the residual so an unconverged result can name both, as
    /// design §2.2 requires of the propagated warning and of
    /// `crate::response::perturbation::Provenance::Unconverged`.
    pub iterations: usize,
    /// Every field response solve converged (design §2.2 convergence-report
    /// policy). `false` means the tensor was built from RETURNED-but-
    /// unconverged amplitudes; `warnings` says which axis and how far off.
    pub converged: bool,
    /// The `WARNING [cpscf]` lines of the solves, verbatim (also forwarded to
    /// the warning sink at solve time; nothing is swallowed).
    pub warnings: Vec<String>,
}

impl Polarizability {
    /// Isotropic polarizability `ᾱ = Tr(α)/3`.
    pub fn isotropic(&self) -> f64 {
        (self.tensor[0][0] + self.tensor[1][1] + self.tensor[2][2]) / 3.0
    }
}

pub(crate) fn require_molecular_polarizability(
    molecule: &Molecule,
    observable: &str,
) -> Result<()> {
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(format!(
            "{observable} is molecular only: the molecular position operator has no \
             well-defined matrix elements under periodic boundary conditions. Use the \
             periodic dielectric tensor, whose field operator uses the covariant k derivative"
        )));
    }
    Ok(())
}

/// Run an SCF and compute the molecular static polarizability, using either
/// the restricted or open-shell response of the converged state.
///
/// # Errors
///
/// A periodic molecule requires the periodic dielectric tensor instead.
pub fn static_polarizability(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
) -> Result<Polarizability> {
    require_molecular_polarizability(molecule, "the static polarizability")?;
    let mut options = crate::nn::path::fitted(scf_options, molecule)?;
    options.include_derivative_buffers = false;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    static_polarizability_from_state(&mut generated, &options)
}

/// Static polarizability from an already-converged molecular state.
pub fn static_polarizability_from_state(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Result<Polarizability> {
    static_polarizability_with_config(generated, options, &ResponseSolverConfig::default())
}

/// Isothermal static polarizability with caller-supplied solver controls.
/// At finite electronic temperature the occupation and chemical-potential
/// variations preserve the SCF particle number in each spin channel.
pub fn static_polarizability_with_config(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
) -> Result<Polarizability> {
    use crate::solvation::cpcmx_post::electric;
    require_molecular_polarizability(
        &generated.scc_potential.molecule,
        "the static polarizability",
    )?;
    crate::response::degenerate_shell::warn_derivatives(&*generated, "static polarizability");
    if crate::solvation::cpcmx_post::requested(options)
        && (generated.magnetic_field.is_some() || options.magnetic_field.is_some())
    {
        return post_scf_polarizability_in_magnetic_field(generated, options, config);
    }
    if crate::solvation::cpcmx_post::requested(options)
        && !has_iterated_basis(generated, options)
        && let Some(kt) = generated.electronic_state.electronic_kt.filter(|kt| *kt > 0.0)
    {
        electric::require_static_reference(&generated.scc_potential.molecule, options, 2)?;
        let conductor = electric::conductor_options(options);
        let assembly = AssemblyOptions { allow_unconverged: true, ..Default::default() };
        let restoration = electric::static_correction(generated, options, 2, config, &assembly)?;
        let mut alpha = thermal::polarizability(generated, &conductor, config, kt)?;
        merge_electric_restoration(
            &mut alpha, restoration,
            "MODEL [CPCM-X post-SCF] The static polarizability includes Taylor restoration on the equilibrated conductor density.",
        );
        return Ok(alpha);
    }
    if has_iterated_basis(generated, options) || crate::solvation::cpcmx_post::requested(options) {
        return Ok(static_polarizability_and_response_with_config(generated, options, config)?.0);
    }
    if generated.magnetic_field.is_some() || options.magnetic_field.is_some() {
        return crate::magnetic::field::static_polarizability_in_field(generated, options, config);
    }
    if let Some(kt) = generated
        .electronic_state
        .electronic_kt
        .filter(|kt| *kt > 0.0)
    {
        return thermal::polarizability(generated, options, config, kt);
    }
    Ok(static_polarizability_and_response_with_config(generated, options, config)?.0)
}

/// The static polarizability of post-SCF CPCM-X in a magnetic field: the
/// conductor's plus the slope of the self-consistent model's in the strength
/// of the restoring free energy.
fn post_scf_polarizability_in_magnetic_field(
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
) -> Result<Polarizability> {
    use crate::solvation::cpcmx_post::electric::conductor_options;
    use crate::solvation::restoring_strength;
    let mut request = options.clone();
    if request.magnetic_field.is_none() {
        request.magnetic_field = generated.scc_options.magnetic_field.clone();
    }
    let in_field = crate::magnetic::field::static_polarizability_in_field;
    let mut alpha = in_field(generated, &conductor_options(options), config)?;
    let calculator =
        crate::GxtbCalculator::new(generated.scc_potential.parameters.clone());
    let molecule = &generated.scc_potential.molecule;
    let slope = restoring_strength::slope(&request, |options| {
        let state = calculator.generate_scf_state(molecule, options.clone())?;
        let part = in_field(&state, options, config)?;
        alpha.converged &= part.converged;
        alpha.max_cg_residual = alpha.max_cg_residual.max(part.max_cg_residual);
        alpha.iterations += part.iterations;
        for line in part.warnings {
            if !alpha.warnings.contains(&line) {
                alpha.warnings.push(line);
            }
        }
        Ok(part.tensor.into_iter().flatten().collect())
    })?;
    restoring_strength::add_to(alpha.tensor.iter_mut().flatten(), &slope.values);
    alpha.warnings.push(restoring_strength::note("static polarizability", &slope));
    Ok(alpha)
}

/// The raw first-order field response behind the polarizability, kept for
/// `--response-save`: per field axis the occ×virt U amplitudes and the AO
/// density derivative dP/dF. Restricted states fill `u_restricted`;
/// unrestricted states fill the per-spin fields; `dp_dfield` is always the
/// TOTAL density derivative (α+β for open shells). An iterated q-vSZP
/// state includes the AO density and amplitude response to its changing
/// basis charges in these blocks.
#[derive(Debug)]
pub struct FieldResponse {
    /// `dP_total/dF_κ` in the AO basis, κ = x, y, z.
    pub dp_dfield: Vec<Matrix>,
    /// `U^{F_κ}` occ×virt amplitudes for the restricted channel.
    pub u_restricted: Option<Vec<Matrix>>,
    /// `U^{F_κ}` occ×virt amplitudes, alpha channel (unrestricted states).
    pub u_alpha: Option<Vec<Matrix>>,
    /// `U^{F_κ}` occ×virt amplitudes, beta channel (unrestricted states).
    pub u_beta: Option<Vec<Matrix>>,
    /// `dP_α/dF_κ` in the AO basis (unrestricted states).
    pub dp_alpha: Option<Vec<Matrix>>,
    /// `dP_β/dF_κ` in the AO basis (unrestricted states).
    pub dp_beta: Option<Vec<Matrix>>,
}

/// [`static_polarizability_from_state`] that ALSO returns the response —
/// the same solves, nothing recomputed. Solver controls: the design §2.2
/// defaults ([`ResponseSolverConfig::default`]).
pub fn static_polarizability_and_response(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Result<(Polarizability, FieldResponse)> {
    static_polarizability_and_response_with_config(
        generated,
        options,
        &ResponseSolverConfig::default(),
    )
}

/// [`static_polarizability_and_response`] with explicit solver controls
/// (the artificial non-convergence gate of design §2.2 runs through here with
/// `max_iterations = 1`).
pub fn static_polarizability_and_response_with_config(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
) -> Result<(Polarizability, FieldResponse)> {
    require_molecular_polarizability(
        &generated.scc_potential.molecule,
        "the static polarizability",
    )?;
    crate::response::degenerate_shell::warn_derivatives(&*generated, "static polarizability");
    if !has_iterated_basis(generated, options) {
        return fixed_basis_polarizability_and_response(generated, options, solver_config);
    }
    let actual = generated.scc_options.clone();
    if !actual.iterate_qvszp_basis_charges || !generated.scc_converged || !generated.scf.converged {
        return Err(GxtbError::InvalidInput(
            "iterated-basis polarizability requires a converged electronic and basis-charge fixed point".into(),
        ));
    }
    // The post-SCF request may sit on either option set.
    let request = [&actual, options]
        .into_iter()
        .find(|options| crate::solvation::cpcmx_post::requested(options));
    let Some(request) = request else {
        let (alpha, field, _) = iterated_basis_response(generated, &actual, solver_config)?;
        return Ok((alpha, field));
    };
    let mut post = actual.clone();
    post.solvation = request.solvation.clone();
    let conductor = crate::solvation::cpcmx_post::electric::conductor_options(&post);
    let (mut alpha, field, _) = iterated_basis_response(generated, &conductor, solver_config)?;
    add_iterated_basis_restoration(generated, &post, &conductor, solver_config, &mut alpha)?;
    Ok((alpha, field))
}

/// The field response of an iterated q-vSZP state with the atomic charge
/// response of its outer fixed point.
fn iterated_basis_response(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
) -> Result<(Polarizability, FieldResponse, Vec<Vec<f64>>)> {
    let (mut alpha, mut field) =
        fixed_basis_polarizability_and_response(generated, options, config)?;
    let charges = super::basis_charge_response::add_static_field_feedback(
        generated, options, config, &mut alpha, &mut field,
    )?;
    Ok((alpha, field, charges))
}

/// The atomic charge response of an iterated q-vSZP state to each field axis.
pub(crate) fn iterated_basis_field_charges(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
) -> Result<Vec<Vec<f64>>> {
    let (alpha, _, charges) = iterated_basis_response(generated, options, config)?;
    if !alpha.converged {
        return Err(GxtbError::InvalidInput(
            "the field response of the iterated q-vSZP basis did not converge".into(),
        ));
    }
    Ok(charges)
}

/// The restoring part of the static polarizability on an iterated q-vSZP
/// basis: central differences in the field of the analytic restoring dipole
/// `−v·q^F`, with the leading step error removed. The outer basis-charge fixed
/// point has no second-order field response to give it in closed form.
fn add_iterated_basis_restoration(
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
    conductor: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    alpha: &mut Polarizability,
) -> Result<()> {
    const STEP: f64 = 5.0e-4;
    let molecule = generated.scc_potential.molecule.clone();
    let base = conductor.electric_field.unwrap_or([0.0; 3]);
    let mut build = conductor.clone();
    build.include_derivative_buffers = false;
    build.initial_density = Some(generated.scf.density.clone());
    build.initial_spin_density = generated
        .unrestricted_scf
        .as_ref()
        .map(|u| (u.alpha_density.clone(), u.beta_density.clone()));
    build.scc_charge_tolerance = build.scc_charge_tolerance.min(1.0e-10);
    build.scf.energy_tolerance = build.scf.energy_tolerance.min(1.0e-11);
    build.scf.density_tolerance = build.scf.density_tolerance.min(1.0e-10);
    build.scf.residual_tolerance = build.scf.residual_tolerance.min(1.0e-10);
    let dipole = |axis: usize, shift: f64| -> Result<[f64; 3]> {
        let mut options_at = build.clone();
        let mut field = base;
        field[axis] += shift;
        options_at.electric_field = Some(field);
        let mut state = crate::integrals::generate_qvszp_scf_state(
            &generated.scc_potential.parameters,
            &molecule,
            &options_at,
        )?;
        if !state.scf.converged || !state.scc_converged {
            return Err(GxtbError::InvalidInput(
                "the displaced field of the iterated-basis restoring polarizability did not converge"
                    .into(),
            ));
        }
        let mut post = options.clone();
        post.electric_field = Some(field);
        crate::solvation::cpcmx_post::electric::dipole_correction(&mut state, &post, config)
    };
    let mut columns = [[0.0; 3]; 3];
    for (axis, column) in columns.iter_mut().enumerate() {
        for (step, weight) in [(STEP, -1.0 / 3.0), (0.5 * STEP, 4.0 / 3.0)] {
            let (plus, minus) = (dipole(axis, step)?, dipole(axis, -step)?);
            for (value, (p, m)) in column.iter_mut().zip(plus.iter().zip(&minus)) {
                *value += weight * (p - m) / (2.0 * step);
            }
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            alpha.tensor[i][j] += 0.5 * (columns[i][j] + columns[j][i]);
        }
    }
    alpha.warnings.push(format!(
        "MODEL [CPCM-X post-SCF] The restoring part of the static polarizability on the iterated q-vSZP basis is a field difference of its analytic dipole (steps {STEP:.1e} and {:.1e} au). The amplitude export differentiates the conductor density.",
        0.5 * STEP
    ));
    Ok(())
}

pub(crate) fn has_iterated_basis(
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
) -> bool {
    generated.scc_options.iterate_qvszp_basis_charges || options.iterate_qvszp_basis_charges
}

fn merge_electric_restoration(
    alpha: &mut Polarizability,
    restoration: crate::solvation::cpcmx_post::electric::ElectricCorrection,
    note: &str,
) {
    for (i, row) in alpha.tensor.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
            *entry += restoration.dipole_derivative([i, j]);
        }
    }
    alpha.converged &= restoration.report.converged;
    alpha.max_cg_residual = alpha.max_cg_residual.max(restoration.report.max_residual);
    alpha.iterations += restoration.report.iterations;
    alpha.warnings.extend(restoration.report.warnings);
    alpha.warnings.push(note.into());
}

fn fixed_basis_polarizability_and_response(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
) -> Result<(Polarizability, FieldResponse)> {
    if crate::solvation::cpcmx_post::requested(options) {
        use crate::solvation::cpcmx_post::electric;
        electric::require_static_reference(&generated.scc_potential.molecule, options, 2)?;
        let conductor = electric::conductor_options(options);
        let (mut alpha, amplitudes) =
            fixed_basis_polarizability_and_response(generated, &conductor, solver_config)?;
        let assembly = AssemblyOptions {
            allow_unconverged: true,
            ..Default::default()
        };
        let restoration =
            electric::static_correction(generated, options, 2, solver_config, &assembly)?;
        merge_electric_restoration(
            &mut alpha, restoration,
            "MODEL [CPCM-X post-SCF] The static polarizability includes Taylor restoration on the conductor density. The amplitude export differentiates the conductor density.",
        );
        return Ok((alpha, amplitudes));
    }
    if generated.magnetic_field.is_some() || options.magnetic_field.is_some() {
        return Err(GxtbError::InvalidInput(
            "the real orbital-amplitude export cannot represent a finite-magnetic-field response"
                .into(),
        ));
    }
    // design §2.2 / §15 "metals / fractional occupation": both branches below
    // build their reference from the aufbau propagator, which synthesises an
    // integer filling at every electronic temperature. On a smeared state
    // that is not the filling the SCF converged, so alpha — and the IR and
    // Raman intensities assembled from it — would be the COLD response
    // wearing an analytic label. Guarded at the entry so the restricted and
    // unrestricted paths are covered by one statement.
    refuse_smeared_reference(
        &generated.electronic_state,
        "the occupied-virtual amplitude export for polarizability and its higher derivatives",
    )?;
    let mut dp_dfield: Vec<Matrix> = Vec::with_capacity(3);
    let mut u_restricted: Vec<Matrix> = Vec::new();
    let mut u_alpha: Vec<Matrix> = Vec::new();
    let mut u_beta: Vec<Matrix> = Vec::new();
    let mut dp_alpha: Vec<Matrix> = Vec::new();
    let mut dp_beta: Vec<Matrix> = Vec::new();
    let density_total = generated
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| missing("converged density"))?;
    let field_ops = field_coupling_operators(&mut generated.scc_potential, density_total)?;

    let state = &generated.electronic_state;
    let overlap = state.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
    let mut tensor = [[0.0; 3]; 3];
    // Convergence report over the three solves (design §2.2).
    let mut report = ResponseReport::new();

    if state.alpha_density.is_some() {
        let alpha_fock = state
            .alpha_fock
            .as_ref()
            .ok_or_else(|| missing("alpha Fock"))?;
        let beta_fock = state
            .beta_fock
            .as_ref()
            .ok_or_else(|| missing("beta Fock"))?;
        let alpha_electrons = state
            .alpha_electron_count
            .ok_or_else(|| missing("alpha electron count"))?;
        let beta_electrons = state
            .beta_electron_count
            .ok_or_else(|| missing("beta electron count"))?;
        let base_alpha = state
            .alpha_density
            .as_ref()
            .ok_or_else(|| missing("alpha density"))?;
        let base_beta = state
            .beta_density
            .as_ref()
            .ok_or_else(|| missing("beta density"))?;
        let system = UcphfSystem::from_converged(
            alpha_fock,
            beta_fock,
            overlap,
            alpha_electrons,
            beta_electrons,
        )?;
        // Unified solver, identity preconditioner (the retired unpreconditioned
        // `UcphfSystem::solve` loop, bit-identical).
        // The π-shell turn of a nearly linear radical is settled first
        // (`soft_reference::settle_soft_turn`; nothing for other molecules).
        let (response_system, turn) =
            crate::response::soft_reference::unrestricted_field_system(generated, &system)?;
        let mut kernel = |da: &Matrix, db: &Matrix| {
            ucphf_analytic_kernel_apply(
                state,
                &mut generated.scc_potential,
                options,
                base_alpha,
                base_beta,
                da,
                db,
            )
        };
        let response_system = {
            let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                let (da, db) = dp.pair()?;
                let (ka, kb) = kernel(da, db)?;
                Ok(Density::unrestricted(ka, kb))
            };
            crate::response::soft_reference::settle_soft_turn(
                response_system,
                turn,
                &mut solver_kernel,
                solver_config,
            )?
        };
        for kappa in 0..3 {
            let rhs = SpinPair {
                alpha: operator_ov_rhs(&system.alpha, &field_ops[kappa])?,
                beta: operator_ov_rhs(&system.beta, &field_ops[kappa])?,
            }
            .scaled(-1.0);
            let solution = {
                let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                    let (da, db) = dp.pair()?;
                    let (ka, kb) = kernel(da, db)?;
                    Ok(Density::unrestricted(ka, kb))
                };
                solver::solve(
                    &response_system,
                    &mut solver_kernel,
                    &Amplitude::from_ov_matrices(&response_system, &[&rhs.alpha, &rhs.beta])?,
                    &field_label(kappa),
                    solver_config,
                )?
            };
            report.absorb(&solution);
            let [alpha_u, beta_u]: [Matrix; 2] = solution
                .amplitudes
                .to_ov_matrices(&response_system)?
                .try_into()
                .map_err(|_| missing("two spin amplitude blocks"))?;
            let u = SpinPair {
                alpha: alpha_u,
                beta: beta_u,
            };
            let dp = system.amplitudes_to_ao_densities(&u)?;
            let mut dp_total = dp.alpha.clone();
            dp_total.add_assign(&dp.beta)?;
            for (lambda, op) in field_ops.iter().enumerate() {
                tensor[lambda][kappa] = -trace_dot(&dp_total, op);
            }
            dp_dfield.push(dp_total);
            u_alpha.push(u.alpha);
            u_beta.push(u.beta);
            dp_alpha.push(dp.alpha);
            dp_beta.push(dp.beta);
        }
    } else {
        let fock = state.fock.as_ref().ok_or_else(|| missing("Fock"))?;
        let electrons = state
            .electron_count
            .ok_or_else(|| missing("electron count"))?;
        let propagator =
            OccVirtResponsePropagator::from_converged_restricted(fock, overlap, electrons)?;
        // Unified solver, Jacobi PCG (the retired `solve_cphf` loop, bit-identical).
        let response_system = ResponseSystem::molecular_restricted(&propagator)?;
        let mut kernel = |dp: &Matrix| {
            cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, options, dp)
        };
        for kappa in 0..3 {
            let rhs = operator_ov_rhs(&propagator, &field_ops[kappa])?.scaled(-1.0);
            let solution = {
                let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                    Ok(Density::restricted(kernel(dp.single()?)?))
                };
                solver::solve(
                    &response_system,
                    &mut solver_kernel,
                    &Amplitude::from_ov_matrices(&response_system, &[&rhs])?,
                    &field_label(kappa),
                    solver_config,
                )?
            };
            report.absorb(&solution);
            let u = solution
                .amplitudes
                .to_ov_matrices(&response_system)?
                .remove(0);
            let dp = propagator.amplitudes_to_ao_density(&u)?;
            for (lambda, op) in field_ops.iter().enumerate() {
                tensor[lambda][kappa] = -trace_dot(&dp, op);
            }
            dp_dfield.push(dp);
            u_restricted.push(u);
        }
    }
    // Forward the warnings to the sink (stdout by default) AND carry them.
    report.emit();
    let response = FieldResponse {
        dp_dfield,
        u_restricted: (!u_restricted.is_empty()).then_some(u_restricted),
        u_alpha: (!u_alpha.is_empty()).then_some(u_alpha),
        u_beta: (!u_beta.is_empty()).then_some(u_beta),
        dp_alpha: (!dp_alpha.is_empty()).then_some(dp_alpha),
        dp_beta: (!dp_beta.is_empty()).then_some(dp_beta),
    };
    Ok((
        Polarizability {
            tensor,
            max_cg_residual: report.max_residual,
            iterations: report.iterations,
            converged: report.converged,
            warnings: report.warnings,
        },
        response,
    ))
}

/// The perturbation name a field-response warning carries (`F(x)` …).
fn field_label(axis: usize) -> String {
    PerturbationId::ElectricField { axis }.to_string()
}

/// `H'^κ = ∂F/∂F_κ|_P` for κ = x, y, z — ANALYTIC: the production
/// field-coupling Fock per unit field (charge shell-potential map + AES
/// atomic-dipole channel, [`GeneratedSccPotential::field_coupling_fock`]).
/// Spin-independent AO operators (the field couples identically to both spin
/// Focks) and independent of the density/base field (both channels are linear
/// in `F` and constant in `P`); the `density` argument is kept for signature
/// stability. The field-direction finite difference this replaces lives on as
/// the test reference.
pub(crate) fn field_coupling_operators(
    potential: &mut GeneratedSccPotential,
    _density: &Matrix,
) -> Result<[Matrix; 3]> {
    let mut operators = Vec::with_capacity(3);
    for axis in 0..3 {
        let mut direction = [0.0; 3];
        direction[axis] = 1.0;
        operators.push(potential.field_coupling_fock(direction)?);
    }
    operators
        .try_into()
        .map_err(|_| missing("three field operators"))
}

/// Project an AO operator onto the occupied-virtual block:
/// `rhs_(a,i) = [Cᵀ H' C]_ai` (no metric term — the perturbation leaves `S`
/// untouched).
fn operator_ov_rhs(propagator: &OccVirtResponsePropagator, operator: &Matrix) -> Result<Matrix> {
    let mo = propagator.fock_to_mo(operator)?;
    let norb = propagator.num_orbitals();
    let mut rhs = Matrix::zeros(norb, norb);
    for &i in propagator.occupied() {
        for &a in propagator.virtuals() {
            rhs[(a, i)] = mo[(a, i)];
        }
    }
    Ok(rhs)
}

/// `Tr(A B)` for symmetric AO matrices (elementwise dot).
fn trace_dot(a: &Matrix, b: &Matrix) -> f64 {
    let (a, b) = (a.data(), b.data());
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0;
    for i in 0..a.len().min(b.len()) {
        acc += a[i] * b[i];
    }
    acc
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "static polarizability requires the {what} on the converged state"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::diagnostics::warning_sink;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::response::solver::WARNING_PREFIX;

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.143225],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.489554, 1.136548],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -1.489554, 1.136548],
                },
            ],
            0,
        )
        .expect("water molecule")
    }

    /// Slightly distorted planar CH3 radical (bohr), doublet — the UCPHF path.
    fn ch3() -> Molecule {
        let atom = |z: u8, position: [f64; 3]| Atom {
            atomic_number: z,
            position,
        };
        Molecule::with_charge_and_multiplicity(
            vec![
                atom(6, [0.02, -0.01, 0.06]),
                atom(1, [2.05, 0.11, -0.04]),
                atom(1, [-1.00, 1.76, 0.02]),
                atom(1, [-1.06, -1.73, -0.01]),
            ],
            0,
            2,
        )
        .expect("CH3 radical")
    }

    /// The analytic field-coupling operator equals the field-direction central
    /// difference of the production Fock (the construction it replaced) to
    /// roundoff — both field channels are linear in `F`.
    #[test]
    fn analytic_field_coupling_matches_field_difference() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = crate::integrals::GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let molecule = water();
        let mut generated = calculator
            .generate_scf_state(&molecule, options)
            .expect("water SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let step = 1.0e-3;
        for axis in 0..3 {
            let mut direction = [0.0; 3];
            direction[axis] = 1.0;
            let analytic = generated
                .scc_potential
                .field_coupling_fock(direction)
                .expect("analytic H'");
            // Field-direction central difference of the production Fock (the
            // former implementation, now the reference).
            let saved = generated.scc_potential.electric_field;
            let mut plus = [0.0; 3];
            plus[axis] = step;
            generated.scc_potential.electric_field = Some(plus);
            let (_, fock_plus) = generated
                .scc_potential
                .nonlinear_energy_and_fock(&density)
                .expect("plus Fock");
            let mut minus = [0.0; 3];
            minus[axis] = -step;
            generated.scc_potential.electric_field = Some(minus);
            let (_, fock_minus) = generated
                .scc_potential
                .nonlinear_energy_and_fock(&density)
                .expect("minus Fock");
            generated.scc_potential.electric_field = saved;
            let mut fd = fock_plus.sub(&fock_minus).expect("difference");
            fd = fd.scaled(1.0 / (2.0 * step));
            let mut worst = 0.0_f64;
            for r in 0..fd.nrows() {
                for c in 0..fd.ncols() {
                    worst = worst.max((analytic[(r, c)] - fd[(r, c)]).abs());
                }
            }
            assert!(worst < 1.0e-10, "axis {axis}: |analytic − FD| = {worst:e}");
        }
    }

    /// design §2.2 convergence-report policy, end to end on both spin paths:
    /// an artificially capped solve (one iteration per axis) is RETURNED with
    /// `converged = false`, one `WARNING [cpscf]` line per axis in the result
    /// AND in the warning sink.
    #[test]
    fn artificial_non_convergence_reaches_the_polarizability_result_and_the_sink() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = crate::integrals::GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let mut capped = ResponseSolverConfig::default();
        capped.max_iterations = 1;
        for (label, molecule) in [("water", water()), ("CH3", ch3())] {
            let mut generated = calculator
                .generate_scf_state(&molecule, options.clone())
                .expect("SCF");
            let (result, lines) = warning_sink::capture(|| {
                static_polarizability_and_response_with_config(&mut generated, &options, &capped)
            });
            let (alpha, _) = result.expect("returned, not an error");
            assert!(!alpha.converged, "{label}");
            // One warning per UNCONVERGED axis, in axis order. (The planar
            // water in this 6-AO basis has a ONE-dimensional out-of-plane
            // response sector, which a single CG step solves exactly — that
            // axis is legitimately clean and carries no warning.)
            assert!(
                !alpha.warnings.is_empty() && alpha.warnings.len() <= 3,
                "{label}: {:?}",
                alpha.warnings
            );
            let mut previous_axis: Option<usize> = None;
            for line in &alpha.warnings {
                assert!(line.starts_with(WARNING_PREFIX), "{line}");
                let axis = (0..3)
                    .find(|&axis| line.contains(&field_label(axis)))
                    .unwrap_or_else(|| panic!("{line}: names no field axis"));
                assert!(
                    previous_axis.is_none_or(|p| axis > p),
                    "{line}: out of order"
                );
                previous_axis = Some(axis);
                assert!(line.contains("after 1 iteration"), "{line}");
            }
            assert!(alpha.max_cg_residual > capped.accept_residual);
            assert_eq!(lines, alpha.warnings, "{label}: sink lines");
            eprintln!(
                "the unified response solver polarizability non-convergence line ({label}): {}",
                alpha.warnings[0]
            );

            // The default solve is clean on both channels.
            let (result, lines) = warning_sink::capture(|| {
                static_polarizability_and_response(&mut generated, &options)
            });
            let (alpha, _) = result.expect("polarizability");
            assert!(alpha.converged && alpha.warnings.is_empty(), "{label}");
            assert!(lines.is_empty(), "{label}");
            assert!(alpha.max_cg_residual < 1.0e-6);
        }
    }
}
