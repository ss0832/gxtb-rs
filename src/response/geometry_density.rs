// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `dP/dR`: the relaxed AO-density geometry derivatives, for `--response-save`.
//!
//! Per Cartesian coordinate `a` this is the FULL first-order response
//! `P_a = dP(U^a) + P_a^S` — the occ-virt CPHF orbital response plus the known
//! occ-occ metric term — i.e. exactly the density derivative whose contraction
//! with `F_R` builds the analytic Hessian's response part. The solves reuse
//! the analytic Hessian's machinery verbatim (the CPHF geometry right-hand
//! side, the analytic CPHF kernel, the fully-analytic `F_R` columns and the
//! unified response solver of `crate::response::solver`, design §2.2); nothing
//! here is a second implementation.
//!
//! # Convergence report (design §2.2)
//!
//! An unconverged-but-finite solve is RETURNED. The `_with_report` entry
//! points hand back a [`ResponseReport`] (`converged`, the `WARNING [cpscf]`
//! lines) next to the derivatives; the plain entry points forward those lines
//! to the warning sink (stdout by default) so nothing is swallowed.

use std::hash::{DefaultHasher, Hash, Hasher};

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{
    OccVirtResponsePropagator, cphf_geometry_rhs, cpscf_analytic_kernel_apply,
};
use crate::integrals::GeneratedScfOptions;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::ResponseSolverConfig;
use crate::response::perturbation::PerturbationId;
use crate::response::solver::{self, Amplitude, Density, ResponseReport, ResponseSystem};

/// All `3N` density geometry derivatives `dP/dR_a` (AO basis, `nao × nao`
/// each), coordinate order `a = 3·atom + axis`. Convergence warnings, if any,
/// go to the warning sink; see [`density_geometry_derivatives_with_report`]
/// to receive them instead.
///
/// Both spins: an open-shell reference goes through the coupled UCPHF legs
/// and this export returns the TOTAL `dP_α/dR + dP_β/dR`. A consumer that
/// needs the spins apart — the magnetization response `dm/dR`, which the sum
/// destroys — takes `density_geometry_columns_for` instead (crate-internal, so
/// it is named here rather than linked).
pub fn density_geometry_derivatives(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
) -> Result<Vec<Matrix>> {
    let (responses, report) =
        density_geometry_derivatives_with_report(calculator, molecule, scf_options)?;
    report.emit();
    Ok(responses)
}

/// [`density_geometry_derivatives`] together with the solver's
/// [`ResponseReport`] (design §2.2 convergence-report policy): `converged` is
/// the conjunction over the `3N` solves and `warnings` their `WARNING [cpscf]`
/// lines, NOT forwarded to the sink — the caller owns them.
pub fn density_geometry_derivatives_with_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
) -> Result<(Vec<Matrix>, ResponseReport)> {
    let mut options = crate::nn::path::fitted(scf_options, molecule)?;
    options.include_derivative_buffers = true;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    let coordinates: Vec<usize> = (0..3 * molecule.len()).collect();
    density_geometry_derivatives_for_with_report(
        calculator,
        molecule,
        &options,
        &mut generated,
        &coordinates,
        &ResponseSolverConfig::default(),
    )
}

/// The engine behind [`density_geometry_derivatives`], for callers that
/// already hold a generated closed-shell state (derivative buffers ON) and
/// may want only a SUBSET of coordinates — the model-Born-charge builder
/// (`crate::phonon::nac`) needs the home-cell columns of a BvK supercell,
/// not all `3N`. Convergence warnings go to the sink (see the
/// `_with_report` sibling).
pub(crate) fn density_geometry_derivatives_for(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut crate::integrals::GeneratedScfState,
    coordinates: &[usize],
) -> Result<Vec<Matrix>> {
    let (responses, report) = density_geometry_derivatives_for_with_report(
        calculator,
        molecule,
        options,
        generated,
        coordinates,
        &ResponseSolverConfig::default(),
    )?;
    report.emit();
    Ok(responses)
}

/// [`density_geometry_derivatives_for`] with explicit solver controls and the
/// [`ResponseReport`] returned instead of forwarded. The full ascending
/// coordinate list routes through the shared-setup `_all` `F_R` builder (the
/// export path, unchanged); a subset goes through the sibling builder that
/// shares the SAME precompute and parallelism
/// (`analytic_fock_geometry_derivatives_for`), so it pays for the columns it
/// asks for and nothing more.
pub(crate) fn density_geometry_derivatives_for_with_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut crate::integrals::GeneratedScfState,
    coordinates: &[usize],
    solver_config: &ResponseSolverConfig,
) -> Result<(Vec<Matrix>, ResponseReport)> {
    let (columns, report) = solve_geometry_response_columns(
        calculator,
        molecule,
        options,
        generated,
        coordinates,
        solver_config,
    )?;
    Ok((
        columns
            .into_iter()
            .map(|(_, column)| column.density)
            .collect(),
        report,
    ))
}

/// The same solve as [`density_geometry_derivatives_for_with_report`], keeping
/// the WHOLE column rather than projecting it to the total density.
///
/// A consumer that needs the per-spin response on an open-shell reference
/// (`dm/dR = dP_α/dR − dP_β/dR`, which the total destroys) takes this entry
/// instead. It is the same body, so the two cannot drift.
///
/// # Errors
/// As [`solve_geometry_response_columns`].
pub(crate) fn density_geometry_columns_for(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut crate::integrals::GeneratedScfState,
    coordinates: &[usize],
    solver_config: &ResponseSolverConfig,
) -> Result<(Vec<GeometryResponseColumn>, ResponseReport)> {
    let (columns, report) = solve_geometry_response_columns(
        calculator,
        molecule,
        options,
        generated,
        coordinates,
        solver_config,
    )?;
    Ok((
        columns.into_iter().map(|(_, column)| column).collect(),
        report,
    ))
}

/// The iterated basis (experimental, outside g-xTB): its state carries buffers
/// on the coupled basis-charge derivative, while its options would hand the
/// F_R columns the cold EEQ-BC one — a mixed derivative. The coupled response
/// itself calls the engine with the rebuilt (non-iterating) options, which is
/// the consistent route.
fn refuse_iterated_basis(options: &GeneratedScfOptions) -> Result<()> {
    if options.iterate_qvszp_basis_charges {
        return Err(GxtbError::NotImplemented {
            feature: "dP/dR (and the analytic Hessian and APT built on it) with the ITERATED \
                      q-vSZP basis: the F_R columns would take the cold EEQ-BC basis-charge \
                      derivative while the state carries the coupled one. The numerical Hessian \
                      (--hessian-numerical) covers this basis"
                .into(),
            stage: "the q-vSZP basis-charge response (v0.4.2; only the gradient is wired)".into(),
        });
    }
    Ok(())
}

/// The solving core of [`density_geometry_derivatives_for_with_report`],
/// returning the AMPLITUDE alongside the density and tagging each result with
/// its coordinate — what [`GeometryResponseCache`] stores.
///
/// The body is the one that always ran; the `_with_report` entry above is now
/// a projection of it, so there is still exactly ONE `U^{(R)}` assembly in the
/// crate and the cache cannot drift from the uncached route.
pub(crate) fn solve_geometry_response_columns(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut crate::integrals::GeneratedScfState,
    coordinates: &[usize],
    solver_config: &ResponseSolverConfig,
) -> Result<(Vec<(usize, GeometryResponseColumn)>, ResponseReport)> {
    let ndof = 3 * molecule.len();
    refuse_iterated_basis(options)?;
    if generated.electronic_state.alpha_density.is_some() {
        return solve_geometry_response_columns_unrestricted(
            calculator,
            molecule,
            options,
            generated,
            coordinates,
            solver_config,
            ndof,
        );
    }
    for &coordinate in coordinates {
        if coordinate >= ndof {
            return Err(GxtbError::InvalidInput(format!(
                "dP/dR coordinate {coordinate} out of range (3N = {ndof})"
            )));
        }
    }
    let missing = |what: &str| GxtbError::InvalidInput(format!("dP/dR requires {what}"));
    // Owned copy: the F_R builders below reborrow `generated` while the
    // density is passed alongside.
    let density = generated
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| missing("the converged density"))?
        .clone();

    let fock_geometry: Vec<(usize, Matrix)> =
        if coordinates.len() == ndof && coordinates.iter().enumerate().all(|(i, &c)| i == c) {
            crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_all(
                calculator, molecule, options, generated, &density,
            )?
            .into_iter()
            .enumerate()
            .collect()
        } else {
            // Subset: the SAME shared-precompute + parallel builder the full path
            // uses (looping the single-coordinate entry point would rebuild
            // `FockGeometryShared` per column — the documented O(N) redundancy).
            crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_for(
                calculator,
                molecule,
                options,
                generated,
                &density,
                coordinates,
            )?
            .into_iter()
            .zip(coordinates.iter().copied())
            .map(|(column, coordinate)| (coordinate, column))
            .collect()
        };

    let fock = generated
        .electronic_state
        .fock
        .as_ref()
        .ok_or_else(|| missing("the converged Fock"))?;
    let overlap = generated
        .electronic_state
        .overlap
        .as_ref()
        .ok_or_else(|| missing("the overlap"))?;
    let overlap_derivatives = generated
        .electronic_state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("overlap derivatives (derivative buffers)"))?;

    // Valence electron count = round(Tr(P S)), the relaxed pipeline's rule.
    let mut trace = 0.0;
    for i in 0..density.nrows() {
        for j in 0..density.ncols() {
            trace += density[(i, j)] * overlap[(j, i)];
        }
    }
    let electrons = trace.round() as usize;
    crate::hessian::cpscf::refuse_smeared_reference(
        &generated.electronic_state,
        "the relaxed density derivative dP/dR",
    )?;
    let propagator =
        OccVirtResponsePropagator::from_converged_restricted(fock, overlap, electrons)?;
    // The unified response system (design §2.2 (the unified response solver): the same Jacobi-PCG
    // loop as the retired `solve_cphf`, bit-identical).
    let system = ResponseSystem::molecular_restricted(&propagator)?;

    // the periodic AES F_R (design §15(e)): under the DIAG_PERIODIC_AES_FR_FD switch the periodic
    // `F_R` columns above carry the retired cell-preserving finite-difference
    // AES rows, and then `dP/dR` is not an analytic derivative however well
    // the CPHF converged (in production the columns are analytic and this is
    // `None`). Asked BEFORE the kernel closure takes its mutable borrow of
    // `generated`, and recorded on the report below, so every consumer — the
    // APT, the model Born charges, the LO-TO term — inherits the label
    // instead of each deciding for itself.
    let inherited = crate::response::cubic_force::periodic_aes_fd_rows(molecule, generated);
    let state = &generated.electronic_state;
    let mut kernel =
        |dp: &Matrix| cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, options, dp);

    let mut report = ResponseReport::new();
    if let Some(step) = inherited {
        report.inherit_finite_difference(
            step,
            "periodic AES: DIAG_PERIODIC_AES_FR_FD put the retired cell-preserving \
             finite-difference AES rows (aes_mult / charge.aes) into the F_R columns behind dP/dR",
        );
    }
    let mut responses = Vec::with_capacity(fock_geometry.len());
    for (coordinate, fr_column) in &fock_geometry {
        let overlap_derivative = &overlap_derivatives[*coordinate];
        // `P_a = dP(U^a) + P_a^S`: the retired `cphf_density_response` steps,
        // with the solve through the unified solver. An unconverged-but-finite
        // solve is RETURNED with its warning (convergence-report policy).
        let rhs = cphf_geometry_rhs(&propagator, &mut kernel, fr_column, overlap_derivative)?
            .scaled(-1.0);
        let solution = {
            let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                Ok(Density::restricted(kernel(dp.single()?)?))
            };
            solver::solve(
                &system,
                &mut solver_kernel,
                &Amplitude::from_ov_matrices(&system, &[&rhs])?,
                &geometry_label(*coordinate),
                solver_config,
            )?
        };
        report.absorb(&solution);
        let u = solution.amplitudes.to_ov_matrices(&system)?.remove(0);
        let mut response = propagator.amplitudes_to_ao_density(&u)?;
        response.add_assign(&propagator.metric_density_response(overlap_derivative)?)?;
        responses.push((
            *coordinate,
            GeometryResponseColumn {
                density: response,
                amplitude: Some(u),
                spin: None,
            },
        ));
    }
    Ok((responses, report))
}

/// Total AO-density geometry response at fixed spin electron counts and
/// electronic temperature. The same finite-temperature propagators also
/// produce the density responses entering the analytic Hessian.
pub(crate) fn thermal_total_density_geometry_derivatives(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut crate::integrals::GeneratedScfState,
    kt: f64,
    solver: &ResponseSolverConfig,
) -> Result<(Vec<Matrix>, ResponseReport)> {
    use crate::hessian::cpscf_uhf::PreparedUcphfKernel;
    use crate::hessian::fock_geometry::{
        analytic_fock_geometry_derivatives_all, analytic_spin_fock_geometry_derivatives,
    };
    use crate::hessian::metallic::{MolecularSmearedState, UnrestrictedSmearedState};
    use rayon::prelude::*;

    let state = &generated.electronic_state;
    let missing = |name| {
        GxtbError::InvalidInput(format!(
            "finite-temperature density geometry response requires {name}"
        ))
    };
    let overlap = state
        .overlap
        .as_ref()
        .ok_or_else(|| missing("the overlap"))?;
    let derivatives = state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("overlap derivative buffers"))?;
    let ndof = 3 * molecule.len();
    if derivatives.len() != ndof {
        return Err(missing("one overlap derivative per Cartesian coordinate"));
    }

    let mut report = ResponseReport::new();
    let mut columns = Vec::with_capacity(ndof);
    if let Some(p_alpha) = &state.alpha_density {
        let p_beta = state
            .beta_density
            .as_ref()
            .ok_or_else(|| missing("the beta density"))?;
        let alpha_fock = state
            .alpha_fock
            .as_ref()
            .ok_or_else(|| missing("the alpha Fock matrix"))?;
        let beta_fock = state
            .beta_fock
            .as_ref()
            .ok_or_else(|| missing("the beta Fock matrix"))?;
        let n_alpha = state
            .alpha_electron_count
            .ok_or_else(|| missing("the alpha electron count"))?;
        let n_beta = state
            .beta_electron_count
            .ok_or_else(|| missing("the beta electron count"))?;
        let fock_derivatives = (0..ndof)
            .into_par_iter()
            .map(|coordinate| {
                analytic_spin_fock_geometry_derivatives(
                    calculator, molecule, options, generated, p_alpha, p_beta, coordinate,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let propagator = UnrestrictedSmearedState::from_converged(
            alpha_fock, beta_fock, overlap, n_alpha, n_beta, kt,
        )?;
        let kernel = PreparedUcphfKernel::new(
            state,
            &mut generated.scc_potential,
            options,
            p_alpha,
            p_beta,
        )?;
        let mut apply = |a: &Matrix, b: &Matrix| kernel.apply(a, b);
        for (coordinate, ((alpha, beta), ds)) in
            fock_derivatives.iter().zip(derivatives).enumerate()
        {
            let perturbation = geometry_label(coordinate);
            let solution = propagator.solve(alpha, beta, ds, &mut apply, &perturbation, solver)?;
            report.absorb_summary(
                solver::SolveSummary {
                    perturbation,
                    residual: solution.residual,
                    iterations: solution.iterations,
                    converged: solution.converged,
                },
                &solution.warnings,
            );
            let mut total = solution.density_alpha;
            total.add_assign(&solution.density_beta)?;
            columns.push(total);
        }
    } else {
        let density = state
            .density
            .as_ref()
            .ok_or_else(|| missing("the density"))?;
        let fock = state
            .fock
            .as_ref()
            .ok_or_else(|| missing("the Fock matrix"))?;
        // Match the reference particle number used by the analytic Hessian.
        let electrons = density.trace_product(overlap)?.round() as usize;
        let fock_derivatives = analytic_fock_geometry_derivatives_all(
            calculator, molecule, options, generated, density,
        )?;
        let propagator =
            MolecularSmearedState::from_converged_restricted(fock, overlap, electrons, kt)?;
        let mut apply = |dp: &Matrix| {
            cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, options, dp)
        };
        for (coordinate, (df, ds)) in fock_derivatives.iter().zip(derivatives).enumerate() {
            let perturbation = geometry_label(coordinate);
            let solution = propagator.solve(df, ds, &mut apply, &perturbation, solver)?;
            report.absorb_summary(
                solver::SolveSummary {
                    perturbation,
                    residual: solution.residual,
                    iterations: solution.iterations,
                    converged: solution.converged,
                },
                &solution.warnings,
            );
            columns.push(solution.density);
        }
    }
    Ok((columns, report))
}

/// The OPEN-SHELL `dP/dR` columns (the open-shell frozen-kernel engine).
///
/// # Why this is a projection and not a new solve
///
/// The coupled per-spin UCPHF nuclear legs are already production code:
/// [`crate::response::assembly_2np1::nuclear_first_order_legs_unrestricted`]
/// builds the per-spin analytic `F_R^σ`, applies the coupled kernel for the
/// right-hand side and solves through the same the unified response solver, and it has four
/// consumers (the open-shell periodic Hessian, the open-shell cubic force
/// constants twice, and the open-shell analytic `dα/dR`). Each
/// [`FirstOrderLeg`] it returns already carries BOTH the completed rotation
/// `U^{a,σ}` and the AO density response `P^{a,σ}`, which are exactly the two
/// fields a [`GeometryResponseColumn`] holds. So the only thing that was ever
/// missing here was the projection from one to the other — not a solver, not
/// an equation, and not "the open-shell density response".
///
/// The legs are solved for ALL `3N` coordinates because the coupled solve is
/// not separable per column the way the restricted one is; a subset request is
/// served by filtering afterwards.
///
/// # Errors
/// A missing spin density or derivative buffer; a solver error; a coordinate
/// out of range.
#[allow(clippy::too_many_arguments)]
fn solve_geometry_response_columns_unrestricted(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut crate::integrals::GeneratedScfState,
    coordinates: &[usize],
    solver_config: &ResponseSolverConfig,
    ndof: usize,
) -> Result<(Vec<(usize, GeometryResponseColumn)>, ResponseReport)> {
    for &coordinate in coordinates {
        if coordinate >= ndof {
            return Err(GxtbError::InvalidInput(format!(
                "dP/dR coordinate {coordinate} out of range (3N = {ndof})"
            )));
        }
    }
    crate::hessian::cpscf::refuse_smeared_reference(
        &generated.electronic_state,
        "the open-shell relaxed density derivative dP/dR",
    )?;
    let system = crate::response::assembly_2np1::unrestricted_system(generated)?;
    let response_system = ResponseSystem::molecular_unrestricted(&system)?;
    let (legs, status) = crate::response::assembly_2np1::nuclear_first_order_legs_unrestricted(
        calculator,
        molecule,
        options,
        generated,
        &system,
        &response_system,
        solver_config,
    )?;
    let [alpha_legs, beta_legs] = legs;
    if alpha_legs.len() != ndof || beta_legs.len() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "open-shell dP/dR legs".to_string(),
            expected: format!("{ndof} coordinates per spin"),
            actual: format!("{} α and {} β", alpha_legs.len(), beta_legs.len()),
        });
    }
    // The coupled solve reports ONE folded status for all `3N` legs rather
    // than a summary per column, so it is absorbed once under a name that says
    // so — inventing per-coordinate summaries would misreport where an
    // unconverged residual came from.
    let mut report = ResponseReport::new();
    report.absorb_summary(
        crate::response::solver::SolveSummary {
            perturbation: "dP/dR (coupled UCPHF, all 3N legs)".to_string(),
            residual: status.max_residual,
            iterations: status.iterations,
            converged: status.converged,
        },
        &[],
    );
    let mut responses = Vec::with_capacity(coordinates.len());
    for &coordinate in coordinates {
        let alpha = &alpha_legs[coordinate];
        let beta = &beta_legs[coordinate];
        let mut total = alpha.density.clone();
        total.add_assign(&beta.density)?;
        responses.push((
            coordinate,
            GeometryResponseColumn {
                density: total,
                // Per spin, and in `spin` — there is no single restricted
                // amplitude this column could honestly report.
                amplitude: None,
                spin: Some(SpinGeometryResponse {
                    alpha: alpha.density.clone(),
                    beta: beta.density.clone(),
                    alpha_amplitude: alpha.rotation.clone(),
                    beta_amplitude: beta.rotation.clone(),
                }),
            },
        ));
    }
    Ok((responses, report))
}

// ---------------------------------------------------------------------------
// design §12 (response caching and streaming (ii)): ONE geometry-response cache, shared across consumers
// ---------------------------------------------------------------------------

/// The SPIN-RESOLVED half of an open-shell geometry-response column.
///
/// # Why the total density is not enough
///
/// `GeometryResponseColumn::density` is the TOTAL `dP/dR`, and on an open
/// shell that is `dP_α/dR + dP_β/dR`. Summing the spins destroys the
/// magnetization response `dm/dR = dP_α/dR − dP_β/dR`, which is exactly what
/// the spin sector depends on: `E_spin = ½ mᵀ W m` is identically zero at
/// `P_α = P_β`, so a consumer handed only the sum sees a structural zero and
/// cannot tell it from a converged answer. The pair is therefore carried
/// BESIDE the sum rather than reconstructed from it.
#[derive(Clone, Debug)]
pub struct SpinGeometryResponse {
    /// `dP_α/dR_a` in the AO basis.
    pub alpha: Matrix,
    /// `dP_β/dR_a` in the AO basis.
    pub beta: Matrix,
    /// The α occ-virt amplitude `U^{a,α}`.
    pub alpha_amplitude: Matrix,
    /// The β occ-virt amplitude `U^{a,β}`.
    pub beta_amplitude: Matrix,
}

/// One converged geometry-response column.
#[derive(Clone, Debug)]
pub struct GeometryResponseColumn {
    /// `dP/dR_a = dP(U^a) + P_a^S` in the AO basis — what the APT, the
    /// model-Born-charge builder and `--response-save` read. On an open-shell
    /// reference this is the SUM over spins, and [`Self::spin`] carries the
    /// pair it is the sum of.
    pub density: Matrix,
    /// The occ-virt amplitude `U^a` the density was built from. `None` for a
    /// column inserted by a consumer that holds the density but not the
    /// amplitude, and for an OPEN-SHELL column, whose amplitude is per spin
    /// and lives in [`Self::spin`].
    pub amplitude: Option<Matrix>,
    /// The per-spin response on an open-shell reference; `None` on a closed
    /// shell, where `dP_α = dP_β = ½ dP` carries no extra information.
    pub spin: Option<SpinGeometryResponse>,
}

/// The identity of the converged state a cache belongs to.
///
/// The occupied density does not determine the virtual spectrum or the
/// response kernel. The key includes the spin-resolved SCF pencil and the
/// reference matrices and overlap derivatives used to form the response.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeometryResponseKey {
    atoms: Vec<(u8, [u64; 3])>,
    charge: i32,
    multiplicity: u8,
    cell: Option<([[u64; 3]; 3], [bool; 3])>,
    reference_digest: u64,
}

fn hash_matrix(hasher: &mut DefaultHasher, matrix: Option<&Matrix>) {
    matrix.is_some().hash(hasher);
    if let Some(matrix) = matrix {
        matrix.nrows().hash(hasher);
        matrix.ncols().hash(hasher);
        for &value in matrix.data() {
            value.to_bits().hash(hasher);
        }
    }
}

impl GeometryResponseKey {
    /// Read the key off a generated state.
    ///
    /// # Errors
    ///
    /// [`GxtbError::InvalidInput`] when the state carries no converged
    /// density (the key would then not identify anything).
    pub fn of(
        molecule: &Molecule,
        generated: &crate::integrals::GeneratedScfState,
    ) -> Result<Self> {
        let state = &generated.electronic_state;
        if &generated.scc_potential.molecule != molecule || state.density.is_none() {
            return Err(GxtbError::InvalidInput(
                "a geometry-response cache key needs a converged density on the supplied molecule or cell".into(),
            ));
        }
        let mut digest = DefaultHasher::new();
        for matrix in [
            &state.density,
            &state.alpha_density,
            &state.beta_density,
            &state.fock,
            &state.alpha_fock,
            &state.beta_fock,
            &state.overlap,
            &state.h0_hamiltonian,
            &state.h0_scaled_overlap,
            &state.h0_anisotropy,
            &state.charge_gamma2,
            &state.charge_tau3,
            &state.acp_projector_overlap,
            &state.aes_kernel,
            &state.mfx_overlap,
            &state.mfx_gamma,
            &state.mfx_bocorr,
            &state.mfx_post_scale,
            &state.ofx_lambda,
            &state.ofx_lambda_base,
        ] {
            hash_matrix(&mut digest, matrix.as_ref());
        }
        for matrices in [
            &state.overlap_derivatives,
            &state.h0_scaled_overlap_derivatives,
            &state.h0_hamiltonian_derivatives,
            &state.h0_anisotropy_derivatives,
            &state.charge_gamma2_derivatives,
            &state.charge_tau3_derivatives,
            &state.acp_projector_overlap_derivatives,
            &state.aes_kernel_derivatives,
            &state.mfx_overlap_derivatives,
            &state.mfx_gamma_derivatives,
            &state.mfx_bocorr_derivatives,
            &state.ofx_lambda_derivatives,
        ] {
            matrices.as_ref().map(Vec::len).hash(&mut digest);
            for matrix in matrices.iter().flatten() {
                hash_matrix(&mut digest, Some(matrix));
            }
        }
        [
            state.electron_count,
            state.alpha_electron_count,
            state.beta_electron_count,
        ]
        .hash(&mut digest);
        state.electronic_kt.map(f64::to_bits).hash(&mut digest);
        Ok(Self {
            atoms: molecule
                .atoms()
                .iter()
                .map(|atom| {
                    (
                        atom.atomic_number,
                        [
                            atom.position[0].to_bits(),
                            atom.position[1].to_bits(),
                            atom.position[2].to_bits(),
                        ],
                    )
                })
                .collect(),
            charge: molecule.total_charge(),
            multiplicity: molecule.spin_multiplicity(),
            cell: molecule.cell().map(|cell| {
                (
                    cell.vectors().map(|vector| vector.map(f64::to_bits)),
                    cell.periodicity().axes(),
                )
            }),
            reference_digest: digest.finish(),
        })
    }
}

/// The shared `U^{(R)}` / `dP/dR` cache of design §12 (response caching and streaming (ii)).
///
/// # What it is for
///
/// The geometry density response is solved `3N` times per consumer, and an
/// `--ir` run has two consumers in a row: the analytic Hessian
/// ([`crate::hessian::analytic_hessian_report`]) and the analytic APT
/// ([`crate::response::apt::analytic_apt`]). They solve the SAME `3N` columns
/// around the SAME converged state with the SAME solver controls, so the
/// second set was pure duplicate work. This cache is the object that makes
/// the Hessian's columns available to the APT: the Hessian FILLS it as it
/// goes (its loop is untouched — it inserts what it already computed), and
/// the APT READS it instead of solving.
///
/// # Bit-identity
///
/// A cached column is the column the uncached route would have produced, bit
/// for bit: the two paths build the same `F_R` (through
/// `hessian::fock_geometry::analytic_fock_geometry_derivatives_all`), the same
/// propagator, the same kernel closure and the same right-hand side, and call
/// the same [`solver::solve`] with the same [`ResponseSolverConfig`] and the
/// same perturbation label. `response::apt`'s
/// `the_cache_reproduces_the_uncached_hessian_and_apt_bit_for_bit` asserts
/// exactly that with `to_bits`.
///
/// # What it refuses
///
/// A cache is bound to its generated response reference, parameters, and
/// [`ResponseSolverConfig`]. Handing it a different state or different solver
/// controls is an [`GxtbError::InvalidInput`] naming the mismatch, not a
/// silent re-solve: a silently re-solved column would make the saving
/// invisible AND could return a column solved around a different reference.
///
/// # Convergence (design §2.2)
///
/// [`Self::report`] is the union of the reports of every solve the cache
/// performed OR absorbed, in insertion order, so a consumer reading a reused
/// column still sees the `converged` flag and the `WARNING [cpscf]` lines of
/// the solve that produced it. Nothing is swallowed by reuse.
///
/// # Cost, stated plainly
///
/// A full cache holds `3N` `nao × nao` densities plus `3N` `n_occ × n_virt`
/// amplitudes — `O(3N·nao²)` residency, which is the class of object the design notes
/// §12 response caching and streaming(iv) spent its increments REMOVING (192 MiB of densities and
/// ~48 MiB of amplitudes at 126 atoms / nao 252). It is therefore OPT-IN:
/// `hessian::analytic_hessian_report` allocates none, and only a caller with
/// a second consumer lined up asks for one. For that caller the densities are
/// not new — the APT's own `density_geometry_derivatives_for` was
/// materializing the same `3N` matrices — so the trade is `3N` fewer solves
/// for the amplitudes alone. A future consumer that wants only the densities
/// should get a mode that drops [`GeometryResponseColumn::amplitude`].
#[derive(Debug)]
pub struct GeometryResponseCache {
    key: GeometryResponseKey,
    parameters: crate::parameters::ParameterStore,
    state_options: GeneratedScfOptions,
    ndof: usize,
    solver_config: ResponseSolverConfig,
    columns: std::collections::BTreeMap<usize, GeometryResponseColumn>,
    report: ResponseReport,
    solved: usize,
    reused: usize,
}

impl GeometryResponseCache {
    /// An empty cache bound to `generated`'s state and to `solver_config`.
    pub fn new(
        molecule: &Molecule,
        generated: &crate::integrals::GeneratedScfState,
        solver_config: &ResponseSolverConfig,
    ) -> Result<Self> {
        Ok(Self {
            key: GeometryResponseKey::of(molecule, generated)?,
            parameters: generated.scc_potential.parameters.clone(),
            state_options: generated.scc_options.clone(),
            ndof: 3 * molecule.len(),
            solver_config: *solver_config,
            columns: std::collections::BTreeMap::new(),
            report: ResponseReport::new(),
            solved: 0,
            reused: 0,
        })
    }

    pub(crate) fn solver_config(&self) -> &ResponseSolverConfig {
        &self.solver_config
    }

    /// The state this cache belongs to.
    pub fn key(&self) -> &GeometryResponseKey {
        &self.key
    }

    /// How many columns the cache SOLVED (the ones that cost a CPHF solve).
    pub fn solved(&self) -> usize {
        self.solved
    }

    /// How many column requests were served from an already-present column —
    /// the measured saving.
    pub fn reused(&self) -> usize {
        self.reused
    }

    /// Which coordinates are held.
    pub fn cached_coordinates(&self) -> Vec<usize> {
        self.columns.keys().copied().collect()
    }

    /// The union report (design §2.2) of every solve behind the cached columns.
    pub fn report(&self) -> &ResponseReport {
        &self.report
    }

    /// One cached column, or `None`.
    pub fn column(&self, coordinate: usize) -> Option<&GeometryResponseColumn> {
        self.columns.get(&coordinate)
    }

    /// Refuse solver controls that are not the ones this cache was built with
    /// — a column solved to a different tolerance is a different column, and
    /// reusing it would hide that.
    pub fn require_solver_config(&self, solver_config: &ResponseSolverConfig) -> Result<()> {
        if solver_config != &self.solver_config {
            return Err(GxtbError::InvalidInput(
                "the geometry-response cache was built with different solver controls; \
                 reusing a column solved to a different tolerance would hide the difference \
                 — use a fresh cache"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Refuse a state that is not this cache's.
    pub fn require_same_state(
        &self,
        molecule: &Molecule,
        generated: &crate::integrals::GeneratedScfState,
    ) -> Result<()> {
        let key = GeometryResponseKey::of(molecule, generated)?;
        if key != self.key
            || generated.scc_options != self.state_options
            || !self
                .parameters
                .has_same_arrays(&generated.scc_potential.parameters)
        {
            return Err(GxtbError::InvalidInput(
                "the geometry-response cache belongs to a different converged state or \
                 Hamiltonian; use a cache for the supplied reference"
                    .into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn require_response_inputs(
        &self,
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        generated: &crate::integrals::GeneratedScfState,
    ) -> Result<()> {
        refuse_iterated_basis(options)?;
        self.require_same_state(molecule, generated)?;
        let mut resolved = options.clone();
        // The generator fills missing EEQ charge derivatives and forwards the
        // calculator's repulsion controls before constructing the SCF.
        if resolved.initial_charge_derivatives.is_none() && resolved.initial_charges.is_none() {
            resolved
                .initial_charge_derivatives
                .clone_from(&self.state_options.initial_charge_derivatives);
        }
        resolved.include_repulsion_scc_feedback &= calculator.options().include_repulsion;
        resolved.repulsion_scc_cutoff_bohr = calculator.options().repulsion_cutoff_bohr;
        if !self.parameters.has_same_arrays(calculator.parameters())
            || resolved != self.state_options
        {
            return Err(GxtbError::InvalidInput(
                "the geometry-response request has different parameters or settings from the \
                 cached SCF reference"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Record a column a CONSUMER solved (the analytic Hessian does this as
    /// its own `U^{(R)}` loop runs, so the Hessian pays for its solves exactly
    /// once and the APT pays for none).
    ///
    /// `summary` is the solve's [`solver::SolveSummary`] and `warnings` its
    /// `WARNING [cpscf]` lines, so the cache's report is the same report the
    /// solver produced. Re-inserting a coordinate is a no-op (the first
    /// insertion wins) — never a second, differently-ordered copy.
    pub fn insert_solved(
        &mut self,
        coordinate: usize,
        column: GeometryResponseColumn,
        summary: &solver::SolveSummary,
        warnings: &[String],
    ) -> Result<()> {
        if coordinate >= self.ndof {
            return Err(GxtbError::InvalidInput(format!(
                "geometry-response cache: coordinate {coordinate} out of range (3N = {})",
                self.ndof
            )));
        }
        if self.columns.contains_key(&coordinate) {
            return Ok(());
        }
        self.columns.insert(coordinate, column);
        self.report.absorb_summary(summary.clone(), warnings);
        self.solved += 1;
        Ok(())
    }

    /// The entry point design §12 (response caching and streaming (ii)) names: make sure every coordinate in
    /// `coordinates` is present, SOLVING ONLY THE MISSING ONES, and return the
    /// densities in the requested order.
    ///
    /// The missing columns go through the one `U^{(R)}` assembly
    /// (the crate-internal `solve_geometry_response_columns`), so a column that had to be
    /// solved here is identical to the one the uncached route would produce.
    pub fn get_or_solve(
        &mut self,
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        generated: &mut crate::integrals::GeneratedScfState,
        coordinates: &[usize],
    ) -> Result<Vec<&Matrix>> {
        self.require_response_inputs(calculator, molecule, options, generated)?;
        for &coordinate in coordinates {
            if coordinate >= self.ndof {
                return Err(GxtbError::InvalidInput(format!(
                    "geometry-response cache: coordinate {coordinate} out of range (3N = {})",
                    self.ndof
                )));
            }
        }
        let missing: Vec<usize> = {
            let mut seen = std::collections::BTreeSet::new();
            coordinates
                .iter()
                .copied()
                .filter(|c| !self.columns.contains_key(c) && seen.insert(*c))
                .collect()
        };
        self.reused += coordinates.len() - missing.len();
        if !missing.is_empty() {
            let (columns, report) = solve_geometry_response_columns(
                calculator,
                molecule,
                options,
                generated,
                &missing,
                &self.solver_config,
            )?;
            for (index, (coordinate, column)) in columns.into_iter().enumerate() {
                self.columns.insert(coordinate, column);
                // The solver's own summary for THIS column, so the cache's
                // report carries the per-perturbation verdict rather than a
                // flattened one.
                if let Some(summary) = report.solves.get(index) {
                    self.report.solves.push(summary.clone());
                }
                self.solved += 1;
            }
            self.report.iterations += report.iterations;
            self.report.max_residual = self.report.max_residual.max(report.max_residual);
            self.report.converged &= report.converged;
            self.report.warnings.extend(report.warnings.iter().cloned());
        }
        coordinates
            .iter()
            .map(|coordinate| {
                self.columns
                    .get(coordinate)
                    .map(|column| &column.density)
                    .ok_or_else(|| {
                        GxtbError::InvalidInput(format!(
                            "geometry-response cache: column {coordinate} is missing after the \
                             solve — the solver returned fewer columns than were asked for"
                        ))
                    })
            })
            .collect()
    }
}

/// The perturbation name a `dP/dR` warning carries (`R(atom 0, x)` …).
fn geometry_label(coordinate: usize) -> String {
    PerturbationId::NuclearDisplacement {
        atom: coordinate / 3,
        axis: coordinate % 3,
        q: [0.0; 3],
    }
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::CoordinateUnit;
    use crate::parameters::ParameterStore;
    use crate::response::solver::WARNING_PREFIX;

    /// dP/dR against a central finite difference of the CONVERGED density.
    ///
    /// The FD of the SCF density is the total derivative — orbital response
    /// plus metric term — so this gate checks the whole assembly (RHS, kernel,
    /// solve, metric part) at once. One coordinate (O z) is enough: the
    /// machinery is coordinate-blind, and the full-matrix Hessian gates already
    /// exercise every coordinate through the same solves.
    #[test]
    fn density_geometry_derivative_matches_finite_difference() {
        let calc = crate::calculator::GxtbCalculator::new(
            ParameterStore::from_path("data/parameters").expect("parameters"),
        );
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let options = GeneratedScfOptions::default();
        let responses = density_geometry_derivatives(&calc, &molecule, &options).expect("dP/dR");

        let coordinate = 2; // oxygen z
        let step = 2.0e-4;
        let displaced = |sign: f64| -> Matrix {
            let mut atoms = molecule.atoms().to_vec();
            atoms[0].position[2] += sign * step;
            let shifted = Molecule::new(atoms, molecule.total_charge()).expect("geometry");
            calc.generate_scf_state(&shifted, options.clone())
                .expect("displaced SCF")
                .electronic_state
                .density
                .expect("density")
        };
        let plus = displaced(1.0);
        let minus = displaced(-1.0);
        let analytic = &responses[coordinate];
        let mut worst = 0.0f64;
        for i in 0..analytic.nrows() {
            for j in 0..analytic.ncols() {
                let fd = (plus[(i, j)] - minus[(i, j)]) / (2.0 * step);
                worst = worst.max((analytic[(i, j)] - fd).abs());
            }
        }
        assert!(
            worst < 5.0e-6,
            "dP/dR vs FD of the converged density: worst |Δ| = {worst:.3e} e/bohr"
        );
    }

    /// A `7`-water cluster (21 atoms) on a cubic grid — the "~20-atom
    /// molecule" the design §12 (response caching and streaming (ii)) measurement is asked for. Rigid
    /// monomers, well separated, so the SCF converges without drama and the
    /// only thing being measured is the number of response solves.
    fn water_cluster(monomers: usize) -> Molecule {
        let reference =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let spacing = 6.5_f64;
        let mut atoms = Vec::with_capacity(3 * monomers);
        for index in 0..monomers {
            let shift = [
                spacing * (index % 2) as f64,
                spacing * ((index / 2) % 2) as f64,
                spacing * (index / 4) as f64,
            ];
            for atom in reference.atoms() {
                atoms.push(crate::molecule::Atom {
                    atomic_number: atom.atomic_number,
                    position: [
                        atom.position[0] + shift[0],
                        atom.position[1] + shift[1],
                        atom.position[2] + shift[2],
                    ],
                });
            }
        }
        Molecule::new(atoms, 0).expect("water cluster")
    }

    /// design §12 (response caching and streaming (ii)): ONE `U^{(R)}` cache shared by the Hessian and the
    /// APT — the two consumers of an `--ir` run.
    ///
    /// The gate is THREE statements:
    ///
    /// 1. **Bit-identity, isolated** (`column_gate`). On ONE generated state,
    ///    the Hessian fills a cache and the uncached route then solves the
    ///    same `3N` columns on that same state; every `dP/dR` element and
    ///    every `U^R` element is asserted `to_bits`-equal. Not "agree to
    ///    1e-12" — the cached column IS the column the uncached route solves,
    ///    so anything else means the shared object is not the same object.
    ///    This comparison re-runs neither the SCF nor the `F_R` build, so it
    ///    carries none of their run-to-run spread.
    /// 2. **Bit-identity, end to end** (`report_line`). The Hessian and the
    ///    APT of two whole pipeline runs, with and without the cache — with
    ///    the identical uncached pipeline run a THIRD time as the control, so
    ///    that whatever the pipeline moves by itself is measured rather than
    ///    attributed to the cache.
    /// 3. **The saving is MEASURED, not claimed** ([`solver::solves_performed`]):
    ///    the pipeline's own count of response solves, before and after.
    ///
    /// Measured (printed by the test):
    ///
    /// ```text
    ///   water, 3 atoms     uncached 18 solves -> cached 9    (saved 9  = 3N)
    ///   7 waters, 21 atoms uncached 126 solves -> cached 63  (saved 63 = 3N)
    /// ```
    #[test]
    fn the_shared_cache_halves_the_solves_of_an_ir_run_bit_identically() {
        let calc = crate::calculator::GxtbCalculator::new(
            ParameterStore::from_path("data/parameters").expect("parameters"),
        );
        let options = GeneratedScfOptions::default();

        let report_line = |molecule: &Molecule, label: &str, check_values: bool| {
            let ndof = 3 * molecule.len();

            // --- the route as it was: Hessian solves 3N, APT solves 3N again.
            solver::reset_solve_counter();
            let plain_hessian = crate::hessian::analytic_hessian_report(&calc, molecule, &options)
                .expect("uncached Hessian");
            let plain_apt = crate::response::apt::analytic_apt(&calc, molecule, &options)
                .expect("uncached APT");
            let uncached = solver::solves_performed();

            // --- the shared-cache route: the APT solves nothing.
            solver::reset_solve_counter();
            let mut cache = None;
            let cached_hessian = crate::hessian::analytic_hessian_report_caching(
                &calc, molecule, &options, &mut cache,
            )
            .expect("cached Hessian");
            let mut cache = cache.expect("the closed-shell branch fills the cache");
            let cached_apt = crate::response::apt::analytic_apt_with_cache(
                &calc,
                molecule,
                &options,
                Some(&mut cache),
            )
            .expect("cached APT");
            let cached = solver::solves_performed();

            println!(
                "{label} ({} atoms, 3N = {ndof}): response solves {uncached} -> {cached} \
                 (saved {}); cache solved {} columns, served {} reuses",
                molecule.len(),
                uncached as i64 - cached as i64,
                cache.solved(),
                cache.reused()
            );

            // NON-VACUITY first: a pipeline that solved nothing would make
            // every count below agree trivially.
            assert!(
                uncached >= 2 * ndof as u64,
                "{label}: the uncached route ran only {uncached} solves for 3N = {ndof} — the \
                 measurement is not seeing the pipeline it claims to"
            );
            assert_eq!(
                cache.solved(),
                ndof,
                "{label}: the Hessian must fill all 3N columns"
            );
            assert_eq!(
                cache.reused(),
                ndof,
                "{label}: the APT must be served every column from the cache"
            );
            // The process-global counter is exact only when this test OWNS the
            // process: `cargo nextest` (the check.sh gate) runs one test per
            // process, while `cargo test` runs the suite on shared threads and
            // any other test's solve lands in one of the two windows (measured
            // under a full `cargo test --lib`: 126 -> 137, a NEGATIVE saving).
            // The per-object cache counters above carry the saving in both
            // modes; the pipeline count is asserted where it can be trusted
            // and printed where it cannot, never silently dropped.
            if std::env::var_os("NEXTEST").is_some() {
                assert_eq!(
                    uncached - cached,
                    ndof as u64,
                    "{label}: sharing the cache must remove exactly the APT's 3N solves \
                     ({uncached} -> {cached})"
                );
            } else {
                println!(
                    "{label}: the pipeline solve count is NOT asserted under `cargo test` (a \
                     shared process; other tests' solves land in the windows) — run under \
                     nextest for the measured saving"
                );
            }

            if check_values {
                // The CONTROL: run the identical uncached pipeline a second
                // time. Anything it moves by itself is the pipeline's own
                // run-to-run reproducibility, NOT the cache — and comparing
                // the cache against zero without measuring that first would
                // be attributing the pipeline's noise to this change.
                let repeat_hessian =
                    crate::hessian::analytic_hessian_report(&calc, molecule, &options)
                        .expect("repeat Hessian");
                let differing = |a: &Matrix, b: &Matrix| -> usize {
                    let mut moved = 0usize;
                    for row in 0..a.nrows() {
                        for column in 0..a.ncols() {
                            if a[(row, column)].to_bits() != b[(row, column)].to_bits() {
                                moved += 1;
                            }
                        }
                    }
                    moved
                };
                let repeat_moved = differing(&plain_hessian.cartesian, &repeat_hessian.cartesian);
                let cached_moved = differing(&plain_hessian.cartesian, &cached_hessian.cartesian);
                println!(
                    "{label}: Hessian elements differing — uncached vs uncached REPEAT: \
                     {repeat_moved}; uncached vs CACHED: {cached_moved}"
                );
                assert!(
                    cached_moved <= repeat_moved,
                    "{label}: sharing the cache moved {cached_moved} Hessian elements while a \
                     bare repeat of the identical call moved {repeat_moved} — the cache is \
                     doing something the pipeline's own reproducibility does not explain"
                );

                let mut apt_moved = 0usize;
                let mut apt_scale = 0.0f64;
                for (x, y) in plain_apt.iter().zip(cached_apt.iter()) {
                    for gamma in 0..3 {
                        apt_scale = apt_scale.max(x[gamma].abs());
                        if x[gamma].to_bits() != y[gamma].to_bits() {
                            apt_moved += 1;
                        }
                    }
                }
                assert_eq!(plain_apt.len(), cached_apt.len());
                assert!(
                    apt_scale > 0.1,
                    "{label}: the APT collapsed ({apt_scale:e}) — the bit gate would be vacuous"
                );
                println!(
                    "{label}: APT entries differing uncached vs CACHED: {apt_moved} \
                     (max |APT| = {apt_scale:.4})"
                );
                assert!(
                    apt_moved == 0 || repeat_moved > 0,
                    "{label}: {apt_moved} APT entries changed when the cache was shared while \
                     the Hessian pipeline itself repeats bit-exactly — that is the cache, not \
                     the pipeline"
                );
            }
            // The convergence verdict travels with the reused columns
            // (design §2.2): nothing is swallowed by the sharing.
            assert!(cache.report().converged);
            assert_eq!(cache.report().solves.len(), ndof);
        };

        // The DECISIVE bit gate, isolated from the pipeline: on ONE generated
        // state, let the Hessian fill a cache, then solve the very same
        // columns again through the uncached route on that same state and
        // compare `to_bits`. Two whole pipeline runs (above) also re-run the
        // SCF and the F_R build, so they carry whatever run-to-run spread
        // those have; this comparison carries none, and it is the claim that
        // actually matters — "a cached column IS the column the uncached
        // route solves".
        let column_gate = |molecule: &Molecule, label: &str| {
            let ndof = 3 * molecule.len();
            let mut scf = options.clone();
            scf.include_derivative_buffers = true;
            let mut generated = calc
                .generate_scf_state(molecule, scf.clone())
                .expect("SCF state");
            let solver = ResponseSolverConfig::default();
            let mut cache =
                GeometryResponseCache::new(molecule, &generated, &solver).expect("cache");
            crate::hessian::relaxed_total::relaxed_density_hessian_fd_fr_caching(
                &calc,
                molecule,
                &scf,
                &mut generated,
                1.0e-3,
                1.0e-3,
                &solver,
                &mut cache,
            )
            .expect("Hessian filling the cache");
            assert_eq!(cache.solved(), ndof);

            let coordinates: Vec<usize> = (0..ndof).collect();
            let (fresh, _report) = solve_geometry_response_columns(
                &calc,
                molecule,
                &scf,
                &mut generated,
                &coordinates,
                &solver,
            )
            .expect("fresh columns on the same state");
            assert_eq!(fresh.len(), ndof);
            let mut density_moved = 0usize;
            let mut amplitude_moved = 0usize;
            let mut scale = 0.0f64;
            for (coordinate, column) in &fresh {
                let cached = cache.column(*coordinate).expect("cached column");
                for (x, y) in column.density.data().iter().zip(cached.density.data()) {
                    scale = scale.max(x.abs());
                    if x.to_bits() != y.to_bits() {
                        density_moved += 1;
                    }
                }
                let (Some(a), Some(b)) = (column.amplitude.as_ref(), cached.amplitude.as_ref())
                else {
                    panic!("{label}: both routes must carry the amplitude");
                };
                for (x, y) in a.data().iter().zip(b.data()) {
                    if x.to_bits() != y.to_bits() {
                        amplitude_moved += 1;
                    }
                }
            }
            println!(
                "{label}: cached vs freshly-solved columns on the SAME state — \
                 {density_moved} differing dP/dR elements, {amplitude_moved} differing U^R \
                 elements (max |dP/dR| = {scale:.4e})"
            );
            assert!(
                scale > 1.0e-6,
                "{label}: dP/dR collapsed ({scale:e}) — the bit gate would be vacuous"
            );
            assert_eq!(
                density_moved, 0,
                "{label}: the Hessian's cached dP/dR column is not the column the uncached \
                 route solves"
            );
            assert_eq!(amplitude_moved, 0, "{label}: the cached U^R differs");
        };

        let water =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let cluster = water_cluster(7);
        column_gate(&water, "water");
        column_gate(&cluster, "7-water cluster");
        report_line(&water, "water", true);
        report_line(&cluster, "7-water cluster", true);
    }

    /// The cache is bound to ONE state and ONE solver configuration, and says
    /// so rather than silently re-solving (which would hide the saving AND
    /// could hand back a column solved around a different reference).
    #[test]
    fn the_cache_refuses_a_foreign_state_and_foreign_solver_controls() {
        let calc = crate::calculator::GxtbCalculator::new(
            ParameterStore::from_path("data/parameters").expect("parameters"),
        );
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let water =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let mut generated = calc
            .generate_scf_state(&water, options.clone())
            .expect("water SCF");
        let cache =
            GeometryResponseCache::new(&water, &generated, &ResponseSolverConfig::default())
                .expect("cache");

        // Same state, same controls: accepted.
        cache
            .require_same_state(&water, &generated)
            .expect("its own state");
        cache
            .require_solver_config(&ResponseSolverConfig::default())
            .expect("its own controls");

        // A tighter tolerance is a DIFFERENT column.
        let tightened = ResponseSolverConfig {
            tolerance: 1.0e-12,
            ..ResponseSolverConfig::default()
        };
        assert!(cache.require_solver_config(&tightened).is_err());

        // A displaced geometry is a different state…
        let mut atoms = water.atoms().to_vec();
        atoms[0].position[2] += 0.05;
        let displaced = Molecule::new(atoms, water.total_charge()).expect("displaced");
        let mut displaced_state = calc
            .generate_scf_state(&displaced, options.clone())
            .expect("displaced SCF");
        assert!(
            cache
                .require_same_state(&displaced, &displaced_state)
                .is_err()
        );

        // …and so is the SAME geometry converged under a different option
        // (an applied field), which the geometry alone cannot distinguish.
        let mut field_options = options.clone();
        field_options.electric_field = Some([0.0, 0.0, 1.0e-3]);
        let field_state = calc
            .generate_scf_state(&water, field_options)
            .expect("field SCF");
        assert!(
            cache.require_same_state(&water, &field_state).is_err(),
            "a state converged under an external field must not pass as the field-free one"
        );

        // An out-of-range coordinate is refused as a statement about the
        // argument, before anything is solved.
        let mut owned =
            GeometryResponseCache::new(&water, &generated, &ResponseSolverConfig::default())
                .expect("cache");
        assert!(
            owned
                .get_or_solve(&calc, &water, &options, &mut generated, &[3 * water.len()])
                .is_err()
        );
        let _ = &mut displaced_state;
    }

    /// design §2.2 convergence-report policy on `dP/dR`: the `_with_report`
    /// entry hands back `converged = false` and one `WARNING [cpscf]` line per
    /// coordinate under an artificial one-iteration cap, and the plain entry
    /// forwards exactly those lines to the sink.
    #[test]
    fn artificial_non_convergence_reaches_the_report_and_the_sink() {
        let calc = crate::calculator::GxtbCalculator::new(
            ParameterStore::from_path("data/parameters").expect("parameters"),
        );
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let mut generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF");
        let coordinates: Vec<usize> = (0..3 * molecule.len()).collect();
        let mut capped = ResponseSolverConfig::default();
        capped.max_iterations = 1;
        let (result, lines) = crate::diagnostics::warning_sink::capture(|| {
            density_geometry_derivatives_for_with_report(
                &calc,
                &molecule,
                &options,
                &mut generated,
                &coordinates,
                &capped,
            )
        });
        let (responses, report) = result.expect("returned, not an error");
        assert_eq!(responses.len(), coordinates.len());
        assert!(!report.converged);
        assert_eq!(report.solves.len(), coordinates.len());
        // One warning per UNCONVERGED solve, naming its coordinate. (This
        // water is a 6-AO minimal-basis molecule whose symmetry-isolated
        // sectors are one-dimensional, so a single CG step legitimately
        // converges some coordinates EXACTLY — those carry no warning.)
        let unconverged: Vec<&crate::response::solver::SolveSummary> =
            report.solves.iter().filter(|s| !s.converged).collect();
        assert!(!unconverged.is_empty());
        assert_eq!(
            report.warnings.len(),
            unconverged.len(),
            "{:?}",
            report.warnings
        );
        for (summary, line) in unconverged.iter().zip(report.warnings.iter()) {
            assert_eq!(summary.iterations, 1);
            assert!(line.starts_with(WARNING_PREFIX), "{line}");
            assert!(line.contains(&summary.perturbation), "{line}");
            assert!(
                line.contains(&format!("{:.3e}", summary.residual)),
                "{line}"
            );
            assert!(line.contains("after 1 iteration"), "{line}");
        }
        for (coordinate, summary) in report.solves.iter().enumerate() {
            assert_eq!(summary.perturbation, geometry_label(coordinate));
        }
        assert!(
            lines.is_empty(),
            "the `_with_report` entry does not forward to the sink"
        );

        // The forwarding entry emits exactly the report's lines (here: none,
        // because the default controls converge).
        let (result, lines) = crate::diagnostics::warning_sink::capture(|| {
            density_geometry_derivatives_for(&calc, &molecule, &options, &mut generated, &[2])
        });
        assert_eq!(result.expect("dP/dR").len(), 1);
        assert!(lines.is_empty());
    }
}
