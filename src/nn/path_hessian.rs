// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Second derivatives of the NN-xTB energy for every reference the frozen
//! functional serves: closed and open shells, molecules and cells.
//!
//! ```text
//! d²E/dc_a dc_b = ∂²L/∂c_a∂c_b|_{P,W} + Σ_σ Tr(P_σ^(a) F_σ^(b)) − Tr(W^(a) S^(b))
//! ```
//!
//! with every object taken along the network's path (`nn::path`): the frozen
//! Lagrangian `L` on a second-order seed, `F^(b)` and `S^(b)` from the frozen
//! Fock's first-order seed, and the responses `P^(a)`, `W^(a)` from the CPHF
//! solves whose right-hand sides are those operators. It is the expression of
//! [`super::hessian`].
//!
//! The seeds evaluate the whole functional for every pair of atoms, `O(N⁴)`. A
//! closed-shell molecule takes the frozen part from local second-order terms
//! instead, a density head included.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::HessianReport;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState, ReferenceClass};
use crate::jet::builder::JetDirections;
use crate::jet::seed::Direction;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::ResponseSolverConfig;
use crate::response::assembly_2np1::{
    SolveStatus, first_order_energy_weighted_density, nuclear_first_order_legs,
    nuclear_first_order_legs_unrestricted, restricted_system, unrestricted_system,
};
use crate::response::axial_null::molecular_restricted_with_axial_modes;
use crate::response::pi_orientation::PiOrientation;
use crate::response::solver::Density;
use crate::response::soft_reference::{self, SoftRotationCheck, converge_soft_rotations};
use crate::response::strain_frozen::FrozenContext;
use crate::response::strain_frozen::path_hessian::{
    ParameterPath, PathParameter, SlotCurvature, frozen_path_hessian,
};

/// Directions per half of a second-order seed.
const BLOCK: usize = 3;

/// The seeds that cover every pair of `n` directions: the directions each one
/// holds, and the positions of the pairs it supplies. Every ordered pair comes
/// from exactly one seed.
fn pair_seeds(n: usize) -> Vec<(Vec<usize>, Vec<(usize, usize)>)> {
    let blocks: Vec<Vec<usize>> = (0..n)
        .collect::<Vec<_>>()
        .chunks(BLOCK)
        .map(<[usize]>::to_vec)
        .collect();
    let last = blocks.len().saturating_sub(1);
    let mut seeds = Vec::new();
    for (i, first) in blocks.iter().enumerate() {
        for (j, second) in blocks.iter().enumerate().skip(i + 1) {
            let split = first.len();
            let held = [first.clone(), second.clone()].concat();
            // A seed carries the pairs within its two blocks as well: those of
            // block `i` are taken from `(i, i + 1)`, the last ones from
            // `(last − 1, last)`.
            let pairs = (0..held.len())
                .flat_map(|x| (0..held.len()).map(move |y| (x, y)))
                .filter(|&(x, y)| match (x < split, y < split) {
                    (true, true) => j == i + 1,
                    (false, false) => i + 1 == last && j == last,
                    _ => true,
                })
                .collect();
            seeds.push((held, pairs));
        }
    }
    if let [only] = blocks.as_slice() {
        let pairs = (0..only.len())
            .flat_map(|x| (0..only.len()).map(move |y| (x, y)))
            .collect();
        seeds.push((only.clone(), pairs));
    }
    seeds
}

/// `∂²L/∂c_a∂c_b` at the converged density and energy-weighted density along
/// every pair of `directions` (symmetric).
pub(crate) fn frozen_second_derivatives(
    context: &FrozenContext<'_>,
    directions: &[Direction],
) -> Result<Matrix> {
    use rayon::prelude::*;
    let n = directions.len();
    let values: Vec<Vec<(usize, usize, f64)>> = pair_seeds(n)
        .into_par_iter()
        .map(|(held, pairs)| {
            let mut dirs: Vec<Direction> = held
                .iter()
                .map(|&index| directions[index].clone())
                .collect();
            dirs.resize(2 * BLOCK, Direction::Field([0.0; 3]));
            let geometry = context
                .seed()
                .seed_route_a::<6, 2, 28>(&JetDirections::new(dirs, 2)?)?;
            let hessian = context.on_seed(&geometry)?.total.hessian();
            Ok(pairs
                .into_iter()
                .map(|(x, y)| (held[x], held[y], hessian[x][y]))
                .collect())
        })
        .collect::<Result<_>>()?;
    let mut total = Matrix::zeros(n, n);
    for (a, b, value) in values.into_iter().flatten() {
        total[(a, b)] = value;
    }
    Ok(total)
}

/// [`frozen_second_derivatives`] along the `3N` coordinates of a closed-shell
/// molecule from the local terms of
/// [`crate::response::strain_frozen::path_hessian`]. The seeds evaluate the
/// whole functional for every pair of atoms; here each term sees its own atoms
/// only. `None` where those terms do not cover the functional.
fn local_second_derivatives(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
) -> Result<Option<Matrix>> {
    let Some(path) = options.nn_path() else {
        return Ok(None);
    };
    if molecule.cell().is_some()
        || generated.electronic_state.alpha_density.is_some()
        || options.solvation.is_some()
        || options.magnetic_field.is_some()
        || options.iterate_qvszp_basis_charges
        || options
            .electric_field
            .is_some_and(|field| field.iter().any(|&c| c != 0.0))
    {
        return Ok(None);
    }
    // The rates below move the parameters; the context's own seed must not.
    let held = super::following::held_fixed(options);
    let context = FrozenContext::gather(calculator, molecule, &held, generated, density)?;
    let slopes = context.density_feature_slopes()?;
    let network = path.coordinate_derivatives(&slopes)?;
    let n = network.first.ncols();
    let placed = super::hessian::path_classes();
    let mut hessian = network.feature_curvature;
    let mut rows = Vec::new();
    let mut parameters = Vec::new();
    let mut curvature = Vec::new();
    for (row, (slot, second)) in network.slots.iter().zip(network.second).enumerate() {
        if slot.class == "increment" {
            hessian.add_assign(&second)?;
            continue;
        }
        if (0..n).all(|a| network.first[(row, a)] == 0.0) && second.max_abs() == 0.0 {
            continue;
        }
        if !placed.contains(&slot.class) {
            return Ok(None);
        }
        let seed = context.seed();
        let entry = super::registry::class(slot.class)?;
        if !super::adjoint_jet::slot_is_seeded(seed, seed.shells(), entry, slot.slot, n / 3) {
            continue;
        }
        rows.push(row);
        parameters.push(PathParameter {
            class: slot.class,
            slot: slot.slot,
            multiplicative: slot.multiplicative,
        });
        curvature.push(second);
    }
    let mut rates = Matrix::zeros(rows.len(), n);
    for (k, &row) in rows.iter().enumerate() {
        for a in 0..n {
            rates[(k, a)] = network.first[(row, a)];
        }
    }
    let parameter_path = ParameterPath {
        parameters,
        rates,
        curvature: SlotCurvature::Dense(curvature),
        features: Some(network.features).filter(|features| features.nrows() > 0),
    };
    hessian.add_assign(&frozen_path_hessian(&context, &parameter_path, None)?)?;
    Ok(Some(hessian))
}

/// `∂²L/∂c_a∂F_γ` at the converged density along every one of `directions`
/// and the three field axes, in `[a][γ]`.
fn frozen_field_derivatives(
    context: &FrozenContext<'_>,
    directions: &[Direction],
) -> Result<Vec<[f64; 3]>> {
    use rayon::prelude::*;
    let blocks: Vec<Vec<[f64; 3]>> = directions
        .par_chunks(3)
        .map(|block| {
            let mut dirs = block.to_vec();
            dirs.resize(3, Direction::Field([0.0; 3]));
            dirs.extend((0..3).map(|axis| {
                Direction::Field(std::array::from_fn(|k| if k == axis { 1.0 } else { 0.0 }))
            }));
            let geometry = context
                .seed()
                .seed_route_a::<6, 2, 28>(&JetDirections::new(dirs, 2)?)?;
            let mixed = context.field_sector_on_seed(&geometry)?.total.hessian();
            Ok((0..block.len())
                .map(|a| std::array::from_fn(|axis| mixed[a][3 + axis]))
                .collect())
        })
        .collect::<Result<_>>()?;
    Ok(blocks.concat())
}

/// `Σ_A ∂D_A/∂R_i` at the converged density for every coordinate of a cell,
/// `D_A` the atomic dipoles of the multipole electrostatics: the frozen
/// dipole moment's derivative without the part of the atomic charges, which
/// the periodic position operator carries through the metric.
pub(crate) fn atomic_dipole_columns(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
) -> Result<Vec<[f64; 3]>> {
    let missing = |what: &str| GxtbError::InvalidInput(format!("the atomic dipoles need {what}"));
    let context = FrozenContext::gather(calculator, molecule, options, generated, density)?;
    let mut columns = frozen_field_derivatives(&context, &cartesian_directions(molecule.len()))?;
    let overlap = generated
        .electronic_state
        .overlap_derivatives
        .as_deref()
        .ok_or_else(|| missing("the overlap derivatives"))?;
    let ao_shell = &generated.scc_potential.ao_shell;
    for (coordinate, (row, overlap)) in columns.iter_mut().zip(overlap).enumerate() {
        for value in row.iter_mut() {
            *value = -*value;
        }
        row[coordinate % 3] -= generated.atomic_charges[coordinate / 3];
        let populations = crate::scf::mulliken_ao_populations(density, overlap)?;
        for (ao, population) in populations.iter().enumerate() {
            let position = molecule.atoms()[generated.shell_atoms[ao_shell[ao]]].position;
            for (value, x) in row.iter_mut().zip(position) {
                *value += population * x;
            }
        }
    }
    Ok(columns)
}

/// `dμ_γ/dR_i = −d²E/dR_i dF_γ` in `[i][γ]` for shifts that follow the
/// geometry, and the convergence of its `3N` solves:
///
/// ```text
/// d²E/dR dF = ∂²L/∂R∂F|_{P,W} + Tr(P^(R) h^(F))
/// ```
///
/// # Errors
/// A cell, shifts without a network, smeared occupations or an SCF or
/// response failure.
pub(crate) fn following_polar_tensor(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    solver: &ResponseSolverConfig,
) -> Result<(Vec<[f64; 3]>, SolveStatus)> {
    let (scf, mut generated, soft) = converged_state(calculator, molecule, scf_options, solver)?;
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "the polar tensor of a cell is its Born effective charges".into(),
        ));
    }
    let response = nuclear_responses(calculator, molecule, &scf, &mut generated, solver)
        .map_err(|error| soft.explain(error))?;
    let density = generated
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| GxtbError::InvalidInput("the polar tensor needs the density".into()))?;
    let context = FrozenContext::gather(calculator, molecule, &scf, &generated, &density)?;
    let mut tensor = frozen_field_derivatives(&context, &cartesian_directions(molecule.len()))?;
    let operators = crate::response::polarizability::field_coupling_operators(
        &mut generated.scc_potential,
        &density,
    )?;
    for (coordinate, row) in tensor.iter_mut().enumerate() {
        for (value, operator) in row.iter_mut().zip(&operators) {
            for spin in &response.spins {
                *value += spin.densities[coordinate].trace_product(operator)?;
            }
            *value = -*value;
        }
    }
    let mut status = response.status;
    status.converged &= generated.scc_converged && generated.scf.converged;
    Ok((tensor, status))
}

/// `dα/dR` for shifts that follow the geometry: the third derivatives of the
/// energy along one coordinate and two field axes.
///
/// # Errors
/// Those of [`crate::response::cubic_force::analytic_third_derivatives_along`].
pub(crate) fn following_raman_tensor(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &crate::response::raman::RamanOptions,
) -> Result<crate::response::cubic_force::MixedThirdDerivatives> {
    use crate::response::quartic_force::Slot;
    let atoms = molecule.len();
    let patterns: Vec<Vec<[f64; 3]>> = (0..3 * atoms)
        .map(|coordinate| {
            let mut pattern = vec![[0.0; 3]; atoms];
            pattern[coordinate / 3][coordinate % 3] = 1.0;
            pattern
        })
        .collect();
    let triples: Vec<[Slot; 3]> = (0..patterns.len())
        .flat_map(|coordinate| {
            crate::response::raman::FIELD_PAIRS
                .map(|(a, b)| [Slot::Pattern(coordinate), Slot::Field(a), Slot::Field(b)])
        })
        .collect();
    let retargeted = super::path::retarget(scf_options, molecule)?;
    crate::response::cubic_force::analytic_third_derivatives_along(
        calculator,
        molecule,
        retargeted.as_ref().unwrap_or(scf_options),
        &crate::response::cubic_force::AnalyticCubicOptions {
            solver: options.solver,
            assembly: options.assembly,
            ..Default::default()
        },
        &patterns,
        &triples,
    )
}

/// The converged state the second derivatives start from, with its options:
/// the shifts of `molecule`'s own prediction, the derivative buffers, an SCF
/// tight enough for `W = P F P`, and what was found along soft rotations.
fn converged_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    solver: &ResponseSolverConfig,
) -> Result<(GeneratedScfOptions, GeneratedScfState, SoftRotationCheck)> {
    let retargeted = super::path::retarget(scf_options, molecule)?;
    let options = retargeted.as_ref().unwrap_or(scf_options);
    if options.nn_path().is_none() {
        return Err(GxtbError::InvalidInput(
            "the NN second derivatives need shifts that follow the geometry".into(),
        ));
    }
    if options.resolved_electronic_kt() > 0.0 {
        return Err(GxtbError::NotImplemented {
            feature: "the NN-xTB second derivatives with smeared occupations".to_string(),
            stage: "NN Hessian (design §11)".to_string(),
        });
    }
    let mut scf = options.clone();
    scf.include_derivative_buffers = true;
    scf.scf.density_tolerance = scf.scf.density_tolerance.min(1.0e-10);
    scf.scf.residual_tolerance = scf.scf.residual_tolerance.min(1.0e-10);
    scf.scf.energy_tolerance = scf.scf.energy_tolerance.min(1.0e-12);
    let generated = calculator.generate_scf_state(molecule, scf.clone())?;
    // A reference that the SCF entry put on a symmetric orientation of its π
    // shell is stationary there. Another one of a linear molecule may stop far
    // from its stationary point.
    let (generated, soft) = if soft_reference::is_oriented(generated.pi_orientation.as_ref()) {
        (generated, soft_reference::SETTLED)
    } else {
        converge_soft_rotations(calculator, molecule, &scf, generated, solver)?
    };
    Ok((scf, generated, soft))
}

/// The unit displacement of every Cartesian coordinate.
pub(crate) fn cartesian_directions(atoms: usize) -> Vec<Direction> {
    (0..3 * atoms)
        .map(|coordinate| {
            let mut pattern = vec![[0.0; 3]; atoms];
            pattern[coordinate / 3][coordinate % 3] = 1.0;
            Direction::Cartesian(pattern)
        })
        .collect()
}

/// [`following_hessian`] with post-SCF CPCM-X.
///
/// The energy `E_c[P_c] + dG(q[P_c])` is not stationary in the density, so the
/// seeds and local terms below do not hold its restoring part. As for the
/// gradient (`nn::driver`), that part is the slope of the self-consistent
/// model's Hessian in the strength of the restoring free energy.
fn post_scf_solvated_hessian(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    solver: &ResponseSolverConfig,
) -> Result<HessianReport> {
    use crate::solvation::restoring_strength;
    let at =
        |options: &GeneratedScfOptions| following_hessian(calculator, molecule, options, solver);
    let mut report = at(&restoring_strength::conductor(scf_options))?;
    let mut displaced = Vec::new();
    let slope = restoring_strength::slope(scf_options, |options| {
        let hessian = at(options)?;
        displaced.push((
            hessian.converged,
            hessian.max_cg_residual,
            hessian.antisymmetry,
            hessian.warnings,
        ));
        Ok(hessian.cartesian.data().to_vec())
    })?;
    restoring_strength::add_to(report.cartesian.data_mut().iter_mut(), &slope.values);
    for (converged, residual, antisymmetry, warnings) in displaced {
        report.converged &= converged;
        report.max_cg_residual = report.max_cg_residual.max(residual);
        report.antisymmetry = report.antisymmetry.max(antisymmetry);
        for line in warnings {
            if !report.warnings.contains(&line) {
                report.warnings.push(line);
            }
        }
    }
    report.provenance = crate::response::perturbation::Provenance::FiniteDifference {
        step: restoring_strength::STEP,
    };
    crate::diagnostics::warning_sink::emit(&restoring_strength::note("NN-xTB Hessian", &slope));
    Ok(report)
}

/// The Hessian of `E(R, x(R))` for shifts that follow the geometry.
pub(crate) fn following_hessian(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    solver: &ResponseSolverConfig,
) -> Result<HessianReport> {
    if crate::solvation::cpcmx_post::requested(scf_options) {
        return post_scf_solvated_hessian(calculator, molecule, scf_options, solver);
    }
    let retargeted = super::path::retarget(scf_options, molecule)?;
    let options = retargeted.as_ref().unwrap_or(scf_options);
    let path = options.nn_path().ok_or_else(|| {
        GxtbError::InvalidInput("the NN Hessian needs shifts that follow the geometry".into())
    })?;
    let local = !path.model().has_density_head()
        && molecule.cell().is_none()
        && options.solvation.is_none()
        && options.magnetic_field.is_none()
        && options
            .electric_field
            .is_none_or(|field| field.iter().all(|&c| c == 0.0))
        && !options.iterate_qvszp_basis_charges
        && matches!(
            options.reference_class_for(molecule),
            ReferenceClass::Restricted
        )
        && !crate::response::soft_reference::applies(molecule, options);
    if local {
        let mut plain = options.clone();
        plain.nn_shifts = None;
        return super::hessian::consistent_analytic_hessian(
            calculator,
            path.model(),
            molecule,
            &plain,
            solver,
        )
        .map(super::NnHessianReport::into_hessian_report);
    }
    let (scf, mut generated, soft) = converged_state(calculator, molecule, options, solver)?;
    let response = nuclear_responses(calculator, molecule, &scf, &mut generated, solver)
        .map_err(|error| soft.explain(error))?;
    let density = generated
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| GxtbError::InvalidInput("the NN Hessian needs the density".into()))?;
    let local = local_second_derivatives(calculator, molecule, &scf, &generated, &density)?;
    let mut hessian = match local {
        Some(hessian) => hessian,
        None => frozen_second_derivatives(
            &FrozenContext::gather(calculator, molecule, &scf, &generated, &density)?,
            &cartesian_directions(molecule.len()),
        )?,
    };
    let overlap = generated
        .electronic_state
        .overlap_derivatives
        .as_deref()
        .ok_or_else(|| GxtbError::InvalidInput("the overlap derivatives are missing".into()))?;
    let n = hessian.nrows();
    for a in 0..n {
        for b in 0..n {
            let mut value = 0.0;
            for spin in &response.spins {
                value += spin.densities[a].trace_product(&spin.focks[b])?;
            }
            value -= response.weighted[a].trace_product(&overlap[b])?;
            hessian[(a, b)] += value;
        }
    }
    let mut antisymmetry = 0.0f64;
    for a in 0..n {
        for b in 0..a {
            antisymmetry = antisymmetry.max((hessian[(a, b)] - hessian[(b, a)]).abs());
            let mean = 0.5 * (hessian[(a, b)] + hessian[(b, a)]);
            hessian[(a, b)] = mean;
            hessian[(b, a)] = mean;
        }
    }
    let mut status = response.status;
    let mut converged = status.converged && generated.scc_converged && generated.scf.converged;
    let mut warnings = Vec::new();
    if !converged {
        let warning = format!(
            "WARNING [cpscf] NN-xTB Hessian: SCF converged = {}, response converged = {} \
             (largest residual {:.3e})",
            generated.scf.converged, status.converged, status.max_residual
        );
        crate::diagnostics::warning_sink::emit(&warning);
        warnings.push(warning);
    }
    for warning in reference_warnings(generated.pi_orientation.as_ref(), soft.warning()) {
        crate::diagnostics::warning_sink::emit(&warning);
        warnings.push(warning);
        converged = false;
    }
    status.converged = converged;
    Ok(HessianReport {
        cartesian: hessian,
        converged,
        warnings,
        max_cg_residual: status.max_residual,
        antisymmetry,
        provenance: status.provenance(),
    })
}

/// The warnings of a reference: a π shell whose orientation the SCF entry left
/// undetermined, and what the check of its soft rotations says.
fn reference_warnings(orientation: Option<&PiOrientation>, soft: Option<String>) -> Vec<String> {
    orientation
        .filter(|&o| !soft_reference::is_oriented(Some(o)))
        .map(soft_reference::undetermined_orientation_warning)
        .into_iter()
        .chain(soft)
        .collect()
}

/// One spin channel's responses to the `3N` coordinates.
pub(crate) struct SpinResponse {
    /// `F^(b)` at the converged density.
    pub focks: Vec<Matrix>,
    /// `P^(a)`.
    pub densities: Vec<Matrix>,
}

/// The first-order responses of a converged state to the `3N` coordinates.
pub(crate) struct NuclearResponses {
    /// One entry on a closed shell (the total density), two on an open one.
    pub spins: Vec<SpinResponse>,
    /// `W^(a)`, summed over the spins.
    pub weighted: Vec<Matrix>,
    /// The solves' convergence.
    pub status: SolveStatus,
}

/// Solve the `3N` nuclear responses of `generated`, whichever its reference.
pub(crate) fn nuclear_responses(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    solver: &ResponseSolverConfig,
) -> Result<NuclearResponses> {
    let coordinates: Vec<usize> = (0..3 * molecule.len()).collect();
    let density = generated
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| GxtbError::InvalidInput("the response needs the density".into()))?;
    if generated.electronic_state.alpha_density.is_none() {
        let (propagator, _) = restricted_system(generated)?;
        let system = molecular_restricted_with_axial_modes(molecule, generated, &propagator)?;
        let (legs, status) = nuclear_first_order_legs(
            calculator, molecule, options, generated, &propagator, &system, solver,
        )?;
        let weighted = legs
            .iter()
            .map(|leg| first_order_energy_weighted_density(&propagator, leg))
            .collect::<Result<_>>()?;
        let focks = crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_for(
            calculator, molecule, options, generated, &density, &coordinates,
        )?;
        return Ok(NuclearResponses {
            spins: vec![SpinResponse {
                focks,
                densities: legs.into_iter().map(|leg| leg.density).collect(),
            }],
            weighted,
            status,
        });
    }
    let system = unrestricted_system(generated)?;
    let response_system = {
        let (response_system, turn) = soft_reference::unrestricted_field_system(generated, &system)?;
        let missing = || GxtbError::InvalidInput("the response needs both spin densities".into());
        let state = &generated.electronic_state;
        let (p_alpha, p_beta) = (
            state.alpha_density.clone().ok_or_else(missing)?,
            state.beta_density.clone().ok_or_else(missing)?,
        );
        let prepared = crate::hessian::cpscf_uhf::PreparedUcphfKernel::new(
            state,
            &mut generated.scc_potential,
            options,
            &p_alpha,
            &p_beta,
        )?;
        let mut kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            let (alpha, beta) = dp.pair()?;
            let (alpha, beta) = prepared.apply(alpha, beta)?;
            Ok(Density::unrestricted(alpha, beta))
        };
        soft_reference::settle_soft_turn(response_system, turn, &mut kernel, solver)?
    };
    let ([alpha, beta], status) = nuclear_first_order_legs_unrestricted(
        calculator,
        molecule,
        options,
        generated,
        &system,
        &response_system,
        solver,
    )?;
    let mut weighted = Vec::with_capacity(alpha.len());
    for (a, b) in alpha.iter().zip(&beta) {
        let mut sum = first_order_energy_weighted_density(&system.alpha, a)?;
        sum.add_assign(&first_order_energy_weighted_density(&system.beta, b)?)?;
        weighted.push(sum);
    }
    let (focks_alpha, focks_beta) = super::path::spin_fock_columns(
        calculator, molecule, options, generated, &density, &coordinates,
    )?
    .into_iter()
    .unzip();
    Ok(NuclearResponses {
        spins: vec![
            SpinResponse {
                focks: focks_alpha,
                densities: alpha.into_iter().map(|leg| leg.density).collect(),
            },
            SpinResponse {
                focks: focks_beta,
                densities: beta.into_iter().map(|leg| leg.density).collect(),
            },
        ],
        weighted,
        status,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reference_warns_of_every_orientation_that_was_not_settled() {
        let settled = PiOrientation {
            initial_asymmetry: 0.4,
            final_asymmetry: 0.0,
            energies: [-1.0, -0.9],
            probe_energies: None,
            chosen: 0,
            degenerate: false,
        };
        let degenerate = PiOrientation {
            degenerate: true,
            ..settled.clone()
        };
        let turned = PiOrientation {
            final_asymmetry: 0.3,
            ..settled.clone()
        };
        for soft in [None, Some("soft".to_string())] {
            let rest = usize::from(soft.is_some());
            for (orientation, expected) in [
                (None, 0),
                (Some(&settled), 0),
                (Some(&degenerate), 1),
                (Some(&turned), 1),
            ] {
                let found = reference_warnings(orientation, soft.clone());
                assert_eq!(found.len(), expected + rest, "{orientation:?}: {found:?}");
                if expected == 1 {
                    assert!(found[0].contains("RESULT LIKELY WRONG"), "{found:?}");
                    assert!(found[0].contains("was not settled"), "{found:?}");
                }
                assert_eq!(found.get(expected).cloned(), soft);
            }
        }
    }

    use crate::molecule::Atom;
    use crate::nn::NnParameterShifts;
    use crate::nn::layers::SplitMix64;
    use crate::nn::model::{Architecture, NnModel};
    use std::sync::Arc;

    /// Random last layers, sized so that the largest output of every class and
    /// of the density head uses a good part of its bound.
    fn fill_last_layers(model: &mut NnModel, molecule: &Molecule) {
        let last: Vec<(Option<&'static str>, std::ops::Range<usize>)> = model
            .tensor_layout()
            .into_iter()
            .filter_map(|tensor| {
                let range = tensor.offset..tensor.offset + tensor.len;
                if tensor.name.starts_with("density.2.") {
                    return Some((None, range));
                }
                let parts: Vec<&str> = tensor.name.split('.').collect();
                let class = crate::nn::implemented_classes()
                    .map(|entry| entry.id)
                    .find(|id| parts.contains(id))?;
                (parts.iter().rev().nth(1) == Some(&"2")).then_some((Some(class), range))
            })
            .collect();
        let mut rng = SplitMix64::new(5);
        for (_, range) in &last {
            for value in &mut model.parameters[range.clone()] {
                *value = rng.next_symmetric();
            }
        }
        let shifts = model.predict(molecule).expect("shifts");
        for (class, range) in last {
            let (largest, bound) = match class {
                Some(id) => (
                    shifts
                        .raw(id)
                        .map_or(0.0, |raw| raw.iter().fold(0.0f64, |m, x| m.max(x.abs()))),
                    crate::nn::class(id).expect("class").bound,
                ),
                // The corrections are small here, so the bound is linear.
                None => shifts.density().map_or((0.0, 0.0), |head| {
                    let atoms = head
                        .evaluate(&[-0.4, 0.2, 0.2], &[0.0; 3])
                        .expect("head")
                        .atoms;
                    (
                        atoms.iter().fold(0.0f64, |m, x| m.max(x.abs())) / 1.0e-4,
                        crate::nn::density::DENSITY_BOUND,
                    )
                }),
            };
            assert!(largest > 0.0, "{class:?} does not speak");
            for value in &mut model.parameters[range] {
                *value *= 0.5 * bound / (1.0e-4 * largest);
            }
        }
    }

    /// The local terms against the seeds, which evaluate the whole functional,
    /// with and without a density head and for both widths of the network.
    #[test]
    fn the_local_terms_give_the_second_derivatives_of_the_seeds() {
        let calculator = GxtbCalculator::new(
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters"),
        );
        let atoms = [
            (8, [0.0, 0.05, 0.02]),
            (1, [1.43, 0.1, 1.11]),
            (1, [-1.38, -0.05, 1.16]),
        ]
        .map(|(atomic_number, position)| Atom {
            atomic_number,
            position,
        });
        let molecule = Molecule::new(atoms.to_vec(), 0).expect("water");
        for (channels, density_head) in [(8, false), (8, true), (32, true)] {
            let architecture = Architecture {
                channels,
                density_head,
                ..Architecture::lite()
            };
            let mut model = NnModel::with_species(architecture, &[1, 8], 3).expect("model");
            fill_last_layers(&mut model, &molecule);
            let mut options = GeneratedScfOptions::default();
            options.nn_shifts = Some(Arc::new(
                NnParameterShifts::following(Arc::new(model), &molecule).expect("shifts"),
            ));
            let solver = ResponseSolverConfig::default();
            let (scf, generated, _) =
                converged_state(&calculator, &molecule, &options, &solver).expect("state");
            let density = generated.electronic_state.density.clone().expect("P");
            let context = FrozenContext::gather(&calculator, &molecule, &scf, &generated, &density)
                .expect("context");
            let seeds =
                frozen_second_derivatives(&context, &cartesian_directions(3)).expect("seeds");
            let local =
                local_second_derivatives(&calculator, &molecule, &scf, &generated, &density)
                    .expect("local")
                    .expect("covered");
            let plain = GeneratedScfOptions {
                nn_shifts: scf.nn_shifts.as_ref().map(|s| Arc::new(s.held_fixed())),
                ..scf.clone()
            };
            let held = frozen_second_derivatives(
                &FrozenContext::gather(&calculator, &molecule, &plain, &generated, &density)
                    .expect("context"),
                &cartesian_directions(3),
            )
            .expect("held");
            let (mut worst, mut moved) = (0.0f64, 0.0f64);
            for a in 0..9 {
                for b in 0..9 {
                    worst = worst.max((local[(a, b)] - seeds[(a, b)]).abs());
                    moved = moved.max((held[(a, b)] - seeds[(a, b)]).abs());
                }
            }
            eprintln!("{channels} channels, head {density_head}: {worst:.1e}, moves {moved:.1e}");
            assert!(worst < 1.0e-10, "{channels}, {density_head}: {worst:e}");
            assert!(moved > 1.0e-4, "{channels}, {density_head}: {moved:e}");
        }
    }

    /// Every size up to nine blocks, partly filled last blocks included.
    #[test]
    fn every_pair_of_directions_comes_from_exactly_one_seed() {
        for n in 0..=27 {
            let mut count = vec![0; n * n];
            for (held, pairs) in super::pair_seeds(n) {
                assert!(held.len() <= 2 * super::BLOCK);
                for (x, y) in pairs {
                    count[held[x] * n + held[y]] += 1;
                }
            }
            assert!(count.iter().all(|&c| c == 1), "{n} directions: {count:?}");
        }
    }
}
