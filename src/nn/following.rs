// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Forces and stress of a calculation whose shifts follow the geometry
//! ([`super::path`]).
//!
//! The calculator's own entry points come here when the options carry such
//! shifts, so every driver that displaces or strains a structure and reads its
//! energy, forces or stress works on the NN-xTB surface without knowing it.
//! The routes are those of [`super::driver`]; an open-shell cell, whose
//! parameter slopes have no closed form, takes the first derivatives of the
//! frozen functional along the network's path instead.

use std::sync::Arc;

use crate::calculator::{CalculationResult, GxtbCalculator};
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::jet::builder::JetDirections;
use crate::jet::seed::Direction;
use crate::molecule::Molecule;
use crate::response::strain_frozen::FrozenContext;

use super::path::{NnPath, retarget};

/// `options` with the shifts of `model` following the geometry of `molecule`.
///
/// # Errors
/// As [`super::NnParameterShifts::following`].
pub fn following_options(
    model: &super::NnModel,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<GeneratedScfOptions> {
    let mut following = options.clone();
    following.nn_shifts = Some(Arc::new(super::NnParameterShifts::following(
        Arc::new(model.clone()),
        molecule,
    )?));
    Ok(following)
}

/// The gradient, and the stress when `stress` asks for it, of an open-shell
/// cell, as [`super::ConsistentPoint`].
pub(crate) fn open_shell_cell(
    calculator: &GxtbCalculator,
    model: &super::NnModel,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    stress: bool,
) -> Result<super::ConsistentPoint> {
    let mut options = following_options(model, molecule, options)?;
    options.include_derivative_buffers = true;
    let shifts = options
        .nn_shifts
        .clone()
        .ok_or_else(|| GxtbError::InvalidInput("the shifts are missing".into()))?;
    let (result, state) = calculate(calculator, molecule, &options, true)?;
    let held = calculator
        .calculate_with_generated_state(molecule, held_fixed(&options))?
        .0;
    let chain_max = result
        .gradient
        .iter()
        .flatten()
        .zip(held.gradient.iter().flatten())
        .map(|(total, fixed)| (total - fixed).abs())
        .fold(0.0, f64::max);
    let stress = stress
        .then(|| stress_from_state(calculator, molecule, &options, &state))
        .transpose()?;
    Ok(super::ConsistentPoint {
        result,
        state,
        shifts,
        chain_max,
        stress,
    })
}

/// `options` fitted to `molecule`, their path, and the same options without a
/// model.
fn split(
    options: &GeneratedScfOptions,
    molecule: &Molecule,
) -> Result<(GeneratedScfOptions, Arc<NnPath>, GeneratedScfOptions)> {
    let fitted = retarget(options, molecule)?.unwrap_or_else(|| options.clone());
    let path = fitted
        .nn_path()
        .ok_or_else(|| {
            GxtbError::InvalidInput("the shifts do not follow the geometry".to_string())
        })?
        .clone();
    let mut plain = fitted.clone();
    plain.nn_shifts = None;
    Ok((fitted, path, plain))
}

/// `options` with the same shifts as constants.
pub(crate) fn held_fixed(options: &GeneratedScfOptions) -> GeneratedScfOptions {
    let mut fixed = options.clone();
    fixed.nn_shifts = options
        .nn_shifts
        .as_ref()
        .map(|shifts| Arc::new(shifts.held_fixed()));
    fixed
}

fn refuse_finite_field(options: &GeneratedScfOptions) -> Result<()> {
    if options.magnetic_field.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the NN-xTB forces in a finite magnetic field (the slopes of the \
                      field-dependent energy along the network's parameters)"
                .to_string(),
            stage: "NN-xTB (design §11)".to_string(),
        });
    }
    Ok(())
}

/// The energy and gradient of `E(R, x(R))`; `materialized` asks for a state
/// that keeps its derivative families.
pub(crate) fn calculate(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    materialized: bool,
) -> Result<(CalculationResult, GeneratedScfState)> {
    refuse_finite_field(options)?;
    let (fitted, path, plain) = split(options, molecule)?;
    if molecule.cell().is_some()
        && !matches!(
            fitted.reference_class_for(molecule),
            crate::integrals::ReferenceClass::Restricted
        )
    {
        let (mut result, state) =
            calculator.calculate_with_generated_state(molecule, held_fixed(&fitted))?;
        let state = tie(calculator, molecule, &fitted, state, true)?;
        let slopes = frozen_first_derivatives(
            calculator,
            molecule,
            &fitted,
            &state,
            &super::path_hessian::cartesian_directions(molecule.len()),
        )?;
        for (coordinate, value) in slopes.into_iter().enumerate() {
            result.gradient[coordinate / 3][coordinate % 3] = value;
        }
        return Ok((result, state));
    }
    let point = super::driver::consistent_calculate_routed(
        calculator,
        path.model(),
        molecule,
        plain,
        !materialized,
        None,
        false,
    )?;
    let state = tie(calculator, molecule, &fitted, point.state, materialized)?;
    Ok((point.result, state))
}

/// Put the shifts that follow the geometry back on a state converged with the
/// same values as constants, and make its metric derivatives total.
fn tie(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    fitted: &GeneratedScfOptions,
    mut state: GeneratedScfState,
    materialized: bool,
) -> Result<GeneratedScfState> {
    state.electronic_state.nn_shifts = fitted.nn_shifts.clone();
    if materialized
        && state.electronic_state.overlap_derivatives.is_some()
        && let Some(path) = fitted.nn_path()
        && super::path::metric_follows(path)
    {
        state.electronic_state.overlap_derivatives =
            Some(super::path::overlap_columns(calculator, molecule, fitted)?);
    }
    Ok(state)
}

/// `dE/dt` along every direction: the first-order coefficients of the frozen
/// Lagrangian on seeds whose parameters follow.
pub(crate) fn frozen_first_derivatives(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    state: &GeneratedScfState,
    directions: &[Direction],
) -> Result<Vec<f64>> {
    use rayon::prelude::*;
    let density = state
        .electronic_state
        .density
        .clone()
        .ok_or_else(|| GxtbError::InvalidInput("the converged state has no density".into()))?;
    let context = FrozenContext::gather(calculator, molecule, options, state, &density)?;
    let blocks: Vec<Vec<f64>> = directions
        .par_chunks(6)
        .map(|chunk| {
            let mut dirs = chunk.to_vec();
            dirs.resize(6, Direction::Field([0.0; 3]));
            let geometry = context
                .seed()
                .seed_route_a::<6, 1, 7>(&JetDirections::new(dirs, 1)?)?;
            let gradient = context.on_seed(&geometry)?.total.gradient();
            Ok(gradient[..chunk.len()].to_vec())
        })
        .collect::<Result<_>>()?;
    Ok(blocks.concat())
}

/// The symmetric unit strain of each pair `a ≤ b`.
pub(crate) fn symmetric_strains() -> [((usize, usize), Direction); 6] {
    [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)].map(|(a, b)| {
        let mut strain = [[0.0; 3]; 3];
        strain[a][b] += 0.5;
        strain[b][a] += 0.5;
        ((a, b), Direction::Strain(strain))
    })
}

/// `(1/V) dE/dε` of `E(R, x(R))` from a converged state.
pub(crate) fn stress_from_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    state: &GeneratedScfState,
) -> Result<[[f64; 3]; 3]> {
    refuse_finite_field(options)?;
    let (fitted, path, plain) = split(options, molecule)?;
    let volume = molecule
        .cell()
        .ok_or_else(|| GxtbError::InvalidInput("a stress needs a periodic cell".to_string()))?
        .volume();
    if state.electronic_state.alpha_density.is_some() {
        let strains = symmetric_strains();
        let directions: Vec<Direction> = strains.iter().map(|(_, d)| d.clone()).collect();
        let slopes = frozen_first_derivatives(calculator, molecule, &fitted, state, &directions)?;
        let mut stress = [[0.0; 3]; 3];
        for (((a, b), _), slope) in strains.iter().zip(slopes) {
            stress[*a][*b] = slope / volume;
            stress[*b][*a] = slope / volume;
        }
        return Ok(stress);
    }
    let fixed = held_fixed(&fitted);
    let mut stress = crate::calculator::periodic_analytic_stress_from_state(
        calculator, molecule, &fixed, state,
    )?;
    let model = path.model();
    let (shifts, cache) = model.forward(molecule, true)?;
    let slopes = super::adjoint_analytic::energy_gradient_hybrid_of_classes(
        calculator,
        molecule,
        &plain,
        state,
        &shifts,
        super::adjoint::DEFAULT_RAW_STEP,
        &|id| !model.class_is_rigid(id),
    )?;
    let mut positions = vec![[0.0; 3]; molecule.len()];
    let mut virial = [[0.0; 3]; 3];
    super::driver::network_chain(
        model,
        molecule,
        &cache,
        &slopes,
        &shifts,
        state,
        &mut positions,
        &mut virial,
    )?;
    for a in 0..3 {
        for b in 0..3 {
            stress[a][b] += 0.5 * (virial[a][b] + virial[b][a]) / volume;
        }
    }
    Ok(stress)
}
