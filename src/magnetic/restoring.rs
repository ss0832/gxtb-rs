// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Magnetic energy derivatives of the post-SCF CPCM-X model.
//!
//! The magnetizability `χ = −∂²E/∂B∂B` and the shielding `σ = ∂²E/∂B∂m`
//! differentiate the total energy, which holds the restoring free energy
//! `ΔG(q[P(B)])` of the conductor density. The charges are even in the field,
//! so `ΔG` enters with their second-order response. It is added here as the
//! slope of the self-consistent model in the strength of `ΔG`
//! (`solvation::restoring_strength`).
use super::{AtomShielding, ExchangeAntisym, Magnetizability, ShieldingResult};
use crate::calculator::GxtbCalculator;
use crate::error::Result;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::molecule::Molecule;
use crate::response::ResponseSolverConfig;
use crate::response::perturbation::Provenance;
use crate::solvation::{cpcmx_post, restoring_strength};

/// Adds the restoring response to a conductor result: `evaluate` returns the
/// tensor entries of a model, `entries` the same entries of the result.
fn add_slope<'a>(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    observable: &str,
    entries: impl Iterator<Item = &'a mut f64>,
    evaluate: impl Fn(&GeneratedScfState, &GeneratedScfOptions) -> Result<Vec<f64>>,
) -> Result<String> {
    let slope = restoring_strength::slope(options, |options| {
        evaluate(&calculator.generate_scf_state(molecule, options.clone())?, options)
    })?;
    restoring_strength::add_to(entries, &slope.values);
    Ok(restoring_strength::note(observable, &slope))
}

/// Completes a magnetizability of the conductor density to the derivative of
/// the total post-SCF CPCM-X energy. Any other request returns unchanged.
///
/// # Errors
///
/// Those of the magnetizability at the auxiliary strengths, and an unsettled
/// slope.
pub fn add_restoring_magnetizability(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    result: &mut Magnetizability,
) -> Result<()> {
    if !cpcmx_post::requested(options) {
        return Ok(());
    }
    let (model, exchange): (_, ExchangeAntisym) = (result.model, result.exchange_antisym);
    // In units of `1/c²` the tensor is of order one, the scale on which the
    // slope is checked.
    let unit = super::giao::SPEED_OF_LIGHT_AU.powi(2);
    let mut scaled = result.chi.map(|row| row.map(|value| value * unit));
    let line = add_slope(
        calculator,
        molecule,
        options,
        "magnetizability",
        scaled.iter_mut().flatten(),
        |state, options| {
            let part = super::magnetizability(state, options, model, exchange)?;
            require_converged(part.converged, "magnetizability")?;
            Ok(part.chi.into_iter().flatten().map(|value| value * unit).collect())
        },
    )?;
    result.chi = scaled.map(|row| row.map(|value| value / unit));
    result.warnings.push(line);
    result.provenance = finite_strength(result.provenance);
    Ok(())
}

/// Completes shieldings of the conductor density to the derivatives of the
/// total post-SCF CPCM-X energy. The three-term breakdown describes the
/// conductor density alone and is dropped. Any other request returns
/// unchanged.
///
/// # Errors
///
/// Those of the shielding at the auxiliary strengths, and an unsettled slope.
pub fn add_restoring_shieldings(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    solver: &ResponseSolverConfig,
    result: &mut ShieldingResult,
) -> Result<()> {
    if !cpcmx_post::requested(options) {
        return Ok(());
    }
    let model = result.model;
    let tensors = |atoms: Vec<AtomShielding>| -> Vec<f64> {
        atoms.into_iter().flat_map(|atom| atom.sigma_ppm.into_iter().flatten()).collect()
    };
    let line = add_slope(
        calculator,
        molecule,
        options,
        "nuclear shielding",
        result.atoms.iter_mut().flat_map(|atom| atom.sigma_ppm.iter_mut().flatten()),
        |state, options| {
            let part = super::nmr_shieldings_with_config(state, options, model, solver)?;
            require_converged(part.converged, "nuclear shielding")?;
            Ok(tensors(part.atoms))
        },
    )?;
    for atom in &mut result.atoms {
        atom.breakdown = None;
    }
    result.warnings.push(line);
    result.provenance = finite_strength(result.provenance);
    Ok(())
}

/// An unconverged conductor result keeps its stamp.
fn finite_strength(conductor: Provenance) -> Provenance {
    if matches!(conductor, Provenance::Analytic) {
        Provenance::FiniteDifference { step: restoring_strength::STEP }
    } else {
        conductor
    }
}

fn require_converged(converged: bool, observable: &str) -> Result<()> {
    if converged {
        return Ok(());
    }
    Err(crate::error::GxtbError::InvalidInput(format!(
        "the {observable} response did not converge at an auxiliary strength of the CPCM-X \
         restoring free energy"
    )))
}
