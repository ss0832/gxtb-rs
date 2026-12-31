// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Post-SCF CPCM-X observables from the self-consistent model at a small
//! strength of the restoring free energy.
//!
//! The self-consistent model at strength `s` minimizes `E_c[P] + s ΔG(q[P])`,
//! with `E_c` the conductor energy. Its minimum `E(s)` has, by the
//! Hellmann–Feynman theorem,
//!
//! ```text
//!   E(0) + dE/ds|₀ = E_c[P_c] + ΔG(q[P_c]) ,
//! ```
//!
//! the post-SCF energy. The identity holds at every geometry and in every
//! external field, so each derivative of the post-SCF energy is the same
//! combination of that derivative of `E(s)`. A route that knows the
//! self-consistent model then serves the post-SCF one: an analytic derivative
//! at a few strengths, differentiated once in `s`. References with their own
//! second-order charge response (`cpcmx_post`) do not need it.

use std::sync::Arc;

use super::cpcmx::CpcmxMode;
use super::cpcmx_post::electric::conductor_options;
use crate::integrals::GeneratedScfOptions;
use crate::{GxtbError, Result};

/// The larger of the two strengths of the central differences.
pub(crate) const STEP: f64 = 0.02;

/// The self-consistent model at strength `s`, in the settings of `options`.
/// The convergence thresholds are the tighter of the caller's and those that
/// the difference quotient needs.
pub(crate) fn at_strength(options: &GeneratedScfOptions, s: f64) -> Result<GeneratedScfOptions> {
    let mut options = options.clone();
    let request = options
        .solvation
        .as_mut()
        .and_then(|request| request.cpcmx.as_mut())
        .ok_or_else(|| {
            GxtbError::InvalidInput("the restoring strength belongs to a CPCM-X request".into())
        })?;
    let request = Arc::make_mut(request);
    request.mode = CpcmxMode::SelfConsistent;
    request.strength = s;
    tighten(&mut options);
    Ok(options)
}

fn tighten(options: &mut GeneratedScfOptions) {
    options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-10);
    options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-9);
    options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-9);
    if let Some(field) = options.magnetic_field.as_mut() {
        let scf = &mut field.options.scf;
        scf.energy_tolerance = scf.energy_tolerance.min(1.0e-10);
        scf.residual_tolerance = scf.residual_tolerance.min(1.0e-9);
    }
}

/// The conductor model of a post-SCF request with the same thresholds.
pub(crate) fn conductor(options: &GeneratedScfOptions) -> GeneratedScfOptions {
    let mut options = conductor_options(options);
    tighten(&mut options);
    options
}

/// `dX/ds` at the conductor, the restoring part of a post-SCF observable.
pub(crate) struct StrengthSlope {
    pub values: Vec<f64>,
    /// Largest change when the leading step error is removed.
    pub step_error: f64,
}

/// [`StrengthSlope`] of the observable that `evaluate` returns for a model.
/// The caller's components must be continuous in the strength: a state that
/// changes its character between two strengths shows as an unsettled slope
/// and is refused.
pub(crate) fn slope(
    options: &GeneratedScfOptions,
    mut evaluate: impl FnMut(&GeneratedScfOptions) -> Result<Vec<f64>>,
) -> Result<StrengthSlope> {
    let mut central = |step: f64| -> Result<Vec<f64>> {
        let plus = evaluate(&at_strength(options, step)?)?;
        let minus = evaluate(&at_strength(options, -step)?)?;
        if plus.len() != minus.len() {
            return Err(GxtbError::InvalidInput(
                "a post-SCF CPCM-X observable changed its size with the restoring strength".into(),
            ));
        }
        Ok(plus.iter().zip(&minus).map(|(p, m)| (p - m) / (2.0 * step)).collect())
    };
    let coarse = central(STEP)?;
    let fine = central(0.5 * STEP)?;
    let mut step_error = 0.0_f64;
    let mut size = 0.0_f64;
    let values: Vec<f64> = coarse
        .iter()
        .zip(&fine)
        .map(|(coarse, fine)| {
            let correction = (fine - coarse) / 3.0;
            step_error = step_error.max(correction.abs());
            size = size.max(fine.abs());
            fine + correction
        })
        .collect();
    // `f64::max` passes over NaN, so the values themselves are checked.
    let finite = values.iter().all(|value| value.is_finite());
    if !finite || step_error > 1.0e-3 * size.max(1.0e-3) {
        return Err(GxtbError::InvalidInput(format!(
            "the post-SCF CPCM-X response did not settle with the restoring strength (change \
             {step_error:.3e} of {size:.3e}); the reference may switch between two solutions"
        )));
    }
    Ok(StrengthSlope { values, step_error })
}

/// Adds the slope to the entries of a result, in the order of `evaluate`.
pub(crate) fn add_to<'a>(targets: impl Iterator<Item = &'a mut f64>, values: &[f64]) {
    for (target, value) in targets.zip(values) {
        *target += value;
    }
}

/// The line of properties that the post-SCF mode evaluates on the conductor
/// density without the response of the restoring free energy.
pub(crate) fn conductor_note(property: &str) -> String {
    format!(
        "MODEL [CPCM-X post-SCF] evaluated on the conductor density, without the response of the post-SCF free energy: {property}. The scf mode has the restoring potential in the density itself."
    )
}

/// The line a result carries when its restoring part comes from [`slope`].
pub(crate) fn note(observable: &str, slope: &StrengthSlope) -> String {
    format!(
        "MODEL [CPCM-X post-SCF] The restoring part of the {observable} is the derivative of the analytic {observable} in the strength of the free energy (steps {STEP} and {}, step error {:.1e}).",
        0.5 * STEP,
        slope.step_error
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solvation::SolvationRequest;

    fn options() -> GeneratedScfOptions {
        let request = SolvationRequest::cpcmx_from_solvent_name(
            "data/parameters",
            "water",
            CpcmxMode::PostScf,
        );
        GeneratedScfOptions { solvation: Some(request.unwrap()), ..Default::default() }
    }

    fn strength(options: &GeneratedScfOptions) -> f64 {
        let request = options.solvation.as_ref().unwrap().cpcmx.as_ref().unwrap();
        assert_eq!(request.mode, CpcmxMode::SelfConsistent);
        request.strength
    }

    fn along(f: impl Fn(f64) -> f64) -> Result<StrengthSlope> {
        slope(&options(), |options| Ok(vec![f(strength(options))]))
    }

    /// A quartic polynomial leaves no error after the extrapolation. The
    /// reported error is the removed one, `h²/4` times the cubic coefficient.
    #[test]
    fn polynomials_give_their_slope_and_their_step_error() {
        let result = along(|s| 7.0 - 3.0 * s + 2.0 * s * s + 5.0 * s.powi(3) - s.powi(4)).unwrap();
        assert!((result.values[0] + 3.0).abs() < 1.0e-12);
        assert!((result.step_error - 5.0 * STEP * STEP / 4.0).abs() < 1.0e-12);
    }

    /// The change on refinement is `b h²/4 = 1e-4 b`. It is accepted up to a
    /// thousandth of the slope `a + b h²/4`, or of 1e-3 for a vanishing one.
    #[test]
    fn the_acceptance_threshold_is_where_it_is_stated() {
        let cubic = |a: f64, b: f64| along(move |s| a * s + b * s.powi(3)).is_ok();
        assert!(cubic(1.0, 9.9) && !cubic(1.0, 10.2));
        assert!(cubic(0.0, 0.0099) && !cubic(0.0, 0.0102));
        assert!(cubic(0.0, 0.0), "a slope of zero is a result");
    }

    #[test]
    fn unsettled_and_invalid_observables_are_refused() {
        assert!(along(|s| if s > 0.0 { 1.0 } else { 0.0 }).is_err(), "a jump at s = 0");
        for bad in [f64::NAN, f64::INFINITY] {
            assert!(along(|_| bad).is_err());
            assert!(along(|s| if s == STEP { bad } else { s }).is_err(), "one bad sample");
        }
        let lengths = slope(&options(), |options| {
            Ok(vec![0.0; if strength(options) > 0.0 { 2 } else { 1 }])
        });
        assert!(lengths.is_err(), "the size may not depend on the strength");
        let failed = slope(&options(), |_| Err(GxtbError::InvalidInput("sample".into())));
        assert!(failed.err().unwrap().to_string().contains("sample"));
        let mut plain = options();
        plain.solvation.as_mut().unwrap().cpcmx = None;
        assert!(at_strength(&plain, 0.1).is_err());
        plain.solvation = None;
        assert!(at_strength(&plain, 0.1).is_err());
    }

    /// Thresholds only tighten, in the field-free and the magnetic SCF.
    #[test]
    fn thresholds_only_tighten() {
        let mut request = options();
        request.magnetic_field = Some(crate::magnetic::MagneticFieldRequest::new([0.0; 3]));
        let loose = at_strength(&request, 0.1).unwrap();
        assert_eq!(loose.scf.density_tolerance, 1.0e-9);
        assert_eq!(loose.magnetic_field.unwrap().options.scf.residual_tolerance, 1.0e-9);
        request.scf.density_tolerance = 1.0e-11;
        request.magnetic_field.as_mut().unwrap().options.scf.residual_tolerance = 1.0e-12;
        let tight = conductor(&request);
        assert_eq!(tight.scf.density_tolerance, 1.0e-11);
        assert_eq!(tight.magnetic_field.unwrap().options.scf.residual_tolerance, 1.0e-12);
        assert!(tight.solvation.unwrap().cpcmx.is_none());
    }
}
