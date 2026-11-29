// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The single set of response-solver controls (design §2.2).
//!
//! Before the response-framework foundation the CPHF/UCPHF conjugate-gradient controls lived as four
//! hand-synchronized constant pairs (`hessian::mod`, `response::polarizability`,
//! `response::geometry_density`, `response::gradient`), the divergence guard
//! as a local constant inside each solver loop, and the preconditioner floor
//! as `MIN_ORBITAL_GAP` in `hessian::cpscf`. They all carried the same
//! numbers, with nothing checking the sync. This module is the one place the
//! numbers come from: every solver call site reads
//! [`ResponseSolverConfig::default()`], and the inner-loop constants read
//! [`ResponseSolverConfig::DEFAULT`] (a `const`, so the generated code and
//! the bit-parity snapshots are unchanged).
//!
//! The design §2.2 fields `indefinite` (`IndefiniteStrategy`) and
//! `exchange_antisym` (`ExchangeAntisym`) are NOT here yet: they belong to
//! the unified solver / anti-Hermitian sector of later C stages and would be
//! dead fields today.

use crate::error::{GxtbError, Result};

/// Controls shared by every linear-response solve (design §2.2).
///
/// Values are the analytic-Hessian values every acceptance test runs at; the
/// unit tests below pin them so a drift is a test failure, not a review find.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ResponseSolverConfig {
    /// Conjugate-gradient iteration cap (design §2.2: 500).
    pub max_iterations: usize,
    /// Relative-residual convergence threshold of the CG loop
    /// (`‖r‖/‖b‖ < tolerance` stops; design §2.2: 1e-10).
    pub tolerance: f64,
    /// Largest relative residual a caller accepts from a finished solve; above
    /// it the response is refused with a typed error rather than used
    /// (design §2.2: 1e-6). Compared NaN-safely as `!(residual <= accept)`.
    pub accept_residual: f64,
    /// Divergence guard: a relative residual above this factor means the
    /// operator is not SPD in this configuration and the solve is refused
    /// (design §2.2: 1e6; the lesson — CG on a non-SPD operator
    /// diverges rather than stalls, and a NaN residual passes every
    /// `residual > tol` check silently).
    pub divergence_factor: f64,
    /// Degeneracy screen (Eh): the smallest `|ε_m(k+q) − ε_n(k)|` over every
    /// band pair with a nonzero occupation difference that a response solve
    /// accepts before iterating (design §2.2: 1e-3; metals and accidental
    /// crossings are refused, not solved badly).
    pub min_denominator: f64,
    /// Jacobi preconditioner floor (Eh): `z = r / max(|Δε|, floor)` (the design notes
    /// §2.2: 1e-10). Also the propagator's degenerate-pair cutoff below which
    /// an occ-virt pair is left at zero response.
    pub preconditioner_floor: f64,
}

impl ResponseSolverConfig {
    /// The design §2.2 defaults, as a `const` so inner-loop guards can read
    /// them without any runtime cost.
    pub const DEFAULT: Self = Self {
        max_iterations: 500,
        tolerance: 1.0e-10,
        accept_residual: 1.0e-6,
        divergence_factor: 1.0e6,
        min_denominator: 1.0e-3,
        preconditioner_floor: 1.0e-10,
    };

    /// Reject a configuration whose fields are non-finite, non-positive, or
    /// inconsistent (an acceptance threshold tighter than the convergence
    /// threshold would refuse every converged solve). NaN-safe: every check is
    /// written so that a NaN fails it.
    pub fn validate(&self) -> Result<()> {
        if self.max_iterations == 0 {
            return Err(GxtbError::InvalidInput(
                "response solver config: max_iterations must be at least 1".to_string(),
            ));
        }
        for (name, value) in [
            ("tolerance", self.tolerance),
            ("accept_residual", self.accept_residual),
            ("divergence_factor", self.divergence_factor),
            ("min_denominator", self.min_denominator),
            ("preconditioner_floor", self.preconditioner_floor),
        ] {
            if !value.is_finite() || !(value > 0.0) {
                return Err(GxtbError::InvalidInput(format!(
                    "response solver config: {name} must be finite and positive, got {value}"
                )));
            }
        }
        if !(self.accept_residual >= self.tolerance) {
            return Err(GxtbError::InvalidInput(format!(
                "response solver config: accept_residual ({}) must not be tighter than \
                 tolerance ({})",
                self.accept_residual, self.tolerance
            )));
        }
        Ok(())
    }
}

impl Default for ResponseSolverConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The values the four retired constant pairs carried (500 / 1e-10), the
    /// retired `DIVERGENCE_FACTOR` (1e6), `MIN_ORBITAL_GAP` (1e-10), the
    /// DFPT `MINIMUM_DENOMINATOR` (1e-3) and the call-site acceptance
    /// threshold (1e-6). Bit-exact literals, so the snapshots cannot move.
    #[test]
    fn defaults_are_the_spec_2_2_values() {
        let config = ResponseSolverConfig::default();
        assert_eq!(config, ResponseSolverConfig::DEFAULT);
        assert_eq!(config.max_iterations, 500);
        assert_eq!(config.tolerance.to_bits(), 1.0e-10_f64.to_bits());
        assert_eq!(config.accept_residual.to_bits(), 1.0e-6_f64.to_bits());
        assert_eq!(config.divergence_factor.to_bits(), 1.0e6_f64.to_bits());
        assert_eq!(config.min_denominator.to_bits(), 1.0e-3_f64.to_bits());
        assert_eq!(config.preconditioner_floor.to_bits(), 1.0e-10_f64.to_bits());
        config.validate().expect("defaults validate");
    }

    #[test]
    fn validate_rejects_non_finite_non_positive_and_inconsistent_fields() {
        let bad = |mutate: fn(&mut ResponseSolverConfig)| {
            let mut config = ResponseSolverConfig::default();
            mutate(&mut config);
            match config.validate() {
                Err(GxtbError::InvalidInput(_)) => {}
                other => panic!("expected InvalidInput, got {other:?}"),
            }
        };
        bad(|c| c.max_iterations = 0);
        bad(|c| c.tolerance = f64::NAN);
        bad(|c| c.tolerance = 0.0);
        bad(|c| c.accept_residual = -1.0e-6);
        bad(|c| c.divergence_factor = f64::INFINITY);
        bad(|c| c.min_denominator = f64::NAN);
        bad(|c| c.preconditioner_floor = -0.0);
        // Acceptance tighter than convergence refuses every converged solve.
        bad(|c| c.accept_residual = 1.0e-12);
    }
}
