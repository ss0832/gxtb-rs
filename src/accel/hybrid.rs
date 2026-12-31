// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The ADIIS→CDIIS hybrid (the production default mixer).
//!
//! Phase logic on `err = max|R|` of the orthonormalized Roothaan
//! commutator:
//!   - `err > HI` (far from convergence): pure ADIIS — the energy-model
//!     mixer that converges from poor guesses where plain DIIS diverges;
//!   - `err < LO` (endgame): pure CDIIS — the fastest local convergence;
//!   - in between: a log-linear blend `F = (1−w)·F_ADIIS + w·F_CDIIS`,
//!     `w = (log10 HI − log10 err)/(log10 HI − log10 LO)`.
//!
//! Both member histories are always fed (a phase switch never starts from
//! an empty subspace). A residual blow-up beyond `reset_factor` × the
//! previous error clears both histories (the classic DIIS taint rule) and
//! re-enters the ADIIS phase.

use super::{Adiis, Cdiis, FockAccelerator, HistoryVector, MixInput, max_abs};
use crate::error::Result;
use std::sync::Arc;

const HYBRID_HI: f64 = 1.0e-1;
const HYBRID_LO: f64 = 1.0e-4;

#[derive(Clone, Debug)]
pub struct AdiisCdiis {
    adiis: Adiis,
    cdiis: Cdiis,
    reset_factor: f64,
    previous_error: Option<f64>,
    last_error: f64,
}

impl AdiisCdiis {
    /// `capacity` = subspace size (the drivers pass `diis_size`);
    /// `reset_factor` = the residual blow-up ratio that clears the
    /// histories (the drivers pass `diis_reset_factor`, default 2.5;
    /// `<= 1` disables the reset).
    pub fn new(capacity: usize, reset_factor: f64) -> Self {
        Self {
            adiis: Adiis::new(capacity),
            cdiis: Cdiis::new(capacity),
            reset_factor,
            previous_error: None,
            last_error: f64::NAN,
        }
    }
}

impl FockAccelerator for AdiisCdiis {
    fn advance(&mut self, input: MixInput<'_>) -> Result<Vec<f64>> {
        let error = max_abs(input.residual);
        if let Some(previous) = self.previous_error
            && self.reset_factor > 1.0
            && error > self.reset_factor * previous
        {
            // Residual blow-up: the subspace is no longer usable — restart from the
            // current point (ADIIS phase re-entered automatically since the
            // error is large).
            self.adiis.reset();
            self.cdiis.reset();
        }
        self.previous_error = Some(error);
        self.last_error = error;

        // Feed both histories every cycle so a phase switch inherits a
        // populated subspace. They receive the SAME target Fock, so it is
        // copied once and shared (design §12 PERF, memory: one operator-sized
        // vector per history slot instead of two; the values are identical),
        // packed when symmetric ([`HistoryVector`], read in full-index order).
        let fock = Arc::new(HistoryVector::from_slice(input.fock));
        let adiis_fock =
            self.adiis
                .advance_shared(Arc::clone(&fock), input.density, input.residual)?;
        let cdiis_fock = self.cdiis.advance_shared(fock, input.residual)?;

        if !error.is_finite() || error > HYBRID_HI {
            return Ok(adiis_fock);
        }
        if error < HYBRID_LO {
            return Ok(cdiis_fock);
        }
        let weight = (HYBRID_HI.log10() - error.log10()) / (HYBRID_HI.log10() - HYBRID_LO.log10());
        let weight = weight.clamp(0.0, 1.0);
        Ok(adiis_fock
            .iter()
            .zip(cdiis_fock.iter())
            .map(|(a, c)| (1.0 - weight) * a + weight * c)
            .collect())
    }

    fn error(&self) -> f64 {
        self.last_error
    }

    fn reset(&mut self) {
        self.adiis.reset();
        self.cdiis.reset();
        self.previous_error = None;
        self.last_error = f64::NAN;
    }

    fn name(&self) -> &'static str {
        "adiis-cdiis"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_switch_and_blend_weights() {
        let mut hybrid = AdiisCdiis::new(4, 2.5);
        let fock = vec![1.0, 0.0, 0.0, 1.0];
        let density = vec![2.0, 0.0, 0.0, 0.0];
        // Far phase: large residual -> ADIIS branch (returns target on the
        // first cycle either way; this exercises the plumbing).
        let big = vec![0.5, 0.0, 0.0, -0.5];
        let mixed = hybrid
            .advance(MixInput {
                fock: &fock,
                density: &density,
                residual: &big,
            })
            .unwrap();
        assert_eq!(mixed, fock);
        assert!((hybrid.error() - 0.5).abs() < 1e-15);
        // Endgame: tiny residual -> CDIIS branch.
        let tiny = vec![1.0e-6, 0.0, 0.0, -1.0e-6];
        let mixed = hybrid
            .advance(MixInput {
                fock: &fock,
                density: &density,
                residual: &tiny,
            })
            .unwrap();
        assert_eq!(mixed.len(), fock.len());
        assert!((hybrid.error() - 1.0e-6).abs() < 1e-18);
    }

    #[test]
    fn residual_blowup_resets_histories() {
        let mut hybrid = AdiisCdiis::new(4, 2.5);
        let fock = vec![1.0];
        let density = vec![1.0];
        hybrid
            .advance(MixInput {
                fock: &fock,
                density: &density,
                residual: &[1.0e-3],
            })
            .unwrap();
        // 10x blow-up: both members restart (observable via CDIIS length).
        hybrid
            .advance(MixInput {
                fock: &fock,
                density: &density,
                residual: &[1.0e-2],
            })
            .unwrap();
        assert_eq!(hybrid.cdiis.len(), 1);
    }
}
