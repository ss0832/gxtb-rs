// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Pulay extrapolation of a common noncollinear Bloch Fock.
//!
//! The residual is the unmixed Fermi/Aufbau fixed-point error. The same
//! linear coefficients act on all complex spin blocks, so extrapolation
//! preserves Hermiticity and translation and is independent of the spin
//! axis. A new diagonalization supplies a physical trial density.

use super::{ComplexBlock, SpinBlockDensity, SpinBlockOperator};
use crate::accel::Diis;
use crate::error::Result;
use crate::matrix::Matrix;

pub(super) struct SpinorFockDiis {
    history: Diis,
    scale: f64,
    previous_residual: f64,
}

impl SpinorFockDiis {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            history: Diis::new(capacity),
            scale: 1.0,
            previous_residual: f64::INFINITY,
        }
    }

    pub(super) fn discard(&mut self) {
        self.history.clear();
    }

    pub(super) fn extrapolate(
        &mut self,
        fock: &SpinBlockOperator,
        density: &SpinBlockDensity,
        solved: &SpinBlockDensity,
        reset_factor: f64,
    ) -> Result<Option<SpinBlockOperator>> {
        let mut residual: Vec<f64> = parts([&solved.aa, &solved.ab, &solved.ba, &solved.bb])
            .into_iter()
            .zip(parts([&density.aa, &density.ab, &density.ba, &density.bb]))
            .flat_map(|(target, current)| target.iter().zip(current))
            .map(|(target, current)| target - current)
            .collect();
        let norm = residual.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !norm.is_finite() || norm <= f64::EPSILON {
            return Ok(None);
        }
        if norm > reset_factor * self.previous_residual {
            self.discard();
        }
        self.previous_residual = norm;
        if self.history.is_empty() {
            self.scale = norm.recip();
        }
        for value in &mut residual {
            *value *= self.scale;
        }
        let values = parts([&fock.aa, &fock.ab, &fock.ba, &fock.bb])
            .into_iter()
            .flatten()
            .copied()
            .collect();
        self.history.push(values, residual)?;
        let Some(extrapolated) = self.history.extrapolate()? else {
            return Ok(None);
        };
        if extrapolated.iter().any(|x| !x.is_finite()) {
            self.discard();
            return Ok(None);
        }
        let n = density.nao();
        let mut chunks = extrapolated.chunks_exact(n * n);
        let mut matrix = || Matrix::from_vec(n, n, chunks.next().unwrap().to_vec());
        let mut block = || -> Result<ComplexBlock> {
            Ok(ComplexBlock {
                re: matrix()?,
                im: matrix()?,
            })
        };
        Ok(Some(SpinBlockOperator {
            aa: block()?,
            ab: block()?,
            ba: block()?,
            bb: block()?,
        }))
    }
}

fn parts([aa, ab, ba, bb]: [&ComplexBlock; 4]) -> [&[f64]; 8] {
    [
        aa.re.data(),
        aa.im.data(),
        ab.re.data(),
        ab.im.data(),
        ba.re.data(),
        ba.im.data(),
        bb.re.data(),
        bb.im.data(),
    ]
}
