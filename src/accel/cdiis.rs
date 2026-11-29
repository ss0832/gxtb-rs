// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! CDIIS: commutator DIIS on the Fock matrix.
//!
//! Residual = the ORTHONORMALIZED Roothaan commutator
//! `R = L^{-1}(F P S − S P F) L^{-T}` supplied by the driver; the mixed
//! Fock is the Pulay extrapolation `F = Σ c_i F_i` with `Σ c_i = 1`
//! minimizing `‖Σ c_i R_i‖`. On an ill-conditioned B-matrix the oldest
//! entries are dropped one at a time until the bordered solve succeeds
//! (never silently falling back to a damped step — that is the hybrid's
//! job).

use super::{Diis, FockAccelerator, HistoryVector, MixInput, max_abs};
use crate::error::Result;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Cdiis {
    diis: Diis,
    last_error: f64,
}

impl Cdiis {
    pub fn new(capacity: usize) -> Self {
        Self {
            diis: Diis::new(capacity),
            last_error: f64::NAN,
        }
    }

    pub fn len(&self) -> usize {
        self.diis.len()
    }

    /// Whether the history holds no entries yet.
    pub fn is_empty(&self) -> bool {
        self.diis.is_empty()
    }

    /// [`FockAccelerator::advance`] with the target Fock handed over as a
    /// vector the caller may also be holding (the hybrid shares one copy
    /// with its ADIIS member). Same arithmetic, same result.
    pub(crate) fn advance_shared(
        &mut self,
        fock: Arc<HistoryVector>,
        residual: &[f64],
    ) -> Result<Vec<f64>> {
        self.last_error = max_abs(residual);
        let target = Arc::clone(&fock);
        self.diis.push_shared(fock, residual.to_vec())?;
        loop {
            match self.diis.extrapolate()? {
                Some(fock) => return Ok(fock),
                // < 2 entries: no extrapolation possible — return the target.
                None if self.diis.len() < 2 => return Ok(target.to_vec()),
                // Ill-conditioned B-matrix: drop the oldest and retry.
                None => self.diis.pop_oldest(),
            }
        }
    }
}

impl FockAccelerator for Cdiis {
    fn advance(&mut self, input: MixInput<'_>) -> Result<Vec<f64>> {
        self.advance_shared(
            Arc::new(HistoryVector::from_slice(input.fock)),
            input.residual,
        )
    }

    fn error(&self) -> f64 {
        self.last_error
    }

    fn reset(&mut self) {
        self.diis.clear();
        self.last_error = f64::NAN;
    }

    fn name(&self) -> &'static str {
        "cdiis"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::{dot, solve_dense_linear_system};

    /// Pulay extrapolation over plain vectors (the former storage), with the
    /// same drop-the-oldest recovery.
    fn reference_cdiis(entries: &mut Vec<(Vec<f64>, Vec<f64>)>) -> Vec<f64> {
        loop {
            let m = entries.len();
            if m < 2 {
                return entries[m - 1].0.clone();
            }
            let unit = entries
                .iter()
                .flat_map(|(_, residual)| residual)
                .map(|value| value.abs())
                .fold(0.0_f64, f64::max);
            if unit == 0.0 {
                entries.remove(0);
                continue;
            }
            // This fixture's unit is normal and its reciprocal is finite.
            let inverse_unit = unit.recip();
            let scaled: Vec<Vec<f64>> = entries
                .iter()
                .map(|(_, residual)| residual.iter().map(|value| value * inverse_unit).collect())
                .collect();
            let mut matrix = vec![vec![0.0; m + 1]; m + 1];
            let mut rhs = vec![0.0; m + 1];
            rhs[m] = -1.0;
            for i in 0..m {
                for j in 0..m {
                    matrix[i][j] = dot(&scaled[i], &scaled[j]);
                }
                matrix[i][m] = -1.0;
                matrix[m][i] = -1.0;
            }
            match solve_dense_linear_system(matrix, rhs) {
                Some(solution) => {
                    let mut mixed = vec![0.0; entries[0].0.len()];
                    for (coefficient, (fock, _)) in solution[..m].iter().zip(entries.iter()) {
                        for (out, value) in mixed.iter_mut().zip(fock.iter()) {
                            *out += coefficient * value;
                        }
                    }
                    return mixed;
                }
                None => {
                    entries.remove(0);
                }
            }
        }
    }

    /// CDIIS over a packed (symmetric, one- and two-block) Fock history mixes
    /// exactly the words the plain-vector extrapolation does (design §12 (the scaling survey),
    /// memory: the stored Fock is read back in full-index order).
    #[test]
    fn the_packed_fock_history_extrapolates_bit_for_bit() {
        let mut seed = 0x51_7CC1_B727_220A_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        for (n, blocks) in [(37usize, 1usize), (35, 2)] {
            let len = blocks * n * n;
            let mut cdiis = Cdiis::new(6);
            let mut entries: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
            for cycle in 0..9 {
                let mut fock = vec![0.0; len];
                for block in 0..blocks {
                    let base = block * n * n;
                    for i in 0..n {
                        for j in i..n {
                            let value = 3.0 * next();
                            fock[base + i * n + j] = value;
                            fock[base + j * n + i] = value;
                        }
                    }
                }
                let residual: Vec<f64> = (0..len).map(|_| 1.0e-2 * next()).collect();
                let mixed = cdiis
                    .advance(MixInput {
                        fock: &fock,
                        density: &[],
                        residual: &residual,
                    })
                    .unwrap();
                entries.push((fock, residual));
                if entries.len() > 6 {
                    entries.remove(0);
                }
                let reference = reference_cdiis(&mut entries);
                assert_eq!(reference.len(), mixed.len());
                for (k, (x, y)) in reference.iter().zip(mixed.iter()).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "n {n} x {blocks}: cycle {cycle}, entry {k}"
                    );
                }
            }
        }
    }
}
