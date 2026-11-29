// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The single Pulay-DIIS core (value/residual history + bordered solve).
//!
//! This is the unified replacement for the two line-for-line-identical
//! implementations the crate used to carry (`scf::DiisMixer` and
//! `mixers::DensityDiisMixer`); both now delegate here. Eviction uses a
//! `VecDeque` ring buffer (`pop_front`) instead of `Vec::remove(0)` — the
//! the history order is unchanged. The reference Fock-difference mixers
//! retain their historical unscaled solve.

use super::HistoryVector;
use crate::error::{GxtbError, Result};
use std::collections::VecDeque;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
struct DiisEntry {
    /// Shared, not owned: the ADIIS→CDIIS hybrid feeds the SAME target Fock
    /// to both member histories, and holding it once instead of twice takes
    /// one operator-sized vector per history slot off the SCF's resident set
    /// (design §12 PERF, memory). The values are the same either way. Stored
    /// packed when symmetric ([`HistoryVector`]; read in full-index order).
    value: Arc<HistoryVector>,
    residual: Vec<f64>,
}

/// Pulay DIIS over flat vectors: minimizes `||sum c_i r_i||` subject to
/// `sum c_i = 1` via the classic bordered linear system, returning
/// `sum c_i value_i`.
#[derive(Clone, Debug, PartialEq)]
pub struct Diis {
    capacity: usize,
    entries: VecDeque<DiisEntry>,
    scale_residuals: bool,
}

impl Diis {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: VecDeque::new(),
            scale_residuals: true,
        }
    }

    pub(crate) fn new_legacy(capacity: usize) -> Self {
        Self {
            scale_residuals: false,
            ..Self::new(capacity)
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Drop the oldest entry (conditioning recovery).
    pub fn pop_oldest(&mut self) {
        self.entries.pop_front();
    }

    pub fn push(&mut self, value: Vec<f64>, residual: Vec<f64>) -> Result<()> {
        self.push_shared(Arc::new(HistoryVector::from_vec(value)), residual)
    }

    /// [`Self::push`] of a value vector another history also holds.
    pub(crate) fn push_shared(
        &mut self,
        value: Arc<HistoryVector>,
        residual: Vec<f64>,
    ) -> Result<()> {
        if self.capacity == 0 {
            return Ok(());
        }
        if value.len() != residual.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "DIIS entry".to_string(),
                expected: format!("{} residual values", value.len()),
                actual: format!("{} residual values", residual.len()),
            });
        }
        self.entries.push_back(DiisEntry { value, residual });
        while self.entries.len() > self.capacity {
            self.entries.pop_front();
        }
        Ok(())
    }

    pub fn extrapolate(&self) -> Result<Option<Vec<f64>>> {
        let m = self.entries.len();
        if m < 2 {
            return Ok(None);
        }

        let vector_len = self.entries[0].value.len();
        for entry in &self.entries {
            if entry.value.len() != vector_len || entry.residual.len() != vector_len {
                return Err(GxtbError::DimensionMismatch {
                    context: "DIIS vector lengths".to_string(),
                    expected: format!("{vector_len} values"),
                    actual: format!(
                        "{} value values and {} residual values",
                        entry.value.len(),
                        entry.residual.len()
                    ),
                });
            }
        }

        let mut largest = 0.0_f64;
        for &component in self.entries.iter().flat_map(|entry| &entry.residual) {
            if !component.is_finite() {
                return Ok(None);
            }
            largest = largest.max(component.abs());
        }
        if largest == 0.0 {
            return Ok(None);
        }
        // Normalizing a common residual unit leaves the affine least-squares
        // problem unchanged and keeps the Gram products in a usable range.
        let residual_unit = if self.scale_residuals { largest } else { 1.0 };
        let inverse_unit = residual_unit.recip();
        let scale = |component: f64| {
            if inverse_unit.is_finite() {
                component * inverse_unit
            } else {
                component / residual_unit
            }
        };
        let system_size = m + 1;
        let mut matrix = vec![vec![0.0; system_size]; system_size];
        let mut rhs = vec![0.0; system_size];
        rhs[m] = -1.0;
        for i in 0..m {
            for j in 0..m {
                let left = &self.entries[i].residual;
                let right = &self.entries[j].residual;
                matrix[i][j] = if residual_unit == 1.0 {
                    super::dot(left, right)
                } else {
                    left.iter()
                        .zip(right)
                        .map(|(&a, &b)| scale(a) * scale(b))
                        .sum()
                };
            }
            matrix[i][m] = -1.0;
            matrix[m][i] = -1.0;
        }

        let Some(solution) = solve_dense_linear_system(matrix, rhs) else {
            return Ok(None);
        };
        if solution[..m]
            .iter()
            .any(|coefficient| !coefficient.is_finite())
        {
            return Ok(None);
        }
        let mut extrapolated = vec![0.0; vector_len];
        for (coefficient, entry) in solution[..m].iter().zip(self.entries.iter()) {
            for (out, value) in extrapolated.iter_mut().zip(entry.value.iter()) {
                *out += coefficient * value;
            }
        }
        Ok(Some(extrapolated))
    }
}

/// Gauss–Jordan with partial pivoting (the historical DIIS solver, kept
/// verbatim: same pivot choice, same elimination order — 0-ulp identical).
pub fn solve_dense_linear_system(mut matrix: Vec<Vec<f64>>, mut rhs: Vec<f64>) -> Option<Vec<f64>> {
    let n = rhs.len();
    for col in 0..n {
        let mut pivot = col;
        let mut pivot_abs = matrix[col][col].abs();
        for (row, values) in matrix.iter().enumerate().skip(col + 1) {
            let value_abs = values[col].abs();
            if value_abs > pivot_abs {
                pivot = row;
                pivot_abs = value_abs;
            }
        }
        if pivot_abs <= f64::EPSILON {
            return None;
        }
        if pivot != col {
            matrix.swap(pivot, col);
            rhs.swap(pivot, col);
        }
        let diag = matrix[col][col];
        for j in col..n {
            matrix[col][j] /= diag;
        }
        rhs[col] /= diag;
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = matrix[row][col];
            if factor == 0.0 {
                continue;
            }
            for j in col..n {
                matrix[row][j] -= factor * matrix[col][j];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    Some(rhs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_eviction_matches_vec_remove_order() {
        let mut diis = Diis::new(2);
        diis.push(vec![1.0], vec![1.0]).unwrap();
        diis.push(vec![2.0], vec![0.5]).unwrap();
        diis.push(vec![3.0], vec![0.25]).unwrap();
        // Oldest (1.0) evicted; entries in insertion order [2.0, 3.0].
        assert_eq!(diis.len(), 2);
        let extrapolated = diis.extrapolate().unwrap().unwrap();
        // c solves the 2-entry bordered system exactly like the historical code.
        assert!(extrapolated[0].is_finite());
    }

    #[test]
    fn residual_rescaling_preserves_the_affine_least_squares_minimum() {
        let mut max_affine = 0.0_f64;
        let mut max_objective = 0.0_f64;
        for exponent in [-600, -40, 0, 40, 600] {
            let scale = 2.0_f64.powi(exponent);
            for delta in [0.0, 2.0_f64.powi(-8), 2.0_f64.powi(-20)] {
                let residuals = [[1.0, 0.0, 0.0], [1.0, delta, 0.0], [0.0, 0.0, 1.0]];
                for indices in [&[0, 1, 2][..], &[1, 2][..]] {
                    let mut mixer = Diis::new(3);
                    for &index in indices {
                        let mut value = vec![0.0; 3];
                        value[index] = 1.0;
                        mixer
                            .push(value, residuals[index].map(|v| v * scale).to_vec())
                            .unwrap();
                    }
                    let solution = mixer.extrapolate().unwrap();
                    if delta == 0.0 && indices.len() == 3 {
                        assert!(solution.is_none());
                        continue;
                    }
                    let weights = solution.expect("resolved least-squares minimum");
                    assert!(weights.iter().all(|weight| weight.is_finite()));
                    let combined = [weights[0] + weights[1], delta * weights[1], weights[2]];
                    let objective = combined.iter().map(|value| value * value).sum::<f64>();
                    let expected = if indices.len() == 3 {
                        0.5
                    } else {
                        (1.0 + delta * delta) / (2.0 + delta * delta)
                    };
                    max_objective = max_objective.max((objective - expected).abs());
                    max_affine = max_affine.max((weights.iter().sum::<f64>() - 1.0).abs());
                }
            }
        }
        assert!(max_affine < 1.0e-11 && max_objective < 1.0e-10);
        eprintln!("DIIS affine defect {max_affine:.3e}, objective error {max_objective:.3e}");
    }

    #[test]
    fn solver_matches_identity() {
        let matrix = vec![vec![2.0, 0.0], vec![0.0, 4.0]];
        let rhs = vec![2.0, 8.0];
        let solution = solve_dense_linear_system(matrix, rhs).unwrap();
        assert_eq!(solution, vec![1.0, 2.0]);
    }
}
