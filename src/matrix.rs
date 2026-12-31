// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use std::ops::{Index, IndexMut};

use faer::linalg::matmul::matmul;
use faer::{Accum, Par};

use crate::error::{GxtbError, Result};

/// Smallest output/contraction dimension at which dense multiplication switches
/// from the in-place triple loop to the faer GEMM backend. Small matrices keep
/// the direct loop so their accumulation order (and bit-level results) are
/// unchanged; larger matrices use the blocked/SIMD GEMM for throughput.
pub(crate) const FAER_MATMUL_MIN_DIM: usize = 64;

#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    nrows: usize,
    ncols: usize,
    data: Vec<f64>,
}

impl Matrix {
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            data: vec![0.0; nrows * ncols],
        }
    }

    pub fn from_vec(nrows: usize, ncols: usize, data: Vec<f64>) -> Result<Self> {
        if data.len() != nrows * ncols {
            return Err(GxtbError::DimensionMismatch {
                context: "Matrix::from_vec".to_string(),
                expected: format!("{} values", nrows * ncols),
                actual: format!("{} values", data.len()),
            });
        }
        Ok(Self { nrows, ncols, data })
    }

    pub fn identity(n: usize) -> Self {
        let mut matrix = Self::zeros(n, n);
        for i in 0..n {
            matrix[(i, i)] = 1.0;
        }
        matrix
    }

    pub fn nrows(&self) -> usize {
        self.nrows
    }

    pub fn ncols(&self) -> usize {
        self.ncols
    }

    pub fn data(&self) -> &[f64] {
        &self.data
    }

    pub(crate) fn data_mut(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Transfer the row-major buffer without copying its entries.
    pub(crate) fn into_data(self) -> Vec<f64> {
        self.data
    }

    /// Overwrite every element with `value`, keeping the allocation.
    ///
    /// For a buffer that is rebuilt many times with the same shape, this is the
    /// difference between one allocation and one per rebuild.
    pub fn fill(&mut self, value: f64) {
        self.data.fill(value);
    }

    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.ncols, self.nrows);
        for_each_tile(self.nrows, self.ncols, |i, j| out[(j, i)] = self[(i, j)]);
        out
    }

    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        self.mul_with_layout::<false, false>(rhs)
    }

    pub(crate) fn transpose_mul(&self, rhs: &Self) -> Result<Self> {
        self.mul_with_layout::<true, false>(rhs)
    }

    pub(crate) fn mul_transpose(&self, rhs: &Self) -> Result<Self> {
        self.mul_with_layout::<false, true>(rhs)
    }

    fn mul_with_layout<const TRANSPOSE_LHS: bool, const TRANSPOSE_RHS: bool>(
        &self,
        rhs: &Self,
    ) -> Result<Self> {
        let (rows, inner) = if TRANSPOSE_LHS {
            (self.ncols, self.nrows)
        } else {
            (self.nrows, self.ncols)
        };
        let (rhs_rows, cols) = if TRANSPOSE_RHS {
            (rhs.ncols, rhs.nrows)
        } else {
            (rhs.nrows, rhs.ncols)
        };
        if inner != rhs_rows {
            return Err(GxtbError::DimensionMismatch {
                context: "matrix multiplication".to_string(),
                expected: format!("left ncols == right nrows ({inner} == ?)"),
                actual: format!("right nrows {rhs_rows}"),
            });
        }

        let mut out = Self::zeros(rows, cols);
        if rows.max(inner).max(cols) >= FAER_MATMUL_MIN_DIM {
            let lhs_view = faer::MatRef::from_row_major_slice(&self.data, self.nrows, self.ncols);
            let rhs_view = faer::MatRef::from_row_major_slice(&rhs.data, rhs.nrows, rhs.ncols);
            let lhs_view = if TRANSPOSE_LHS { lhs_view.transpose() } else { lhs_view };
            let rhs_view = if TRANSPOSE_RHS { rhs_view.transpose() } else { rhs_view };
            let product = faer::MatMut::from_row_major_slice_mut(&mut out.data, rows, cols);
            matmul(product, Accum::Replace, lhs_view, rhs_view, 1.0, Par::rayon(0));
            return Ok(out);
        }

        for i in 0..rows {
            for k in 0..inner {
                let aik = if TRANSPOSE_LHS { self[(k, i)] } else { self[(i, k)] };
                if aik == 0.0 {
                    continue;
                }
                for j in 0..cols {
                    let bkj = if TRANSPOSE_RHS { rhs[(j, k)] } else { rhs[(k, j)] };
                    out[(i, j)] += aik * bkj;
                }
            }
        }
        Ok(out)
    }

    pub fn mul_vec(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        if self.ncols != rhs.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "matrix-vector multiplication".to_string(),
                expected: format!("{} vector entries", self.ncols),
                actual: format!("{} vector entries", rhs.len()),
            });
        }

        let mut out = vec![0.0; self.nrows];
        for i in 0..self.nrows {
            for j in 0..self.ncols {
                out[i] += self[(i, j)] * rhs[j];
            }
        }
        Ok(out)
    }

    pub fn trace_product(&self, rhs: &Self) -> Result<f64> {
        if self.nrows != rhs.nrows || self.ncols != rhs.ncols {
            return Err(GxtbError::DimensionMismatch {
                context: "trace product".to_string(),
                expected: format!("{}x{}", self.nrows, self.ncols),
                actual: format!("{}x{}", rhs.nrows, rhs.ncols),
            });
        }

        Ok(self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(a, b)| a * b)
            .sum())
    }

    pub fn add_assign(&mut self, rhs: &Self) -> Result<()> {
        if self.nrows != rhs.nrows || self.ncols != rhs.ncols {
            return Err(GxtbError::DimensionMismatch {
                context: "matrix addition".to_string(),
                expected: format!("{}x{}", self.nrows, self.ncols),
                actual: format!("{}x{}", rhs.nrows, rhs.ncols),
            });
        }
        for (lhs, rhs) in self.data.iter_mut().zip(rhs.data.iter()) {
            *lhs += rhs;
        }
        Ok(())
    }

    pub fn add_scaled_assign(&mut self, rhs: &Self, scale: f64) -> Result<()> {
        if self.nrows != rhs.nrows || self.ncols != rhs.ncols {
            return Err(GxtbError::DimensionMismatch {
                context: "scaled matrix addition".to_string(),
                expected: format!("{}x{}", self.nrows, self.ncols),
                actual: format!("{}x{}", rhs.nrows, rhs.ncols),
            });
        }
        for (lhs, rhs) in self.data.iter_mut().zip(rhs.data.iter()) {
            *lhs += scale * rhs;
        }
        Ok(())
    }

    pub fn scaled(&self, scale: f64) -> Self {
        let mut out = self.clone();
        for value in out.data.iter_mut() {
            *value *= scale;
        }
        out
    }

    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        let mut out = self.clone();
        out.add_scaled_assign(rhs, -1.0)?;
        Ok(out)
    }

    pub fn frobenius_norm(&self) -> f64 {
        self.data
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt()
    }

    pub fn rms(&self) -> f64 {
        if self.data.is_empty() {
            0.0
        } else {
            self.frobenius_norm() / (self.data.len() as f64).sqrt()
        }
    }

    pub fn max_abs(&self) -> f64 {
        self.data
            .iter()
            .map(|value| value.abs())
            .fold(0.0, f64::max)
    }

    pub fn is_square(&self) -> bool {
        self.nrows == self.ncols
    }

    pub fn is_symmetric(&self, tolerance: f64) -> bool {
        if !self.is_square() {
            return false;
        }
        for i in 0..self.nrows {
            for j in (i + 1)..self.ncols {
                if (self[(i, j)] - self[(j, i)]).abs() > tolerance {
                    return false;
                }
            }
        }
        true
    }

    pub fn is_identity_approx(&self, tolerance: f64) -> bool {
        if !self.is_square() {
            return false;
        }
        for i in 0..self.nrows {
            for j in 0..self.ncols {
                let expected = if i == j { 1.0 } else { 0.0 };
                if (self[(i, j)] - expected).abs() > tolerance {
                    return false;
                }
            }
        }
        true
    }

    pub fn symmetrize(&mut self) {
        let n = self.nrows.min(self.ncols);
        for_each_tile(n, n, |i, j| {
            if i < j {
                let avg = 0.5 * (self[(i, j)] + self[(j, i)]);
                self[(i, j)] = avg;
                self[(j, i)] = avg;
            }
        });
    }
}

/// `M ← M − Mᵀ` of a square matrix.
pub(crate) fn antisymmetrize(matrix: &mut Matrix) {
    let n = matrix.nrows().min(matrix.ncols());
    for_each_tile(n, n, |i, j| {
        if i <= j {
            let difference = matrix[(i, j)] - matrix[(j, i)];
            matrix[(i, j)] = difference;
            matrix[(j, i)] = -difference;
        }
    });
}

/// `f(i, j)` for every element, tile by tile ([`crate::index_maps::for_each_tile`]).
pub(crate) fn for_each_tile(rows: usize, columns: usize, f: impl FnMut(usize, usize)) {
    crate::index_maps::for_each_tile::<32>(rows, columns, f);
}

impl Index<(usize, usize)> for Matrix {
    type Output = f64;

    fn index(&self, index: (usize, usize)) -> &Self::Output {
        let (row, col) = index;
        &self.data[row * self.ncols + col]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, index: (usize, usize)) -> &mut Self::Output {
        let (row, col) = index;
        &mut self.data[row * self.ncols + col]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deterministic_matrix(nrows: usize, ncols: usize, seed: f64) -> Matrix {
        let mut matrix = Matrix::zeros(nrows, ncols);
        for row in 0..nrows {
            for col in 0..ncols {
                let x = (row as f64) * 0.013 + (col as f64) * 0.027 + seed;
                matrix[(row, col)] = x.sin() + 0.5 * x.cos();
            }
        }
        matrix
    }

    fn naive_mul(a: &Matrix, b: &Matrix) -> Matrix {
        let mut out = Matrix::zeros(a.nrows(), b.ncols());
        for i in 0..a.nrows() {
            for k in 0..a.ncols() {
                let aik = a[(i, k)];
                for j in 0..b.ncols() {
                    out[(i, j)] += aik * b[(k, j)];
                }
            }
        }
        out
    }

    #[test]
    fn faer_backed_mul_matches_direct_loop_for_large_matrices() {
        // Dimensions above FAER_MATMUL_MIN_DIM route through the GEMM backend;
        // the result must match the direct accumulation to round-off.
        let n = FAER_MATMUL_MIN_DIM + 8;
        let a = deterministic_matrix(n, n, 0.1);
        let b = deterministic_matrix(n, n, 0.7);
        let faer = a.mul(&b).unwrap();
        let reference = naive_mul(&a, &b);
        let mut max_abs = 0.0_f64;
        for (lhs, rhs) in faer.data().iter().zip(reference.data().iter()) {
            max_abs = max_abs.max((lhs - rhs).abs());
        }
        assert!(max_abs < 1.0e-9, "max abs diff {max_abs}");
    }

    #[test]
    fn small_mul_uses_direct_loop_and_is_exact() {
        let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = Matrix::from_vec(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
        let product = a.mul(&b).unwrap();
        assert_eq!(product[(0, 0)], 58.0);
        assert_eq!(product[(0, 1)], 64.0);
        assert_eq!(product[(1, 0)], 139.0);
        assert_eq!(product[(1, 1)], 154.0);
    }
}
