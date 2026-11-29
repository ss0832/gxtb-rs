// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Product rules for matrix-valued nuclear derivatives. For the positive
//! square root `X² = S`, the differentiated equation is a Sylvester equation.
//! Its spectral denominators are sums of positive square roots, allowing the
//! metric derivatives to remain well defined within degenerate eigenspaces.

use crate::Result;
use crate::matrix::Matrix;
use crate::virtual_orbitals::{congruence, invalid, symmetric_eigen};

#[derive(Clone)]
pub(in crate::virtual_orbitals) struct MatrixMotion {
    pub value: Matrix,
    pub x: Matrix,
    pub y: Matrix,
    pub xy: Matrix,
}

impl MatrixMotion {
    pub fn constant(value: Matrix) -> Self {
        let zero = Matrix::zeros(value.nrows(), value.ncols());
        Self {
            value,
            x: zero.clone(),
            y: zero.clone(),
            xy: zero,
        }
    }

    pub fn transpose(&self) -> Self {
        Self {
            value: self.value.transpose(),
            x: self.x.transpose(),
            y: self.y.transpose(),
            xy: self.xy.transpose(),
        }
    }

    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        let value = self.value.mul(&rhs.value)?;
        let mut x = self.x.mul(&rhs.value)?;
        x.add_assign(&self.value.mul(&rhs.x)?)?;
        let mut y = self.y.mul(&rhs.value)?;
        y.add_assign(&self.value.mul(&rhs.y)?)?;
        let mut xy = self.xy.mul(&rhs.value)?;
        xy.add_assign(&self.x.mul(&rhs.y)?)?;
        xy.add_assign(&self.y.mul(&rhs.x)?)?;
        xy.add_assign(&self.value.mul(&rhs.xy)?)?;
        Ok(Self { value, x, y, xy })
    }

    pub fn add_scaled_assign(&mut self, rhs: &Self, scale: f64) -> Result<()> {
        self.value.add_scaled_assign(&rhs.value, scale)?;
        self.x.add_scaled_assign(&rhs.x, scale)?;
        self.y.add_scaled_assign(&rhs.y, scale)?;
        self.xy.add_scaled_assign(&rhs.xy, scale)
    }

    pub fn inverse_sqrt(&self) -> Result<Self> {
        let n = self.value.nrows();
        if n == 0 {
            return Ok(self.clone());
        }
        let eig = symmetric_eigen(&self.value)?;
        if eig.values[0] <= 1e-12 * eig.values[n - 1].max(1.0) {
            return Err(invalid(
                "the differentiable physical metric is rank deficient",
            ));
        }
        let roots: Vec<_> = eig.values.iter().map(|v| v.sqrt()).collect();
        let u = &eig.vectors;
        let solve_root = |rhs: &Matrix| -> Result<Matrix> {
            let mut q = congruence(rhs, u)?;
            for i in 0..n {
                for j in 0..n {
                    q[(i, j)] /= roots[i] + roots[j];
                }
            }
            u.mul(&q.mul(&u.transpose())?)
        };
        let root_x = solve_root(&self.x)?;
        let root_y = solve_root(&self.y)?;
        let mut mixed = self.xy.clone();
        mixed.add_scaled_assign(&root_x.mul(&root_y)?, -1.0)?;
        mixed.add_scaled_assign(&root_y.mul(&root_x)?, -1.0)?;
        let root_xy = solve_root(&mixed)?;
        let mut inv_columns = u.clone();
        for j in 0..n {
            for i in 0..n {
                inv_columns[(i, j)] /= roots[j];
            }
        }
        let value = inv_columns.mul(&u.transpose())?;
        let x = value.mul(&root_x.mul(&value)?)?.scaled(-1.0);
        let y = value.mul(&root_y.mul(&value)?)?.scaled(-1.0);
        let mut xy = value.mul(&root_xy.mul(&value)?)?.scaled(-1.0);
        xy.add_scaled_assign(&x.mul(&root_y.mul(&value)?)?, -1.0)?;
        xy.add_scaled_assign(&y.mul(&root_x.mul(&value)?)?, -1.0)?;
        Ok(Self { value, x, y, xy })
    }
}

/// Normalize the evolving frame using its complete physical Gram metric.
pub(in crate::virtual_orbitals) fn normalize_frame(
    frame: &MatrixMotion,
    metric: &MatrixMotion,
) -> Result<MatrixMotion> {
    if frame.value.ncols() == 0 {
        return Ok(frame.clone());
    }
    let gram = frame.transpose().mul(metric)?.mul(frame)?;
    frame.mul(&gram.inverse_sqrt()?)
}
