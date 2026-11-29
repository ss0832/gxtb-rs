// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Finite-step transport for the positive, unaliased AO metric.
//!
//! A midpoint link is correct to first order but need not be an isometry
//! between endpoint metrics. In orthonormal frames use its polar unitary,
//! then return to the endpoint AO frames. No metric eigenvalue or singular
//! value is replaced by a floor. The correction starts at second order when
//! `B(0)=S` and `B'(0)+B'(0)^H=S'`; thus the infinitesimal field operator is
//! retained. This is a finite-step discretization of that model connection,
//! not an exact finite-wavevector Gaussian position matrix element.
use crate::error::{GxtbError, Result};
use faer::mat::Mat;
use faer::{Side, c64};

pub(crate) fn product(a: &Mat<c64>, b: &Mat<c64>) -> Mat<c64> {
    Mat::from_fn(a.nrows(), b.ncols(), |i, j| {
        (0..a.ncols()).map(|k| a[(i, k)] * b[(k, j)]).sum()
    })
}

pub(crate) fn roots(s: &Mat<c64>) -> Result<(Mat<c64>, Mat<c64>)> {
    let eigen = s
        .self_adjoint_eigen(Side::Lower)
        .map_err(|e| GxtbError::InvalidInput(format!("AO metric eigensolve failed: {e:?}")))?;
    let n = s.nrows();
    let mut root = Mat::<c64>::zeros(n, n);
    let mut inverse = Mat::<c64>::zeros(n, n);
    for p in 0..n {
        let value = eigen.S()[p].re;
        if !value.is_finite() || value <= 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "AO metric is not positive definite: eigenvalue {value:e}"
            )));
        }
        for i in 0..n {
            for j in 0..n {
                let v = eigen.U()[(i, p)] * eigen.U()[(j, p)].conj();
                root[(i, j)] += v * value.sqrt();
                inverse[(i, j)] += v / value.sqrt();
            }
        }
    }
    Ok((root, inverse))
}

pub(crate) fn compatible_link(
    left: &Mat<c64>,
    right: &Mat<c64>,
    raw: &Mat<c64>,
) -> Result<Mat<c64>> {
    let n = left.nrows();
    if n == 0
        || left.ncols() != n
        || right.nrows() != n
        || right.ncols() != n
        || raw.nrows() != n
        || raw.ncols() != n
    {
        return Err(GxtbError::InvalidInput(
            "Berry metric transport needs square matrices of one size".into(),
        ));
    }
    let (left_root, left_inverse) = roots(left)?;
    let (right_root, right_inverse) = roots(right)?;
    let normalized = product(&product(&left_inverse, raw), &right_inverse);
    let svd = normalized.svd().map_err(|e| {
        GxtbError::InvalidInput(format!("Berry metric transport SVD failed: {e:?}"))
    })?;
    let largest = svd.S()[0].re;
    let smallest = svd.S()[n - 1].re;
    if !(smallest > 64.0 * f64::EPSILON * largest && largest.is_finite()) {
        return Err(GxtbError::InvalidInput(format!(
            "Berry metric transport is singular: singular values [{smallest:e},{largest:e}]; refine the link"
        )));
    }
    let unitary = Mat::from_fn(n, n, |i, j| {
        (0..n)
            .map(|p| svd.U()[(i, p)] * svd.V()[(j, p)].conj())
            .sum()
    });
    Ok(product(&product(&left_root, &unitary), &right_root))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn identity(n: usize) -> Mat<c64> {
        Mat::from_fn(n, n, |i, j| c64::new(if i == j { 1.0 } else { 0.0 }, 0.0))
    }
    #[test]
    fn link_is_an_endpoint_metric_isometry_for_noncommuting_metrics() {
        let left = Mat::from_fn(2, 2, |i, j| c64::new([[2.0, 0.3], [0.3, 1.5]][i][j], 0.0));
        let right = Mat::from_fn(2, 2, |i, j| c64::new([[1.7, -0.2], [-0.2, 1.2]][i][j], 0.0));
        let raw = Mat::from_fn(2, 2, |i, j| {
            c64::new(
                [[1.6, 0.2], [0.2, 1.1]][i][j],
                [[0.1, -0.3], [0.2, -0.1]][i][j],
            )
        });
        let fixed = compatible_link(&left, &right, &raw).unwrap();
        let (_, li) = roots(&left).unwrap();
        let (_, ri) = roots(&right).unwrap();
        let q = product(&product(&li, &fixed), &ri);
        let adjoint = Mat::from_fn(2, 2, |i, j| q[(j, i)].conj());
        let gram = product(&adjoint, &q);
        for i in 0..2 {
            for j in 0..2 {
                assert!((gram[(i, j)] - identity(2)[(i, j)]).norm() < 1.0e-12);
            }
        }
    }
    #[test]
    fn normalization_preserves_the_first_order_field_link() {
        let left = Mat::from_fn(2, 2, |i, j| c64::new([[2.0, 0.3], [0.3, 1.5]][i][j], 0.0));
        let mut errors = Vec::new();
        for h in [1.0e-3, 5.0e-4] {
            let right = Mat::from_fn(2, 2, |i, j| {
                left[(i, j)] + c64::new(h * [[0.2, 0.1], [0.1, 0.3]][i][j], 0.0)
            });
            let raw = Mat::from_fn(2, 2, |i, j| {
                left[(i, j)]
                    + c64::new(
                        0.5 * h * [[0.2, 0.1], [0.1, 0.3]][i][j],
                        -h * [[0.7, 0.2], [0.2, -0.3]][i][j],
                    )
            });
            let fixed = compatible_link(&left, &right, &raw).unwrap();
            let mut error = 0.0f64;
            for i in 0..2 {
                for j in 0..2 {
                    error = error.max((fixed[(i, j)] - raw[(i, j)]).norm());
                }
            }
            errors.push(error);
        }
        assert!((errors[1] / errors[0] - 0.25).abs() < 0.01, "{:?}", errors);
    }
}
