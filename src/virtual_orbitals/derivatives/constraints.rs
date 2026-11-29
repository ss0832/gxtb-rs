// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Moving occupied and whole-parent-determinant constraints for attachment
//! eigenstates. The determinant overlap follows Burton,
//! <https://doi.org/10.1063/5.0045442>. At a stationary root the multiplier
//! term adds the motion of the constraint to the Pulay derivative.

use super::metric::MatrixMotion;
use crate::Result;
use crate::matrix::Matrix;
use crate::virtual_orbitals::{canonical_space, invalid, parent::determinant, symmetric_eigen};

pub(super) fn product_response(
    left: &Matrix,
    dleft: &Matrix,
    right: &Matrix,
    dright: &Matrix,
) -> Result<(Matrix, Matrix)> {
    let value = left.mul(right)?;
    let mut derivative = dleft.mul(right)?;
    derivative.add_assign(&left.mul(dright)?)?;
    Ok((value, derivative))
}

fn determinant_response(value: &Matrix, derivative: &Matrix) -> (f64, f64) {
    let mut columns = value.clone();
    let mut change = 0.0;
    for j in 0..value.ncols() {
        for i in 0..value.nrows() {
            columns[(i, j)] = derivative[(i, j)];
        }
        change += determinant(&columns);
        for i in 0..value.nrows() {
            columns[(i, j)] = value[(i, j)];
        }
    }
    (determinant(value), change)
}

/// Covector of the actual parent determinant overlap with final states in
/// `ionic occupied ∧ c`. Its components are linear in the attached AO `c`.
pub(super) fn parent_covector(
    parent: &[Matrix; 2],
    dparent: &[Matrix; 2],
    ion: &[Matrix; 2],
    dion: &[Matrix; 2],
    cross: &Matrix,
    dcross: &Matrix,
    spin: usize,
) -> Result<(Matrix, Matrix)> {
    let overlap = |s: usize| -> Result<_> {
        let (dual, ddual) = product_response(
            &parent[s].transpose(),
            &dparent[s].transpose(),
            cross,
            dcross,
        )?;
        let (matrix, derivative) = product_response(&dual, &ddual, &ion[s], &dion[s])?;
        Ok((dual, ddual, matrix, derivative))
    };
    let (_, _, spectator, dspectator) = overlap(1 - spin)?;
    let (det, ddet) = determinant_response(&spectator, &dspectator);
    let (dual, ddual, rectangular, delta) = overlap(spin)?;
    let n = rectangular.nrows();
    if n != rectangular.ncols() + 1 {
        return Err(invalid(
            "parent determinant does not supply one active-electron constraint",
        ));
    }
    let mut cofactor = Matrix::zeros(n, 1);
    let mut dcofactor = Matrix::zeros(n, 1);
    let mut minor = Matrix::zeros(n - 1, n - 1);
    let mut dminor = minor.clone();
    for row in 0..n {
        for i in 0..n - 1 {
            let source = i + usize::from(i >= row);
            for j in 0..n - 1 {
                minor[(i, j)] = rectangular[(source, j)];
                dminor[(i, j)] = delta[(source, j)];
            }
        }
        let phase = if (row + n - 1).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        let (minor_det, minor_derivative) = determinant_response(&minor, &dminor);
        cofactor[(row, 0)] = phase * det * minor_det;
        dcofactor[(row, 0)] = phase * (det * minor_derivative + ddet * minor_det);
    }
    product_response(&dual.transpose(), &ddual.transpose(), &cofactor, &dcofactor)
}

pub(super) fn append_column(columns: &Matrix, last: &Matrix) -> Matrix {
    let n = columns.ncols();
    let mut combined = Matrix::zeros(columns.nrows(), n + 1);
    for i in 0..columns.nrows() {
        for j in 0..n {
            combined[(i, j)] = columns[(i, j)];
        }
        combined[(i, n)] = last[(i, 0)];
    }
    combined
}

/// For `Fc−εSc = Gλ`, differentiate the stationary energy with the norm
/// and orthogonality constraints left in the Lagrangian.
pub(super) fn eigenvalue_derivative(
    c: &Matrix,
    energy: f64,
    fock: &Matrix,
    fock_expectation: f64,
    metric: &Matrix,
    dmetric: &Matrix,
    constraints: &Matrix,
    dconstraints: &Matrix,
) -> Result<f64> {
    let mut result = fock_expectation - energy * c.transpose_mul(&dmetric.mul(c)?)?[(0, 0)];
    if constraints.ncols() == 0 {
        return Ok(result);
    }
    let mut normalized = constraints.clone();
    let mut dnormalized = dconstraints.clone();
    // A constant rescaling of each constraint leaves the variational
    // equation invariant. This keeps small spectator overlaps well scaled.
    for j in 0..constraints.ncols() {
        let norm = (0..constraints.nrows())
            .map(|i| constraints[(i, j)].powi(2))
            .sum::<f64>()
            .sqrt();
        if !(norm > f64::MIN_POSITIVE) || !norm.is_finite() {
            return Err(invalid(
                "the attachment orthogonality constraints lose rank",
            ));
        }
        for i in 0..constraints.nrows() {
            normalized[(i, j)] /= norm;
            dnormalized[(i, j)] /= norm;
        }
    }
    let mut residual = fock.mul(c)?;
    residual.add_scaled_assign(&metric.mul(c)?, -energy)?;
    let rank = constraints.ncols();
    let gram = normalized.transpose_mul(&normalized)?;
    let inverse = canonical_space(&gram, 1e-12, rank)?;
    if inverse.ncols() != rank {
        return Err(invalid(
            "the attachment orthogonality constraints lose rank",
        ));
    }
    let lambda = inverse.mul(&inverse.transpose_mul(&normalized.transpose_mul(&residual)?)?)?;
    residual.add_scaled_assign(&normalized.mul(&lambda)?, -1.0)?;
    if residual.max_abs() > 1e-8 * fock.max_abs().max(1.0) {
        return Err(invalid(
            "attachment root is not stationary in the retained differentiable subspace",
        ));
    }
    result -= 2.0 * c.transpose_mul(&dnormalized.mul(&lambda)?)?[(0, 0)];
    Ok(result)
}

fn determinant_motion(m: &MatrixMotion) -> [f64; 4] {
    let (value, x) = determinant_response(&m.value, &m.x);
    let (_, y) = determinant_response(&m.value, &m.y);
    let (_, mut xy) = determinant_response(&m.value, &m.xy);
    let mut columns = m.value.clone();
    let n = columns.ncols();
    for a in 0..n {
        for i in 0..n {
            columns[(i, a)] = m.x[(i, a)];
        }
        for b in (0..n).filter(|&b| b != a) {
            for i in 0..n {
                columns[(i, b)] = m.y[(i, b)];
            }
            xy += determinant(&columns);
            for i in 0..n {
                columns[(i, b)] = m.value[(i, b)];
            }
        }
        for i in 0..n {
            columns[(i, a)] = m.value[(i, a)];
        }
    }
    [value, x, y, xy]
}

pub(super) fn mixed_parent_covector(
    parent: &[MatrixMotion; 2],
    ion: &[MatrixMotion; 2],
    cross: &MatrixMotion,
    active: usize,
) -> Result<MatrixMotion> {
    let spectator = 1 - active;
    let spectator = parent[spectator]
        .transpose()
        .mul(cross)?
        .mul(&ion[spectator])?;
    let s = determinant_motion(&spectator);
    let dual = parent[active].transpose().mul(cross)?;
    let rectangular = dual.mul(&ion[active])?;
    let n = rectangular.value.nrows();
    if n != rectangular.value.ncols() + 1 {
        return Err(invalid(
            "the parent determinant needs one more active spin orbital than the ion",
        ));
    }
    let mut cofactor = MatrixMotion::constant(Matrix::zeros(n, 1));
    for row in 0..n {
        let minor = |in_: &Matrix| {
            let mut out = Matrix::zeros(n - 1, n - 1);
            for i in 0..n - 1 {
                let source = i + usize::from(i >= row);
                for j in 0..n - 1 {
                    out[(i, j)] = in_[(source, j)];
                }
            }
            out
        };
        let minor = determinant_motion(&MatrixMotion {
            value: minor(&rectangular.value),
            x: minor(&rectangular.x),
            y: minor(&rectangular.y),
            xy: minor(&rectangular.xy),
        });
        let phase = if (row + n - 1).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        cofactor.value[(row, 0)] = phase * s[0] * minor[0];
        cofactor.x[(row, 0)] = phase * (s[1] * minor[0] + s[0] * minor[1]);
        cofactor.y[(row, 0)] = phase * (s[2] * minor[0] + s[0] * minor[2]);
        cofactor.xy[(row, 0)] =
            phase * (s[3] * minor[0] + s[1] * minor[2] + s[2] * minor[1] + s[0] * minor[3]);
    }
    dual.transpose().mul(&cofactor)
}

pub(super) fn append_motion_column(g: &MatrixMotion, column: &MatrixMotion) -> MatrixMotion {
    MatrixMotion {
        value: append_column(&g.value, &column.value),
        x: append_column(&g.x, &column.x),
        y: append_column(&g.y, &column.y),
        xy: append_column(&g.xy, &column.xy),
    }
}

/// Differentiate the constrained stationary root in direction y, then use
/// that response in the x gradient. The bordered system contains the norm
/// and every orthogonality constraint and is nonsingular for an isolated root.
pub(super) fn eigenvalue_mixed_derivative(
    c: &Matrix,
    energy: f64,
    fock: &Matrix,
    fock_first: [&Matrix; 2],
    fock_mixed_expectation: f64,
    metric: &MatrixMotion,
    g: &MatrixMotion,
) -> Result<f64> {
    let mut g = g.clone();
    let n = c.nrows();
    let nc = g.value.ncols();
    for j in 0..nc {
        let scale = (0..n).map(|i| g.value[(i, j)].powi(2)).sum::<f64>().sqrt();
        if !(scale > f64::MIN_POSITIVE) {
            return Err(invalid("the attachment constraint has a vanishing norm"));
        }
        for field in [&mut g.value, &mut g.x, &mut g.y, &mut g.xy] {
            for i in 0..n {
                field[(i, j)] /= scale;
            }
        }
    }
    let mut h = fock.clone();
    h.add_scaled_assign(&metric.value, -energy)?;
    let residual = h.mul(c)?;
    let lambda = if nc == 0 {
        Matrix::zeros(0, 1)
    } else {
        let inverse = canonical_space(&g.value.transpose_mul(&g.value)?, 1e-12, nc)?;
        if inverse.ncols() != nc {
            return Err(invalid("the attachment constraints lose rank"));
        }
        inverse.mul(&inverse.transpose_mul(&g.value.transpose_mul(&residual)?)?)?
    };
    let sc = metric.value.mul(c)?;
    let mut border = Matrix::zeros(n + nc + 1, n + nc + 1);
    for i in 0..n {
        for j in 0..n {
            border[(i, j)] = h[(i, j)];
        }
        for j in 0..nc {
            border[(i, n + j)] = -g.value[(i, j)];
            border[(n + j, i)] = -g.value[(i, j)];
        }
        border[(i, n + nc)] = -sc[(i, 0)];
        border[(n + nc, i)] = -sc[(i, 0)];
    }
    let mut top = fock_first[1].scaled(-1.0);
    top.add_scaled_assign(&metric.y.mul(c)?, energy)?;
    top.add_assign(&g.y.mul(&lambda)?)?;
    let middle = g.y.transpose_mul(c)?;
    let mut rhs = Matrix::zeros(n + nc + 1, 1);
    for i in 0..n {
        rhs[(i, 0)] = top[(i, 0)];
    }
    for j in 0..nc {
        rhs[(n + j, 0)] = middle[(j, 0)];
    }
    rhs[(n + nc, 0)] = 0.5 * c.transpose_mul(&metric.y.mul(c)?)?[(0, 0)];
    let eigen = symmetric_eigen(&border)?;
    let mut rotated = eigen.vectors.transpose_mul(&rhs)?;
    let scale = border.max_abs().max(1.0);
    for (i, &root) in eigen.values.iter().enumerate() {
        if root.abs() <= 1e-12 * scale {
            return Err(invalid("the bordered attachment response is singular"));
        }
        rotated[(i, 0)] /= root;
    }
    let response = eigen.vectors.mul(&rotated)?;
    let mut dc = Matrix::zeros(n, 1);
    let mut dlambda = Matrix::zeros(nc, 1);
    for i in 0..n {
        dc[(i, 0)] = response[(i, 0)];
    }
    for j in 0..nc {
        dlambda[(j, 0)] = response[(n + j, 0)];
    }
    let de = response[(n + nc, 0)];
    let mut direct = metric.xy.scaled(-energy);
    direct.add_scaled_assign(&metric.x, -de)?;
    let mut first_x = fock_first[0].clone();
    first_x.add_scaled_assign(&metric.x.mul(c)?, -energy)?;
    let val = |a: &Matrix, f: &Matrix, b: &Matrix| -> Result<f64> {
        Ok(a.transpose_mul(&f.mul(b)?)?[(0, 0)])
    };
    Ok(
        fock_mixed_expectation + val(c, &direct, c)? + 2.0 * dc.trace_product(&first_x)?
            - 2.0 * (val(&dc, &g.x, &lambda)? + val(c, &g.xy, &lambda)? + val(c, &g.x, &dlambda)?),
    )
}
