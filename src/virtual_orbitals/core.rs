// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Variational frozen 1s^2 core for valence-only first-row atoms.
//! The self-consistent orbital equation follows C. C. J. Roothaan, Rev. Mod.
//! Phys. 23, 69 (1951), <https://doi.org/10.1103/RevModPhys.23.69>. Freezing
//! these isolated atomic cores when restoring the valence-only g-xTB density
//! is the present model assumption.

use super::{canonical_space, congruence, invalid};
use crate::Result;
use crate::formula::CoulombShell;
use crate::matrix::Matrix;
use crate::scf::generalized_symmetric_eigen;
use std::f64::consts::PI;

/// Solve the two-electron atomic Hartree--Fock equation. A single closed
/// spatial orbital sees h + J[|u|^2]; (2J-K)u equals Ju exactly. Normalized
/// s-Gaussians have (ij|kl) = Sij Skl 2 sqrt(p q / ((p+q) pi)).
pub(super) fn atomic_core(z: u8, first: i32, last: i32) -> Result<(CoulombShell, f64)> {
    let charge = f64::from(z);
    let exponents: Vec<_> = (first..=last)
        .map(|k| charge.powi(2) * 2.5_f64.powi(k))
        .collect();
    let n = exponents.len();
    let mut s = Matrix::zeros(n, n);
    let mut h = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let (a, b) = (exponents[i], exponents[j]);
            let p = a + b;
            s[(i, j)] = (2.0 * (a * b).sqrt() / p).powf(1.5);
            h[(i, j)] = s[(i, j)] * (3.0 * a * b / p - 2.0 * charge * (p / PI).sqrt());
        }
    }
    let mut orbital = generalized_symmetric_eigen(&h, &s)?.vectors;
    let mut density = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            density[(i, j)] = orbital[(i, 0)] * orbital[(j, 0)];
        }
    }
    for _ in 0..128 {
        let mut f = h.clone();
        for i in 0..n {
            for j in 0..=i {
                let p = exponents[i] + exponents[j];
                let mut v = 0.0;
                for k in 0..n {
                    for l in 0..n {
                        let q = exponents[k] + exponents[l];
                        v += density[(k, l)] * s[(k, l)] * (p * q / ((p + q) * PI)).sqrt();
                    }
                }
                f[(i, j)] += 2.0 * s[(i, j)] * v;
                f[(j, i)] = f[(i, j)];
            }
        }
        let solution = generalized_symmetric_eigen(&f, &s)?;
        orbital = solution.vectors;
        let mut diff: f64 = 0.0;
        let mut energy = solution.values[0];
        for i in 0..n {
            for j in 0..n {
                let next = orbital[(i, 0)] * orbital[(j, 0)];
                energy += next * h[(i, j)];
                diff = diff.max((next - density[(i, j)]).abs());
                density[(i, j)] = 0.5 * (next + density[(i, j)]);
            }
        }
        if diff < 1e-11 {
            return Ok((
                CoulombShell {
                    center: [0.; 3],
                    angular_momentum: 0,
                    ao_offset: 0,
                    exponents,
                    coefficients: (0..n).map(|i| orbital[(i, 0)]).collect(),
                },
                energy,
            ));
        }
    }
    Err(invalid(
        "the atomic helium-like 1s^2 reference did not converge",
    ))
}

/// Pauli-orthogonalize occupied valence functions against the frozen
/// molecular core in the physical AO metric. Preserve their span modulo the
/// excluded core. Return all occupied functions in one spin channel.
pub(super) fn complete_occupied(
    valence: &Matrix,
    metric: &Matrix,
    core: &Matrix,
) -> Result<Matrix> {
    let mut val = Matrix::zeros(metric.nrows(), valence.ncols());
    for i in 0..valence.nrows() {
        for j in 0..valence.ncols() {
            val[(i, j)] = valence[(i, j)];
        }
    }
    if core.ncols() == 0 {
        return Ok(val);
    }
    if val.ncols() > 0 {
        val.add_scaled_assign(&core.mul(&core.transpose().mul(&metric.mul(&val)?)?)?, -1.0)?;
        let c = canonical_space(&congruence(metric, &val)?, 1e-12, val.ncols())?;
        if c.ncols() != val.ncols() {
            return Err(invalid(
                "valence and frozen-core occupied functions are linearly dependent",
            ));
        }
        val = val.mul(&c)?;
    }
    let mut occupied = Matrix::zeros(metric.nrows(), core.ncols() + val.ncols());
    for i in 0..metric.nrows() {
        for j in 0..core.ncols() {
            occupied[(i, j)] = core[(i, j)];
        }
        for j in 0..val.ncols() {
            occupied[(i, core.ncols() + j)] = val[(i, j)];
        }
    }
    Ok(occupied)
}
