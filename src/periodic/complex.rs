// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Complex Hermitian generalized eigensolver for the k-point SCF
//! (periodic/THEORY.md §6) — the `c64` sibling of
//! [`crate::scf::generalized_symmetric_eigen`], mirroring its structure
//! exactly: Cholesky `S(k) = L Lᴴ`, whitening `A = L⁻¹ H(k) L⁻ᴴ`,
//! self-adjoint diagonalization, back-transform `C = L⁻ᴴ U`. faer's solvers
//! are generic over `ComplexField`, so the same `llt`/`self_adjoint_eigen`
//! machinery applies (verified in Phase 0).
//!
//! Complex arithmetic lives ONLY inside the k loop; everything entering
//! (real-space blocks) and leaving (BZ-integrated densities, band energies)
//! the k-point layer is real.

use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::{Mat, Par, Side, c64};

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::molecule::dot;

/// Eigenvalues (real, ascending) and complex eigenvectors (columns) of
/// `H C = S C ε`.
pub struct ComplexEigenDecomposition {
    pub values: Vec<f64>,
    pub vectors: Mat<c64>,
}

/// Unit phase with exact cardinal values at roundoff-resolved quarter turns.
/// Cartesian reciprocal/lattice dot products otherwise give sin(pi) noise
/// to matrices that are exactly real at a time-reversal-invariant grid point.
pub(crate) fn unit_phase(angle: f64) -> c64 {
    let quarter = angle / std::f64::consts::FRAC_PI_2;
    let integer = quarter.round();
    if quarter.is_finite()
        && quarter.abs() < 2.0_f64.powi(50)
        && (quarter - integer).abs() <= 8.0 * f64::EPSILON * quarter.abs().max(1.0)
    {
        return match (integer as i64).rem_euclid(4) {
            0 => c64::new(1.0, 0.0),
            1 => c64::new(0.0, 1.0),
            2 => c64::new(-1.0, 0.0),
            _ => c64::new(0.0, -1.0),
        };
    }
    let (s, c) = angle.sin_cos();
    c64::new(c, s)
}

/// Bloch fold `M(k) = Σ_T M(T) e^{ik·T}` of real image blocks (`k` Cartesian,
/// `translations` the matching Cartesian lattice vectors). Hermitian by the
/// block symmetry `M(−T) = M(T)ᵀ` of any properly assembled image set.
pub fn bloch_matrix(blocks: &[Matrix], translations: &[[f64; 3]], k: [f64; 3]) -> Result<Mat<c64>> {
    let phases = translations.iter().map(|&t| unit_phase(dot(k, t)));
    bloch_matrix_with_phases(blocks, phases)
}

pub(crate) fn bloch_matrix_with_phases(
    blocks: &[Matrix],
    phases: impl ExactSizeIterator<Item = c64>,
) -> Result<Mat<c64>> {
    if blocks.len() != phases.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "Bloch fold".to_string(),
            expected: format!("{} translations", blocks.len()),
            actual: format!("{} translations", phases.len()),
        });
    }
    let n = blocks.first().map(Matrix::nrows).unwrap_or(0);
    for (index, block) in blocks.iter().enumerate() {
        if block.nrows() != n || block.ncols() != n {
            return Err(GxtbError::DimensionMismatch {
                context: format!("Bloch fold block {index}"),
                expected: format!("{n}x{n}"),
                actual: format!("{}x{}", block.nrows(), block.ncols()),
            });
        }
    }
    let mut folded = Mat::<c64>::zeros(n, n);
    for (block, phase) in blocks.iter().zip(phases) {
        for row in 0..n {
            for col in 0..n {
                let value = block[(row, col)];
                if value != 0.0 {
                    folded[(row, col)] += phase * c64::new(value, 0.0);
                }
            }
        }
    }
    Ok(folded)
}

/// `H C = S C ε` for complex Hermitian `H`, Hermitian positive-definite `S`.
pub fn generalized_hermitian_eigen(
    hamiltonian: &Mat<c64>,
    overlap: &Mat<c64>,
) -> Result<ComplexEigenDecomposition> {
    let n = hamiltonian.nrows();
    if hamiltonian.ncols() != n || overlap.nrows() != n || overlap.ncols() != n {
        return Err(GxtbError::InvalidInput(
            "generalized Hermitian eigenproblem needs square matrices of one size".to_string(),
        ));
    }

    ComplexMetric::new(overlap)?.solve(hamiltonian)
}

/// Cholesky factor of one Bloch metric at a fixed geometry and k point.
/// Only H changes between SCF iterations. The transformation follows the
/// Hermitian-definite reduction in LAPACK ZHEGST, ITYPE=1.
/// <https://www.netlib.org/lapack/explore-html/df/def/group__hegst_gad1caadf351afb8c74e938809499be00d.html>
pub(crate) struct ComplexMetric(faer::linalg::solvers::Llt<c64>);

impl ComplexMetric {
    pub(crate) fn new(overlap: &Mat<c64>) -> Result<Self> {
        if overlap.nrows() != overlap.ncols() {
            return Err(GxtbError::InvalidInput("the Bloch metric must be square".into()));
        }
        let llt = overlap.llt(Side::Lower).map_err(|err| {
            // Diagnose before dying: report the actual S(k) spectrum edge so a
            // genuine Bloch linear dependence (tiny positive/roundoff-negative
            // eigenvalues) is distinguishable from a broken fold (large negative).
            let spectrum = overlap
                .self_adjoint_eigen(Side::Lower)
                .map(|eigen| {
                    let mut min = f64::INFINITY;
                    let mut max = f64::NEG_INFINITY;
                    for index in 0..overlap.nrows() {
                        let value = eigen.S()[index].re;
                        min = min.min(value);
                        max = max.max(value);
                    }
                    format!("eig(S) ∈ [{min:.3e}, {max:.3e}]")
                })
                .unwrap_or_else(|_| "eig(S) unavailable".to_string());
            GxtbError::InvalidInput(format!(
                "k-point overlap must be positive definite for the c64 LLT factorization: {err:?} \
                 ({spectrum})"
            ))
        })?;
        Ok(Self(llt))
    }

    /// Left multiplication by the inverse metric, without forming it.
    pub(crate) fn solve_metric(&self, rhs: &mut Mat<c64>) {
        let lower = self.0.L();
        solve_lower_triangular_in_place(lower.as_ref(), rhs.as_mut(), Par::Seq);
        solve_upper_triangular_in_place(lower.adjoint(), rhs.as_mut(), Par::Seq);
    }

    /// Frobenius RMS of a density in the orthonormal metric basis.
    pub(crate) fn density_rms(&self, density: &Mat<c64>) -> f64 {
        let lower = self.0.L();
        let orthogonal = (lower.adjoint() * density) * lower;
        orthogonal.norm_l2() / (density.nrows().max(1) as f64)
    }

    pub(crate) fn solve(&self, hamiltonian: &Mat<c64>) -> Result<ComplexEigenDecomposition> {
        let lower = self.0.L();
        let n = lower.nrows();
        if hamiltonian.nrows() != n || hamiltonian.ncols() != n {
            return Err(GxtbError::InvalidInput(
                "generalized Hermitian eigenproblem needs square matrices of one size".into()
            ));
        }
        // A = L⁻¹ H L⁻ᴴ, built as L⁻¹ (L⁻¹ H)ᴴ then re-adjointed (the complex
        // version of the real path's double transpose — CONJUGATE transposes).
        let mut left = hamiltonian.to_owned();
        solve_lower_triangular_in_place(lower.as_ref(), left.as_mut(), Par::Seq);
        let mut work = Mat::from_fn(left.ncols(), left.nrows(), |i, j| left[(j, i)].conj());
        solve_lower_triangular_in_place(lower.as_ref(), work.as_mut(), Par::Seq);
        let mut transformed = Mat::from_fn(work.ncols(), work.nrows(), |i, j| work[(j, i)].conj());
        hermitize(&mut transformed);

        let eigen = transformed.self_adjoint_eigen(Side::Lower).map_err(|err| {
            GxtbError::InvalidInput(format!(
                "k-point self-adjoint diagonalization failed: {err:?}"
            ))
        })?;
        let mut values = vec![0.0; n];
        for index in 0..n {
            // Hermitian eigenvalues are real; faer stores the diagonal in `c64`.
            values[index] = eigen.S()[index].re;
        }
        let mut vectors = eigen.U().to_owned();
        solve_upper_triangular_in_place(lower.adjoint(), vectors.as_mut(), Par::Seq);
        Ok(ComplexEigenDecomposition { values, vectors })
    }
}

fn hermitize(matrix: &mut Mat<c64>) {
    let n = matrix.nrows().min(matrix.ncols());
    for i in 0..n {
        matrix[(i, i)] = c64::new(matrix[(i, i)].re, 0.0);
        for j in (i + 1)..n {
            let average = (matrix[(i, j)] + matrix[(j, i)].conj()) * 0.5;
            matrix[(i, j)] = average;
            matrix[(j, i)] = average.conj();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scf::generalized_symmetric_eigen;

    fn to_complex(matrix: &Matrix) -> Mat<c64> {
        Mat::from_fn(matrix.nrows(), matrix.ncols(), |i, j| {
            c64::new(matrix[(i, j)], 0.0)
        })
    }

    /// Γ-consistency (gate 6): a REAL symmetric problem run through the
    /// complex path must reproduce the production real eigensolver.
    #[test]
    fn complex_path_matches_real_eigensolver_at_gamma() {
        let n = 6;
        let mut h = Matrix::zeros(n, n);
        let mut s = Matrix::zeros(n, n);
        let mut seed = 42_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed as f64 / u64::MAX as f64) - 0.5
        };
        for i in 0..n {
            for j in 0..=i {
                let value = next();
                h[(i, j)] = value;
                h[(j, i)] = value;
                let off = 0.1 * next();
                s[(i, j)] = off;
                s[(j, i)] = off;
            }
            s[(i, i)] = 1.0 + 0.1 * next().abs();
        }

        let real = generalized_symmetric_eigen(&h, &s).expect("real eigen");
        let complex =
            generalized_hermitian_eigen(&to_complex(&h), &to_complex(&s)).expect("complex eigen");
        for (a, b) in real.values.iter().zip(complex.values.iter()) {
            assert!((a - b).abs() < 1.0e-11, "eigenvalue mismatch: {a} vs {b}");
        }
        // Eigenvectors agree up to phase: compare |C_μn|.
        for band in 0..n {
            for row in 0..n {
                let magnitude_real = real.vectors[(row, band)].abs();
                let entry = complex.vectors[(row, band)];
                let magnitude_complex = (entry.re * entry.re + entry.im * entry.im).sqrt();
                assert!(
                    (magnitude_real - magnitude_complex).abs() < 1.0e-9,
                    "eigenvector magnitude mismatch at ({row},{band})"
                );
            }
        }
    }

    /// A genuinely complex 2×2 Hermitian pencil with analytic eigenvalues:
    /// H = [[a, z],[z*, a]], S = I → ε = a ∓ |z|.
    #[test]
    fn complex_two_level_analytic() {
        let a = -0.4;
        let z = c64::new(0.12, -0.07);
        let mut h = Mat::<c64>::zeros(2, 2);
        h[(0, 0)] = c64::new(a, 0.0);
        h[(1, 1)] = c64::new(a, 0.0);
        h[(0, 1)] = z;
        h[(1, 0)] = z.conj();
        let mut s = Mat::<c64>::zeros(2, 2);
        s[(0, 0)] = c64::new(1.0, 0.0);
        s[(1, 1)] = c64::new(1.0, 0.0);

        let eigen = generalized_hermitian_eigen(&h, &s).expect("eigen");
        let magnitude = (z.re * z.re + z.im * z.im).sqrt();
        assert!((eigen.values[0] - (a - magnitude)).abs() < 1.0e-12);
        assert!((eigen.values[1] - (a + magnitude)).abs() < 1.0e-12);
        // Generalized residual ‖H C − S C ε‖.
        for band in 0..2 {
            for row in 0..2 {
                let mut residual = c64::new(0.0, 0.0);
                for col in 0..2 {
                    residual += h[(row, col)] * eigen.vectors[(col, band)];
                    residual -= s[(row, col)] * eigen.vectors[(col, band)] * eigen.values[band];
                }
                assert!(
                    (residual.re * residual.re + residual.im * residual.im).sqrt() < 1.0e-12,
                    "eigen residual at ({row},{band})"
                );
            }
        }
    }
}
