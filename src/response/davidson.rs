// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Block Davidson eigensolver for the lowest eigenpairs of a SYMMETRIC
//! matrix-free operator (Davidson, J. Comput. Phys. 17, 87 (1975)).
//!
//! Purpose-built for the TDA/Casida sigma vectors: plain (unweighted) inner
//! product, modified Gram–Schmidt subspace orthonormalization, dense Rayleigh–
//! Ritz via the existing faer-backed eigensolver, per-root residual
//! convergence, diagonal-shift preconditioning, and subspace collapse so
//! memory stays bounded. Degeneracy-safe when the block is at least as large
//! as the degenerate cluster (callers pad `block ≥ n_states + buffer`).

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::scf::generalized_symmetric_eigen;

#[derive(Clone, Debug)]
pub(crate) struct DavidsonOptions {
    /// Number of lowest eigenpairs to converge.
    pub n_states: usize,
    /// Residual 2-norm threshold per root.
    pub tolerance: f64,
    /// Maximum Davidson iterations (macro-iterations).
    pub max_iterations: usize,
    /// Subspace size that triggers a collapse/restart.
    pub max_subspace: usize,
    /// Ritz block tracked per iteration (`≥ n_states`; degeneracy buffer).
    pub block_size: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct DavidsonResult {
    /// Lowest eigenvalues, ascending.
    pub eigenvalues: Vec<f64>,
    /// Matching orthonormal eigenvectors (each `dim`-long).
    pub eigenvectors: Vec<Vec<f64>>,
    pub iterations: usize,
    pub max_residual: f64,
    pub converged: bool,
    /// Total operator applications (the cost metric).
    pub matvec_count: usize,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0;
    for i in 0..a.len().min(b.len()) {
        acc += a[i] * b[i];
    }
    acc
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Modified Gram–Schmidt of `candidate` against `basis` (two passes), in
/// place. The candidate is normalized FIRST so the linear-dependence drop
/// threshold is scale-free (preconditioned residuals can be arbitrarily
/// small in absolute norm without being linearly dependent). Returns `false`
/// (candidate discarded) when the projected remainder is numerically nil.
fn orthonormalize_against(candidate: &mut [f64], basis: &[Vec<f64>]) -> bool {
    let initial = norm(candidate);
    if initial < 1.0e-300 {
        return false;
    }
    let inv = 1.0 / initial;
    for c in candidate.iter_mut() {
        *c *= inv;
    }
    for _ in 0..2 {
        for vector in basis {
            let overlap = dot(candidate, vector);
            for (c, v) in candidate.iter_mut().zip(vector.iter()) {
                *c -= overlap * v;
            }
        }
    }
    let remaining = norm(candidate);
    if remaining < 1.0e-7 {
        return false;
    }
    let inv = 1.0 / remaining;
    for c in candidate.iter_mut() {
        *c *= inv;
    }
    true
}

// A residual can vanish on a proper invariant subspace while the
// complementary space contains a lower eigenpair. Complete the operator in
// an orthonormal coordinate basis when Davidson locks before testing it.
fn complete_lowest<F>(
    dim: usize,
    matvec: &mut F,
    basis: &[Vec<f64>],
    sigmas: &[Vec<f64>],
    options: &DavidsonOptions,
    iterations: usize,
    mut matvec_count: usize,
) -> Result<DavidsonResult>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    let mut saved = vec![None; dim];
    for (vector, image) in basis.iter().zip(sigmas) {
        if let Some(index) = vector.iter().position(|&entry| entry.abs() == 1.0)
            && vector
                .iter()
                .enumerate()
                .all(|(i, &entry)| i == index || entry == 0.0)
        {
            saved[index] = Some((vector[index], image.as_slice()));
        }
    }
    let mut operator = Matrix::zeros(dim, dim);
    let mut unit = vec![0.0; dim];
    for (column, saved_column) in saved.into_iter().enumerate() {
        if let Some((sign, image)) = saved_column {
            for (row, &value) in image.iter().enumerate() {
                operator[(row, column)] = sign * value;
            }
        } else {
            unit[column] = 1.0;
            let image = matvec(&unit)?;
            unit[column] = 0.0;
            matvec_count += 1;
            if image.len() != dim {
                return Err(GxtbError::InvalidInput(
                    "Davidson operator returned the wrong dimension".to_string(),
                ));
            }
            for (row, value) in image.into_iter().enumerate() {
                operator[(row, column)] = value;
            }
        }
    }
    // Symmetry is the operator's contract. Keep the independently assembled
    // columns for checking the returned eigenpairs against that operator.
    let mut hermitian = operator.clone();
    hermitian.symmetrize();
    let eigen = generalized_symmetric_eigen(&hermitian, &Matrix::identity(dim))?;
    let mut vectors = Vec::with_capacity(options.n_states);
    let mut residual = 0.0_f64;
    for (column, &energy) in eigen.values[..options.n_states].iter().enumerate() {
        let vector: Vec<_> = (0..dim).map(|row| eigen.vectors[(row, column)]).collect();
        let image = operator.mul_vec(&vector)?;
        let norm = image
            .iter()
            .zip(&vector)
            .map(|(av, v)| (av - energy * v).powi(2))
            .sum::<f64>()
            .sqrt();
        if !norm.is_finite() {
            return Err(GxtbError::InvalidInput(
                "Davidson complete-space eigenpair has a nonfinite residual".to_string(),
            ));
        }
        residual = residual.max(norm);
        vectors.push(vector);
    }
    Ok(DavidsonResult {
        eigenvalues: eigen.values[..options.n_states].to_vec(),
        eigenvectors: vectors,
        iterations,
        max_residual: residual,
        converged: residual < options.tolerance,
        matvec_count,
    })
}

/// Lowest `n_states` eigenpairs of the symmetric operator `matvec`.
///
/// `preconditioner(residual, ritz_value)` returns the expansion direction
/// (typically `r_k / (diag_k − θ)` with a clamped denominator).
pub(crate) fn davidson_lowest<F, P>(
    dim: usize,
    matvec: &mut F,
    preconditioner: &mut P,
    guess: Vec<Vec<f64>>,
    options: &DavidsonOptions,
) -> Result<DavidsonResult>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
    P: FnMut(&[f64], f64) -> Vec<f64>,
{
    if options.n_states == 0 || dim == 0 {
        return Ok(DavidsonResult {
            eigenvalues: Vec::new(),
            eigenvectors: Vec::new(),
            iterations: 0,
            max_residual: 0.0,
            converged: true,
            matvec_count: 0,
        });
    }
    if options.n_states > dim {
        return Err(GxtbError::InvalidInput(format!(
            "Davidson: {} states requested from a dimension-{dim} space",
            options.n_states
        )));
    }
    let block = options.block_size.clamp(options.n_states, dim);
    let max_subspace = options.max_subspace.max(2 * block).min(dim);

    // Orthonormal starting basis.
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for mut candidate in guess {
        if candidate.len() != dim {
            return Err(GxtbError::InvalidInput(
                "Davidson guess vector has the wrong dimension".to_string(),
            ));
        }
        if orthonormalize_against(&mut candidate, &basis) {
            basis.push(candidate);
        }
        if basis.len() >= block {
            break;
        }
    }
    if basis.is_empty() {
        return Err(GxtbError::InvalidInput(
            "Davidson: no linearly independent guess vectors".to_string(),
        ));
    }
    // The number of initial vectors and their numerical rank need not agree.
    // Add independent directions before asking the Ritz solve for its roots.
    for column in 0..dim {
        if basis.len() == block {
            break;
        }
        let mut unit = vec![0.0; dim];
        unit[column] = 1.0;
        if orthonormalize_against(&mut unit, &basis) {
            basis.push(unit);
        }
    }
    if basis.len() < options.n_states {
        return Err(GxtbError::InvalidInput(format!(
            "Davidson: an initial subspace of rank {} cannot provide {} requested roots",
            basis.len(),
            options.n_states,
        )));
    }
    let mut sigmas: Vec<Vec<f64>> = Vec::new();
    let mut matvec_count = 0usize;

    let mut best: Option<(Vec<f64>, Vec<Vec<f64>>, f64)> = None;
    for iteration in 1..=options.max_iterations {
        // Sigma vectors for any new basis vectors.
        while sigmas.len() < basis.len() {
            let sigma = matvec(&basis[sigmas.len()])?;
            if sigma.len() != dim {
                return Err(GxtbError::InvalidInput(
                    "Davidson operator returned the wrong dimension".to_string(),
                ));
            }
            sigmas.push(sigma);
            matvec_count += 1;
        }
        // Rayleigh–Ritz in the current subspace.
        let m = basis.len();
        let mut subspace = Matrix::zeros(m, m);
        for r in 0..m {
            for c in 0..m {
                subspace[(r, c)] = dot(&basis[r], &sigmas[c]);
            }
        }
        subspace.symmetrize();
        let identity = Matrix::identity(m);
        let eigen = generalized_symmetric_eigen(&subspace, &identity)?;
        let n_ritz = block.min(m);

        // Ritz vectors, residuals, convergence.
        let mut ritz_values = Vec::with_capacity(n_ritz);
        let mut ritz_vectors = Vec::with_capacity(n_ritz);
        let mut residuals = Vec::with_capacity(n_ritz);
        let mut max_residual_tracked = 0.0_f64;
        for k in 0..n_ritz {
            let theta = eigen.values[k];
            let mut x = vec![0.0; dim];
            let mut r = vec![0.0; dim];
            for j in 0..m {
                let w = eigen.vectors[(j, k)];
                for idx in 0..dim {
                    x[idx] += w * basis[j][idx];
                    r[idx] += w * sigmas[j][idx];
                }
            }
            for idx in 0..dim {
                r[idx] -= theta * x[idx];
            }
            if k < options.n_states {
                max_residual_tracked = max_residual_tracked.max(norm(&r));
            }
            ritz_values.push(theta);
            ritz_vectors.push(x);
            residuals.push(r);
        }
        best = Some((
            ritz_values[..options.n_states.min(n_ritz)].to_vec(),
            ritz_vectors[..options.n_states.min(n_ritz)].to_vec(),
            max_residual_tracked,
        ));
        if max_residual_tracked < options.tolerance && n_ritz >= options.n_states {
            let spectral_scale = sigmas.iter().map(|column| norm(column)).fold(1.0, f64::max);
            let roundoff = 64.0 * f64::EPSILON * spectral_scale;
            if m < dim && (iteration == 1 || max_residual_tracked <= roundoff) {
                return complete_lowest(
                    dim,
                    matvec,
                    &basis,
                    &sigmas,
                    options,
                    iteration,
                    matvec_count,
                );
            }
            let (values, vectors, residual) = best.expect("ritz block present");
            return Ok(DavidsonResult {
                eigenvalues: values,
                eigenvectors: vectors,
                iterations: iteration,
                max_residual: residual,
                converged: true,
                matvec_count,
            });
        }

        // Collapse: restart from the Ritz block when the subspace is full.
        if m + options.n_states > max_subspace {
            let mut new_basis: Vec<Vec<f64>> = Vec::new();
            for x in &ritz_vectors {
                let mut candidate = x.clone();
                if orthonormalize_against(&mut candidate, &new_basis) {
                    new_basis.push(candidate);
                }
            }
            basis = new_basis;
            sigmas.clear();
            // Sigma vectors are recomputed at the top of the next iteration.
        }

        // Expand with preconditioned residuals of the unconverged roots.
        let mut added = 0;
        for k in 0..ritz_values.len().min(options.n_states) {
            if norm(&residuals[k]) < options.tolerance {
                continue;
            }
            let mut direction = preconditioner(&residuals[k], ritz_values[k]);
            if direction.len() != dim {
                return Err(GxtbError::InvalidInput(
                    "Davidson preconditioner returned the wrong dimension".to_string(),
                ));
            }
            if orthonormalize_against(&mut direction, &basis) {
                basis.push(direction);
                added += 1;
            }
        }
        if added == 0 {
            // Preconditioned directions were linearly dependent on the
            // subspace — fall back to the raw residuals before giving up.
            for k in 0..ritz_values.len().min(options.n_states) {
                if norm(&residuals[k]) < options.tolerance {
                    continue;
                }
                let mut direction = residuals[k].clone();
                if orthonormalize_against(&mut direction, &basis) {
                    basis.push(direction);
                    added += 1;
                }
            }
        }
        if added == 0 && sigmas.len() == basis.len() {
            // No expandable direction left (fully spanned space): finish with
            // whatever accuracy the subspace supports.
            break;
        }
    }

    let (values, vectors, residual) = best
        .ok_or_else(|| GxtbError::InvalidInput("Davidson performed no iterations".to_string()))?;
    let converged = values.len() == options.n_states && residual < options.tolerance;
    Ok(DavidsonResult {
        eigenvalues: values,
        eigenvectors: vectors,
        iterations: options.max_iterations,
        max_residual: residual,
        converged,
        matvec_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dependent_guesses_cannot_certify_an_incomplete_spectrum() {
        let diagonal = [0.15, 0.45, 0.25, 0.05];
        let mut apply = |vector: &[f64]| -> Result<Vec<f64>> {
            Ok(diagonal.iter().zip(vector).map(|(a, v)| a * v).collect())
        };
        let guess = vec![vec![1.0, 0.0, 0.0, 0.0]; 3];
        let options = DavidsonOptions {
            n_states: 3,
            block_size: 3,
            max_subspace: 3,
            max_iterations: 1,
            tolerance: 1.0e-12,
        };
        let result =
            davidson_lowest(4, &mut apply, &mut |r, _| r.to_vec(), guess, &options).unwrap();
        assert!(result.converged);
        assert_eq!(result.eigenvalues, [0.05, 0.15, 0.25]);
        assert_eq!(result.eigenvectors.len(), 3);
        assert_eq!(result.max_residual, 0.0);
    }

    #[test]
    fn zero_ritz_residual_in_a_proper_subspace_can_hide_the_lowest_root() {
        let diagonal = [0.15, 0.25, 0.35, 0.45, 0.05];
        let dim = diagonal.len();
        let guess = (0..dim - 1)
            .map(|i| {
                let mut unit = vec![0.0; dim];
                unit[i] = 1.0;
                unit
            })
            .collect();
        let mut apply = |vector: &[f64]| -> Result<Vec<f64>> {
            Ok(diagonal.iter().zip(vector).map(|(a, v)| a * v).collect())
        };
        let options = DavidsonOptions {
            n_states: 1,
            block_size: 4,
            max_subspace: 4,
            max_iterations: 1,
            tolerance: 1.0e-12,
        };
        let result = davidson_lowest(dim, &mut apply, &mut |r, _| r.to_vec(), guess, &options)
            .expect("complete response space");
        assert!(result.converged);
        assert_eq!(result.eigenvalues, [0.05]);
        assert_eq!(result.max_residual, 0.0);
        assert_eq!(result.eigenvectors[0][4].abs(), 1.0);
        assert_eq!(result.matvec_count, dim);
    }

    #[test]
    fn an_invariant_block_can_lock_after_genuine_residual_expansion() {
        let mut apply = |v: &[f64]| -> Result<Vec<f64>> {
            Ok(vec![
                0.2 * v[0] + 0.04 * v[1],
                0.04 * v[0] + 0.3 * v[1],
                0.05 * v[2],
            ])
        };
        let options = DavidsonOptions {
            n_states: 1,
            block_size: 1,
            max_subspace: 2,
            max_iterations: 2,
            tolerance: 1.0e-12,
        };
        let result = davidson_lowest(
            3,
            &mut apply,
            &mut |r, _| r.to_vec(),
            vec![vec![1.0, 0.0, 0.0]],
            &options,
        )
        .unwrap();
        assert!(result.converged);
        assert!((result.eigenvalues[0] - 0.05).abs() < 1.0e-14);
        assert_eq!(result.matvec_count, 3);
        assert_eq!(result.iterations, 2);
    }

    /// A synthetic symmetric matrix with clustered lowest eigenvalues (a
    /// deliberate near-degeneracy) — Davidson vs dense diagonalization.
    #[test]
    fn davidson_matches_dense_on_synthetic_operator() {
        let dim = 60;
        let mut a = Matrix::zeros(dim, dim);
        for i in 0..dim {
            a[(i, i)] = 0.5 + 0.05 * i as f64;
        }
        // Near-degenerate lowest pair + off-diagonal coupling.
        a[(1, 1)] = 0.5001;
        let mut seed = 42u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed as f64 / u64::MAX as f64) - 0.5
        };
        for i in 0..dim {
            for j in (i + 1)..dim {
                let v = 0.01 * next();
                a[(i, j)] = v;
                a[(j, i)] = v;
            }
        }
        let identity = Matrix::identity(dim);
        let dense = generalized_symmetric_eigen(&a, &identity).expect("dense eigen");

        let mut matvec = |x: &[f64]| -> Result<Vec<f64>> {
            let mut y = vec![0.0; dim];
            for r in 0..dim {
                let mut acc = 0.0;
                for c in 0..dim {
                    acc += a[(r, c)] * x[c];
                }
                y[r] = acc;
            }
            Ok(y)
        };
        let diag: Vec<f64> = (0..dim).map(|i| a[(i, i)]).collect();
        let mut preconditioner = |r: &[f64], theta: f64| -> Vec<f64> {
            r.iter()
                .enumerate()
                .map(|(i, &v)| {
                    let denom = diag[i] - theta;
                    v / if denom.abs() < 0.05 {
                        0.05_f64.copysign(denom)
                    } else {
                        denom
                    }
                })
                .collect()
        };
        // Unit-vector guesses on the smallest diagonal entries.
        let mut order: Vec<usize> = (0..dim).collect();
        order.sort_by(|&i, &j| diag[i].partial_cmp(&diag[j]).expect("finite"));
        let guess: Vec<Vec<f64>> = order[..6]
            .iter()
            .map(|&i| {
                let mut v = vec![0.0; dim];
                v[i] = 1.0;
                v
            })
            .collect();
        let options = DavidsonOptions {
            n_states: 4,
            tolerance: 1.0e-9,
            max_iterations: 200,
            max_subspace: 30,
            block_size: 6,
        };
        let result =
            davidson_lowest(dim, &mut matvec, &mut preconditioner, guess, &options).expect("run");
        assert!(result.converged, "residual {}", result.max_residual);
        for k in 0..options.n_states {
            let delta = (result.eigenvalues[k] - dense.values[k]).abs();
            assert!(
                delta < 1.0e-8,
                "root {k}: davidson {} vs dense {}",
                result.eigenvalues[k],
                dense.values[k]
            );
        }
    }
}
