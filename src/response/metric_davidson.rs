// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Lowest roots of `E G u = λ u` with `uᵀ G u = 1`, for a symmetric `E` and a
//! symmetric positive definite `G` that are known by their action.
//!
//! The Tamm–Dancoff problem has `G = 1` and `λ = ω`. The RPA problem has
//! `E = A + B`, `G = A − B` and `λ = ω²`.
//!
//! A space no larger than the subspace is solved with both dense matrices. A
//! larger one uses block Davidson iterations in the metric `G`. They start
//! from the pairs with the lowest diagonal, so a low root whose symmetry none
//! of these has would be missed. A second search, in the complement of the
//! roots found and from vectors with a part along every pair, looks for such a
//! root and puts it back into the first.

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::scf::generalized_symmetric_eigen;

/// Residual at which the second search has located its root: the energy is
/// then accurate to the square of this over the distance to the next root.
const SEARCH_TOLERANCE: f64 = 1.0e-3;

/// The second search moves roots into the first at most this often.
const MAX_RETURNS: usize = 8;

/// One vector with its images.
#[derive(Clone)]
pub(crate) struct MetricVector {
    /// `u`.
    pub(crate) vector: Vec<f64>,
    /// `G u`.
    pub(crate) metric: Vec<f64>,
    /// `E G u`.
    image: Vec<f64>,
}

impl MetricVector {
    fn combine(set: &[Self], weights: impl Fn(usize) -> f64) -> Self {
        let dim = set[0].vector.len();
        let mut out = Self {
            vector: vec![0.0; dim],
            metric: vec![0.0; dim],
            image: vec![0.0; dim],
        };
        for (k, member) in set.iter().enumerate() {
            let weight = weights(k);
            for (target, source) in [
                (&mut out.vector, &member.vector),
                (&mut out.metric, &member.metric),
                (&mut out.image, &member.image),
            ] {
                for (t, s) in target.iter_mut().zip(source) {
                    *t += weight * s;
                }
            }
        }
        out
    }
}

pub(crate) struct MetricRoot {
    pub(crate) value: f64,
    pub(crate) vector: MetricVector,
    pub(crate) residual: f64,
}

pub(crate) struct MetricSolution {
    /// Lowest first.
    pub(crate) roots: Vec<MetricRoot>,
    pub(crate) iterations: usize,
    /// Applications of `E` and `G` together.
    pub(crate) applications: usize,
}

/// A problem and its diagonal approximations.
pub(crate) struct MetricProblem<'a, E, G> {
    /// Name in error messages.
    pub(crate) what: &'a str,
    /// Approximate diagonal of `E G`.
    pub(crate) diagonal: &'a [f64],
    /// Approximate diagonal of `G`, the weight of the residual norm
    /// `‖G^½(E G u − λ u)‖`.
    pub(crate) weight: &'a [f64],
    pub(crate) even: E,
    /// `None` for `G = 1`.
    pub(crate) metric: Option<G>,
}

#[derive(Clone, Copy)]
pub(crate) struct MetricControls {
    pub(crate) n_states: usize,
    /// Further roots that the iterations follow.
    pub(crate) buffer: usize,
    pub(crate) tolerance: f64,
    pub(crate) max_iterations: usize,
    pub(crate) max_subspace: usize,
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A vector with a part along every pair, larger where the diagonal is low.
fn spread(diagonal: &[f64], seed: usize) -> Vec<f64> {
    let lowest = diagonal
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(1.0e-3);
    // A sequence without a period, so that no symmetry of the molecule makes
    // the parts of a species cancel.
    let step = [0.618_033_988_7, 0.754_877_666_2][seed % 2];
    diagonal
        .iter()
        .enumerate()
        .map(|(k, value)| {
            let phase = (0.5 + (k as f64 + 1.0) * step).fract();
            (2.0 * phase - 1.0 + 0.1_f64.copysign(phase - 0.5)) * lowest / value.max(lowest)
        })
        .collect()
}

impl<E, G> MetricProblem<'_, E, G>
where
    E: FnMut(&[f64]) -> Result<Vec<f64>>,
    G: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    fn error(&self, message: String) -> GxtbError {
        GxtbError::InvalidInput(format!("{}{message}", self.what))
    }

    fn unstable(&self, curvature: f64) -> GxtbError {
        self.error(format!(
            " instability: A − B has a nonpositive direction (curvature {curvature:.6e} Eh); the \
             reference is unstable against time-odd perturbations (TDA remains well-defined)"
        ))
    }

    fn apply_metric(&mut self, vector: &[f64]) -> Result<Vec<f64>> {
        match &mut self.metric {
            Some(metric) => metric(vector),
            None => Ok(vector.to_vec()),
        }
    }

    fn root(&self, value: f64, vector: MetricVector) -> MetricRoot {
        let residual = vector
            .image
            .iter()
            .zip(&vector.vector)
            .zip(self.weight)
            .map(|((image, u), weight)| weight * (image - value * u).powi(2))
            .sum::<f64>()
            .sqrt();
        MetricRoot {
            value,
            vector,
            residual,
        }
    }

    pub(crate) fn solve(mut self, controls: MetricControls) -> Result<MetricSolution> {
        let dim = self.diagonal.len();
        let controls = MetricControls {
            n_states: controls.n_states.min(dim),
            max_subspace: controls
                .max_subspace
                .max(4 * (controls.n_states.min(dim) + controls.buffer)),
            ..controls
        };
        if dim <= controls.max_subspace {
            return self.complete(controls.n_states);
        }
        let mut order: Vec<usize> = (0..dim).collect();
        order.sort_by(|&p, &q| self.diagonal[p].total_cmp(&self.diagonal[q]));
        let mut start: Vec<Vec<f64>> = order[..(controls.n_states + controls.buffer).min(dim)]
            .iter()
            .map(|&k| {
                let mut unit = vec![0.0; dim];
                unit[k] = 1.0;
                unit
            })
            .collect();
        let mut iterations = 0;
        let mut applications = 0;
        for _ in 0..=MAX_RETURNS {
            let mut found = self.iterate(start, &[], controls)?;
            iterations += found.iterations;
            applications += found.applications;
            let search = MetricControls {
                n_states: 1,
                buffer: 1,
                tolerance: controls.tolerance.max(SEARCH_TOLERANCE),
                ..controls
            };
            let generic = (0..2).map(|seed| spread(self.diagonal, seed)).collect();
            let other = self.iterate(generic, &found.roots, search)?;
            iterations += other.iterations;
            applications += other.applications;
            let highest = found.roots[controls.n_states - 1].value;
            let missed = &other.roots[0];
            // Values that differ by less than the search resolves are the
            // same level.
            if !(missed.value < highest - 1.0e-6 * highest.abs().max(1.0e-2)) {
                found.iterations = iterations;
                found.applications = applications;
                return Ok(found);
            }
            start = found
                .roots
                .into_iter()
                .chain(other.roots)
                .map(|root| root.vector.vector)
                .collect();
        }
        Err(self.error(format!(
            " found another low root {MAX_RETURNS} times; ask for more states or a larger \
             subspace"
        )))
    }

    /// Both dense matrices.
    fn complete(&mut self, n_states: usize) -> Result<MetricSolution> {
        let dim = self.diagonal.len();
        let mut even = Matrix::zeros(dim, dim);
        let mut metric = Matrix::identity(dim);
        for column in 0..dim {
            let mut unit = vec![0.0; dim];
            unit[column] = 1.0;
            for (row, value) in (self.even)(&unit)?.into_iter().enumerate() {
                even[(row, column)] = value;
            }
            if self.metric.is_some() {
                for (row, value) in self.apply_metric(&unit)?.into_iter().enumerate() {
                    metric[(row, column)] = value;
                }
            }
        }
        even.symmetrize();
        // `G = L Lᵀ` with `L = V g^½` turns the problem into that of the
        // symmetric matrix `Lᵀ E L`, whose eigenvector `y` has `G u = L y`.
        let (vectors, scales) = if self.metric.is_some() {
            metric.symmetrize();
            let eigen = generalized_symmetric_eigen(&metric, &Matrix::identity(dim))?;
            if !(eigen.values[0] > 0.0) {
                return Err(self.unstable(eigen.values[0]));
            }
            let scales: Vec<f64> = eigen.values.iter().map(|value| value.sqrt()).collect();
            (eigen.vectors, scales)
        } else {
            (metric, vec![1.0; dim])
        };
        let mut half = vectors.clone();
        for row in 0..dim {
            for (column, scale) in scales.iter().enumerate() {
                half[(row, column)] *= scale;
            }
        }
        let mut reduced = half.transpose_mul(&even.mul(&half)?)?;
        reduced.symmetrize();
        let solution = generalized_symmetric_eigen(&reduced, &Matrix::identity(dim))?;
        let roots = (0..n_states)
            .map(|root| {
                let y: Vec<f64> = (0..dim).map(|k| solution.vectors[(k, root)]).collect();
                let unscaled: Vec<f64> = y.iter().zip(&scales).map(|(y, s)| y / s).collect();
                let metric = half.mul_vec(&y)?;
                Ok(self.root(
                    solution.values[root],
                    MetricVector {
                        vector: vectors.mul_vec(&unscaled)?,
                        image: even.mul_vec(&metric)?,
                        metric,
                    },
                ))
            })
            .collect::<Result<_>>()?;
        Ok(MetricSolution {
            roots,
            iterations: 1,
            applications: dim,
        })
    }

    /// Davidson iterations from `start`, in the complement of `known`.
    fn iterate(
        &mut self,
        start: Vec<Vec<f64>>,
        known: &[MetricRoot],
        controls: MetricControls,
    ) -> Result<MetricSolution> {
        let dim = self.diagonal.len();
        let n_states = controls.n_states;
        let followed = n_states + controls.buffer;
        let mut pending = start;
        let mut basis: Vec<MetricVector> = Vec::new();
        let mut applications = 0;
        let mut worst = f64::INFINITY;
        for iteration in 1..=controls.max_iterations {
            let size_before = basis.len();
            for mut vector in pending.drain(..) {
                let scale = 1.0 / dot(&vector, &vector).sqrt();
                if !scale.is_finite() {
                    continue;
                }
                vector.iter_mut().for_each(|v| *v *= scale);
                for _ in 0..2 {
                    for member in known.iter().map(|root| &root.vector).chain(&basis) {
                        let overlap = dot(&member.metric, &vector);
                        for (v, b) in vector.iter_mut().zip(&member.vector) {
                            *v -= overlap * b;
                        }
                    }
                }
                let remaining = dot(&vector, &vector).sqrt();
                if remaining < 1.0e-7 {
                    continue;
                }
                let metric = self.apply_metric(&vector)?;
                let curvature = dot(&vector, &metric);
                if !(curvature > 0.0) {
                    return Err(self.unstable(curvature / remaining.powi(2)));
                }
                let scale = 1.0 / curvature.sqrt();
                let vector: Vec<f64> = vector.iter().map(|v| v * scale).collect();
                let metric: Vec<f64> = metric.iter().map(|v| v * scale).collect();
                let image = (self.even)(&metric)?;
                applications += 1;
                basis.push(MetricVector {
                    vector,
                    metric,
                    image,
                });
            }
            let size = basis.len();
            if size < n_states {
                return Err(self.error(format!(
                    ": a subspace of rank {size} cannot provide {n_states} requested roots"
                )));
            }
            let mut small = Matrix::zeros(size, size);
            for row in 0..size {
                for column in 0..size {
                    small[(row, column)] = dot(&basis[row].metric, &basis[column].image);
                }
            }
            small.symmetrize();
            let eigen = generalized_symmetric_eigen(&small, &Matrix::identity(size))?;
            let mut ritz: Vec<MetricRoot> = (0..followed.min(size))
                .map(|root| {
                    let mut vector = MetricVector::combine(&basis, |k| eigen.vectors[(k, root)]);
                    // The image leaves the complement where `known` is not
                    // converged to rounding.
                    for member in known {
                        let overlap = dot(&member.vector.metric, &vector.image);
                        for (v, b) in vector.image.iter_mut().zip(&member.vector.vector) {
                            *v -= overlap * b;
                        }
                    }
                    self.root(eigen.values[root], vector)
                })
                .collect();
            worst = ritz[..n_states]
                .iter()
                .map(|root| root.residual)
                .fold(0.0, f64::max);
            if worst < controls.tolerance {
                ritz.truncate(n_states);
                return Ok(MetricSolution {
                    roots: ritz,
                    iterations: iteration,
                    applications,
                });
            }
            if size == size_before {
                break;
            }
            for root in ritz
                .iter()
                .filter(|root| root.residual >= controls.tolerance)
            {
                let vector = &root.vector;
                pending.push(
                    (0..dim)
                        .map(|k| {
                            let denominator = self.diagonal[k] - root.value;
                            let clamped = if denominator.abs() < 0.05 {
                                0.05_f64.copysign(denominator)
                            } else {
                                denominator
                            };
                            (vector.image[k] - root.value * vector.vector[k]) / clamped
                        })
                        .collect(),
                );
            }
            if size + pending.len() > controls.max_subspace {
                // Half of the subspace stays: with only the followed roots the
                // iterations forget the directions that couple to the many
                // high pairs, and an RPA problem needs twice as many.
                let kept = followed.max(controls.max_subspace / 2).min(size);
                basis = (0..kept)
                    .map(|root| MetricVector::combine(&basis, |k| eigen.vectors[(k, root)]))
                    .collect();
            }
        }
        Err(self.error(format!(
            " Davidson did not converge: residual {worst:.3e} after {} iterations",
            controls.max_iterations
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Identity = fn(&[f64]) -> Result<Vec<f64>>;

    /// A symmetric matrix with a rising diagonal that couples only indices of
    /// the same residue modulo `blocks`.
    fn dressed(diagonal: &[f64], seed: u64, strength: f64, blocks: usize) -> Matrix {
        let dim = diagonal.len();
        let mut state = seed;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as f64 / u64::MAX as f64) - 0.5
        };
        let mut matrix = Matrix::zeros(dim, dim);
        for row in 0..dim {
            for column in row..dim {
                let value = strength * next();
                if row % blocks == column % blocks {
                    matrix[(row, column)] = value;
                    matrix[(column, row)] = value;
                }
            }
            matrix[(row, row)] += diagonal[row];
        }
        matrix
    }

    fn controls(n_states: usize, max_subspace: usize) -> MetricControls {
        MetricControls {
            n_states,
            buffer: 3,
            tolerance: 1.0e-10,
            max_iterations: 200,
            max_subspace,
        }
    }

    /// The complete diagonalization and the iterations satisfy the equations
    /// and agree, for coupled and for symmetry-separated spaces, with and
    /// without a metric.
    #[test]
    fn both_routes_solve_the_metric_problem() {
        for blocks in [1, 4] {
            for dim in [5, 40, 90] {
                for with_metric in [false, true] {
                    let gaps: Vec<f64> = (0..dim).map(|k| 0.3 + 0.02 * k as f64).collect();
                    let even = dressed(&gaps, 11, 0.02, blocks);
                    let metric = if with_metric {
                        dressed(&gaps, 29, 0.02, blocks)
                    } else {
                        Matrix::identity(dim)
                    };
                    let diagonal: Vec<f64> = if with_metric {
                        gaps.iter().map(|g| g * g).collect()
                    } else {
                        gaps.clone()
                    };
                    let weight = if with_metric {
                        gaps.clone()
                    } else {
                        vec![1.0; dim]
                    };
                    let solve = |max_subspace: usize, n_states: usize| {
                        MetricProblem {
                            what: "test",
                            diagonal: &diagonal,
                            weight: &weight,
                            even: |v: &[f64]| even.mul_vec(v),
                            metric: with_metric.then_some(|v: &[f64]| metric.mul_vec(v)),
                        }
                        .solve(controls(n_states, max_subspace))
                        .unwrap()
                    };
                    let dense = solve(dim, dim);
                    let few = solve(1, 4);
                    assert_eq!(dense.roots.len(), dim);
                    assert_eq!(few.iterations > 1, dim > 28, "{dim}");
                    for root in dense.roots.iter().chain(&few.roots) {
                        let u = &root.vector.vector;
                        let gu = metric.mul_vec(u).unwrap();
                        let egu = even.mul_vec(&gu).unwrap();
                        for k in 0..dim {
                            assert!((gu[k] - root.vector.metric[k]).abs() < 1.0e-11);
                            assert!((egu[k] - root.value * u[k]).abs() < 1.0e-9);
                        }
                        assert!((dot(u, &gu) - 1.0).abs() < 1.0e-11);
                    }
                    assert!(dense.roots.windows(2).all(|w| w[0].value <= w[1].value));
                    for (a, b) in few.roots.iter().zip(&dense.roots) {
                        assert!((a.value - b.value).abs() < 1.0e-11, "{dim} {blocks}");
                    }
                    // The product of the roots is fixed by the determinants.
                    let logarithm = |m: &Matrix| -> f64 {
                        generalized_symmetric_eigen(m, &Matrix::identity(dim))
                            .unwrap()
                            .values
                            .iter()
                            .map(|v| v.ln())
                            .sum()
                    };
                    let roots: f64 = dense.roots.iter().map(|r| r.value.ln()).sum();
                    assert!((roots - logarithm(&even) - logarithm(&metric)).abs() < 1.0e-9);
                }
            }
        }
    }

    /// Low roots in a block that no starting vector touches: one, two that
    /// are equal, and one that is lower than every root of the start.
    #[test]
    fn a_low_root_of_another_symmetry_is_found() {
        let dim = 80;
        let diagonal: Vec<f64> = (0..dim).map(|k| 0.2 + 0.01 * k as f64).collect();
        for hidden in [
            vec![(60, 0.21)],
            vec![(60, 0.215), (70, 0.215)],
            vec![(79, 0.05)],
        ] {
            let mut values = diagonal.clone();
            for &(index, value) in &hidden {
                values[index] = value;
            }
            let mut expected = values.clone();
            expected.sort_by(f64::total_cmp);
            let solution = MetricProblem {
                what: "test",
                diagonal: &diagonal,
                weight: &vec![1.0; dim],
                even: |v: &[f64]| Ok(v.iter().zip(&values).map(|(v, a)| v * a).collect()),
                metric: None::<Identity>,
            }
            .solve(controls(5, 1))
            .unwrap();
            for (root, expected) in solution.roots.iter().zip(&expected) {
                assert!((root.value - expected).abs() < 1.0e-9, "{hidden:?}");
            }
        }
    }

    /// Each failure has its own message, on both routes.
    #[test]
    fn failures_are_named() {
        let dim = 50;
        let gaps: Vec<f64> = (0..dim).map(|k| 0.2 + 0.01 * k as f64).collect();
        let squares: Vec<f64> = gaps.iter().map(|g| g * g).collect();
        for max_subspace in [1, dim] {
            for curvature in [-0.1, 0.0] {
                let mut metric = gaps.clone();
                metric[1] = curvature;
                let error = MetricProblem {
                    what: "RPA",
                    diagonal: &squares,
                    weight: &gaps,
                    even: |v: &[f64]| Ok(v.iter().zip(&gaps).map(|(v, g)| v * g).collect()),
                    metric: Some(|v: &[f64]| {
                        Ok(v.iter().zip(&metric).map(|(v, g)| v * g).collect())
                    }),
                }
                .solve(controls(3, max_subspace))
                .err()
                .expect("an indefinite metric")
                .to_string();
                assert!(error.contains("RPA instability: A − B"), "{error}");
            }
        }
        let coupled = dressed(&gaps, 3, 0.02, 1);
        let mut short = controls(3, 1);
        short.max_iterations = 1;
        let error = MetricProblem {
            what: "TDA",
            diagonal: &gaps,
            weight: &vec![1.0; dim],
            even: |v: &[f64]| coupled.mul_vec(v),
            metric: None::<Identity>,
        }
        .solve(short)
        .err()
        .expect("one iteration is not enough")
        .to_string();
        assert!(error.contains("TDA Davidson did not converge"), "{error}");
    }
}
