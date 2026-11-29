// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Matrix-free complex screened DFPT response, using restarted GMRES with two-pass
//! modified Gram-Schmidt and unitary complex Givens rotations. No Hermiticity
//! or positive-definiteness assumption is made. The kernel must be linear over
//! complex scalars, deterministic, and expressed in the propagator's MO basis.
//! Conjugating a Fourier density inside the kernel violates this contract.
//!
//! Algorithm background: <https://www.netlib.org/templates/templates.html>.
//! This implements a solver and hierarchy adapter, not a dynamical XC kernel.

use super::spectral::{ParticleConstraint, SpectralPropagator};
use super::{Coefficient, Frequency, ImplicitResponse, Source, product_transfer};
use crate::response::perturbation::Provenance;
use crate::response::solver_config::ResponseSolverConfig;
use crate::response::taylor_fock::MultiIndexTable;
use crate::{GxtbError, Result};
use faer::{Mat, c64};

/// How close a requested transfer must be to the propagator's own. A
/// fractional coordinate is assembled by summing source momenta, so exact
/// equality would fail on a sum that is mathematically but not numerically
/// zero; this is the same tolerance `dfpt::solve_q` uses for the same reason.
pub const Q_MATCH_TOLERANCE: f64 = 1.0e-12;

#[derive(Clone, Debug)]
pub struct ScreenedSolution {
    pub density: Mat<c64>,
    /// True ||b-Ax|| / ||b||, not the Arnoldi residual estimate.
    pub residual: f64,
    pub iterations: usize,
    pub operator_applications: usize,
    pub warnings: Vec<String>,
}

/// Solve (I-chi0 K) rho = chi0 V. Observable contact terms are separate.
pub fn solve_source(
    propagator: &SpectralPropagator,
    source: &Mat<c64>,
    frequency: Frequency,
    constraint: ParticleConstraint,
    kernel: &mut dyn FnMut(&Mat<c64>) -> Result<Mat<c64>>,
    config: &ResponseSolverConfig,
    restart: usize,
) -> Result<ScreenedSolution> {
    let rhs = propagator.apply(source, frequency, constraint)?;
    solve_rhs(
        propagator, &rhs, frequency, constraint, kernel, config, restart,
    )
}

/// Solve for an already assembled density RHS (chi0 is NOT applied again).
/// This is the entry point for high-order forcing. `restart` bounds Krylov
/// storage; it must lie in 1..=256. Config's iteration/tolerance/acceptance and
/// divergence controls apply; orbital-gap and Jacobi controls are not used.
pub fn solve_rhs(
    propagator: &SpectralPropagator,
    rhs: &Mat<c64>,
    frequency: Frequency,
    constraint: ParticleConstraint,
    kernel: &mut dyn FnMut(&Mat<c64>) -> Result<Mat<c64>>,
    config: &ResponseSolverConfig,
    restart: usize,
) -> Result<ScreenedSolution> {
    config.validate()?;
    if restart == 0 || restart > 256 {
        return Err(error("restart must be in 1..=256"));
    }
    propagator.validate_matrix(rhs)?;
    // Rows are bands at k+q and columns bands at k: square at q = 0, and in
    // general only as square as the caller's two band windows make it.
    let rows = propagator.rows();
    let cols = propagator.cols();
    // Validate frequency/reference compatibility even for a zero RHS.
    propagator.apply(&Mat::zeros(rows, cols), frequency, constraint)?;
    let b = flatten(rhs);
    let bnorm = norm(&b)?;
    if bnorm == 0.0 {
        return Ok(ScreenedSolution {
            density: Mat::zeros(rows, cols),
            residual: 0.0,
            iterations: 0,
            operator_applications: 0,
            warnings: Vec::new(),
        });
    }
    let mut calls = 0;
    let mut action = |v: &[c64]| -> Result<Vec<c64>> {
        calls += 1;
        let d = Mat::from_fn(rows, cols, |i, j| v[i * cols + j]);
        Ok(flatten(
            &propagator.operator_action(&d, frequency, constraint, kernel)?,
        ))
    };
    let (x, residual, iterations) = gmres(&b, config, restart, &mut action)?;
    let mut warnings = Vec::new();
    if residual > config.tolerance {
        warnings.push(format!(
            "GMRES residual {residual:.3e} meets acceptance but not target tolerance"
        ));
    }
    Ok(ScreenedSolution {
        density: Mat::from_fn(rows, cols, |i, j| x[i * cols + j]),
        residual,
        iterations,
        operator_applications: calls,
        warnings,
    })
}

fn flatten(m: &Mat<c64>) -> Vec<c64> {
    (0..m.nrows())
        .flat_map(|i| (0..m.ncols()).map(move |j| m[(i, j)]))
        .collect()
}

fn norm(v: &[c64]) -> Result<f64> {
    let value = v.iter().fold(0.0_f64, |a, z| a.hypot(z.re).hypot(z.im));
    if value.is_finite() {
        Ok(value)
    } else {
        Err(error("non-finite vector or norm overflow"))
    }
}

fn dot(a: &[c64], b: &[c64]) -> c64 {
    a.iter()
        .zip(b)
        .fold(c64::new(0.0, 0.0), |s, (x, y)| s + x.conj() * y)
}

fn rotate(c: f64, s: c64, a: c64, b: c64) -> (c64, c64) {
    (a * c + s * b, -s.conj() * a + b * c)
}

fn rotation(a: c64, b: c64) -> Result<(f64, c64)> {
    let aa = a.re.hypot(a.im);
    let bb = b.re.hypot(b.im);
    let length = aa.hypot(bb);
    if !length.is_finite() {
        return Err(error("Givens rotation overflow"));
    }
    if bb == 0.0 {
        return Ok((1.0, c64::new(0.0, 0.0)));
    }
    if aa == 0.0 {
        return Ok((0.0, b.conj() / bb));
    }
    Ok((aa / length, (a / aa) * (b.conj() / length)))
}

pub(crate) fn gmres(
    b: &[c64],
    config: &ResponseSolverConfig,
    restart: usize,
    action: &mut dyn FnMut(&[c64]) -> Result<Vec<c64>>,
) -> Result<(Vec<c64>, f64, usize)> {
    let size = b.len();
    let bnorm = norm(b)?;
    let mut x = vec![c64::new(0.0, 0.0); size];
    let mut r = b.to_vec();
    let mut iterations = 0;
    let mut residual = 1.0;
    while iterations < config.max_iterations {
        let beta = norm(&r)?;
        let steps = restart.min(size).min(config.max_iterations - iterations);
        let mut basis = vec![r.iter().map(|v| *v / beta).collect::<Vec<_>>()];
        let mut h = vec![vec![c64::new(0.0, 0.0); steps]; steps + 1];
        let mut g = vec![c64::new(0.0, 0.0); steps + 1];
        g[0] = c64::new(beta, 0.0);
        let mut rotations = Vec::new();
        let mut used = 0;
        let mut breakdown = false;
        for j in 0..steps {
            let mut w = action(&basis[j])?;
            if w.len() != size {
                return Err(error("operator returned an incompatible shape"));
            }
            let before = norm(&w)?;
            for _ in 0..2 {
                for i in 0..=j {
                    let overlap = dot(&basis[i], &w);
                    h[i][j] += overlap;
                    for k in 0..size {
                        w[k] -= overlap * basis[i][k];
                    }
                }
            }
            let next = norm(&w)?;
            h[j + 1][j] = c64::new(next, 0.0);
            breakdown = next <= 32.0 * f64::EPSILON * before;
            if !breakdown {
                basis.push(w.iter().map(|v| *v / next).collect());
            }
            for i in 0..j {
                let (c, s) = rotations[i];
                (h[i][j], h[i + 1][j]) = rotate(c, s, h[i][j], h[i + 1][j]);
            }
            let (c, s) = rotation(h[j][j], h[j + 1][j])?;
            (h[j][j], h[j + 1][j]) = rotate(c, s, h[j][j], h[j + 1][j]);
            (g[j], g[j + 1]) = rotate(c, s, g[j], g[j + 1]);
            rotations.push((c, s));
            iterations += 1;
            used = j + 1;
            if g[j + 1].re.hypot(g[j + 1].im) / bnorm <= config.tolerance || breakdown {
                break;
            }
        }
        let mut y = vec![c64::new(0.0, 0.0); used];
        for i in (0..used).rev() {
            let mut value = g[i];
            for j in i + 1..used {
                value -= h[i][j] * y[j];
            }
            if h[i][i].re == 0.0 && h[i][i].im == 0.0 {
                return Err(error("singular projected response operator"));
            }
            y[i] = value / h[i][i];
        }
        for j in 0..used {
            for k in 0..size {
                x[k] += y[j] * basis[j][k];
            }
        }
        norm(&x)?;
        let ax = action(&x)?;
        if ax.len() != size {
            return Err(error("operator returned an incompatible shape"));
        }
        r = b.iter().zip(ax).map(|(b, a)| *b - a).collect();
        residual = norm(&r)? / bnorm;
        if !residual.is_finite() || residual > config.divergence_factor {
            return Err(error("GMRES diverged or returned a non-finite residual"));
        }
        if residual <= config.tolerance {
            return Ok((x, residual, iterations));
        }
        if breakdown {
            break;
        }
    }
    if residual <= config.accept_residual {
        Ok((x, residual, iterations))
    } else {
        Err(error(&format!(
            "GMRES did not converge: true residual {residual:.3e} after {iterations} iterations"
        )))
    }
}

/// Arbitrary-order density hierarchy at the propagator's OWN momentum transfer.
///
/// Forcing is the complete density RHS, including chi0 where appropriate, in
/// Taylor normalization. Nonlinear causal forcing and observable/contact terms
/// remain backend responsibilities. The frequency-dependent kernel must obey
/// the complex-linearity contract.
///
/// # Momentum
///
/// The transfer of a product of sources is `sum_i alpha_i q_i`, and the
/// propagator was built from one `(k+q, k)` band pair. [`Self::sector`]
/// therefore CHECKS the two agree instead of demanding either be zero: a
/// hierarchy whose sources carry `q` needs the propagator for that `q`, and
/// silently answering with the `q = 0` propagator would return the uniform
/// response under a finite-momentum name.
pub struct SpectralHierarchy<'a, K, F> {
    pub propagator: &'a SpectralPropagator,
    pub constraint: ParticleConstraint,
    pub reference: Mat<c64>,
    pub kernel: K,
    pub forcing: F,
    pub restart: usize,
}

impl<K, F> ImplicitResponse for SpectralHierarchy<'_, K, F>
where
    K: FnMut(Frequency, &Mat<c64>) -> Result<Mat<c64>>,
    F: FnMut(&MultiIndexTable, usize, &[Coefficient<Mat<c64>>]) -> Result<Mat<c64>>,
{
    type Value = Mat<c64>;
    type Key = Frequency;
    type Operator = Frequency;
    fn reference(&self) -> Result<Mat<c64>> {
        self.propagator.validate_matrix(&self.reference)?;
        Ok(self.reference.clone())
    }
    fn sector(&self, sources: &[Source], alpha: &[u8]) -> Result<Frequency> {
        let transfer = product_transfer(sources, alpha)?;
        let carried = self.propagator.transfer();
        for axis in 0..3 {
            if !((transfer.q[axis] - carried[axis]).abs() <= Q_MATCH_TOLERANCE) {
                return Err(error(&format!(
                    "the spectral propagator was built for q = {carried:?}, the hierarchy was \
                     asked for q = {:?}: a finite-q response needs the propagator of that \
                     (k+q, k) band pair, and the q = 0 propagator would answer with the \
                     uniform response under a finite-momentum name",
                    transfer.q
                )));
            }
        }
        Ok(transfer.frequency)
    }
    fn build_operator(&mut self, frequency: &Frequency) -> Result<Frequency> {
        Ok(*frequency)
    }
    fn forcing(
        &mut self,
        table: &MultiIndexTable,
        index: usize,
        lower: &[Coefficient<Mat<c64>>],
    ) -> Result<Mat<c64>> {
        (self.forcing)(table, index, lower)
    }
    fn solve(
        &mut self,
        frequency: &mut Frequency,
        rhs: &Mat<c64>,
        _: &str,
        config: &ResponseSolverConfig,
    ) -> Result<Coefficient<Mat<c64>>> {
        let mut kernel = |d: &Mat<c64>| (self.kernel)(*frequency, d);
        let result = solve_rhs(
            self.propagator,
            rhs,
            *frequency,
            self.constraint,
            &mut kernel,
            config,
            self.restart,
        )?;
        Ok(Coefficient {
            alpha: Vec::new(),
            value: result.density,
            residual: result.residual,
            iterations: result.iterations,
            provenance: Provenance::Analytic,
            warnings: result.warnings,
        })
    }
}

fn error(message: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("screened response: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dfpt::generalized::{SourceKind, response_hierarchy};

    #[test]
    fn screened_two_level_responses_match_closed_form_on_three_frequency_sectors() {
        let p = SpectralPropagator::thermal(vec![-0.5, 0.5], 0.01, 0.0, 1.0).unwrap();
        let source = Mat::from_fn(2, 2, |i, j| {
            if i != j {
                c64::new(0.3, 0.2 * (i + 1) as f64)
            } else {
                c64::new(0.0, 0.0)
            }
        });
        for frequency in [
            Frequency::Static,
            Frequency::Retarded {
                omega: 0.7,
                eta: 0.03,
            },
            Frequency::Matsubara { index: 2, kt: 0.01 },
        ] {
            let mut kernel = |d: &Mat<c64>| Ok(Mat::from_fn(2, 2, |i, j| d[(i, j)] * 0.3));
            let solved = solve_source(
                &p,
                &source,
                frequency,
                ParticleConstraint::FixedNumber,
                &mut kernel,
                &ResponseSolverConfig::default(),
                4,
            )
            .unwrap();
            let z = frequency.complex_energy().unwrap();
            let z = c64::new(z[0], z[1]);
            for (i, j, gap, numerator) in [(0, 1, -1.0, -1.0), (1, 0, 1.0, 1.0)] {
                let chi = c64::new(numerator, 0.0) / (z - c64::new(gap, 0.0));
                let expected = chi * source[(i, j)] / (c64::new(1.0, 0.0) - chi * 0.3);
                assert!((solved.density[(i, j)] - expected).norm() < 1e-12);
            }
            assert!(solved.residual < 1e-12);
            assert!(solved.iterations <= 2);
            assert!(solved.operator_applications > solved.iterations);
        }
    }

    #[test]
    fn restarted_complex_nonnormal_solve_recovers_a_known_vector() {
        let expected = [
            c64::new(0.2, 0.7),
            c64::new(-0.4, 0.3),
            c64::new(0.1, -0.9),
            c64::new(0.5, 0.2),
        ];
        let mut action = |x: &[c64]| -> Result<Vec<c64>> {
            Ok((0..4)
                .map(|i| {
                    x[i] * c64::new(2.0 + 0.3 * i as f64, 0.4)
                        + x[(i + 1) % 4] * c64::new(0.3, -0.2)
                })
                .collect())
        };
        let b = action(&expected).unwrap();
        let (x, residual, iterations) =
            gmres(&b, &ResponseSolverConfig::default(), 2, &mut action).unwrap();
        assert!(iterations > 2);
        assert!(residual < 1e-10);
        for (actual, expected) in x.iter().zip(expected) {
            assert!((*actual - expected).norm() < 1e-9);
        }
        let config = ResponseSolverConfig {
            max_iterations: 1,
            ..Default::default()
        };
        assert!(gmres(&b, &config, 1, &mut action).is_err());
    }

    #[test]
    fn breakdown_requires_a_true_residual_check() {
        let b = vec![c64::new(1.0, 0.0), c64::new(0.0, 0.0)];
        let config = ResponseSolverConfig::default();
        let mut identity = |x: &[c64]| Ok(x.to_vec());
        let (_, residual, iterations) = gmres(&b, &config, 2, &mut identity).unwrap();
        assert_eq!(residual, 0.0);
        assert_eq!(iterations, 1);
        let mut singular = |_: &[c64]| Ok(vec![c64::new(0.0, 0.0); 2]);
        assert!(gmres(&b, &config, 2, &mut singular).is_err());
        // Deliberately violate linearity: projected residual is zero but the
        // actual equation fails. Such a result must never be accepted.
        let mut nonlinear = |x: &[c64]| -> Result<Vec<c64>> {
            let scale = if norm(x)? > 0.75 { 2.0 } else { 3.0 };
            Ok(x.iter().map(|v| *v * scale).collect())
        };
        assert!(gmres(&b, &config, 2, &mut nonlinear).is_err());
    }

    #[test]
    fn zero_rhs_still_validates_the_frequency_and_restart() {
        let p = SpectralPropagator::integer(vec![-0.5, 0.5], vec![1.0, 0.0], 1.0).unwrap();
        let rhs = Mat::zeros(2, 2);
        let mut unused =
            |_: &Mat<c64>| -> Result<Mat<c64>> { panic!("zero RHS must not call the kernel") };
        let config = ResponseSolverConfig::default();
        let solution = solve_rhs(
            &p,
            &rhs,
            Frequency::Static,
            ParticleConstraint::FixedNumber,
            &mut unused,
            &config,
            4,
        )
        .unwrap();
        assert_eq!(solution.iterations, 0);
        assert!(
            solve_rhs(
                &p,
                &rhs,
                Frequency::Matsubara { index: 1, kt: 0.01 },
                ParticleConstraint::FixedNumber,
                &mut unused,
                &config,
                4
            )
            .is_err()
        );
        assert!(
            solve_rhs(
                &p,
                &rhs,
                Frequency::Static,
                ParticleConstraint::FixedNumber,
                &mut unused,
                &config,
                0
            )
            .is_err()
        );
    }

    #[test]
    fn screened_hierarchy_matches_an_implicit_sixth_order_solution() {
        let p = SpectralPropagator::thermal(vec![0.0, 0.0], 0.1, 0.0, 1.0).unwrap();
        // A=I-chi0*K=1.5 on this grand-canonical diagonal channel.
        // Solve 1.5*x + 0.3*x^2 = 0.1*J through order six.
        let kernel = |_: Frequency, d: &Mat<c64>| Ok(Mat::from_fn(2, 2, |i, j| d[(i, j)] * 0.2));
        let forcing = |table: &MultiIndexTable, index: usize, lower: &[Coefficient<Mat<c64>>]| {
            let mut rhs = if table.degree(index) == 1 {
                c64::new(0.1, 0.0)
            } else {
                c64::new(0.0, 0.0)
            };
            for a in 1..lower.len() {
                for b in 1..lower.len() {
                    if table.sum(a, b) == Some(index) {
                        rhs -= lower[a].value[(0, 0)] * lower[b].value[(0, 0)] * 0.3;
                    }
                }
            }
            Ok(Mat::from_fn(2, 2, |i, j| {
                if i == j { rhs } else { c64::new(0.0, 0.0) }
            }))
        };
        let mut problem = SpectralHierarchy {
            propagator: &p,
            constraint: ParticleConstraint::FixedChemicalPotential,
            reference: Mat::zeros(2, 2),
            kernel,
            forcing,
            restart: 4,
        };
        let source = Source {
            name: "model source".into(),
            kind: SourceKind::CustomOneBody,
            q: [0.0; 3],
            frequency: Frequency::Static,
        };
        let result = response_hierarchy(
            &mut problem,
            std::slice::from_ref(&source),
            6,
            &ResponseSolverConfig::default(),
        )
        .unwrap();
        assert_eq!(result.operators_built, 1);
        for (n, catalan) in [1.0, 1.0, 2.0, 5.0, 14.0, 42.0].iter().enumerate() {
            let order = n as i32 + 1;
            let expected = catalan * (-0.3_f64).powi(order - 1) * 0.1_f64.powi(order)
                / 1.5_f64.powi(2 * order - 1);
            assert!(
                (result.coefficients[n + 1].value[(0, 0)] - c64::new(expected, 0.0)).norm() < 1e-14
            );
        }
        let mut q_source = source;
        q_source.q[0] = 0.1;
        assert!(
            response_hierarchy(
                &mut problem,
                &[q_source],
                1,
                &ResponseSolverConfig::default()
            )
            .is_err()
        );
    }
}
