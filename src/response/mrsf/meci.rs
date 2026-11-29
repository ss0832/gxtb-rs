// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Conical-intersection topology on MRSF surfaces (theory §31.11, the MECI search).
//!
//! Measurement tooling, not a production property: a penalty-function
//! minimum-energy crossing point (MECI) between two roots of ONE channel on
//! the analytic gradients (the MRSF gradient), then the branching plane and the local
//! shape of `ΔE²` in it.
//!
//! **MECI.** The smoothed penalty of
//! [Levine, Coe and Martínez](https://doi.org/10.1021/jp0761618) is
//! L = ½(E_I + E_J) + σ ΔE²/(ΔE + α), where ΔE = E_J − E_I.
//! This implementation uses BFGS with an Armijo line search. The gradient is
//! `½(∇E_I + ∇E_J) + σ ΔE(ΔE + 2α)/(ΔE + α)² (∇E_J − ∇E_I)`.
//!
//! **Branching plane without couplings.** In the two-state linear model
//! `ΔE² = (g·r)² + (h·r)²`, so `∇²(ΔE²) = 2(ggᵀ + hhᵀ)`: its two nonzero
//! eigenvectors span the branching plane. The Hessian of `ΔE²` is taken by
//! central differences of the ANALYTIC vector `∇(ΔE²) = 2ΔE(∇E_J − ∇E_I)`
//! (tooling: no production value is a finite difference).
//!
//! **The fit.** `ΔE²` sampled on circles in the plane is fitted by LINEAR
//! least squares to the general in-plane quadratic `a + b·r + rᵀCr` (six
//! parameters). A penalty MECI sits slightly off the true crossing, which
//! shows up as the linear term `b`; the in-plane minimum is `δ² = a −
//! ¼bᵀC⁻¹b` at `r* = −½C⁻¹b`. A conical intersection shows `δ² → 0` as the
//! MECI tolerance is tightened; an avoided crossing keeps `δ² > 0`.

use super::gradient::{MrsfGradientRequest, mrsf_gradient, mrsf_state_energy};
use super::tda::{MrsfChannel, MrsfRequest};
use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::molecule::Molecule;

/// The two roots and the penalty parameters.
#[derive(Clone, Debug)]
pub struct MeciRequest {
    pub channel: MrsfChannel,
    /// The lower and upper root (`lower < upper`).
    pub lower: usize,
    pub upper: usize,
    pub base: MrsfRequest,
    /// `σ` (dimensionless) and `α` (Eh) of the penalty.
    pub sigma: f64,
    pub alpha: f64,
    /// Convergence: `max |∇L|` (Eh/bohr) and `ΔE` (Eh).
    pub gradient_tolerance: f64,
    pub gap_tolerance: f64,
    pub max_iterations: usize,
}

impl Default for MeciRequest {
    fn default() -> Self {
        Self {
            channel: MrsfChannel::Singlet,
            lower: 0,
            upper: 1,
            base: MrsfGradientRequest::default().base,
            sigma: 3.5,
            alpha: 0.02,
            gradient_tolerance: 1.0e-4,
            gap_tolerance: 1.0e-4,
            max_iterations: 200,
        }
    }
}

/// A penalty-function MECI.
#[derive(Clone, Debug)]
pub struct MeciResult {
    pub molecule: Molecule,
    /// `(E_I, E_J)` total (Eh).
    pub energies: (f64, f64),
    pub gap: f64,
    /// Number of accepted BFGS steps.
    pub iterations: usize,
    pub converged: bool,
    /// `(iteration, L, ΔE, max |∇L|)`.
    pub history: Vec<(usize, f64, f64, f64)>,
}

/// The branching plane and the fitted in-plane quadratic of `ΔE²`.
#[derive(Clone, Debug)]
pub struct BranchingPlaneFit {
    /// Orthonormal Cartesian directions (length `3N`) spanning the plane.
    pub plane: [Vec<f64>; 2],
    /// The two largest eigenvalues of `∇²(ΔE²)` (`2|g|²`, `2|h|²` in the model)
    /// and the third (a measure of how planar the intersection is).
    pub hessian_eigenvalues: [f64; 3],
    /// `ΔE² ≈ a + b·r + rᵀCr`.
    pub a: f64,
    pub b: [f64; 2],
    pub c: [[f64; 2]; 2],
    /// `δ² = a − ¼bᵀC⁻¹b`, the in-plane minimum of the fit.
    pub delta_squared: f64,
    /// `r* = −½C⁻¹b` (bohr, in plane coordinates).
    pub offset: [f64; 2],
    /// The eigenvalues of `C`.
    pub c_eigenvalues: [f64; 2],
    /// The root-mean-square residual of the fit (Eh²).
    pub fit_rms: f64,
}

fn flatten(gradient: &[[f64; 3]]) -> Vec<f64> {
    gradient.iter().flat_map(|g| g.iter().copied()).collect()
}

fn moved(molecule: &Molecule, step: &[f64]) -> Result<Molecule> {
    let mut atoms = molecule.atoms().to_vec();
    for (atom, value) in atoms.iter_mut().enumerate() {
        for axis in 0..3 {
            value.position[axis] += step[3 * atom + axis];
        }
    }
    Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )
}

/// `(E_I, E_J, ∇E_I, ∇E_J)` at one geometry.
fn pair(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::integrals::GeneratedScfOptions,
    request: &MeciRequest,
) -> Result<(f64, f64, Vec<f64>, Vec<f64>)> {
    let state = |root: usize| -> Result<(f64, Vec<f64>)> {
        let gradient = mrsf_gradient(
            calculator,
            molecule,
            options,
            &MrsfGradientRequest {
                channel: request.channel,
                root,
                base: request.base.clone(),
                ..MrsfGradientRequest::default()
            },
        )?;
        Ok((gradient.energy_total, flatten(&gradient.gradient)))
    };
    let (e_i, g_i) = state(request.lower)?;
    let (e_j, g_j) = state(request.upper)?;
    Ok((e_i, e_j, g_i, g_j))
}

fn penalty(request: &MeciRequest, e_i: f64, e_j: f64, g_i: &[f64], g_j: &[f64]) -> (f64, Vec<f64>) {
    let gap = e_j - e_i;
    let (sigma, alpha) = (request.sigma, request.alpha);
    let value = 0.5 * (e_i + e_j) + sigma * gap * gap / (gap + alpha);
    let weight = sigma * gap * (gap + 2.0 * alpha) / ((gap + alpha) * (gap + alpha));
    let gradient = g_i
        .iter()
        .zip(g_j.iter())
        .map(|(a, b)| 0.5 * (a + b) + weight * (b - a))
        .collect();
    (value, gradient)
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The penalty-function MECI between two roots of one channel (theory
/// §31.11). BFGS on Cartesian coordinates from the given geometry.
///
/// # Errors
/// `lower >= upper`; any MRSF gradient failure along the path (a ROKS or
/// Davidson solve that does not converge, the scope refusals).
pub fn penalty_meci(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::integrals::GeneratedScfOptions,
    request: &MeciRequest,
) -> Result<MeciResult> {
    if request.lower >= request.upper {
        return Err(GxtbError::InvalidInput(format!(
            "MECI: the lower root {} must be below the upper root {}",
            request.lower, request.upper
        )));
    }
    penalty_meci_with_state_pair(molecule, request, |trial| {
        pair(calculator, trial, options, request)
    })
}

fn penalty_meci_with_state_pair<F>(
    molecule: &Molecule,
    request: &MeciRequest,
    mut evaluate: F,
) -> Result<MeciResult>
where
    F: FnMut(&Molecule) -> Result<(f64, f64, Vec<f64>, Vec<f64>)>,
{
    let satisfies_tolerances = |gap: f64, gradient: &[f64]| {
        gap.abs() <= request.gap_tolerance
            && gradient
                .iter()
                .all(|val| val.is_finite() && val.abs() <= request.gradient_tolerance)
    };
    let dof = 3 * molecule.len();
    let mut geometry = molecule.clone();
    let (mut e_i, mut e_j, g_i, g_j) = evaluate(&geometry)?;
    let (mut value, mut gradient) = penalty(request, e_i, e_j, &g_i, &g_j);
    // Inverse Hessian estimate: 1/(0.5 Eh/bohr²).
    let mut inverse = Matrix::identity(dof).scaled(2.0);
    let mut history = vec![(0, value, e_j - e_i, max_abs(&gradient))];
    let mut iterations = 0;
    for iteration in 1..=request.max_iterations {
        if satisfies_tolerances(e_j - e_i, &gradient) {
            break;
        }
        let mut direction: Vec<f64> = inverse.mul_vec(&gradient)?.iter().map(|v| -v).collect();
        let largest = max_abs(&direction);
        if largest > 0.2 {
            for v in direction.iter_mut() {
                *v *= 0.2 / largest;
            }
        }
        let slope = dot(&gradient, &direction);
        if slope >= 0.0 {
            inverse = Matrix::identity(dof).scaled(2.0);
            direction = gradient.iter().map(|v| -2.0 * v).collect();
        }
        let slope = dot(&gradient, &direction);
        let mut step_length = 1.0;
        let mut accepted = None;
        for _ in 0..12 {
            let step: Vec<f64> = direction.iter().map(|v| step_length * v).collect();
            let trial = moved(&geometry, &step)?;
            let (ti, tj, gi, gj) = evaluate(&trial)?;
            let (trial_value, trial_gradient) = penalty(request, ti, tj, &gi, &gj);
            if trial_value <= value + 1.0e-4 * step_length * slope {
                accepted = Some((trial, ti, tj, trial_value, trial_gradient, step));
                break;
            }
            step_length *= 0.5;
        }
        let Some((trial, ti, tj, trial_value, trial_gradient, step)) = accepted else {
            break;
        };
        // BFGS update of the inverse Hessian.
        let y: Vec<f64> = trial_gradient
            .iter()
            .zip(&gradient)
            .map(|(a, b)| a - b)
            .collect();
        let sy = dot(&step, &y);
        if sy > 1.0e-12 {
            let hy = inverse.mul_vec(&y)?;
            let yhy = dot(&y, &hy);
            for r in 0..dof {
                for c in 0..dof {
                    inverse[(r, c)] += (sy + yhy) * step[r] * step[c] / (sy * sy)
                        - (hy[r] * step[c] + step[r] * hy[c]) / sy;
                }
            }
        }
        geometry = trial;
        e_i = ti;
        e_j = tj;
        value = trial_value;
        gradient = trial_gradient;
        iterations = iteration;
        history.push((iteration, value, e_j - e_i, max_abs(&gradient)));
    }
    let converged = satisfies_tolerances(e_j - e_i, &gradient);
    Ok(MeciResult {
        molecule: geometry,
        energies: (e_i, e_j),
        gap: e_j - e_i,
        iterations,
        converged,
        history,
    })
}

/// The branching plane at a (penalty) MECI and the fit of `ΔE²` in it
/// (theory §31.11). `hessian_step` (bohr) is the central-difference step of
/// the analytic `∇(ΔE²)`; `radii` the sampling circles (bohr), each sampled
/// at `angles` points.
///
/// # Errors
/// Any MRSF gradient or energy failure; a degenerate fit (fewer than six
/// independent samples).
pub fn branching_plane_fit(
    calculator: &crate::calculator::GxtbCalculator,
    meci: &Molecule,
    options: &crate::integrals::GeneratedScfOptions,
    request: &MeciRequest,
    hessian_step: f64,
    radii: &[f64],
    angles: usize,
) -> Result<BranchingPlaneFit> {
    let dof = 3 * meci.len();
    let gap_gradient = |molecule: &Molecule| -> Result<Vec<f64>> {
        let (e_i, e_j, g_i, g_j) = pair(calculator, molecule, options, request)?;
        let gap = e_j - e_i;
        Ok(g_i
            .iter()
            .zip(&g_j)
            .map(|(a, b)| 2.0 * gap * (b - a))
            .collect())
    };
    let mut hessian = Matrix::zeros(dof, dof);
    for k in 0..dof {
        let mut step = vec![0.0; dof];
        step[k] = hessian_step;
        let plus = gap_gradient(&moved(meci, &step)?)?;
        step[k] = -hessian_step;
        let minus = gap_gradient(&moved(meci, &step)?)?;
        for r in 0..dof {
            hessian[(r, k)] = (plus[r] - minus[r]) / (2.0 * hessian_step);
        }
    }
    let mut asymmetric = hessian.clone();
    asymmetric.add_assign(&hessian.transpose())?;
    let symmetric = asymmetric.scaled(0.5);
    let eigen =
        crate::scf::GeneralizedEigenContext::new(&Matrix::identity(dof))?.eigen(&symmetric)?;
    // Ascending eigenvalues: the plane is the top two.
    let top =
        |k: usize| -> Vec<f64> { (0..dof).map(|r| eigen.vectors[(r, dof - 1 - k)]).collect() };
    let plane = [top(0), top(1)];
    let hessian_eigenvalues = [
        eigen.values[dof - 1],
        eigen.values[dof - 2],
        if dof >= 3 { eigen.values[dof - 3] } else { 0.0 },
    ];
    let gap_squared = |r: [f64; 2]| -> Result<f64> {
        let step: Vec<f64> = (0..dof)
            .map(|k| r[0] * plane[0][k] + r[1] * plane[1][k])
            .collect();
        let molecule = moved(meci, &step)?;
        let (e_i, _) = mrsf_state_energy(
            calculator,
            &molecule,
            options,
            request.channel,
            request.lower,
            &request.base,
        )?;
        let (e_j, _) = mrsf_state_energy(
            calculator,
            &molecule,
            options,
            request.channel,
            request.upper,
            &request.base,
        )?;
        Ok((e_j - e_i) * (e_j - e_i))
    };
    let mut rows: Vec<([f64; 6], f64)> =
        vec![([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], gap_squared([0.0, 0.0])?)];
    for &radius in radii {
        for k in 0..angles {
            let theta = 2.0 * std::f64::consts::PI * k as f64 / angles as f64;
            let r = [radius * theta.cos(), radius * theta.sin()];
            rows.push((
                [1.0, r[0], r[1], r[0] * r[0], 2.0 * r[0] * r[1], r[1] * r[1]],
                gap_squared(r)?,
            ));
        }
    }
    let fit = fit_in_plane(&rows)?;
    Ok(BranchingPlaneFit {
        plane,
        hessian_eigenvalues,
        a: fit.a,
        b: fit.b,
        c: fit.c,
        delta_squared: fit.delta_squared,
        offset: fit.offset,
        c_eigenvalues: fit.c_eigenvalues,
        fit_rms: fit.fit_rms,
    })
}

/// The in-plane quadratic of a set of samples.
struct InPlaneFit {
    a: f64,
    b: [f64; 2],
    c: [[f64; 2]; 2],
    delta_squared: f64,
    offset: [f64; 2],
    c_eigenvalues: [f64; 2],
    fit_rms: f64,
}

/// Linear least squares of `ΔE² = a + b·r + rᵀCr` on rows
/// `([1, r₀, r₁, r₀², 2r₀r₁, r₁²], ΔE²)`, and the in-plane minimum.
fn fit_in_plane(rows: &[([f64; 6], f64)]) -> Result<InPlaneFit> {
    if rows.len() < 6 {
        return Err(GxtbError::InvalidInput(
            "branching-plane fit: fewer than six samples".to_string(),
        ));
    }
    // Determine rank on dimensionless features; solving the rectangular
    // design directly also avoids squaring its condition number.
    let scales: [f64; 6] =
        std::array::from_fn(|j| rows.iter().map(|(f, _)| f[j].abs()).fold(0.0, f64::max));
    let rank_error = || {
        GxtbError::InvalidInput(
            "branching-plane fit: the samples do not determine the quadratic".into(),
        )
    };
    if scales.iter().any(|s| !s.is_finite() || *s == 0.0) {
        return Err(rank_error());
    }
    let design = faer::Mat::from_fn(rows.len(), 6, |i, j| rows[i].0[j] / scales[j]);
    let svd = design.thin_svd().map_err(|_| rank_error())?;
    let singular = svd.S();
    if !(singular[5] > rows.len() as f64 * f64::EPSILON * singular[0]) {
        return Err(rank_error());
    }
    let projected: [f64; 6] = std::array::from_fn(|k| {
        rows.iter()
            .enumerate()
            .map(|(i, (_, v))| svd.U()[(i, k)] * v)
            .sum::<f64>()
            / singular[k]
    });
    let solution: [f64; 6] = std::array::from_fn(|j| {
        (0..6).map(|k| svd.V()[(j, k)] * projected[k]).sum::<f64>() / scales[j]
    });
    let a = solution[0];
    let b = [solution[1], solution[2]];
    let c = [[solution[3], solution[4]], [solution[4], solution[5]]];
    let det = c[0][0] * c[1][1] - c[0][1] * c[1][0];
    let inverse = [
        [c[1][1] / det, -c[0][1] / det],
        [-c[1][0] / det, c[0][0] / det],
    ];
    let offset = [
        -0.5 * (inverse[0][0] * b[0] + inverse[0][1] * b[1]),
        -0.5 * (inverse[1][0] * b[0] + inverse[1][1] * b[1]),
    ];
    let delta_squared = a + 0.5 * (b[0] * offset[0] + b[1] * offset[1]);
    let trace = c[0][0] + c[1][1];
    let discriminant = ((c[0][0] - c[1][1]).powi(2) + 4.0 * c[0][1] * c[1][0])
        .max(0.0)
        .sqrt();
    let c_eigenvalues = [0.5 * (trace - discriminant), 0.5 * (trace + discriminant)];
    let fit_rms = (rows
        .iter()
        .map(|(features, value)| {
            let model: f64 = features
                .iter()
                .zip(solution.iter())
                .map(|(f, s)| f * s)
                .sum();
            (model - value).powi(2)
        })
        .sum::<f64>()
        / rows.len() as f64)
        .sqrt();
    Ok(InPlaneFit {
        a,
        b,
        c,
        delta_squared,
        offset,
        c_eigenvalues,
        fit_rms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_physical_rings_resolve_the_curvature_of_a_planted_cone() {
        let mut samples = vec![([1., 0., 0., 0., 0., 0.], 1e-4)];
        for radius in [1e-4, 2e-4] {
            for angle in 0..16 {
                let (sn, cs) = (std::f64::consts::TAU * angle as f64 / 16.).sin_cos();
                let (x, y) = (radius * cs, radius * sn);
                samples.push((
                    [1., x, y, x * x, 2. * x * y, y * y],
                    1e-4 + 0.4 * x * x + 0.1 * x * y + 0.7 * y * y,
                ));
            }
        }
        let fit = fit_in_plane(&samples).unwrap();
        let expected = [1e-4, 0., 0., 0.4, 0.05, 0.7];
        let observed = [
            fit.a,
            fit.b[0],
            fit.b[1],
            fit.c[0][0],
            fit.c[0][1],
            fit.c[1][1],
        ];
        let error = observed
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        println!(
            "MECI fit on 1e-4 and 2e-4 bohr rings, max coefficient error {error:.3e}, RMS {:.3e}",
            fit.fit_rms
        );
        assert!(error < 1e-10 && fit.fit_rms < 1e-16 && (fit.delta_squared - 1e-4).abs() < 1e-15);
    }

    /// The fit recovers a planted quadratic exactly (linear least squares on
    /// exact data), and `δ²`, `r*` are its true in-plane minimum: `ΔE²(r*) =
    /// δ²` and the model's gradient vanishes there.
    #[test]
    fn the_in_plane_fit_recovers_a_planted_minimum() {
        let (a0, b0, c0) = (2.0e-6, [3.0e-4, -1.0e-4], [[0.6, 0.1], [0.1, 0.3]]);
        let model = |r: [f64; 2]| -> f64 {
            a0 + b0[0] * r[0]
                + b0[1] * r[1]
                + c0[0][0] * r[0] * r[0]
                + 2.0 * c0[0][1] * r[0] * r[1]
                + c0[1][1] * r[1] * r[1]
        };
        let mut rows = vec![([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], model([0.0, 0.0]))];
        for radius in [0.01, 0.02] {
            for k in 0..8 {
                let theta = 2.0 * std::f64::consts::PI * k as f64 / 8.0;
                let r = [radius * theta.cos(), radius * theta.sin()];
                rows.push((
                    [1.0, r[0], r[1], r[0] * r[0], 2.0 * r[0] * r[1], r[1] * r[1]],
                    model(r),
                ));
            }
        }
        let fit = fit_in_plane(&rows).expect("fit");
        // Rescaling the length unit leaves the sampled gap values invariant.
        for scale in [1e-3, 1e-4, 1e3] {
            let scaled: Vec<_> = rows
                .iter()
                .map(|(features, y)| {
                    let mut f = *features;
                    for i in [1, 2] {
                        f[i] *= scale;
                    }
                    for i in [3, 4, 5] {
                        f[i] *= scale * scale;
                    }
                    (f, *y)
                })
                .collect();
            let scaled = fit_in_plane(&scaled).unwrap();
            assert!((scaled.delta_squared - fit.delta_squared).abs() < 1e-12);
            for i in 0..2 {
                assert!((scale * scaled.b[i] - fit.b[i]).abs() < 1e-10);
                assert!((scaled.offset[i] / scale - fit.offset[i]).abs() < 1e-10);
                for j in 0..2 {
                    assert!((scale * scale * scaled.c[i][j] - fit.c[i][j]).abs() < 1e-8);
                }
            }
        }
        let collinear: Vec<_> = (-5..=5)
            .map(|i| {
                let x = f64::from(i);
                ([1.0, x, x, x * x, 2.0 * x * x, x * x], 1.0)
            })
            .collect();
        assert!(fit_in_plane(&collinear).is_err());
        let at_minimum = model(fit.offset);
        let slope = [
            b0[0] + 2.0 * (c0[0][0] * fit.offset[0] + c0[0][1] * fit.offset[1]),
            b0[1] + 2.0 * (c0[1][0] * fit.offset[0] + c0[1][1] * fit.offset[1]),
        ];
        eprintln!(
            "MECI fit: a {:.3e} (planted {a0:.3e}), delta^2 {:.6e} vs model at r* {at_minimum:.6e}, \
             slope at r* {:.2e} {:.2e}, rms {:.2e}",
            fit.a, fit.delta_squared, slope[0], slope[1], fit.fit_rms
        );
        assert!((fit.a - a0).abs() <= 1.0e-12);
        assert!((fit.b[0] - b0[0]).abs() <= 1.0e-10 && (fit.b[1] - b0[1]).abs() <= 1.0e-10);
        assert!((fit.c[0][1] - c0[0][1]).abs() <= 1.0e-8);
        assert!((fit.delta_squared - at_minimum).abs() <= 1.0e-12);
        assert!(slope[0].abs() <= 1.0e-10 && slope[1].abs() <= 1.0e-10);
        assert!(fit.c_eigenvalues[0] > 0.0);
    }
}

#[cfg(test)]
mod termination_tests {
    use super::*;
    use crate::molecule::Atom;

    #[test]
    fn the_last_allowed_step_reports_the_convergence_of_the_returned_geometry() {
        let molecule = Molecule::new(
            vec![Atom {
                atomic_number: 2,
                position: [0.10, 0.0, 0.0],
            }],
            0,
        )
        .unwrap();
        let request = MeciRequest {
            gradient_tolerance: 1.0e-10,
            gap_tolerance: 1.0e-8,
            max_iterations: 1,
            ..MeciRequest::default()
        };
        for gap in [0.0, 0.03] {
            let result = penalty_meci_with_state_pair(&molecule, &request, |trial| {
                let x = trial.atoms()[0].position[0];
                let energy = 0.25 * x * x;
                let gradient = vec![0.5 * x, 0.0, 0.0];
                Ok((energy, energy + gap, gradient.clone(), gradient))
            })
            .unwrap();
            assert_eq!(result.iterations, 1);
            assert_eq!(result.history.len(), 2);
            assert!(result.history[0].3 > request.gradient_tolerance);
            assert!(result.molecule.atoms()[0].position[0].abs() < 1.0e-14);
            assert!(result.history[1].3 <= request.gradient_tolerance);
            assert!((result.gap - gap).abs() < 1.0e-14);
            assert_eq!(result.converged, gap == 0.0);
        }

        let stationary = penalty_meci_with_state_pair(&molecule, &request, |_| {
            Ok((0.0, 0.0, vec![0.0; 3], vec![0.0; 3]))
        })
        .unwrap();
        assert_eq!(stationary.iterations, 0);
        assert!(stationary.converged);
    }
}
