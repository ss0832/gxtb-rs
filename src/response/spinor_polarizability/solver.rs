// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The spinor response system `Λ − ωΔ_m` of theory (32.9), its MINRES solve
//! and the block-Davidson inertia probe of the resonance guard (§32.5).

use faer::{Mat, Side, c64};

use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedSccPotential;
use crate::matrix::Matrix;
use crate::response::solver::DenseField;
use crate::spin::noncollinear::{
    ComplexBlock, SpinBlockDensity, SpinBlockOperator, SpinorOrbitals,
};

use super::kernel::SpinorKernel;

fn mul(a: &Mat<c64>, b: &Mat<c64>) -> Result<Mat<c64>> {
    <c64 as DenseField>::dense_mul(a, b)
}

fn adjoint(a: &Mat<c64>) -> Mat<c64> {
    <c64 as DenseField>::dense_adjoint(a)
}

/// `Σ conj(a_i) b_i`.
pub(super) fn inner(a: &[c64], b: &[c64]) -> c64 {
    a.iter()
        .zip(b)
        .fold(c64::new(0.0, 0.0), |acc, (x, y)| acc + x.conj() * y)
}

/// `‖a‖₂`.
pub(super) fn norm(a: &[c64]) -> f64 {
    a.iter()
        .map(|x| x.re * x.re + x.im * x.im)
        .sum::<f64>()
        .sqrt()
}

/// A spinor AO matrix (`2n × 2n`, spin-major) as spin blocks.
pub(super) fn to_blocks(m: &Mat<c64>, n: usize) -> SpinBlockDensity {
    let block = |s: usize, t: usize| -> ComplexBlock {
        let mut re = Matrix::zeros(n, n);
        let mut im = Matrix::zeros(n, n);
        for mu in 0..n {
            for nu in 0..n {
                let value = m[(s * n + mu, t * n + nu)];
                re[(mu, nu)] = value.re;
                im[(mu, nu)] = value.im;
            }
        }
        ComplexBlock { re, im }
    };
    SpinBlockDensity {
        aa: block(0, 0),
        ab: block(0, 1),
        ba: block(1, 0),
        bb: block(1, 1),
    }
}

/// Spin blocks as one spinor AO matrix.
pub(super) fn from_blocks(op: &SpinBlockOperator) -> Mat<c64> {
    let n = op.aa.re.nrows();
    let blocks = [[&op.aa, &op.ab], [&op.ba, &op.bb]];
    Mat::from_fn(2 * n, 2 * n, |row, column| {
        let (s, mu) = (row / n, row % n);
        let (t, nu) = (column / n, column % n);
        let block = blocks[s][t];
        c64::new(block.re[(mu, nu)], block.im[(mu, nu)])
    })
}

/// The spinor response system of one reference: the orbitals split into
/// occupied and virtual columns, the gaps, and the MO maps of (32.6)–(32.9).
/// A vector is `(X; Y)` flattened, `X_ai` at `a·N + i`, `Y` after it.
pub(super) struct SpinorSystem {
    /// AO dimension `n` (the spinor dimension is `2n`).
    pub(super) nao: usize,
    pub(super) nocc: usize,
    pub(super) nvirt: usize,
    c_occ: Mat<c64>,
    c_virt: Mat<c64>,
    c_occ_adjoint: Mat<c64>,
    c_virt_adjoint: Mat<c64>,
    /// `Δ_ai = ε_a − ε_i`, `a·N + i`.
    pub(super) gaps: Vec<f64>,
}

impl SpinorSystem {
    pub(super) fn new(orbitals: &SpinorOrbitals, energies: &[f64]) -> Result<Self> {
        let dim = orbitals.re.nrows();
        if !dim.is_multiple_of(2) || orbitals.re.ncols() != dim || energies.len() != dim {
            return Err(GxtbError::DimensionMismatch {
                context: "spinor response orbitals".to_string(),
                expected: format!("{dim}x{dim} coefficients and {dim} levels"),
                actual: format!(
                    "{}x{} coefficients and {} levels",
                    orbitals.re.nrows(),
                    orbitals.re.ncols(),
                    energies.len()
                ),
            });
        }
        let occupied = orbitals.occupied.clone();
        let virtuals = orbitals.virtuals();
        if occupied.is_empty() || virtuals.is_empty() {
            return Err(GxtbError::InvalidInput(format!(
                "spinor response: {} occupied and {} virtual spinors; the response needs both",
                occupied.len(),
                virtuals.len()
            )));
        }
        let c = orbitals.to_complex();
        let columns = |set: &[usize]| Mat::from_fn(dim, set.len(), |row, k| c[(row, set[k])]);
        let c_occ = columns(&occupied);
        let c_virt = columns(&virtuals);
        let mut gaps = Vec::with_capacity(occupied.len() * virtuals.len());
        for &a in &virtuals {
            for &i in &occupied {
                gaps.push(energies[a] - energies[i]);
            }
        }
        Ok(Self {
            nao: dim / 2,
            nocc: occupied.len(),
            nvirt: virtuals.len(),
            c_occ_adjoint: adjoint(&c_occ),
            c_virt_adjoint: adjoint(&c_virt),
            c_occ,
            c_virt,
            gaps,
        })
    }

    /// The smallest gap `min Δ`.
    pub(super) fn min_gap(&self) -> f64 {
        self.gaps.iter().copied().fold(f64::INFINITY, f64::min)
    }

    /// `(A_vo ; (A_ov)ᵀ)` of a spinor AO operator in the MO frame, flattened.
    pub(super) fn project(&self, operator: &Mat<c64>) -> Result<Vec<c64>> {
        let vo = mul(&mul(&self.c_virt_adjoint, operator)?, &self.c_occ)?;
        let ov = mul(&mul(&self.c_occ_adjoint, operator)?, &self.c_virt)?;
        let half = self.nocc * self.nvirt;
        let mut out = vec![c64::new(0.0, 0.0); 2 * half];
        for a in 0..self.nvirt {
            for i in 0..self.nocc {
                out[a * self.nocc + i] = vo[(a, i)];
                out[half + a * self.nocc + i] = ov[(i, a)];
            }
        }
        Ok(out)
    }

    /// `δP_AO = C_V X C_O† + C_O Yᵀ C_V†` of a flattened `(X; Y)`.
    pub(super) fn density(&self, v: &[c64]) -> Result<Mat<c64>> {
        let half = self.nocc * self.nvirt;
        let x = Mat::from_fn(self.nvirt, self.nocc, |a, i| v[a * self.nocc + i]);
        let y_t = Mat::from_fn(self.nocc, self.nvirt, |i, a| v[half + a * self.nocc + i]);
        let mut out = mul(&mul(&self.c_virt, &x)?, &self.c_occ_adjoint)?;
        let second = mul(&mul(&self.c_occ, &y_t)?, &self.c_virt_adjoint)?;
        for row in 0..out.nrows() {
            for column in 0..out.ncols() {
                out[(row, column)] += second[(row, column)];
            }
        }
        Ok(out)
    }

    /// `K^ℂ_TD[M] = K_TD[H₁] + i K_TD[H₂]` (theory (32.8)) as a spinor AO
    /// matrix.
    pub(super) fn complex_kernel(
        &self,
        kernel: &SpinorKernel,
        potential: &GeneratedSccPotential,
        m: &Mat<c64>,
    ) -> Result<Mat<c64>> {
        let dim = m.nrows();
        let half_i = c64::new(0.0, -0.5);
        let h1 = Mat::from_fn(dim, dim, |r, c| (m[(r, c)] + m[(c, r)].conj()) * 0.5);
        let h2 = Mat::from_fn(dim, dim, |r, c| (m[(r, c)] - m[(c, r)].conj()) * half_i);
        let k1 = from_blocks(&kernel.apply(potential, &to_blocks(&h1, self.nao))?);
        let k2 = from_blocks(&kernel.apply(potential, &to_blocks(&h2, self.nao))?);
        let i = c64::new(0.0, 1.0);
        Ok(Mat::from_fn(dim, dim, |r, c| k1[(r, c)] + i * k2[(r, c)]))
    }

    /// `Λ v` (theory (32.9)).
    pub(super) fn lambda(
        &self,
        kernel: &SpinorKernel,
        potential: &GeneratedSccPotential,
        v: &[c64],
    ) -> Result<Vec<c64>> {
        let fock = self.complex_kernel(kernel, potential, &self.density(v)?)?;
        let mut out = self.project(&fock)?;
        let half = self.nocc * self.nvirt;
        for (index, gap) in self.gaps.iter().enumerate() {
            out[index] += v[index] * *gap;
            out[half + index] += v[half + index] * *gap;
        }
        Ok(out)
    }

    /// `(Λ − ωΔ_m) v`.
    pub(super) fn shifted(
        &self,
        kernel: &SpinorKernel,
        potential: &GeneratedSccPotential,
        omega: f64,
        v: &[c64],
    ) -> Result<Vec<c64>> {
        let mut out = self.lambda(kernel, potential, v)?;
        let half = self.nocc * self.nvirt;
        for index in 0..half {
            out[index] -= v[index] * omega;
            out[half + index] += v[half + index] * omega;
        }
        Ok(out)
    }

    /// The diagonal of `Λ − ωΔ_m` without the kernel: `(Δ − ω, Δ + ω)`.
    pub(super) fn diagonal(&self, omega: f64) -> Vec<f64> {
        let mut out: Vec<f64> = self.gaps.iter().map(|gap| gap - omega).collect();
        out.extend(self.gaps.iter().map(|gap| gap + omega));
        out
    }
}

/// What a Krylov solve did.
#[derive(Clone, Copy, Debug)]
pub(super) struct KrylovReport {
    pub(super) converged: bool,
    /// The TRUE relative residual `‖b − A x‖/‖b‖` at exit.
    pub(super) residual: f64,
    /// Operator applications.
    pub(super) iterations: usize,
}

/// Preconditioned MINRES (Paige–Saunders) for a Hermitian, possibly
/// INDEFINITE operator, with the SPD diagonal preconditioner `precondition`
/// (applied as its inverse). The Lanczos coefficients of a Hermitian operator
/// are real, so the Givens rotations are real and the vectors complex.
///
/// The inner loop stops on the preconditioned residual estimate; the TRUE
/// residual is then measured, and if it is above `tolerance` the solve is
/// restarted on the residual (at most four passes). Nothing is hidden: the
/// report carries the measured residual.
pub(super) fn minres(
    apply: &mut dyn FnMut(&[c64]) -> Result<Vec<c64>>,
    b: &[c64],
    precondition: &[f64],
    tolerance: f64,
    max_iterations: usize,
) -> Result<(Vec<c64>, KrylovReport)> {
    let n = b.len();
    if precondition.len() != n || precondition.iter().any(|d| !(*d > 0.0) || !d.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "MINRES needs a positive finite diagonal preconditioner of the system's size"
                .to_string(),
        ));
    }
    let b_norm = norm(b);
    let mut x = vec![c64::new(0.0, 0.0); n];
    if b_norm == 0.0 {
        return Ok((
            x,
            KrylovReport {
                converged: true,
                residual: 0.0,
                iterations: 0,
            },
        ));
    }
    let mut iterations = 0usize;
    let mut residual = b.to_vec();
    let mut relative = 1.0;
    for _pass in 0..4 {
        let (step, used) = minres_pass(
            apply,
            &residual,
            precondition,
            0.1 * tolerance * (b_norm / norm(&residual)),
            max_iterations.saturating_sub(iterations),
        )?;
        iterations += used;
        for (target, value) in x.iter_mut().zip(step.iter()) {
            *target += *value;
        }
        let ax = apply(&x)?;
        iterations += 1;
        residual = b.iter().zip(ax.iter()).map(|(bi, ai)| *bi - *ai).collect();
        relative = norm(&residual) / b_norm;
        if !relative.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "MINRES produced a non-finite residual ({relative}); refusing the solution"
            )));
        }
        if relative <= tolerance || iterations >= max_iterations {
            break;
        }
    }
    Ok((
        x,
        KrylovReport {
            converged: relative <= tolerance,
            residual: relative,
            iterations,
        },
    ))
}

/// One MINRES pass from `x = 0` on `A x = b`, stopping when the
/// preconditioned residual estimate falls below `relative_target` of its
/// start or the budget is spent.
fn minres_pass(
    apply: &mut dyn FnMut(&[c64]) -> Result<Vec<c64>>,
    b: &[c64],
    precondition: &[f64],
    relative_target: f64,
    budget: usize,
) -> Result<(Vec<c64>, usize)> {
    let n = b.len();
    let zero = c64::new(0.0, 0.0);
    let mut x = vec![zero; n];
    let solve_m = |r: &[c64]| -> Vec<c64> {
        r.iter()
            .zip(precondition)
            .map(|(value, d)| *value / *d)
            .collect()
    };
    let mut r1 = b.to_vec();
    let mut y = solve_m(&r1);
    let beta1 = inner(&r1, &y).re.max(0.0).sqrt();
    if beta1 == 0.0 {
        return Ok((x, 0));
    }
    let mut r2 = r1.clone();
    let mut oldb = 0.0f64;
    let mut beta = beta1;
    let mut dbar = 0.0f64;
    let mut epsln = 0.0f64;
    let mut phibar = beta1;
    let mut cs = -1.0f64;
    let mut sn = 0.0f64;
    let mut w = vec![zero; n];
    let mut w2 = vec![zero; n];
    let mut used = 0usize;
    while used < budget {
        let s = 1.0 / beta;
        let v: Vec<c64> = y.iter().map(|value| *value * s).collect();
        y = apply(&v)?;
        used += 1;
        if used >= 2 {
            let ratio = beta / oldb;
            for (target, value) in y.iter_mut().zip(r1.iter()) {
                *target -= *value * ratio;
            }
        }
        let alfa = inner(&v, &y).re;
        let ratio = alfa / beta;
        for (target, value) in y.iter_mut().zip(r2.iter()) {
            *target -= *value * ratio;
        }
        r1 = std::mem::replace(&mut r2, y);
        y = solve_m(&r2);
        oldb = beta;
        beta = inner(&r2, &y).re.max(0.0).sqrt();
        let oldeps = epsln;
        let delta = cs * dbar + sn * alfa;
        let gbar = sn * dbar - cs * alfa;
        epsln = sn * beta;
        dbar = -cs * beta;
        let gamma = gbar.hypot(beta);
        // A zero QR pivot ends this Krylov space. The outer solve checks
        // the true residual and can restart with a new direction.
        if gamma == 0.0 {
            break;
        }
        cs = gbar / gamma;
        sn = beta / gamma;
        let phi = cs * phibar;
        phibar *= sn;
        let w1 = std::mem::replace(&mut w2, w);
        w = (0..n)
            .map(|k| (v[k] - w1[k] * oldeps - w2[k] * delta) / gamma)
            .collect();
        for (target, value) in x.iter_mut().zip(w.iter()) {
            *target += *value * phi;
        }
        if phibar / beta1 <= relative_target || beta == 0.0 {
            break;
        }
    }
    Ok((x, used))
}

/// The lowest `count` eigenvalues of a Hermitian operator by block Davidson
/// with the diagonal preconditioner `(d − θ)⁻¹`. `guesses` enter the first
/// subspace before the unit vectors of the smallest diagonal entries (the
/// precession direction is NOT diagonal-dominant, theory §32.5, so its rigid
/// rotation vectors are passed here).
///
/// Returns the eigenvalues (ascending), whether every residual reached
/// `tolerance`, and the number of operator applications.
pub(super) fn lowest_eigenvalues(
    apply: &mut dyn FnMut(&[c64]) -> Result<Vec<c64>>,
    diagonal: &[f64],
    count: usize,
    guesses: &[Vec<c64>],
    tolerance: f64,
    max_iterations: usize,
) -> Result<(Vec<f64>, bool, usize)> {
    let n = diagonal.len();
    if count == 0 || count > n {
        return Err(GxtbError::InvalidInput(format!(
            "Davidson: {count} eigenvalues of a {n}-dimensional operator"
        )));
    }
    let max_subspace = (8 * count + 24).min(n);
    let mut basis: Vec<Vec<c64>> = Vec::new();
    let mut images: Vec<Vec<c64>> = Vec::new();
    let mut applications = 0usize;
    let push = |basis: &mut Vec<Vec<c64>>, mut candidate: Vec<c64>| -> Option<Vec<c64>> {
        for _ in 0..2 {
            for existing in basis.iter() {
                let overlap = inner(existing, &candidate);
                for (target, value) in candidate.iter_mut().zip(existing.iter()) {
                    *target -= *value * overlap;
                }
            }
        }
        let size = norm(&candidate);
        if size <= 1.0e-10 {
            return None;
        }
        let scaled: Vec<c64> = candidate.iter().map(|value| *value / size).collect();
        basis.push(scaled.clone());
        Some(scaled)
    };
    let mut fresh: Vec<Vec<c64>> = Vec::new();
    for guess in guesses {
        if let Some(vector) = push(&mut basis, guess.clone()) {
            fresh.push(vector);
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| {
        diagonal[*a]
            .partial_cmp(&diagonal[*b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let initial = (2 * count + 4).min(n);
    for &index in order.iter() {
        if basis.len() >= initial.max(guesses.len() + count) {
            break;
        }
        let mut unit = vec![c64::new(0.0, 0.0); n];
        unit[index] = c64::new(1.0, 0.0);
        if let Some(vector) = push(&mut basis, unit) {
            fresh.push(vector);
        }
    }
    let mut values = vec![f64::NAN; count];
    for _iteration in 0..max_iterations {
        for vector in fresh.drain(..) {
            images.push(apply(&vector)?);
            applications += 1;
        }
        let m = basis.len();
        let mut projected = Mat::<c64>::zeros(m, m);
        for i in 0..m {
            for j in 0..m {
                projected[(i, j)] = inner(&basis[i], &images[j]);
            }
        }
        for i in 0..m {
            projected[(i, i)] = c64::new(projected[(i, i)].re, 0.0);
            for j in (i + 1)..m {
                let average = (projected[(i, j)] + projected[(j, i)].conj()) * 0.5;
                projected[(i, j)] = average;
                projected[(j, i)] = average.conj();
            }
        }
        let eigen = projected.self_adjoint_eigen(Side::Lower).map_err(|error| {
            GxtbError::InvalidInput(format!(
                "Davidson subspace diagonalization failed: {error:?}"
            ))
        })?;
        let mut ritz: Vec<(f64, usize)> = (0..m).map(|k| (eigen.S()[k].re, k)).collect();
        ritz.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let vectors = eigen.U();
        let mut converged = true;
        let mut corrections: Vec<Vec<c64>> = Vec::new();
        let mut ritz_vectors: Vec<Vec<c64>> = Vec::new();
        for (slot, &(theta, column)) in ritz.iter().take(count).enumerate() {
            values[slot] = theta;
            let mut u = vec![c64::new(0.0, 0.0); n];
            let mut au = vec![c64::new(0.0, 0.0); n];
            for k in 0..m {
                let coefficient = vectors[(k, column)];
                for index in 0..n {
                    u[index] += basis[k][index] * coefficient;
                    au[index] += images[k][index] * coefficient;
                }
            }
            let r: Vec<c64> = (0..n).map(|index| au[index] - u[index] * theta).collect();
            if norm(&r) > tolerance {
                converged = false;
                let correction: Vec<c64> = (0..n)
                    .map(|index| {
                        let mut denominator = diagonal[index] - theta;
                        if denominator.abs() < 1.0e-6 {
                            denominator = 1.0e-6_f64.copysign(denominator);
                        }
                        r[index] / denominator
                    })
                    .collect();
                corrections.push(correction);
            }
            ritz_vectors.push(u);
        }
        if converged {
            return Ok((values, true, applications));
        }
        if basis.len() + corrections.len() > max_subspace {
            // Restart on the current Ritz vectors (their images are
            // recomputed: the restart must not carry stale products).
            basis.clear();
            images.clear();
            for vector in ritz_vectors {
                if let Some(v) = push(&mut basis, vector) {
                    fresh.push(v);
                }
            }
        }
        for correction in corrections {
            if let Some(vector) = push(&mut basis, correction) {
                fresh.push(vector);
            }
        }
        if fresh.is_empty() {
            return Ok((values, false, applications));
        }
    }
    Ok((values, false, applications))
}
