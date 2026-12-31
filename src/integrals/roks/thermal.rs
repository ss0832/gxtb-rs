// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The coupled orbital and occupation problem of the restricted Mermin
//! functional (theory §31.10a): its linear response, and the Newton step the
//! smeared ROKS iteration takes on it.

use super::*;

/// The coupled rotation/occupation response of a smeared reference:
///
/// ```text
///   [ H_tt      H_tφ          ] [ t ]   [ rhs_t        ]
///   [ H_φt   kT/f(1−f) + H_φφ ] [ φ ] = [ rhs_φ + δμ^σ ],   Σ_p φ^σ_p = 0
/// ```
///
/// solved in `y = φ/w`, `w = √(f(1−f)/kT)`, where the entropy diagonal is the
/// identity (a full or empty orbital has `w = 0` and decouples), on the
/// complement of the two number directions `w^σ`. At a minimum of the
/// restricted Mermin functional the projected operator is positive definite.
pub(crate) struct ThermalResponse {
    weights: [Vec<f64>; 2],
    /// `w^σ/‖w^σ‖`, or zero when a channel has no fractional orbital.
    number: [Vec<f64>; 2],
    pairs: usize,
}

impl ThermalResponse {
    pub(crate) fn new(f: &[Vec<f64>; 2], kt: f64, pairs: usize) -> Self {
        let weights = f.each_ref().map(|occupations| {
            occupations
                .iter()
                .map(|&x| (x * (1.0 - x) / kt).max(0.0).sqrt())
                .collect::<Vec<f64>>()
        });
        let number = weights.each_ref().map(|w| {
            let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            w.iter()
                .map(|x| if norm > 0.0 { x / norm } else { 0.0 })
                .collect()
        });
        Self {
            weights,
            number,
            pairs,
        }
    }

    fn project(&self, vector: &mut [f64]) {
        let n = self.number[0].len();
        for (s, direction) in self.number.iter().enumerate() {
            let slice = &mut vector[self.pairs + s * n..self.pairs + (s + 1) * n];
            let amplitude: f64 = slice.iter().zip(direction).map(|(a, b)| a * b).sum();
            for (value, d) in slice.iter_mut().zip(direction) {
                *value -= amplitude * d;
            }
        }
    }

    fn occupations(&self, vector: &[f64]) -> [Vec<f64>; 2] {
        let n = self.number[0].len();
        std::array::from_fn(|s| {
            vector[self.pairs + s * n..self.pairs + (s + 1) * n]
                .iter()
                .zip(&self.weights[s])
                .map(|(y, w)| y * w)
                .collect()
        })
    }

    fn pack(&self, rotation: &[f64], levels: &[Vec<f64>; 2]) -> Vec<f64> {
        let mut out = rotation.to_vec();
        for (level, w) in levels.iter().zip(&self.weights) {
            out.extend(level.iter().zip(w).map(|(e, w)| e * w));
        }
        out
    }

    /// `joint` is the second variation without the entropy diagonal. Returns
    /// `(t, φ)` and the largest residual of the scaled system.
    pub(crate) fn solve(
        &self,
        joint: &mut impl FnMut(&[f64], [&[f64]; 2]) -> Result<(Vec<f64>, [Vec<f64>; 2])>,
        rotation_diagonal: &[f64],
        rotation: &[f64],
        levels: &[Vec<f64>; 2],
        tolerance: f64,
    ) -> Result<(Vec<f64>, [Vec<f64>; 2], f64)> {
        let mut b = self.pack(rotation, levels);
        self.project(&mut b);
        let mut diagonal = rotation_diagonal.to_vec();
        diagonal.resize(b.len(), 1.0);
        let mut apply = |x: &[f64]| -> Result<Vec<f64>> {
            let phi = self.occupations(x);
            let (g, e) = joint(&x[..self.pairs], [&phi[0], &phi[1]])?;
            let mut out = self.pack(&g, &e);
            for (value, y) in out[self.pairs..].iter_mut().zip(&x[self.pairs..]) {
                *value += y;
            }
            self.project(&mut out);
            Ok(out)
        };
        let (x, _, _) = pcg(
            &mut apply,
            &|v: &mut [f64]| self.project(v),
            &diagonal,
            &b,
            tolerance,
            "ROKS orbital and occupation response",
        )?;
        let residual = apply(&x)?
            .iter()
            .zip(&b)
            .fold(0.0_f64, |m, (a, r)| m.max((a - r).abs()));
        let phi = self.occupations(&x);
        Ok((x[..self.pairs].to_vec(), phi, residual))
    }
}

/// Diagonally preconditioned CG on the range of the projector `project`,
/// which `b` and the operator's images already lie in.
pub(crate) fn pcg(
    apply: &mut impl FnMut(&[f64]) -> Result<Vec<f64>>,
    project: &impl Fn(&mut [f64]),
    diagonal: &[f64],
    b: &[f64],
    tolerance: f64,
    label: &str,
) -> Result<(Vec<f64>, usize, f64)> {
    let scale = b.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1.0e-300);
    let dot = |a: &[f64], c: &[f64]| a.iter().zip(c).map(|(x, y)| x * y).sum::<f64>();
    let precondition = |r: &[f64]| -> Vec<f64> {
        let mut z: Vec<f64> = r.iter().zip(diagonal).map(|(v, d)| v / d).collect();
        project(&mut z);
        z
    };
    let mut x = vec![0.0; b.len()];
    if b.iter().all(|v| *v == 0.0) {
        return Ok((x, 0, 0.0));
    }
    let mut r = b.to_vec();
    let mut z = precondition(&r);
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    for iteration in 1..=500 {
        let hp = apply(&p)?;
        let curvature = dot(&p, &hp);
        if !(curvature > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "{label}: the ROKS Hessian has a non-positive curvature {curvature:.3e} (the \
                 reference is not a minimum over the orbital rotations)"
            )));
        }
        let alpha = rz / curvature;
        for k in 0..x.len() {
            x[k] += alpha * p[k];
            r[k] -= alpha * hp[k];
        }
        let residual = r.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if residual <= tolerance * scale {
            return Ok((x, iteration, residual));
        }
        z = precondition(&r);
        let rz_next = dot(&r, &z);
        let beta = rz_next / rz;
        rz = rz_next;
        for k in 0..p.len() {
            p[k] = z[k] + beta * p[k];
        }
    }
    Err(GxtbError::InvalidInput(format!(
        "{label}: PCG on the ROKS Hessian did not converge in 500 iterations"
    )))
}

/// The occupations' auxiliary levels of a smeared iteration: `f^σ` is the Fermi
/// filling of `levels[σ]`, which equals that of `diag F̃^σ` at the solution.
pub(super) struct ThermalNewton {
    kt: f64,
    electrons: [usize; 2],
    levels: [Vec<f64>; 2],
    trust: f64,
}

fn filling(levels: &[f64], electrons: usize, kt: f64) -> Vec<f64> {
    let mut order: Vec<usize> = (0..levels.len()).collect();
    order.sort_by(|&a, &b| levels[a].total_cmp(&levels[b]));
    let sorted: Vec<f64> = order.iter().map(|&p| levels[p]).collect();
    let filled = crate::scf::fermi_occupations(&sorted, electrons as f64, kt);
    let mut out = vec![0.0; levels.len()];
    for (k, &p) in order.iter().enumerate() {
        out[p] = filled[k];
    }
    out
}

fn diagonal_of(matrix: &Matrix) -> Vec<f64> {
    (0..matrix.nrows()).map(|p| matrix[(p, p)]).collect()
}

/// The space of a step: rotations `t` and level shifts `η^σ` (the levels move
/// by `−η`, the occupations by `w²η`), with the inner product
/// `t·t' + Σ w² η η'` and the shifts orthogonal to a uniform one.
///
/// Working in `η` rather than in `y = wη` keeps the level of a nearly full or
/// empty orbital defined without a division by its vanishing Fermi slope.
struct StepSpace {
    /// One for a rotation, `w² = f(1−f)/kT` for a level of either channel.
    weights: Vec<f64>,
    pairs: usize,
    n: usize,
}

impl StepSpace {
    fn dot(&self, a: &[f64], b: &[f64]) -> f64 {
        crate::integrals::direct_minimization::weighted_dot(&self.weights, a, b)
    }

    fn slopes(&self, s: usize) -> &[f64] {
        &self.weights[self.pairs + s * self.n..self.pairs + (s + 1) * self.n]
    }

    /// Remove the uniform shift of each channel (it changes no occupation).
    fn center(&self, vector: &mut [f64]) {
        for s in 0..2 {
            let slopes = self.slopes(s);
            let shifts = &mut vector[self.pairs + s * self.n..self.pairs + (s + 1) * self.n];
            let total: f64 = slopes.iter().sum();
            if total > 1.0e-14 {
                let mean = shifts.iter().zip(slopes).map(|(x, w)| x * w).sum::<f64>() / total;
                shifts.iter_mut().for_each(|x| *x -= mean);
            }
        }
    }
}

impl ThermalNewton {
    /// Start from the filling of the point's own diagonal Focks.
    pub(super) fn start(
        model: &mut RoksModel<'_>,
        point: RoksPoint,
        kt: f64,
        electrons: [usize; 2],
    ) -> Result<(Self, RoksPoint)> {
        let levels = [
            diagonal_of(&point.mo_focks[0]),
            diagonal_of(&point.mo_focks[1]),
        ];
        let this = Self {
            kt,
            electrons,
            levels,
            trust: 0.2,
        };
        let [alpha, beta] = this.occupations(&this.levels);
        model.set_occupations(alpha, beta);
        let point = model.point(point.coefficients)?;
        Ok((this, point))
    }

    fn occupations(&self, levels: &[Vec<f64>; 2]) -> [Vec<f64>; 2] {
        std::array::from_fn(|s| filling(&levels[s], self.electrons[s], self.kt))
    }

    fn free_energy(&self, model: &RoksModel<'_>, point: &RoksPoint) -> f64 {
        point.energy
            + crate::scf::electronic_entropy(&model.f_alpha, self.kt)
            + crate::scf::electronic_entropy(&model.f_beta, self.kt)
    }

    /// The space at the model's occupations and the free energy's gradient
    /// `(g, diag F̃ − levels)` in it.
    fn gradient(&self, model: &RoksModel<'_>, point: &RoksPoint) -> (StepSpace, Vec<f64>) {
        let space = StepSpace {
            weights: std::iter::repeat_n(1.0, model.pairs.len())
                .chain(
                    model
                        .f_alpha
                        .iter()
                        .chain(&model.f_beta)
                        .map(|f| (f * (1.0 - f) / self.kt).max(0.0)),
                )
                .collect(),
            pairs: model.pairs.len(),
            n: point.coefficients.nrows(),
        };
        let mut gradient = model.gradient(point);
        for (fock, levels) in point.mo_focks.iter().zip(&self.levels) {
            gradient.extend(diagonal_of(fock).iter().zip(levels).map(|(f, e)| f - e));
        }
        space.center(&mut gradient);
        (space, gradient)
    }

    /// One trust-region Newton step on the coupled problem. The levels move to
    /// the first-order prediction of `diag F̃` at the new point, so no inverse
    /// of the Fermi slope is formed. `None`, with the model unchanged, when no
    /// step lowers the free energy (or, below its rounding, the residual).
    pub(super) fn step(
        &mut self,
        model: &mut RoksModel<'_>,
        point: &RoksPoint,
    ) -> Result<Option<RoksPoint>> {
        let old = [model.f_alpha.clone(), model.f_beta.clone()];
        let base = self.levels.clone();
        let (space, gradient) = self.gradient(model, point);
        let size = space.dot(&gradient, &gradient).sqrt();
        let kernel = crate::integrals::direct_minimization::kernel_at(
            model.potential,
            &[point.densities[0].clone(), point.densities[1].clone()],
        )?;
        let diagonal: Vec<f64> = model
            .diagonal(point)
            .into_iter()
            .chain(std::iter::repeat_n(1.0, 2 * space.n))
            .collect();
        let free = self.free_energy(model, point);
        let noise = 64.0 * f64::EPSILON * free.abs().max(1.0);
        let n = space.n;
        let channel =
            |v: &[f64], s: usize| v[space.pairs + s * n..space.pairs + (s + 1) * n].to_vec();
        for _ in 0..10 {
            let (step, image) = crate::integrals::direct_minimization::weighted_newton_step(
                &gradient,
                &diagonal,
                &space.weights,
                self.trust,
                |x: &[f64]| {
                    let phi: [Vec<f64>; 2] = std::array::from_fn(|s| {
                        channel(x, s)
                            .iter()
                            .zip(space.slopes(s))
                            .map(|(eta, w)| eta * w)
                            .collect()
                    });
                    let (mut out, levels) = model.joint_action(
                        point,
                        &kernel,
                        &x[..space.pairs],
                        [&phi[0], &phi[1]],
                    )?;
                    out.extend(levels.iter().flatten());
                    for (value, eta) in out[space.pairs..].iter_mut().zip(&x[space.pairs..]) {
                        *value += eta;
                    }
                    space.center(&mut out);
                    Ok(out)
                },
            )?;
            let predicted = space.dot(&gradient, &step) + 0.5 * space.dot(&step, &image);
            let length = space.dot(&step, &step).sqrt();
            let turn = crate::integrals::direct_minimization::orthogonal_exponential(
                &model.generator(point, &step[..space.pairs])?,
            )?;
            self.levels = std::array::from_fn(|s| {
                base[s]
                    .iter()
                    .zip(channel(&step, s))
                    .map(|(e, eta)| e - eta)
                    .collect()
            });
            let [alpha, beta] = self.occupations(&self.levels);
            model.set_occupations(alpha, beta);
            let trial = model.point(point.coefficients.mul(&turn)?)?;
            let actual = self.free_energy(model, &trial) - free;
            if predicted.abs() <= noise {
                // The energy no longer resolves the step: the residual decides.
                let (space, gradient) = self.gradient(model, &trial);
                if space.dot(&gradient, &gradient).sqrt() < size {
                    if length >= 0.99 * self.trust {
                        self.trust = (4.0 * self.trust).min(ROKS_MAX_TRUST);
                    }
                    return Ok(Some(trial));
                }
            } else if actual.is_finite() && actual <= noise {
                let ratio = actual / predicted;
                if ratio < 0.25 {
                    self.trust = 0.25 * length;
                } else if ratio > 0.75 && length >= 0.99 * self.trust {
                    self.trust = (2.0 * self.trust).min(ROKS_MAX_TRUST);
                }
                return Ok(Some(trial));
            }
            self.trust = 0.25 * length;
            model.set_occupations(old[0].clone(), old[1].clone());
            if self.trust < 1.0e-12 {
                break;
            }
        }
        self.levels = base;
        let [alpha, beta] = old;
        model.set_occupations(alpha, beta);
        Ok(None)
    }
}
