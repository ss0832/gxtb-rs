// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Trust-region Newton minimization of the zero-temperature spinor energy.
//!
//! The variables are the complex occupied–virtual rotations `X` of the current
//! determinant, `O(X) = (O + V X)(1 + X†X)^{-1/2}`, for which
//!
//! ```text
//!   E(X) = E + 2 Re⟨F_vo, X⟩ + Re⟨X, ΔX + K[V X O† + h.c.]_vo⟩ + O(X³)
//! ```
//!
//! with `K` the exact covariant density kernel. The step is the truncated
//! conjugate-gradient solution inside the trust region that the collinear
//! second-order SCF uses. It lowers the energy at every accepted iteration, so
//! it converges where the fixed-point iteration oscillates between competing
//! spin textures or crawls along a soft spin rotation.

use faer::{Mat, Side, c64};

use super::{
    ComplexBlock, NoncollinearScfInput, SpinBlockDensity, SpinBlockOperator, SpinorFunctional,
    SpinorOccupation, add_external_field, bloch::BlochPencil, core_energy, external_field_energy,
    fill_thermal_spinors, functional_focks, spinor_eigen,
};
use crate::calculator::ElectronicState;
use crate::error::{GxtbError, Result};
use crate::integrals::direct_minimization::{weighted_dot, weighted_newton_step};
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions};
use crate::matrix::Matrix;
use crate::response::solver::DenseField;
use crate::response::spinor_polarizability::SpinorKernel;

/// Largest trust radius of a step, in the norm of the packed `X`.
const MAX_TRUST: f64 = 0.7;

/// What the exact kernel reads beside the density.
pub(crate) struct SecondOrderReference<'a> {
    /// A generated state of the same geometry: its density-independent tables.
    pub(crate) state: &'a ElectronicState,
    /// The options that state was generated with.
    pub(crate) options: &'a GeneratedScfOptions,
}

/// The end of a minimization.
pub(super) struct SecondOrderResult {
    pub(super) density: SpinBlockDensity,
    pub(super) iterations: usize,
}

/// What an evaluation reads.
pub(super) struct Problem<'a, 'b> {
    pub(super) input: &'a NoncollinearScfInput,
    pub(super) potential: &'a mut GeneratedSccPotential,
    pub(super) external: Option<&'a SpinBlockOperator>,
    pub(super) reference: &'a SecondOrderReference<'b>,
    /// The torus whose translations every density keeps.
    pub(super) grid: Option<&'a BlochPencil>,
    pub(super) kt: f64,
}

impl Problem<'_, '_> {
    /// The (free of entropy) electronic energy and the Fock of a density.
    fn fock(&mut self, density: &SpinBlockDensity) -> Result<(Mat<c64>, f64)> {
        let terms = functional_focks(
            self.potential,
            density,
            Some(&self.input.h_core),
            self.input.route,
            SpinorFunctional::Covariant,
        )?;
        let mut fock = terms.fock;
        let mut energy = core_energy(density, &self.input.h_core)? + terms.energy;
        if let Some(field) = self.external {
            add_external_field(&mut fock, field)?;
            energy += external_field_energy(density, field)?;
        }
        Ok((operator_matrix(&fock), energy))
    }

    fn kernel(&mut self, density: &SpinBlockDensity) -> Result<SpinorKernel> {
        SpinorKernel::covariant(
            self.potential,
            self.reference.options,
            self.reference.state,
            density,
        )
    }

    fn average(&self, matrix: Mat<c64>) -> Mat<c64> {
        match self.grid {
            Some(grid) => density_matrix(&grid.translation_average(&density_blocks(&matrix))),
            None => matrix,
        }
    }
}

/// A point of the minimization and the local model of the (free) energy in its
/// own packed step variables, with the inner product `Σ w a b`.
trait LocalModel: Sized {
    fn energy(&self) -> f64;
    fn density(&self) -> &SpinBlockDensity;
    fn gradient(&self) -> &[f64];
    fn weights(&self) -> &[f64];
    /// Positive diagonal preconditioner.
    fn diagonal(&self) -> &[f64];
    /// Largest entry of the Fock residual that the caller's tolerance is on.
    fn residual(&self) -> f64;
    fn curvature(
        &self,
        problem: &Problem<'_, '_>,
        kernel: &SpinorKernel,
        p: &[f64],
    ) -> Result<Vec<f64>>;
    fn moved(&self, problem: &mut Problem<'_, '_>, step: &[f64]) -> Result<Self>;
    /// The translation-invariant part of a step.
    fn invariant(&self, problem: &Problem<'_, '_>, step: Vec<f64>) -> Result<Vec<f64>>;

    fn size(&self) -> f64 {
        weighted_dot(self.weights(), self.gradient(), self.gradient()).sqrt()
    }
}

/// Minimize from `density` (its natural orbitals at zero temperature, the
/// filling of its Fock at a finite one) until the residual falls below
/// `tolerance` or `max_iterations` steps are taken. An unconverged end point
/// is returned as well: it has the lowest energy reached.
pub(super) fn minimize(
    problem: &mut Problem<'_, '_>,
    density: &SpinBlockDensity,
    tolerance: f64,
    max_iterations: usize,
) -> Result<SecondOrderResult> {
    if problem.kt > 0.0 {
        let point = ThermalPoint::from_density(problem, density)?;
        descend(problem, point, tolerance, max_iterations)
    } else {
        let point = Determinant::from_density(problem, density)?;
        descend(problem, point, tolerance, max_iterations)
    }
}

/// The lowest curvature at a stationary density and, when it is below
/// `−threshold`, a lower density reached along its direction.
pub(super) struct StabilityCheck {
    pub(super) lowest_curvature: f64,
    pub(super) lower: Option<SpinBlockDensity>,
}

pub(super) fn check_stability(
    problem: &mut Problem<'_, '_>,
    density: &SpinBlockDensity,
    threshold: f64,
) -> Result<StabilityCheck> {
    if problem.kt > 0.0 {
        let point = ThermalPoint::from_density(problem, density)?;
        probe(problem, &point, threshold)
    } else {
        let point = Determinant::from_density(problem, density)?;
        probe(problem, &point, threshold)
    }
}

fn probe<P: LocalModel>(
    problem: &mut Problem<'_, '_>,
    point: &P,
    threshold: f64,
) -> Result<StabilityCheck> {
    let (lowest_curvature, direction) = lowest_mode(problem, point, threshold)?;
    let mut best: Option<P> = None;
    if lowest_curvature < -threshold {
        for amplitude in [0.15, -0.15, 0.4, -0.4] {
            let step: Vec<f64> = direction.iter().map(|x| amplitude * x).collect();
            let trial = point.moved(problem, &step)?;
            if trial.energy() < best.as_ref().map_or(point.energy(), P::energy) {
                best = Some(trial);
            }
        }
    }
    Ok(StabilityCheck {
        lowest_curvature,
        lower: best.map(|point| point.density().clone()),
    })
}

/// Davidson iteration for the lowest eigenpair of the local model, started
/// from the softest single excitations and three random vectors (a start of
/// one symmetry only never leaves it). It stops early once the Ritz value is
/// below `−threshold`: any such vector is a descent direction.
fn lowest_mode<P: LocalModel>(
    problem: &mut Problem<'_, '_>,
    point: &P,
    threshold: f64,
) -> Result<(f64, Vec<f64>)> {
    const ROOTS: usize = 3;
    let kernel = problem.kernel(point.density())?;
    let weights = point.weights();
    let size = weights.len();
    let dot = |a: &[f64], b: &[f64]| weighted_dot(weights, a, b);
    let mut soft: Vec<usize> = (0..size).filter(|&k| weights[k] > 1.0e-8).collect();
    soft.sort_by(|&a, &b| point.diagonal()[a].total_cmp(&point.diagonal()[b]));
    let mut starts: Vec<Vec<f64>> = soft
        .iter()
        .take(4)
        .map(|&k| {
            let mut unit = vec![0.0; size];
            unit[k] = 1.0;
            unit
        })
        .collect();
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    for _ in 0..3 {
        starts.push(
            point
                .diagonal()
                .iter()
                .map(|d| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    ((seed >> 11) as f64 / (1_u64 << 53) as f64 - 0.5) / d
                })
                .collect(),
        );
    }
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut images: Vec<Vec<f64>> = Vec::new();
    let mut result = (f64::INFINITY, vec![0.0; size]);
    for _ in 0..40 {
        let before = basis.len();
        for start in starts.drain(..) {
            let mut vector = point.invariant(problem, start)?;
            let original = dot(&vector, &vector).sqrt();
            for _ in 0..2 {
                for b in &basis {
                    let overlap = dot(b, &vector);
                    for (v, b) in vector.iter_mut().zip(b) {
                        *v -= overlap * b;
                    }
                }
            }
            let norm = dot(&vector, &vector).sqrt();
            if norm > 1.0e-6 * original && norm > 1.0e-14 {
                vector.iter_mut().for_each(|v| *v /= norm);
                images.push(point.curvature(problem, &kernel, &vector)?);
                basis.push(vector);
            }
        }
        if basis.is_empty() || basis.len() == before {
            break;
        }
        let (values, vectors) =
            hermitian_eigen(&Mat::from_fn(basis.len(), basis.len(), |i, j| {
                c64::new(dot(&basis[i], &images[j]), 0.0)
            }))?;
        let combine = |vectors_of: &[Vec<f64>], root: usize| {
            let mut out = vec![0.0; size];
            for (k, vector) in vectors_of.iter().enumerate() {
                for (o, v) in out.iter_mut().zip(vector) {
                    *o += vectors[(k, root)].re * v;
                }
            }
            out
        };
        let mut largest = 0.0_f64;
        for root in 0..ROOTS.min(basis.len()) {
            let vector = combine(&basis, root);
            let mut residual = combine(&images, root);
            for (r, v) in residual.iter_mut().zip(&vector) {
                *r -= values[root] * v;
            }
            if root == 0 {
                result = (values[0], vector);
            }
            let error = dot(&residual, &residual).sqrt();
            largest = largest.max(error);
            if error > 1.0e-4 {
                for (r, d) in residual.iter_mut().zip(point.diagonal()) {
                    let gap = d - values[root];
                    *r /= if gap.abs() < 0.02 {
                        0.02_f64.copysign(gap)
                    } else {
                        gap
                    };
                }
                starts.push(residual);
            }
        }
        if values[0] < -10.0 * threshold || largest <= 1.0e-4 {
            break;
        }
    }
    Ok(result)
}

fn descend<P: LocalModel>(
    problem: &mut Problem<'_, '_>,
    mut point: P,
    tolerance: f64,
    max_iterations: usize,
) -> Result<SecondOrderResult> {
    let mut trust = 0.4_f64;
    let mut iterations = 0;
    while iterations < max_iterations && point.residual() > tolerance {
        iterations += 1;
        let kernel = problem.kernel(point.density())?;
        let mut accepted = None;
        for _ in 0..10 {
            let (step, image) = weighted_newton_step(
                point.gradient(),
                point.diagonal(),
                point.weights(),
                trust,
                |p| point.curvature(problem, &kernel, p),
            )?;
            let dot = |a: &[f64], b: &[f64]| weighted_dot(point.weights(), a, b);
            let predicted = dot(point.gradient(), &step) + 0.5 * dot(&step, &image);
            let length = dot(&step, &step).sqrt();
            let trial = point.moved(problem, &step)?;
            let actual = trial.energy() - point.energy();
            let noise = 64.0 * f64::EPSILON * point.energy().abs().max(1.0);
            if predicted.abs() <= noise {
                // The energy no longer resolves the step: the residual decides.
                if trial.size() < point.size() {
                    if length >= 0.99 * trust {
                        trust = (4.0 * trust).min(MAX_TRUST);
                    }
                    accepted = Some(trial);
                    break;
                }
            } else if actual.is_finite() && actual <= noise {
                let ratio = actual / predicted;
                if ratio < 0.25 {
                    trust = 0.25 * length;
                } else if ratio > 0.75 && length >= 0.99 * trust {
                    trust = (2.0 * trust).min(MAX_TRUST);
                }
                accepted = Some(trial);
                break;
            }
            trust = 0.25 * length;
            if trust < 1.0e-12 {
                break;
            }
        }
        match accepted {
            Some(next) => point = next,
            // Rounding-level stagnation: the caller's fixed-point test judges it.
            None => break,
        }
    }
    Ok(SecondOrderResult {
        density: point.density().clone(),
        iterations,
    })
}

/// A Mermin state: the occupations are the Fermi filling of an auxiliary
/// Hermitian `H`, equal to the Fock at the solution. With `η = −δH` in the
/// eigenbasis of `H`,
///
/// ```text
///   δP = R∘η,   R_pq = −(f_p − f_q)/(ε_p − ε_q),   R_pp = f_p(1−f_p)/kT
///   δA = ⟨F − H, η⟩_R,     δ²A = ⟨η, η + K[R∘η]⟩_R,    ⟨a,b⟩_R = Re tr a†(R∘b)
/// ```
///
/// so the Newton step moves `H` to the first-order prediction of the Fock, and
/// rotations and occupations are one Hermitian unknown with a unit entropy and
/// gap diagonal. A uniform shift of `H` changes nothing and is projected out.
struct ThermalPoint {
    orbitals: Mat<c64>,
    levels: Vec<f64>,
    weights: Vec<f64>,
    diagonal: Vec<f64>,
    gradient: Vec<f64>,
    residual: f64,
    density: SpinBlockDensity,
    free_energy: f64,
}

impl ThermalPoint {
    fn from_density(problem: &mut Problem<'_, '_>, density: &SpinBlockDensity) -> Result<Self> {
        let (fock, _) = problem.fock(density)?;
        let solution = spinor_eigen(
            &operator_blocks(&fock),
            &problem.input.overlap,
            problem.input.occupation,
        )?;
        Self::new(problem, solution.orbitals.to_complex(), solution.energies)
    }

    fn new(problem: &mut Problem<'_, '_>, orbitals: Mat<c64>, levels: Vec<f64>) -> Result<Self> {
        let n = levels.len();
        let kt = problem.kt;
        let filling = fill_thermal_spinors(&levels, problem.input.occupation.electrons(), kt)?;
        let f = &filling.occupations;
        let scaled = Mat::from_fn(n, n, |i, j| orbitals[(i, j)] * f[j]);
        let mut density = density_blocks(&mul(&scaled, &adjoint(&orbitals))?);
        density.hermitize();
        let (fock, energy) = problem.fock(&density)?;
        let mut mo = mul(&mul(&adjoint(&orbitals), &fock)?, &orbitals)?;
        for p in 0..n {
            mo[(p, p)] -= c64::new(levels[p], 0.0);
        }
        let mut weights = Vec::with_capacity(2 * n * n);
        for p in 0..n {
            for q in 0..n {
                let gap = levels[q] - levels[p];
                let slope = |x: f64| (x * (1.0 - x) / kt).max(0.0);
                let r = if gap.abs() < 1.0e-5 * kt {
                    slope(0.5 * (f[p] + f[q]))
                } else {
                    ((f[p] - f[q]) / gap).max(0.0)
                };
                weights.extend([r; 2]);
            }
        }
        let mut point = Self {
            residual: 0.0,
            free_energy: energy + filling.negative_entropy_hartree,
            diagonal: vec![1.0; weights.len()],
            gradient: Vec::new(),
            orbitals,
            levels,
            weights,
            density,
        };
        let mut gradient = pack(&mo);
        point.center(&mut gradient);
        // In the occupation change the residual drives, like the zero-kT |F_vo|.
        point.residual = gradient
            .iter()
            .zip(&point.weights)
            .fold(0.0_f64, |m, (g, w)| m.max((g * w * kt.max(0.1)).abs()));
        point.gradient = gradient;
        Ok(point)
    }

    fn center(&self, vector: &mut [f64]) {
        let n = self.levels.len();
        let diagonal = |p: usize| 2 * (p * n + p);
        let total: f64 = (0..n).map(|p| self.weights[diagonal(p)]).sum();
        if total > 1.0e-14 {
            let mean = (0..n)
                .map(|p| self.weights[diagonal(p)] * vector[diagonal(p)])
                .sum::<f64>()
                / total;
            (0..n).for_each(|p| vector[diagonal(p)] -= mean);
        }
    }
}

/// Row-major (re, im) pairs of the Hermitian part of a square matrix.
fn pack(matrix: &Mat<c64>) -> Vec<f64> {
    let n = matrix.nrows();
    let mut out = Vec::with_capacity(2 * n * n);
    for p in 0..n {
        for q in 0..n {
            let value = (matrix[(p, q)] + matrix[(q, p)].conj()) * 0.5;
            out.extend([value.re, value.im]);
        }
    }
    out
}

fn unpack(packed: &[f64], n: usize) -> Mat<c64> {
    Mat::from_fn(n, n, |p, q| {
        let entry = |p: usize, q: usize| {
            let k = 2 * (p * n + q);
            c64::new(packed[k], packed[k + 1])
        };
        (entry(p, q) + entry(q, p).conj()) * 0.5
    })
}

impl LocalModel for ThermalPoint {
    fn energy(&self) -> f64 {
        self.free_energy
    }
    fn density(&self) -> &SpinBlockDensity {
        &self.density
    }
    fn gradient(&self) -> &[f64] {
        &self.gradient
    }
    fn weights(&self) -> &[f64] {
        &self.weights
    }
    fn diagonal(&self) -> &[f64] {
        &self.diagonal
    }
    fn residual(&self) -> f64 {
        self.residual
    }

    fn curvature(
        &self,
        problem: &Problem<'_, '_>,
        kernel: &SpinorKernel,
        p: &[f64],
    ) -> Result<Vec<f64>> {
        let n = self.levels.len();
        let occupation: Vec<f64> = p.iter().zip(&self.weights).map(|(x, w)| x * w).collect();
        let change = mul(
            &mul(&self.orbitals, &unpack(&occupation, n))?,
            &adjoint(&self.orbitals),
        )?;
        let response = operator_matrix(&kernel.apply(problem.potential, &density_blocks(&change))?);
        let mut out = pack(&mul(
            &mul(&adjoint(&self.orbitals), &response)?,
            &self.orbitals,
        )?);
        for (value, x) in out.iter_mut().zip(p) {
            *value += x;
        }
        self.center(&mut out);
        Ok(out)
    }

    fn moved(&self, problem: &mut Problem<'_, '_>, step: &[f64]) -> Result<Self> {
        let n = self.levels.len();
        let shift = unpack(step, n);
        let (levels, vectors) = hermitian_eigen(&Mat::from_fn(n, n, |p, q| {
            c64::new(if p == q { self.levels[p] } else { 0.0 }, 0.0) - shift[(p, q)]
        }))?;
        Self::new(problem, mul(&self.orbitals, &vectors)?, levels)
    }

    fn invariant(&self, problem: &Problem<'_, '_>, step: Vec<f64>) -> Result<Vec<f64>> {
        let n = self.levels.len();
        let mut out = if problem.grid.is_some() {
            let metric = spatial_operator(&problem.input.overlap);
            let dual = mul(&metric, &self.orbitals)?;
            let operator = mul(&mul(&dual, &unpack(&step, n))?, &adjoint(&dual))?;
            let averaged = problem.average(operator);
            pack(&mul(
                &mul(&adjoint(&self.orbitals), &averaged)?,
                &self.orbitals,
            )?)
        } else {
            pack(&unpack(&step, n))
        };
        self.center(&mut out);
        Ok(out)
    }
}

/// A determinant and its rotations `X_ai`.
struct Determinant {
    occupied: Mat<c64>,
    virtuals: Mat<c64>,
    /// `ε_a − ε_i`, `a`-major, in the canonical orbitals of each block.
    gaps: Vec<f64>,
    /// `2 F_vo` packed as (re, im) pairs, `a`-major.
    gradient: Vec<f64>,
    weights: Vec<f64>,
    diagonal: Vec<f64>,
    density: SpinBlockDensity,
    energy: f64,
}

impl Determinant {
    fn from_density(problem: &mut Problem<'_, '_>, density: &SpinBlockDensity) -> Result<Self> {
        let electrons = problem.input.occupation.electrons();
        let metric = spatial_operator(&problem.input.overlap);
        // −(S⊗1) P (S⊗1): its lowest eigenvectors are the natural spinors of
        // the largest occupation.
        let natural = mul(&mul(&metric, &density_matrix(density))?, &metric)?;
        let natural = Mat::from_fn(natural.nrows(), natural.ncols(), |i, j| -natural[(i, j)]);
        let start = spinor_eigen(
            &operator_blocks(&natural),
            &problem.input.overlap,
            SpinorOccupation::Aufbau { electrons },
        )?
        .orbitals;
        let columns = start.to_complex();
        let gather = |indices: &[usize]| {
            Mat::from_fn(columns.nrows(), indices.len(), |row, col| {
                columns[(row, indices[col])]
            })
        };
        Self::new(problem, gather(&start.occupied), gather(&start.virtuals()))
    }

    /// The point whose occupied and virtual spans are given by orthonormal
    /// columns.
    fn new(problem: &mut Problem<'_, '_>, occupied: Mat<c64>, virtuals: Mat<c64>) -> Result<Self> {
        let mut density = density_blocks(&mul(&occupied, &adjoint(&occupied))?);
        density.hermitize();
        let (fock, energy) = problem.fock(&density)?;
        let canonical = |block: Mat<c64>| -> Result<(Mat<c64>, Vec<f64>)> {
            if block.ncols() == 0 {
                return Ok((block, Vec::new()));
            }
            let (values, vectors) = hermitian_eigen(&mul(&mul(&adjoint(&block), &fock)?, &block)?)?;
            Ok((mul(&block, &vectors)?, values))
        };
        let (occupied, lower) = canonical(occupied)?;
        let (virtuals, upper) = canonical(virtuals)?;
        let gaps: Vec<f64> = upper
            .iter()
            .flat_map(|a| lower.iter().map(move |i| a - i))
            .collect();
        let mut point = Self {
            occupied,
            virtuals,
            gradient: Vec::new(),
            weights: vec![1.0; 2 * gaps.len()],
            diagonal: gaps
                .iter()
                .flat_map(|gap| [2.0 * gap.max(0.05); 2])
                .collect(),
            gaps,
            density,
            energy,
        };
        point.gradient = point.project(&fock)?.iter().map(|x| 2.0 * x).collect();
        Ok(point)
    }

    /// `V† A O`, packed.
    fn project(&self, operator: &Mat<c64>) -> Result<Vec<f64>> {
        let block = mul(&mul(&adjoint(&self.virtuals), operator)?, &self.occupied)?;
        let mut out = Vec::with_capacity(2 * self.gaps.len());
        for a in 0..block.nrows() {
            for i in 0..block.ncols() {
                out.extend([block[(a, i)].re, block[(a, i)].im]);
            }
        }
        Ok(out)
    }

    fn amplitudes(&self, packed: &[f64]) -> Mat<c64> {
        let nocc = self.occupied.ncols();
        Mat::from_fn(self.virtuals.ncols(), nocc, |a, i| {
            let k = 2 * (a * nocc + i);
            c64::new(packed[k], packed[k + 1])
        })
    }

    /// `V X O† + h.c.`
    fn rotation_density(&self, packed: &[f64]) -> Result<Mat<c64>> {
        let vo = mul(
            &mul(&self.virtuals, &self.amplitudes(packed))?,
            &adjoint(&self.occupied),
        )?;
        Ok(Mat::from_fn(vo.nrows(), vo.ncols(), |i, j| {
            vo[(i, j)] + vo[(j, i)].conj()
        }))
    }
}

impl LocalModel for Determinant {
    fn energy(&self) -> f64 {
        self.energy
    }
    fn density(&self) -> &SpinBlockDensity {
        &self.density
    }
    fn gradient(&self) -> &[f64] {
        &self.gradient
    }
    fn weights(&self) -> &[f64] {
        &self.weights
    }
    fn diagonal(&self) -> &[f64] {
        &self.diagonal
    }
    fn residual(&self) -> f64 {
        self.gradient.iter().fold(0.0, |m, x| m.max(0.5 * x.abs()))
    }

    fn curvature(
        &self,
        problem: &Problem<'_, '_>,
        kernel: &SpinorKernel,
        p: &[f64],
    ) -> Result<Vec<f64>> {
        let response = kernel.apply(
            problem.potential,
            &density_blocks(&self.rotation_density(p)?),
        )?;
        let mut out = self.project(&operator_matrix(&response))?;
        for (index, (value, x)) in out.iter_mut().zip(p).enumerate() {
            *value = 2.0 * (*value + self.gaps[index / 2] * x);
        }
        Ok(out)
    }

    /// `(O + VX)(1 + X†X)^{-1/2}` and `(V − OX†)(1 + XX†)^{-1/2}`: exactly
    /// orthogonal spans for every `X`.
    fn moved(&self, problem: &mut Problem<'_, '_>, step: &[f64]) -> Result<Self> {
        let x = self.amplitudes(step);
        let xt = adjoint(&x);
        let orthonormal = |mut columns: Mat<c64>, shift: Mat<c64>, gram: Mat<c64>, sign: f64| {
            for i in 0..columns.nrows() {
                for j in 0..columns.ncols() {
                    columns[(i, j)] += shift[(i, j)] * sign;
                }
            }
            let (values, vectors) =
                hermitian_eigen(&Mat::from_fn(gram.nrows(), gram.ncols(), |i, j| {
                    gram[(i, j)] + c64::new(f64::from(i == j), 0.0)
                }))?;
            let scaled = Mat::from_fn(vectors.nrows(), vectors.ncols(), |i, j| {
                vectors[(i, j)] * (1.0 / values[j].sqrt())
            });
            mul(&columns, &mul(&scaled, &adjoint(&vectors))?)
        };
        let occupied = orthonormal(
            self.occupied.clone(),
            mul(&self.virtuals, &x)?,
            mul(&xt, &x)?,
            1.0,
        )?;
        let virtuals = orthonormal(
            self.virtuals.clone(),
            mul(&self.occupied, &xt)?,
            mul(&x, &xt)?,
            -1.0,
        )?;
        Self::new(problem, occupied, virtuals)
    }

    fn invariant(&self, problem: &Problem<'_, '_>, step: Vec<f64>) -> Result<Vec<f64>> {
        if problem.grid.is_none() {
            return Ok(step);
        }
        let metric = spatial_operator(&problem.input.overlap);
        let averaged = problem.average(self.rotation_density(&step)?);
        self.project(&mul(&mul(&metric, &averaged)?, &metric)?)
    }
}

fn hermitian_eigen(matrix: &Mat<c64>) -> Result<(Vec<f64>, Mat<c64>)> {
    let n = matrix.nrows();
    let hermitian = Mat::from_fn(n, n, |i, j| (matrix[(i, j)] + matrix[(j, i)].conj()) * 0.5);
    let eigen = hermitian
        .self_adjoint_eigen(Side::Lower)
        .map_err(|error| GxtbError::InvalidInput(format!("spinor orbital blocks: {error:?}")))?;
    Ok((
        (0..n).map(|i| eigen.S()[i].re).collect(),
        Mat::from_fn(n, n, |i, j| eigen.U()[(i, j)]),
    ))
}

fn mul(a: &Mat<c64>, b: &Mat<c64>) -> Result<Mat<c64>> {
    <c64 as DenseField>::dense_mul(a, b)
}

fn adjoint(a: &Mat<c64>) -> Mat<c64> {
    <c64 as DenseField>::dense_adjoint(a)
}

/// `1₂ ⊗ S` in the spin-major order of the spinors.
pub(crate) fn spatial_operator(overlap: &Matrix) -> Mat<c64> {
    let nao = overlap.nrows();
    Mat::from_fn(2 * nao, 2 * nao, |i, j| {
        if i / nao == j / nao {
            c64::new(overlap[(i % nao, j % nao)], 0.0)
        } else {
            c64::new(0.0, 0.0)
        }
    })
}

fn blocks_matrix(blocks: [[&ComplexBlock; 2]; 2]) -> Mat<c64> {
    let nao = blocks[0][0].re.nrows();
    Mat::from_fn(2 * nao, 2 * nao, |i, j| {
        let block = blocks[i / nao][j / nao];
        c64::new(block.re[(i % nao, j % nao)], block.im[(i % nao, j % nao)])
    })
}

pub(crate) fn operator_matrix(operator: &SpinBlockOperator) -> Mat<c64> {
    blocks_matrix([[&operator.aa, &operator.ab], [&operator.ba, &operator.bb]])
}

fn density_matrix(density: &SpinBlockDensity) -> Mat<c64> {
    blocks_matrix([[&density.aa, &density.ab], [&density.ba, &density.bb]])
}

fn split(matrix: &Mat<c64>) -> [ComplexBlock; 4] {
    let nao = matrix.nrows() / 2;
    [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(row, col)| {
        let mut block = ComplexBlock::zeros(nao);
        for i in 0..nao {
            for j in 0..nao {
                let value = matrix[(row * nao + i, col * nao + j)];
                block.re[(i, j)] = value.re;
                block.im[(i, j)] = value.im;
            }
        }
        block
    })
}

pub(crate) fn density_blocks(matrix: &Mat<c64>) -> SpinBlockDensity {
    let [aa, ab, ba, bb] = split(matrix);
    SpinBlockDensity { aa, ab, ba, bb }
}

fn operator_blocks(matrix: &Mat<c64>) -> SpinBlockOperator {
    let [aa, ab, ba, bb] = split(matrix);
    SpinBlockOperator { aa, ab, ba, bb }
}
