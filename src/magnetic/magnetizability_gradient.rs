// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The analytic GEOMETRY GRADIENT of the magnetizability,
//! `dchi_ab/dR = -d^3E/(dB_a dB_b dR)`, on closed-shell and collinear
//! open-shell references.
//!
//! # Route
//!
//! Along one direction `n` the field is `B = t n`. The pair-midpoint state is
//! an exact power series in `t`, and `dE/dR` at a stationary state needs no
//! response to `R`:
//!
//! ```text
//!   n.chi.n        = -2 [E(t)]_2
//!   n.(dchi/dR).n  = -2 [dE(t)/dR]_2
//! ```
//!
//! where `[.]_2` is the coefficient of `t^2`. Six directions give the six
//! independent components. The state is needed to second order in `t`: the
//! imaginary first-order response of [`magnetizability`](super::magnetizability)
//! and one real (Hermitian) second-order solve per direction. There is no
//! solve per nuclear coordinate.
//!
//! # State through second order
//!
//! `V(t) = C_o + i t C_v K1 + t^2 C_v K2` and
//! `P = f V (V^+ S(t) V)^-1 V^+` keep the moving metric exactly. The vo block
//! of the stationarity condition, `C_v^+ (1 - S P / f) F V = 0`, fixes `K1`
//! at first and `K2` at second order. Its residual with the solved
//! amplitudes is reported as `stationarity_residual`. The energy-weighted
//! density is `W = P F P / f`.
//!
//! # Terms of `[dE/dR]_2`
//!
//! With `P = P0 + i t A + t^2 P2`, the scalar London phase `theta` of the unit
//! field `n`, `Q2 = P2 + theta o A - 1/2 theta^2 o P0` (the second order of
//! `P_eff`) and `Q1' = A - theta o P0` (the first order of `P_eff'`):
//!
//! - the pair-local blocks give `tr(F^(R)[P0] Q2)` with the frozen-density
//!   Fock derivative of the Hessian. Its real exchange and ACP parts are
//!   replaced by the phased ones;
//! - the Pulay term `-tr(W_eff,2 S^(R))`;
//! - the pair phase `sum Phi dtheta/dR` with the adjoint
//!   `Phi = F_pl o Q1' + S o (A^I_1 - theta o A^R_0) + P0 o T^para
//!   - (W1 - theta o W0) o S`;
//! - the three-centre ACP phase, and the integral derivative of `T^mag`,
//!   linear in the field against `Q1'` and quadratic against `P0`.
//!
//! The unified exchange is a polynomial of degree eight in `t` once the
//! density, metric and `lambda(q)` are cut at `t^2`, because it is bilinear in
//! the density, bilinear in the metric and linear in `lambda`. Its real
//! channels are even and its imaginary channels odd. Five evaluations of the
//! production adjoint sweep therefore determine the wanted coefficients
//! exactly; the result does not depend on the node spacing.
//!
//! Units are the Gaussian atomic units of [`super::field`], per bohr.

use super::field::{LondonPhase, LondonPhaseModel, acp_projector_row_owners, tmag_blocks};
use super::giao::{MagneticModel, SPEED_OF_LIGHT_AU};
use super::gradient::{
    acp_phase_angles, ao_atom_map, exchange_integral_gradient, phase_angle_gradient,
    tmag_integral_gradient,
};
use super::hypermagnetizability::{FirstOrderReference, first_order_reference, kernel};
use super::scf_complex::{
    ComplexMatrix, complex_unified_exchange_with_geometry_adjoints, exchange_inputs,
};
use super::susceptibility::MagnetizabilityReference;
use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{KernelSectors, OccVirtResponsePropagator, refuse_smeared_reference};
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::response::solver::{self, Amplitude, Density};
use crate::response::solver_config::ResponseSolverConfig;

/// A complex matrix polynomial through second order in the field strength.
type Series = [ComplexMatrix; 3];

/// Largest admitted residual of the second-order stationarity condition,
/// relative to the size of its right-hand side.
const STATIONARITY_LIMIT: f64 = 1.0e-5;

/// `dchi/dR` with the evidence of its convergence.
#[derive(Clone, Debug, PartialEq)]
pub struct MagnetizabilityGradient {
    /// `dchi_ab/dR_k` for `k = 3 atom + axis`, Gaussian atomic units per bohr.
    pub derivative: Vec<[[f64; 3]; 3]>,
    /// `d(tr chi / 3)/dR`, atom by axis.
    pub isotropic: Vec<[f64; 3]>,
    /// `max_ab,axis |sum_atoms dchi_ab/dR|`, zero for an exact derivative.
    pub translation_residual: f64,
    /// Largest residual of the vo stationarity condition of the
    /// second-order state, relative to its right-hand side.
    pub stationarity_residual: f64,
    /// Largest relative residual of the coupled solves.
    pub max_cg_residual: f64,
    /// Three first-order and six directional second-order solves.
    pub solve_count: usize,
    pub model: MagneticModel,
    pub reference: MagnetizabilityReference,
    pub converged: bool,
    pub warnings: Vec<String>,
    pub route: &'static str,
}

fn zeros(rows: usize, cols: usize) -> Series {
    std::array::from_fn(|_| ComplexMatrix::zeros(rows, cols))
}

fn product(a: &Series, b: &Series) -> Result<Series> {
    let mut out = zeros(a[0].nrows(), b[0].ncols());
    for k in 0..3 {
        for j in 0..=k {
            out[k].add_assign(&a[j].mul(&b[k - j])?)?;
        }
    }
    Ok(out)
}

fn adjoint(a: &Series) -> Series {
    std::array::from_fn(|k| a[k].adjoint())
}

fn scaled(a: &Series, scale: f64) -> Series {
    std::array::from_fn(|k| a[k].scaled(scale))
}

fn add(a: &mut Series, b: &Series) -> Result<()> {
    for k in 0..3 {
        a[k].add_assign(&b[k])?;
    }
    Ok(())
}

fn hadamard(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = a.clone();
    for r in 0..a.nrows() {
        for c in 0..a.ncols() {
            out[(r, c)] *= b[(r, c)];
        }
    }
    out
}

/// `exp(i t theta) o (b0 + t^2 b2)` for real blocks.
fn phase_series(b0: &Matrix, b2: Option<&Matrix>, theta: &Matrix) -> Result<Series> {
    let first = hadamard(b0, theta);
    let mut second = hadamard(&first, theta).scaled(-0.5);
    if let Some(b2) = b2 {
        second.add_assign(b2)?;
    }
    let mut middle = ComplexMatrix::zeros(b0.nrows(), b0.ncols());
    middle.im = first;
    Ok([
        ComplexMatrix::from_real(b0.clone()),
        middle,
        ComplexMatrix::from_real(second),
    ])
}

/// `(Re(X conj(Theta))_2, Im(X conj(Theta))_1)` of a density-like series.
fn effective(x: &Series, theta: &Matrix) -> Result<(Matrix, Matrix)> {
    let mut real = x[2].re.clone();
    real.add_assign(&hadamard(&x[1].im, theta))?;
    let turned = hadamard(&x[0].re, theta);
    real.add_scaled_assign(&hadamard(&turned, theta), -0.5)?;
    let mut imaginary = x[1].im.clone();
    imaginary.add_scaled_assign(&turned, -1.0)?;
    Ok((real, imaginary))
}

fn occupation(prop: &OccVirtResponsePropagator) -> f64 {
    prop.occupied_indices()
        .first()
        .map_or(1.0, |&i| prop.occupations[i])
}

/// The occupied orbitals `V(t)` and the density `P(t)` through second order.
fn state_series(
    prop: &OccVirtResponsePropagator,
    first: &Matrix,
    second: &Matrix,
    metric: &Series,
) -> Result<(Series, Series)> {
    let occupied = prop.occupied_indices();
    let coefficients = &prop.orbital_coefficients;
    let mut v = zeros(coefficients.nrows(), occupied.len());
    for (col, &i) in occupied.iter().enumerate() {
        for mu in 0..coefficients.nrows() {
            v[0].re[(mu, col)] = coefficients[(mu, i)];
            for &a in prop.virtuals() {
                v[1].im[(mu, col)] += coefficients[(mu, a)] * first[(a, i)];
                v[2].re[(mu, col)] += coefficients[(mu, a)] * second[(a, i)];
            }
        }
    }
    let x = product(&product(&adjoint(&v), metric)?, &v)?;
    // The zeroth order is the identity in the converged metric.
    let mut inverse = zeros(occupied.len(), occupied.len());
    inverse[0] = ComplexMatrix::from_real(Matrix::identity(occupied.len()));
    inverse[1] = x[1].scaled(-1.0);
    inverse[2] = x[1].mul(&x[1])?;
    inverse[2].add_assign(&x[2].scaled(-1.0))?;
    let density = product(&product(&v, &inverse)?, &adjoint(&v))?;
    Ok((v, scaled(&density, occupation(prop))))
}

/// The wanted Taylor coefficients of the unified exchange over the channels.
struct ExchangeTaylor {
    /// `dE/dP` per channel, without the `lambda(q)` chain.
    fock: Vec<Series>,
    /// The metric adjoint: `Re` at orders 0 and 2, `Im` at order 1.
    overlap_real: [Matrix; 2],
    overlap_imaginary: Matrix,
    /// Second-order coefficients of the kernel adjoints.
    gamma: Matrix,
    bocorr: Matrix,
    lambda_total: Matrix,
    /// The shell potential of the `lambda(q)` chain at orders 0 and 2.
    shell_response: [Vec<f64>; 2],
}

/// Extract the coefficients of [`ExchangeTaylor`] from five evaluations of
/// the production sweep. `charge_density` is the second order of `P_eff`,
/// which moves `lambda(q)`. `scale` multiplies the energy of one channel.
fn exchange_taylor(
    potential: &GeneratedSccPotential,
    inputs: &super::scf_complex::ExchangeInputs,
    densities: &[Series],
    metric: &Series,
    charge_density: &Matrix,
    scale: f64,
    spacing: f64,
) -> Result<ExchangeTaylor> {
    let nao = metric[0].nrows();
    let nsh = potential.shells.len();
    let natom = inputs.kernel.k_atom.nrows();
    let charges = crate::scf::mulliken_shell_charges(
        &vec![0.0; nsh],
        charge_density,
        &potential.overlap,
        &potential.ao_shell,
    )?;
    let mut lambda_second = Matrix::zeros(nsh, nsh);
    for a in 0..nsh {
        for b in 0..nsh {
            lambda_second[(a, b)] = -0.5
                * inputs.base_shell_lambda[(a, b)]
                * (inputs.kq_shell[a] * charges[a] + inputs.kq_shell[b] * charges[b]);
        }
    }
    let ri_weight: Vec<f64> = inputs
        .shell_angular
        .iter()
        .map(|l| 1.0 / (2.0 * (2.0 * l + 1.0)))
        .collect();

    // Slope at zero of a quartic in `u = t^2`, and the value at zero of the
    // cubic `Im / t`, from the nodes `u = 0, h, 2h, 3h, 4h`.
    let slope = [-25.0 / 12.0, 4.0, -3.0, 4.0 / 3.0, -0.25].map(|w| w / spacing);
    let value = [0.0, 4.0, -6.0, 4.0, -1.0];
    let zero = || Matrix::zeros(nao, nao);
    let mut out = ExchangeTaylor {
        fock: densities.iter().map(|_| zeros(nao, nao)).collect(),
        overlap_real: [zero(), zero()],
        overlap_imaginary: zero(),
        gamma: Matrix::zeros(nsh, nsh),
        bocorr: Matrix::zeros(natom, natom),
        lambda_total: Matrix::zeros(nsh, nsh),
        shell_response: [vec![0.0; nsh], vec![0.0; nsh]],
    };
    for node in 0..5 {
        let u = node as f64 * spacing;
        let t = u.sqrt();
        let at = |x: &Series| -> Result<ComplexMatrix> {
            let mut out = x[0].clone();
            out.add_assign(&x[1].scaled(t))?;
            out.add_assign(&x[2].scaled(u))?;
            Ok(out)
        };
        let overlap = at(metric)?;
        let mut lambda = inputs.kernel.shell_lambda.clone();
        lambda.add_scaled_assign(&lambda_second, u)?;
        let ri: Vec<f64> = (0..nsh)
            .map(|a| inputs.kernel.ri[a] + u * lambda_second[(a, a)] * ri_weight[a])
            .collect();
        let odd = if node == 0 { 0.0 } else { value[node] / t };
        let mut lambda_total = Matrix::zeros(nsh, nsh);
        for (channel, density) in densities.iter().enumerate() {
            let exchange = complex_unified_exchange_with_geometry_adjoints(
                &at(density)?,
                &overlap,
                &inputs.kernel.g_shell,
                &inputs.kernel.k_atom,
                &lambda,
                &ri,
                &potential.ao_shell,
                &inputs.kernel.ao_atom,
            )?;
            let geometry = exchange.geometry.as_ref().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "dchi/dR: the exchange sweep returned no geometry adjoints".to_string(),
                )
            })?;
            let fock = &mut out.fock[channel];
            if node == 0 {
                fock[0].re.add_scaled_assign(&exchange.fock.re, scale)?;
                out.overlap_real[0].add_scaled_assign(&geometry.overlap.re, scale)?;
            }
            fock[2]
                .re
                .add_scaled_assign(&exchange.fock.re, scale * slope[node])?;
            fock[1]
                .im
                .add_scaled_assign(&exchange.fock.im, scale * odd)?;
            out.overlap_real[1].add_scaled_assign(&geometry.overlap.re, scale * slope[node])?;
            out.overlap_imaginary
                .add_scaled_assign(&geometry.overlap.im, scale * odd)?;
            out.gamma
                .add_scaled_assign(&geometry.gamma, scale * slope[node])?;
            out.bocorr
                .add_scaled_assign(&geometry.bocorr, scale * slope[node])?;
            lambda_total.add_scaled_assign(&exchange.lambda_adjoint, scale)?;
            for a in 0..nsh {
                lambda_total[(a, a)] += scale * exchange.ri_adjoint[a] * ri_weight[a];
            }
        }
        out.lambda_total
            .add_scaled_assign(&lambda_total, slope[node])?;
        let response = crate::integrals::dynamic_ofx_lambda_response_potential(
            &lambda_total,
            &inputs.base_shell_lambda,
            &inputs.kq_shell,
        );
        for a in 0..nsh {
            if node == 0 {
                out.shell_response[0][a] = response[a];
            }
            out.shell_response[1][a] += slope[node] * response[a];
        }
    }
    Ok(out)
}

/// A node spacing that keeps every truncated series of order one at the
/// outermost node, so the interpolation amplifies no rounding.
fn node_spacing(densities: &[Series], metric: &Series) -> f64 {
    let mut limit = 1.0_f64;
    for series in densities.iter().chain(std::iter::once(metric)) {
        let base = series[0].max_abs().max(1.0e-12);
        let (first, second) = (series[1].max_abs(), series[2].max_abs());
        if first > 0.0 {
            limit = limit.max(base / first).min((base / first).powi(2).max(1.0));
        }
        if second > 0.0 {
            limit = limit.min((base / second).max(1.0));
        }
    }
    limit / 4.0
}

/// The three-centre ACP blocks along one direction.
struct AcpTaylor {
    rows: Series,
    weights: Vec<f64>,
    angles: Matrix,
    centers: Vec<[f64; 3]>,
    atoms: Vec<usize>,
    fock: Series,
}

/// Everything of one direction that does not depend on the density.
struct Direction {
    theta: Matrix,
    centers: Vec<[f64; 3]>,
    metric: Series,
    acp: Option<AcpTaylor>,
    /// `T^mag` with its phase, and its unphased paramagnetic core.
    tmag: Option<(Series, Matrix)>,
}

impl Direction {
    fn new(
        potential: &GeneratedSccPotential,
        options: &GeneratedScfOptions,
        model: MagneticModel,
        vector: [f64; 3],
    ) -> Result<Self> {
        let phase = LondonPhase::new(potential, vector, LondonPhaseModel::PairMidpoint)?;
        let theta = phase.angle;
        let metric = phase_series(&potential.overlap, None, &theta)?;
        let acp = match potential.acp_projector_overlap.as_ref() {
            None => None,
            Some(stored) => {
                let owners = acp_projector_row_owners(potential, options, stored.nrows())?;
                let centers: Vec<[f64; 3]> = owners.iter().map(|(_, r)| *r).collect();
                let atoms = owners.iter().map(|(atom, _)| *atom).collect();
                let angles = acp_phase_angles(&centers, &phase.ao_center, vector);
                let rows = phase_series(stored, None, &angles)?;
                let weights = potential
                    .acp_projector_weights
                    .clone()
                    .unwrap_or_else(|| vec![1.0; stored.nrows()]);
                let fock = product(&adjoint(&rows), &weighted(&rows, &weights))?;
                Some(AcpTaylor {
                    rows,
                    weights,
                    angles,
                    centers,
                    atoms,
                    fock,
                })
            }
        };
        let tmag = if model == MagneticModel::LondonPhasePlusTmag {
            let blocks = tmag_blocks(potential, vector)?;
            let n = theta.nrows();
            // `e^(i t theta) o (-i t M + t^2 D)`.
            let mut series = zeros(n, n);
            series[1].im = blocks.paramagnetic.scaled(-1.0);
            series[2].re = blocks.diamagnetic.clone();
            series[2]
                .re
                .add_assign(&hadamard(&blocks.paramagnetic, &theta))?;
            Some((series, blocks.paramagnetic))
        } else {
            None
        };
        Ok(Self {
            theta,
            centers: phase.ao_center,
            metric,
            acp,
            tmag,
        })
    }
}

/// Multiply every row of a projector series by its weight.
fn weighted(rows: &Series, weights: &[f64]) -> Series {
    let mut out = rows.clone();
    for order in &mut out {
        for (row, &weight) in weights.iter().enumerate() {
            for col in 0..order.ncols() {
                order.re[(row, col)] *= weight;
                order.im[(row, col)] *= weight;
            }
        }
    }
    out
}

/// The state along one direction and the Fock series it generates.
struct Evaluation {
    orbitals: Vec<Series>,
    densities: Vec<Series>,
    fock: Vec<Series>,
    /// `Q2` and `Q1'` per channel.
    effective: Vec<(Matrix, Matrix)>,
    exchange: Option<ExchangeTaylor>,
}

/// The converged reference shared by the six directions.
struct Reference<'a> {
    generated: &'a mut GeneratedScfState,
    options: &'a GeneratedScfOptions,
    leg: &'a FirstOrderReference,
    exchange_scale: f64,
    spacing_factor: f64,
}

impl Reference<'_> {
    fn exchange_inputs(&self) -> Result<Option<super::scf_complex::ExchangeInputs>> {
        let potential = &self.generated.scc_potential;
        let total = sum(self.leg.base.iter())?;
        let charges = potential.charge_shell_charges_for_density(&total)?;
        Ok(exchange_inputs(potential, &charges))
    }

    fn evaluate(
        &mut self,
        direction: &Direction,
        first: &[Matrix],
        second: &[Matrix],
    ) -> Result<Evaluation> {
        let channels = self.leg.props.len();
        let mut orbitals = Vec::with_capacity(channels);
        let mut densities = Vec::with_capacity(channels);
        for s in 0..channels {
            let (v, p) =
                state_series(&self.leg.props[s], &first[s], &second[s], &direction.metric)?;
            orbitals.push(v);
            densities.push(p);
        }
        let effective = densities
            .iter()
            .map(|p| effective(p, &direction.theta))
            .collect::<Result<Vec<_>>>()?;
        let moved: Vec<Matrix> = effective.iter().map(|(real, _)| real.clone()).collect();
        let images = kernel(
            self.generated,
            self.options,
            &self.leg.base,
            &moved,
            KernelSectors::PairLocalOnly,
        )?;
        let exchange = match self.exchange_inputs()? {
            None => None,
            Some(inputs) => Some(exchange_taylor(
                &self.generated.scc_potential,
                &inputs,
                &densities,
                &direction.metric,
                &sum(moved.iter())?,
                self.exchange_scale,
                self.spacing_factor * node_spacing(&densities, &direction.metric),
            )?),
        };
        let potential = &self.generated.scc_potential;
        let mut fock = Vec::with_capacity(channels);
        for s in 0..channels {
            let mut zeroth = self.leg.pair_fock[s].clone();
            let mut second = images[s].clone();
            if let Some(exchange) = exchange.as_ref() {
                for (target, response) in [&mut zeroth, &mut second]
                    .into_iter()
                    .zip(&exchange.shell_response)
                {
                    crate::scf::add_shell_potential_to_ao(
                        target,
                        &potential.overlap,
                        &potential.ao_shell,
                        response,
                    )?;
                }
            }
            let mut total = phase_series(&zeroth, Some(&second), &direction.theta)?;
            if let Some(exchange) = exchange.as_ref() {
                add(&mut total, &exchange.fock[s])?;
            }
            if let Some(acp) = direction.acp.as_ref() {
                add(&mut total, &acp.fock)?;
            }
            if let Some((tmag, _)) = direction.tmag.as_ref() {
                add(&mut total, tmag)?;
            }
            fock.push(total);
        }
        Ok(Evaluation {
            orbitals,
            densities,
            fock,
            effective,
            exchange,
        })
    }

    /// `C_v^+ [(1 - S P / f) F V]_order`, whose channel is imaginary at first
    /// and real at second order.
    fn stationarity(
        &self,
        direction: &Direction,
        at: &Evaluation,
        order: usize,
    ) -> Result<Vec<Matrix>> {
        self.leg
            .props
            .iter()
            .enumerate()
            .map(|(s, prop)| {
                let force = product(&at.fock[s], &at.orbitals[s])?;
                let mut projected = product(
                    &direction.metric,
                    &product(&scaled(&at.densities[s], -1.0 / occupation(prop)), &force)?,
                )?;
                add(&mut projected, &force)?;
                let part = if order == 1 {
                    &projected[1].im
                } else {
                    &projected[order].re
                };
                let norb = prop.num_orbitals();
                let mut out = Matrix::zeros(norb, norb);
                for (col, &i) in prop.occupied_indices().iter().enumerate() {
                    for &a in prop.virtuals() {
                        out[(a, i)] = (0..part.nrows())
                            .map(|mu| prop.orbital_coefficients[(mu, a)] * part[(mu, col)])
                            .sum();
                    }
                }
                Ok(out)
            })
            .collect()
    }
}

fn sum<'a>(mut matrices: impl Iterator<Item = &'a Matrix>) -> Result<Matrix> {
    let mut out = matrices
        .next()
        .ok_or_else(|| GxtbError::InvalidInput("dchi/dR: no spin channel".to_string()))?
        .clone();
    for matrix in matrices {
        out.add_assign(matrix)?;
    }
    Ok(out)
}

/// The molecular terms that do not depend on the field direction.
struct FrozenGeometry {
    /// `F^(R)[P0]` per channel, then per coordinate.
    fock: Vec<Vec<Matrix>>,
}

impl FrozenGeometry {
    fn new(
        calculator: &GxtbCalculator,
        generated: &GeneratedScfState,
        options: &GeneratedScfOptions,
        base: &[Matrix],
    ) -> Result<Self> {
        use rayon::prelude::*;
        let molecule = &generated.scc_potential.molecule;
        let fock = match base {
            [density] => vec![
                crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_all(
                    calculator, molecule, options, generated, density,
                )?,
            ],
            [alpha, beta] => {
                let (a, b) = (0..3 * molecule.len())
                    .into_par_iter()
                    .map(|coordinate| {
                        crate::hessian::fock_geometry::analytic_spin_fock_geometry_derivatives(
                            calculator, molecule, options, generated, alpha, beta, coordinate,
                        )
                    })
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .unzip();
                vec![a, b]
            }
            _ => {
                return Err(GxtbError::InvalidInput(
                    "dchi/dR supports one or two spin channels".to_string(),
                ));
            }
        };
        Ok(Self { fock })
    }
}

/// `[dE(t n)/dR]_2` of a stationary state.
fn second_order_gradient(
    reference: &Reference<'_>,
    frozen: &FrozenGeometry,
    direction: &Direction,
    vector: [f64; 3],
    at: &Evaluation,
) -> Result<Vec<[f64; 3]>> {
    let generated = &*reference.generated;
    let options = reference.options;
    let potential = &generated.scc_potential;
    let state = &generated.electronic_state;
    let nat = potential.molecule.len();
    let nao = potential.overlap.nrows();
    let ao_atom = ao_atom_map(potential);
    let theta = &direction.theta;
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!(
            "dchi/dR needs {what}; build the state with derivative buffers"
        ))
    };
    let overlap_derivatives = state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("the overlap derivatives"))?;
    let base = sum(reference.leg.base.iter())?;
    let moved = sum(at.effective.iter().map(|(real, _)| real))?;
    let turned = sum(at.effective.iter().map(|(_, imaginary)| imaginary))?;

    // The energy-weighted density `W = P F P / f`, summed over the channels.
    let mut weighted_total = zeros(nao, nao);
    for (s, prop) in reference.leg.props.iter().enumerate() {
        let p = &at.densities[s];
        let w = product(&product(p, &at.fock[s])?, p)?;
        add(&mut weighted_total, &scaled(&w, 1.0 / occupation(prop)))?;
    }
    let (weighted_real, weighted_imaginary) = effective(&weighted_total, theta)?;

    // (1) Pair-local blocks and the Pulay term.
    let mut gradient = vec![[0.0_f64; 3]; nat];
    for coordinate in 0..3 * nat {
        let mut value = -weighted_real.trace_product(&overlap_derivatives[coordinate])?;
        for (s, columns) in frozen.fock.iter().enumerate() {
            value += columns[coordinate].trace_product(&at.effective[s].0)?;
        }
        gradient[coordinate / 3][coordinate % 3] += value;
    }

    // (2) The pair-phase adjoint at first order.
    let mut phase = hadamard(&weighted_imaginary, &potential.overlap).scaled(-1.0);
    for s in 0..reference.leg.props.len() {
        let mut fock = reference.leg.pair_fock[s].clone();
        if let Some(exchange) = at.exchange.as_ref() {
            crate::scf::add_shell_potential_to_ao(
                &mut fock,
                &potential.overlap,
                &potential.ao_shell,
                &exchange.shell_response[0],
            )?;
        }
        phase.add_assign(&hadamard(&fock, &at.effective[s].1))?;
    }

    // (3) The exchange: phased adjoints against the real ones at `P_eff`.
    if let Some(phased) = at.exchange.as_ref() {
        let inputs = reference
            .exchange_inputs()?
            .ok_or_else(|| missing("the exchange kernels"))?;
        let real_densities: Vec<Series> = reference
            .leg
            .base
            .iter()
            .zip(&at.effective)
            .map(|(p0, (q2, _))| {
                [
                    ComplexMatrix::from_real(p0.clone()),
                    ComplexMatrix::zeros(nao, nao),
                    ComplexMatrix::from_real(q2.clone()),
                ]
            })
            .collect();
        let mut real_metric = zeros(nao, nao);
        real_metric[0] = ComplexMatrix::from_real(potential.overlap.clone());
        let real = exchange_taylor(
            potential,
            &inputs,
            &real_densities,
            &real_metric,
            &moved,
            reference.exchange_scale,
            reference.spacing_factor * node_spacing(&real_densities, &real_metric),
        )?;
        let difference = |a: &Matrix, b: &Matrix| -> Result<Matrix> {
            let mut out = a.clone();
            out.add_scaled_assign(b, -1.0)?;
            Ok(out)
        };
        let turned_adjoint = hadamard(&phased.overlap_real[0], theta);
        let mut metric_adjoint = difference(&phased.overlap_real[1], &real.overlap_real[1])?;
        metric_adjoint.add_assign(&hadamard(&phased.overlap_imaginary, theta))?;
        metric_adjoint.add_scaled_assign(&hadamard(&turned_adjoint, theta), -0.5)?;
        let shell_rep = crate::calculator::representative_ao_per_shell(
            &potential.ao_shell,
            potential.shells.len(),
        )?;
        let atom_rep = crate::calculator::representative_ao_per_atom(&inputs.kernel.ao_atom)?;
        let response: Vec<f64> = phased.shell_response[1]
            .iter()
            .zip(&real.shell_response[1])
            .map(|(a, b)| a - b)
            .collect();
        let leg = exchange_integral_gradient(
            state,
            &potential.ao_shell,
            &shell_rep,
            &atom_rep,
            &metric_adjoint,
            &difference(&phased.gamma, &real.gamma)?,
            &difference(&phased.bocorr, &real.bocorr)?,
            &difference(&phased.lambda_total, &real.lambda_total)?,
            &response,
            &base,
            nat,
        )?;
        accumulate(&mut gradient, &leg);
        let rotated = difference(&phased.overlap_imaginary, &turned_adjoint)?;
        phase.add_assign(&hadamard(&rotated, &potential.overlap))?;
    }

    // (4) `T^mag`: its phase and its integral derivatives.
    if let Some((_, paramagnetic)) = direction.tmag.as_ref() {
        phase.add_assign(&hadamard(&base, paramagnetic))?;
        let leg = tmag_integral_gradient(
            potential,
            options,
            &generated.coordination.basis_derivatives,
            vector,
            &base,
            &turned,
        )?;
        accumulate(&mut gradient, &leg.total);
    }
    let leg = phase_angle_gradient(&phase, &direction.centers, &ao_atom, vector, nat)?;
    accumulate(&mut gradient, &leg);

    // (5) The ACP: the row adjoint `2 w Re[(u P) e^(-i phi)]` against the
    //     real one at `P_eff`, and the adjoint of the three-centre angle.
    if let Some(acp) = direction.acp.as_ref() {
        let derivatives = state
            .acp_projector_overlap_derivatives
            .as_ref()
            .ok_or_else(|| missing("the ACP projector derivatives"))?;
        let mut total = at.densities[0].clone();
        for density in at.densities.iter().skip(1) {
            add(&mut total, density)?;
        }
        let up = product(&acp.rows, &total)?;
        let (mut adjoint, _) = effective(&up, &acp.angles)?;
        adjoint.add_scaled_assign(&acp.rows[0].re.mul(&moved)?, -1.0)?;
        let scale = 1.0 / (2.0 * SPEED_OF_LIGHT_AU);
        for (row, &weight) in acp.weights.iter().enumerate() {
            let centre = acp.centers[row];
            for mu in 0..nao {
                adjoint[(row, mu)] *= 2.0 * weight;
                // First order of `Im[(u P) conj(u)]`.
                let angle_adjoint = 2.0
                    * weight
                    * scale
                    * (up[1].im[(row, mu)] * acp.rows[0].re[(row, mu)]
                        - up[0].re[(row, mu)] * acp.rows[1].im[(row, mu)]);
                let bra = cross(direction.centers[mu], vector);
                let ket = cross(centre, vector);
                for axis in 0..3 {
                    gradient[acp.atoms[row]][axis] += angle_adjoint * bra[axis];
                    gradient[ao_atom[mu]][axis] -= angle_adjoint * ket[axis];
                }
            }
        }
        let leg =
            crate::formula::acp_cartesian_gradient_from_derivatives(&adjoint, nat, derivatives)?;
        accumulate(&mut gradient, &leg);
    }
    Ok(gradient)
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn accumulate(gradient: &mut [[f64; 3]], leg: &[[f64; 3]]) {
    for (total, row) in gradient.iter_mut().zip(leg) {
        for axis in 0..3 {
            total[axis] += row[axis];
        }
    }
}

fn largest(matrices: &[Matrix]) -> f64 {
    matrices.iter().fold(0.0_f64, |m, x| m.max(x.max_abs()))
}

/// `dchi/dR` with the default response controls.
///
/// `state` must be a converged zero-field molecular state built with
/// derivative buffers.
///
/// # Errors
///
/// As [`magnetizability_geometry_gradient_with_config`].
pub fn magnetizability_geometry_gradient(
    calculator: &GxtbCalculator,
    state: &GeneratedScfState,
    model: MagneticModel,
) -> Result<MagnetizabilityGradient> {
    magnetizability_geometry_gradient_with_config(
        calculator,
        state,
        model,
        &ResponseSolverConfig::default(),
    )
}

/// `dchi/dR` with explicit response-solver controls.
///
/// # Errors
///
/// [`GxtbError::NotImplemented`] for a periodic cell, and
/// [`GxtbError::InvalidInput`] for a state that is not converged, carries a
/// magnetic field or a fractional filling, or has no derivative buffers.
pub fn magnetizability_geometry_gradient_with_config(
    calculator: &GxtbCalculator,
    state: &GeneratedScfState,
    model: MagneticModel,
    config: &ResponseSolverConfig,
) -> Result<MagnetizabilityGradient> {
    geometry_gradient(calculator, state, model, config, 1.0)
}

/// `dχ/dR`, its isotropic part and its sum over the atoms from `[dE/dR]_2` of
/// the directions `x, y, z, x+y, x+z, y+z`.
#[allow(clippy::type_complexity)]
pub(super) fn tensor_derivative(
    coefficients: &[Vec<[f64; 3]>],
) -> (Vec<[[f64; 3]; 3]>, Vec<[f64; 3]>, f64) {
    let nat = coefficients[0].len();
    let mut derivative = vec![[[0.0_f64; 3]; 3]; 3 * nat];
    for (coordinate, tensor) in derivative.iter_mut().enumerate() {
        let along = |k: usize| -2.0 * coefficients[k][coordinate / 3][coordinate % 3];
        for a in 0..3 {
            tensor[a][a] = along(a);
        }
        for (slot, (a, b)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
            let mixed = 0.5 * (along(3 + slot) - along(a) - along(b));
            tensor[a][b] = mixed;
            tensor[b][a] = mixed;
        }
    }
    let isotropic = (0..nat)
        .map(|atom| {
            std::array::from_fn(|axis| {
                let tensor = &derivative[3 * atom + axis];
                (tensor[0][0] + tensor[1][1] + tensor[2][2]) / 3.0
            })
        })
        .collect();
    let mut translation_residual = 0.0_f64;
    for axis in 0..3 {
        for a in 0..3 {
            for b in 0..3 {
                let total: f64 = (0..nat).map(|k| derivative[3 * k + axis][a][b]).sum();
                translation_residual = translation_residual.max(total.abs());
            }
        }
    }
    (derivative, isotropic, translation_residual)
}

fn geometry_gradient(
    calculator: &GxtbCalculator,
    state: &GeneratedScfState,
    model: MagneticModel,
    config: &ResponseSolverConfig,
    spacing_factor: f64,
) -> Result<MagnetizabilityGradient> {
    state.scc_options.refuse_moving_shifts("the geometry derivative of the magnetizability")?;
    config.validate()?;
    if state.magnetic_field.is_some() {
        return Err(GxtbError::InvalidInput(
            "dchi/dR requires a zero-magnetic-field reference".to_string(),
        ));
    }
    if !state.scf.converged
        || !state.scc_converged
        || state
            .unrestricted_scf
            .as_ref()
            .is_some_and(|scf| !scf.converged)
    {
        return Err(GxtbError::InvalidInput(
            "dchi/dR requires a converged SCF and SCC reference".to_string(),
        ));
    }
    refuse_smeared_reference(&state.electronic_state, "dchi/dR")?;
    // The options the cycle ran with carry the basis-charge derivatives the
    // geometry columns need.
    let options = state.scc_options.clone();
    if options.iterate_qvszp_basis_charges {
        return Err(GxtbError::NotImplemented {
            feature: "dchi/dR with the iterated q-vSZP basis".to_string(),
            stage: "the q-vSZP basis-charge response".to_string(),
        });
    }
    if state.scc_potential.molecule.cell().is_some() {
        return super::periodic::cell_magnetizability_gradient(
            calculator, state, &options, model, config,
        );
    }
    let leg = first_order_reference(state, &options, model, config, "dchi/dR")?;
    let frozen = FrozenGeometry::new(calculator, state, &options, &leg.base)?;
    let channels = leg.props.len();
    let mut generated = state.clone();
    let mut warnings = vec![
        model.declaration().to_string(),
        "MODEL [dchi/dR] orbital magnetizability of the pair-midpoint London Hamiltonian; \
         spin Zeeman excluded; experimental"
            .to_string(),
    ];
    warnings.extend(leg.warnings.iter().cloned());
    let mut converged = leg.converged;
    let mut max_residual = leg.max_residual;
    let mut stationarity_residual = 0.0_f64;

    let vectors = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let mut coefficients = Vec::with_capacity(vectors.len());
    let mut reference = Reference {
        generated: &mut generated,
        options: &options,
        leg: &leg,
        exchange_scale: if channels == 2 { 2.0 } else { 1.0 },
        spacing_factor,
    };
    for (index, vector) in vectors.into_iter().enumerate() {
        let direction =
            Direction::new(&reference.generated.scc_potential, &options, model, vector)?;
        let first = leg
            .first
            .iter()
            .map(|axes| {
                let mut out = axes[0].scaled(vector[0]);
                out.add_scaled_assign(&axes[1], vector[1])?;
                out.add_scaled_assign(&axes[2], vector[2])?;
                Ok(out)
            })
            .collect::<Result<Vec<_>>>()?;
        let empty: Vec<Matrix> = leg
            .props
            .iter()
            .map(|p| Matrix::zeros(p.num_orbitals(), p.num_orbitals()))
            .collect();
        let known = reference.evaluate(&direction, &first, &empty)?;
        let rhs: Vec<Matrix> = reference
            .stationarity(&direction, &known, 2)?
            .iter()
            .map(|m| m.scaled(-1.0))
            .collect();
        let solution = {
            let generated = &mut *reference.generated;
            let mut apply = |density: &Density<f64>| -> Result<Density<f64>> {
                let deltas = if channels == 1 {
                    vec![density.single()?.clone()]
                } else {
                    let (a, b) = density.pair()?;
                    vec![a.clone(), b.clone()]
                };
                let mut images =
                    kernel(generated, &options, &leg.base, &deltas, KernelSectors::All)?;
                Ok(if channels == 1 {
                    Density::restricted(images.remove(0))
                } else {
                    let beta = images.remove(1);
                    Density::unrestricted(images.remove(0), beta)
                })
            };
            solver::solve(
                &leg.system,
                &mut apply,
                &Amplitude::from_ov_matrices(&leg.system, &rhs.iter().collect::<Vec<_>>())?,
                &format!("dchi/dR second B direction {index}"),
                config,
            )?
        };
        max_residual = max_residual.max(solution.residual);
        converged &= solution.converged;
        warnings.extend(solution.warnings);
        let second = solution.amplitudes.to_ov_matrices(&leg.system)?;
        let at = reference.evaluate(&direction, &first, &second)?;
        let scale = largest(&rhs).max(1.0e-12);
        stationarity_residual = stationarity_residual
            .max(
                largest(&reference.stationarity(&direction, &at, 1)?)
                    / largest(&first).max(1.0e-12),
            )
            .max(largest(&reference.stationarity(&direction, &at, 2)?) / scale);
        coefficients.push(second_order_gradient(
            &reference, &frozen, &direction, vector, &at,
        )?);
    }
    if !(stationarity_residual <= STATIONARITY_LIMIT) {
        converged = false;
        warnings.push(format!(
            "WARNING [dchi/dR] the second-order magnetic state misses stationarity by \
             {stationarity_residual:.3e} (limit {STATIONARITY_LIMIT:.0e})"
        ));
    }

    let (derivative, isotropic, translation_residual) = tensor_derivative(&coefficients);
    Ok(MagnetizabilityGradient {
        derivative,
        isotropic,
        translation_residual,
        stationarity_residual,
        max_cg_residual: max_residual,
        solve_count: 3 + vectors.len(),
        model,
        reference: leg.reference,
        converged,
        warnings,
        route: "analytic second-order magnetic state; Hellmann-Feynman nuclear derivative",
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    /// The five-node extraction is an identity, not a difference quotient:
    /// rescaling the nodes by a factor of eight must not move the result.
    #[test]
    fn the_exchange_coefficients_do_not_depend_on_the_node_spacing() {
        let atoms = [
            (8, [0.05, -0.02, 0.11]),
            (1, [1.45, 0.20, -0.95]),
            (1, [-1.38, 0.31, -0.99]),
        ]
        .map(|(atomic_number, position)| Atom {
            atomic_number,
            position,
        })
        .to_vec();
        let molecule = Molecule::with_charge_and_multiplicity(atoms, 0, 1).unwrap();
        let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let state = calculator
            .generate_scf_state(
                &molecule,
                GeneratedScfOptions {
                    include_derivative_buffers: true,
                    ..GeneratedScfOptions::default()
                },
            )
            .unwrap();
        let config = ResponseSolverConfig {
            tolerance: 1.0e-12,
            ..ResponseSolverConfig::default()
        };
        let at = |factor| {
            geometry_gradient(
                &calculator,
                &state,
                MagneticModel::LondonPhasePlusTmag,
                &config,
                factor,
            )
            .unwrap()
            .derivative
        };
        let (narrow, wide) = (at(0.25), at(2.0));
        let flat =
            |x: &[[[f64; 3]; 3]]| -> Vec<f64> { x.iter().flatten().flatten().copied().collect() };
        let (narrow, wide) = (flat(&narrow), flat(&wide));
        let size = narrow.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let worst = narrow
            .iter()
            .zip(&wide)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst < 1.0e-10 * size, "{worst:e} of {size:e}");
    }
}
