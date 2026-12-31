// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Pure magnetic fourth response, `X_abcd = -d^4E/dB_a dB_b dB_c dB_d`.
//!
//! The pair-midpoint London Hamiltonian is the one used by `magnetizability`
//! and finite-field SCF. This is not the mixed Cotton-Mouton `eta(B,B,F,F)`.
//! Time reversal makes `P_eff(B)` even. Consequently its fourth energy
//! coefficient needs only the pair-local Fock and Hessian at zero field.
//! Complex exchange, ACP and Tmag are contracted as truncated Taylor series.
//!
//! Occupied spaces are parametrized by `V = C_o + i t C_v K1 + t^2 C_v K2`.
//! `P = f V (V^dagger S(t) V)^-1 V^dagger` enforces the moving metric to
//! fourth order. Stationarity (the 2n+1 rule, n=2) makes these two response
//! orders sufficient for E4. E4 is exactly quadratic in K2; its linear term
//! is extracted by an algebraic polarization identity, with no small field
//! or finite-difference derivative. The usual coupled CPSCF solves its
//! stationary point. Fifteen directions determine the symmetric rank-four
//! tensor; separate directions measure the reconstruction residual.
//!
//! Molecular restricted and collinear unrestricted integer occupations.
//! Spin Zeeman is excluded: the permanent collinear moment proportional to
//! |B| is not differentiable at zero. Magnetic units are Gaussian atomic
//! units, as in `field::TESLA_PER_ATOMIC_UNIT`. Absolute magnetic accuracy
//! remains experimental for the valence-only g-xTB Hamiltonian.

use super::field::{
    LondonPhase, LondonPhaseModel, MagneticFieldOptions, acp_projector_row_owners,
    magnetic_geometry_seeds, magnetic_unrestricted_geometry_seeds, tmag_blocks,
};
use super::giao::MagneticModel;
use super::gradient::acp_phase_angles;
use super::scf_complex::{
    ComplexMatrix, ExchangeInputs, complex_onsite_diagonal_add, complex_onsite_fx_hadamard_add,
    exchange_inputs,
};
use super::susceptibility::{
    ImaginarySector, MagneticOperators, MagnetizabilityReference, ReferenceDensities,
    UnrestrictedImaginarySector,
};
use crate::error::{GxtbError, Result};
use crate::formula::fock::{atom_hadamard_add, onsite_ri_hadamard_add, shell_hadamard_add};
use crate::hessian::cpscf::{
    KernelSectors, OccVirtResponsePropagator, cpscf_analytic_kernel_apply_sectors,
    refuse_smeared_reference,
};
use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply_sectors;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::response::assembly_2np1::unrestricted_system;
use crate::response::solver::{self, Amplitude, Density, ResponseSystem};
use crate::response::solver_config::ResponseSolverConfig;

type Series = [ComplexMatrix; 5];
pub type MagneticFourthTensor = [[[[f64; 3]; 3]; 3]; 3];

/// Analytic pure magnetic fourth derivative with explicit convergence data.
#[derive(Clone, Debug, PartialEq)]
pub struct Hypermagnetizability {
    /// `X_abcd` in Gaussian magnetic atomic units, all 81 Cartesian entries.
    pub tensor: MagneticFourthTensor,
    /// Uniform orientation average, `(1/5) sum_ab X_aabb`.
    pub isotropic_average: f64,
    pub max_abs: f64,
    /// Second magnetic derivative from the same Taylor energy, for cross checks.
    pub magnetizability: [[f64; 3]; 3],
    /// Independent directional fourth coefficients versus the reconstructed tensor.
    pub reconstruction_residual: f64,
    pub max_cg_residual: f64,
    /// Three first-order and eighteen directional second-order coupled solves.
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
fn constant(m: Matrix) -> Series {
    let mut out = zeros(m.nrows(), m.ncols());
    out[0] = ComplexMatrix::from_real(m);
    out
}
fn ones(rows: usize, cols: usize) -> Matrix {
    let mut out = Matrix::zeros(rows, cols);
    for r in 0..rows {
        for c in 0..cols {
            out[(r, c)] = 1.0;
        }
    }
    out
}
fn add_scaled(out: &mut Series, other: &Series, scale: f64) -> Result<()> {
    for k in 0..5 {
        out[k].add_assign(&other[k].scaled(scale))?;
    }
    Ok(())
}
fn product(a: &Series, b: &Series) -> Result<Series> {
    let mut out = zeros(a[0].nrows(), b[0].ncols());
    for k in 0..5 {
        for j in 0..=k {
            out[k].add_assign(&a[j].mul(&b[k - j])?)?;
        }
    }
    Ok(out)
}
fn adjoint(a: &Series) -> Series {
    std::array::from_fn(|k| a[k].adjoint())
}
fn trace_coefficient(a: &Series, b: &Series, k: usize) -> Result<f64> {
    let mut out = 0.0;
    for j in 0..=k {
        out += a[j].trace_product_real(&b[k - j])?;
    }
    Ok(out)
}

/// Coefficients of `exp(i t theta) o base`, including the 1/k! convention.
fn phase_series(base: &Matrix, theta: &Matrix) -> Series {
    let mut out = zeros(base.nrows(), base.ncols());
    for r in 0..base.nrows() {
        for c in 0..base.ncols() {
            let mut coefficient = base[(r, c)];
            for k in 0..5 {
                if k > 0 {
                    coefficient *= theta[(r, c)] / k as f64;
                }
                match k % 4 {
                    0 => out[k].re[(r, c)] = coefficient,
                    1 => out[k].im[(r, c)] = coefficient,
                    2 => out[k].re[(r, c)] = -coefficient,
                    _ => out[k].im[(r, c)] = -coefficient,
                }
            }
        }
    }
    out
}

fn density_series(
    prop: &OccVirtResponsePropagator,
    first: &Matrix,
    second: &Matrix,
    metric: &Series,
) -> Result<Series> {
    let occupied = prop.occupied_indices();
    let coefficients = &prop.orbital_coefficients;
    let nao = coefficients.nrows();
    let mut v = zeros(nao, occupied.len());
    for (col, &i) in occupied.iter().enumerate() {
        for mu in 0..nao {
            v[0].re[(mu, col)] = coefficients[(mu, i)];
            for &a in prop.virtuals() {
                v[1].im[(mu, col)] += coefficients[(mu, a)] * first[(a, i)];
                v[2].re[(mu, col)] += coefficients[(mu, a)] * second[(a, i)];
            }
        }
    }
    let mut x = product(&product(&adjoint(&v), metric)?, &v)?;
    // The zero coefficient is the identity in the converged MO metric.
    // Its eigensolver roundoff is not a Taylor perturbation.
    x[0] = ComplexMatrix::zeros(occupied.len(), occupied.len());
    let mut inverse = constant(Matrix::identity(occupied.len()));
    let mut power = inverse.clone();
    for order in 1..=4 {
        power = product(&power, &x)?;
        add_scaled(
            &mut inverse,
            &power,
            if order % 2 == 0 { 1.0 } else { -1.0 },
        )?;
    }
    let mut density = product(&product(&v, &inverse)?, &adjoint(&v))?;
    let occupation = occupied
        .first()
        .map(|&i| prop.occupations[i])
        .unwrap_or(1.0);
    for entry in &mut density {
        *entry = entry.scaled(occupation);
    }
    Ok(density)
}

fn effective_series(p: &Series, theta: &Matrix) -> Series {
    let inverse_phase = phase_series(&ones(theta.nrows(), theta.ncols()), &theta.scaled(-1.0));
    let mut out = zeros(theta.nrows(), theta.ncols());
    for k in 0..5 {
        for j in 0..=k {
            for r in 0..theta.nrows() {
                for c in 0..theta.ncols() {
                    out[k].re[(r, c)] += p[j].re[(r, c)] * inverse_phase[k - j].re[(r, c)]
                        - p[j].im[(r, c)] * inverse_phase[k - j].im[(r, c)];
                }
            }
        }
    }
    out
}

/// The same three linear exchange passes as production, convolved in Taylor order.
fn exchange_energy(
    p: &Series,
    s: &Series,
    lambda: &[Matrix; 5],
    ri: &[Vec<f64>; 5],
    inputs: &ExchangeInputs,
    ao_shell: &[usize],
    k: usize,
) -> Result<f64> {
    let n = p[0].nrows();
    let map = |x: &Series, pass: usize| -> Result<Series> {
        let mut out = zeros(n, n);
        for degree in 0..5 {
            shell_hadamard_add(
                &mut out[degree].re,
                &x[degree].re,
                &inputs.kernel.g_shell,
                ao_shell,
            );
            shell_hadamard_add(
                &mut out[degree].im,
                &x[degree].im,
                &inputs.kernel.g_shell,
                ao_shell,
            );
            if pass == 0 {
                atom_hadamard_add(
                    &mut out[degree].re,
                    &x[degree].re,
                    &inputs.kernel.k_atom,
                    &inputs.kernel.ao_atom,
                );
                atom_hadamard_add(
                    &mut out[degree].im,
                    &x[degree].im,
                    &inputs.kernel.k_atom,
                    &inputs.kernel.ao_atom,
                );
            }
            for j in 0..=degree {
                complex_onsite_fx_hadamard_add(
                    &mut out[degree],
                    &x[degree - j],
                    &lambda[j],
                    &ri[j],
                    ao_shell,
                    &inputs.kernel.ao_atom,
                );
                onsite_ri_hadamard_add(&mut out[degree].re, &x[degree - j].re, &ri[j], ao_shell);
                onsite_ri_hadamard_add(&mut out[degree].im, &x[degree - j].im, &ri[j], ao_shell);
                complex_onsite_diagonal_add(
                    &mut out[degree],
                    &x[degree - j],
                    0.5,
                    &lambda[j],
                    ao_shell,
                    &inputs.kernel.ao_atom,
                );
            }
        }
        Ok(out)
    };
    let t1 = product(s, p)?;
    let mut k1 = product(&t1, s)?;
    for entry in &mut k1 {
        *entry = entry.scaled(0.5);
    }
    let p2 = map(&t1, 0)?;
    let kbase = map(&k1, 1)?;
    let p3 = map(p, 2)?;
    let mut t = p2;
    add_scaled(&mut t, &product(s, &p3)?, 0.5)?;
    let mut stage = kbase;
    add_scaled(&mut stage, &product(&t, s)?, 1.0)?;
    let mut fock = stage.clone();
    add_scaled(&mut fock, &adjoint(&stage), 1.0)?;
    for entry in &mut fock {
        *entry = entry.scaled(-0.125);
    }
    Ok(0.5 * trace_coefficient(p, &fock, k)?)
}

struct Direction {
    theta: Matrix,
    metric: Series,
    acp: Series,
    tmag: Series,
    first: Vec<Matrix>,
}

impl Direction {
    fn new(
        generated: &GeneratedScfState,
        options: &GeneratedScfOptions,
        model: MagneticModel,
        vector: [f64; 3],
        first: &[[Matrix; 3]],
    ) -> Result<Self> {
        let potential = &generated.scc_potential;
        let phase = LondonPhase::new(potential, vector, LondonPhaseModel::PairMidpoint)?;
        let n = potential.overlap.nrows();
        let mut acp = zeros(n, n);
        if let Some(rows) = potential.acp_projector_overlap.as_ref() {
            let owners = acp_projector_row_owners(potential, options, rows.nrows())?;
            let centers: Vec<[f64; 3]> = owners.iter().map(|(_, r)| *r).collect();
            let angles = acp_phase_angles(&centers, &phase.ao_center, vector);
            let row_series = phase_series(rows, &angles);
            let mut weighted = row_series.clone();
            for entry in &mut weighted {
                for row in 0..rows.nrows() {
                    let weight = potential
                        .acp_projector_weights
                        .as_ref()
                        .map(|w| w[row])
                        .unwrap_or(1.0);
                    for col in 0..n {
                        entry.re[(row, col)] *= weight;
                        entry.im[(row, col)] *= weight;
                    }
                }
            }
            acp = product(&adjoint(&row_series), &weighted)?;
        }
        let mut tmag = zeros(n, n);
        if model == MagneticModel::LondonPhasePlusTmag {
            let blocks = tmag_blocks(potential, vector)?;
            let phases = phase_series(&ones(n, n), &phase.angle);
            for k in 1..5 {
                for r in 0..n {
                    for c in 0..n {
                        // Tmag linear coefficient is -i L/(2c).
                        tmag[k].re[(r, c)] +=
                            phases[k - 1].im[(r, c)] * blocks.paramagnetic[(r, c)];
                        tmag[k].im[(r, c)] -=
                            phases[k - 1].re[(r, c)] * blocks.paramagnetic[(r, c)];
                        if k >= 2 {
                            tmag[k].re[(r, c)] +=
                                phases[k - 2].re[(r, c)] * blocks.diamagnetic[(r, c)];
                            tmag[k].im[(r, c)] +=
                                phases[k - 2].im[(r, c)] * blocks.diamagnetic[(r, c)];
                        }
                    }
                }
            }
        }
        let first = first
            .iter()
            .map(|axes| {
                let mut out = axes[0].scaled(vector[0]);
                out.add_scaled_assign(&axes[1], vector[1])?;
                out.add_scaled_assign(&axes[2], vector[2])?;
                Ok(out)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            metric: phase_series(&potential.overlap, &phase.angle),
            theta: phase.angle,
            acp,
            tmag,
            first,
        })
    }
}

pub(super) fn kernel(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    base: &[Matrix],
    deltas: &[Matrix],
    sectors: KernelSectors,
) -> Result<Vec<Matrix>> {
    if base.len() == 1 {
        Ok(vec![cpscf_analytic_kernel_apply_sectors(
            &generated.electronic_state,
            &mut generated.scc_potential,
            options,
            &deltas[0],
            sectors,
        )?])
    } else {
        let (a, b) = ucphf_analytic_kernel_apply_sectors(
            &generated.electronic_state,
            &mut generated.scc_potential,
            options,
            &base[0],
            &base[1],
            &deltas[0],
            &deltas[1],
            sectors,
        )?;
        Ok(vec![a, b])
    }
}

fn energy_coefficient(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    props: &[OccVirtResponsePropagator],
    base: &[Matrix],
    pair_fock: &[Matrix],
    direction: &Direction,
    second: &[Matrix],
    k: usize,
) -> Result<f64> {
    let densities = props
        .iter()
        .enumerate()
        .map(|(s, prop)| density_series(prop, &direction.first[s], &second[s], &direction.metric))
        .collect::<Result<Vec<_>>>()?;
    let effective = densities
        .iter()
        .map(|p| effective_series(p, &direction.theta))
        .collect::<Vec<_>>();
    let d2 = effective
        .iter()
        .map(|p| p[2].re.clone())
        .collect::<Vec<_>>();
    let mut energy = 0.0;
    for s in 0..props.len() {
        energy += effective[s][k].re.trace_product(&pair_fock[s])?;
    }
    if k == 4 {
        let images = kernel(generated, options, base, &d2, KernelSectors::PairLocalOnly)?;
        for s in 0..props.len() {
            energy += 0.5 * d2[s].trace_product(&images[s])?;
        }
    }
    let potential = &mut generated.scc_potential;
    let mut total = densities[0].clone();
    for density in densities.iter().skip(1) {
        add_scaled(&mut total, density, 1.0)?;
    }
    energy += trace_coefficient(&total, &direction.acp, k)?
        + trace_coefficient(&total, &direction.tmag, k)?;
    let mut effective_total = effective[0].clone();
    for density in effective.iter().skip(1) {
        add_scaled(&mut effective_total, density, 1.0)?;
    }
    let base_q = &potential
        .scc_variables_from_density(&effective_total[0].re)?
        .shell_charges;
    if let Some(inputs) = exchange_inputs(potential, base_q) {
        let nsh = inputs.kernel.shell_lambda.nrows();
        let mut lambda: [Matrix; 5] = std::array::from_fn(|_| Matrix::zeros(nsh, nsh));
        let mut ri: [Vec<f64>; 5] = std::array::from_fn(|_| vec![0.0; nsh]);
        lambda[0] = inputs.kernel.shell_lambda.clone();
        ri[0] = inputs.kernel.ri.clone();
        for degree in [2, 4] {
            let dq = crate::scf::mulliken_shell_charges(
                &vec![0.0; nsh],
                &effective_total[degree].re,
                &potential.overlap,
                &potential.ao_shell,
            )?;
            for a in 0..nsh {
                for b in 0..nsh {
                    lambda[degree][(a, b)] = -0.5
                        * inputs.base_shell_lambda[(a, b)]
                        * (inputs.kq_shell[a] * dq[a] + inputs.kq_shell[b] * dq[b]);
                }
            }
            for a in 0..nsh {
                ri[degree][a] =
                    lambda[degree][(a, a)] / (2.0 * (2.0 * inputs.shell_angular[a] + 1.0));
            }
        }
        let scale = if props.len() == 2 { 2.0 } else { 1.0 };
        for density in &densities {
            energy += scale
                * exchange_energy(
                    density,
                    &direction.metric,
                    &lambda,
                    &ri,
                    &inputs,
                    &potential.ao_shell,
                    k,
                )?;
        }
    }
    if !energy.is_finite() {
        return Err(GxtbError::InvalidInput(
            "hypermagnetizability: non-finite Taylor energy".into(),
        ));
    }
    Ok(energy)
}

/// Contract a Cartesian tensor against four copies of a direction vector.
pub fn fourth_directional(tensor: &MagneticFourthTensor, v: [f64; 3]) -> f64 {
    let mut out = 0.0;
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                for d in 0..3 {
                    out += tensor[a][b][c][d] * v[a] * v[b] * v[c] * v[d];
                }
            }
        }
    }
    out
}

fn set_symmetric(t: &mut MagneticFourthTensor, mut indices: [usize; 4], value: f64) {
    indices.sort_unstable();
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                for d in 0..3 {
                    let mut candidate = [a, b, c, d];
                    candidate.sort_unstable();
                    if candidate == indices {
                        t[a][b][c][d] = value;
                    }
                }
            }
        }
    }
}

pub(super) fn tensor_from_directions(values: &[f64]) -> MagneticFourthTensor {
    let mut t = [[[[0.0; 3]; 3]; 3]; 3];
    for a in 0..3 {
        set_symmetric(&mut t, [a, a, a, a], values[a]);
    }
    for (slot, (a, b)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
        let plus = values[3 + slot * 3] - values[a] - values[b];
        let minus = values[4 + slot * 3] - values[a] - values[b];
        let even = (plus + minus) / 12.0;
        let odd_sum = (plus - minus) / 8.0;
        let two = values[5 + slot * 3] - values[a] - 16.0 * values[b] - 24.0 * even;
        let odd_b = (two - 8.0 * odd_sum) / 24.0;
        set_symmetric(&mut t, [a, a, b, b], even);
        set_symmetric(&mut t, [a, a, a, b], odd_sum - odd_b);
        set_symmetric(&mut t, [a, b, b, b], odd_b);
    }
    let residual: [f64; 3] = std::array::from_fn(|i| {
        let v = [[1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [1.0, -1.0, 1.0]][i];
        values[12 + i] - fourth_directional(&t, v)
    });
    let w = (residual[0] + residual[1]) / 24.0;
    let v = (residual[0] + residual[2]) / 24.0;
    let u = residual[0] / 12.0 - v - w;
    set_symmetric(&mut t, [0, 0, 1, 2], u);
    set_symmetric(&mut t, [0, 1, 1, 2], v);
    set_symmetric(&mut t, [0, 1, 2, 2], w);
    t
}

/// The zero-field reference and the three first-order magnetic amplitudes
/// that a higher magnetic derivative starts from.
pub(super) struct FirstOrderReference {
    /// One propagator per spin channel (a single one for a closed shell).
    pub(super) props: Vec<OccVirtResponsePropagator>,
    /// The reference density of every channel.
    pub(super) base: Vec<Matrix>,
    /// `K1` per channel and field axis: `U^B = i K1`.
    pub(super) first: Vec<[Matrix; 3]>,
    pub(super) system: ResponseSystem<f64>,
    pub(super) reference: MagnetizabilityReference,
    /// The pair-local Fock per channel WITHOUT the shell potential of the
    /// dynamic-OFX `lambda(q)` chain, which belongs to the exchange energy.
    pub(super) pair_fock: Vec<Matrix>,
    pub(super) max_residual: f64,
    pub(super) converged: bool,
    pub(super) warnings: Vec<String>,
}

/// Solve the three first-order magnetic responses on a zero-field reference.
///
/// # Errors
///
/// A state without a converged density or Fock, and whatever the solver and
/// the operator builders refuse.
pub(super) fn first_order_reference(
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
    model: MagneticModel,
    config: &ResponseSolverConfig,
    what: &str,
) -> Result<FirstOrderReference> {
    let electronic = &generated.electronic_state;
    let missing = || {
        GxtbError::InvalidInput(format!("{what} needs a converged density and Fock"))
    };
    let mut warnings = Vec::new();
    let mut max_residual = 0.0_f64;
    let mut converged = true;
    let (props, base, first, system, reference) = if generated.unrestricted_scf.is_some() {
        let uhf = unrestricted_system(generated)?;
        let base = vec![
            electronic.alpha_density.clone().ok_or_else(missing)?,
            electronic.beta_density.clone().ok_or_else(missing)?,
        ];
        let operators = MagneticOperators::build(
            generated,
            options,
            model,
            &ReferenceDensities::Unrestricted {
                alpha: &base[0],
                beta: &base[1],
            },
        )?;
        let sector =
            UnrestrictedImaginarySector::new(generated, &uhf, operators.shell_charges, *config)?;
        let mut first: Vec<[Matrix; 3]> = (0..2)
            .map(|s| {
                std::array::from_fn(|_| {
                    Matrix::zeros(
                        sector.propagator(s).num_orbitals(),
                        sector.propagator(s).num_orbitals(),
                    )
                })
            })
            .collect();
        for axis in 0..3 {
            let response = sector.solve(
                [&operators.phi[0][axis], &operators.phi[1][axis]],
                Some(&operators.sigma[axis]),
                &format!("{what} first B"),
            )?;
            for (s, leg) in response.into_iter().enumerate() {
                max_residual = max_residual.max(leg.residual);
                converged &= leg.converged;
                warnings.extend(leg.warnings);
                first[s][axis] = leg.amplitude;
            }
        }
        let system = ResponseSystem::molecular_unrestricted(&uhf)?;
        let reference = MagnetizabilityReference::Unrestricted {
            alpha_electrons: uhf.alpha.occupied().len(),
            beta_electrons: uhf.beta.occupied().len(),
        };
        (vec![uhf.alpha, uhf.beta], base, first, system, reference)
    } else {
        let base = vec![electronic.density.clone().ok_or_else(missing)?];
        let operators = MagneticOperators::build(
            generated,
            options,
            model,
            &ReferenceDensities::Restricted(&base[0]),
        )?;
        let sector = ImaginarySector::new(generated, operators.shell_charges, *config)?;
        let mut axes = std::array::from_fn(|_| {
            Matrix::zeros(
                sector.propagator().num_orbitals(),
                sector.propagator().num_orbitals(),
            )
        });
        for axis in 0..3 {
            let leg = sector.solve(
                &operators.phi[0][axis],
                Some(&operators.sigma[axis]),
                &format!("{what} first B"),
            )?;
            max_residual = max_residual.max(leg.residual);
            converged &= leg.converged;
            warnings.extend(leg.warnings);
            axes[axis] = leg.amplitude;
        }
        let prop = sector.propagator().clone();
        let system = ResponseSystem::molecular_restricted(&prop)?;
        (
            vec![prop],
            base,
            vec![axes],
            system,
            MagnetizabilityReference::Restricted,
        )
    };
    let magnetic = MagneticFieldOptions {
        model,
        include_spin_zeeman: false,
        include_zero_field_reference: false,
        ..Default::default()
    };
    let seeds = if base.len() == 1 {
        magnetic_geometry_seeds(
            generated,
            options,
            [0.0; 3],
            &magnetic,
            &ComplexMatrix::from_real(base[0].clone()),
        )?
    } else {
        magnetic_unrestricted_geometry_seeds(
            generated,
            options,
            [0.0; 3],
            &magnetic,
            &ComplexMatrix::from_real(base[0].clone()),
            &ComplexMatrix::from_real(base[1].clone()),
        )?
    };
    let mut pair_fock = if let Some(spin) = seeds.spin.as_ref() {
        vec![
            spin.alpha_pair_local_fock.clone(),
            spin.beta_pair_local_fock.clone(),
        ]
    } else {
        vec![seeds.pair_local_fock.clone()]
    };
    // The exchange lambda chain is represented explicitly in the polynomial
    // exchange energy below; remove its shared shell potential here once.
    if let Some(exchange) = seeds.exchange.as_ref() {
        let n = base[0].nrows();
        let mut vsh = Matrix::zeros(n, n);
        crate::scf::add_shell_potential_to_ao(
            &mut vsh,
            &generated.scc_potential.overlap,
            &generated.scc_potential.ao_shell,
            &exchange.shell_response,
        )?;
        for fock in &mut pair_fock {
            fock.add_scaled_assign(&vsh, -1.0)?;
        }
    }
    Ok(FirstOrderReference {
        props,
        base,
        first,
        system,
        reference,
        pair_fock,
        max_residual,
        converged,
        warnings,
    })
}

/// Default response controls, on a converged zero-magnetic-field reference.
pub fn hypermagnetizability(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    model: MagneticModel,
) -> Result<Hypermagnetizability> {
    hypermagnetizability_with_config(generated, options, model, &ResponseSolverConfig::default())
}

pub fn hypermagnetizability_with_config(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    model: MagneticModel,
    config: &ResponseSolverConfig,
) -> Result<Hypermagnetizability> {
    config.validate()?;
    if options.magnetic_field.is_some() || generated.magnetic_field.is_some() {
        return Err(GxtbError::InvalidInput(
            "hypermagnetizability requires a zero-magnetic-field reference".into(),
        ));
    }
    if !generated.scf.converged
        || !generated.scc_converged
        || generated
            .unrestricted_scf
            .as_ref()
            .is_some_and(|s| !s.converged)
    {
        return Err(GxtbError::InvalidInput(
            "hypermagnetizability requires a converged SCF and SCC reference".into(),
        ));
    }
    if crate::diagnostics::flag("DIAG_UHF_OFX_TOTAL") {
        return Err(GxtbError::InvalidInput("hypermagnetizability does not support the DIAG_UHF_OFX_TOTAL diagnostic exchange functional".into()));
    }
    refuse_smeared_reference(&generated.electronic_state, "hypermagnetizability")?;
    if options.include_first_order_onsite_charge
        && !options.include_first_order_onsite_switch_derivative
    {
        return Err(GxtbError::InvalidInput(
            "hypermagnetizability requires the variational first-order onsite switch derivative"
                .into(),
        ));
    }
    if generated.scc_potential.molecule.cell().is_some() {
        return super::periodic::cell_hypermagnetizability(generated, model, config);
    }
    let mut warnings = vec![model.declaration().into(),"MODEL [hypermagnetizability] pure orbital B^4 response; spin-Zeeman excluded; magnetic absolute accuracy is experimental".into()];
    let mut max_residual = 0.0_f64;
    let mut converged = true;
    let FirstOrderReference {
        props,
        base,
        first,
        system,
        reference,
        pair_fock,
        max_residual: first_residual,
        converged: first_converged,
        warnings: first_warnings,
        ..
    } = first_order_reference(generated, options, model, config, "hypermagnetizability")?;
    max_residual = max_residual.max(first_residual);
    converged &= first_converged;
    warnings.extend(first_warnings);
    let mut vectors = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        for sign in [1.0, -1.0, 2.0] {
            let mut v = [0.0; 3];
            v[a] = 1.0;
            v[b] = sign;
            vectors.push(v);
        }
    }
    vectors.extend([
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, -1.0, 1.0],
        [0.5, -0.75, 1.25],
        [1.25, 0.25, -0.5],
        [-0.5, 1.5, 0.75],
    ]);
    let mut fourth = Vec::with_capacity(vectors.len());
    let mut quadratic = Vec::with_capacity(vectors.len());
    for (index, vector) in vectors.iter().copied().enumerate() {
        let direction = Direction::new(generated, options, model, vector, &first)?;
        let mut second: Vec<Matrix> = props
            .iter()
            .map(|p| Matrix::zeros(p.num_orbitals(), p.num_orbitals()))
            .collect();
        let scale = direction
            .first
            .iter()
            .fold(0.0_f64, |m, u| m.max(u.max_abs()))
            .powi(2)
            .max(1.0e-8);
        let mut rhs = second.clone();
        for s in 0..props.len() {
            for &i in props[s].occupied() {
                for &a in props[s].virtuals() {
                    second[s][(a, i)] = scale;
                    let plus = energy_coefficient(
                        generated, options, &props, &base, &pair_fock, &direction, &second, 4,
                    )?;
                    second[s][(a, i)] = -scale;
                    let minus = energy_coefficient(
                        generated, options, &props, &base, &pair_fock, &direction, &second, 4,
                    )?;
                    second[s][(a, i)] = 0.0;
                    rhs[s][(a, i)] = -(plus - minus) / (4.0 * scale * props[s].occupations[i]);
                }
            }
        }
        let refs = rhs.iter().collect::<Vec<_>>();
        let mut apply = |density: &Density<f64>| -> Result<Density<f64>> {
            let deltas = if props.len() == 1 {
                vec![density.single()?.clone()]
            } else {
                let (a, b) = density.pair()?;
                vec![a.clone(), b.clone()]
            };
            let images = kernel(generated, options, &base, &deltas, KernelSectors::All)?;
            Ok(if images.len() == 1 {
                Density::restricted(images[0].clone())
            } else {
                Density::unrestricted(images[0].clone(), images[1].clone())
            })
        };
        let solution = solver::solve(
            &system,
            &mut apply,
            &Amplitude::from_ov_matrices(&system, &refs)?,
            &format!("hypermagnetizability second B direction {index}"),
            config,
        )?;
        max_residual = max_residual.max(solution.residual);
        converged &= solution.converged;
        warnings.extend(solution.warnings);
        second = solution.amplitudes.to_ov_matrices(&system)?;
        fourth.push(
            -24.0
                * energy_coefficient(
                    generated, options, &props, &base, &pair_fock, &direction, &second, 4,
                )?,
        );
        quadratic.push(
            -2.0 * energy_coefficient(
                generated, options, &props, &base, &pair_fock, &direction, &second, 2,
            )?,
        );
    }
    let tensor = tensor_from_directions(&fourth[..15]);
    let max_abs = tensor
        .iter()
        .flatten()
        .flatten()
        .flatten()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    let mut reconstruction_residual = 0.0_f64;
    for index in 15..vectors.len() {
        let predicted = fourth_directional(&tensor, vectors[index]);
        reconstruction_residual = reconstruction_residual.max(
            (predicted - fourth[index]).abs()
                / predicted
                    .abs()
                    .max(fourth[index].abs())
                    .max(max_abs)
                    .max(1.0e-300),
        );
    }
    if !(reconstruction_residual <= 1.0e-7) {
        return Err(GxtbError::InvalidInput(format!(
            "hypermagnetizability quartic reconstruction residual {reconstruction_residual:e} exceeds 1e-7"
        )));
    }
    let mut isotropic_average = 0.0;
    for a in 0..3 {
        for b in 0..3 {
            isotropic_average += tensor[a][a][b][b] / 5.0;
        }
    }
    let mut magnetizability = [[0.0; 3]; 3];
    for a in 0..3 {
        magnetizability[a][a] = quadratic[a];
    }
    for (slot, (a, b)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
        let value = (quadratic[3 + 3 * slot] - quadratic[a] - quadratic[b]) / 2.0;
        magnetizability[a][b] = value;
        magnetizability[b][a] = value;
    }
    Ok(Hypermagnetizability {
        tensor,
        isotropic_average,
        max_abs,
        magnetizability,
        reconstruction_residual,
        max_cg_residual: max_residual,
        solve_count: 21,
        model,
        reference,
        converged,
        warnings,
        route: "analytic magnetic Taylor energy; stationary second-order CPSCF",
    })
}
