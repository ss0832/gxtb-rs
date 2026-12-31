// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Geometry derivatives of the covariant unified exchange.

use super::{SpinBlockDensity, invalid};
use crate::calculator::ElectronicState;
use crate::error::Result;
use crate::formula::fock::{
    kfock_stage_density_adjoint_with_metrics, kfock_stage_kernel_adjoints_with_metrics,
    kfock_stage_with_metrics, kfock_with_adjoint_seed,
};
use crate::hessian::frozen_bocorr_molecular::bocorr_pair_kernel;
use crate::hessian::overlap::RawOverlapHessianContext;
use crate::integrals::{
    GeneratedSccPotential, GeneratedScfState, dynamic_ofx_lambda_response_potential,
};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::ParameterStore;
use crate::scf::{add_shell_potential_to_ao, mulliken_shell_populations};
use crate::spin::noncollinear::{ComplexBlock, SpinBlockOperator};

struct ExchangeGeometry<'a> {
    potential: &'a GeneratedSccPotential,
    overlap: &'a Matrix,
    gamma: Matrix,
    bond: Matrix,
    lambda: Matrix,
    ri: Vec<f64>,
    base_lambda: Matrix,
    kq: Vec<f64>,
    ao_atom: Vec<usize>,
    shell_rep: Vec<usize>,
    atom_rep: Vec<usize>,
}

impl<'a> ExchangeGeometry<'a> {
    fn new(potential: &'a GeneratedSccPotential, state: &ElectronicState) -> Result<Self> {
        let raw = potential
            .unified_exchange_kernel_inputs(
                state
                    .charge_shell_charges
                    .as_deref()
                    .ok_or_else(|| invalid("missing shell charges"))?,
            )
            .ok_or_else(|| invalid("requires unified exchange"))?;
        let nao = potential.overlap.nrows();
        let mut atom_rep = vec![nao; raw.k_atom.nrows()];
        for (ao, &atom) in raw.ao_atom.iter().enumerate() {
            atom_rep[atom] = atom_rep[atom].min(ao);
        }
        let ao_base = potential
            .ofx_lambda
            .as_ref()
            .ok_or_else(|| invalid("missing base lambda"))?;
        let ao_kq = potential
            .ofx_kq
            .as_ref()
            .ok_or_else(|| invalid("missing exchange charge scaling"))?;
        let base_lambda = reduce(ao_base, &raw.rep);
        let kq = raw.rep.iter().map(|&ao| ao_kq[ao]).collect();
        Ok(Self {
            potential,
            overlap: &potential.overlap,
            gamma: raw.g_shell,
            bond: raw.k_atom,
            lambda: raw.shell_lambda,
            ri: raw.ri,
            base_lambda,
            kq,
            ao_atom: raw.ao_atom,
            shell_rep: raw.rep,
            atom_rep,
        })
    }

    fn ri_denominator(&self, shell: usize) -> f64 {
        2.0 * (2.0 * self.potential.shells[shell].angular_momentum as f64 + 1.0)
    }

    fn adjoints(&self, densities: &[(&Matrix, f64)], charge: &Matrix) -> Result<CarrierAdjoints> {
        let nao = self.overlap.nrows();
        let nsh = self.lambda.nrows();
        let mut overlap = Matrix::zeros(nao, nao);
        let mut gamma = Matrix::zeros(nsh, nsh);
        let mut bond = Matrix::zeros(self.bond.nrows(), self.bond.ncols());
        let mut lambda = Matrix::zeros(nsh, nsh);
        for &(density, weight) in densities {
            if density.max_abs() == 0.0 {
                continue;
            }
            let seed = density.scaled(weight);
            let terms = kfock_with_adjoint_seed(
                density,
                self.overlap,
                &self.gamma,
                &self.bond,
                &self.lambda,
                &self.ri,
                &self.potential.ao_shell,
                &self.ao_atom,
                Some(&seed),
            )?;
            overlap.add_assign(&terms.overlap_adjoint)?;
            gamma.add_assign(&terms.gamma_adjoint)?;
            bond.add_assign(&terms.bocorr_adjoint)?;
            lambda.add_assign(&terms.lambda_adjoint)?;
            for shell in 0..nsh {
                lambda[(shell, shell)] += terms.ri_adjoint[shell] / self.ri_denominator(shell);
            }
        }
        // Dynamic lambda is affine in the charge. The charge is itself affine
        // in the overlap at fixed density, so its adjoint joins the metric leg.
        let mut charge_map = Matrix::zeros(nao, nao);
        let mut unit_metric = Matrix::zeros(nao, nao);
        unit_metric.data_mut().fill(1.0);
        add_shell_potential_to_ao(
            &mut charge_map,
            &unit_metric,
            &self.potential.ao_shell,
            &dynamic_ofx_lambda_response_potential(&lambda, &self.base_lambda, &self.kq),
        )?;
        for row in 0..nao {
            for col in 0..nao {
                overlap[(row, col)] += charge_map[(row, col)] * charge[(row, col)];
            }
        }
        Ok(CarrierAdjoints {
            overlap,
            gamma,
            bond,
        })
    }

    fn contract(&self, adjoints: &CarrierAdjoints, tables: [&[Matrix]; 3]) -> Result<Vec<f64>> {
        let [overlap, gamma, bond] = tables;
        (0..overlap.len())
            .map(|coord| {
                Ok(adjoints.overlap.trace_product(&overlap[coord])?
                    + adjoints
                        .gamma
                        .trace_product(&reduce(&gamma[coord], &self.shell_rep))?
                    + adjoints
                        .bond
                        .trace_product(&reduce(&bond[coord], &self.atom_rep))?)
            })
            .collect()
    }

    fn metric_shell_populations(&self, density: &Matrix, metric: &Matrix) -> Result<Vec<f64>> {
        mulliken_shell_populations(
            density,
            metric,
            &self.potential.ao_shell,
            self.lambda.nrows(),
        )
    }

    fn kernel(&self) -> Kernel<'_> {
        Kernel {
            gamma: &self.gamma,
            bond: &self.bond,
            lambda: &self.lambda,
            ri: &self.ri,
        }
    }

    fn directions<'s>(
        &self,
        state: &'s ElectronicState,
        charge: &Matrix,
    ) -> Result<Vec<Direction<'s>>> {
        let [overlap, gamma, bond] = exchange_derivative_buffers(state)?;
        (0..overlap.len())
            .map(|coordinate| {
                let metric = &overlap[coordinate];
                let populations = self.metric_shell_populations(charge, metric)?;
                let nsh = self.lambda.nrows();
                let mut lambda = Matrix::zeros(nsh, nsh);
                for i in 0..nsh {
                    for j in 0..nsh {
                        lambda[(i, j)] = 0.5
                            * self.base_lambda[(i, j)]
                            * (self.kq[i] * populations[i] + self.kq[j] * populations[j]);
                    }
                }
                let ri = (0..nsh)
                    .map(|shell| lambda[(shell, shell)] / self.ri_denominator(shell))
                    .collect();
                Ok(Direction {
                    metric,
                    gamma: reduce(&gamma[coordinate], &self.shell_rep),
                    bond: reduce(&bond[coordinate], &self.atom_rep),
                    lambda,
                    ri,
                })
            })
            .collect()
    }

    fn stage<'s>(&'s self, metrics: [&'s Matrix; 2], kernel: Kernel<'s>) -> Stage<'s> {
        Stage {
            metrics,
            kernel,
            ao_shell: &self.potential.ao_shell,
            ao_atom: &self.ao_atom,
        }
    }

    fn lambda_potential(
        &self,
        metrics: [&Matrix; 2],
        densities: &[(&Matrix, f64)],
    ) -> Result<Vec<f64>> {
        let nsh = self.lambda.nrows();
        let mut lambda = Matrix::zeros(nsh, nsh);
        // The derivative with respect to lambda is independent of the kernel
        // values because the staged map is linear in each kernel.
        for &(density, weight) in densities {
            if density.max_abs() == 0.0 {
                continue;
            }
            let terms = kfock_stage_kernel_adjoints_with_metrics(
                &density.scaled(weight),
                density,
                metrics,
                &self.gamma,
                &self.bond,
                &self.lambda,
                &self.ri,
                &self.potential.ao_shell,
                &self.ao_atom,
            )?;
            lambda.add_assign(&terms.lambda)?;
            for shell in 0..nsh {
                lambda[(shell, shell)] += terms.ri[shell] / self.ri_denominator(shell);
            }
        }
        Ok(dynamic_ofx_lambda_response_potential(
            &lambda,
            &self.base_lambda,
            &self.kq,
        ))
    }
}

#[derive(Clone, Copy)]
struct Kernel<'a> {
    gamma: &'a Matrix,
    bond: &'a Matrix,
    lambda: &'a Matrix,
    ri: &'a [f64],
}

struct Direction<'a> {
    metric: &'a Matrix,
    gamma: Matrix,
    bond: Matrix,
    lambda: Matrix,
    ri: Vec<f64>,
}

impl Direction<'_> {
    fn kernel(&self) -> Kernel<'_> {
        Kernel {
            gamma: &self.gamma,
            bond: &self.bond,
            lambda: &self.lambda,
            ri: &self.ri,
        }
    }
}

struct Stage<'a> {
    metrics: [&'a Matrix; 2],
    kernel: Kernel<'a>,
    ao_shell: &'a [usize],
    ao_atom: &'a [usize],
}

impl Stage<'_> {
    fn apply(&self, density: &Matrix, adjoint: bool) -> Result<Matrix> {
        let apply = if adjoint {
            kfock_stage_density_adjoint_with_metrics
        } else {
            kfock_stage_with_metrics
        };
        apply(
            density,
            self.metrics,
            self.kernel.gamma,
            self.kernel.bond,
            self.kernel.lambda,
            self.kernel.ri,
            self.ao_shell,
            self.ao_atom,
        )
    }

    fn energy(&self, densities: &[(&Matrix, f64)]) -> Result<f64> {
        densities
            .iter()
            .filter(|(density, _)| density.max_abs() != 0.0)
            .try_fold(0.0, |energy, &(density, weight)| {
                Ok(energy + weight * density.trace_product(&self.apply(density, false)?)?)
            })
    }
}

struct CarrierAdjoints {
    overlap: Matrix,
    gamma: Matrix,
    bond: Matrix,
}

fn reduce(matrix: &Matrix, representatives: &[usize]) -> Matrix {
    let mut reduced = Matrix::zeros(representatives.len(), representatives.len());
    for (i, &row) in representatives.iter().enumerate() {
        for (j, &col) in representatives.iter().enumerate() {
            reduced[(i, j)] = matrix[(row, col)];
        }
    }
    reduced
}

/// The Hermitian block pair in the ring contraction of the exchange is its
/// conjugate transpose. Summing over both orders of the spin labels gives
/// `E_x = -1/4 Σ_{στ} [⟨Re P, L(Re P)⟩ + ⟨Im P, L(Im P)⟩]`.
fn spinor_density_terms(density: &SpinBlockDensity) -> [(&Matrix, f64); 8] {
    [
        (&density.aa.re, -0.25),
        (&density.aa.im, -0.25),
        (&density.ab.re, -0.25),
        (&density.ab.im, -0.25),
        (&density.ba.re, -0.25),
        (&density.ba.im, -0.25),
        (&density.bb.re, -0.25),
        (&density.bb.im, -0.25),
    ]
}

fn exchange_derivative_buffers(state: &ElectronicState) -> Result<[&[Matrix]; 3]> {
    fn get<'a>(buffer: Option<&'a Vec<Matrix>>, name: &str) -> Result<&'a [Matrix]> {
        buffer
            .filter(|table| !table.is_empty())
            .map(Vec::as_slice)
            .ok_or_else(|| invalid(format!("missing {name} derivatives")))
    }
    let derivatives = [
        get(state.overlap_derivatives.as_ref(), "overlap")?,
        get(state.mfx_gamma_derivatives.as_ref(), "exchange gamma")?,
        get(state.mfx_bocorr_derivatives.as_ref(), "bond-order kernel")?,
    ];
    if derivatives[1..]
        .iter()
        .any(|buffer| buffer.len() != derivatives[0].len())
    {
        return Err(invalid(
            "exchange derivative buffers have different lengths",
        ));
    }
    Ok(derivatives)
}

/// `⟨adjoint, d(S, γ, κ)⟩` of the spinor exchange minus the closed-shell
/// exchange of the total density, along every derivative of `tables`
/// (overlap, exchange kernel, bond-order kernel); the state's Cartesian
/// buffers when absent.
pub(super) fn gradient_correction(
    generated: &GeneratedScfState,
    state: &ElectronicState,
    density: &SpinBlockDensity,
    tables: Option<[&[Matrix]; 3]>,
) -> Result<Vec<f64>> {
    let geometry = ExchangeGeometry::new(&generated.scc_potential, state)?;
    let charge = density.charge_density()?;
    let mut terms = spinor_density_terms(density).to_vec();
    // Remove the closed-shell exchange already present in the scalar
    // energy assembly. Its value for a symmetric charge density is
    // `-⟨P, L(P)⟩/8`, with the same charge-dependent lambda.
    terms.push((&charge, 0.125));
    let adjoints = geometry.adjoints(&terms, &charge)?;
    geometry.contract(
        &adjoints,
        match tables {
            Some(tables) => tables,
            None => exchange_derivative_buffers(state)?,
        },
    )
}

/// The quadratic form `weight ⟨density, L(density)⟩` of the unified exchange,
/// `density` symmetric or antisymmetric, with the exchange kernel of the
/// ground state: its derivative along every coordinate at fixed densities. The
/// state keeps its derivative buffers.
pub(crate) fn quadratic_form_gradient(
    potential: &GeneratedSccPotential,
    state: &ElectronicState,
    density: &Matrix,
    weight: f64,
    ground: &Matrix,
) -> Result<Vec<f64>> {
    let geometry = ExchangeGeometry::new(potential, state)?;
    let adjoints = geometry.adjoints(&[(density, weight)], ground)?;
    geometry.contract(&adjoints, exchange_derivative_buffers(state)?)
}

/// The derivative of the same form with respect to the density of the ground
/// state, which enters through the shell charges of the exchange kernel.
pub(crate) fn quadratic_form_density_derivative(
    potential: &GeneratedSccPotential,
    state: &ElectronicState,
    density: &Matrix,
    weight: f64,
) -> Result<Matrix> {
    let geometry = ExchangeGeometry::new(potential, state)?;
    let s = geometry.overlap;
    let shells = geometry.lambda_potential([s, s], &[(density, weight)])?;
    let mut out = Matrix::zeros(s.nrows(), s.ncols());
    add_shell_potential_to_ao(&mut out, s, &potential.ao_shell, &shells)?;
    Ok(out)
}

/// Explicit derivative of the spinor exchange Fock at fixed AO spin density.
pub(super) fn fock_derivatives(
    generated: &GeneratedScfState,
    state: &ElectronicState,
    density: &SpinBlockDensity,
) -> Result<Vec<SpinBlockOperator>> {
    let geometry = ExchangeGeometry::new(&generated.scc_potential, state)?;
    let s = geometry.overlap;
    let terms = spinor_density_terms(density);
    let base_potential = geometry.lambda_potential([s, s], &terms)?;
    let charge = density.charge_density()?;
    geometry
        .directions(state, &charge)?
        .iter()
        .map(|direction| {
            let d = direction.metric;
            let stages = [
                geometry.stage([d, s], geometry.kernel()),
                geometry.stage([s, d], geometry.kernel()),
                geometry.stage([s, s], direction.kernel()),
            ];
            let differentiate = |block: &ComplexBlock| -> Result<ComplexBlock> {
                let part = |matrix: &Matrix| -> Result<Matrix> {
                    let n = matrix.nrows();
                    let mut fock = Matrix::zeros(n, n);
                    if matrix.max_abs() != 0.0 {
                        for stage in &stages {
                            // The density-adjoint API takes the transpose of the
                            // Frobenius sensitivity as its argument.
                            fock.add_assign(&stage.apply(matrix, false)?)?;
                            fock.add_assign(&stage.apply(&matrix.transpose(), true)?)?;
                        }
                    }
                    Ok(fock.scaled(-0.25))
                };
                Ok(ComplexBlock {
                    re: part(&block.re)?,
                    im: part(&block.im)?,
                })
            };
            let mut direct = SpinBlockDensity {
                aa: differentiate(&density.aa)?,
                ab: differentiate(&density.ab)?,
                ba: differentiate(&density.ba)?,
                bb: differentiate(&density.bb)?,
            };
            // Restrict the derivative to variations of a Hermitian spin density.
            direct.hermitize();
            let left = geometry.lambda_potential([d, s], &terms)?;
            let right = geometry.lambda_potential([s, d], &terms)?;
            let response: Vec<f64> = left.iter().zip(right.iter()).map(|(l, r)| l + r).collect();
            let mut shift = Matrix::zeros(s.nrows(), s.ncols());
            let ao_shell = &geometry.potential.ao_shell;
            add_shell_potential_to_ao(&mut shift, s, ao_shell, &response)?;
            add_shell_potential_to_ao(&mut shift, d, ao_shell, &base_potential)?;
            direct.aa.re.add_assign(&shift)?;
            direct.bb.re.add_assign(&shift)?;
            Ok(SpinBlockOperator {
                aa: direct.aa,
                ab: direct.ab,
                ba: direct.ba,
                bb: direct.bb,
            })
        })
        .collect()
}

/// Replace the restricted frozen exchange Hessian in the scalar assembly.
pub(super) fn hessian_correction(
    parameters: &ParameterStore,
    molecule: &Molecule,
    generated: &GeneratedScfState,
    state: &ElectronicState,
    density: &SpinBlockDensity,
    curvature: &RawOverlapHessianContext,
) -> Result<Matrix> {
    let geometry = ExchangeGeometry::new(&generated.scc_potential, state)?;
    let s = geometry.overlap;
    let charge = density.charge_density()?;
    let mut terms = spinor_density_terms(density).to_vec();
    terms.push((&charge, 0.125));
    let adjoints = geometry.adjoints(&terms, &charge)?;
    let directions = geometry.directions(state, &charge)?;
    let mut matrix = curvature.contract(&adjoints.overlap)?;

    let shifts = state.nn_shift_view();
    let gamma_curvature = crate::integrals::mfx_gamma_second_derivatives(
        &parameters.gxtb_with_shifts(shifts),
        curvature.shells(),
        molecule.len(),
        molecule.cell(),
    )?;
    for (a, da) in directions.iter().enumerate() {
        for (b, db) in directions.iter().enumerate().take(a + 1) {
            let [sa, sb] = [da.metric, db.metric];
            // Six cross terms of the trilinear map (S_left, S_right, K).
            let stages = [
                geometry.stage([sa, sb], geometry.kernel()),
                geometry.stage([sb, sa], geometry.kernel()),
                geometry.stage([sa, s], db.kernel()),
                geometry.stage([s, sa], db.kernel()),
                geometry.stage([sb, s], da.kernel()),
                geometry.stage([s, sb], da.kernel()),
            ];
            let mut value = adjoints.gamma.trace_product(&gamma_curvature[a][b])?;
            for stage in &stages {
                value += stage.energy(&terms)?;
            }
            matrix[(a, b)] += value;
            if a != b {
                matrix[(b, a)] += value;
            }
        }
    }
    // On a molecule the bond-order kernel depends on one pair distance.
    for i in 0..molecule.len() {
        for j in 0..i {
            let weight = adjoints.bond[(i, j)] + adjoints.bond[(j, i)];
            let kernel = bocorr_pair_kernel(parameters, shifts, molecule, i, j)?;
            if (kernel.value - geometry.bond[(i, j)]).abs() > 1.0e-10 {
                return Err(invalid(
                    "the bond-order curvature does not match the SCF kernel",
                ));
            }
            let r = molecule.distance(i, j);
            if r <= 1.0e-12 && kernel.cartesian.is_none() {
                return Err(invalid("coincident nuclei in the bond-order curvature"));
            }
            let unit = molecule
                .displacement(i, j)
                .map(|component| if r > 1.0e-12 { component / r } else { 0.0 });
            for a in 0..3 {
                for b in 0..3 {
                    let radial = unit[a] * unit[b];
                    let transverse = if a == b { 1.0 - radial } else { -radial };
                    let value = weight
                        * match kernel.cartesian.as_ref() {
                            Some((_, curvature)) => curvature[a][b],
                            None => kernel.d2_r * radial + kernel.d_r * transverse / r,
                        };
                    matrix[(3 * i + a, 3 * i + b)] += value;
                    matrix[(3 * i + a, 3 * j + b)] -= value;
                    matrix[(3 * j + a, 3 * i + b)] -= value;
                    matrix[(3 * j + a, 3 * j + b)] += value;
                }
            }
        }
    }
    Ok(matrix)
}
