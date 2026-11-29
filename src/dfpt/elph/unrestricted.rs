// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Spin-conserving nuclear perturbations of a collinear BvK reference.

use crate::calculator::GxtbCalculator;
use crate::dfpt::dynmat_q::DynmatQInputs;
use crate::dfpt::ground_state::{BlochGroundState, ReferenceChannel};
use crate::dfpt::phased::{PhasedHomeRow, PhasedLayout, Torus};
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf_uhf::{PreparedUcphfKernel, SpinPair, UcphfSystem};
use crate::hessian::metallic::UnrestrictedSmearedState;
use crate::integrals::GeneratedScfState;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::ResponseSolverConfig;
use crate::response::solver::{
    self, Amplitude, Density, ResponseReport, ResponseSystem, SolveSummary,
};

use super::{CartesianSpinVertexAtQ, CartesianVertexAtQ, mo_vertex};

#[derive(Clone)]
struct NuclearOperator {
    fock: SpinPair,
    overlap: Matrix,
}

impl NuclearOperator {
    fn zeros(nao: usize) -> Self {
        Self {
            fock: SpinPair {
                alpha: Matrix::zeros(nao, nao),
                beta: Matrix::zeros(nao, nao),
            },
            overlap: Matrix::zeros(nao, nao),
        }
    }
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("collinear electron-phonon response needs {what}"))
}

pub(super) fn beta_ground(inputs: &DynmatQInputs) -> Result<BlochGroundState> {
    BlochGroundState::from_supercell_state_for_spin(
        &inputs.state,
        &inputs.supercell.molecule,
        inputs.replication(),
        ReferenceChannel::Beta,
    )
}

enum SpinResponse {
    Integer {
        propagator: UcphfSystem,
        system: ResponseSystem<f64>,
    },
    Smeared(UnrestrictedSmearedState),
}

impl SpinResponse {
    fn density(
        &self,
        operator: &NuclearOperator,
        kernel: &PreparedUcphfKernel<'_>,
        config: &ResponseSolverConfig,
        label: &str,
        report: &mut ResponseReport,
    ) -> Result<SpinPair> {
        match self {
            Self::Integer { propagator, system } => {
                let mut alpha = propagator
                    .alpha
                    .metric_density_response(&operator.overlap)?;
                let mut beta = propagator.beta.metric_density_response(&operator.overlap)?;
                let (image_alpha, image_beta) = kernel.apply(&alpha, &beta)?;
                let mut known_alpha = operator.fock.alpha.clone();
                let mut known_beta = operator.fock.beta.clone();
                known_alpha.add_assign(&image_alpha)?;
                known_beta.add_assign(&image_beta)?;
                let rhs = propagator
                    .geometry_rhs_from_fock_known(&known_alpha, &known_beta, &operator.overlap)?
                    .scaled(-1.0);
                let mut apply = |density: &Density<f64>| {
                    let (pa, pb) = density.pair()?;
                    let (fa, fb) = kernel.apply(pa, pb)?;
                    Ok(Density::unrestricted(fa, fb))
                };
                let solution = solver::solve(
                    system,
                    &mut apply,
                    &Amplitude::from_ov_matrices(system, &[&rhs.alpha, &rhs.beta])?,
                    label,
                    config,
                )?;
                report.absorb(&solution);
                let [u_alpha, u_beta]: [Matrix; 2] = solution
                    .amplitudes
                    .to_ov_matrices(system)?
                    .try_into()
                    .map_err(|_| missing("two orbital-response channels"))?;
                alpha.add_assign(&propagator.alpha.amplitudes_to_ao_density(&u_alpha)?)?;
                beta.add_assign(&propagator.beta.amplitudes_to_ao_density(&u_beta)?)?;
                Ok(SpinPair { alpha, beta })
            }
            Self::Smeared(smeared) => {
                let response = smeared.solve(
                    &operator.fock.alpha,
                    &operator.fock.beta,
                    &operator.overlap,
                    &mut |pa, pb| kernel.apply(pa, pb),
                    label,
                    config,
                )?;
                report.absorb_summary(
                    SolveSummary {
                        perturbation: label.into(),
                        residual: response.residual,
                        iterations: response.iterations,
                        converged: response.converged,
                    },
                    &response.warnings,
                );
                Ok(SpinPair {
                    alpha: response.density_alpha,
                    beta: response.density_beta,
                })
            }
        }
    }
}

/// Partition a q-modulated supercell operator into its home rows. Verify
/// translation covariance before the reduction so a symmetry-broken reference
/// cannot be projected silently onto a primitive Bloch representation.
fn checked_home_rows(
    layout: &PhasedLayout,
    real: &Matrix,
    imaginary: &Matrix,
    label: &str,
    require_covariance: bool,
) -> Result<PhasedHomeRow> {
    let home = PhasedHomeRow::from_supercell_home_rows(layout, real, imaginary)?;
    let n = layout.nao();
    let torus = layout.torus();
    let mut defect = 0.0_f64;
    let mut scale = 0.0_f64;
    for row in 0..real.nrows() {
        let row_cell = row / n;
        let phase = layout.phase(row_cell);
        for column in 0..real.ncols() {
            let actual = faer::c64::new(real[(row, column)], imaginary[(row, column)]);
            if !actual.re.is_finite() || !actual.im.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "non-finite {label} response"
                )));
            }
            let expected = phase * home.get(torus.sub(column / n, row_cell), row % n, column % n);
            defect = defect.max((actual - expected).norm());
            scale = scale.max(actual.norm());
        }
    }
    if require_covariance && defect > 1e-8 * scale.max(1.0) {
        return Err(GxtbError::InvalidInput(format!(
            "the collinear {label} does not preserve the primitive BvK representation: \
             covariance defect {defect:.6e} on scale {scale:.6e}"
        )));
    }
    Ok(home)
}

pub(super) fn cartesian_vertices(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    state: &mut GeneratedScfState,
    ground: &BlochGroundState,
    q: [f64; 3],
    config: &ResponseSolverConfig,
) -> Result<Vec<CartesianSpinVertexAtQ>> {
    crate::calculator::require_converged_probe(state, "collinear electron-phonon vertex")?;
    let replication = ground.replication;
    let beta_ground = BlochGroundState::from_supercell_state_for_spin(
        state,
        molecule,
        replication,
        ReferenceChannel::Beta,
    )?;
    ground.k_plus_q_index(0, q)?;
    config.validate()?;
    let torus = Torus::new(replication)?;
    let ndof = 3 * molecule.len() / torus.cells();
    let gamma = q.iter().all(|axis| (axis - axis.round()).abs() < 1e-12);
    let layout = PhasedLayout::new(
        torus,
        ground.translations().to_vec(),
        q,
        if gamma {
            [0.0; 3]
        } else {
            ground.cartesian_q(q)
        },
        ground.nao_primitive,
    )?;
    let reference = &state.electronic_state;
    let options = &state.scc_options;
    let overlap_derivatives = reference
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("overlap derivatives"))?;
    let p_alpha = reference
        .alpha_density
        .as_ref()
        .ok_or_else(|| missing("alpha density"))?;
    let p_beta = reference
        .beta_density
        .as_ref()
        .ok_or_else(|| missing("beta density"))?;
    let f_alpha = reference
        .alpha_fock
        .as_ref()
        .ok_or_else(|| missing("alpha Fock"))?;
    let f_beta = reference
        .beta_fock
        .as_ref()
        .ok_or_else(|| missing("beta Fock"))?;
    let n_alpha = reference
        .alpha_electron_count
        .ok_or_else(|| missing("alpha electron count"))?;
    let n_beta = reference
        .beta_electron_count
        .ok_or_else(|| missing("beta electron count"))?;
    let overlap = &state.overlap;
    let response = if let Some(kt) = reference.electronic_kt.filter(|&kt| kt > 0.0) {
        SpinResponse::Smeared(UnrestrictedSmearedState::from_converged(
            f_alpha, f_beta, overlap, n_alpha, n_beta, kt,
        )?)
    } else {
        let propagator = UcphfSystem::from_converged(f_alpha, f_beta, overlap, n_alpha, n_beta)?;
        let system = ResponseSystem::molecular_unrestricted(&propagator)?;
        SpinResponse::Integer { propagator, system }
    };
    // Build the two Hermitian quadratures at fixed AO density. The cosine and
    // sine amplitudes are exactly the real and imaginary parts of e^{+iq R}.
    let mut operators = Vec::with_capacity(ndof);
    let nao = overlap.nrows();
    for coordinate in 0..ndof {
        let mut operator = [NuclearOperator::zeros(nao), NuclearOperator::zeros(nao)];
        for cell in 0..layout.cells() {
            let displaced = cell * ndof + coordinate;
            let phase = layout.phase(cell);
            let (alpha, beta) =
                crate::hessian::fock_geometry::analytic_spin_fock_geometry_derivatives(
                    calculator, molecule, options, state, p_alpha, p_beta, displaced,
                )?;
            for (component, weight) in operator.iter_mut().zip([phase.re, phase.im]) {
                component.fock.alpha.add_scaled_assign(&alpha, weight)?;
                component.fock.beta.add_scaled_assign(&beta, weight)?;
                component
                    .overlap
                    .add_scaled_assign(&overlap_derivatives[displaced], weight)?;
            }
        }
        for (channel, first, second) in [
            ("alpha", &operator[0].fock.alpha, &operator[1].fock.alpha),
            ("beta", &operator[0].fock.beta, &operator[1].fock.beta),
        ] {
            let label = format!("{channel} frozen Fock derivative, coordinate {coordinate}");
            checked_home_rows(&layout, first, second, &label, true)?;
        }
        operators.push(operator);
    }
    let kernel = PreparedUcphfKernel::new(
        reference,
        &mut state.scc_potential,
        options,
        p_alpha,
        p_beta,
    )?;
    let grounds = [ground, &beta_ground];
    let mut channels = grounds
        .iter()
        .map(|ground| {
            let mut left = Vec::with_capacity(ground.kpoints().len());
            let mut right = Vec::with_capacity(ground.kpoints().len());
            for index in 0..ground.kpoints().len() {
                left.push(
                    ground
                        .eigen_at(ground.k_plus_q_index(index, q)?)?
                        .values
                        .clone(),
                );
                right.push(ground.eigen_at(index)?.values.clone());
            }
            Ok(CartesianSpinVertexAtQ {
                channel: ground.channel,
                data: CartesianVertexAtQ {
                    q_fractional: q,
                    kpoints: ground.kpoints().to_vec(),
                    vertex: Vec::with_capacity(ndof),
                    energies_left: left,
                    energies_right: right,
                    deformation_potential: Vec::with_capacity(ndof),
                    converged: true,
                    residual: 0.0,
                },
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut report = ResponseReport::new();
    for (coordinate, [mut real, mut imaginary]) in operators.into_iter().enumerate() {
        let mut solve_quadrature = |quadrature, operator| {
            let label = format!("nuclear displacement {coordinate} {quadrature} at q={q:?}");
            response.density(operator, &kernel, config, &label, &mut report)
        };
        let real_density = solve_quadrature("cosine", &real)?;
        let imaginary_density = solve_quadrature("sine", &imaginary)?;
        for (channel, first, second) in [
            ("alpha", &real_density.alpha, &imaginary_density.alpha),
            ("beta", &real_density.beta, &imaginary_density.beta),
        ] {
            let label = format!("{channel} induced density, coordinate {coordinate}");
            checked_home_rows(&layout, first, second, &label, report.converged)?;
        }
        for (operator, density) in [
            (&mut real, real_density),
            (&mut imaginary, imaginary_density),
        ] {
            let (alpha, beta) = kernel.apply(&density.alpha, &density.beta)?;
            operator.fock.alpha.add_assign(&alpha)?;
            operator.fock.beta.add_assign(&beta)?;
        }
        let overlap = checked_home_rows(
            &layout,
            &real.overlap,
            &imaginary.overlap,
            "overlap derivative",
            true,
        )?;
        for ((channel, ground), (fock_real, fock_imaginary)) in
            channels.iter_mut().zip(grounds).zip([
                (&real.fock.alpha, &imaginary.fock.alpha),
                (&real.fock.beta, &imaginary.fock.beta),
            ])
        {
            let label = format!(
                "{} screened Fock derivative, coordinate {coordinate}",
                ground.channel.label(),
            );
            let fock =
                checked_home_rows(&layout, fock_real, fock_imaginary, &label, report.converged)?;
            let mut vertex = Vec::with_capacity(ground.kpoints().len());
            let mut diagonal = Vec::with_capacity(ground.kpoints().len());
            for (index, &k) in ground.kpoints().iter().enumerate() {
                let cartesian_k = ground.cartesian_q(k);
                let left = ground.eigen_at(ground.k_plus_q_index(index, q)?)?;
                let right = ground.eigen_at(index)?;
                let fock_mo = crate::dfpt::solve_q::mo_project(
                    &left.vectors,
                    &fock.fold(cartesian_k),
                    &right.vectors,
                )?;
                let overlap_mo = crate::dfpt::solve_q::mo_project(
                    &left.vectors,
                    &overlap.fold(cartesian_k),
                    &right.vectors,
                )?;
                let (block, band_diagonal) = mo_vertex(
                    &fock_mo,
                    &overlap_mo,
                    &left.values,
                    &right.values,
                    layout.is_gamma(),
                );
                vertex.push(block);
                diagonal.push(band_diagonal);
            }
            channel.data.vertex.push(vertex);
            channel.data.deformation_potential.push(diagonal);
        }
    }
    for channel in &mut channels {
        channel.data.converged = report.converged;
        channel.data.residual = report.max_residual;
    }
    report.emit();
    Ok(channels)
}
