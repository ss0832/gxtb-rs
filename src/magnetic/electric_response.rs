// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Molecular electric response at a fixed magnetic field. The London metric
//! and the electronic field operators are held fixed in the electric
//! derivative. The complex orbital equation is real-linear in its Hermitian
//! density image, so the response solver uses the real part of its metric.

use faer::{Mat, c64};

use super::{
    ComplexMatrix, build_magnetic_fock, build_magnetic_unrestricted_fock, complex_unified_exchange,
    exchange_inputs, exchange_lambda_response_potential,
};
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::PreparedCpscfKernel;
use crate::hessian::cpscf_kernel_aes::analytic_aes_full_london_kernel;
use crate::hessian::cpscf_kernel_exchange::{polarization_scale, shell_charge_response};
use crate::hessian::metallic::{MolecularSmearedState, UnrestrictedSmearedState};
use crate::integrals::{
    AesMomentParity, GeneratedSccPotential, GeneratedScfOptions, GeneratedScfState,
};
use crate::magnetic::scf_complex::{
    ComplexExchange, ComplexUnrestrictedFockBuilder, ExchangeInputs,
};
use crate::matrix::Matrix;
use crate::periodic::complex::generalized_hermitian_eigen;
use crate::response::ResponseSolverConfig;
use crate::response::perturbation::{KCoupling, OperatorParity};
use crate::response::polarizability::Polarizability;
use crate::response::solver::{
    self, Amplitude, BandBlock, Density, KPair, ResponseReport, ResponseSystem, SolveSummary,
    SolverPolicy, SpinLayout,
};
use crate::scf::mulliken_atomic_charges;

pub(crate) fn static_polarizability_in_field(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
) -> Result<Polarizability> {
    let reference = state.magnetic_field.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput(
            "static polarizability requires the converged magnetic state".into(),
        )
    })?;
    let request = state.scc_options.magnetic_field.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput("the magnetic state has no associated field request".into())
    })?;
    if let Some(supplied) = options.magnetic_field.as_ref()
        && supplied != request
    {
        return Err(GxtbError::InvalidInput(
            "static polarizability received a different field request from its SCF state".into(),
        ));
    }
    if !reference.converged {
        return Err(GxtbError::InvalidInput(format!(
            "static polarizability requires a converged magnetic SCF (commutator RMS {:.3e})",
            reference.residual
        )));
    }
    let kt = request.options.scf.electronic_kt;

    // The builder owns the same London phases, fixed operators and
    // pair-local charge map as the finite-field SCF.
    let mut builder =
        build_magnetic_fock(state, &state.scc_options, request.field, &request.options)?;
    let unrestricted = reference.spin.is_some();
    let (densities, focks, electrons) = if let Some(spin) = &reference.spin {
        let mut open = build_magnetic_unrestricted_fock(
            state,
            &state.scc_options,
            request.field,
            &request.options,
        )?;
        let (_, alpha, beta) = open.energy_and_focks(&spin.alpha_density, &spin.beta_density)?;
        (
            vec![&spin.alpha_density, &spin.beta_density],
            vec![alpha, beta],
            vec![spin.alpha_electrons, spin.beta_electrons],
        )
    } else {
        let electrons = state.electronic_state.electron_count.ok_or_else(|| {
            GxtbError::InvalidInput("the magnetic state has no electron count".into())
        })?;
        if kt == 0. && !electrons.is_multiple_of(2) {
            return Err(GxtbError::InvalidInput(
                "an odd-electron magnetic reference requires explicit spin channels".into(),
            ));
        }
        (
            vec![&reference.density],
            vec![reference.fock.clone()],
            vec![electrons],
        )
    };
    let effective = builder.phase.effective_real_density(&reference.density);
    let variables = if builder.pair_local_imaginary.is_some() {
        let imaginary = builder
            .phase
            .effective_imaginary_density(&reference.density);
        builder.full_operator_variables(&effective, &imaginary)?
    } else {
        builder.pair_local.scc_variables_from_density(&effective)?
    };
    let mut effective_state = state.electronic_state.clone();
    effective_state.density = Some(effective);
    effective_state.atomic_charges = Some(variables.atomic_charges);
    effective_state.charge_shell_charges = Some(variables.shell_charges.clone());

    let mut operators = Vec::with_capacity(3);
    for axis in 0..3 {
        let mut direction = [0.0; 3];
        direction[axis] = 1.0;
        let real = builder.pair_local.field_coupling_fock(direction)?;
        let operator = if let Some(imaginary) = &builder.pair_local_imaginary {
            builder.phase.apply_pair(
                &real,
                &imaginary
                    .field_coupling_fock_with_parity(direction, AesMomentParity::Antisymmetric)?,
            )
        } else {
            builder.phase.apply(&real)
        };
        operators.push(operator);
    }

    let mut charge_options = state.scc_options.clone();
    charge_options.include_ofx = false;
    let full = builder.full;
    let phase = &builder.phase;
    let metric = &builder.metric;
    let real_overlap = builder.pair_local.overlap.clone();
    let imaginary_potential = builder.pair_local_imaginary.as_ref();
    if imaginary_potential.is_some() {
        // Full London AES contracts both original phase channels. The
        // population-only Hessian below receives an equivalent shell charge.
        charge_options.include_aes = false;
    }
    let imaginary_overlap = imaginary_potential.map(|potential| &potential.overlap);
    // The NN density head takes its populations from both metric channels, so
    // its kernel is applied here and not by the population-only Hessian.
    let head = full
        .density_head
        .clone()
        .map(|head| -> Result<_> {
            let mut moments = vec![0.0; variables.shell_charges.len()];
            if let [alpha, beta] = densities[..] {
                moments = builder.pair_local.shell_magnetization(
                    &phase.effective_real_density(alpha),
                    &phase.effective_real_density(beta),
                )?;
                if let Some(potential) = imaginary_potential {
                    let imaginary = potential.shell_magnetization(
                        &phase.effective_imaginary_density(alpha),
                        &phase.effective_imaginary_density(beta),
                    )?;
                    for (m, extra) in moments.iter_mut().zip(imaginary) {
                        *m += extra;
                    }
                }
            }
            let atoms = |shells: &[f64]| {
                mulliken_atomic_charges(shells, &full.shell_atoms, full.molecule.len())
            };
            Ok((head, atoms(&variables.shell_charges)?, atoms(&moments)?))
        })
        .transpose()?;
    builder.pair_local.density_head = None;
    let charge_kernel =
        PreparedCpscfKernel::new(&effective_state, &mut builder.pair_local, &charge_options)?;
    let q_base = &variables.shell_charges;
    let cached_exchange = exchange_inputs(full, q_base)
        .map(|inputs| {
            densities
                .iter()
                .map(|rho| exchange(full, metric, &inputs, rho))
                .collect::<Result<Vec<_>>>()
                .map(|base| (inputs, base))
        })
        .transpose()?;
    let layout = if unrestricted {
        SpinLayout::Unrestricted
    } else {
        SpinLayout::Restricted
    };
    let mut kernel = |input: &Density<c64>| -> Result<Density<c64>> {
        let mut delta = input
            .spin
            .iter()
            .map(|channel| from_faer(&channel[0]))
            .collect::<Vec<_>>();
        let magnitude = delta
            .iter()
            .map(ComplexMatrix::max_abs)
            .fold(0.0_f64, f64::max);
        let scale = polarization_scale(magnitude);
        for density in &mut delta {
            *density = density.scaled(scale.recip());
        }
        let mut total = delta[0].clone();
        if unrestricted {
            total.add_assign(&delta[1])?;
        }
        let mut effective_delta = phase.effective_real_density(&total);
        let imaginary_delta = imaginary_overlap.map(|_| phase.effective_imaginary_density(&total));
        if let (Some(imaginary_overlap), Some(imaginary_delta)) =
            (imaginary_overlap, &imaginary_delta)
        {
            // With full London phases the imaginary image adds to the shell
            // populations. Put the extra
            // population on one real diagonal entry per shell before using
            // the common shell-variable Hessian.
            let extra = shell_charge_response(
                imaginary_overlap,
                &full.ao_shell,
                q_base.len(),
                imaginary_delta,
            )?;
            for (shell, extra_charge) in full.shells.iter().zip(extra) {
                let i = shell.ao_offset;
                effective_delta[(i, i)] -= extra_charge / real_overlap[(i, i)];
            }
        }

        let mut charge = charge_kernel.apply(&effective_delta)?;
        let common = match imaginary_overlap {
            Some(overlap) => {
                // The shell potentials sent back by the charge Hessian have
                // a common scalar coefficient in both metric channels.
                let mut imaginary = Matrix::zeros(overlap.nrows(), overlap.ncols());
                let levels: Vec<_> = (0..overlap.nrows())
                    .map(|i| charge[(i, i)] / real_overlap[(i, i)])
                    .collect();
                for i in 0..overlap.nrows() {
                    for j in 0..overlap.ncols() {
                        imaginary[(i, j)] = 0.5 * (levels[i] + levels[j]) * overlap[(i, j)];
                    }
                }
                if full.aes_enabled
                    && full.aes_multipole_parameters.is_some()
                    && let (Some(potential), Some(delta)) = (imaginary_potential, &imaginary_delta)
                {
                    let (aes_real, aes_imaginary) = analytic_aes_full_london_kernel(
                        charge_kernel.potential(),
                        potential,
                        &phase.effective_real_density(&total),
                        delta,
                    )?;
                    charge.add_assign(&aes_real)?;
                    imaginary.add_assign(&aes_imaginary)?;
                }
                phase.apply_pair(&charge, &imaginary)
            }
            None => phase.apply(&charge),
        };
        let mut outputs = vec![common; delta.len()];
        let mut moment_change = vec![0.0; q_base.len()];
        if unrestricted && full.reads_magnetization() {
            let mut spin_density = delta[0].clone();
            spin_density.add_assign(&delta[1].scaled(-1.))?;
            let charge = shell_charge_response(
                &real_overlap,
                &full.ao_shell,
                q_base.len(),
                &phase.effective_real_density(&spin_density),
            )?;
            let mut magnetization: Vec<_> = charge.into_iter().map(|q| -q).collect();
            if let Some(overlap) = imaginary_overlap {
                let charge = shell_charge_response(
                    overlap,
                    &full.ao_shell,
                    q_base.len(),
                    &phase.effective_imaginary_density(&spin_density),
                )?;
                for (entry, q) in magnetization.iter_mut().zip(charge) {
                    *entry -= q;
                }
            }
            moment_change = magnetization;
        }
        // Potentials on shell populations, in both metric channels.
        let on_populations = |levels: &[f64]| -> Result<ComplexMatrix> {
            let mut ao = ComplexMatrix::zeros(metric.nrows(), metric.ncols());
            crate::scf::add_shell_population_potential_to_ao(
                &mut ao.re,
                &real_overlap,
                &full.ao_shell,
                levels,
            )?;
            if let Some(overlap) = imaginary_overlap {
                crate::scf::add_shell_population_potential_to_ao(
                    &mut ao.im,
                    overlap,
                    &full.ao_shell,
                    levels,
                )?;
            }
            Ok(phase.apply_complex(&ao))
        };
        let mut spin_levels = match full.spin_coupling.as_ref() {
            Some(coupling) if unrestricted => {
                crate::formula::spin_potential(&moment_change, coupling, q_base.len())
            }
            _ => vec![0.0; q_base.len()],
        };
        if let Some((head, charges, moments)) = &head {
            let atoms = |shells: &[f64]| {
                mulliken_atomic_charges(shells, &full.shell_atoms, full.molecule.len())
            };
            let charge_change = shell_charge_response(
                &real_overlap,
                &full.ao_shell,
                q_base.len(),
                &effective_delta,
            )?;
            let (charge, spin) = head.kernel(
                charges,
                moments,
                &atoms(&charge_change)?,
                &atoms(&moment_change)?,
            )?;
            // A charge is a reference occupation minus a population.
            let sign = if full.use_population_sign_for_charge_potential_ao_mapping {
                1.0
            } else {
                -1.0
            };
            let levels: Vec<f64> = full
                .shell_atoms
                .iter()
                .map(|&atom| sign * charge[atom])
                .collect();
            let common = on_populations(&levels)?;
            for output in &mut outputs {
                output.add_assign(&common)?;
            }
            for (level, &atom) in spin_levels.iter_mut().zip(&full.shell_atoms) {
                *level += spin[atom];
            }
        }
        if unrestricted && full.reads_magnetization() {
            let spin = on_populations(&spin_levels)?;
            outputs[0].add_assign(&spin)?;
            outputs[1].add_assign(&spin.scaled(-1.))?;
        }
        if let Some((inputs, base_exchange)) = &cached_exchange {
            let dq = shell_charge_response(
                &real_overlap,
                &full.ao_shell,
                q_base.len(),
                &effective_delta,
            )?;
            let displaced_charge = q_base
                .iter()
                .zip(dq)
                .map(|(q, d)| q + d)
                .collect::<Vec<_>>();
            let shifted = exchange_inputs(full, &displaced_charge).ok_or_else(|| {
                GxtbError::InvalidInput(
                    "the magnetic exchange kernel changed its active sectors".into(),
                )
            })?;
            let spin_weight = if unrestricted { 2. } else { 1. };
            let mut shared = vec![0.; q_base.len()];
            for ((image, &base), (direction, cached)) in outputs
                .iter_mut()
                .zip(&densities)
                .zip(delta.iter().zip(base_exchange))
            {
                let charge_term = exchange(full, metric, &shifted, base)?;
                let linear = exchange(full, metric, inputs, direction)?;
                image.add_assign(&charge_term.fock.scaled(spin_weight))?;
                image.add_assign(&cached.fock.scaled(-spin_weight))?;
                image.add_assign(&linear.fock.scaled(spin_weight))?;

                // At fixed geometry the OFX response potential is a
                // quadratic form in P, with coefficients independent of q.
                // Polarization extracts its exact bilinear derivative.
                let mut plus = base.clone();
                plus.add_assign(direction)?;
                let mut minus = base.clone();
                minus.add_assign(&direction.scaled(-1.))?;
                let plus = exchange_lambda_response_potential(
                    inputs,
                    &exchange(full, metric, inputs, &plus)?,
                );
                let minus = exchange_lambda_response_potential(
                    inputs,
                    &exchange(full, metric, inputs, &minus)?,
                );
                for ((sum, a), b) in shared.iter_mut().zip(plus).zip(minus) {
                    *sum += 0.5 * spin_weight * (a - b);
                }
            }
            let mut vsh = ComplexMatrix::zeros(metric.nrows(), metric.ncols());
            crate::scf::add_shell_potential_to_ao(
                &mut vsh.re,
                &real_overlap,
                &full.ao_shell,
                &shared,
            )?;
            if let Some(overlap) = imaginary_overlap {
                crate::scf::add_shell_potential_to_ao(
                    &mut vsh.im,
                    overlap,
                    &full.ao_shell,
                    &shared,
                )?;
            }
            let vsh = phase.apply_complex(&vsh);
            for image in &mut outputs {
                image.add_assign(&vsh)?;
            }
        }
        Ok(Density {
            spin: outputs
                .iter()
                .map(|image| vec![image.scaled(scale).to_faer()])
                .collect(),
        })
    };
    if kt > 0. {
        return solve_thermal_tensor(
            &focks,
            &electrons,
            metric,
            &operators,
            &mut kernel,
            config,
            kt,
        );
    }

    let metric_mat = metric.to_faer();
    let pairs = focks
        .iter()
        .zip(electrons)
        .map(|(fock, electrons)| {
            let eigen = generalized_hermitian_eigen(&fock.to_faer(), &metric_mat)?;
            let weight = layout.f_max();
            let nocc = electrons / weight as usize;
            let filling = (0..eigen.values.len())
                .map(|i| if i < nocc { weight } else { 0. })
                .collect();
            Ok(vec![KPair::gamma(BandBlock::<c64>::new(
                eigen.vectors,
                eigen.values,
                filling,
                weight,
            )?)])
        })
        .collect::<Result<Vec<_>>>()?;
    let system = ResponseSystem::new(
        pairs,
        layout,
        KCoupling::Molecular,
        OperatorParity::Hermitian,
        SolverPolicy::default(),
    )?;

    solve_tensor(&system, &operators, &mut kernel, config)
}

fn exchange(
    potential: &GeneratedSccPotential,
    overlap: &ComplexMatrix,
    inputs: &ExchangeInputs,
    density: &ComplexMatrix,
) -> Result<ComplexExchange> {
    complex_unified_exchange(
        density,
        overlap,
        &inputs.kernel.g_shell,
        &inputs.kernel.k_atom,
        &inputs.kernel.shell_lambda,
        &inputs.kernel.ri,
        &potential.ao_shell,
        &inputs.kernel.ao_atom,
    )
}

/// The real representation R(A) = [[Re A, -Im A], [Im A, Re A]]
/// commutes with multiplication by i. It has a double spectrum with the
/// same occupations per orbital at twice the physical electron count.
/// Applying the real isothermal solver in this invariant subspace keeps
/// all complex rotations and the fixed-N occupation response.
fn real_representation(matrix: &ComplexMatrix) -> Matrix {
    let n = matrix.nrows();
    let mut real = Matrix::zeros(2 * n, 2 * n);
    for i in 0..n {
        for j in 0..n {
            real[(i, j)] = matrix.re[(i, j)];
            real[(i + n, j + n)] = matrix.re[(i, j)];
            real[(i, j + n)] = -matrix.im[(i, j)];
            real[(i + n, j)] = matrix.im[(i, j)];
        }
    }
    real
}

fn complex_representation(matrix: &Matrix) -> ComplexMatrix {
    let n = matrix.nrows() / 2;
    let mut complex = ComplexMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            complex.re[(i, j)] = 0.5 * (matrix[(i, j)] + matrix[(i + n, j + n)]);
            complex.im[(i, j)] = 0.5 * (matrix[(i + n, j)] - matrix[(i, j + n)]);
        }
    }
    complex
}

fn solve_thermal_tensor(
    focks: &[ComplexMatrix],
    electrons: &[usize],
    metric: &ComplexMatrix,
    operators: &[ComplexMatrix],
    kernel: &mut dyn FnMut(&Density<c64>) -> Result<Density<c64>>,
    config: &ResponseSolverConfig,
    kt: f64,
) -> Result<Polarizability> {
    let overlap = real_representation(metric);
    let ds = Matrix::zeros(overlap.nrows(), overlap.ncols());
    let mut report = ResponseReport::new();
    let mut tensor = [[0.; 3]; 3];
    if let [alpha, beta] = focks {
        let reference = UnrestrictedSmearedState::from_exact_filling(
            &real_representation(alpha),
            &real_representation(beta),
            &overlap,
            electrons[0] * 2,
            electrons[1] * 2,
            kt,
        )?;
        let mut real_kernel = |da: &Matrix, db: &Matrix| {
            let input = Density::unrestricted(
                complex_representation(da).to_faer(),
                complex_representation(db).to_faer(),
            );
            let image = kernel(&input)?;
            let (a, b) = image.pair()?;
            Ok((
                real_representation(&from_faer(a)),
                real_representation(&from_faer(b)),
            ))
        };
        for (axis, op) in operators.iter().enumerate() {
            let electric = real_representation(op);
            let label = field_label(axis);
            let response =
                reference.solve(&electric, &electric, &ds, &mut real_kernel, &label, config)?;
            let mut total = response.density_alpha;
            total.add_assign(&response.density_beta)?;
            add_tensor_column(
                &mut tensor,
                axis,
                operators,
                &complex_representation(&total),
            )?;
            report.absorb_summary(
                SolveSummary {
                    perturbation: label,
                    converged: response.converged,
                    residual: response.residual,
                    iterations: response.iterations,
                },
                &response.warnings,
            );
        }
    } else {
        // The real representation duplicates each orbital.
        let reference = MolecularSmearedState::from_exact_filling(
            &real_representation(&focks[0]),
            &overlap,
            electrons[0] * 2,
            2.,
            kt,
        )?;
        let mut real_kernel = |delta: &Matrix| {
            let input = Density::restricted(complex_representation(delta).to_faer());
            let image = kernel(&input)?;
            Ok(real_representation(&from_faer(image.single()?)))
        };
        for (axis, op) in operators.iter().enumerate() {
            let electric = real_representation(op);
            let label = field_label(axis);
            let response = reference.solve(&electric, &ds, &mut real_kernel, &label, config)?;
            add_tensor_column(
                &mut tensor,
                axis,
                operators,
                &complex_representation(&response.density),
            )?;
            report.absorb_summary(
                SolveSummary {
                    perturbation: label,
                    converged: response.converged,
                    residual: response.residual,
                    iterations: response.iterations,
                },
                &response.warnings,
            );
        }
    }
    Ok(polarizability_report(tensor, report))
}

fn field_label(axis: usize) -> String {
    format!(
        "electric field {} at fixed magnetic field",
        ["x", "y", "z"][axis]
    )
}

fn add_tensor_column(
    tensor: &mut [[f64; 3]; 3],
    axis: usize,
    operators: &[ComplexMatrix],
    density: &ComplexMatrix,
) -> Result<()> {
    for (row, probe) in operators.iter().enumerate() {
        tensor[row][axis] -= probe.trace_product_real(density)?;
    }
    Ok(())
}

fn polarizability_report(tensor: [[f64; 3]; 3], report: ResponseReport) -> Polarizability {
    report.emit();
    Polarizability {
        tensor,
        max_cg_residual: report.max_residual,
        iterations: report.iterations,
        converged: report.converged,
        warnings: report.warnings,
    }
}

fn solve_tensor(
    system: &ResponseSystem<c64>,
    operators: &[ComplexMatrix],
    kernel: &mut dyn FnMut(&Density<c64>) -> Result<Density<c64>>,
    config: &ResponseSolverConfig,
) -> Result<Polarizability> {
    let mut tensor = [[0.; 3]; 3];
    let mut report = ResponseReport::new();
    for (axis, operator) in operators.iter().enumerate() {
        let mut rhs = Amplitude::zeros(system);
        let op = operator.to_faer();
        for (channel, pairs) in system.pairs.iter().enumerate() {
            let bands = &pairs[0].left;
            let coefficients = bands.coefficients();
            let mo = coefficients.adjoint() * &op * coefficients;
            let block = &mut rhs.blocks[channel][0].resonant;
            for (row, &a) in bands.virtuals().iter().enumerate() {
                for (col, &i) in bands.occupied().iter().enumerate() {
                    block[(row, col)] = -mo[(a, i)];
                }
            }
        }
        let label = field_label(axis);
        let response = solver::solve(system, kernel, &rhs, &label, config)?;
        let density = solver::delta_density(system, &response.amplitudes)?;
        for channel in &density.spin {
            add_tensor_column(&mut tensor, axis, operators, &from_faer(&channel[0]))?;
        }
        report.absorb(&response);
    }
    Ok(polarizability_report(tensor, report))
}

fn from_faer(matrix: &Mat<c64>) -> ComplexMatrix {
    let mut result = ComplexMatrix::zeros(matrix.nrows(), matrix.ncols());
    for row in 0..matrix.nrows() {
        for col in 0..matrix.ncols() {
            let value = matrix[(row, col)];
            result.re[(row, col)] = value.re;
            result.im[(row, col)] = value.im;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_two_level_response_follows_the_magnetic_gap() {
        let identity = ComplexMatrix::from_real(Matrix::identity(2));
        let mut field_operator = ComplexMatrix::zeros(2, 2);
        field_operator.re[(0, 1)] = 1.;
        field_operator.re[(1, 0)] = 1.;
        for field in [0., 0.5, -0.75] {
            let mut fock = ComplexMatrix::zeros(2, 2);
            fock.re[(0, 0)] = -0.5;
            fock.re[(1, 1)] = 0.5;
            fock.im[(0, 1)] = field;
            fock.im[(1, 0)] = -field;
            let eigen = generalized_hermitian_eigen(&fock.to_faer(), &identity.to_faer()).unwrap();
            let bands =
                BandBlock::<c64>::new(eigen.vectors, eigen.values, vec![2., 0.], 2.).unwrap();
            let system = ResponseSystem::new(
                vec![vec![KPair::gamma(bands)]],
                SpinLayout::Restricted,
                KCoupling::Molecular,
                OperatorParity::Hermitian,
                SolverPolicy::default(),
            )
            .unwrap();
            let mut kernel = |_: &Density<c64>| Ok(Density::restricted(Mat::zeros(2, 2)));
            let tensor = solve_tensor(
                &system,
                std::slice::from_ref(&field_operator),
                &mut kernel,
                &ResponseSolverConfig::default(),
            )
            .unwrap();
            // Two occupied electrons have E(F) = -2 sqrt(1/4 + B² + F²).
            let expected = 4. / ((1. + 4. * field * field) as f64).sqrt();
            assert!(tensor.converged);
            assert!((tensor.tensor[0][0] - expected).abs() < 8e-15);
        }
    }

    #[test]
    fn thermal_magnetic_response_retains_the_occupation_derivative() {
        let identity = ComplexMatrix::from_real(Matrix::identity(2));
        let mut fock = ComplexMatrix::zeros(2, 2);
        fock.re[(0, 0)] = -0.5;
        fock.re[(1, 1)] = 0.5;
        fock.im[(0, 1)] = 0.5;
        fock.im[(1, 0)] = -0.5;
        let u = 0.5_f64.sqrt();
        let kt = 0.27;
        let mut transverse = ComplexMatrix::zeros(2, 2);
        transverse.re[(0, 1)] = 1.;
        transverse.re[(1, 0)] = 1.;
        let longitudinal = fock.scaled(u.recip());
        let mut kernel = |_: &Density<c64>| Ok(Density::restricted(Mat::zeros(2, 2)));
        let result = solve_thermal_tensor(
            &[fock],
            &[2],
            &identity,
            &[transverse, longitudinal],
            &mut kernel,
            &ResponseSolverConfig::default(),
            kt,
        )
        .unwrap();
        let t = u / (2. * kt);
        assert!(result.converged);
        assert!((result.tensor[0][0] - 2. * t.tanh() / u).abs() < 1e-12);
        assert!((result.tensor[1][1] - (kt * t.cosh().powi(2)).recip()).abs() < 1e-12);
        assert!(result.tensor[0][1].abs() < 1e-12);
        assert!(result.tensor[1][0].abs() < 1e-12);
    }
}
