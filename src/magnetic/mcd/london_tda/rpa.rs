// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Orbital-field derivative of the variational restricted singlet RPA and of
//! its resonant (Tamm-Dancoff) block with the antisymmetric exchange.

use super::{GroundResponse, centred_dipoles, faraday_lines, ground_response, transition_operator};
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{cpscf_analytic_kernel_apply_prepared, prepare_cpscf_analytic_kernel};
use crate::hessian::cpscf_kernel_exchange::{
    analytic_exchange_kernel_action, shell_charge_response,
};
use crate::integrals::{GeneratedSccPotential, GeneratedScfState};
use crate::magnetic::giao::MagneticModel;
use crate::magnetic::mcd::{McdSpectrum, McdState};
use crate::magnetic::mixed_pair::{kernel_charge_chain, metric_slot_charge_chain};
use crate::magnetic::scf_complex::ComplexMatrix;
use crate::magnetic::susceptibility::{AntiHermitianKernel, ExchangeSlots, ImaginarySector};
use crate::matrix::Matrix;
use crate::response::{ResponseSolverConfig, TdMethod};
use crate::scf::generalized_symmetric_eigen;

pub(in crate::magnetic::mcd) mod unrestricted;

pub(in crate::magnetic) struct ParityMatrices {
    pub(in crate::magnetic) even: Matrix,
    pub(in crate::magnetic) odd: Matrix,
    pub(in crate::magnetic) field_mixing: [Matrix; 3],
}

fn square_from_fn(n: usize, mut value: impl FnMut(usize, usize) -> f64) -> Matrix {
    let mut matrix = Matrix::zeros(n, n);
    for row in 0..n {
        for col in 0..n {
            matrix[(row, col)] = value(row, col);
        }
    }
    matrix
}

/// The operator with the London pair phase acts on the entire real Fock,
/// including the shell-potential image of the exchange lambda derivative.
/// Subtract only the direct exchange and its charge chain, which instead
/// differentiate through the metric slots.
fn pair_local_image(
    potential: &GeneratedSccPotential,
    base_density: &Matrix,
    shell_charges: &[f64],
    density: &Matrix,
    image: &Matrix,
    exchange_scale: f64,
    direct_density_channel: bool,
) -> Result<Matrix> {
    if exchange_scale == 0.0 {
        return Ok(image.clone());
    }
    let mut direct = |density: &Matrix, charges: &[f64]| -> Result<Matrix> {
        let components = potential
            .unified_exchange_components(density, charges)?
            .ok_or_else(|| {
                GxtbError::InvalidInput("MCD RPA needs unified exchange components".into())
            })?;
        Ok(components.direct_fock)
    };
    let mut exchange = analytic_exchange_kernel_action(
        &mut direct,
        None::<&mut fn(&Matrix) -> Result<Matrix>>,
        &potential.overlap,
        &potential.ao_shell,
        shell_charges.len(),
        base_density,
        shell_charges,
        density,
        true,
    )?;
    if !direct_density_channel {
        // Other-spin directions move the shared charges while the direct
        // exchange density remains in the responding spin channel.
        exchange.add_scaled_assign(&direct(density, shell_charges)?, -1.0)?;
    }
    let mut result = image.clone();
    result.add_scaled_assign(&exchange, -exchange_scale)?;
    Ok(result)
}

/// Fixed-orbital odd image of a symmetric density at first order in B.
/// The remaining terms when differentiating the RPA matrix come from the
/// moving external and internal orbital projectors.
#[allow(clippy::too_many_arguments)]
fn magnetic_kernel_image(
    potential: &GeneratedSccPotential,
    sector: &dyn AntiHermitianKernel,
    base_density: &Matrix,
    density: Option<&Matrix>,
    local_image: &Matrix,
    field: &super::FieldLeg,
    charge: &[f64],
    exchange_scale: f64,
) -> Result<Matrix> {
    let n = base_density.nrows();
    let mut image = square_from_fn(n, |row, col| {
        field.theta[(row, col)] * local_image[(row, col)]
    });
    let charges = sector.shell_charges();
    if let Some(inputs) = potential.unified_exchange_kernel_inputs(charges) {
        let metric = ComplexMatrix::from_real(potential.overlap.clone());
        let metric_derivative = ComplexMatrix {
            re: Matrix::zeros(n, n),
            im: field.sigma.clone(),
        };
        if let Some(density) = density {
            let density = ComplexMatrix::from_real(density.clone());
            let slots = ExchangeSlots {
                density: &density,
                inputs,
                ao_shell: &potential.ao_shell,
            };
            image.add_scaled_assign(
                &slots.fock_derivative(&metric, &metric_derivative)?.im,
                exchange_scale,
            )?;
        }
        image.add_scaled_assign(
            &metric_slot_charge_chain(potential, charges, base_density, &field.sigma, charge)?.0,
            exchange_scale,
        )?;
        // The zero-field kernel depends on the ground magnetic density
        // through the charge dependence of its odd exchange channel.
        image.add_assign(&kernel_charge_chain(sector, charge, &field.density)?.0)?;
    }
    Ok(image)
}

fn parity_matrices(
    state: &mut GeneratedScfState,
    ground: &GroundResponse,
    pairs: &[(usize, usize)],
    config: &ResponseSolverConfig,
) -> Result<ParityMatrices> {
    let options = &state.scc_options;
    prepare_cpscf_analytic_kernel(&mut state.scc_potential, options)?;
    let potential = &state.scc_potential;
    let sector = ImaginarySector::new(state, ground.shell_charges.clone(), config.clone())?;
    let c = &ground.coefficients;
    let ct = c.transpose();
    let norb = c.ncols();
    let n = pairs.len();
    let mut even = Matrix::zeros(n, n);
    let mut odd = Matrix::zeros(n, n);
    let mut field_mixing = [(); 3].map(|_| Matrix::zeros(n, n));
    let base_density = &state.scf.density;
    for (q, &(b, j)) in pairs.iter().enumerate() {
        let mut core = Matrix::zeros(norb, norb);
        core[(b, j)] = 2.0;
        core[(j, b)] = 2.0;
        let density = c.mul(&core)?.mul_transpose(c)?;
        let even_ao = cpscf_analytic_kernel_apply_prepared(
            &state.electronic_state,
            potential,
            options,
            &density,
        )?;
        let even_mo = ct.mul(&even_ao)?.mul(c)?;
        let pair_local = pair_local_image(
            potential,
            base_density,
            &ground.shell_charges,
            &density,
            &even_ao,
            if options.include_ofx { 1.0 } else { 0.0 },
            true,
        )?;
        let charge = shell_charge_response(
            &potential.overlap,
            &potential.ao_shell,
            ground.shell_charges.len(),
            &density,
        )?;
        for (axis, field) in ground.fields.iter().enumerate() {
            let ov_rotation = field.rotation.mul(&core)?;
            let circulating = ov_rotation.sub(&ov_rotation.transpose())?;
            let moving_density = c.mul(&circulating)?.mul_transpose(c)?;
            let mut kernel = magnetic_kernel_image(
                potential,
                &sector,
                base_density,
                Some(&density),
                &pair_local,
                field,
                &charge,
                1.0,
            )?;
            kernel.add_assign(&sector.kernel(&moving_density)?)?;
            let mut response = ct.mul(&kernel)?.mul(c)?;
            let outer_rotation = even_mo.mul(&field.rotation)?;
            // Im d(C(B)^H K C(B))/dB = K U - U^T K.
            response.add_assign(&outer_rotation.sub(&outer_rotation.transpose())?)?;
            for (p, &(a, i)) in pairs.iter().enumerate() {
                let mut value = response[(a, i)];
                if i == j {
                    value += field.fock[(a, b)];
                }
                if a == b {
                    value -= field.fock[(j, i)];
                }
                field_mixing[axis][(p, q)] = value;
            }
        }
        core[(j, b)] = -2.0;
        let odd_ao = c.mul(&core)?.mul_transpose(c)?;
        let odd_mo = ct.mul(&sector.kernel(&odd_ao)?)?.mul(c)?;
        for (p, &(a, i)) in pairs.iter().enumerate() {
            even[(p, q)] = even_mo[(a, i)];
            odd[(p, q)] = odd_mo[(a, i)];
        }
        let gap = ground.energies[b] - ground.energies[j];
        even[(q, q)] += gap;
        odd[(q, q)] += gap;
    }
    for (label, matrix) in [("even", &mut even), ("odd", &mut odd)] {
        let asymmetry = matrix.sub(&matrix.transpose())?.max_abs();
        if !asymmetry.is_finite() || asymmetry > 1e-10 * matrix.max_abs().max(1.0) {
            return Err(GxtbError::InvalidInput(format!(
                "MCD RPA {label}-sector Hermiticity defect {asymmetry:.6e}",
            )));
        }
        matrix.symmetrize();
    }
    Ok(ParityMatrices {
        even,
        odd,
        field_mixing,
    })
}

pub(in crate::magnetic) struct RpaRoots {
    pub(in crate::magnetic) energy: Vec<f64>,
    position: Matrix,
    momentum: Matrix,
    pub(in crate::magnetic) max_residual: f64,
}

pub(in crate::magnetic) fn rpa_roots(even: &Matrix, odd: &Matrix) -> Result<RpaRoots> {
    let n = even.nrows();
    let identity = Matrix::identity(n);
    let stiffness = generalized_symmetric_eigen(odd, &identity)?;
    if stiffness.values[0] <= 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "MCD needs a stable RPA odd sector, got {:.6e} Eh",
            stiffness.values[0],
        )));
    }
    let sqrt_odd = square_from_fn(n, |p, q| {
        stiffness.vectors[(p, q)] * stiffness.values[q].sqrt()
    })
    .mul_transpose(&stiffness.vectors)?;
    let squared = sqrt_odd.mul(even)?.mul(&sqrt_odd)?;
    let poles = generalized_symmetric_eigen(&squared, &identity)?;
    if poles.values[0] <= 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "MCD needs a stable singlet RPA spectrum, got {:.6e} Eh²",
            poles.values[0],
        )));
    }
    let energy: Vec<f64> = poles.values.iter().map(|x| x.sqrt()).collect();
    let position = sqrt_odd.mul(&poles.vectors)?;
    let position = square_from_fn(n, |p, q| position[(p, q)] / energy[q].sqrt());
    let momentum = even.mul(&position)?;
    let momentum = square_from_fn(n, |p, q| momentum[(p, q)] / energy[q]);
    let lhs = odd.mul(&momentum)?;
    let max_residual = (0..n)
        .map(|q| {
            let defect: f64 = (0..n)
                .map(|p| (lhs[(p, q)] - energy[q] * position[(p, q)]).powi(2))
                .sum();
            let norm: f64 = (0..n)
                .map(|p| position[(p, q)].powi(2) + momentum[(p, q)].powi(2))
                .sum();
            (defect / norm).sqrt()
        })
        .fold(0.0_f64, f64::max);
    Ok(RpaRoots {
        energy,
        position,
        momentum,
        max_residual,
    })
}

pub(in crate::magnetic::mcd) fn spectrum(
    state: &mut GeneratedScfState,
    n_states: usize,
    method: TdMethod,
    config: &ResponseSolverConfig,
) -> Result<McdSpectrum> {
    let mut ground = ground_response(state, config)?;
    let pairs: Vec<_> = ground
        .occupied
        .iter()
        .flat_map(|&i| ground.virtuals.iter().map(move |&a| (a, i)))
        .collect();
    let n = pairs.len();
    let parity = parity_matrices(state, &ground, &pairs, config)?;
    let mut electric = Matrix::zeros(3, n);
    let mut derivatives = [(); 3].map(|_| Matrix::zeros(3, n));
    for (axis, dipole) in centred_dipoles(state)?.iter().enumerate() {
        let (projected, field_derivatives) = transition_operator(
            dipole,
            &ground.coefficients,
            &ground.coefficients.transpose(),
            &ground.fields,
        )?;
        for (p, &(a, i)) in pairs.iter().enumerate() {
            electric[(axis, p)] = std::f64::consts::SQRT_2 * projected[(i, a)];
            for field in 0..3 {
                // transition_operator stores the derivative of the
                // reverse matrix element, <i|d|a>, at (a,i).
                // Its conjugate multiplies Y, giving X-Y.
                derivatives[field][(axis, p)] =
                    std::f64::consts::SQRT_2 * field_derivatives[field][(a, i)];
            }
        }
    }
    let (states, rpa_residual) = bands(method, &parity, &electric, &derivatives, n_states)?;
    let operator = match method {
        TdMethod::Rpa => {
            "RPA with the pair-midpoint London phase, both Fock-kernel parities and both frequency signs"
        }
        TdMethod::Tda => {
            "TDA with the pair-midpoint London phase and both Fock-kernel parities of the finite-field Hamiltonian"
        }
    };
    ground.warnings.insert(0, format!(
        "MODEL [mcd] restricted singlet {operator}. {}. Coefficients are isotropic with field in Gaussian atomic units. [experimental]",
        MagneticModel::LondonPhasePlusTmag.declaration(),
    ));
    let converged = ground.converged && rpa_residual <= config.tolerance;
    Ok(McdSpectrum {
        states,
        converged,
        max_residual: ground.max_residual.max(rpa_residual),
        warnings: ground.warnings,
    })
}

pub(in crate::magnetic) fn bands(
    method: TdMethod,
    parity: &ParityMatrices,
    electric: &Matrix,
    derivatives: &[Matrix; 3],
    requested: usize,
) -> Result<(Vec<McdState>, f64)> {
    match method {
        TdMethod::Rpa => rpa_bands(parity, electric, derivatives, requested),
        TdMethod::Tda => Ok((
            resonant_bands(parity, electric, derivatives, requested)?,
            0.0,
        )),
    }
}

/// The Tamm-Dancoff block `A = (even + odd) / 2` of the variational RPA and
/// its first field derivative, the antisymmetric part of the parity mixing.
fn resonant_bands(
    parity: &ParityMatrices,
    electric: &Matrix,
    derivatives: &[Matrix; 3],
    requested: usize,
) -> Result<Vec<McdState>> {
    let mut resonant = parity.even.clone();
    resonant.add_assign(&parity.odd)?;
    let resonant = resonant.scaled(0.5);
    let roots = generalized_symmetric_eigen(&resonant, &Matrix::identity(resonant.nrows()))?;
    if roots.values[0] <= 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "MCD requires a stable TDA spectrum; lowest root {:.6e} hartree",
            roots.values[0],
        )));
    }
    let mut perturbations = Vec::with_capacity(3);
    let mut moments_prime = Vec::with_capacity(3);
    for (mixing, electric_prime) in parity.field_mixing.iter().zip(derivatives) {
        let block = mixing.sub(&mixing.transpose())?.scaled(0.5);
        perturbations.push(roots.vectors.transpose_mul(&block)?.mul(&roots.vectors)?);
        moments_prime.push(electric_prime.mul(&roots.vectors)?);
    }
    Ok(faraday_lines(
        &roots.values,
        requested,
        &electric.mul(&roots.vectors)?,
        &moments_prime,
        &perturbations,
    ))
}

fn rpa_bands(
    parity: &ParityMatrices,
    electric: &Matrix,
    derivatives: &[Matrix; 3],
    requested: usize,
) -> Result<(Vec<McdState>, f64)> {
    let roots = rpa_roots(&parity.even, &parity.odd)?;
    let n = roots.energy.len();
    let moments = electric.mul(&roots.position)?;
    let mut hamiltonian_derivatives = Vec::with_capacity(3);
    let mut moment_derivatives = Vec::with_capacity(3);
    for (field, electric_derivative) in derivatives.iter().enumerate() {
        let mixing = roots
            .momentum
            .transpose()
            .mul(&parity.field_mixing[field])?
            .mul(&roots.position)?;
        let transposed = mixing.transpose();
        let positive = mixing.sub(&transposed)?.scaled(0.5);
        let counter_rotating = square_from_fn(n, |row, col| {
            0.5 * (mixing[(row, col)] + mixing[(col, row)])
                / (roots.energy[row] + roots.energy[col])
        });
        let mut dipole_trend = electric_derivative.mul(&roots.momentum)?;
        // Negative-frequency modes have norm -1. Their field mixing is
        // symmetric with the opposite sign, and their separation is w_m+w_n.
        dipole_trend.add_assign(&moments.mul(&counter_rotating)?)?;
        hamiltonian_derivatives.push(positive);
        moment_derivatives.push(dipole_trend);
    }
    Ok((
        faraday_lines(
            &roots.energy,
            requested,
            &moments,
            &moment_derivatives,
            &hamiltonian_derivatives,
        ),
        roots.max_residual,
    ))
}
