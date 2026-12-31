// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Linear magnetic Fock and metric at the zero-field reference.
//!
//! See [Ditchfield](https://doi.org/10.1080/00268977400100711)
//! for the field-dependent basis and fixed-density operator derivatives.

use super::{acp_projector_factors, aes};
use crate::error::{GxtbError, Result};
use crate::integrals::{AesMomentParity, GeneratedScfState};
use crate::magnetic::field::{
    LondonPhase, LondonPhaseModel, acp_projector_row_owners, strip_complex_channels,
};
use crate::magnetic::giao::{
    MomentOrigin, SPEED_OF_LIGHT_AU, angular_momentum_matrices, h0_first_derivative,
    london_overlap_first_derivative,
};
use crate::magnetic::scf_complex::{
    ComplexMatrix, complex_unified_exchange, exchange_inputs, exchange_lambda_response_potential,
};
use crate::magnetic::susceptibility::{ExchangeSlots, ReferenceDensities};
use crate::matrix::Matrix;

pub(in crate::magnetic) struct FullOperatorFirstOrder {
    pub sigma: [Matrix; 3],
    pub phi: Vec<[Matrix; 3]>,
    pub shell_charges: Vec<f64>,
}

/// At a real zero-field density, the explicit changes of the shell populations
/// and AES moments vanish to first order by transpose parity. Their Fock
/// potentials still multiply the derivatives of the corresponding operators.
/// The explicitly complex exchange depends on the changed metric in all slots.
pub(in crate::magnetic) fn full_operator_first_order(
    state: &GeneratedScfState,
    reference: &ReferenceDensities<'_>,
) -> Result<FullOperatorFirstOrder> {
    let potential = &state.scc_potential;
    let options = &state.scc_options;
    let n = state.ao_count;
    let total = reference.total()?;
    let mut local = strip_complex_channels(potential);
    let variables = local.scc_variables_from_density(&total)?;
    let samples = reference.channels();
    let metric = ComplexMatrix::from_real(state.overlap.clone());
    let sigma = london_overlap_first_derivative(potential)?;
    let angular = angular_momentum_matrices(potential, MomentOrigin::PairMidpoint)?;
    let mut shared = h0_first_derivative(state, options)?;
    let mut response: Vec<_> = samples
        .iter()
        .map(|_| [(); 3].map(|_| Matrix::zeros(n, n)))
        .collect();
    let spin = match reference {
        ReferenceDensities::Restricted(_) => None,
        ReferenceDensities::Unrestricted { alpha, beta } if potential.reads_magnetization() => {
            Some(potential.shell_magnetization(alpha, beta)?)
        }
        ReferenceDensities::Unrestricted { .. } => None,
    };

    let mut common_lambda = vec![0.0; variables.shell_charges.len()];
    let scale = reference.exchange_scale();
    if let Some(inputs) = exchange_inputs(potential, &variables.shell_charges) {
        let g = &inputs.kernel;
        for (channel, density) in samples.iter().enumerate() {
            let density = ComplexMatrix::from_real((*density).clone());
            let exchange = complex_unified_exchange(
                &density,
                &metric,
                &g.g_shell,
                &g.k_atom,
                &g.shell_lambda,
                &g.ri,
                &potential.ao_shell,
                &g.ao_atom,
            )?;
            for (target, value) in common_lambda
                .iter_mut()
                .zip(exchange_lambda_response_potential(&inputs, &exchange))
            {
                *target += scale * value;
            }
            let slots = ExchangeSlots {
                density: &density,
                inputs: potential
                    .unified_exchange_kernel_inputs(&variables.shell_charges)
                    .expect("the same enabled exchange reference"),
                ao_shell: &potential.ao_shell,
            };
            for (axis, overlap) in sigma.iter().enumerate() {
                let delta = ComplexMatrix {
                    re: Matrix::zeros(n, n),
                    im: overlap.clone(),
                };
                let exchange = slots.fock_derivative(&metric, &delta)?;
                if exchange.re.max_abs() > 1e-10 * exchange.im.max_abs().max(1.0) {
                    return Err(GxtbError::InvalidInput(
                        "London exchange derivative has a real component".into(),
                    ));
                }
                response[channel][axis] = exchange.im.scaled(scale);
            }
        }
    }
    for axis in 0..3 {
        let mut field = [0.0; 3];
        field[axis] = 1.0;
        let phase = LondonPhase::new(potential, field, LondonPhaseModel::FullOperator)?;
        local.overlap = sigma[axis].clone();
        local.aes_moment_block_cache = aes::first(potential, field, &phase.angle)?;
        let charge = local.nonlinear_energy_and_fock_with_aes_parity(
            &total,
            &variables,
            false,
            AesMomentParity::Antisymmetric,
        )?;
        shared[axis].add_assign(&charge.fock)?;
        crate::scf::add_shell_potential_to_ao(
            &mut shared[axis],
            &sigma[axis],
            &potential.ao_shell,
            &common_lambda,
        )?;
        shared[axis].add_scaled_assign(&angular[axis], -0.5 / SPEED_OF_LIGHT_AU)?;
        if let Some(rows) = potential.acp_projector_overlap.as_ref() {
            let (factors, _) = acp_projector_factors(potential, options, rows, field, true)?;
            let owners = acp_projector_row_owners(potential, options, rows.nrows())?;
            let mut first = factors.im;
            let a = (axis + 1) % 3;
            let b = (axis + 2) % 3;
            for (row, (_, centre)) in owners.iter().enumerate() {
                for (mu, right) in phase.ao_center.iter().enumerate() {
                    let theta =
                        (centre[a] * right[b] - centre[b] * right[a]) / (2.0 * SPEED_OF_LIGHT_AU);
                    first[(row, mu)] += rows[(row, mu)] * theta;
                }
            }
            for row in 0..rows.nrows() {
                let weight = potential
                    .acp_projector_weights
                    .as_ref()
                    .map_or(1.0, |weights| weights[row]);
                for mu in 0..n {
                    for nu in 0..n {
                        shared[axis][(mu, nu)] += weight
                            * (rows[(row, mu)] * first[(row, nu)]
                                - first[(row, mu)] * rows[(row, nu)]);
                    }
                }
            }
        }
        for channel in &mut response {
            channel[axis].add_assign(&shared[axis])?;
        }
        if let Some(spin) = &spin
            && let Some((_, alpha, beta)) = local.spin_terms(&variables.shell_charges, spin)?
        {
            response[0][axis].add_assign(&alpha)?;
            response[1][axis].add_assign(&beta)?;
        }
    }
    for axis in &response {
        for matrix in axis {
            let mut defect = matrix.transpose();
            defect.add_assign(matrix)?;
            if defect.max_abs() > 1e-10 * matrix.max_abs().max(1.0) {
                return Err(GxtbError::InvalidInput(
                    "full-operator London first Fock is not antisymmetric".into(),
                ));
            }
        }
    }
    Ok(FullOperatorFirstOrder {
        sigma,
        phi: response,
        shell_charges: variables.shell_charges,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::magnetic::field::{
        MagneticFieldOptions, imaginary_fd_reference::restricted_fock_evaluator,
    };
    use crate::magnetic::full_phase::FullOperatorBlocks;
    use crate::{CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

    #[test]
    fn full_operator_first_order_operators_match_water_at_four_fields() {
        let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let water = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).unwrap();
        let state = calculator
            .generate_scf_state(&water, GeneratedScfOptions::default())
            .unwrap();
        assert!(state.scc_converged);
        let reference = &state.scf.density;
        let analytic =
            full_operator_first_order(&state, &ReferenceDensities::Restricted(reference)).unwrap();
        let density = ComplexMatrix::from_real(reference.clone());
        let config = MagneticFieldOptions {
            phase_model: LondonPhaseModel::FullOperator,
            ..Default::default()
        };
        let mut raw_errors = [[0.0_f64; 2]; 4];
        let mut richardson = [0.0_f64; 2];
        for (axis, (sigma, phi)) in analytic.sigma.iter().zip(&analytic.phi[0]).enumerate() {
            let mut differences = Vec::new();
            for (i, width) in [0.32, 0.16, 0.08, 0.04].into_iter().enumerate() {
                let at = |sign| {
                    let mut field = [0.0; 3];
                    field[axis] = sign * width;
                    let factors =
                        FullOperatorBlocks::build(&state, &state.scc_options, field).unwrap();
                    let phase =
                        LondonPhase::new(&state.scc_potential, field, config.phase_model).unwrap();
                    let fock = restricted_fock_evaluator(&state, field, &config).unwrap()(&density)
                        .unwrap();
                    [phase.apply_complex(&factors.overlap).im, fock.im]
                };
                let [positive, negative] = [at(1.0), at(-1.0)];
                let finite = [
                    positive[0].sub(&negative[0]).unwrap().scaled(0.5 / width),
                    positive[1].sub(&negative[1]).unwrap().scaled(0.5 / width),
                ];
                for (part, expected) in [sigma, phi].into_iter().enumerate() {
                    raw_errors[i][part] =
                        raw_errors[i][part].max(finite[part].sub(expected).unwrap().max_abs());
                }
                differences.push(finite);
            }
            for (part, expected) in [sigma, phi].into_iter().enumerate() {
                let mut estimate = differences[3][part].scaled(4.0 / 3.0);
                estimate
                    .add_scaled_assign(&differences[2][part], -1.0 / 3.0)
                    .unwrap();
                richardson[part] = richardson[part].max(estimate.sub(expected).unwrap().max_abs());
            }
        }
        println!(
            "H2O full London AO magnetic metric/Fock differences {raw_errors:?}, Richardson {richardson:?}"
        );
        for part in 0..2 {
            assert!((3.5..=4.5).contains(&(raw_errors[0][part] / raw_errors[1][part])));
            assert!(richardson[part] < 2e-10);
        }
    }
}
