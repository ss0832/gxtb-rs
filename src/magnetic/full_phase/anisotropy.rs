// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! London corrections to the two-origin H0 dipole-field operator.

use crate::error::{GxtbError, Result};
use crate::formula::ContractedGaussian;
use crate::formula::diatomic::spherical_overlap_from_cartesian;
use crate::integrals::{
    GeneratedScfState, ShellBasis, build_h0_anisotropy_atom_fields,
    build_h0_anisotropy_pair_parameters, h0_anisotropy_offsite_block,
};
use crate::magnetic::giao::{DIPOLE_POWERS, SPEED_OF_LIGHT_AU};
use crate::magnetic::london::{
    london_cartesian_delta_blocks, london_cartesian_first_moments, pair_wave_vector,
};
use crate::magnetic::scf_complex::ComplexMatrix;
use crate::matrix::Matrix;

/// The operator factor beyond the Peierls phase, for a finite field or a
/// first magnetic derivative. The same production field contraction maps both.
fn correction(
    state: &GeneratedScfState,
    field: [f64; 3],
    first_order: bool,
) -> Result<ComplexMatrix> {
    let mut output = ComplexMatrix::zeros(state.ao_count, state.ao_count);
    if state.electronic_state.h0_anisotropy.is_none() {
        return Ok(output);
    }
    let potential = &state.scc_potential;
    if state.scc_options.h0_anisotropy.is_some() || potential.molecule.cell().is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the operator-valued London phase needs generated molecular H0 anisotropy integrals; a supplied AO matrix or a periodic image sum has no molecular pair operator representation".into(),
            stage: "molecular GIAO anisotropy of the zeroth-order Hamiltonian".into(),
        });
    }
    let parameters =
        build_h0_anisotropy_pair_parameters(&potential.molecule, &potential.parameters.gxtb())?;
    let fields = build_h0_anisotropy_atom_fields(&potential.molecule, &parameters)?;
    let shells = &potential.shells;
    let functions: Vec<_> = shells
        .iter()
        .map(|shell| shell.cartesian_functions(&shell.coefficients))
        .collect();
    for (i, left) in shells.iter().enumerate() {
        for (j, right) in shells.iter().enumerate().skip(i + 1) {
            let (wave, midpoint) = pair_wave_vector(field, left.center, right.center);
            if wave == [0.0; 3] {
                continue;
            }
            let blocks = |origin| {
                dipole_delta(
                    [left, right],
                    [&functions[i], &functions[j]],
                    origin,
                    midpoint,
                    wave,
                    first_order,
                )
            };
            let [left_real, left_imaginary] = blocks(left.center)?;
            let [right_real, right_imaginary] = blocks(right.center)?;
            let site_fields = [fields[left.atom_index], fields[right.atom_index]];
            let imaginary = h0_anisotropy_offsite_block(
                &left_imaginary,
                &right_imaginary,
                site_fields[0],
                site_fields[1],
            )?;
            let real = h0_anisotropy_offsite_block(
                &left_real,
                &right_real,
                site_fields[0],
                site_fields[1],
            )?;
            for row in 0..left.ao_count {
                for col in 0..right.ao_count {
                    let mu = left.ao_offset + row;
                    let nu = right.ao_offset + col;
                    output.re[(mu, nu)] = real[(row, col)];
                    output.re[(nu, mu)] = real[(row, col)];
                    output.im[(mu, nu)] = imaginary[(row, col)];
                    output.im[(nu, mu)] = -imaginary[(row, col)];
                }
            }
        }
    }
    Ok(output)
}

fn dipole_delta(
    [left, right]: [&ShellBasis; 2],
    [left_functions, right_functions]: [&[ContractedGaussian]; 2],
    origin: [f64; 3],
    midpoint: [f64; 3],
    wave: [f64; 3],
    first_order: bool,
) -> Result<[[Matrix; 3]; 2]> {
    let spherical = |block| {
        spherical_overlap_from_cartesian(block, left.angular_momentum, right.angular_momentum)
    };
    let mut out = [(); 2].map(|_| [(); 3].map(|_| Matrix::zeros(left.ao_count, right.ao_count)));
    if first_order {
        let moments = london_cartesian_first_moments(
            left_functions,
            right_functions,
            origin,
            midpoint,
            wave,
            &DIPOLE_POWERS,
        )?;
        for (target, value) in out[1].iter_mut().zip(&moments) {
            *target = spherical(value)?;
        }
    } else {
        let moments = london_cartesian_delta_blocks(
            left_functions,
            right_functions,
            origin,
            wave,
            &DIPOLE_POWERS,
        )?;
        for (axis, (real, imaginary)) in moments.iter().enumerate() {
            out[0][axis] = spherical(real)?;
            out[1][axis] = spherical(imaginary)?;
        }
    }
    Ok(out)
}

pub(super) fn h0_anisotropy_delta(
    state: &GeneratedScfState,
    field: [f64; 3],
) -> Result<ComplexMatrix> {
    correction(state, field, false)
}

pub(in crate::magnetic) fn h0_anisotropy_first(state: &GeneratedScfState) -> Result<[Matrix; 3]> {
    let mut values = [(); 3].map(|_| Matrix::zeros(state.ao_count, state.ao_count));
    let Some(bare) = state.electronic_state.h0_anisotropy.as_ref() else {
        return Ok(values);
    };
    let centres = crate::magnetic::field::LondonPhase::new(
        &state.scc_potential,
        [0.0; 3],
        crate::magnetic::field::LondonPhaseModel::FullOperator,
    )?
    .ao_center;
    for (axis, value) in values.iter_mut().enumerate() {
        let mut field = [0.0; 3];
        field[axis] = 1.0;
        *value = correction(state, field, true)?.im;
        let a = (axis + 1) % 3;
        let b = (axis + 2) % 3;
        for (mu, left) in centres.iter().enumerate() {
            for (nu, right) in centres.iter().enumerate() {
                let phase = (left[a] * right[b] - left[b] * right[a]) / (2.0 * SPEED_OF_LIGHT_AU);
                value[(mu, nu)] += phase * bare[(mu, nu)];
            }
        }
    }
    Ok(values)
}
