// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Nuclear motion of the generated q-vSZP contraction and the attached
//! atom-centred core and diffuse shells. The reference uses the explicit
//! q-vSZP charge and coordination parametrization of
//! <https://doi.org/10.1063/5.0172373>.

use super::gaussian::ShellResponse;
use crate::formula::CoulombShell;
use crate::hessian::{
    dynamic_basis::shell_coefficient_second_derivative_component, overlap::RawOverlapHessianContext,
};
use crate::integrals::{GeneratedScfState, response_scalar_dcn, response_scalar_dq};
use crate::virtual_orbitals::invalid;
use crate::{GxtbError, Result};

pub(in crate::virtual_orbitals) fn shell_responses(
    state: &GeneratedScfState,
    shells: &[CoulombShell],
    owners: &[usize],
    coordinate: usize,
) -> Result<Vec<ShellResponse>> {
    let (atom, axis) = (coordinate / 3, coordinate % 3);
    let basis_cn = &state.coordination.basis_derivatives;
    let parent_shells = &state.scc_potential.shells;
    if shells.len() != owners.len()
        || shells.len() < parent_shells.len()
        || atom >= basis_cn.len()
        || owners.iter().any(|&owner| owner >= basis_cn.len())
    {
        return Err(invalid(
            "invalid physical shell ownership or nuclear coordinate",
        ));
    }
    if state.scc_options.iterate_qvszp_basis_charges {
        return Err(GxtbError::NotImplemented {
            feature: "the coupled nuclear response of iterated q-vSZP basis charges".into(),
            stage: "physical Gaussian contraction derivatives".into(),
        });
    }
    shells
        .iter()
        .zip(owners)
        .enumerate()
        .map(|(i, (shell, &owner))| {
            let mut center = [0.0; 3];
            if atom == owner {
                center[axis] = 1.0;
            }
            let mut coefficients = vec![0.0; shell.coefficients.len()];
            if let Some(parent) = parent_shells.get(i) {
                if owner != parent.atom_index
                    || parent.ao_offset != shell.ao_offset
                    || parent.coefficients != shell.coefficients
                    || parent.exponents != shell.exponents
                {
                    return Err(invalid(
                        "physical shell differs from the converged q-vSZP contraction",
                    ));
                }
                let q = response_scalar_dq(parent, atom, axis, &state.scc_options);
                let cn = response_scalar_dcn(parent, atom, axis, basis_cn);
                for (k, value) in coefficients.iter_mut().enumerate() {
                    *value = q * parent.response.dcoeff_dq[k] + cn * parent.response.dcoeff_dcn[k];
                }
            }
            Ok(ShellResponse {
                center,
                coefficients,
            })
        })
        .collect()
}

pub(in crate::virtual_orbitals) fn shell_mixed_coefficients(
    state: &GeneratedScfState,
    shells: &[CoulombShell],
    drivers: &RawOverlapHessianContext,
    x: usize,
    y: usize,
) -> Result<Vec<Vec<f64>>> {
    let originals = &state.scc_potential.shells;
    let dq = drivers.basis_charge_derivatives();
    let dcn = drivers.basis_cn_derivatives();
    let d2q = drivers.basis_charge_second_derivatives();
    let d2cn = drivers.basis_cn_second_derivatives();
    if shells.len() < originals.len()
        || drivers.shells().len() != originals.len()
        || x >= 3 * drivers.nat()
        || y >= 3 * drivers.nat()
    {
        return Err(invalid(
            "invalid shell basis or nuclear coordinates for mixed contraction response",
        ));
    }
    shells
        .iter()
        .enumerate()
        .map(|(i, shell)| {
            let mut out = vec![0.0; shell.coefficients.len()];
            if let Some(primal) = originals.get(i) {
                let built = &drivers.shells()[i];
                let atom = primal.atom_index;
                if built.atom_index != atom
                    || built.ao_offset != shell.ao_offset
                    || built.coefficients != primal.coefficients
                    || shell.coefficients != primal.coefficients
                {
                    return Err(invalid(
                        "analytic second derivatives use a different q-vSZP reference",
                    ));
                }
                if let Some(second) = &built.second_response {
                    shell_coefficient_second_derivative_component(
                        &primal.response,
                        second,
                        dq[atom][x],
                        dcn[atom][x],
                        dq[atom][y],
                        dcn[atom][y],
                        d2q[atom][x][y],
                        d2cn[atom][x][y],
                        &mut out,
                    );
                }
            }
            Ok(out)
        })
        .collect()
}
