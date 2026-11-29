// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Spin-conserving collinear molecular magnetic circular dichroism.

use super::{ParityMatrices, magnetic_kernel_image, pair_local_image, rpa_bands};
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::prepare_cpscf_analytic_kernel;
use crate::hessian::cpscf_kernel_exchange::shell_charge_response;
use crate::hessian::cpscf_uhf::{PreparedUcphfKernel, UcphfSystem};
use crate::integrals::GeneratedScfState;
use crate::magnetic::giao::MagneticModel;
use crate::magnetic::mcd::McdSpectrum;
use crate::magnetic::mcd::london_tda::{
    centred_dipoles, faraday_lines, transition_operator, transport_field,
};
use crate::magnetic::susceptibility::{
    AntiHermitianKernel, MagneticOperators, ReferenceDensities, UnrestrictedImaginarySector,
};
use crate::matrix::Matrix;
use crate::response::{ResponseSolverConfig, TdMethod};
use crate::scf::generalized_symmetric_eigen;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
struct Pair {
    spin: usize,
    virtual_index: usize,
    occupied: usize,
}

pub(in crate::magnetic::mcd) fn spectrum(
    state: &mut GeneratedScfState,
    requested: usize,
    method: TdMethod,
    config: &ResponseSolverConfig,
) -> Result<McdSpectrum> {
    let electronic = &state.electronic_state;
    let options = &state.scc_options;
    prepare_cpscf_analytic_kernel(&mut state.scc_potential, options)?;
    let potential = &state.scc_potential;
    let base_density = [
        electronic
            .alpha_density
            .as_ref()
            .ok_or_else(|| missing("alpha density"))?,
        electronic
            .beta_density
            .as_ref()
            .ok_or_else(|| missing("beta density"))?,
    ];
    let ucphf = UcphfSystem::from_converged(
        electronic
            .alpha_fock
            .as_ref()
            .ok_or_else(|| missing("alpha Fock"))?,
        electronic
            .beta_fock
            .as_ref()
            .ok_or_else(|| missing("beta Fock"))?,
        electronic
            .overlap
            .as_ref()
            .ok_or_else(|| missing("overlap"))?,
        electronic
            .alpha_electron_count
            .ok_or_else(|| missing("alpha electron count"))?,
        electronic
            .beta_electron_count
            .ok_or_else(|| missing("beta electron count"))?,
    )?;
    let propagators = [&ucphf.alpha, &ucphf.beta];
    let mut pairs = Vec::new();
    for (spin, orbitals) in propagators.iter().enumerate() {
        let (Some(&homo), Some(&lumo)) = (orbitals.occupied().last(), orbitals.virtuals().first())
        else {
            continue;
        };
        let occupied = orbitals.orbital_energies[homo];
        let virtual_level = orbitals.orbital_energies[lumo];
        let gap = virtual_level - occupied;
        let floor = 128.0 * f64::EPSILON * occupied.abs().max(virtual_level.abs()).max(1.0);
        if !gap.is_finite() || gap <= floor.max(config.min_denominator) {
            return Err(GxtbError::InvalidInput(format!(
                "collinear MCD needs a resolved orbital gap in spin {spin}; found {gap:.6e} hartree"
            )));
        }
        for &i in orbitals.occupied() {
            pairs.extend(orbitals.virtuals().iter().map(|&a| Pair {
                spin,
                virtual_index: a,
                occupied: i,
            }));
        }
    }
    let n = pairs.len();
    if n == 0 {
        return Err(GxtbError::InvalidInput(
            "collinear MCD needs a spin-conserving excitation space".into(),
        ));
    }
    let model = MagneticModel::LondonPhasePlusTmag;
    let options_name = match method {
        TdMethod::Rpa => "RPA with both response parities and frequency signs",
        TdMethod::Tda => "TDA with the spin-conserving resonant block",
    };
    let mut warnings = vec![format!(
        "MODEL [mcd] collinear spin-conserving {options_name}; orbital response at fixed spin counts. {}. Field is in Gaussian atomic units. [experimental]",
        model.declaration(),
    )];
    let operators = MagneticOperators::build(
        state,
        options,
        model,
        &ReferenceDensities::Unrestricted {
            alpha: base_density[0],
            beta: base_density[1],
        },
    )?;
    let sector = UnrestrictedImaginarySector::new(
        state,
        &ucphf,
        operators.shell_charges.clone(),
        config.clone(),
    )?;
    let even_kernel = PreparedUcphfKernel::from_prepared(
        electronic,
        potential,
        options,
        base_density[0],
        base_density[1],
    )?;
    let mut fields = [(); 2].map(|_| Vec::with_capacity(3));
    let mut residual = 0.0_f64;
    let mut converged = state.scc_converged && state.scf.converged;
    for (axis, theta) in operators.theta.into_iter().enumerate() {
        let response = sector.solve(
            [&operators.phi[0][axis], &operators.phi[1][axis]],
            Some(&operators.sigma[axis]),
            "collinear MCD ground-state orbital response",
        )?;
        for (spin, mut leg) in response.into_iter().enumerate() {
            warnings.append(&mut leg.warnings);
            residual = residual.max(leg.residual);
            converged &= leg.converged;
            let orbital = propagators[spin];
            fields[spin].push(transport_field(
                orbital.occupied(),
                orbital.virtuals(),
                &orbital.orbital_energies,
                theta.clone(),
                operators.sigma[axis].clone(),
                leg,
            )?);
        }
    }

    let mut parity = ParityMatrices {
        even: Matrix::zeros(n, n),
        odd: Matrix::zeros(n, n),
        field_mixing: [(); 3].map(|_| Matrix::zeros(n, n)),
    };
    let charges = &operators.shell_charges;
    let nao = potential.overlap.nrows();
    let scale = sector.exchange_scale();
    let vacant_spin_direction = Matrix::zeros(nao, nao);
    for (column, pair) in pairs.iter().enumerate() {
        let source = propagators[pair.spin];
        let ca = &source.orbital_coefficients;
        let mut core = Matrix::zeros(ca.ncols(), ca.ncols());
        core[(pair.virtual_index, pair.occupied)] = 1.0;
        core[(pair.occupied, pair.virtual_index)] = 1.0;
        let density = ca.mul(&core)?.mul_transpose(ca)?;
        let channels = if pair.spin == 0 {
            [&density, &vacant_spin_direction]
        } else {
            [&vacant_spin_direction, &density]
        };
        let (alpha, beta) = even_kernel.apply(channels[0], channels[1])?;
        let even_ao = [alpha, beta];
        let charge = shell_charge_response(
            &potential.overlap,
            &potential.ao_shell,
            charges.len(),
            &density,
        )?;
        for (spin, (target, even)) in propagators.iter().zip(&even_ao).enumerate() {
            let same = spin == pair.spin;
            let even_mo = target.fock_to_mo(even)?;
            let local = pair_local_image(
                potential,
                base_density[spin],
                charges,
                &density,
                even,
                if options.include_ofx { scale } else { 0.0 },
                same,
            )?;
            for (axis, field) in fields[spin].iter().enumerate() {
                let mut value = magnetic_kernel_image(
                    potential,
                    &sector,
                    base_density[spin],
                    same.then_some(&density),
                    &local,
                    field,
                    &charge,
                    scale,
                )?;
                if same {
                    let rotation = field.rotation.mul(&core)?;
                    let direction = ca
                        .mul(&rotation.sub(&rotation.transpose())?)?
                        .mul_transpose(ca)?;
                    value.add_assign(&sector.kernel(&direction)?)?;
                }
                let mut response = target.fock_to_mo(&value)?;
                let outer = even_mo.mul(&field.rotation)?;
                response.add_assign(&outer.sub(&outer.transpose())?)?;
                for (row, final_pair) in pairs.iter().enumerate().filter(|(_, p)| p.spin == spin) {
                    let mut value = response[(final_pair.virtual_index, final_pair.occupied)];
                    if same && final_pair.occupied == pair.occupied {
                        value += field.fock[(final_pair.virtual_index, pair.virtual_index)];
                    }
                    if same && final_pair.virtual_index == pair.virtual_index {
                        value -= field.fock[(pair.occupied, final_pair.occupied)];
                    }
                    parity.field_mixing[axis][(row, column)] = value;
                }
            }
            for (row, final_pair) in pairs.iter().enumerate().filter(|(_, p)| p.spin == spin) {
                parity.even[(row, column)] =
                    even_mo[(final_pair.virtual_index, final_pair.occupied)];
            }
        }
        core[(pair.occupied, pair.virtual_index)] = -1.0;
        let odd_ao = ca.mul(&core)?.mul_transpose(ca)?;
        let odd = source.fock_to_mo(&sector.kernel(&odd_ao)?)?;
        for (row, final_pair) in pairs
            .iter()
            .enumerate()
            .filter(|(_, p)| p.spin == pair.spin)
        {
            parity.odd[(row, column)] = odd[(final_pair.virtual_index, final_pair.occupied)];
        }
        let gap =
            source.orbital_energies[pair.virtual_index] - source.orbital_energies[pair.occupied];
        parity.even[(column, column)] += gap;
        parity.odd[(column, column)] += gap;
    }
    for (label, matrix) in [("even", &mut parity.even), ("odd", &mut parity.odd)] {
        let asymmetry = matrix.sub(&matrix.transpose())?.max_abs();
        if !asymmetry.is_finite() || asymmetry > 1e-10 * matrix.max_abs().max(1.0) {
            return Err(GxtbError::InvalidInput(format!(
                "collinear MCD {label}-sector Hermiticity defect {asymmetry:.6e}"
            )));
        }
        matrix.symmetrize();
    }
    let mut electric = Matrix::zeros(3, n);
    let mut derivatives = [(); 3].map(|_| Matrix::zeros(3, n));
    for (axis, dipole) in centred_dipoles(state)?.iter().enumerate() {
        for (spin, orbital) in propagators.iter().enumerate() {
            let c = &orbital.orbital_coefficients;
            let (operator, response) =
                transition_operator(dipole, c, &c.transpose(), &fields[spin])?;
            for (column, pair) in pairs.iter().enumerate().filter(|(_, p)| p.spin == spin) {
                electric[(axis, column)] = operator[(pair.occupied, pair.virtual_index)];
                for field in 0..3 {
                    derivatives[field][(axis, column)] =
                        response[field][(pair.virtual_index, pair.occupied)];
                }
            }
        }
    }
    let states = match method {
        TdMethod::Rpa => {
            let (states, pole_residual) = rpa_bands(&parity, &electric, &derivatives, requested)?;
            residual = residual.max(pole_residual);
            converged &= pole_residual <= config.tolerance;
            states
        }
        TdMethod::Tda => {
            let mut resonant = parity.even;
            resonant.add_assign(&parity.odd)?;
            let resonant = resonant.scaled(0.5);
            let roots = generalized_symmetric_eigen(&resonant, &Matrix::identity(n))?;
            if roots.values[0] <= 0.0 {
                return Err(GxtbError::InvalidInput(format!(
                    "collinear MCD requires a stable TDA spectrum; lowest root {:.6e} hartree",
                    roots.values[0],
                )));
            }
            let mut perturbations = Vec::with_capacity(3);
            let mut moments_prime = Vec::with_capacity(3);
            for (mixing, electric_prime) in parity.field_mixing.into_iter().zip(derivatives) {
                let block = mixing.sub(&mixing.transpose())?.scaled(0.5);
                perturbations.push(roots.vectors.transpose_mul(&block)?.mul(&roots.vectors)?);
                moments_prime.push(electric_prime.mul(&roots.vectors)?);
            }
            faraday_lines(
                &roots.values,
                requested,
                &electric.mul(&roots.vectors)?,
                &moments_prime,
                &perturbations,
            )
        }
    };
    Ok(McdSpectrum {
        states,
        converged,
        max_residual: residual,
        warnings,
    })
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("collinear MCD needs the converged {what}"))
}
