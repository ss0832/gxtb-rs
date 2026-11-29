// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Coupled collinear electric and magnetic London response.

use super::{LondonProblem, ecd_operators, electric_connection, expect_symmetric};
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::OccVirtResponsePropagator;
use crate::hessian::cpscf_uhf::{PreparedUcphfKernel, UcphfSystem};
use crate::integrals::GeneratedScfState;
use crate::magnetic::field::LondonPhaseModel;
use crate::magnetic::susceptibility::{
    AntiHermitianKernel, ReferenceDensities, UnrestrictedImaginarySector,
};
use crate::matrix::Matrix;
use crate::response::ResponseSolverConfig;
use crate::response::tda::OvSpace;

#[cfg(test)]
mod tests;

pub(super) fn assemble(
    state: &mut GeneratedScfState,
    config: &ResponseSolverConfig,
    phase: LondonPhaseModel,
) -> Result<LondonProblem> {
    let electronic = &state.electronic_state;
    let alpha = electronic
        .alpha_density
        .as_ref()
        .ok_or_else(|| missing("alpha density"))?;
    let beta = electronic
        .beta_density
        .as_ref()
        .ok_or_else(|| missing("beta density"))?;
    let options = &state.scc_options;
    let operators = ecd_operators(
        state,
        &ReferenceDensities::Unrestricted { alpha, beta },
        phase,
    )?;
    let (electric_ao, connection_ao) = electric_connection(state, &operators.sigma)?;
    let propagator = UcphfSystem::from_converged(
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
    let orbitals = [&propagator.alpha, &propagator.beta];
    let spaces = orbitals.map(OvSpace::from_propagator);
    let starts = [0, spaces[0].dim()];
    let n = starts[1] + spaces[1].dim();
    if n == 0 {
        return Err(GxtbError::InvalidInput(
            "London ECD needs occupied and virtual spin orbitals".into(),
        ));
    }
    for (space, spin) in spaces.iter().zip(["alpha", "beta"]) {
        if let Some(min_gap) = space.gaps.iter().copied().reduce(f64::min)
            && (!min_gap.is_finite() || min_gap <= config.min_denominator)
        {
            return Err(GxtbError::InvalidInput(format!(
                "collinear London ECD needs a resolved {spin} gap; found {min_gap:.6e} hartree",
            )));
        }
    }
    let mut odd = Matrix::zeros(n, n);
    let mut even = Matrix::zeros(n, n);
    let mut electric = [(); 3].map(|_| Vec::with_capacity(n));
    let mut magnetic = [(); 3].map(|_| Vec::with_capacity(n));
    let mut connection = [(); 3].map(|_| Vec::with_capacity(n));
    #[cfg(test)]
    let mut static_response = [0.0; 3];
    {
        let sector =
            UnrestrictedImaginarySector::new(state, &propagator, operators.shell_charges, *config)?;
        for spin in 0..2 {
            let p = orbitals[spin];
            let space = &spaces[spin];
            for (column, (a, i)) in ov_indices(space).enumerate() {
                let density = occupied_virtual_density(p, a, i, -1.0)?;
                let image = p.fock_to_mo(&sector.kernel(&density)?)?;
                for (row, value) in space.flatten(&image).into_iter().enumerate() {
                    odd[(starts[spin] + row, starts[spin] + column)] = value;
                }
                odd[(starts[spin] + column, starts[spin] + column)] += space.gaps[column];
            }
            for axis in 0..3 {
                let sigma = &operators.sigma[axis];
                let metric = p.metric_density_response(sigma)?;
                let potential = sector.kernel(&metric)?;
                let sigma_mo = p.fock_to_mo(sigma)?;
                let mut drive = p.fock_to_mo(&operators.phi[spin][axis])?;
                drive.add_assign(&p.fock_to_mo(&potential)?)?;
                for (a, i) in ov_indices(space) {
                    drive[(a, i)] -= p.orbital_energies[i] * sigma_mo[(a, i)];
                }
                magnetic[axis].extend(space.flatten(&drive));
                electric[axis].extend(space.flatten(&p.fock_to_mo(&electric_ao[axis])?));
                connection[axis].extend(space.flatten(&p.fock_to_mo(&connection_ao[axis])?));
            }
        }
        #[cfg(test)]
        for axis in 0..3 {
            let response = sector.solve(
                [&operators.phi[0][axis], &operators.phi[1][axis]],
                Some(&operators.sigma[axis]),
                "collinear London ECD static sum rule",
            )?;
            for spin in 0..2 {
                assert!(response[spin].converged, "{:?}", response[spin].warnings);
                let range = starts[spin]..starts[spin] + spaces[spin].dim();
                static_response[axis] -= magnetic[axis][range]
                    .iter()
                    .zip(spaces[spin].flatten(&response[spin].amplitude))
                    .map(|(drive, rotation)| drive * rotation)
                    .sum::<f64>();
            }
        }
    }
    let even_kernel =
        PreparedUcphfKernel::new(electronic, &mut state.scc_potential, options, alpha, beta)?;
    let zero = Matrix::zeros(alpha.nrows(), alpha.ncols());
    for spin in 0..2 {
        for (column, (a, i)) in ov_indices(&spaces[spin]).enumerate() {
            let density = occupied_virtual_density(orbitals[spin], a, i, 1.0)?;
            let (a, b) = if spin == 0 {
                even_kernel.apply(&density, &zero)?
            } else {
                even_kernel.apply(&zero, &density)?
            };
            for (target, image) in [a, b].iter().enumerate() {
                let image = orbitals[target].fock_to_mo(image)?;
                for (row, value) in spaces[target].flatten(&image).into_iter().enumerate() {
                    even[(starts[target] + row, starts[spin] + column)] = value;
                }
            }
            even[(starts[spin] + column, starts[spin] + column)] += spaces[spin].gaps[column];
        }
    }
    expect_symmetric(&even, "coupled even-sector matrix")?;
    expect_symmetric(&odd, "spin-diagonal odd-sector matrix")?;
    even.symmetrize();
    odd.symmetrize();
    Ok(LondonProblem {
        even,
        odd,
        electric,
        magnetic,
        connection,
        transition_scale: 1.0,
        #[cfg(test)]
        static_response,
    })
}

fn ov_indices(space: &OvSpace) -> impl Iterator<Item = (usize, usize)> + '_ {
    space
        .occupied
        .iter()
        .flat_map(|&i| space.virtuals.iter().map(move |&a| (a, i)))
}

fn occupied_virtual_density(
    p: &OccVirtResponsePropagator,
    a: usize,
    i: usize,
    parity: f64,
) -> Result<Matrix> {
    let mut transition = Matrix::zeros(p.num_orbitals(), p.num_orbitals());
    transition[(a, i)] = p.occupations[i];
    transition[(i, a)] = parity * p.occupations[i];
    let c = &p.orbital_coefficients;
    c.mul(&transition)?.mul_transpose(c)
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("collinear London ECD needs the converged {what}"))
}
