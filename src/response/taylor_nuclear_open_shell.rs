// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Collinear fixed-occupation nuclear Taylor response on two coupled spin
//! spaces. The moving metric and occupied multipliers are handled separately
//! for each spin. The self-consistent functional couples them at every degree.
//! See [Dykstra and Jasien](https://doi.org/10.1016/0009-2614(84)85607-9)
//! for orbital differentiation through arbitrary order and
//! [Gonze](https://doi.org/10.1103/PhysRevA.52.1086) for the constrained
//! variational energy expansion.

use super::{
    Lower, MultiIndexTable, NuclearTaylorSource, occupied_identity, order_density,
    order_multiplier, order_rhs, order_rotation_oo, restrict_oo,
};
use crate::hessian::cpscf::{OccVirtResponsePropagator, refuse_smeared_reference};
use crate::hessian::cpscf_uhf::{UcphfSystem, ucphf_analytic_kernel_apply};
use crate::matrix::Matrix;
use crate::response::solver::{self, Amplitude, Density, ResponseReport, ResponseSystem};
use crate::response::solver_config::ResponseSolverConfig;
use crate::solvation::cpcmx_post;
use crate::{GeneratedScfOptions, GeneratedScfState, GxtbCalculator, GxtbError, Molecule, Result};

struct OrbitalSeries {
    rotations: Vec<Matrix>,
    fock_mo: Vec<Matrix>,
    overlap_mo: Vec<Matrix>,
    multiplier_mo: Vec<Matrix>,
}

impl OrbitalSeries {
    fn new(
        propagator: &OccVirtResponsePropagator,
        table: &MultiIndexTable,
        overlap: &[Matrix],
    ) -> Result<Self> {
        let norb = propagator.num_orbitals();
        let occupied = propagator.occupied_indices();
        let mut eigenvalues = Matrix::zeros(norb, norb);
        for (i, &eps) in propagator.orbital_energies.iter().enumerate() {
            eigenvalues[(i, i)] = eps;
        }
        let mut rotations = vec![Matrix::zeros(norb, norb); table.len()];
        rotations[0] = occupied_identity(norb, &occupied);
        let mut fock_mo = vec![Matrix::zeros(norb, norb); table.len()];
        fock_mo[0] = eigenvalues;
        let mut multiplier_mo = vec![Matrix::zeros(norb, norb); table.len()];
        multiplier_mo[0] = restrict_oo(&fock_mo[0], &occupied);
        let mut overlap_mo = vec![Matrix::zeros(norb, norb); table.len()];
        overlap_mo[0] = Matrix::identity(norb);
        for (target, matrix) in overlap_mo.iter_mut().zip(overlap).skip(1) {
            *target = propagator.fock_to_mo(matrix)?;
        }
        Ok(Self {
            rotations,
            fock_mo,
            overlap_mo,
            multiplier_mo,
        })
    }

    fn lower(&self) -> Lower<'_> {
        Lower {
            rotations: &self.rotations,
            fock_mo: &self.fock_mo,
            overlap_mo: &self.overlap_mo,
            multiplier_mo: &self.multiplier_mo,
        }
    }
}

fn spin_reference_density(generated: &GeneratedScfState) -> Result<[Matrix; 2]> {
    let state = &generated.electronic_state;
    Ok([
        state
            .alpha_density
            .clone()
            .ok_or_else(|| missing("alpha density"))?,
        state
            .beta_density
            .clone()
            .ok_or_else(|| missing("beta density"))?,
    ])
}

pub(super) struct SpinTaylor {
    spin: UcphfSystem,
    system: ResponseSystem<f64>,
    series: [OrbitalSeries; 2],
    pub(super) densities: Vec<[Matrix; 2]>,
    pub(super) report: ResponseReport,
}

impl SpinTaylor {
    pub(super) fn new(
        generated: &GeneratedScfState,
        table: &MultiIndexTable,
        overlap: &[Matrix],
    ) -> Result<Self> {
        let state = &generated.electronic_state;
        let spin = UcphfSystem::from_converged(
            state
                .alpha_fock
                .as_ref()
                .ok_or_else(|| missing("alpha Fock"))?,
            state
                .beta_fock
                .as_ref()
                .ok_or_else(|| missing("beta Fock"))?,
            &generated.overlap,
            state
                .alpha_electron_count
                .ok_or_else(|| missing("alpha electron count"))?,
            state
                .beta_electron_count
                .ok_or_else(|| missing("beta electron count"))?,
        )?;
        let system = ResponseSystem::molecular_unrestricted(&spin)?;
        let series = [
            OrbitalSeries::new(&spin.alpha, table, overlap)?,
            OrbitalSeries::new(&spin.beta, table, overlap)?,
        ];
        Ok(Self {
            spin,
            system,
            series,
            densities: vec![spin_reference_density(generated)?],
            report: ResponseReport::new(),
        })
    }

    pub(super) fn known(
        &self,
        table: &MultiIndexTable,
        index: usize,
    ) -> Result<([Matrix; 2], [Matrix; 2])> {
        let propagators = [&self.spin.alpha, &self.spin.beta];
        let known_density = |channel: usize| {
            let per_spin = &self.series[channel];
            let propagator = propagators[channel];
            let rotation = order_rotation_oo(
                propagator,
                table,
                index,
                &per_spin.rotations,
                &per_spin.overlap_mo,
            )?;
            let density = order_density(propagator, table, index, &per_spin.rotations, &rotation)?;
            Ok::<_, GxtbError>((rotation, density))
        };
        let (rotation_alpha, density_alpha) = known_density(0)?;
        let (rotation_beta, density_beta) = known_density(1)?;
        Ok((
            [rotation_alpha, rotation_beta],
            [density_alpha, density_beta],
        ))
    }

    pub(super) fn complete(
        &mut self,
        generated: &mut GeneratedScfState,
        options: &GeneratedScfOptions,
        table: &MultiIndexTable,
        rotations: [Matrix; 2],
        mut fock_known: [Matrix; 2],
        label: &str,
        config: &ResponseSolverConfig,
        allow_unconverged: bool,
    ) -> Result<()> {
        let index = self.densities.len() - 1;
        let propagators = [&self.spin.alpha, &self.spin.beta];
        let rhs = |channel: usize| {
            let propagator = propagators[channel];
            let fock_mo = propagator.fock_to_mo(&fock_known[channel])?;
            order_rhs(
                propagator,
                table,
                index,
                &self.series[channel].lower(),
                &fock_mo,
            )
        };
        let rhs_alpha = rhs(0)?;
        let rhs_beta = rhs(1)?;
        let amplitudes = Amplitude::from_ov_matrices(&self.system, &[&rhs_alpha, &rhs_beta])?;
        let (state, potential) = (&generated.electronic_state, &mut generated.scc_potential);
        let mut kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            let (alpha, beta) = dp.pair()?;
            let (fa, fb) = ucphf_analytic_kernel_apply(
                state,
                potential,
                options,
                &self.densities[0][0],
                &self.densities[0][1],
                alpha,
                beta,
            )?;
            Ok(Density::unrestricted(fa, fb))
        };
        let solution = solver::solve(&self.system, &mut kernel, &amplitudes, label, config)?;
        self.report.absorb(&solution);
        if !solution.converged && !allow_unconverged {
            return Err(GxtbError::InvalidInput(format!(
                "{label} did not converge (relative residual {:.3e})",
                solution.residual
            )));
        }

        let solved = solution.amplitudes.to_ov_matrices(&self.system)?;
        let mut delta = [
            Matrix::zeros(generated.overlap.nrows(), generated.overlap.ncols()),
            Matrix::zeros(generated.overlap.nrows(), generated.overlap.ncols()),
        ];
        for (channel, mut rotation) in rotations.into_iter().enumerate() {
            let propagator = propagators[channel];
            rotation.add_assign(&solved[channel])?;
            let orbital_series = &mut self.series[channel];
            let density = order_density(
                propagator,
                table,
                index,
                &orbital_series.rotations,
                &rotation,
            )?;
            delta[channel] = density.clone();
            delta[channel].add_scaled_assign(&self.densities[index][channel], -1.0)?;
            self.densities[index][channel] = density;
            orbital_series.rotations[index] = rotation;
        }
        let (response_alpha, response_beta) = ucphf_analytic_kernel_apply(
            state,
            potential,
            options,
            &self.densities[0][0],
            &self.densities[0][1],
            &delta[0],
            &delta[1],
        )?;
        for (channel, (orbital_series, response)) in self
            .series
            .iter_mut()
            .zip([response_alpha, response_beta])
            .enumerate()
        {
            fock_known[channel].add_assign(&response)?;
            let propagator = propagators[channel];
            orbital_series.fock_mo[index] = propagator.fock_to_mo(&fock_known[channel])?;
            orbital_series.multiplier_mo[index] =
                order_multiplier(propagator, table, index, &orbital_series.lower())?;
        }
        Ok(())
    }
}

pub(crate) fn spin_nuclear_taylor(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    pattern: &[[f64; 3]],
    field: [f64; 3],
    order: usize,
    config: &ResponseSolverConfig,
) -> Result<(Vec<f64>, ResponseReport)> {
    config.validate()?;
    if molecule.cell().is_some()
        || generated.magnetic_field.is_some()
        || !(1..=4).contains(&order)
        || !generated.scc_converged
    {
        return Err(GxtbError::InvalidInput(
            "open-shell nuclear Taylor response requires a converged real molecular reference and order 1 through 4".into(),
        ));
    }
    refuse_smeared_reference(
        &generated.electronic_state,
        "open-shell nuclear Taylor response",
    )?;
    let conductor =
        cpcmx_post::requested(options).then(|| cpcmx_post::electric::conductor_options(options));
    let reference = conductor.as_ref().unwrap_or(options);
    let source = NuclearTaylorSource::new_unrestricted(
        calculator,
        molecule,
        reference,
        generated,
        pattern,
        field,
        order,
        &spin_reference_density(generated)?,
    )?;
    let table = MultiIndexTable::new(1, order)?;
    let mut recursion = SpinTaylor::new(generated, &table, source.overlap_coefficients())?;
    for degree in 1..=order {
        let (rotations, density) = recursion.known(&table, degree)?;
        recursion.densities.push(density);
        let mut focks = source.spin_fock_taylor(generated, &recursion.densities)?;
        let fock = focks.swap_remove(degree);
        let label = format!("open-shell nuclear Taylor response, order {degree}");
        recursion.complete(
            generated, reference, &table, rotations, fock, &label, config, false,
        )?;
    }
    let SpinTaylor {
        densities, report, ..
    } = recursion;
    let mut coefficients = source.spin_energy_taylor(generated, &densities)?;
    if conductor.is_some() {
        let total_density = densities
            .into_iter()
            .map(|[mut alpha, beta]| {
                alpha.add_assign(&beta)?;
                Ok(alpha)
            })
            .collect::<Result<Vec<_>>>()?;
        let correction = cpcmx_post::nuclear_taylor_correction(
            molecule,
            options,
            generated,
            pattern,
            &total_density,
            source.overlap_coefficients(),
        )?;
        for (energy, delta) in coefficients.iter_mut().zip(correction).skip(1) {
            *energy += delta;
        }
    }
    if coefficients.iter().any(|value| !value.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "open-shell nuclear Taylor energy has a non-finite coefficient".into(),
        ));
    }
    Ok((coefficients, report))
}

fn missing(value: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("open-shell Taylor response requires {value}"))
}
