// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Pure static field derivatives of restoration on the conductor density.

use std::sync::Arc;

use super::{atomic_charge_response, failure, require_converged};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::jet::Jet;
use crate::matrix::Matrix;
use crate::response::assembly_2np1::AssemblyOptions;
use crate::response::dynamic_beta::damped;
use crate::response::perturbation::PerturbationId;
use crate::response::solver::ResponseReport;
use crate::response::solver_config::ResponseSolverConfig;
use crate::response::taylor_response::{
    TaylorResponse, TaylorResponseOptions, spin_electric_densities, taylor_response_from_state,
};
use crate::solvation::restoring_charge::RestoringCoupling;
use crate::{GxtbError, Molecule, Result};

pub(crate) type FieldJet = Jet<3, 4, 35>;

pub(crate) fn require_undamped_static(is_static: bool, damping: Option<f64>) -> Result<()> {
    if !is_static || damping.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the frequency-dependent post-SCF CPCM-X response of the additive restoring free energy on the conductor density".into(),
            stage: "time-dependent post-SCF CPCM-X restoration".into(),
        });
    }
    Ok(())
}

pub(crate) fn require_static_reference(
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    order: usize,
) -> Result<()> {
    let class = options.reference_class_for(molecule);
    if !(class.is_restricted() || class.is_unrestricted())
        || options.magnetic_field.is_some()
    {
        return Err(GxtbError::NotImplemented {
            feature: "the static post-SCF CPCM-X electric restoration requires a real collinear reference".into(),
            stage: "post-SCF CPCM-X static electric response of magnetic or spinor states".into(),
        });
    }
    if order > 4 {
        return Err(GxtbError::NotImplemented {
            feature: format!("post-SCF CPCM-X electric Taylor energy at order {order}"),
            stage: "post-SCF CPCM-X electric restoration above fourth order".into(),
        });
    }
    Ok(())
}

pub(crate) fn conductor_options(options: &GeneratedScfOptions) -> GeneratedScfOptions {
    let mut options = options.clone();
    if let Some(solvent) = options.solvation.as_mut() {
        solvent.cpcmx = None;
    }
    options
}

pub(crate) struct ElectricCorrection {
    energy: FieldJet,
    pub report: ResponseReport,
    pub solve_count: usize,
}

impl ElectricCorrection {
    /// Dipole derivatives use the negative of the electric energy derivative.
    pub(crate) fn dipole_derivative<const ORDER: usize>(&self, slots: [usize; ORDER]) -> f64 {
        let mut alpha = [0; 3];
        for axis in slots {
            alpha[axis] += 1;
        }
        -self
            .energy
            .derivative(&alpha)
            .expect("static electric Taylor derivative is available")
    }
}

pub(crate) fn static_correction(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    order: usize,
    solver: &ResponseSolverConfig,
    assembly: &AssemblyOptions,
) -> Result<ElectricCorrection> {
    let molecule = &generated.scc_potential.molecule;
    require_static_reference(molecule, options, order)?;
    require_converged(generated.scc_converged, "conductor SCF")?;
    let directions = [0, 1, 2].map(|axis| PerturbationId::ElectricField { axis });
    let controls = TaylorResponseOptions {
        solver: *solver,
        assembly: *assembly,
    };
    let reference = conductor_options(options);
    if damped::is_thermal(generated) || generated.reference_class().is_unrestricted() {
        let (table, density, report) = if damped::is_thermal(generated) {
            damped::equilibrium::field_density_series(generated, &reference, order, solver)?
        } else {
            spin_electric_densities(generated, &reference, order, &controls)?
        };
        if !assembly.allow_unconverged {
            require_converged(report.converged, "conductor Taylor density response")?;
        }
        let coefficients = density.iter().enumerate().skip(1).map(|(i, density)| {
            let alpha = table.multi_index(i).try_into().map_err(|_| {
                failure("the restoring field response requires three Cartesian field variables")
            })?;
            Ok((alpha, density))
        });
        let energy = restoring_field_density_jet(generated, options, coefficients)?;
        return Ok(ElectricCorrection {
            energy,
            solve_count: report.solves.len(),
            report,
        });
    }
    let response =
        taylor_response_from_state(generated, &reference, &directions, order, &controls)?;
    if !assembly.allow_unconverged {
        require_converged(response.converged, "conductor Taylor density response")?;
    }
    Ok(ElectricCorrection {
        energy: restoring_field_energy(generated, options, &response)?,
        report: response.report,
        solve_count: response.solve_count,
    })
}

/// Compose the fixed-cavity restoring energy with the Cartesian field Taylor
/// series of the conductor Mulliken charges.
pub(crate) fn restoring_field_energy(
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
    response: &TaylorResponse,
) -> Result<FieldJet> {
    let coefficients = response.orders.iter().skip(1).map(|order| {
        let alpha = field_multi_index(&response.directions, &order.alpha)?;
        Ok((alpha, &order.density))
    });
    restoring_field_density_jet(generated, options, coefficients)
}

fn restoring_field_density_jet<'a>(
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
    coefficients: impl IntoIterator<Item = Result<([u8; 3], &'a Matrix)>>,
) -> Result<FieldJet> {
    require_converged(generated.scc_converged, "conductor SCF")?;
    let solvent = options
        .solvation
        .as_ref()
        .ok_or_else(|| failure("no solvent request"))?;
    let cpcmx = solvent
        .cpcmx
        .as_ref()
        .ok_or_else(|| failure("no restoring request"))?;
    let molecule = &generated.scc_potential.molecule;
    let positions: Vec<_> = molecule.atoms().iter().map(|a| a.position).collect();
    let numbers: Vec<_> = molecule.atoms().iter().map(|a| a.atomic_number).collect();
    let surface = crate::solvation::cpcm::conductor_response(
        &solvent.model,
        &positions,
        &numbers,
        solvent.grid_size,
    )?;
    let restoring = RestoringCoupling::new(&surface, Arc::clone(&cpcmx.inputs), cpcmx.temperature)?;
    let reference = generated
        .electronic_state
        .atomic_charges
        .as_ref()
        .ok_or_else(|| failure("no reference charges for the conductor field response"))?;
    let mut charge_coefficients = vec![[0.0; 35]; reference.len()];
    for (row, &q) in charge_coefficients.iter_mut().zip(reference) {
        row[0] = q;
    }
    for coefficient in coefficients {
        let (alpha, density) = coefficient?;
        let column = FieldJet::index_of(&alpha).ok_or_else(|| {
            failure("the restoring field response supports Taylor orders through four")
        })?;
        let dq = atomic_charge_response(
            density,
            &generated.overlap,
            &generated.scc_potential,
            molecule.len(),
        )?;
        for (row, value) in charge_coefficients.iter_mut().zip(dq) {
            row[column] = value;
        }
    }
    let charges: Vec<_> = charge_coefficients
        .into_iter()
        .map(FieldJet::from_taylor)
        .collect();
    restoring.fixed_geometry_energy_jet(&charges)
}

pub(crate) fn field_multi_index(directions: &[PerturbationId], alpha: &[u8]) -> Result<[u8; 3]> {
    let mut cartesian = [0; 3];
    for (direction, &power) in directions.iter().zip(alpha) {
        let PerturbationId::ElectricField { axis } = *direction else {
            return Err(failure(
                "the restoring field response requires Cartesian electric directions",
            ));
        };
        cartesian[axis] = power;
    }
    Ok(cartesian)
}
