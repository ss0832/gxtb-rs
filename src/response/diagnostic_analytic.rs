// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use super::{DiagnosticResult, invalid};
use crate::magnetic::periodic::{
    ConverseNmrOptions, converse_nmr_shieldings_with_options, projected_direct_nmr_shieldings,
};
use crate::parameters::ParameterSource;
use crate::response::hyperpolarizability::analytic_hyperpolarizability;
use crate::response::perturbation::PerturbationId;
use crate::response::taylor_response::{
    TaylorResponseOptions, taylor_response, taylor_response_along_pattern,
};
use crate::{Atom, GeneratedScfOptions, GeneratedScfState, GxtbCalculator, Lattice, Molecule, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

fn periodic_nmr_reference(
    calc: &GxtbCalculator,
    molecule: &Molecule,
    mut scf: GeneratedScfOptions,
    kpoints: [usize; 3],
    options: &ConverseNmrOptions,
    property: &str,
) -> Result<GeneratedScfState> {
    let cell = molecule
        .cell()
        .ok_or_else(|| invalid(&format!("{property} requires a bulk cell")))?;
    crate::periodic::reduced::require_bulk(cell, property)?;
    if kpoints.contains(&0)
        || kpoints
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .is_none()
    {
        return Err(invalid(
            "kpoints must be positive and their product must fit usize",
        ));
    }
    if [options.real_cutoff, options.reciprocal_cutoff]
        .into_iter()
        .any(|cutoff| !cutoff.is_finite() || cutoff <= 0.0)
    {
        return Err(invalid(&format!(
            "{property} cutoffs must be finite and positive"
        )));
    }
    options.solver.validate()?;
    let supercell;
    let represented_molecule = if kpoints == [1; 3] {
        molecule
    } else {
        supercell = crate::periodic::supercell(molecule, kpoints)?;
        &supercell
    };
    scf.kpoint_grid = Some(kpoints);
    scf.include_derivative_buffers = false;
    calc.generate_scf_state(represented_molecule, scf)
}

pub(crate) fn periodic_converse_nmr(
    calc: &GxtbCalculator,
    molecule: &Molecule,
    scf: GeneratedScfOptions,
    kpoints: [usize; 3],
    options: &ConverseNmrOptions,
) -> Result<DiagnosticResult> {
    let state = periodic_nmr_reference(
        calc,
        molecule,
        scf,
        kpoints,
        options,
        "converse NMR shielding",
    )?;
    let result = converse_nmr_shieldings_with_options(&state, options)?;
    Ok(DiagnosticResult::ConverseNmr {
        sigma_ppm: result.sigma_ppm,
        cell_volume_bohr_cubed: result.cell_volume,
        kpoints,
        converged: result.converged,
        relative_residual: result.residual,
        operator_applications: result.iterations,
        provenance: format!("{:?}", result.provenance),
        warnings: result.warnings,
    })
}

pub(crate) fn periodic_projected_direct_nmr(
    calc: &GxtbCalculator,
    molecule: &Molecule,
    scf: GeneratedScfOptions,
    kpoints: [usize; 3],
    options: &ConverseNmrOptions,
) -> Result<DiagnosticResult> {
    let state = periodic_nmr_reference(
        calc,
        molecule,
        scf,
        kpoints,
        options,
        "projected direct NMR shielding",
    )?;
    let result = projected_direct_nmr_shieldings(&state, options)?;
    Ok(DiagnosticResult::ProjectedDirectNmr {
        model: "scf-grid-projected-valence-adjoint",
        sigma_ppm: result.sigma_ppm,
        cell_volume_bohr_cubed: result.cell_volume,
        kpoints,
        converged: result.converged,
        relative_residual: result.residual,
        operator_applications: result.iterations,
        provenance: format!("{:?}", result.provenance),
        warnings: result.warnings,
    })
}

pub(crate) fn orbital_nmr_options(
    real_cutoff_bohr: Option<f64>,
    reciprocal_cutoff_inverse_bohr: Option<f64>,
) -> ConverseNmrOptions {
    let mut options = ConverseNmrOptions::default();
    options.real_cutoff = real_cutoff_bohr.unwrap_or(options.real_cutoff);
    options.reciprocal_cutoff = reciprocal_cutoff_inverse_bohr.unwrap_or(options.reciprocal_cutoff);
    options
}

fn one() -> u8 {
    1
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiagnosticGeometry {
    pub atomic_numbers: Vec<u8>,
    pub positions_bohr: Vec<[f64; 3]>,
    pub cell_bohr: Option<[[f64; 3]; 3]>,
    pub periodic_axes: Option<[bool; 3]>,
    #[serde(default)]
    pub charge: i32,
    #[serde(default = "one")]
    pub multiplicity: u8,
    pub parameters: Option<PathBuf>,
    pub electric_field_atomic_units: Option<[f64; 3]>,
    pub electronic_kt_hartree: Option<f64>,
    pub scf_max_cycles: Option<usize>,
    pub scf_energy_tolerance: Option<f64>,
    pub scf_density_tolerance: Option<f64>,
    pub scf_residual_tolerance: Option<f64>,
}

impl DiagnosticGeometry {
    pub(super) fn setup(self) -> Result<(GxtbCalculator, Molecule, GeneratedScfOptions)> {
        if self.atomic_numbers.len() != self.positions_bohr.len()
            || self.atomic_numbers.iter().any(|n| !(1..=103).contains(n))
            || self.positions_bohr.iter().flatten().any(|x| !x.is_finite())
            || self.multiplicity == 0
        {
            return Err(invalid("invalid atomic numbers, positions or multiplicity"));
        }
        let atoms = self
            .atomic_numbers
            .into_iter()
            .zip(self.positions_bohr)
            .map(|(atomic_number, position)| Atom {
                atomic_number,
                position,
            })
            .collect();
        let mut molecule =
            Molecule::with_charge_and_multiplicity(atoms, self.charge, self.multiplicity)?;
        if let Some(cell) = self.cell_bohr {
            let periodicity =
                crate::molecule::Periodicity::new(self.periodic_axes.unwrap_or([true; 3]))?;
            molecule = molecule.with_cell(Lattice::with_periodicity(cell, periodicity)?);
        } else if self.periodic_axes.is_some() {
            return Err(invalid("periodic axes require a cell"));
        }
        if self
            .electric_field_atomic_units
            .iter()
            .flatten()
            .any(|v| !v.is_finite())
            || self
                .electronic_kt_hartree
                .is_some_and(|v| !v.is_finite() || v < 0.0)
            || self.scf_max_cycles == Some(0)
            || [
                self.scf_energy_tolerance,
                self.scf_density_tolerance,
                self.scf_residual_tolerance,
            ]
            .into_iter()
            .flatten()
            .any(|value| !value.is_finite() || value <= 0.0)
        {
            return Err(invalid(
                "invalid electric field, electronic temperature or SCF criterion",
            ));
        }
        let mut options = GeneratedScfOptions {
            electric_field: self.electric_field_atomic_units,
            ..GeneratedScfOptions::default()
        };
        options.scf.electronic_kt = self.electronic_kt_hartree;
        if let Some(value) = self.scf_max_cycles {
            options.scf.max_cycles = value;
        }
        if let Some(value) = self.scf_energy_tolerance {
            options.scf.energy_tolerance = value;
        }
        if let Some(value) = self.scf_density_tolerance {
            options.scf.density_tolerance = value;
        }
        if let Some(value) = self.scf_residual_tolerance {
            options.scf.residual_tolerance = value;
        }
        let store = ParameterSource::resolve(self.parameters.as_deref())?.load()?;
        Ok((GxtbCalculator::new(store), molecule, options))
    }
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case", deny_unknown_fields)]
pub enum TaylorDirection {
    Field { axes: Vec<usize> },
    NuclearPattern { pattern: Vec<[f64; 3]> },
}

#[derive(Serialize)]
pub struct TaylorCoefficient {
    alpha: Vec<u8>,
    energy_coefficient: f64,
    energy_derivative: f64,
    stationarity_defect_hartree: f64,
    normalization_energy_hartree: f64,
}

pub(super) fn taylor(
    calc: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    direction: TaylorDirection,
    order: usize,
) -> Result<DiagnosticResult> {
    let options = TaylorResponseOptions::default();
    let (result, direction_units) = match direction {
        TaylorDirection::Field { axes } => {
            let directions = axes
                .into_iter()
                .map(|axis| PerturbationId::ElectricField { axis })
                .collect::<Vec<_>>();
            (
                taylor_response(calc, molecule, scf, &directions, order, &options)?,
                "atomic-electric-field",
            )
        }
        TaylorDirection::NuclearPattern { pattern } => (
            taylor_response_along_pattern(calc, molecule, scf, &pattern, order, &options)?,
            "bohr",
        ),
    };
    let coefficients = result
        .orders
        .iter()
        .skip(1)
        .map(|coefficient| {
            Ok(TaylorCoefficient {
                alpha: coefficient.alpha.clone(),
                energy_coefficient: coefficient.energy,
                energy_derivative: result
                    .energy_derivative(&coefficient.alpha, &options.assembly)?,
                stationarity_defect_hartree: coefficient.stationarity_defect,
                normalization_energy_hartree: coefficient.normalization_energy,
            })
        })
        .collect::<Result<_>>()?;
    Ok(DiagnosticResult::Taylor {
        coefficients,
        direction_units,
        solve_count: result.solve_count,
        converged: result.converged,
        warnings: result.warnings,
    })
}

pub(super) fn third_field(
    calc: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<DiagnosticResult> {
    if options.reference_class_for(molecule) != crate::integrals::ReferenceClass::Restricted {
        return Err(invalid(
            "the symmetric 2n+1 field derivative requires a restricted reference",
        ));
    }
    let result = analytic_hyperpolarizability(calc, molecule, options)?;
    result
        .provenance
        .require_analytic("2n+1 field derivative")?;
    Ok(DiagnosticResult::ThirdFieldDerivative {
        derivative_atomic_units: result
            .tensor
            .map(|plane| plane.map(|row| row.map(|value| -value))),
        provenance: "analytic-2n+1",
        solve_count: result.solve_count,
        max_response_residual: result.max_cg_residual,
        converged: result.converged,
        warnings: result.warnings,
    })
}

pub(super) fn streamed_gradient(
    calc: &GxtbCalculator,
    molecule: &Molecule,
    options: GeneratedScfOptions,
) -> Result<DiagnosticResult> {
    let (result, state, stream) = crate::calculator::streamed_gradient(calc, molecule, options)?;
    Ok(DiagnosticResult::StreamedGradient {
        energy_hartree: result.energy.total(),
        free_energy_hartree: result.energy.free_energy(),
        gradient_hartree_per_bohr: result.gradient,
        provenance: "analytic-streamed",
        converged: state.scc_converged,
        scf_cycles: state.scc_cycles,
        adjoint_legs: stream.legs,
        derivative_families: stream.families,
    })
}
