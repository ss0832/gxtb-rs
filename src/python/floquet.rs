// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
// See docs/floquet-validation.md for the equations, primary sources and independently measured errors.
//! Molecular independent-particle Floquet response.

use super::{capture_solver_warnings, property_setup, set_solve_report, to_py_err};
#[path = "floquet_geometry.rs"]
mod geometry;
#[path = "floquet_dynamics.rs"]
mod time;
pub(super) use geometry::{floquet_geometry, floquet_surface_direction};
#[path = "floquet_scc.rs"]
mod scc;
#[path = "floquet_tracking.rs"]
mod tracking;
use crate::floquet::{
    FloquetOptions, FloquetSpectrum, FrozenFloquetModel, UnrestrictedFloquetModel,
    UnrestrictedFloquetSpectrum,
};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
pub(super) use scc::floquet_scc;
pub(super) use time::floquet_dynamics;
pub(super) use tracking::floquet_branch_overlap;

/// Dressed-state mixing and dipole harmonics of a frozen, zero-temperature
/// molecular determinant: a restricted singlet, or (since the open-shell
/// frozen Floquet model) an unrestricted reference with one Sambe problem per
/// spin channel.
#[pyfunction]
#[pyo3(signature=(numbers, positions, omega, field, polarization=[0.,0.,1.], *,
    cutoff=4, harmonic_order=3, phase=0., ramp_steps=6, charge=0, uhf=0, params=None,
    scf_max_cycles=None, scf_energy_tol=None, scf_density_tol=None, scf_residual_tol=None,
    mixer=None, etemp=None, solvent=None, solvent_params=None, cpcmx=None, cpcmx_mode=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
pub(super) fn floquet_spectrum<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    omega: f64,
    field: f64,
    polarization: [f64; 3],
    cutoff: usize,
    harmonic_order: usize,
    phase: f64,
    ramp_steps: usize,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    solvent: Option<String>,
    solvent_params: Option<String>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calc, mol, scf) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        None,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer,
        Some(etemp.unwrap_or(0.)),
        solvent,
        solvent_params,
        cpcmx,
        cpcmx_mode,
        Some("floquet_spectrum"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let opts = FloquetOptions {
        omega,
        field,
        polarization,
        cutoff,
        harmonic_order,
        phase,
        ramp_steps,
    };
    let (result, warnings) = capture_solver_warnings(|| {
        let state = calc.generate_scf_state(&mol, scf.clone())?;
        if state.unrestricted_scf.is_some() {
            UnrestrictedFloquetModel::from_state(&calc, &mol, &scf, &state)?
                .solve(&opts)
                .map(|s| Spectrum::Unrestricted(Box::new(s)))
        } else {
            FrozenFloquetModel::from_state(&calc, &mol, &scf, &state)?
                .solve(&opts)
                .map(|s| Spectrum::Restricted(Box::new(s)))
        }
    });
    spectrum_dict(py, result.map_err(to_py_err)?, warnings)
}

/// A restricted spectrum, or the two spin channels of an unrestricted one.
enum Spectrum {
    Restricted(Box<FloquetSpectrum>),
    Unrestricted(Box<UnrestrictedFloquetSpectrum>),
}

fn spectrum_dict(
    py: Python<'_>,
    result: Spectrum,
    mut warnings: Vec<String>,
) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new(py);
    let result = match result {
        Spectrum::Restricted(result) => *result,
        Spectrum::Unrestricted(result) => {
            let channels: Vec<&FloquetSpectrum> =
                [&result.alpha, &result.beta].into_iter().flatten().collect();
            let worst = |f: fn(&FloquetSpectrum) -> f64| {
                channels.iter().map(|c| f(c)).fold(0.0_f64, f64::max)
            };
            let residual = worst(|c| c.residual);
            let converged = result.converged();
            if !converged {
                warnings.push(format!(
                    "Floquet photon cutoff requires refinement: AO residual {:.3e} Eh, charge error {:.3e}, boundary weight {:.3e}",
                    residual,
                    worst(|c| c.max_charge_error),
                    worst(|c| c.boundary_weight)
                ));
            }
            out.set_item("model", "frozen-fock unrestricted molecular Floquet")?;
            out.set_item("spin", "unrestricted")?;
            out.set_item("virtual_population", result.virtual_population)?;
            out.set_item("harmonics_real", &result.harmonics_real)?;
            out.set_item("harmonics_imag", &result.harmonics_imag)?;
            out.set_item("rectified_dipole", result.rectified_dipole)?;
            out.set_item("residual", residual)?;
            out.set_item("boundary_weight", worst(|c| c.boundary_weight))?;
            out.set_item("max_charge_error", worst(|c| c.max_charge_error))?;
            out.set_item(
                "min_continuation_overlap",
                channels
                    .iter()
                    .map(|c| c.min_continuation_overlap)
                    .fold(f64::INFINITY, f64::min),
            )?;
            out.set_item("electron_count", result.electron_count)?;
            out.set_item("alpha", result.alpha.as_ref().map(|c| channel_dict(py, c)).transpose()?)?;
            out.set_item("beta", result.beta.as_ref().map(|c| channel_dict(py, c)).transpose()?)?;
            set_solve_report(py, Some(&out), Some(converged), Some(residual), &warnings)?;
            return Ok(out);
        }
    };
    let converged = result.converged();
    if !converged {
        warnings.push(format!(
            "Floquet photon cutoff requires refinement: AO residual {:.3e} Eh, charge error {:.3e}, boundary weight {:.3e}",
            result.residual, result.max_charge_error, result.boundary_weight
        ));
    }
    out.set_item("model", "frozen-fock molecular Floquet")?;
    out.set_item("spin", "restricted")?;
    out.set_item("quasienergies", result.quasienergies)?;
    out.set_item("quasienergy_shifts", result.quasienergy_shifts)?;
    out.set_item("all_quasienergies", result.all_quasienergies)?;
    out.set_item("field_free_energies", result.field_free_energies)?;
    out.set_item("photon_indices", result.photon_indices)?;
    out.set_item("sideband_weights", result.sideband_weights)?;
    out.set_item("orbital_weights", result.orbital_weights)?;
    out.set_item("virtual_population", result.virtual_population)?;
    out.set_item("harmonics_real", result.harmonics_real)?;
    out.set_item("harmonics_imag", result.harmonics_imag)?;
    out.set_item("rectified_dipole", result.rectified_dipole)?;
    out.set_item("residual", result.residual)?;
    out.set_item("boundary_weight", result.boundary_weight)?;
    out.set_item("max_charge_error", result.max_charge_error)?;
    out.set_item("min_continuation_overlap", result.min_continuation_overlap)?;
    out.set_item("electron_count", result.electron_count)?;
    set_solve_report(
        py,
        Some(&out),
        Some(converged),
        Some(result.residual),
        &warnings,
    )?;
    Ok(out)
}

/// One spin channel of an unrestricted spectrum, with the restricted keys.
fn channel_dict<'py>(py: Python<'py>, c: &FloquetSpectrum) -> PyResult<Bound<'py, PyDict>> {
    let channel = PyDict::new(py);
    channel.set_item("quasienergies", &c.quasienergies)?;
    channel.set_item("quasienergy_shifts", &c.quasienergy_shifts)?;
    channel.set_item("all_quasienergies", &c.all_quasienergies)?;
    channel.set_item("field_free_energies", &c.field_free_energies)?;
    channel.set_item("photon_indices", &c.photon_indices)?;
    channel.set_item("sideband_weights", &c.sideband_weights)?;
    channel.set_item("orbital_weights", &c.orbital_weights)?;
    channel.set_item("virtual_population", c.virtual_population)?;
    channel.set_item("harmonics_real", &c.harmonics_real)?;
    channel.set_item("harmonics_imag", &c.harmonics_imag)?;
    channel.set_item("rectified_dipole", c.rectified_dipole)?;
    channel.set_item("residual", c.residual)?;
    channel.set_item("boundary_weight", c.boundary_weight)?;
    channel.set_item("max_charge_error", c.max_charge_error)?;
    channel.set_item("min_continuation_overlap", c.min_continuation_overlap)?;
    channel.set_item("electron_count", c.electron_count)?;
    channel.set_item("converged", c.converged())?;
    Ok(channel)
}

/// Stationary molecular quasienergies and harmonics under commensurate tones and a DC bias.
#[pyfunction]
#[pyo3(signature=(numbers,positions,fundamental,frequencies,fields,polarizations,*,phases=None,
    dc_field=[0.,0.,0.],cutoff=5,harmonic_order=3,ramp_steps=6,charge=0,uhf=0,params=None,
    scf_max_cycles=None,scf_energy_tol=None,scf_density_tol=None,scf_residual_tol=None,mixer=None,
    etemp=None,solvent=None,solvent_params=None, cpcmx=None, cpcmx_mode=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
pub(super) fn floquet_multitone<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    fundamental: f64,
    frequencies: Vec<f64>,
    fields: Vec<f64>,
    polarizations: Vec<[f64; 3]>,
    phases: Option<Vec<f64>>,
    dc_field: [f64; 3],
    cutoff: usize,
    harmonic_order: usize,
    ramp_steps: usize,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    solvent: Option<String>,
    solvent_params: Option<String>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::floquet::dynamics::{Envelope, FieldTone};
    use crate::floquet::multitone::PeriodicDriveOptions;
    let count = frequencies.len();
    let phases = phases.unwrap_or_else(|| vec![0.; count]);
    if fields.len() != count || polarizations.len() != count || phases.len() != count {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "each frequency requires one field, polarization and phase",
        ));
    }
    let tones = (0..count)
        .map(|i| FieldTone {
            omega: frequencies[i],
            amplitude: fields[i],
            polarization: polarizations[i],
            phase: phases[i],
            envelope: Envelope::Continuous,
        })
        .collect();
    let opts = PeriodicDriveOptions {
        fundamental,
        tones,
        dc_field,
        cutoff,
        harmonic_order,
        ramp_steps,
    };
    let (calc, mol, scf) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        None,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer,
        Some(etemp.unwrap_or(0.)),
        solvent,
        solvent_params,
        cpcmx,
        cpcmx_mode,
        Some("floquet_multitone"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let (result, warnings) = capture_solver_warnings(|| {
        let state = calc.generate_scf_state(&mol, scf.clone())?;
        if state.unrestricted_scf.is_some() {
            UnrestrictedFloquetModel::from_state(&calc, &mol, &scf, &state)?
                .solve_periodic(&opts)
                .map(|s| Spectrum::Unrestricted(Box::new(s)))
        } else {
            FrozenFloquetModel::from_state(&calc, &mol, &scf, &state)?
                .solve_periodic(&opts)
                .map(|s| Spectrum::Restricted(Box::new(s)))
        }
    });
    spectrum_dict(py, result.map_err(to_py_err)?, warnings)
}
