// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
// See docs/floquet-validation.md for the equations, primary sources and independently measured errors.
//! Molecular coherent time evolution under continuous or pulsed fields.

use super::{capture_solver_warnings, property_setup, set_solve_report, to_py_err};
use crate::floquet::FrozenFloquetModel;
use crate::floquet::dynamics::{DynamicsOptions, Envelope, FieldTone};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Propagate the specified field-free determinant and sample its time-dependent MO populations.
#[pyfunction]
#[pyo3(signature=(numbers, positions, frequencies, fields, polarizations, *, duration, steps,
    phases=None, dc_field=[0.,0.,0.], envelopes=None, initial_orbitals=None, analysis_frequencies=None,
    relaxation_time=None, dephasing_time=None, charge=0, uhf=0, params=None, scf_max_cycles=None, scf_energy_tol=None,
    scf_density_tol=None, scf_residual_tol=None,mixer=None,etemp=None,solvent=None,solvent_params=None, cpcmx=None, cpcmx_mode=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
pub(in crate::python) fn floquet_dynamics<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    frequencies: Vec<f64>,
    fields: Vec<f64>,
    polarizations: Vec<[f64; 3]>,
    duration: f64,
    steps: usize,
    phases: Option<Vec<f64>>,
    dc_field: [f64; 3],
    envelopes: Option<Vec<String>>,
    initial_orbitals: Option<Vec<usize>>,
    analysis_frequencies: Option<Vec<f64>>,
    relaxation_time: Option<f64>,
    dephasing_time: Option<f64>,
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
    let count = frequencies.len();
    let phases = phases.unwrap_or_else(|| vec![0.; count]);
    let envelopes = envelopes.unwrap_or_else(|| vec!["continuous".to_string(); count]);
    if [
        fields.len(),
        polarizations.len(),
        phases.len(),
        envelopes.len(),
    ]
    .iter()
    .any(|&n| n != count)
    {
        return Err(PyValueError::new_err(
            "each frequency requires a field, polarization, phase and envelope",
        ));
    }
    let mut tones = Vec::with_capacity(count);
    for i in 0..count {
        let envelope = match envelopes[i].as_str() {
            "continuous" => Envelope::Continuous,
            "sin2" => Envelope::SinSquared,
            _ => {
                return Err(PyValueError::new_err(
                    "unknown envelope: select continuous or sin2",
                ));
            }
        };
        tones.push(FieldTone {
            omega: frequencies[i],
            amplitude: fields[i],
            polarization: polarizations[i],
            phase: phases[i],
            envelope,
        });
    }
    let analysis_frequencies = analysis_frequencies.unwrap_or(frequencies);
    let opts = DynamicsOptions {
        tones,
        dc_field,
        duration,
        steps,
        initial_orbitals,
        analysis_frequencies,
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
        Some("floquet_dynamics"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let (result, warnings) = capture_solver_warnings(|| {
        let state = calc.generate_scf_state(&mol, scf.clone())?;
        FrozenFloquetModel::from_state(&calc, &mol, &scf, &state)?.propagate_with_bath(
            &opts,
            relaxation_time,
            dephasing_time,
        )
    });
    let r = result.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item(
        "model",
        if relaxation_time.is_some() || dephasing_time.is_some() {
            "frozen-fock molecular reset/dephasing dynamics"
        } else {
            "frozen-fock coherent molecular dynamics"
        },
    )?;
    out.set_item("times", r.times)?;
    out.set_item("orbital_populations", r.orbital_populations)?;
    out.set_item("virtual_population", r.virtual_population)?;
    out.set_item("dipoles", r.dipoles)?;
    out.set_item("analysis_frequencies", r.analysis_frequencies)?;
    out.set_item("harmonics_real", r.harmonics_real)?;
    out.set_item("harmonics_imag", r.harmonics_imag)?;
    out.set_item("max_charge_error", r.max_charge_error)?;
    // The chosen time step has no one-grid accuracy estimator; SCF convergence is checked separately.
    set_solve_report(py, Some(&out), None, None, &warnings)?;
    Ok(out)
}
