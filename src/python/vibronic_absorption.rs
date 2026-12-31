// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Molecular electric-dipole absorption, including thermal and Herzberg–Teller terms.

use super::{
    build_atoms, capture_solver_warnings, merge_warnings, property_setup, set_solve_report,
    to_py_err,
};
use crate::vibronic::{VibronicAbsorptionOptions, molecular_vibronic_absorption};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList},
};

#[pyfunction]
#[pyo3(signature=(numbers,positions,positions_excited,origin_cm,*,state=1,excited_state=None,n_states=1,td_method="tda",td_triplet=false,temperature_kelvin=0.0,herzberg_teller=false,initial_quanta_per_mode=4,initial_total_quanta=6,final_quanta_per_mode=4,final_total_quanta=6,minimum_frequency_cm=None,grid_cm=None,broadening_cm=100.0,charge=0,uhf=0,params=None,scf_max_cycles=None,scf_energy_tol=None,scf_density_tol=None,scf_residual_tol=None,mixer=None,etemp=None,solvent=None,solvent_params=None, cpcmx=None, cpcmx_mode=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
pub(super) fn vibronic_absorption<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    positions_excited: PyReadonlyArray2<'py, f64>,
    origin_cm: f64,
    state: usize,
    excited_state: Option<usize>,
    n_states: usize,
    td_method: &str,
    td_triplet: bool,
    temperature_kelvin: f64,
    herzberg_teller: bool,
    initial_quanta_per_mode: usize,
    initial_total_quanta: usize,
    final_quanta_per_mode: usize,
    final_total_quanta: usize,
    minimum_frequency_cm: Option<f64>,
    grid_cm: Option<Vec<f64>>,
    broadening_cm: f64,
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
    let final_state = excited_state.unwrap_or(state);
    if state == 0 || final_state == 0 || state.max(final_state) > n_states {
        return Err(PyValueError::new_err(
            "vibronic absorption requires both one-based root indices within n_states",
        ));
    }
    let method = match td_method {
        "tda" => crate::TdMethod::Tda,
        "rpa" => crate::TdMethod::Rpa,
        _ => return Err(PyValueError::new_err("td_method must be tda or rpa")),
    };
    let (calc, ground, mut scf) = property_setup(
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
        etemp,
        solvent,
        solvent_params,
        cpcmx,
        cpcmx_mode,
        Some("vibronic_absorption"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let excited = crate::Molecule::with_charge_and_multiplicity(
        build_atoms(&numbers, &positions_excited)?,
        charge,
        ground.spin_multiplicity(),
    )
    .map_err(to_py_err)?;
    scf.include_derivative_buffers = true;
    let td = crate::TdOptions {
        n_states,
        method,
        spin: if td_triplet {
            crate::TdSpin::Triplet
        } else {
            crate::TdSpin::Singlet
        },
        ..Default::default()
    };
    let options = VibronicAbsorptionOptions {
        origin_cm,
        temperature_kelvin,
        initial_quanta_per_mode,
        initial_total_quanta,
        final_quanta_per_mode,
        final_total_quanta,
    };
    let (report, sink) = capture_solver_warnings(|| {
        molecular_vibronic_absorption(
            &calc,
            &ground,
            &excited,
            &scf,
            &td,
            state - 1,
            final_state - 1,
            minimum_frequency_cm
                .unwrap_or(crate::anharmonic::AnharmonicOptions::default().minimum_frequency_cm),
            herzberg_teller,
            &options,
        )
    });
    let report = report.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("origin_cm", origin_cm)?;
    out.set_item("temperature_kelvin", temperature_kelvin)?;
    out.set_item(
        "ground_frequencies_cm",
        report.transform.ground_frequencies_cm,
    )?;
    out.set_item(
        "excited_frequencies_cm",
        report.transform.excited_frequencies_cm,
    )?;
    out.set_item(
        "orthogonality_residual",
        report.transform.orthogonality_residual,
    )?;
    out.set_item("alignment_rmsd", report.transform.alignment_rmsd)?;
    out.set_item("initial_quanta_per_mode", initial_quanta_per_mode)?;
    out.set_item("initial_total_quanta", initial_total_quanta)?;
    out.set_item("final_quanta_per_mode", final_quanta_per_mode)?;
    out.set_item("final_total_quanta", final_total_quanta)?;
    out.set_item("zero_point_difference_cm", report.zero_point_difference_cm)?;
    out.set_item("electronic_transition_dipole_au", report.dipole.dipole_au)?;
    out.set_item(
        "dipole_derivatives_au_per_q",
        report.dipole.derivatives_au_per_q,
    )?;
    out.set_item(
        "dipole_surface",
        if herzberg_teller {
            "analytic-linear-herzberg-teller"
        } else {
            "condon"
        },
    )?;
    out.set_item("retained_population", report.spectrum.retained_population)?;
    out.set_item(
        "captured_overlap_probability",
        report.spectrum.captured_overlap_probability,
    )?;
    if let Some(grid) = grid_cm {
        let sigma = report
            .spectrum
            .cross_section_cm2(&grid, broadening_cm)
            .map_err(to_py_err)?;
        out.set_item("grid_cm", grid)?;
        out.set_item("cross_section_cm2", sigma)?;
        out.set_item("broadening_cm", broadening_cm)?;
    }
    let lines = PyList::empty(py);
    for line in report.spectrum.lines {
        let row = PyDict::new(py);
        row.set_item(
            "initial_quanta",
            line.initial_quanta
                .into_iter()
                .map(usize::from)
                .collect::<Vec<_>>(),
        )?;
        row.set_item(
            "final_quanta",
            line.final_quanta
                .into_iter()
                .map(usize::from)
                .collect::<Vec<_>>(),
        )?;
        row.set_item("wavenumber_cm", line.wavenumber_cm)?;
        row.set_item("thermal_population", line.thermal_population)?;
        row.set_item("overlap", line.overlap)?;
        row.set_item("transition_dipole_au", line.transition_dipole_au)?;
        row.set_item("oscillator_strength", line.oscillator_strength)?;
        row.set_item(
            "integrated_cross_section_cm",
            line.integrated_cross_section_cm,
        )?;
        lines.append(row)?;
    }
    out.set_item("lines", lines)?;
    set_solve_report(
        py,
        Some(&out),
        Some(report.converged),
        Some(report.max_residual),
        &merge_warnings(&report.warnings, sink),
    )?;
    Ok(out)
}
