// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
// See docs/floquet-validation.md for the equations, primary sources and independently measured errors.
//! Analytic nuclear derivatives of a frozen molecular Floquet branch.

use super::{capture_solver_warnings, property_setup, set_solve_report, to_py_err};
use crate::floquet::{FloquetOptions, geometry::along_pattern};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyfunction]
#[pyo3(signature=(numbers,positions,pattern,omega,field,polarization=[0.,0.,1.],*,cutoff=4,ramp_steps=6,
    charge=0,uhf=0,params=None,scf_max_cycles=None,scf_energy_tol=None,scf_density_tol=None,scf_residual_tol=None,
    mixer=None,etemp=None,solvent=None,solvent_params=None, cpcmx=None, cpcmx_mode=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
pub(in crate::python) fn floquet_geometry<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    pattern: Vec<[f64; 3]>,
    omega: f64,
    field: f64,
    polarization: [f64; 3],
    cutoff: usize,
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
    let (calc, mol, mut scf) = property_setup(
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
        Some("floquet_geometry"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    scf.include_derivative_buffers = true;
    let opts = FloquetOptions {
        omega,
        field,
        polarization,
        cutoff,
        harmonic_order: 0,
        phase: 0.,
        ramp_steps,
    };
    let (result, warnings) = capture_solver_warnings(|| {
        let mut state = calc.generate_scf_state(&mol, scf.clone())?;
        along_pattern(&calc, &mol, &scf, &mut state, &pattern, &opts)
    });
    let r = result.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item(
        "model",
        "frozen-fock molecular Floquet geometry derivatives",
    )?;
    out.set_item("quasienergies", r.quasienergies)?;
    out.set_item("quasienergy_gradient", r.quasienergy_gradient)?;
    out.set_item("quasienergy_curvature", r.quasienergy_curvature)?;
    out.set_item("alpha_gradient", r.alpha_gradient)?;
    out.set_item("beta_shg_gradient", r.beta_shg_gradient)?;
    out.set_item("gamma_thg_gradient", r.gamma_thg_gradient)?;
    out.set_item("reference_energy_gradient", r.reference_energy_gradient)?;
    out.set_item("reference_energy_curvature", r.reference_energy_curvature)?;
    out.set_item("frozen_surface_energy", r.frozen_surface_energy)?;
    out.set_item("frozen_surface_gradient", r.frozen_surface_gradient)?;
    out.set_item("frozen_surface_curvature", r.frozen_surface_curvature)?;
    set_solve_report(py, Some(&out), Some(true), None, &warnings)?;
    Ok(out)
}

/// First and second nuclear derivatives on a chosen isolated branch or occupied trace.
#[pyfunction]
#[pyo3(signature=(numbers,positions,pattern,omega,field,polarization=[0.,0.,1.],*,orbital=None,cutoff=4,ramp_steps=6,
    charge=0,uhf=0,params=None,scf_max_cycles=None,scf_energy_tol=None,scf_density_tol=None,scf_residual_tol=None,
    mixer=None,etemp=None,solvent=None,solvent_params=None, cpcmx=None, cpcmx_mode=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
pub(in crate::python) fn floquet_surface_direction<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    pattern: Vec<[f64; 3]>,
    omega: f64,
    field: f64,
    polarization: [f64; 3],
    orbital: Option<usize>,
    cutoff: usize,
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
    let (calc, mol, mut scf) = property_setup(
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
        Some("floquet_surface_direction"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    scf.include_derivative_buffers = true;
    let opts = FloquetOptions {
        omega,
        field,
        polarization,
        cutoff,
        harmonic_order: 0,
        phase: 0.,
        ramp_steps,
    };
    let (result, warnings) = capture_solver_warnings(|| {
        let mut state = calc.generate_scf_state(&mol, scf.clone())?;
        crate::floquet::geometry::surface_along_pattern(
            &calc, &mol, &scf, &mut state, &pattern, &opts, orbital,
        )
    });
    let result = result.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("quasienergies", result.energies)?;
    out.set_item("energy", result.energy)?;
    out.set_item("gradient", result.gradient)?;
    out.set_item("curvature", result.curvature)?;
    set_solve_report(py, Some(&out), Some(true), None, &warnings)?;
    Ok(out)
}
