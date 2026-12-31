// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
// See docs/floquet-validation.md for the equations, primary sources and independently measured errors.
//! Sambe state overlaps across two independently converged molecular geometries.

use crate::Molecule;
use crate::floquet::{
    FloquetOptions,
    scc::{DensityKernel, SccOptions},
    tracking::{branch_overlap, scc_branch_overlap},
};
use crate::python::{
    build_atoms, capture_solver_warnings, property_setup, set_solve_report, to_py_err,
};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyfunction]
#[pyo3(signature=(numbers, previous_positions, positions, omega, field, polarization=[0.,0.,1.], *,
    cutoff=4, ramp_steps=8, kernel=None, samples=33, max_iterations=80, tolerance=1e-9, mixing=0.35, phase=0., charge=0, uhf=0, params=None, scf_max_cycles=None,
    scf_energy_tol=None, scf_density_tol=None, scf_residual_tol=None, mixer=None,
    etemp=None, solvent=None, solvent_params=None, cpcmx=None, cpcmx_mode=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
pub(in crate::python) fn floquet_branch_overlap<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    previous_positions: PyReadonlyArray2<'py, f64>,
    positions: PyReadonlyArray2<'py, f64>,
    omega: f64,
    field: f64,
    polarization: [f64; 3],
    cutoff: usize,
    ramp_steps: usize,
    kernel: Option<&str>,
    samples: usize,
    max_iterations: usize,
    tolerance: f64,
    mixing: f64,
    phase: f64,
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
    let (calc, left, scf) = property_setup(
        &numbers,
        &previous_positions,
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
        Some("floquet_branch_overlap"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let right =
        Molecule::with_charge_and_multiplicity(build_atoms(&numbers, &positions)?, charge, uhf + 1)
            .map_err(to_py_err)?;
    let opts = FloquetOptions {
        omega,
        field,
        polarization,
        cutoff,
        harmonic_order: 0,
        phase,
        ramp_steps,
    };
    let (solution, warnings) = capture_solver_warnings(|| {
        let a = calc.generate_scf_state(&left, scf.clone())?;
        let b = calc.generate_scf_state(&right, scf.clone())?;
        if let Some(name) = kernel {
            let scc = SccOptions {
                kernel: DensityKernel::from_name(name)?,
                drive: opts,
                samples,
                max_iterations,
                tolerance,
                mixing,
                rt_steps: 0,
            };
            scc_branch_overlap(&calc, &scf, (&left, &a), (&right, &b), &scc)
        } else {
            branch_overlap(&calc, &scf, (&left, &a), (&right, &b), &opts)
        }
    });
    let r = solution.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("indices", r.indices)?;
    out.set_item("photon_shifts", r.photon_shifts)?;
    out.set_item("overlaps", r.overlaps)?;
    out.set_item("minimum_subspace_overlap", r.minimum_subspace_overlap)?;
    out.set_item("quasienergies", r.quasienergies)?;
    set_solve_report(py, Some(&out), Some(true), None, &warnings)?;
    Ok(out)
}
