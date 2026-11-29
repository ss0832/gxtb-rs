// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Adjoint orbital shielding in the projected periodic valence model, in ppm.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, *, kpoints = None, real_cutoff_bohr = None,
    reciprocal_cutoff_inverse_bohr = None, charge = 0, uhf = 0, params = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, response_max_iterations = None,
    response_tolerance = None, response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn projected_direct_nmr_shieldings<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    kpoints: Option<[usize; 3]>,
    real_cutoff_bohr: Option<f64>,
    reciprocal_cutoff_inverse_bohr: Option<f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    response_accept_residual: Option<f64>,
    response_divergence_factor: Option<f64>,
    response_min_denominator: Option<f64>,
    response_preconditioner_floor: Option<f64>,
) -> PyResult<Py<PyAny>> {
    if uhf == u8::MAX {
        return Err(PyValueError::new_err("spin multiplicity does not fit u8"));
    }
    let (calculator, molecule, scf) = super::periodic_setup(
        &numbers,
        &positions,
        &cell,
        charge,
        uhf,
        params,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer,
        etemp,
    )?;
    let mut options = crate::response::diagnostic::orbital_nmr_options(
        real_cutoff_bohr,
        reciprocal_cutoff_inverse_bohr,
    );
    options.solver = super::response_solver_config(super::ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: response_accept_residual,
        divergence_factor: response_divergence_factor,
        min_denominator: response_min_denominator,
        preconditioner_floor: response_preconditioner_floor,
    })?;
    super::diagnostics_surface::finish_diagnostic(py, || {
        crate::response::diagnostic::periodic_projected_direct_nmr(
            &calculator,
            &molecule,
            scf,
            kpoints.unwrap_or([1; 3]),
            &options,
        )
    })
}
