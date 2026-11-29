// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Orbital g-xTB SCC at Γ with paired orbitals or fixed collinear spin counts.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, flux_numerator, flux_denominator, plane, *,
    include_acp = false, charge = 0, uhf = 0, params = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn periodic_magnetic_gamma_scf<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    flux_numerator: i64,
    flux_denominator: usize,
    plane: [usize; 2],
    include_acp: bool,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
) -> PyResult<Py<PyAny>> {
    if uhf == u8::MAX {
        return Err(PyValueError::new_err("spin multiplicity does not fit u8"));
    }
    let (calculator, molecule, mut scf) = super::periodic_setup(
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
    scf.include_acp = include_acp;
    super::diagnostics_surface::finish_diagnostic(py, || {
        crate::response::diagnostic::magnetic_gamma_scf(
            &calculator,
            &molecule,
            scf,
            flux_numerator,
            flux_denominator,
            plane,
        )
    })
}
