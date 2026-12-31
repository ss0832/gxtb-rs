// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Native bindings for augmented-space orbital calculations.

use super::{
    capture_solver_warnings, matrix_to_array, molecular_setup, set_solve_report, to_py_err,
};
use crate::response::TdMethod;
use crate::virtual_orbitals::IonicVirtualOptions;
use crate::virtual_orbitals::derivatives::IonicRoot;
use crate::virtual_orbitals::extended::ExtendedTdOptions;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

fn limit_bytes(mebibytes: Option<u64>) -> PyResult<Option<u64>> {
    mebibytes
        .map(|n| {
            n.checked_mul(1 << 20).ok_or_else(|| {
                PyValueError::new_err("memory_limit_mib exceeds the 64-bit byte range")
            })
        })
        .transpose()
}

fn setup(
    numbers: &PyReadonlyArray1<'_, i64>,
    positions: &PyReadonlyArray2<'_, f64>,
    charge: i32,
    uhf: u8,
    shells: usize,
    largest_exponent: f64,
    ratio: f64,
    max_l: usize,
    ion_multiplicity: Option<u8>,
    metric_cutoff: f64,
    memory_limit_mib: Option<u64>,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<(
    crate::GxtbCalculator,
    crate::Molecule,
    crate::GeneratedScfOptions,
    IonicVirtualOptions,
)> {
    if uhf == u8::MAX {
        return Err(PyValueError::new_err(
            "uhf+1 must fit the spin multiplicity",
        ));
    }
    let (calc, mol, scf) = molecular_setup(
        numbers,
        positions,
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
        None,
        None,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let opts = IonicVirtualOptions {
        shells,
        largest_exponent,
        ratio,
        max_l,
        ion_multiplicity,
        metric_cutoff,
        memory_limit_bytes: limit_bytes(memory_limit_mib)?,
    };
    Ok((calc, mol, scf, opts))
}

#[pyfunction]
#[pyo3(signature=(numbers, positions, *, root=0, parent_orthogonal=true, coordinates=None, charge=0, uhf=0, shells=4, largest_exponent=0.25, ratio=3.0, max_l=1, ion_multiplicity=None, metric_cutoff=1e-9, memory_limit_mib=None, params=None, scf_max_cycles=None, scf_energy_tol=None, scf_density_tol=None, scf_residual_tol=None, mixer=None, etemp=None, response_max_iterations=None, response_tolerance=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
pub(super) fn ionic_energy_gradient<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    root: usize,
    parent_orthogonal: bool,
    coordinates: Option<Vec<usize>>,
    charge: i32,
    uhf: u8,
    shells: usize,
    largest_exponent: f64,
    ratio: f64,
    max_l: usize,
    ion_multiplicity: Option<u8>,
    metric_cutoff: f64,
    memory_limit_mib: Option<u64>,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calc, mol, scf, options) = setup(
        &numbers,
        &positions,
        charge,
        uhf,
        shells,
        largest_exponent,
        ratio,
        max_l,
        ion_multiplicity,
        metric_cutoff,
        memory_limit_mib,
        params,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer,
        etemp,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let solver = super::response_solver_config(super::ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: None,
        divergence_factor: None,
        min_denominator: None,
        preconditioner_floor: None,
    })?;
    let branch = if parent_orthogonal {
        IonicRoot::ParentOrthogonal(root)
    } else {
        IonicRoot::Attachment(root)
    };
    let (result, warnings) = capture_solver_warnings(|| {
        crate::virtual_orbitals::derivatives::ionic_energy_gradient(
            &calc,
            &mol,
            &scf,
            &options,
            branch,
            coordinates.as_deref(),
            &solver,
        )
    });
    let r = result.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("root", root)?;
    out.set_item("parent_orthogonal", parent_orthogonal)?;
    out.set_item("coordinates", r.coordinates)?;
    out.set_item("orbital_energy_hartree", r.orbital_energy_hartree)?;
    out.set_item("final_energy_hartree", r.final_energy_hartree)?;
    out.set_item("excitation_energy_hartree", r.excitation_energy_hartree)?;
    out.set_item(
        "parent_gradient_eh_per_bohr",
        PyArray1::from_vec(py, r.parent_gradient),
    )?;
    out.set_item(
        "ion_gradient_eh_per_bohr",
        PyArray1::from_vec(py, r.ion_gradient),
    )?;
    out.set_item(
        "attachment_gradient_eh_per_bohr",
        PyArray1::from_vec(py, r.attachment_gradient),
    )?;
    out.set_item(
        "final_gradient_eh_per_bohr",
        PyArray1::from_vec(py, r.final_gradient),
    )?;
    out.set_item(
        "excitation_gradient_eh_per_bohr",
        PyArray1::from_vec(py, r.excitation_gradient),
    )?;
    out.set_item("discarded_metric_directions", r.discarded_metric_directions)?;
    // Infinite when no direction is discarded; Python receives inf.
    out.set_item("metric_cutoff_margin", r.metric_cutoff_margin)?;
    out.set_item("provenance", "analytic")?;
    set_solve_report(
        py,
        Some(&out),
        Some(true),
        Some(r.max_response_residual),
        &warnings,
    )?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature=(numbers, positions, *, root=0, parent_orthogonal=true, coordinates=None, charge=0, uhf=0, shells=4, largest_exponent=0.25, ratio=3.0, max_l=1, ion_multiplicity=None, metric_cutoff=1e-9, memory_limit_mib=None, params=None, scf_max_cycles=None, scf_energy_tol=None, scf_density_tol=None, scf_residual_tol=None, mixer=None, etemp=None, response_max_iterations=None, response_tolerance=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
pub(super) fn ionic_energy_hessian<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    root: usize,
    parent_orthogonal: bool,
    coordinates: Option<Vec<usize>>,
    charge: i32,
    uhf: u8,
    shells: usize,
    largest_exponent: f64,
    ratio: f64,
    max_l: usize,
    ion_multiplicity: Option<u8>,
    metric_cutoff: f64,
    memory_limit_mib: Option<u64>,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calc, mol, scf, options) = setup(
        &numbers,
        &positions,
        charge,
        uhf,
        shells,
        largest_exponent,
        ratio,
        max_l,
        ion_multiplicity,
        metric_cutoff,
        memory_limit_mib,
        params,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer,
        etemp,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let solver = super::response_solver_config(super::ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: None,
        divergence_factor: None,
        min_denominator: None,
        preconditioner_floor: None,
    })?;
    let branch = if parent_orthogonal {
        IonicRoot::ParentOrthogonal(root)
    } else {
        IonicRoot::Attachment(root)
    };
    let (result, warnings) = capture_solver_warnings(|| {
        crate::virtual_orbitals::derivatives::ionic_energy_hessian(
            &calc,
            &mol,
            &scf,
            &options,
            branch,
            coordinates.as_deref(),
            &solver,
        )
    });
    let r = result.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("root", root)?;
    out.set_item("parent_orthogonal", parent_orthogonal)?;
    out.set_item(
        "excitation_acoustic_sum_residual_eh_per_bohr2",
        r.excitation_acoustic_sum_residual(),
    )?;
    out.set_item("coordinates", r.coordinates)?;
    out.set_item("orbital_energy_hartree", r.orbital_energy_hartree)?;
    out.set_item("final_energy_hartree", r.final_energy_hartree)?;
    out.set_item("excitation_energy_hartree", r.excitation_energy_hartree)?;
    out.set_item(
        "parent_hessian_eh_per_bohr2",
        matrix_to_array(py, &r.parent_hessian),
    )?;
    out.set_item(
        "ion_hessian_eh_per_bohr2",
        matrix_to_array(py, &r.ion_hessian),
    )?;
    out.set_item(
        "attachment_hessian_eh_per_bohr2",
        matrix_to_array(py, &r.attachment_hessian),
    )?;
    out.set_item(
        "final_hessian_eh_per_bohr2",
        matrix_to_array(py, &r.final_hessian),
    )?;
    out.set_item(
        "excitation_hessian_eh_per_bohr2",
        matrix_to_array(py, &r.excitation_hessian),
    )?;
    out.set_item("antisymmetry_eh_per_bohr2", r.antisymmetry)?;
    out.set_item("provenance", "analytic")?;
    set_solve_report(
        py,
        Some(&out),
        Some(true),
        Some(r.max_response_residual),
        &warnings,
    )?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature=(numbers, positions, *, charge=0, uhf=0, shells=4, largest_exponent=0.25, ratio=3.0, max_l=1, ion_multiplicity=None, metric_cutoff=1e-9, memory_limit_mib=None, params=None, scf_max_cycles=None, scf_energy_tol=None, scf_density_tol=None, scf_residual_tol=None, mixer=None, etemp=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
pub(super) fn ionic_virtual_orbitals<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    shells: usize,
    largest_exponent: f64,
    ratio: f64,
    max_l: usize,
    ion_multiplicity: Option<u8>,
    metric_cutoff: f64,
    memory_limit_mib: Option<u64>,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calc, mol, scf, opts) = setup(
        &numbers,
        &positions,
        charge,
        uhf,
        shells,
        largest_exponent,
        ratio,
        max_l,
        ion_multiplicity,
        metric_cutoff,
        memory_limit_mib,
        params,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer,
        etemp,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let (result, warnings) = capture_solver_warnings(|| {
        crate::virtual_orbitals::ionic_virtual_orbitals(&calc, &mol, &scf, &opts)
    });
    let r = result.map_err(to_py_err)?;
    let out = PyDict::new(py);
    let basis = PyList::empty(py);
    for shell in &r.basis {
        let item = PyDict::new(py);
        item.set_item("angular_momentum", shell.angular_momentum)?;
        item.set_item("center_bohr", shell.center)?;
        item.set_item("exponents_bohr_minus2", &shell.exponents)?;
        item.set_item("coefficients", &shell.coefficients)?;
        item.set_item("ao_offset", shell.ao_offset)?;
        basis.append(item)?;
    }
    out.set_item("basis", basis)?;
    out.set_item("model", crate::virtual_orbitals::MODEL)?;
    out.set_item(
        "orbital_energies_hartree",
        PyArray1::from_vec(py, r.orbital_energies_hartree),
    )?;
    out.set_item(
        "excitation_energies_hartree",
        PyArray1::from_vec(py, r.excitation_energies_hartree),
    )?;
    out.set_item("coefficients", matrix_to_array(py, &r.coefficients))?;
    out.set_item("original_ao_count", r.original_ao_count)?;
    out.set_item("frozen_core_orbitals", r.frozen_core_orbitals)?;
    out.set_item("discarded_metric_directions", r.discarded_metric_directions)?;
    out.set_item("parent_energy_hartree", r.parent_energy_hartree)?;
    out.set_item("ion_energy_hartree", r.ion_energy_hartree)?;
    out.set_item("ionization_hartree", r.ionization_hartree)?;
    out.set_item("ion_multiplicity", r.ion_multiplicity)?;
    out.set_item("attachment_spin", r.attachment_spin)?;
    out.set_item("core_electrons", r.core_electrons)?;
    out.set_item("parent_scf_cycles", r.parent_scf_cycles)?;
    out.set_item("ion_scf_cycles", r.ion_scf_cycles)?;
    out.set_item("parent_scf_residual", r.parent_scf_residual)?;
    out.set_item("ion_scf_residual", r.ion_scf_residual)?;
    out.set_item("orthonormality_error", r.orthonormality_error)?;
    out.set_item("core_overlap_error", r.core_overlap_error)?;
    out.set_item("projected_residual_hartree", r.projected_residual_hartree)?;
    set_solve_report(
        py,
        Some(&out),
        Some(true),
        Some(r.parent_scf_residual.max(r.ion_scf_residual)),
        &warnings,
    )?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature=(numbers, positions, *, n_states=5, charge=0, uhf=0, shells=4, largest_exponent=0.25, ratio=3.0, max_l=1, ion_multiplicity=None, metric_cutoff=1e-9, memory_limit_mib=None, params=None, scf_max_cycles=None, scf_energy_tol=None, scf_density_tol=None, scf_residual_tol=None, mixer=None, etemp=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
pub(super) fn ionic_parent_excitations<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    n_states: usize,
    charge: i32,
    uhf: u8,
    shells: usize,
    largest_exponent: f64,
    ratio: f64,
    max_l: usize,
    ion_multiplicity: Option<u8>,
    metric_cutoff: f64,
    memory_limit_mib: Option<u64>,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    if n_states == 0 {
        return Err(PyValueError::new_err(
            "a positive excitation count is required",
        ));
    }
    let (calc, mol, scf, opts) = setup(
        &numbers,
        &positions,
        charge,
        uhf,
        shells,
        largest_exponent,
        ratio,
        max_l,
        ion_multiplicity,
        metric_cutoff,
        memory_limit_mib,
        params,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer,
        etemp,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let (result, warnings) = capture_solver_warnings(|| {
        crate::virtual_orbitals::ionic_parent_excitations(&calc, &mol, &scf, &opts, n_states)
    });
    let r = result.map_err(to_py_err)?;
    let residual = r.max_scf_residual;
    let out = PyDict::new(py);
    out.set_item(
        "excitation_energies_hartree",
        PyArray1::from_vec(py, r.energies_hartree),
    )?;
    out.set_item(
        "orbital_energies_hartree",
        PyArray1::from_vec(py, r.orbital_energies_hartree),
    )?;
    out.set_item("ionization_hartree", r.ionization_hartree)?;
    out.set_item("transition_dipoles_e_bohr", matrix_to_array(py, &r.dipoles))?;
    out.set_item("parent_overlap_error", r.parent_overlap_error)?;
    out.set_item("attachment_spin", r.spin)?;
    out.set_item(
        "oscillator_strengths",
        PyArray1::from_vec(py, r.oscillator_strengths),
    )?;
    set_solve_report(py, Some(&out), Some(true), Some(residual), &warnings)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature=(numbers, positions, *, n_states=5, charge=0, uhf=0, shells=4, largest_exponent=0.25, ratio=3.0, max_l=1, ion_multiplicity=None, metric_cutoff=1e-9, memory_limit_mib=None, params=None, scf_max_cycles=None, scf_energy_tol=None, scf_density_tol=None, scf_residual_tol=None, mixer=None, etemp=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
pub(super) fn ionic_attachment_excitations<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    n_states: usize,
    charge: i32,
    uhf: u8,
    shells: usize,
    largest_exponent: f64,
    ratio: f64,
    max_l: usize,
    ion_multiplicity: Option<u8>,
    metric_cutoff: f64,
    memory_limit_mib: Option<u64>,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    if n_states == 0 {
        return Err(PyValueError::new_err(
            "a positive excitation count is required",
        ));
    }
    let (calc, mol, scf, opts) = setup(
        &numbers,
        &positions,
        charge,
        uhf,
        shells,
        largest_exponent,
        ratio,
        max_l,
        ion_multiplicity,
        metric_cutoff,
        memory_limit_mib,
        params,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer,
        etemp,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let (result, warnings) = capture_solver_warnings(|| {
        let orbitals = crate::virtual_orbitals::ionic_virtual_orbitals(&calc, &mol, &scf, &opts)?;
        let residual = orbitals.parent_scf_residual.max(orbitals.ion_scf_residual);
        orbitals
            .optical_excitations(n_states)
            .map(|r| (r, residual))
    });
    let (r, residual) = result.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item(
        "initial_energies_hartree",
        PyArray1::from_vec(py, r.initial_energies_hartree),
    )?;
    out.set_item(
        "final_energies_hartree",
        PyArray1::from_vec(py, r.final_energies_hartree),
    )?;
    out.set_item(
        "energy_gaps_hartree",
        matrix_to_array(py, &r.energy_gaps_hartree),
    )?;
    let moments = numpy::ndarray::Array3::from_shape_fn(
        (
            r.energy_gaps_hartree.nrows(),
            r.energy_gaps_hartree.ncols(),
            3,
        ),
        |(i, a, d)| r.dipoles[d][(i, a)],
    );
    out.set_item(
        "transition_dipoles_e_bohr",
        numpy::PyArray3::from_owned_array(py, moments),
    )?;
    out.set_item("attachment_spin", r.spin)?;
    out.set_item(
        "oscillator_strengths",
        PyArray1::from_vec(py, r.oscillator_strengths),
    )?;
    set_solve_report(py, Some(&out), Some(true), Some(residual), &warnings)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature=(numbers, positions, *, root=None, method="rpa", coordinates=None, charge=0, uhf=0, shells=4, largest_exponent=0.25, ratio=3.0, max_l=1, metric_cutoff=1e-9, memory_limit_mib=None, params=None, scf_max_cycles=None, scf_energy_tol=None, scf_density_tol=None, scf_residual_tol=None, mixer=None, etemp=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
pub(super) fn extended_energy_gradient<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    root: Option<usize>,
    method: &str,
    coordinates: Option<Vec<usize>>,
    charge: i32,
    uhf: u8,
    shells: usize,
    largest_exponent: f64,
    ratio: f64,
    max_l: usize,
    metric_cutoff: f64,
    memory_limit_mib: Option<u64>,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::virtual_orbitals::extended::{extended_excited_gradient, extended_ground_gradient};
    let (calc, mol, scf, _) = setup(
        &numbers,
        &positions,
        charge,
        uhf,
        shells,
        largest_exponent,
        ratio,
        max_l,
        None,
        metric_cutoff,
        memory_limit_mib,
        params,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer,
        etemp,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let options = ExtendedTdOptions {
        shells,
        largest_exponent,
        ratio,
        max_l,
        metric_cutoff,
        states: root.map_or(1, |i| i.saturating_add(1)),
        method: extended_td_method(method)?,
        memory_limit_bytes: limit_bytes(memory_limit_mib)?,
    };
    let (result, warnings) = capture_solver_warnings(|| {
        if let Some(root) = root {
            let r = extended_excited_gradient(
                &calc,
                &mol,
                &scf,
                &options,
                root,
                coordinates.as_deref(),
            )?;
            Ok((
                r.ground,
                Some(r.excitation_energy_hartree),
                Some(r.total_energy_hartree),
                Some(r.excitation_gradient),
                Some(r.total_gradient),
                Some(r.max_response_residual),
            ))
        } else {
            let ground =
                extended_ground_gradient(&calc, &mol, &scf, &options, coordinates.as_deref())?;
            Ok((ground, None, None, None, None, None))
        }
    });
    let (ground, gap, total, gap_gradient, total_gradient, relative_residual) =
        result.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("root", root)?;
    out.set_item("method", root.map(|_| method))?;
    out.set_item("coordinates", ground.coordinates)?;
    out.set_item("parent_energy_hartree", ground.parent_energy_hartree)?;
    out.set_item("ground_energy_hartree", ground.ground_energy_hartree)?;
    out.set_item("excitation_energy_hartree", gap)?;
    out.set_item("total_energy_hartree", total)?;
    out.set_item(
        "parent_gradient_eh_per_bohr",
        PyArray1::from_vec(py, ground.parent_gradient),
    )?;
    out.set_item(
        "correction_gradient_eh_per_bohr",
        PyArray1::from_vec(py, ground.correction_gradient),
    )?;
    out.set_item(
        "ground_gradient_eh_per_bohr",
        PyArray1::from_vec(py, ground.ground_gradient),
    )?;
    out.set_item(
        "excitation_gradient_eh_per_bohr",
        gap_gradient.map(|v| PyArray1::from_vec(py, v)),
    )?;
    out.set_item(
        "total_gradient_eh_per_bohr",
        total_gradient.map(|v| PyArray1::from_vec(py, v)),
    )?;
    out.set_item(
        "ground_scf_residual_hartree",
        ground.ground_scf_residual_hartree,
    )?;
    out.set_item("response_relative_residual", relative_residual)?;
    out.set_item("provenance", "analytic")?;
    set_solve_report(
        py,
        Some(&out),
        Some(true),
        Some(ground.ground_scf_residual_hartree),
        &warnings,
    )?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature=(numbers, positions, *, root=None, method="rpa", coordinates=None, charge=0, uhf=0, shells=4, largest_exponent=0.25, ratio=3.0, max_l=1, metric_cutoff=1e-9, memory_limit_mib=None, params=None, scf_max_cycles=None, scf_energy_tol=None, scf_density_tol=None, scf_residual_tol=None, mixer=None, etemp=None, response_max_iterations=None, response_tolerance=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
pub(super) fn extended_energy_hessian<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    root: Option<usize>,
    method: &str,
    coordinates: Option<Vec<usize>>,
    charge: i32,
    uhf: u8,
    shells: usize,
    largest_exponent: f64,
    ratio: f64,
    max_l: usize,
    metric_cutoff: f64,
    memory_limit_mib: Option<u64>,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::virtual_orbitals::extended::{extended_excited_hessian, extended_ground_hessian};
    let (calc, mol, scf, _) = setup(
        &numbers,
        &positions,
        charge,
        uhf,
        shells,
        largest_exponent,
        ratio,
        max_l,
        None,
        metric_cutoff,
        memory_limit_mib,
        params,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer,
        etemp,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let options = ExtendedTdOptions {
        shells,
        largest_exponent,
        ratio,
        max_l,
        metric_cutoff,
        states: root.map_or(1, |i| i.saturating_add(1)),
        method: extended_td_method(method)?,
        memory_limit_bytes: limit_bytes(memory_limit_mib)?,
    };
    let solver = super::response_solver_config(super::ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: None,
        divergence_factor: None,
        min_denominator: None,
        preconditioner_floor: None,
    })?;
    let (result, warnings) = capture_solver_warnings(|| {
        if let Some(root) = root {
            let r = extended_excited_hessian(
                &calc,
                &mol,
                &scf,
                &options,
                root,
                coordinates.as_deref(),
                &solver,
            )?;
            let asr = [
                r.excitation_acoustic_sum_residual(),
                r.total_acoustic_sum_residual(),
            ];
            let energies = Some([r.excitation_energy_hartree, r.total_energy_hartree]);
            let matrices = Some([r.excitation_hessian, r.total_hessian]);
            Ok((
                r.ground,
                energies,
                matrices,
                asr,
                r.antisymmetry,
                r.max_response_residual,
            ))
        } else {
            let ground = extended_ground_hessian(
                &calc,
                &mol,
                &scf,
                &options,
                coordinates.as_deref(),
                &solver,
            )?;
            let antisymmetry = ground.antisymmetry;
            let residual = ground.max_response_residual;
            Ok((ground, None, None, [None, None], antisymmetry, residual))
        }
    });
    let (ground, energies, excited, asr, antisymmetry, residual) = result.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("root", root)?;
    out.set_item("method", root.map(|_| method))?;
    out.set_item(
        "ground_acoustic_sum_residual_eh_per_bohr2",
        ground.ground_acoustic_sum_residual(),
    )?;
    out.set_item("excitation_acoustic_sum_residual_eh_per_bohr2", asr[0])?;
    out.set_item("total_acoustic_sum_residual_eh_per_bohr2", asr[1])?;
    out.set_item("coordinates", ground.coordinates)?;
    out.set_item("parent_energy_hartree", ground.parent_energy_hartree)?;
    out.set_item("ground_energy_hartree", ground.ground_energy_hartree)?;
    out.set_item("excitation_energy_hartree", energies.map(|e| e[0]))?;
    out.set_item("total_energy_hartree", energies.map(|e| e[1]))?;
    out.set_item(
        "parent_hessian_eh_per_bohr2",
        matrix_to_array(py, &ground.parent_hessian),
    )?;
    out.set_item(
        "correction_hessian_eh_per_bohr2",
        matrix_to_array(py, &ground.correction_hessian),
    )?;
    out.set_item(
        "ground_hessian_eh_per_bohr2",
        matrix_to_array(py, &ground.ground_hessian),
    )?;
    out.set_item(
        "excitation_hessian_eh_per_bohr2",
        excited.as_ref().map(|h| matrix_to_array(py, &h[0])),
    )?;
    out.set_item(
        "total_hessian_eh_per_bohr2",
        excited.as_ref().map(|h| matrix_to_array(py, &h[1])),
    )?;
    out.set_item("antisymmetry_eh_per_bohr2", antisymmetry)?;
    out.set_item("provenance", "analytic")?;
    set_solve_report(py, Some(&out), Some(true), Some(residual), &warnings)?;
    Ok(out)
}

fn extended_td_method(method: &str) -> PyResult<TdMethod> {
    match method {
        "tda" => Ok(TdMethod::Tda),
        "rpa" => Ok(TdMethod::Rpa),
        _ => Err(PyValueError::new_err(
            "extended-space method must be 'tda' or 'rpa'",
        )),
    }
}

#[pyfunction]
#[pyo3(signature=(numbers, positions, *, n_states=8, method="rpa", charge=0, uhf=0, shells=4, largest_exponent=0.25, ratio=3.0, max_l=1, metric_cutoff=1e-9, memory_limit_mib=None, params=None, scf_max_cycles=None, scf_energy_tol=None, scf_density_tol=None, scf_residual_tol=None, mixer=None, etemp=None, frequencies_hartree=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
pub(super) fn extended_excitations<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    n_states: usize,
    method: &str,
    charge: i32,
    uhf: u8,
    shells: usize,
    largest_exponent: f64,
    ratio: f64,
    max_l: usize,
    metric_cutoff: f64,
    memory_limit_mib: Option<u64>,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    frequencies_hartree: Option<Vec<f64>>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let td_method = extended_td_method(method)?;
    let (calc, mol, scf, _) = setup(
        &numbers,
        &positions,
        charge,
        uhf,
        shells,
        largest_exponent,
        ratio,
        max_l,
        None,
        metric_cutoff,
        memory_limit_mib,
        params,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer,
        etemp,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let options = ExtendedTdOptions {
        shells,
        largest_exponent,
        ratio,
        max_l,
        metric_cutoff,
        states: n_states,
        method: td_method,
        memory_limit_bytes: limit_bytes(memory_limit_mib)?,
    };
    let (result, warnings) = capture_solver_warnings(|| {
        crate::virtual_orbitals::extended::extended_excitations(&calc, &mol, &scf, &options)
    });
    let r = result.map_err(to_py_err)?;
    let frequencies = frequencies_hartree.unwrap_or_else(|| {
        if td_method == TdMethod::Rpa {
            vec![0.0]
        } else {
            Vec::new()
        }
    });
    let tensors: Vec<_> = frequencies
        .iter()
        .map(|&w| r.polarizability(w))
        .collect::<crate::Result<_>>()
        .map_err(to_py_err)?;
    let tensors =
        numpy::ndarray::Array3::from_shape_fn((tensors.len(), 3, 3), |(k, d, e)| tensors[k][d][e]);
    let out = PyDict::new(py);
    out.set_item("method", method)?;
    out.set_item(
        "polarizability_frequencies_hartree",
        PyArray1::from_vec(py, frequencies),
    )?;
    out.set_item(
        "polarizabilities_au",
        numpy::PyArray3::from_owned_array(py, tensors),
    )?;
    out.set_item("parent_energy_hartree", r.parent_energy_hartree)?;
    out.set_item("ground_energy_hartree", r.ground_energy_hartree)?;
    out.set_item("ground_scf_cycles", r.ground_scf_cycles)?;
    out.set_item("ground_scf_residual_hartree", r.ground_scf_residual_hartree)?;
    out.set_item("original_ao_count", r.original_ao_count)?;
    out.set_item("frozen_core_orbitals", r.frozen_core_orbitals)?;
    out.set_item("augmented_ao_count", r.augmented_ao_count)?;
    out.set_item("retained_active_orbitals", r.retained_active_orbitals)?;
    out.set_item("excitation_space_size", r.excitation_space_size)?;
    let characters = PyList::empty(py);
    for character in &r.state_characters {
        let value = PyDict::new(py);
        value.set_item("spin_channel", character.spin_channel)?;
        value.set_item("from", character.from)?;
        value.set_item("to", character.to)?;
        value.set_item("pair_weight", character.pair_weight)?;
        value.set_item("diffuse_particle_weight", character.diffuse_particle_weight)?;
        characters.append(value)?;
    }
    out.set_item("state_characters", characters)?;
    out.set_item(
        "excitation_energies_hartree",
        PyArray1::from_vec(py, r.energies_hartree),
    )?;
    out.set_item("transition_dipoles_e_bohr", matrix_to_array(py, &r.dipoles))?;
    out.set_item(
        "oscillator_strengths",
        PyArray1::from_vec(py, r.oscillator_strengths),
    )?;
    out.set_item(
        "max_response_residual_hartree",
        r.max_response_residual_hartree,
    )?;
    out.set_item("max_response_norm_error", r.max_response_norm_error)?;
    set_solve_report(
        py,
        Some(&out),
        Some(true),
        Some(r.ground_scf_residual_hartree),
        &warnings,
    )?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature=(numbers, positions, *, n_multiplets=8, charge=0, uhf=1, shells=4, largest_exponent=0.25, ratio=3.0, max_l=1, metric_cutoff=1e-9, memory_limit_mib=None, params=None, scf_max_cycles=None, scf_energy_tol=None, scf_density_tol=None, scf_residual_tol=None, mixer=None, etemp=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
pub(super) fn ionic_spin_orbit_excitations<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    n_multiplets: usize,
    charge: i32,
    uhf: u8,
    shells: usize,
    largest_exponent: f64,
    ratio: f64,
    max_l: usize,
    metric_cutoff: f64,
    memory_limit_mib: Option<u64>,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calc, mol, scf, options) = setup(
        &numbers,
        &positions,
        charge,
        uhf,
        shells,
        largest_exponent,
        ratio,
        max_l,
        None,
        metric_cutoff,
        memory_limit_mib,
        params,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer,
        etemp,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let (result, warnings) = capture_solver_warnings(|| {
        crate::virtual_orbitals::ionic_spin_orbit_excitations(
            &calc,
            &mol,
            &scf,
            &options,
            n_multiplets,
        )
    });
    let result = result.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item(
        "initial_orbital_energy_hartree",
        result.initial_orbital_energy_hartree,
    )?;
    out.set_item("initial_angular_momentum", result.initial_angular_momentum)?;
    out.set_item(
        "initial_twice_total_angular_momentum",
        result.initial_twice_total_angular_momentum,
    )?;
    let lines = PyList::empty(py);
    for line in &result.lines {
        let value = PyDict::new(py);
        value.set_item("angular_momentum", line.angular_momentum)?;
        value.set_item(
            "twice_total_angular_momentum",
            line.twice_total_angular_momentum,
        )?;
        value.set_item("multiplicity", line.multiplicity)?;
        value.set_item(
            "final_orbital_energy_hartree",
            line.final_orbital_energy_hartree,
        )?;
        value.set_item("excitation_energy_hartree", line.excitation_energy_hartree)?;
        value.set_item("oscillator_strength", line.oscillator_strength)?;
        value.set_item("line_strength_e2_bohr2", line.line_strength_e2_bohr2)?;
        lines.append(value)?;
    }
    out.set_item("lines", lines)?;
    set_solve_report(
        py,
        Some(&out),
        Some(true),
        Some(result.max_scf_residual),
        &warnings,
    )?;
    Ok(out)
}

/// Two-component attachment levels and absorption lines of a molecule with
/// Fr, Ra or Lr semilocal spin-orbit cores (doublet parent, closed-shell ion).
#[pyfunction]
#[pyo3(signature=(numbers, positions, *, n_levels=6, charge=0, uhf=1, shells=4, largest_exponent=0.25, ratio=3.0, max_l=1, metric_cutoff=1e-9, memory_limit_mib=None, params=None, scf_max_cycles=None, scf_energy_tol=None, scf_density_tol=None, scf_residual_tol=None, mixer=None, etemp=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
pub(super) fn ionic_two_component_excitations<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    n_levels: usize,
    charge: i32,
    uhf: u8,
    shells: usize,
    largest_exponent: f64,
    ratio: f64,
    max_l: usize,
    metric_cutoff: f64,
    memory_limit_mib: Option<u64>,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calc, mol, scf, options) = setup(
        &numbers,
        &positions,
        charge,
        uhf,
        shells,
        largest_exponent,
        ratio,
        max_l,
        None,
        metric_cutoff,
        memory_limit_mib,
        params,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer,
        etemp,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let (result, warnings) = capture_solver_warnings(|| {
        crate::virtual_orbitals::ionic_two_component_excitations(
            &calc, &mol, &scf, &options, n_levels,
        )
    });
    let result = result.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("ionization_hartree", result.ionization_hartree)?;
    out.set_item(
        "scalar_orbital_energies_hartree",
        &result.scalar_orbital_energies_hartree,
    )?;
    let levels = PyList::empty(py);
    for level in &result.levels {
        let value = PyDict::new(py);
        value.set_item("energy_hartree", level.energy_hartree)?;
        value.set_item("degeneracy", level.degeneracy)?;
        value.set_item("dominant_scalar_root", level.dominant_scalar_root)?;
        value.set_item("dominant_scalar_weight", level.dominant_scalar_weight)?;
        levels.append(value)?;
    }
    out.set_item("levels", levels)?;
    let lines = PyList::empty(py);
    for line in &result.lines {
        let value = PyDict::new(py);
        value.set_item("final_level", line.final_level)?;
        value.set_item("excitation_energy_hartree", line.excitation_energy_hartree)?;
        value.set_item("oscillator_strength", line.oscillator_strength)?;
        value.set_item("line_strength_e2_bohr2", line.line_strength_e2_bohr2)?;
        lines.append(value)?;
    }
    out.set_item("lines", lines)?;
    out.set_item("spin_orbit_atoms", &result.spin_orbit_atoms)?;
    out.set_item("max_level_spread_hartree", result.max_level_spread_hartree)?;
    out.set_item(
        "max_eigen_residual_hartree",
        result.max_eigen_residual_hartree,
    )?;
    out.set_item(
        "discarded_metric_directions",
        result.discarded_metric_directions,
    )?;
    set_solve_report(
        py,
        Some(&out),
        Some(true),
        Some(result.max_scf_residual),
        &warnings,
    )?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature=(numbers, positions, *, n_multiplets=8, temperature_kelvin=300.0, charge=0, uhf=1, shells=4, largest_exponent=0.25, ratio=3.0, max_l=1, metric_cutoff=1e-9, memory_limit_mib=None, params=None, scf_max_cycles=None, scf_energy_tol=None, scf_density_tol=None, scf_residual_tol=None, mixer=None, etemp=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
pub(super) fn ionic_mcd_curie<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    n_multiplets: usize,
    temperature_kelvin: f64,
    charge: i32,
    uhf: u8,
    shells: usize,
    largest_exponent: f64,
    ratio: f64,
    max_l: usize,
    metric_cutoff: f64,
    memory_limit_mib: Option<u64>,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, scf, options) = setup(
        &numbers,
        &positions,
        charge,
        uhf,
        shells,
        largest_exponent,
        ratio,
        max_l,
        None,
        metric_cutoff,
        memory_limit_mib,
        params,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer,
        etemp,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let (result, warnings) = capture_solver_warnings(|| {
        crate::magnetic::faraday_curie_with_options(
            &calculator,
            &molecule,
            &scf,
            &options,
            n_multiplets,
            temperature_kelvin,
        )
    });
    let result = result.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("model", crate::magnetic::CURIE_MODEL)?;
    out.set_item("temperature_kelvin", result.temperature_kelvin)?;
    out.set_item("kbt_hartree", result.kbt_hartree)?;
    out.set_item(
        "initial_orbital_energy_hartree",
        result.initial_orbital_energy_hartree,
    )?;
    out.set_item("initial_angular_momentum", result.initial_angular_momentum)?;
    out.set_item(
        "initial_twice_total_angular_momentum",
        result.initial_twice_total_angular_momentum,
    )?;
    let states = PyList::empty(py);
    for state in &result.states {
        let value = PyDict::new(py);
        value.set_item("omega", state.omega)?;
        value.set_item("angular_momentum", state.angular_momentum)?;
        value.set_item(
            "twice_total_angular_momentum",
            state.twice_total_angular_momentum,
        )?;
        value.set_item("degeneracy", state.degeneracy)?;
        value.set_item("faraday_c", state.faraday_c)?;
        value.set_item("population_slope", state.population_slope)?;
        states.append(value)?;
    }
    out.set_item("states", states)?;
    set_solve_report(
        py,
        Some(&out),
        Some(true),
        Some(result.max_scf_residual),
        &warnings,
    )?;
    Ok(out)
}
