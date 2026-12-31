// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Python entry point of the restricted open-shell reference (RO-g-xTB), and
//! the harmonic items it shares with the spinor surface.

use super::{
    apply_cpcmx, capture_solver_warnings, lattice_from_array_with_periodicity, load_nn_model,
    matrix_to_array, molecular_setup, resolve_params, set_solve_report, to_py_err,
};
use crate::integrals::{
    PeriodicRoksRequest, RoksDriver, RoksReference, periodic_roks, restricted_open_shell_gradient,
};
use crate::matrix::Matrix;
use crate::molecule::{Molecule, Periodicity};
use crate::response::apt::ElectricResponse;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

fn rows<'py>(py: Python<'py>, values: &[[f64; 3]]) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let rows: Vec<Vec<f64>> = values.iter().map(|row| row.to_vec()).collect();
    PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))
}

/// Harmonic frequencies of `hessian` and, where the surface has its electric
/// response, the static polarizability, the atomic polar tensors and the IR
/// intensities.
pub(super) fn set_harmonic_items(
    py: Python<'_>,
    out: &Bound<'_, PyDict>,
    molecule: &Molecule,
    hessian: &Matrix,
    electric: Option<&ElectricResponse>,
    field: Option<[f64; 3]>,
    masses: Option<&[f64]>,
) -> PyResult<()> {
    let Some(electric) = electric else {
        let mut symmetric = hessian.clone();
        symmetric.symmetrize();
        let modes = crate::hessian::harmonic_modes_in_electric_field(
            &symmetric,
            molecule,
            crate::hessian::RigidBodyTreatment::Project,
            masses,
            field,
        )
        .map_err(to_py_err)?;
        out.set_item(
            "frequencies_cm",
            PyArray1::from_vec(py, modes.frequencies_cm),
        )?;
        return Ok(());
    };
    let modes = crate::vibrational::harmonic_modes_with_polar_tensor(
        molecule,
        hessian,
        &electric.polar_tensor,
        field,
        masses,
    )
    .map_err(to_py_err)?;
    out.set_item(
        "frequencies_cm",
        PyArray1::from_vec(py, modes.iter().map(|mode| mode.frequency_cm).collect()),
    )?;
    out.set_item(
        "ir_intensities",
        PyArray1::from_vec(
            py,
            modes
                .iter()
                .map(|mode| mode.ir_intensity_km_mol.unwrap_or(0.0))
                .collect(),
        ),
    )?;
    out.set_item("polarizability", rows(py, &electric.polarizability)?)?;
    out.set_item("apt", rows(py, &electric.polar_tensor)?)?;
    Ok(())
}

fn set_roks_reference(
    out: &Bound<'_, PyDict>,
    reference: &RoksReference,
    replicas: usize,
) -> PyResult<()> {
    let scale = 1.0 / replicas as f64;
    out.set_item(
        "energy_electronic",
        reference.free_energy_electronic * scale,
    )?;
    out.set_item(
        "uhf_energy_electronic",
        reference.uhf_energy_electronic * scale,
    )?;
    out.set_item("uhf_converged", reference.uhf_converged)?;
    out.set_item("entropy_term", reference.entropy_term * scale)?;
    out.set_item("n_closed", reference.n_closed)?;
    out.set_item("n_open", reference.n_open)?;
    out.set_item("cycles", reference.cycles)?;
    out.set_item("gradient_max", reference.gradient_max)?;
    out.set_item("multiplier_asymmetry", reference.multiplier_asymmetry)?;
    Ok(())
}

/// The ROKS reference of an open-shell molecule or cell and its analytic
/// nuclear derivatives (theory §31.2, §31.2a, §31.2b, §31.9, §31.10). `uhf`
/// is the number of unpaired electrons (>= 1) of the molecule or of the
/// primitive cell; the reference is the high-spin one. `etemp` selects the
/// restricted Mermin functional (the energy is then the free energy). ATOMIC
/// UNITS; the gradient is always returned.
///
/// `hessian = true` adds the analytic Hessian with the harmonic frequencies
/// and, for a molecule, the static polarizability, the atomic polar tensors
/// and the IR intensities of the same response.
/// `cell` (bohr rows), `pbc` and `kpoints` select a periodic reference on a
/// Γ-centered mesh, normalized per primitive cell; `stress = true` adds
/// `(1/V) dA/d(strain)`, and its Hessian is that of cell-periodic
/// displacements. `efield`, ALPB (`solvent`) and CPCM-X (`cpcmx`) are
/// molecular. With `nn_model` the gradient follows the network's shifts; the
/// Hessian, the stress and cells are refused there.
///
/// Returns a dict with: energy (total Eh), energy_electronic,
/// uhf_energy_electronic, uhf_converged, entropy_term, gradient (N, 3)
/// Eh/bohr, n_closed, n_open, cycles, converged, max_residual, warnings,
/// gradient_max, multiplier_asymmetry, hessian (None, or {hessian (3N, 3N)
/// Eh/bohr^2 as computed, frozen (the frozen-(P, W) part; None for a cell),
/// asymmetry, max_residual}); with `hessian` frequencies_cm and, for a
/// molecule, ir_intensities (km/mol), polarizability (bohr^3) and apt (3N, 3);
/// for a molecule dipole (e bohr); for a cell kpoint_grid, bvk_replicas, translation_residual,
/// energy_normalization and, with `stress`, stress (3, 3) Eh/bohr^3; with
/// `nn_model` nn_gradient_correction_max.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 2, params = None, tolerance = 1e-9,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None,
    hessian = false, *, stress = false, cell = None, pbc = None, kpoints = None, efield = None,
    cpcmx = None, cpcmx_mode = None, nn_model = None, masses = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
pub(super) fn roks<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    tolerance: f64,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    solvent: Option<String>,
    solvent_params: Option<String>,
    hessian: bool,
    stress: bool,
    cell: Option<PyReadonlyArray2<'py, f64>>,
    pbc: Option<[bool; 3]>,
    kpoints: Option<[usize; 3]>,
    efield: Option<[f64; 3]>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    nn_model: Option<String>,
    masses: Option<Vec<f64>>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    if uhf == 0 {
        return Err(PyValueError::new_err(
            "roks needs an open shell (uhf >= 1 unpaired electrons)",
        ));
    }
    if cell.is_none() && (pbc.is_some() || kpoints.is_some() || stress) {
        return Err(PyValueError::new_err(
            "roks: pbc=, kpoints= and stress= require cell=",
        ));
    }
    let model = load_nn_model(nn_model.as_deref(), &super::elements_of(&numbers))?;
    if model.is_some() && (hessian || cell.is_some()) {
        return Err(PyValueError::new_err(
            "roks: nn_model= carries the energy and the gradient of a molecule; the ROKS Hessian \
             needs the network's second derivatives and a cell its strain and image derivatives",
        ));
    }
    let (calculator, mut molecule, mut options) = molecular_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params.clone(),
        efield,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer,
        etemp,
        solvent,
        solvent_params,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    if cpcmx.is_some() || cpcmx_mode.is_some() {
        apply_cpcmx(
            &mut options,
            &resolve_params(params)?,
            cpcmx.as_deref(),
            cpcmx_mode.as_deref(),
        )?;
    }
    let out = PyDict::new(py);
    if let Some(cell) = cell.as_ref() {
        let periodicity = Periodicity::new(pbc.unwrap_or([true; 3])).map_err(to_py_err)?;
        molecule = molecule.with_cell(lattice_from_array_with_periodicity(cell, periodicity)?);
        options.kpoint_grid = kpoints;
        let (result, warnings) = capture_solver_warnings(|| {
            periodic_roks(
                &calculator,
                &molecule,
                &options,
                tolerance,
                PeriodicRoksRequest {
                    gradient: true,
                    stress,
                    hessian,
                },
            )
        });
        let result = result.map_err(to_py_err)?;
        out.set_item("energy", result.energy_total)?;
        set_roks_reference(&out, &result.supercell, result.replicas)?;
        out.set_item(
            "gradient",
            rows(py, result.gradient.as_deref().unwrap_or_default())?,
        )?;
        out.set_item("kpoint_grid", result.grid.to_vec())?;
        out.set_item("bvk_replicas", result.replicas)?;
        out.set_item("translation_residual", result.translation_residual)?;
        out.set_item("energy_normalization", "primitive cell")?;
        if let Some(stress) = &result.stress {
            out.set_item("stress", rows(py, stress)?)?;
        }
        match (&result.hessian, result.hessian_asymmetry) {
            (Some(matrix), asymmetry) => {
                let entry = PyDict::new(py);
                entry.set_item("hessian", matrix_to_array(py, matrix))?;
                entry.set_item("frozen", py.None())?;
                entry.set_item("asymmetry", asymmetry)?;
                entry.set_item("max_residual", py.None())?;
                out.set_item("hessian", entry)?;
                set_harmonic_items(py, &out, &molecule, matrix, None, None, masses.as_deref())?;
            }
            (None, _) => out.set_item("hessian", py.None())?,
        }
        set_solve_report(
            py,
            Some(&out),
            Some(result.supercell.converged),
            None,
            &warnings,
        )?;
        return Ok(out);
    }
    let (result, mut warnings) = capture_solver_warnings(|| match &model {
        Some(model) => crate::nn::consistent_roks_calculate(
            &calculator,
            model,
            &molecule,
            options.clone(),
            tolerance,
        )
        .map(|(reference, gradient, _, largest)| (reference, gradient, Some(largest))),
        None => restricted_open_shell_gradient(
            &calculator,
            &molecule,
            &options,
            tolerance,
            RoksDriver::Both,
        )
        .map(|(reference, gradient)| (reference, gradient, None)),
    });
    let (reference, gradient, largest) = result.map_err(to_py_err)?;
    out.set_item("energy", gradient.energy_total)?;
    set_roks_reference(&out, &reference, 1)?;
    out.set_item("gradient", rows(py, &gradient.gradient)?)?;
    if let Some(dipole) = gradient.dipole {
        out.set_item("dipole", PyArray1::from_vec(py, dipole.to_vec()))?;
    }
    if let Some(largest) = largest {
        out.set_item("nn_gradient_correction_max", largest)?;
    }
    let mut residual = None;
    if hessian {
        let (result, lines) = capture_solver_warnings(|| {
            crate::response::mrsf::hessian::restricted_open_shell_hessian(
                &calculator,
                &molecule,
                &options,
                tolerance,
            )
        });
        let result = result.map_err(to_py_err)?;
        for line in lines {
            if !warnings.contains(&line) {
                warnings.push(line);
            }
        }
        residual = Some(result.max_residual);
        let entry = PyDict::new(py);
        entry.set_item("hessian", matrix_to_array(py, &result.matrix))?;
        entry.set_item("frozen", matrix_to_array(py, &result.frozen))?;
        entry.set_item("asymmetry", result.asymmetry)?;
        entry.set_item("max_residual", result.max_residual)?;
        out.set_item("hessian", entry)?;
        set_harmonic_items(
            py,
            &out,
            &molecule,
            &result.matrix,
            result.electric.as_ref(),
            efield,
            masses.as_deref(),
        )?;
    } else {
        out.set_item("hessian", py.None())?;
    }
    set_solve_report(
        py,
        Some(&out),
        Some(reference.converged),
        residual,
        &warnings,
    )?;
    Ok(out)
}
