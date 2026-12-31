// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Python bindings for X-ray absorption spectra.

use super::{
    ResponseSolverOverrides, capture_solver_warnings, hessian_solve_status, merge_warnings,
    property_setup, periodic_setup, response_solver_config, set_report_and_solve,
    set_solve_report, to_py_err,
};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Site-resolved K-edge absorption for a molecule or primitive periodic cell.
/// Coordinates and cell vectors are in bohr, energy parameters are in eV.
#[pyfunction]
#[pyo3(signature=(numbers, positions, absorber=None, element=None, polarization=None,
    energy_range=None, width=1.0, step=0.1, replication=[1,1,1], cell=None,
    charge=0, uhf=0, params=None, scf_max_cycles=None, scf_energy_tol=None,
    scf_density_tol=None, scf_residual_tol=None, mixer=None, etemp=None,
    solvent=None, solvent_params=None, cpcmx=None, cpcmx_mode=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
pub(super) fn nexafs<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    absorber: Option<usize>,
    element: Option<u8>,
    polarization: Option<[f64; 3]>,
    energy_range: Option<[f64; 2]>,
    width: f64,
    step: f64,
    replication: [usize; 3],
    cell: Option<PyReadonlyArray2<'py, f64>>,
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
    let site = absorber
        .map(|n| {
            n.checked_sub(1)
                .ok_or_else(|| PyValueError::new_err("NEXAFS absorber indices start at one"))
        })
        .transpose()?;
    if cell.is_some() && (solvent.is_some() || solvent_params.is_some()) {
        return Err(PyValueError::new_err(
            "NEXAFS: molecular solvent parameters require an isolated molecule",
        ));
    }
    let (calculator, molecule, scf) = match &cell {
        Some(cell) => periodic_setup(
            &numbers,
            &positions,
            cell,
            charge,
            uhf,
            params,
            scf_max_cycles,
            scf_energy_tol,
            scf_density_tol,
            scf_residual_tol,
            mixer,
            etemp,
        )?,
        None => property_setup(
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
            Some("nexafs"),
            keep_degenerate_state,
            saddle_check.clone(),
            descend_saddle,
        )?,
    };
    let options = crate::nexafs::NexafsOptions {
        absorber: site,
        element,
        polarization,
        energy_range_ev: energy_range,
        fwhm_ev: width,
        step_ev: step,
        replication,
    };
    let (result, warnings) = capture_solver_warnings(|| {
        crate::nexafs::nexafs_spectrum(&calculator, &molecule, &scf, &options)
    });
    let result = result.map_err(to_py_err)?;
    let out = PyDict::new(py);
    let lines = pyo3::types::PyList::empty(py);
    for line in &result.lines {
        let entry = PyDict::new(py);
        entry.set_item("absorber", line.absorber + 1)?;
        entry.set_item("element", line.element)?;
        entry.set_item("energy_ev", line.energy_ev)?;
        entry.set_item("relative_ev", line.relative_ev)?;
        entry.set_item("strength_xyz", line.strength_xyz)?;
        entry.set_item("strength", line.strength)?;
        entry.set_item("transition_dipole", line.transition_dipole)?;
        entry.set_item("spin", line.spin)?;
        entry.set_item("spin_weight", line.spin_weight)?;
        lines.append(entry)?;
    }
    out.set_item("lines", lines)?;
    out.set_item("spectrum_text", result.export_text())?;
    out.set_item("replication", result.replication)?;
    out.set_item("k_weight", result.folded_k_weight)?;
    out.set_item("scf_cycles", result.scf_cycles)?;
    out.set_item("scc_cycles", result.scc_cycles)?;
    out.set_item("model", crate::nexafs::MODEL)?;
    out.set_item("energy_reference", crate::nexafs::ENERGY_REFERENCE)?;
    out.set_item("fwhm_ev", result.fwhm_ev)?;
    out.set_item("energy_ev", PyArray1::from_vec(py, result.energy_ev))?;
    out.set_item("intensity", PyArray1::from_vec(py, result.intensity))?;
    set_solve_report(
        py,
        Some(&out),
        Some(result.converged),
        Some(result.scf_residual),
        &warnings,
    )?;
    Ok(out)
}

/// Generic valence-only XANES is unavailable. The separate nexafs function
/// supplies a localized core for C, N and O K-edge transitions.
#[pyfunction]
pub(super) fn xanes() -> PyResult<()> {
    Err(to_py_err(crate::xafs::xanes_refusal()))
}

/// EXAFS `χ(k)` from a single-scattering path expansion, and its windowed
/// transform to `R` space.
///
/// There is no `E₀` and no energy axis anywhere in this: the abscissa is `k`.
/// `s02` and `mean_free_path` are REQUIRED INPUTS this model does not
/// compute (a many-body intrinsic-loss factor and an inelastic loss length),
/// and the scattering table is a required input too — supply exactly one of
/// `scattering` (the table TEXT) or `scattering_path` (a file). Either way
/// the table must carry a `# provenance:` line, which is echoed back in
/// `scattering_provenance` and written into `spectrum_text`.
///
/// `sigma_squared` supplies `σ²` per MERGED path in Å². Left out, `σ²` comes
/// from this crate's OWN analytic Hessian at `temperature` — the mean-square
/// RELATIVE displacement projected on each bond, summed over the
/// Eckart-projected genuine modes. It is never defaulted to zero.
///
/// `cell` makes the path enumeration the lattice image sum. The `σ²` of a
/// crystal is a sum over its phonons on the commensurate q grid
/// `qgrid = (n1, n2, n3)`, from one analytic supercell Hessian; a periodic
/// cell takes `qgrid` or `sigma_squared`. Converge `σ²` in the grid.
///
/// Returns a dict: `paths` (list of {distance_angstrom, element, degeneracy,
/// image, sigma_squared_angstrom2}), `debye_waller_source`, `k`, `chi`,
/// `window`, `r`, `chi_r_magnitude`, `chi_r_real`, `chi_r_imaginary`,
/// `k_outside_table`, `scattering_provenance`, `spectrum_text`, `messages`,
/// `warnings`, `converged`, `max_residual`, and `hessian`. The Hessian
/// status is `None` when the caller supplies `sigma_squared` and for the
/// phonons of a cell, whose verdict is in `converged`.
///
/// # Errors
/// A zero `absorber` (indices are 1-based); neither or both of the two
/// scattering arguments; a table without provenance; `cell` together with a
/// solvent, or with neither `sigma_squared` nor `qgrid`; everything
/// [`crate::xafs::exafs_spectrum`] refuses.
#[pyfunction]
#[pyo3(signature = (numbers, positions, absorber, s02, mean_free_path, scattering = None,
    scattering_path = None, sigma_squared = None, cell = None, charge = 0, uhf = 0,
    params = None, path_cutoff = 6.0, path_merge_tolerance = 0.02, k_min = 3.0,
    k_max = 12.0, k_step = 0.05, k_weight = 2, window_taper = 1.0, r_max = 6.0,
    r_step = 0.02, temperature = 300.0, minimum_frequency_cm = 50.0,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None,
    solvent_params = None, response_max_iterations = None, response_tolerance = None, response_accept_residual = None,
    response_divergence_factor = None, response_min_denominator = None,
    response_preconditioner_floor = None, qgrid = None, cpcmx = None, cpcmx_mode = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
pub(super) fn exafs<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    absorber: usize,
    s02: f64,
    mean_free_path: f64,
    scattering: Option<String>,
    scattering_path: Option<String>,
    sigma_squared: Option<Vec<f64>>,
    cell: Option<PyReadonlyArray2<'py, f64>>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    path_cutoff: f64,
    path_merge_tolerance: f64,
    k_min: f64,
    k_max: f64,
    k_step: f64,
    k_weight: u32,
    window_taper: f64,
    r_max: f64,
    r_step: f64,
    temperature: f64,
    minimum_frequency_cm: f64,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    solvent: Option<String>,
    solvent_params: Option<String>,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    response_accept_residual: Option<f64>,
    response_divergence_factor: Option<f64>,
    response_min_denominator: Option<f64>,
    response_preconditioner_floor: Option<f64>,
    qgrid: Option<[usize; 3]>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    // Every argument check first, before a parameter file is opened or an
    // SCF is run: this family's arguments are interdependent, and a refusal
    // that arrives after a Hessian is a refusal after the expensive part.
    if absorber == 0 {
        return Err(PyValueError::new_err("exafs: absorber indices are 1-based"));
    }
    let tables = match (scattering, scattering_path) {
        (Some(_), Some(_)) => {
            return Err(PyValueError::new_err(
                "exafs: pass the scattering table EITHER as text (scattering=) or as a file \
                 (scattering_path=), not both — a caller who passes both has a wrong idea \
                 about which one applies",
            ));
        }
        (None, None) => {
            return Err(PyValueError::new_err(
                "exafs: a scattering table is REQUIRED (scattering= text or \
                 scattering_path= file). The amplitudes |F(k)| and phases phi(k) come from \
                 a relativistic atomic calculation that g-xTB does not perform, and the \
                 table must carry a '# provenance:' line saying where its numbers came from",
            ));
        }
        (Some(text), None) => crate::xafs::ScatteringData::from_text(&text).map_err(to_py_err)?,
        (None, Some(path)) => crate::xafs::ScatteringData::from_path(&path).map_err(to_py_err)?,
    };
    if cell.is_some() && (solvent.is_some() || solvent_params.is_some()) {
        return Err(PyValueError::new_err(
            "exafs: ALPB/CPCM are cluster constructions (Born radii, a solvent-accessible \
             surface), so a periodic cell cannot carry one",
        ));
    }
    // Raised here so an incomplete request never pays for an SCF first.
    crate::xafs::check_phonon_grid(cell.is_some(), sigma_squared.is_some(), qgrid)
        .map_err(to_py_err)?;
    let needs_vibrations = sigma_squared.is_none();
    let options_xafs = crate::xafs::ExafsOptions {
        absorber: absorber - 1,
        s02,
        mean_free_path_angstrom: mean_free_path,
        path_cutoff_angstrom: path_cutoff,
        path_merge_tolerance_angstrom: path_merge_tolerance,
        k_min,
        k_max,
        k_step,
        k_weight,
        window_taper,
        r_max_angstrom: r_max,
        r_step_angstrom: r_step,
        temperature_kelvin: temperature,
        minimum_frequency_cm,
        sigma_squared_angstrom2: sigma_squared,
    };
    let (calculator, molecule, mut options) = match &cell {
        Some(cell) => periodic_setup(
            &numbers,
            &positions,
            cell,
            charge,
            uhf,
            params,
            scf_max_cycles,
            scf_energy_tol,
            scf_density_tol,
            scf_residual_tol,
            mixer,
            etemp,
        )?,
        None => property_setup(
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
            Some("exafs"),
            keep_degenerate_state,
            saddle_check.clone(),
            descend_saddle,
        )?,
    };
    options.include_derivative_buffers = true;
    let solver = response_solver_config(ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: response_accept_residual,
        divergence_factor: response_divergence_factor,
        min_denominator: response_min_denominator,
        preconditioner_floor: response_preconditioner_floor,
    })?;
    let (spectrum, sink) = capture_solver_warnings(|| {
        let phonons = match qgrid {
            Some(grid) => Some(
                crate::phonon::band::phonon_grid_report(&calculator, &molecule, &options, grid)?.0,
            ),
            None => None,
        };
        let hessian = if needs_vibrations && phonons.is_none() {
            Some(crate::hessian::analytic_hessian_report_with_solver(
                &calculator,
                &molecule,
                &options,
                &solver,
            )?)
        } else {
            None
        };
        let vibrations = match (&phonons, &hessian) {
            (Some(report), _) => Some(crate::xafs::Vibrations::Phonons(report)),
            (None, Some(report)) => Some(crate::xafs::Vibrations::Hessian(&report.cartesian)),
            (None, None) => None,
        };
        let spectrum = crate::xafs::exafs_spectrum_from(
            &molecule,
            vibrations,
            &tables,
            &options_xafs,
        )?;
        let text = spectrum.export_text(&options_xafs)?;
        crate::Result::Ok((spectrum, text, hessian, phonons))
    });
    let (spectrum, text, hessian, phonons) = spectrum.map_err(to_py_err)?;
    let out = PyDict::new(py);
    let paths = pyo3::types::PyList::empty(py);
    for path in &spectrum.paths {
        let entry = PyDict::new(py);
        entry.set_item("distance_angstrom", path.distance_angstrom)?;
        entry.set_item("element", path.element)?;
        entry.set_item("degeneracy", path.degeneracy)?;
        entry.set_item("image", path.image.to_vec())?;
        entry.set_item("sigma_squared_angstrom2", path.sigma_squared_angstrom2)?;
        paths.append(entry)?;
    }
    out.set_item("paths", paths)?;
    out.set_item("debye_waller_source", spectrum.debye_waller_source.label())?;
    out.set_item("k", PyArray1::from_vec(py, spectrum.k.clone()))?;
    out.set_item("chi", PyArray1::from_vec(py, spectrum.chi.clone()))?;
    out.set_item("window", PyArray1::from_vec(py, spectrum.window.clone()))?;
    out.set_item("r", PyArray1::from_vec(py, spectrum.r.clone()))?;
    out.set_item(
        "chi_r_magnitude",
        PyArray1::from_vec(py, spectrum.chi_r_magnitude.clone()),
    )?;
    out.set_item(
        "chi_r_real",
        PyArray1::from_vec(py, spectrum.chi_r_real.clone()),
    )?;
    out.set_item(
        "chi_r_imaginary",
        PyArray1::from_vec(py, spectrum.chi_r_imaginary.clone()),
    )?;
    out.set_item("k_outside_table", spectrum.k_outside_table)?;
    out.set_item(
        "scattering_provenance",
        spectrum.scattering_provenance.clone(),
    )?;
    out.set_item("spectrum_text", text)?;
    let (converged, residual, warnings) = if let Some(report) = hessian {
        out.set_item("hessian", hessian_solve_status(py, &report)?)?;
        (
            report.converged,
            Some(report.max_cg_residual),
            merge_warnings(&spectrum.warnings, report.warnings),
        )
    } else {
        out.set_item("hessian", py.None())?;
        match phonons {
            Some(report) => (
                report.converged,
                None,
                merge_warnings(&spectrum.warnings, report.warnings),
            ),
            None => (true, None, spectrum.warnings),
        }
    };
    let warnings = merge_warnings(&warnings, sink);
    set_report_and_solve(py, &out, &spectrum.messages, &warnings, converged, residual)?;
    Ok(out)
}
