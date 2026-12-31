// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! PyO3 extension module: a numpy-only Python interface to the g-xTB
//! single-point calculation (energy, analytic gradient, Mulliken charges,
//! dipole) and the numerical Cartesian Hessian.
//!
//! Build with `maturin develop --release --features python`; the module is
//! importable as `gxtb_rs`. Parameters are read from the directory given per
//! call, or from the `GXTB_PARAMS` environment variable.
//!
//! UNITS: this native extension works exclusively in ATOMIC UNITS. Positions
//! are Bohr; energies Hartree; gradients Hartree/Bohr; the dipole e*Bohr; the
//! Hessian Hartree/Bohr**2. The Angstrom / eV conversions live in the ASE
//! calculator wrapper (`python/gxtb_ase.py`), NOT here.
//!
//! ## The response-solver keywords
//!
//! Every entry point that runs a CPSCF / CPHF / UCPHF linear response takes
//! the SIX design §2.2 solver controls as optional keywords. Omitting one keeps
//! its default BIT-FOR-BIT (`response_solver_config` writes only the fields the
//! caller passed), so the default molecular path is unaffected by their
//! existence:
//!
//! | keyword | default | what it guards |
//! |---|---|---|
//! | `response_max_iterations` | 500 | the CG iteration cap |
//! | `response_tolerance` | 1e-10 | the CG stop: `‖r‖/‖b‖ < tolerance` |
//! | `response_accept_residual` | 1e-6 | the largest relative residual a caller will USE rather than refuse |
//! | `response_divergence_factor` | 1e6 | the non-SPD / divergence guard (CG on a non-SPD operator diverges rather than stalls) |
//! | `response_min_denominator` | 1e-3 Eh | the degeneracy screen on `\|ε_m − ε_n\|` — metals and accidental crossings are refused, not solved badly |
//! | `response_preconditioner_floor` | 1e-10 Eh | the Jacobi floor in `z = r / max(\|Δε\|, floor)`, and the propagator's degenerate-pair cutoff |
//!
//! An `accept_residual` TIGHTER than `tolerance` would refuse every converged
//! solve and is rejected by
//! [`crate::response::ResponseSolverConfig::validate`], which is what the
//! Python surface raises as a `ValueError`. Lowering the cap is how design §2.2's
//! convergence-report policy is exercised from Python: at
//! `response_max_iterations=1` the result is still returned, `converged` is
//! `False`, and every `WARNING [cpscf]` line reaches `warnings` and the Python
//! warning channel. A capped or loosened solve is a deliberately wrong number.

mod floquet;
use floquet::{floquet_branch_overlap, floquet_dynamics, floquet_geometry, floquet_multitone, floquet_scc, floquet_spectrum, floquet_surface_direction};
mod virtual_orbitals;
use virtual_orbitals::{
    extended_energy_gradient, extended_energy_hessian, extended_excitations, ionic_attachment_excitations, ionic_energy_gradient, ionic_energy_hessian,
    ionic_parent_excitations, ionic_mcd_curie, ionic_spin_orbit_excitations,
    ionic_two_component_excitations, ionic_virtual_orbitals,
};
mod xray;
#[path = "python/vibronic_absorption.rs"]
mod absorption;
use absorption::vibronic_absorption;
mod generalized_ks;
use generalized_ks::{gks, gks_orbital_magnetization};
mod restricted_open;
use restricted_open::roks;
mod hall;
mod magnetic_gamma;
mod molecular_curie;
mod periodic_direct_nmr;
use hall::hall_conductivity;
#[path = "python/response_diagnostic.rs"]
mod diagnostics_surface;

/// Evaluate a response diagnostic from a TOML request in atomic units.
#[pyfunction]
fn response_diagnostic(py: Python<'_>, request: &str) -> PyResult<Py<PyAny>> {
    diagnostics_surface::response_diagnostic(py, request)
}

/// Bulk valence converse-NMR shielding tensors in ppm, per primitive-cell atom.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, *, kpoints = None, real_cutoff_bohr = None,
    reciprocal_cutoff_inverse_bohr = None, charge = 0, uhf = 0, params = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, response_max_iterations = None,
    response_tolerance = None, response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None))]
#[allow(clippy::too_many_arguments)]
fn converse_nmr_shieldings<'py>(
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
    let (calc, molecule, scf) = periodic_setup(
        &numbers, &positions, &cell, charge, uhf, params,
        scf_max_cycles, scf_energy_tol, scf_density_tol, scf_residual_tol, mixer, etemp,
    )?;
    let mut options = crate::magnetic::periodic::ConverseNmrOptions::default();
    options.real_cutoff = real_cutoff_bohr.unwrap_or(options.real_cutoff);
    options.reciprocal_cutoff = reciprocal_cutoff_inverse_bohr.unwrap_or(options.reciprocal_cutoff);
    options.solver = response_solver_config(ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: response_accept_residual,
        divergence_factor: response_divergence_factor,
        min_denominator: response_min_denominator,
        preconditioner_floor: response_preconditioner_floor,
    })?;
    diagnostics_surface::finish_diagnostic(py, || {
        crate::response::diagnostic::periodic_converse_nmr(
            &calc, &molecule, scf, kpoints.unwrap_or([1; 3]), &options,
        )
    })
}
use xray::{exafs, nexafs, xanes};

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::calculator::{GxtbCalculator, OrbitalAnalysis, OrbitalSet};
use crate::hessian::{
    HessianMethod, HessianOptions, analytic_hessian_report_with_solver,
    numerical_hessian_report,
};
use crate::integrals::GeneratedScfOptions;
use crate::molecule::{Atom, Molecule};
use crate::parameters::ParameterSource;

/// Map a crate error onto the Python exception its DOCUMENTATION promises.
///
/// A typed roadmap deferral is a different thing from a bad argument, and the
/// docstrings, `docs/interfaces.md` and the parity tests have all said so for some
/// time ("raises `NotImplementedError` naming the Cotton-Mouton mixed pair"). Until this, every
/// variant came through as `ValueError`, so a caller who wrote
/// `except NotImplementedError` to branch on "this model cannot do that"
/// caught nothing — and the surface-parity tests that assert the promised type
/// (`test_cotton_mouton_parity`, `test_td_ecd_giao_parity`, …) failed against
/// the very behaviour they document. `NotImplemented` now raises
/// `NotImplementedError`; everything else keeps `ValueError`.
fn to_py_err(err: crate::error::GxtbError) -> PyErr {
    match err {
        crate::error::GxtbError::NotImplemented { .. } => {
            pyo3::exceptions::PyNotImplementedError::new_err(err.to_string())
        }
        other => PyValueError::new_err(other.to_string()),
    }
}

/// design §2.2 convergence-report policy, on the Python surface.
///
/// The policy is that an unconverged linear-response solve is RETURNED (a
/// refusal would throw away a result the caller may still want) but is never
/// SILENT. On the Rust side that is `…::converged` plus the `WARNING [cpscf]`
/// lines carried in the result and pushed to
/// [`crate::diagnostics::warning_sink`]. Until now neither reached Python:
/// `polarizability` returned `{tensor, isotropic}` and nothing else, and
/// `hessian`/`frequencies` return a bare array with nowhere to put a flag —
/// so a capped or stalled CPHF came back through this module looking exactly
/// like a converged one.
///
/// This helper closes that on BOTH channels, because either alone is
/// escapable:
///
/// * **structured** — `converged` (bool), `max_residual` (float or None) and
///   `warnings` (list of str) on the returned dict, for a caller that checks.
///   Merged, never overwritten: the feature entry points already carry a
///   `ReportLog`'s `warnings`, and a solver line must join that list rather
///   than replace it. `converged` is ANDed with any flag already set.
/// * **unmissable** — every line is also raised as a real Python
///   `UserWarning` through the `warnings` module, so a caller that reads only
///   `result["tensor"]` — or an array-returning entry point that has no dict
///   at all — still sees it. `python -W error` turns it into an exception.
///
/// `out = None` is the array-returning case (`hessian`, `frequencies`): only
/// the Python warning is available there, and it is issued.
///
/// `converged = None` means THIS ENTRY POINT CANNOT CERTIFY CONVERGENCE, and
/// the key is set to Python `None` rather than to `True`. That distinction is
/// the whole point. The sink capture is THREAD-LOCAL, and several stencils
/// (the VPT2 cubic field, the displaced-polarizability Raman fallback) run
/// their solves on rayon workers, whose emissions the calling thread's capture
/// never sees — so "no line was captured" is NOT evidence of convergence
/// there, and reporting `True` from it would be exactly the silent
/// unconverged result design §2.2 forbids. Where the library result type carries
/// a real flag it is passed here and is authoritative.
fn set_solve_report(
    py: Python<'_>,
    out: Option<&Bound<'_, PyDict>>,
    converged: Option<bool>,
    max_residual: Option<f64>,
    warnings: &[String],
) -> PyResult<()> {
    if let Some(out) = out {
        let mut merged: Vec<String> = match out.get_item("warnings")? {
            Some(existing) => existing.extract().unwrap_or_default(),
            None => Vec::new(),
        };
        for line in warnings {
            if !merged.iter().any(|seen| seen == line) {
                merged.push(line.clone());
            }
        }
        match converged {
            Some(flag) => {
                let already = match out.get_item("converged")? {
                    Some(existing) => existing.extract::<bool>().unwrap_or(true),
                    None => true,
                };
                out.set_item("converged", flag && already)?;
            }
            // Do not overwrite a flag a previous (authoritative) call set.
            None if out.get_item("converged")?.is_none() => {
                out.set_item("converged", py.None())?;
            }
            None => {}
        }
        out.set_item("max_residual", max_residual)?;
        out.set_item("warnings", merged)?;
    }
    if !warnings.is_empty() {
        let module = py.import("warnings")?;
        for line in warnings {
            module.call_method1("warn", (line.as_str(),))?;
        }
    }
    Ok(())
}

/// Run `compute` with this thread's `WARNING [cpscf]` lines buffered.
///
/// The response solvers push their lines to the warning sink on the
/// ASSEMBLING thread (the rayon parallelism is inside the individual solves,
/// and every report is emitted after the join), so a capture on this thread
/// sees them all. Entry points whose library result type carries `converged`
/// use that as the authority and merge these lines in; the ones that return a
/// bare matrix have nothing else, and `converged` is then "no line was
/// emitted".
fn capture_solver_warnings<T>(compute: impl FnOnce() -> T) -> (T, Vec<String>) {
    crate::diagnostics::warning_sink::capture(compute)
}

/// Resolve an optional ALPB solvation request onto the options.
///
/// `solvent` names a shipped solvent; `solvent_params` points at a custom
/// parameter TSV. They are alternatives, and asking for both is a mistake
/// worth refusing rather than resolving by precedence — a caller who passes
/// both has a wrong idea about which one applies.
/// `cpcmx=` — CPCM-X implicit solvation: a solvent name selects the full model
/// (conductor core + COSMO-RS restoring free energy + SMD/CDS + constants),
/// `eps:VALUE` the plain CPCM core; `cpcmx_mode=` is `scf` (default, the
/// variational variant), `post-scf` (the reference method) or
/// `electrostatic`, exactly as the CLI's `--cpcmx`/`--cpcmx-mode`. Mutually
/// exclusive with `solvent=`/`solvent_params=`, as `--cpcmx` is with `--alpb`.
fn apply_cpcmx(
    options: &mut GeneratedScfOptions,
    params_dir: &ParameterSource,
    cpcmx: Option<&str>,
    mode: Option<&str>,
) -> PyResult<()> {
    let Some(spec) = cpcmx else {
        if mode.is_some() {
            return Err(PyValueError::new_err("cpcmx_mode requires cpcmx"));
        }
        return Ok(());
    };
    if options.solvation.is_some() {
        return Err(PyValueError::new_err(
            "cpcmx= and solvent=/solvent_params= select different solvation models; pick one",
        ));
    }
    let request = crate::solvation::SolvationRequest::cpcmx_from_spec(params_dir, spec, mode)
        .map_err(to_py_err)?;
    options.solvation = Some(request);
    Ok(())
}

/// `nn_model=` — load a GXNN checkpoint. When no gradient is requested the
/// shifts are simply installed on the options (energy-only path). When a
/// gradient IS requested the caller must use the CONSISTENT path
/// (`crate::nn::consistent_calculate`), which corrects the assembly gradient
/// by the `(dE/dΔp)(dΔp/dR)` chain — so this helper returns the loaded model
/// for that purpose instead of installing anything.
///
/// `elements` are the atomic numbers of the structure. A model that was not
/// trained on one of them says so with a `UserWarning`.
fn load_nn_model(nn_model: Option<&str>, elements: &[u8]) -> PyResult<Option<crate::nn::NnModel>> {
    let Some(path) = nn_model else {
        return Ok(None);
    };
    let model = crate::nn::load_model(path).map_err(to_py_err)?;
    if let Some(warning) = crate::nn::coverage_warning(&model, elements) {
        warn_user(&format!("nn_model: {warning}"))?;
    }
    Ok(Some(model))
}

fn warn_user(line: &str) -> PyResult<()> {
    Python::attach(|py| py.import("warnings")?.call_method1("warn", (line,)).map(drop))
}

/// The warnings of `function` when no test compares its values with a model in
/// this setting ([`crate::nn::unverified`]).
fn warn_unverified(
    function: &str,
    nn_model: Option<&str>,
    options: &GeneratedScfOptions,
) -> PyResult<()> {
    if nn_model.is_some() {
        let environment = options.solvation.is_some() || options.electric_field.is_some();
        for line in crate::nn::unverified::warnings_of_function(function, environment) {
            warn_user(&line)?;
        }
    }
    Ok(())
}

/// The atomic numbers of `numbers=`. One that is no element is refused where
/// the structure is built.
fn elements_of(numbers: &PyReadonlyArray1<'_, i64>) -> Vec<u8> {
    let numbers = numbers.as_array();
    numbers
        .iter()
        .filter_map(|&z| u8::try_from(z).ok())
        .collect()
}

/// The stress of a cell on the surface being computed: the analytic one (or
/// its open-shell fallback) of g-xTB, or that of the NN-xTB energy.
fn periodic_stress_of(
    calculator: &GxtbCalculator,
    model: Option<&crate::nn::NnModel>,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    strain_step: f64,
) -> crate::error::Result<[[f64; 3]; 3]> {
    match model {
        Some(model) => crate::nn::consistent_periodic_stress(
            calculator,
            model,
            molecule,
            options,
            strain_step,
        ),
        None => crate::calculator::periodic_stress(calculator, molecule, options, strain_step),
    }
}

fn apply_solvation(
    options: &mut GeneratedScfOptions,
    params_dir: &ParameterSource,
    solvent: Option<&str>,
    solvent_params: Option<&str>,
) -> PyResult<()> {
    match (solvent, solvent_params) {
        (Some(_), Some(_)) => Err(PyValueError::new_err(
            "solvent= and solvent_params= are alternatives: name a shipped solvent OR give \
             your own parameter file, not both",
        )),
        (Some(name), None) => {
            options.solvation = Some(
                crate::solvation::SolvationRequest::from_solvent_name(params_dir, name)
                    .map_err(to_py_err)?,
            );
            Ok(())
        }
        (None, Some(path)) => {
            options.solvation = Some(
                crate::solvation::SolvationRequest::from_parameter_file(params_dir, path)
                    .map_err(to_py_err)?,
            );
            Ok(())
        }
        (None, None) => Ok(()),
    }
}

/// Apply the optional SCC convergence controls onto a fresh
/// [`GeneratedScfOptions`]. Defaults (when the kwargs are `None`) are the
/// official-compliant `GeneratedScfOptions` values; each argument overrides a
/// single knob. Mirrors the CLI `--scf-*` flags exactly.
fn apply_scf_conditions(
    options: &mut GeneratedScfOptions,
    max_cycles: Option<usize>,
    energy_tol: Option<f64>,
    density_tol: Option<f64>,
    residual_tol: Option<f64>,
    mixer: Option<&str>,
    etemp: Option<f64>,
) -> PyResult<()> {
    // KELVIN at this boundary, HARTREE inside — the same single conversion
    // point the CLI's --etemp uses. Mixing the two is wrong by five orders of
    // magnitude and produces a converged, plausible number.
    if let Some(kelvin) = etemp {
        if !kelvin.is_finite() || kelvin < 0.0 {
            return Err(PyValueError::new_err(format!(
                "etemp must be a non-negative temperature in Kelvin, got {kelvin}"
            )));
        }
        options.scf.electronic_kt = Some(kelvin * crate::scf::KT_PER_KELVIN);
    }
    if let Some(name) = mixer {
        options.scf.mixer = Some(crate::accel::MixerKind::parse(name).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown mixer '{name}' (expected 'hybrid', 'legacy', 'cdiis', 'adiis', 'gdm', \
                 'soscf', 'adiis-cdiis-soscf' or 'adiis-gdm')"
            ))
        })?);
    }
    if let Some(value) = max_cycles {
        options.scf.max_cycles = value;
    }
    if let Some(value) = energy_tol {
        options.scf.energy_tolerance = value;
    }
    if let Some(value) = density_tol {
        options.scf.density_tolerance = value;
    }
    if let Some(value) = residual_tol {
        options.scf.residual_tolerance = value;
    }
    Ok(())
}

/// Convert one [`OrbitalSet`] (a restricted set or one spin channel) to a
/// Python dict. ATOMIC UNITS (orbital energies in Hartree); the ASE wrapper
/// converts to eV.
fn orbital_set_to_dict<'py>(py: Python<'py>, set: &OrbitalSet) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("energies", PyArray1::from_vec(py, set.energies.clone()))?;
    let (nao, nmo) = (set.coefficients.nrows(), set.coefficients.ncols());
    let rows: Vec<Vec<f64>> = (0..nao)
        .map(|r| (0..nmo).map(|c| set.coefficients[(r, c)]).collect())
        .collect();
    let coefficients =
        PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))?;
    out.set_item("coefficients", coefficients)?;
    out.set_item(
        "occupations",
        PyArray1::from_vec(py, set.occupations.clone()),
    )?;
    out.set_item("homo", set.homo)?;
    out.set_item("lumo", set.lumo)?;
    out.set_item("homo_energy", set.homo_energy())?;
    out.set_item("lumo_energy", set.lumo_energy())?;
    out.set_item("homo_lumo_gap", set.homo_lumo_gap())?;
    Ok(out)
}

/// Convert a full [`OrbitalAnalysis`] (restricted, or alpha/beta for open
/// shell) to a Python dict with `restricted`/`alpha`/`beta` sub-dicts (each
/// `None` when the channel is absent) plus the overall `homo_lumo_gap`.
fn orbital_analysis_to_dict<'py>(
    py: Python<'py>,
    analysis: &OrbitalAnalysis,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    match &analysis.restricted {
        Some(set) => out.set_item("restricted", orbital_set_to_dict(py, set)?)?,
        None => out.set_item("restricted", py.None())?,
    }
    match &analysis.alpha {
        Some(set) => out.set_item("alpha", orbital_set_to_dict(py, set)?)?,
        None => out.set_item("alpha", py.None())?,
    }
    match &analysis.beta {
        Some(set) => out.set_item("beta", orbital_set_to_dict(py, set)?)?,
        None => out.set_item("beta", py.None())?,
    }
    out.set_item("homo_lumo_gap", analysis.homo_lumo_gap())?;
    Ok(out)
}

/// Select custom parameters or the verified standard data compiled into the library.
fn resolve_params(params: Option<String>) -> PyResult<ParameterSource> {
    ParameterSource::resolve(params.as_deref().map(std::path::Path::new)).map_err(to_py_err)
}

/// Build the atom list from numpy arrays. Positions are taken to be BOHR (this
/// native extension is atomic-units only); no unit conversion is applied.
fn build_atoms(
    numbers: &PyReadonlyArray1<'_, i64>,
    positions: &PyReadonlyArray2<'_, f64>,
) -> PyResult<Vec<Atom>> {
    let numbers = numbers.as_array();
    let positions = positions.as_array();
    let nat = numbers.len();
    if positions.shape() != [nat, 3] {
        return Err(PyValueError::new_err(format!(
            "positions must have shape ({nat}, 3), got {:?}",
            positions.shape()
        )));
    }
    let mut atoms = Vec::with_capacity(nat);
    for i in 0..nat {
        let z = numbers[i];
        if !(1..=103).contains(&z) {
            return Err(PyValueError::new_err(format!(
                "unsupported atomic number {z} at index {i}"
            )));
        }
        atoms.push(Atom {
            atomic_number: z as u8,
            position: [positions[[i, 0]], positions[[i, 1]], positions[[i, 2]]],
        });
    }
    Ok(atoms)
}

/// Single-point g-xTB calculation. ATOMIC UNITS throughout.
///
/// Arguments:
///   numbers   -- (N,) integer atomic numbers
///   positions -- (N, 3) Cartesian coordinates in BOHR
///   charge    -- total molecular charge (default 0)
///   uhf       -- number of unpaired electrons (default 0)
///   params    -- parameter directory (default: GXTB_PARAMS or installed
///                package assets, independently of the working directory)
///   gradient  -- also compute the analytic gradient (default False; the
///                expensive derivative buffers are built only when requested)
///   efield    -- optional uniform external electric field [Ex, Ey, Ez] in
///                atomic units (Hartree/(e*Bohr))
///   orbitals  -- also return the SCC electronic state (MO energies, MO
///                coefficients, occupations, HOMO/LUMO/gap) (default False)
///   scf_max_cycles   -- override the SCC max iteration count (default: the
///                       official-compliant value)
///   scf_energy_tol   -- override the SCC energy convergence tolerance (Eh)
///   scf_density_tol  -- override the SCC density convergence tolerance
///   scf_residual_tol -- override the SCC Fock-residual convergence tolerance
///
/// Returns a dict with:
///   energy   -- total energy in Hartree
///   gradient -- (N, 3) dE/dR in Hartree/Bohr (None when gradient=False)
///   charges  -- (N,) converged Mulliken atomic charges (e)
///   dipole   -- (3,) molecular dipole moment in atomic units (e*Bohr)
///   energy_breakdown -- dict of every energy term in Hartree
///   orbitals -- None (default), or a dict with `restricted`/`alpha`/`beta`
///               sub-dicts (each `energies` (nmo,) in Hartree, `coefficients`
///               (nao, nmo), `occupations` (nmo,), `homo`/`lumo` indices,
///               `homo_energy`/`lumo_energy`/`homo_lumo_gap` in Hartree) and an
///               overall `homo_lumo_gap`. The `occupations` are the filling
///               THIS run used: at a finite `etemp` they are the Fermi
///               occupations, FRACTIONAL near the gap, and identical to the
///               CLI's `--orbitals` column
///   warnings -- the orbital report's diagnostic lines (empty on the normal
///               path); also raised as Python `UserWarning`s
///   converged -- always None here: this entry point runs no iterative
///               response solve, and an unconverged SCF is already a hard
///               error, so there is no boolean it can honestly certify
///   max_residual -- None, for the same reason
/// `unrestricted=True` runs the UNRESTRICTED SCF on a closed-shell singlet
/// (`Na = Nb = N/2`). Restricted is the default and stays bit-identical; the
/// keyword is what lets a singlet reach a lower UHF solution (see
/// `gxtb_rs.stability`). It is REFUSED with a multiplicity other than 1, with
/// an odd electron count and with a k-point grid, and it is carried only by
/// this entry point: the derived-property functions build their own restricted
/// reference.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None, gradient = false, efield = None, orbitals = false, scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, unrestricted = false, solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, nn_model = None, stabilize = false, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn calculate<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    gradient: bool,
    efield: Option<[f64; 3]>,
    orbitals: bool,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    unrestricted: bool,
    solvent: Option<String>,
    solvent_params: Option<String>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    nn_model: Option<String>,
    stabilize: bool,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let atoms = build_atoms(&numbers, &positions)?;
    let params_dir = resolve_params(params)?;

    let store = params_dir.load().map_err(to_py_err)?;
    let molecule =
        Molecule::with_charge_and_multiplicity(atoms, charge, uhf + 1).map_err(to_py_err)?;
    let calculator = GxtbCalculator::new(store);

    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = gradient;
    options.electric_field = efield;
    // The UHF loop on a multiplicity-1 closed-shell molecule (the
    // broken-symmetry M_s = 0 basin). Restricted is the default, so an
    // existing call is arithmetically untouched; `validate_options` refuses
    // it with any other multiplicity, with an odd electron count and with a
    // k-point grid.
    options.force_unrestricted = unrestricted;
    apply_scf_conditions(
        &mut options,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer.as_deref(),
        etemp,
    )?;
    options.settle_degenerate_shell = !keep_degenerate_state;
    apply_saddle_options(&mut options, saddle_check.as_deref(), descend_saddle)?;
    apply_solvation(
        &mut options,
        &params_dir,
        solvent.as_deref(),
        solvent_params.as_deref(),
    )?;
    apply_cpcmx(
        &mut options,
        &params_dir,
        cpcmx.as_deref(),
        cpcmx_mode.as_deref(),
    )?;
    // Read the two orbital-report inputs BEFORE `options` is moved into either
    // solver branch: the report has to be built at THIS run's own electronic
    // temperature and against THIS run's own SCF density tolerance, and
    // reconstructing them afterwards from the defaults is exactly how a
    // Fermi-smeared run got an aufbau occupation column.
    // `stabilize=True` (the CLI's --stab-follow): follow the reference's
    // instabilities FIRST and compute everything this call returns on the
    // stabilized reference (its densities are the SCF warm start, with the
    // forced UHF of a closed shell that descended into broken symmetry).
    let mut stability: Option<crate::response::stability::StabilizeReport> = None;
    if stabilize {
        let (report, stabilized) = crate::response::stability::stabilize(
            &calculator,
            &molecule,
            &options,
            &crate::response::stability::StabilizeOptions::default(),
        )
        .map_err(to_py_err)?;
        if let Some(follow) = crate::response::stability::options_for_stabilized_reference(
            &molecule,
            &options,
            &report,
            &stabilized,
        )
        .map_err(to_py_err)?
        {
            options = follow;
        }
        stability = Some(report);
    }
    let stability_items = |out: &Bound<'py, PyDict>| -> PyResult<()> {
        match &stability {
            Some(report) => {
                out.set_item("stability_descents", report.descents.len())?;
                out.set_item("stabilized", report.stabilized)?;
                out.set_item("stability_warnings", report.warnings.clone())?;
            }
            None => {
                out.set_item("stability_descents", py.None())?;
                out.set_item("stabilized", py.None())?;
                out.set_item("stability_warnings", py.None())?;
            }
        }
        Ok(())
    };
    let orbital_kt = options.resolved_electronic_kt();
    let orbital_density_tolerance = options.scf.density_tolerance;
    let loaded_model = load_nn_model(nn_model.as_deref(), &elements_of(&numbers))?;
    // Under a model with a gradient request, the CONSISTENT path replaces the
    // whole pipeline: its gradient carries the (dE/dΔp)(dΔp/dR) chain, so what
    // Python receives integrates the energy it receives. Cost: 2×(shift slots)
    // extra SCF solves; noted in the result as nn_force_mode.
    if let (Some(model), true) = (loaded_model.as_ref(), gradient) {
        let (result, state, _shifts, largest) =
            crate::nn::consistent_calculate(&calculator, model, &molecule, options)
                .map_err(to_py_err)?;
        // KEY-PARITY INVARIANT with the normal branch below: the Python
        // wrapper (`gxtb_native.single_point`) indexes `energy_breakdown` and
        // `orbitals` unconditionally and expects numpy arrays for
        // gradient/charges/dipole — a branch that sets fewer keys or plain
        // lists crashes every NN force call with a KeyError. Any key added to
        // one branch must be added to both.
        //
        // The REPORT route, not `ElectronicState::orbital_analysis`: see the
        // note on `orbital_kt` above and the identical block in the normal
        // branch below.
        let orbital_report = if orbitals {
            Some(
                crate::output::orbitals::orbital_report_for_run(
                    &state.electronic_state,
                    orbital_kt,
                    orbital_density_tolerance,
                )
                .map_err(to_py_err)?,
            )
        } else {
            None
        };
        let out = PyDict::new(py);
        stability_items(&out)?;
        out.set_item("energy", result.energy.total())?;
        out.set_item("free_energy", result.energy.free_energy())?;
        out.set_item("electronic_entropy", result.energy.electronic_entropy)?;
        out.set_item("nn_force_mode", "consistent")?;
        out.set_item("nn_force_correction_max", largest)?;
        let rows: Vec<Vec<f64>> = result.gradient.iter().map(|g| g.to_vec()).collect();
        let grad =
            PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))?;
        out.set_item("gradient", grad)?;
        match &state.electronic_state.atomic_charges {
            Some(values) => {
                out.set_item("charges", PyArray1::from_vec(py, values.clone()))?;
            }
            None => out.set_item("charges", py.None())?,
        }
        match result.dipole {
            // MOLECULAR only: `Sum q_A r_A` is the position operator, which
            // under PBC is `i d/dk`. See `CalculationResult::dipole`.
            Some(dipole) => out.set_item("dipole", PyArray1::from_vec(py, dipole.to_vec()))?,
            None => out.set_item("dipole", py.None())?,
        }
        let breakdown = PyDict::new(py);
        for (label, value) in result.energy.components() {
            breakdown.set_item(label, value)?;
        }
        out.set_item("energy_breakdown", breakdown)?;
        match &orbital_report {
            Some(report) => {
                out.set_item("orbitals", orbital_analysis_to_dict(py, &report.analysis)?)?
            }
            None => out.set_item("orbitals", py.None())?,
        }
        // design §11c: the report's verdict must reach Python, not only the CLI.
        // A filling that does not reproduce the SCF density is a WARNING, never
        // an error, here — a loosely converged energy run must still return its
        // energy — but it may not be SILENT.
        let orbital_warnings: &[String] = match &orbital_report {
            Some(report) => &report.warnings,
            None => &[],
        };
        set_solve_report(py, Some(&out), None, None, orbital_warnings)?;
        return Ok(out);
    }
    if let Some(model) = loaded_model.as_ref() {
        crate::nn::install_shifts(model, &molecule, &mut options).map_err(to_py_err)?;
    }
    // design §12 (response caching and streaming (iv)), decision: the state below feeds only the
    // charges and the orbital report, so an eligible molecular gradient takes
    // the streamed route (same energy, gradient within 1e-12 relative).
    if crate::calculator::streams_by_default(&molecule, &options) {
        options.derivative_streaming = true;
    }
    let (result, generated) = calculator
        .calculate_with_generated_state(&molecule, options)
        .map_err(to_py_err)?;
    let charges = generated.electronic_state.atomic_charges.clone();
    // `ElectronicState::orbital_analysis()` fills an AUFBAU occupation column
    // whatever the electronic temperature: on a Fermi-smeared run that column
    // carries the right electron count (to ~1e-14) while describing a DIFFERENT
    // density than the one the SCF converged, which is why no count check ever
    // caught it. `orbital_report_for_run` refills at the run's OWN kt and judges
    // the column against the run's OWN SCF density tolerance — the same route
    // the CLI (`--orbitals`) and `write_molden` take, so the three surfaces
    // return the same occupations.
    let orbital_report = if orbitals {
        Some(
            crate::output::orbitals::orbital_report_for_run(
                &generated.electronic_state,
                orbital_kt,
                orbital_density_tolerance,
            )
            .map_err(to_py_err)?,
        )
    } else {
        None
    };
    let out = PyDict::new(py);
    stability_items(&out)?;
    out.set_item("energy", result.energy.total())?;
    // The Mermin free energy A = E - T*S_el. Equal to `energy` at the
    // default kt = 0, and the variational quantity (hence the one whose
    // gradient is the force) at any finite electronic temperature. ASE
    // exposes exactly this distinction as force_consistent=True.
    out.set_item("free_energy", result.energy.free_energy())?;
    out.set_item("electronic_entropy", result.energy.electronic_entropy)?;
    if gradient {
        let rows: Vec<Vec<f64>> = result.gradient.iter().map(|g| g.to_vec()).collect();
        let grad =
            PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))?;
        out.set_item("gradient", grad)?;
    } else {
        out.set_item("gradient", py.None())?;
    }
    match charges {
        Some(values) => {
            out.set_item("charges", PyArray1::from_vec(py, values))?;
        }
        None => out.set_item("charges", py.None())?,
    }
    match result.dipole {
        // MOLECULAR only: `Sum q_A r_A` is the position operator, which under
        // PBC is `i d/dk`. See `CalculationResult::dipole`.
        Some(dipole) => out.set_item("dipole", PyArray1::from_vec(py, dipole.to_vec()))?,
        None => out.set_item("dipole", py.None())?,
    }
    let breakdown = PyDict::new(py);
    for (label, value) in result.energy.components() {
        breakdown.set_item(label, value)?;
    }
    out.set_item("energy_breakdown", breakdown)?;
    match &orbital_report {
        Some(report) => {
            out.set_item("orbitals", orbital_analysis_to_dict(py, &report.analysis)?)?
        }
        None => out.set_item("orbitals", py.None())?,
    }
    // Same as the NN branch above: the orbital report's verdict is a warning,
    // and it reaches Python through both `set_solve_report` channels (the
    // `warnings` key and a real `UserWarning`). `converged` is None — this
    // entry point runs no iterative response solve, and the SCF's own
    // non-convergence is already a hard error, so there is no boolean it can
    // honestly certify.
    let orbital_warnings: &[String] = match &orbital_report {
        Some(report) => &report.warnings,
        None => &[],
    };
    set_solve_report(py, Some(&out), None, None, orbital_warnings)?;
    Ok(out)
}

/// Periodic (3D BvK) single-point g-xTB calculation. ATOMIC UNITS.
///
/// NO official oracle exists for periodic g-xTB (the reference code is
/// molecular-only); this path is validated by internal machine-precision
/// gates (Madelung, supercell invariance, FD forces/stress, k-folding —
/// `src/periodic/THEORY.md`).
///
/// Arguments:
///   numbers   -- (N,) integer atomic numbers
///   positions -- (N, 3) Cartesian coordinates in BOHR
///   cell      -- (3, 3) lattice ROW vectors in BOHR (ASE convention)
///   charge    -- total charge of the cell (default 0)
///   uhf       -- unpaired electrons per primitive cell, ferromagnetic between
///                the cells of a k-point supercell
///   params    -- parameter directory (default: GXTB_PARAMS or installed
///                package assets, independently of the working directory)
///   gradient  -- also compute the analytic forces (default False)
///   stress    -- also compute the stress tensor ANALYTICALLY (single SCF +
///                per-term strain virials; FD fallback only for open-shell
///                partial exchange; default False)
///   kpoints   -- optional Γ-centered [n1, n2, n3] grid. The k-SCF is the
///                BvK supercell engine: the cell is replicated n1*n2*n3
///                times and ALL returned quantities (energy, gradient,
///                charges, cell) refer to that SUPERCELL; `energy_per_cell`
///                divides by the replica count.
///   strain_step -- strain step for the FD stress FALLBACK (open-shell
///                  partial exchange only; ignored on the analytic path; default 1e-4)
///   pbc       -- optional per-axis periodicity `[bool; 3]` of the three
///                lattice vectors (None = the 3D bulk). `[T, T, F]` is a
///                slab, `[T, F, F]` a chain: every real-space lattice sum
///                images only the periodic axes (exact), the electrostatics
///                stays on the 3D Ewald sum over the padded cell and is
///                GATED after the SCF (`periodic::reduced`) — a charged
///                cell, a chain with a dipole across it, or a vacuum too
///                thin for the replica bound to fall under 1e-6 Eh/cell all
///                raise. A slab carries its dipole term and may be polar. `[F, F, F]` is refused (that is `calculate`).
///   nn_model  -- optional GXNN checkpoint: the NN-xTB energy, with forces
///                and stress of that energy (the parameter shifts move with
///                the atoms and the cell)
///
/// Returns a dict: energy, energy_per_cell, cells, nn_force_correction_max
/// (the largest component the moving shifts add to the gradient, or None), gradient ((N',3) or
/// None), stress ((3,3) Eh/bohr^3 or None), charges, cell ((3,3) bohr of
/// the actual — possibly replicated — cell), pbc (the per-axis mask
/// computed), vacuum_potential_step (Eh/e, the electrostatic potential on the
/// far side of a slab along its vacuum vector minus that on the near side;
/// None unless a slab), energy_breakdown.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, charge = 0, uhf = 0, params = None, gradient = false, stress = false, kpoints = None, strain_step = 1.0e-4, scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, pbc = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn periodic_calculate<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    gradient: bool,
    stress: bool,
    kpoints: Option<[usize; 3]>,
    strain_step: f64,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    pbc: Option<[bool; 3]>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let atoms = build_atoms(&numbers, &positions)?;
    let params_dir = resolve_params(params)?;
    let cell_view = cell.as_array();
    if cell_view.shape() != [3, 3] {
        return Err(PyValueError::new_err(format!(
            "cell must have shape (3, 3), got {:?}",
            cell_view.shape()
        )));
    }
    let mut vectors = [[0.0; 3]; 3];
    for (row, out) in vectors.iter_mut().enumerate() {
        for (axis, value) in out.iter_mut().enumerate() {
            *value = cell_view[[row, axis]];
        }
    }
    let lattice = match pbc {
        None => crate::periodic::Lattice::new(vectors).map_err(to_py_err)?,
        Some(mask) => {
            // `[F, F, F]` is refused by `Periodicity::new` (a molecule — use
            // `calculate`); `[T, T, T]` is the bulk, bit-identical to `None`.
            let periodicity = crate::molecule::Periodicity::new(mask).map_err(to_py_err)?;
            crate::periodic::Lattice::with_periodicity(vectors, periodicity).map_err(to_py_err)?
        }
    };

    let mut molecule = Molecule::with_charge_and_multiplicity(atoms, charge, uhf + 1)
        .map_err(to_py_err)?
        .with_cell(lattice);
    let mut cells = 1usize;
    if let Some(grid) = kpoints {
        if grid.contains(&0) {
            return Err(PyValueError::new_err(
                "kpoints entries must be at least 1".to_string(),
            ));
        }
        if grid != [1, 1, 1] {
            molecule = crate::periodic::supercell(&molecule, grid).map_err(to_py_err)?;
            cells = grid.iter().product();
        }
    }

    let store = params_dir.load().map_err(to_py_err)?;
    let calculator = GxtbCalculator::new(store);
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = gradient;
    options.kpoint_grid = kpoints;
    apply_scf_conditions(
        &mut options,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer.as_deref(),
        etemp,
    )?;
    let model = load_nn_model(nn_model.as_deref(), &elements_of(&numbers))?;
    // Under a model the forces differentiate the NN energy: the shifts move
    // with the atoms (`nn::consistent_calculate`). An energy needs only the
    // shifts installed.
    let mut nn_correction = None;
    let mut nn_stress = None;
    let (result, electronic) = match model.as_ref().filter(|_| gradient) {
        Some(model) => {
            // One SCF serves the forces and the stress.
            let point = if stress {
                crate::nn::consistent_periodic_calculate(
                    &calculator,
                    model,
                    &molecule,
                    options.clone(),
                )
                .map_err(to_py_err)?
            } else {
                let (result, state, shifts, chain_max) = crate::nn::consistent_calculate(
                    &calculator,
                    model,
                    &molecule,
                    options.clone(),
                )
                .map_err(to_py_err)?;
                crate::nn::ConsistentPoint {
                    result,
                    state,
                    shifts,
                    chain_max,
                    stress: None,
                }
            };
            nn_correction = Some(point.chain_max);
            nn_stress = point.stress;
            (point.result, point.state.electronic_state)
        }
        None => {
            let mut point_options = options.clone();
            if let Some(model) = &model {
                crate::nn::install_shifts(model, &molecule, &mut point_options)
                    .map_err(to_py_err)?;
            }
            let (result, generated) = calculator
                .calculate_with_generated_state(&molecule, point_options)
                .map_err(to_py_err)?;
            (result, generated.electronic_state)
        }
    };
    let potential_step = match (molecule.cell(), &electronic.atomic_charges) {
        (Some(cell), Some(charges)) if cell.periodicity().dimension() == 2 => {
            let positions: Vec<[f64; 3]> =
                molecule.atoms().iter().map(|atom| atom.position).collect();
            let stack = crate::periodic::reduced::stack_electrostatics_for_state(
                cell,
                &positions,
                charges,
                electronic.aes_atomic_multipoles.as_ref(),
            )
            .map_err(to_py_err)?;
            Some(stack.vacuum_potential_step)
        }
        _ => None,
    };
    let charges = electronic.atomic_charges;

    let stress_tensor = if let Some(stress) = nn_stress {
        Some(stress)
    } else if stress {
        let mut stress_options = options.clone();
        stress_options.include_derivative_buffers = false;
        // Analytic single-SCF stress for closed shells, FD (`strain_step`) fallback for
        // open shells — see `periodic_stress`.
        Some(
            periodic_stress_of(
                &calculator,
                model.as_ref(),
                &molecule,
                &stress_options,
                strain_step,
            )
            .map_err(to_py_err)?,
        )
    } else {
        None
    };

    let out = PyDict::new(py);
    out.set_item("energy", result.energy.total())?;
    // The Mermin free energy A = E - T*S_el. Equal to `energy` at the
    // default kt = 0, and the variational quantity (hence the one whose
    // gradient is the force) at any finite electronic temperature. ASE
    // exposes exactly this distinction as force_consistent=True.
    out.set_item("free_energy", result.energy.free_energy())?;
    out.set_item("electronic_entropy", result.energy.electronic_entropy)?;
    out.set_item("energy_per_cell", result.energy.total() / cells as f64)?;
    out.set_item(
        "free_energy_per_cell",
        result.energy.free_energy() / cells as f64,
    )?;
    out.set_item("cells", cells)?;
    out.set_item("nn_force_correction_max", nn_correction)?;
    if gradient {
        let rows: Vec<Vec<f64>> = result.gradient.iter().map(|g| g.to_vec()).collect();
        let grad =
            PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))?;
        out.set_item("gradient", grad)?;
    } else {
        out.set_item("gradient", py.None())?;
    }
    match stress_tensor {
        Some(tensor) => {
            let rows: Vec<Vec<f64>> = tensor.iter().map(|row| row.to_vec()).collect();
            let array = PyArray2::from_vec2(py, &rows)
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
            out.set_item("stress", array)?;
        }
        None => out.set_item("stress", py.None())?,
    }
    match charges {
        Some(values) => {
            out.set_item("charges", PyArray1::from_vec(py, values))?;
        }
        None => out.set_item("charges", py.None())?,
    }
    let actual_lattice = molecule.cell().expect("periodic molecule");
    out.set_item("pbc", actual_lattice.periodicity().axes().to_vec())?;
    out.set_item("vacuum_potential_step", potential_step)?;
    let actual_cell = actual_lattice.vectors();
    let cell_rows: Vec<Vec<f64>> = actual_cell.iter().map(|row| row.to_vec()).collect();
    out.set_item(
        "cell",
        PyArray2::from_vec2(py, &cell_rows)
            .map_err(|err| PyValueError::new_err(err.to_string()))?,
    )?;
    let breakdown = PyDict::new(py);
    for (label, value) in result.energy.components() {
        breakdown.set_item(label, value)?;
    }
    out.set_item("energy_breakdown", breakdown)?;
    Ok(out)
}

/// Relax a PERIODIC structure (design §11c): atoms only, or atoms and cell.
///
/// Two modes, selected by `relax_cell` and backed by two DIFFERENT Rust entry
/// points (`optimize_periodic_fixed_cell` / `optimize_periodic_variable_cell`)
/// because they consume different analytic quantities:
///
///   relax_cell=False -- FIXED cell. The atoms move under the analytic
///                       periodic gradient; the input cell is carried through
///                       unchanged. Converged when max|F| <= max_force.
///   relax_cell=True  -- VARIABLE cell, through the unit-cell filter (the
///                       same construction as ASE's `UnitCellFilter` /
///                       `ExpCellFilter`): one L-BFGS over
///                       `[3N unstrained positions; 6 Voigt strains]` against
///                       the input cell, driven by the analytic gradient AND
///                       the analytic stress. Converged when max|F| <=
///                       max_force AND max|sigma| <= max_stress.
///
/// Arguments (beyond `periodic_calculate`'s):
///   relax_cell   -- relax the cell too (default False)
///   max_force    -- Eh/bohr convergence threshold (default 1e-4)
///   max_stress   -- Eh/bohr^3 convergence threshold, variable cell only
///                   (default 1e-5)
///   max_iterations, initial_step -- L-BFGS controls (defaults 120, 0.05)
///   cell_factor  -- strain-DOF scale in bohr; None uses the atom count
///                   (ASE's `UnitCellFilter` default). Variable cell only.
///   strain_step  -- FD strain step for the open-shell stress FALLBACK only
///   nn_model     -- optional GXNN checkpoint: relax on the NN-xTB energy
///
/// A finite `etemp` is REFUSED with a typed error: the occupation response of
/// a smeared reference is missing from both the force and the stress, so the
/// quantity the optimizer would follow is not the gradient of the energy it
/// minimises.
///
/// Returns a dict: energy, positions ((N,3) bohr), cell ((3,3) bohr),
/// gradient ((N,3) Eh/bohr), stress ((3,3) Eh/bohr^3; zero for the fixed-cell
/// mode, which never evaluates one), converged, iterations, max_force,
/// max_stress, relax_cell, and history (a list of per-iteration dicts with
/// iteration/energy/gradient_rms/step_norm).
///
/// kpoints (0.4.1) -- the N1 x N2 x N3 k grid: the relaxation runs on that
/// Born-von-Karman supercell at Gamma (the folding identity) and is folded
/// back: 'positions' and 'gradient' are the HOME cell's atoms, 'cell' the
/// supercell divided by the grid, 'energy' (and the history energies) per
/// primitive cell; 'image_spread' (bohr) is how far the images drifted from
/// being translates of the home cell, which a symmetric relaxation keeps at
/// round-off.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, charge = 0, uhf = 0, params = None, relax_cell = false, max_force = 1.0e-4, max_stress = 1.0e-5, max_iterations = 120, initial_step = 0.05, cell_factor = None, strain_step = 1.0e-4, scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, pbc = None, kpoints = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn optimize_periodic<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    relax_cell: bool,
    max_force: f64,
    max_stress: f64,
    max_iterations: usize,
    initial_step: f64,
    cell_factor: Option<f64>,
    strain_step: f64,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    pbc: Option<[bool; 3]>,
    kpoints: Option<[usize; 3]>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let atoms = build_atoms(&numbers, &positions)?;
    let params_dir = resolve_params(params)?;
    let cell_view = cell.as_array();
    if cell_view.shape() != [3, 3] {
        return Err(PyValueError::new_err(format!(
            "cell must have shape (3, 3), got {:?}",
            cell_view.shape()
        )));
    }
    let mut vectors = [[0.0; 3]; 3];
    for (row, out) in vectors.iter_mut().enumerate() {
        for (axis, value) in out.iter_mut().enumerate() {
            *value = cell_view[[row, axis]];
        }
    }
    let lattice = match pbc {
        None => crate::periodic::Lattice::new(vectors).map_err(to_py_err)?,
        Some(mask) => {
            let periodicity = crate::molecule::Periodicity::new(mask).map_err(to_py_err)?;
            crate::periodic::Lattice::with_periodicity(vectors, periodicity).map_err(to_py_err)?
        }
    };
    let molecule = Molecule::with_charge_and_multiplicity(atoms, charge, uhf + 1)
        .map_err(to_py_err)?
        .with_cell(lattice);
    let home_atoms = molecule.len();
    // `kpoints` (0.4.1): the N1×N2×N3 supercell at Γ (`kpoint_supercell`).
    let (molecule, cells) = kpoint_supercell(molecule, kpoints)?;
    let grid = kpoints.unwrap_or([1, 1, 1]);

    let store = params_dir.load().map_err(to_py_err)?;
    let calculator = GxtbCalculator::new(store);
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    apply_scf_conditions(
        &mut options,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer.as_deref(),
        etemp,
    )?;
    let optimizer_options = crate::PeriodicOptimizationOptions {
        lbfgs: crate::LbfgsOptions {
            max_iterations,
            initial_step,
            max_line_search: 32,
            ..crate::LbfgsOptions::default()
        },
        max_force,
        max_stress,
        cell_factor,
        // Read back from the SCF options rather than from `etemp`: the
        // environment can set it too, and the refusal must see what the run
        // will actually use.
        electronic_kt: options.resolved_electronic_kt(),
    };

    let model = load_nn_model(nn_model.as_deref(), &elements_of(&numbers))?;
    // Under a model the shifts are predicted again at every trial geometry.
    let point_options = options.clone();
    let evaluate = |trial: &Molecule| -> crate::error::Result<(f64, Vec<[f64; 3]>)> {
        let point = match &model {
            Some(model) => {
                crate::nn::consistent_calculate(&calculator, model, trial, point_options.clone())?.0
            }
            None => calculator.calculate_with_generated_scf(trial, point_options.clone())?,
        };
        Ok((point.energy.free_energy(), point.gradient))
    };
    let result = if relax_cell {
        let mut stress_options = options.clone();
        stress_options.include_derivative_buffers = false;
        crate::optimize_periodic_variable_cell(&molecule, &optimizer_options, |trial| {
            if let Some(model) = &model {
                let point = crate::nn::consistent_periodic_calculate(
                    &calculator,
                    model,
                    trial,
                    point_options.clone(),
                )?;
                let stress = point.stress.ok_or_else(|| {
                    crate::GxtbError::InvalidInput("no NN-xTB stress".to_string())
                })?;
                return Ok((
                    point.result.energy.free_energy(),
                    point.result.gradient,
                    stress,
                ));
            }
            let (energy, gradient) = evaluate(trial)?;
            let stress = crate::calculator::periodic_stress(
                &calculator,
                trial,
                &stress_options,
                strain_step,
            )?;
            Ok((energy, gradient, stress))
        })
        .map_err(to_py_err)?
    } else {
        crate::optimize_periodic_fixed_cell(&molecule, &optimizer_options, evaluate)
            .map_err(to_py_err)?
    };

    let per_cell = cells as f64;
    let final_supercell = *result.molecule.cell().expect("periodic result").vectors();
    // How far the images drifted from being translates of the home cell (the
    // minimum image over the supercell vectors): the fold below is exact only
    // when this is at round-off.
    let mut image_spread = 0.0_f64;
    {
        let atoms = result.molecule.atoms();
        let mut index = 0usize;
        for n1 in 0..grid[0] {
            for n2 in 0..grid[1] {
                for n3 in 0..grid[2] {
                    let mut shift = [0.0; 3];
                    for (n, row, factor) in [
                        (n1, final_supercell[0], grid[0]),
                        (n2, final_supercell[1], grid[1]),
                        (n3, final_supercell[2], grid[2]),
                    ] {
                        for axis in 0..3 {
                            shift[axis] += n as f64 * row[axis] / factor as f64;
                        }
                    }
                    for home in 0..home_atoms {
                        let image = atoms[index].position;
                        let origin = atoms[home].position;
                        let mut nearest = f64::INFINITY;
                        for a in -1i32..=1 {
                            for b in -1i32..=1 {
                                for c in -1i32..=1 {
                                    let mut d2 = 0.0;
                                    for axis in 0..3 {
                                        let lattice = f64::from(a) * final_supercell[0][axis]
                                            + f64::from(b) * final_supercell[1][axis]
                                            + f64::from(c) * final_supercell[2][axis];
                                        let d = image[axis] - origin[axis] - shift[axis] - lattice;
                                        d2 += d * d;
                                    }
                                    nearest = nearest.min(d2.sqrt());
                                }
                            }
                        }
                        image_spread = image_spread.max(nearest);
                        index += 1;
                    }
                }
            }
        }
    }
    let out = PyDict::new(py);
    out.set_item("energy", result.energy / per_cell)?;
    out.set_item("converged", result.converged)?;
    out.set_item("iterations", result.iterations)?;
    out.set_item("max_force", result.max_force)?;
    out.set_item("max_stress", result.max_stress)?;
    out.set_item("relax_cell", relax_cell)?;
    out.set_item("kpoints", kpoints.map(|g| g.to_vec()))?;
    out.set_item("cells", cells)?;
    out.set_item("image_spread", image_spread)?;
    let position_rows: Vec<Vec<f64>> = result
        .molecule
        .atoms()
        .iter()
        .take(home_atoms)
        .map(|atom| atom.position.to_vec())
        .collect();
    out.set_item(
        "positions",
        PyArray2::from_vec2(py, &position_rows)
            .map_err(|err| PyValueError::new_err(err.to_string()))?,
    )?;
    let cell_rows: Vec<Vec<f64>> = final_supercell
        .iter()
        .zip(grid)
        .map(|(row, factor)| row.iter().map(|v| v / factor as f64).collect())
        .collect();
    out.set_item(
        "cell",
        PyArray2::from_vec2(py, &cell_rows)
            .map_err(|err| PyValueError::new_err(err.to_string()))?,
    )?;
    let gradient_rows: Vec<Vec<f64>> = result
        .gradient
        .iter()
        .take(home_atoms)
        .map(|row| row.to_vec())
        .collect();
    out.set_item(
        "gradient",
        PyArray2::from_vec2(py, &gradient_rows)
            .map_err(|err| PyValueError::new_err(err.to_string()))?,
    )?;
    let stress_rows: Vec<Vec<f64>> = result.stress.iter().map(|row| row.to_vec()).collect();
    out.set_item(
        "stress",
        PyArray2::from_vec2(py, &stress_rows)
            .map_err(|err| PyValueError::new_err(err.to_string()))?,
    )?;
    let history = pyo3::types::PyList::empty(py);
    for step in &result.history {
        let entry = PyDict::new(py);
        entry.set_item("iteration", step.iteration)?;
        entry.set_item("energy", step.energy / per_cell)?;
        entry.set_item("gradient_rms", step.gradient_rms)?;
        entry.set_item("step_norm", step.step_norm)?;
        history.append(entry)?;
    }
    out.set_item("history", history)?;
    Ok(out)
}

/// Parse the Hessian `method` keyword shared by [`hessian`] and
/// [`frequencies`]: `"analytic"` (the fully-analytic relaxed Hessian, one
/// SCF; the default) or `"numerical"` (FD of the analytic gradient).
fn parse_hessian_method(method: Option<&str>) -> PyResult<HessianMethod> {
    match method.unwrap_or("analytic") {
        "numerical" => Ok(HessianMethod::Numerical),
        "analytic" => Ok(HessianMethod::Analytic),
        other => Err(PyValueError::new_err(format!(
            "unknown hessian method '{other}' (use 'analytic' or 'numerical')"
        ))),
    }
}

/// Cartesian Hessian d2E/dR_a dR_b. ATOMIC UNITS throughout.
///
/// Arguments:
///   numbers   -- (N,) integer atomic numbers
///   positions -- (N, 3) Cartesian coordinates in BOHR
///   charge    -- total molecular charge (default 0)
///   uhf       -- number of unpaired electrons (default 0)
///   params    -- parameter directory (default: GXTB_PARAMS or installed
///                package assets, independently of the working directory)
///   step_bohr -- central-difference displacement in Bohr (default 5e-3;
///                numerical method)
///   efield    -- optional uniform external electric field [Ex, Ey, Ez] in
///                atomic units
///   method    -- 'analytic' (fully-analytic relaxed Hessian, ONE SCF +
///                CPHF/UCPHF response; the default) or 'numerical' (central
///                FD of the analytic gradient, 2*3N SCF)
///   scf_max_cycles / scf_energy_tol / scf_density_tol / scf_residual_tol --
///                optional SCC convergence overrides (default: the
///                official-compliant values)
///   nn_model  -- optional GXNN checkpoint: the analytic NN-xTB Hessian with
///                the network chain (`nn::consistent_analytic_hessian`;
///                molecular, closed shell; `method='numerical'` is refused,
///                it would difference FIXED-shift gradients)
///
/// Returns a (3N, 3N) numpy array in Hartree/Bohr**2, symmetrized. This is an
/// EXPENSIVE call; it is intentionally a separate function so callers compute
/// the Hessian only when they need it.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None, step_bohr = 5.0e-3, efield = None, method = None, scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, nn_model = None, cell = None, pbc = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn hessian<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    step_bohr: f64,
    efield: Option<[f64; 3]>,
    method: Option<String>,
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
    nn_model: Option<String>,
    cell: Option<PyReadonlyArray2<'py, f64>>,
    pbc: Option<[bool; 3]>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let model = load_nn_model(nn_model.as_deref(), &elements_of(&numbers))?;
    let (calculator, molecule, scf_options, options) = hessian_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        step_bohr,
        efield,
        method.as_deref(),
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
        cell.as_ref(),
        pbc,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let (report, warnings) = hessian_report_with_warnings(
        &calculator,
        &molecule,
        &scf_options,
        &options,
        &crate::response::ResponseSolverConfig::default(),
        model.as_ref(),
    )?;
    // design §2.2: this entry point returns a BARE matrix, so there is no field
    // to put `converged` in — the report's lines are raised on the Python
    // warning channel, the only one an array-returning entry point has, and no
    // flag is claimed because there is nowhere to put one. `hessian_report`
    // below is the same computation WITH the flag; the ASE wrapper calls that
    // one so `calc.converged` is right after a Hessian.
    set_solve_report(py, None, None, None, &warnings)?;
    PyArray2::from_vec2(py, &matrix_rows(&report.cartesian))
        .map_err(|err| PyValueError::new_err(err.to_string()))
}

/// `options` with the shifts of the network in `nn_model=` following the
/// structure: every structure that the driver displaces or strains from
/// `molecule` gets its own, and the derivatives carry the network's.
fn with_nn_model(
    function: &str,
    nn_model: Option<&str>,
    molecule: &Molecule,
    options: GeneratedScfOptions,
) -> PyResult<GeneratedScfOptions> {
    let elements: Vec<u8> = molecule.atoms().iter().map(|a| a.atomic_number).collect();
    warn_unverified(function, nn_model, &options)?;
    match load_nn_model(nn_model, &elements)? {
        Some(model) => {
            crate::nn::following::following_options(&model, molecule, &options).map_err(to_py_err)
        }
        None => Ok(options),
    }
}

/// The setup every Hessian-family entry point shares: the molecule, the SCF
/// options (with the derivative buffers forced on) and the [`HessianOptions`].
///
/// Both engines need the gradient/derivative buffers — the numerical path
/// differentiates the analytic gradient, the analytic path consumes the state
/// derivative buffers directly — so the flag is set here rather than at four
/// call sites that could drift apart.
#[allow(clippy::too_many_arguments)]
fn hessian_setup(
    numbers: &PyReadonlyArray1<'_, i64>,
    positions: &PyReadonlyArray2<'_, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    step_bohr: f64,
    efield: Option<[f64; 3]>,
    method: Option<&str>,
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
    cell: Option<&PyReadonlyArray2<'_, f64>>,
    pbc: Option<[bool; 3]>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<(
    GxtbCalculator,
    Molecule,
    GeneratedScfOptions,
    HessianOptions,
)> {
    let atoms = build_atoms(numbers, positions)?;
    let params_dir = resolve_params(params)?;
    let hessian_method = parse_hessian_method(method)?;
    let store = params_dir.load().map_err(to_py_err)?;
    let molecule =
        Molecule::with_charge_and_multiplicity(atoms, charge, uhf + 1).map_err(to_py_err)?;
    let molecule = match (cell, pbc) {
        (_, Some([false, false, false])) | (None, None) => molecule,
        (None, Some(_)) => return Err(PyValueError::new_err("periodic axes require cell vectors in bohr")),
        (Some(cell), mask) => {
            let periodicity = crate::molecule::Periodicity::new(mask.unwrap_or([true; 3])).map_err(to_py_err)?;
            molecule.with_cell(lattice_from_array_with_periodicity(cell, periodicity)?)
        }
    };
    let calculator = GxtbCalculator::new(store);
    let mut scf_options = GeneratedScfOptions::default();
    scf_options.include_derivative_buffers = true;
    scf_options.electric_field = efield;
    apply_scf_conditions(
        &mut scf_options,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer.as_deref(),
        etemp,
    )?;
    scf_options.settle_degenerate_shell = !keep_degenerate_state;
    apply_saddle_options(&mut scf_options, saddle_check.as_deref(), descend_saddle)?;
    apply_solvation(
        &mut scf_options,
        &params_dir,
        solvent.as_deref(),
        solvent_params.as_deref(),
    )?;
    apply_cpcmx(
        &mut scf_options,
        &params_dir,
        cpcmx.as_deref(),
        cpcmx_mode.as_deref(),
    )?;
    let options = HessianOptions {
        step_bohr,
        method: hessian_method,
    };
    Ok((calculator, molecule, scf_options, options))
}

/// The [`crate::hessian::HessianReport`] for the requested engine, with the
/// warning-sink lines merged into the report's own list.
///
/// BOTH channels are needed, and neither alone is enough. The ANALYTIC engine
/// emits its CPHF lines to [`crate::diagnostics::warning_sink`] on the
/// assembling thread (so the capture here sees them) AND carries them in
/// `report.warnings`. The NUMERICAL engine runs its `6N` displaced SCFs on
/// rayon workers, whose sink emissions this thread's thread-local capture never
/// sees — its verdict travels ONLY in the returned report. Reading just the
/// sink therefore reports nothing for an unconverged numerical Hessian, which
/// is the hole [`crate::hessian::numerical::numerical_hessian_report`]'s own
/// doc comment describes.
fn hessian_report_with_warnings(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &HessianOptions,
    solver: &crate::response::ResponseSolverConfig,
    model: Option<&crate::nn::NnModel>,
) -> PyResult<(crate::hessian::HessianReport, Vec<String>)> {
    let (built, lines) = capture_solver_warnings(|| match (options.method, model) {
        (HessianMethod::Numerical, Some(model)) => {
            crate::nn::following::following_options(model, molecule, scf_options).and_then(
                |scf_options| numerical_hessian_report(calculator, molecule, &scf_options, options),
            )
        }
        (HessianMethod::Analytic, Some(model)) => {
            crate::nn::consistent_hessian(calculator, model, molecule, scf_options, solver)
        }
        (HessianMethod::Numerical, None) => {
            numerical_hessian_report(calculator, molecule, scf_options, options)
        }
        (HessianMethod::Analytic, None) => {
            analytic_hessian_report_with_solver(calculator, molecule, scf_options, solver)
        }
    });
    let report = built.map_err(to_py_err)?;
    let warnings = merge_warnings(&report.warnings, lines);
    Ok((report, warnings))
}

/// The Cartesian Hessian WITH its design §2.2 convergence report (atomic units).
///
/// The same computation as [`hessian`] — same engine, same arithmetic, same
/// matrix — returned as a dict so the verdict has somewhere to live. [`hessian`]
/// keeps its bare `(3N, 3N)` array because it is published API; this is the
/// entry point a caller who needs to KNOW should use, and the one
/// `GxTB.get_hessian()` calls so that `calc.converged` is correct after a
/// Hessian (before it, `_record` only read dicts, so a Hessian left a stale
/// flag behind).
///
/// Returns a dict:
///   `hessian`      -- (3N, 3N) Eh/bohr^2, symmetrized
///   `converged`    -- every CPHF/UCPHF coordinate solve converged (analytic
///                     engine), or every one of the `6N` displaced SCFs did
///                     (numerical engine)
///   `max_residual` -- worst relative CG residual (analytic), or worst final
///                     SCF residual of the displaced evaluations (numerical):
///                     a DIFFERENT quantity, named by `provenance`
///   `antisymmetry` -- `max |H_ab - H_ba|` MEASURED before the engine
///                     symmetrized; the only surviving evidence about the
///                     assembly, because `hessian` itself is symmetric by
///                     construction. Read it against the scale of the matrix
///   `provenance`   -- `Analytic` / `FiniteDifference` / `Unconverged{..}`
///   `warnings`     -- the `WARNING [...]` lines, also raised as UserWarnings
///   `messages`     -- empty: this route has no `ReportLog`, and the key is
///                     present so the report shape is the same on every entry
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None, step_bohr = 5.0e-3, efield = None, method = None, scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, response_max_iterations = None, response_tolerance = None, response_accept_residual = None, response_divergence_factor = None, response_min_denominator = None, response_preconditioner_floor = None, nn_model = None, cell = None, pbc = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn hessian_report<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    step_bohr: f64,
    efield: Option<[f64; 3]>,
    method: Option<String>,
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
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    response_accept_residual: Option<f64>,
    response_divergence_factor: Option<f64>,
    response_min_denominator: Option<f64>,
    response_preconditioner_floor: Option<f64>,
    nn_model: Option<String>,
    cell: Option<PyReadonlyArray2<'py, f64>>,
    pbc: Option<[bool; 3]>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let model = load_nn_model(nn_model.as_deref(), &elements_of(&numbers))?;
    let (calculator, molecule, scf_options, options) = hessian_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        step_bohr,
        efield,
        method.as_deref(),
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
        cell.as_ref(),
        pbc,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let (report, warnings) = hessian_report_with_warnings(
        &calculator,
        &molecule,
        &scf_options,
        &options,
        &response_solver_config(ResponseSolverOverrides {
            max_iterations: response_max_iterations,
            tolerance: response_tolerance,
            accept_residual: response_accept_residual,
            divergence_factor: response_divergence_factor,
            min_denominator: response_min_denominator,
            preconditioner_floor: response_preconditioner_floor,
        })?,
        model.as_ref(),
    )?;
    let out = PyDict::new(py);
    out.set_item(
        "hessian",
        PyArray2::from_vec2(py, &matrix_rows(&report.cartesian))
            .map_err(|err| PyValueError::new_err(err.to_string()))?,
    )?;
    out.set_item("antisymmetry", report.antisymmetry)?;
    out.set_item("provenance", format!("{:?}", report.provenance))?;
    out.set_item("messages", Vec::<String>::new())?;
    set_solve_report(
        py,
        Some(&out),
        Some(report.converged),
        Some(report.max_cg_residual),
        &warnings,
    )?;
    Ok(out)
}

/// Harmonic vibrational analysis with IR intensities and/or Raman activities.
///
/// Arguments mirror [`hessian`] (positions in BOHR; `method`
/// 'analytic'/'numerical' selects the Hessian engine, analytic default), plus:
///   ir         -- APT dmu/dR (from 6 field-displaced analytic gradients) and
///                 per-mode IR intensities in km/mol (default True)
///   raman      -- dalpha/dR and per-mode Raman activities in A^4/amu +
///                 depolarization ratios (default False). At zero field
///                 without NN shifts this is the ANALYTIC dalpha/dR — closed
///                 shell: the 2n+1 assembly, nine response solves (gas phase or ALPB);
///                 open shell: the symmetric 2n+1 form, 3N+3 coupled UCPHF
///                 solves (gas phase) — no displaced geometries. Every other
///                 configuration falls back to the 2*3N displaced CPHF/UCPHF
///                 polarizabilities, and the reason is stated in `warnings`,
///                 never silently.
///   step_bohr  -- geometry displacement for dalpha/dR (default 5e-3)
///   field_step -- field step for the APT (default 2e-3 a.u.)
///   nn_model   -- optional GXNN checkpoint: the NN-xTB Hessian, and dmu/dR and
///                 dalpha/dR of the NN-xTB density as geometry differences
///
/// Returns a dict:
///   frequencies_cm       -- (3N,) cm^-1 ascending (negative = imaginary). The
///                           rigid-body entries are EXACTLY 0.0 by construction
///                           (Eckart projection, `hessian::rigid_body`) and are
///                           flagged by `rigid_body`, never identified by being
///                           small: 3 + rank(inertia) of them -- six nonlinear,
///                           five linear, three for a single atom
///   rigid_body           -- (3N,) bool, True on the projected translation/
///                           rotation rows; filter on this, not on magnitude
///   rigid_body_rank      -- number of rigid-body rows (3 + rank of inertia)
///   rigid_body_rank_gap  -- sigma(kept)/sigma(dropped) of the principal moments
///                           behind that rank (inf when nothing was dropped)
///   projected_norm       -- ||P A P||_F, what the projection removed
///   coupling_norm        -- ||(1-P) A P||_F; by Weyl bounds the shift of any
///                           genuine frequency the projection could cause
///   hessian_asr_residual -- translational sum-rule residual of the Cartesian
///                           Hessian before projection
///   hessian_antisymmetry -- max |H_ab - H_ba| MEASURED before the engine
///                           symmetrized, or None when this analysis was built
///                           from a bare matrix. None is UNKNOWN, not zero
///   modes                -- (3N, 3N) mass-weighted orthonormal eigenvectors,
///                           row k = mode k (atom-major x,y,z layout)
///   ir_intensities       -- (3N,) km/mol, or None
///   raman_activities     -- (3N,) A^4/amu, or None
///   raman_depolarization -- (3N,), or None
///   apt                  -- (3N, 3) dmu/dR, atomic units (e), or None
///   dalpha_dr            -- (3N, 3, 3) bohr^2, or None
///   hessian              -- (3N, 3N) Eh/bohr^2
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None, ir = true,
    raman = false, step_bohr = 5.0e-3, field_step = 2.0e-3, efield = None, method = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None, masses = None, *, nn_model = None,
    response_max_iterations = None, response_tolerance = None, response_accept_residual = None,
    response_divergence_factor = None, response_min_denominator = None, response_preconditioner_floor = None, cpcmx = None, cpcmx_mode = None,
    diffuse = false, memory_limit_mib = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn vibrational_spectra<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    ir: bool,
    raman: bool,
    step_bohr: f64,
    field_step: f64,
    efield: Option<[f64; 3]>,
    method: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    solvent: Option<String>,
    solvent_params: Option<String>,
    masses: Option<Vec<f64>>,
    nn_model: Option<String>,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    response_accept_residual: Option<f64>,
    response_divergence_factor: Option<f64>,
    response_min_denominator: Option<f64>,
    response_preconditioner_floor: Option<f64>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    diffuse: bool,
    memory_limit_mib: Option<u64>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let atoms = build_atoms(&numbers, &positions)?;
    let params_dir = resolve_params(params)?;
    let hessian_method = parse_hessian_method(method.as_deref())?;

    let store = params_dir.load().map_err(to_py_err)?;
    let molecule =
        Molecule::with_charge_and_multiplicity(atoms, charge, uhf + 1).map_err(to_py_err)?;
    let calculator = GxtbCalculator::new(store);

    let mut scf_options = GeneratedScfOptions::default();
    scf_options.include_derivative_buffers = true;
    scf_options.electric_field = efield;
    apply_scf_conditions(
        &mut scf_options,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer.as_deref(),
        etemp,
    )?;
    scf_options.settle_degenerate_shell = !keep_degenerate_state;
    apply_saddle_options(&mut scf_options, saddle_check.as_deref(), descend_saddle)?;
    apply_solvation(
        &mut scf_options,
        &params_dir,
        solvent.as_deref(),
        solvent_params.as_deref(),
    )?;
    apply_cpcmx(&mut scf_options, &params_dir, cpcmx.as_deref(), cpcmx_mode.as_deref())?;
    let solver = response_solver_config(ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: response_accept_residual,
        divergence_factor: response_divergence_factor,
        min_denominator: response_min_denominator,
        preconditioner_floor: response_preconditioner_floor,
    })?;
    let options = crate::vibrational::VibrationalOptions {
        ir,
        raman,
        step_bohr,
        field_step,
        masses_amu: masses,
        hessian: HessianOptions {
            method: hessian_method,
            step_bohr,
        },
        diffuse: diffuse_options(diffuse, memory_limit_mib, &solver)?,
    };
    if diffuse && !raman {
        return Err(PyValueError::new_err("diffuse=True changes the Raman activities; it needs raman=True"));
    }
    let model = load_nn_model(nn_model.as_deref(), &elements_of(&numbers))?;
    let (built, lines) = capture_solver_warnings(|| match &model {
        Some(model) => crate::nn::consistent_vibrational_analysis(
            &calculator,
            model,
            &molecule,
            &scf_options,
            &options,
            &solver,
        ),
        None => crate::vibrational::vibrational_analysis_with_solver(
            &calculator,
            &molecule,
            &scf_options,
            &options,
            &solver,
        ),
    });
    let analysis = built.map_err(to_py_err)?;

    let n = analysis.modes.len();
    let out = PyDict::new(py);
    let frequencies: Vec<f64> = analysis.modes.iter().map(|m| m.frequency_cm).collect();
    out.set_item("frequencies_cm", PyArray1::from_vec(py, frequencies))?;
    // The projection's verdict rides with the spectrum (compliance: a caller
    // must never re-derive "the first six" from magnitudes).
    out.set_item(
        "rigid_body",
        analysis
            .modes
            .iter()
            .map(|m| m.rigid_body)
            .collect::<Vec<bool>>(),
    )?;
    out.set_item("rigid_body_rank", analysis.rigid_body.subspace.rank)?;
    out.set_item("rigid_body_rank_gap", analysis.rigid_body.subspace.rank_gap)?;
    out.set_item("projected_norm", analysis.rigid_body.projected_frobenius)?;
    out.set_item(
        "coupling_norm",
        analysis.rigid_body.vibrational_coupling_frobenius,
    )?;
    out.set_item(
        "hessian_asr_residual",
        analysis.rigid_body.translation_sum_rule_residual,
    )?;
    // MEASURED before `symmetrize()` destroyed it, or None when the analysis
    // was built from a bare matrix and there was nothing to measure. None is
    // UNKNOWN, not zero -- both engines symmetrize, so without this number the
    // one quantity that reveals a defect in either assembly is computed and
    // then thrown away.
    match analysis.hessian_antisymmetry {
        Some(value) => out.set_item("hessian_antisymmetry", value)?,
        None => out.set_item("hessian_antisymmetry", py.None())?,
    }
    let mode_rows: Vec<Vec<f64>> = analysis
        .modes
        .iter()
        .map(|mode| mode.displacement.iter().flatten().copied().collect())
        .collect();
    out.set_item(
        "modes",
        PyArray2::from_vec2(py, &mode_rows)
            .map_err(|err| PyValueError::new_err(err.to_string()))?,
    )?;
    match analysis.modes.first().and_then(|m| m.ir_intensity_km_mol) {
        Some(_) => {
            let values: Vec<f64> = analysis
                .modes
                .iter()
                .map(|m| m.ir_intensity_km_mol.unwrap_or(0.0))
                .collect();
            out.set_item("ir_intensities", PyArray1::from_vec(py, values))?;
        }
        None => out.set_item("ir_intensities", py.None())?,
    }
    match analysis.modes.first().and_then(|m| m.raman_activity_a4_amu) {
        Some(_) => {
            let activities: Vec<f64> = analysis
                .modes
                .iter()
                .map(|m| m.raman_activity_a4_amu.unwrap_or(0.0))
                .collect();
            out.set_item("raman_activities", PyArray1::from_vec(py, activities))?;
            let depol: Vec<f64> = analysis
                .modes
                .iter()
                .map(|m| m.raman_depolarization.unwrap_or(0.0))
                .collect();
            out.set_item("raman_depolarization", PyArray1::from_vec(py, depol))?;
        }
        None => {
            out.set_item("raman_activities", py.None())?;
            out.set_item("raman_depolarization", py.None())?;
        }
    }
    match analysis.apt.as_ref() {
        Some(apt) => {
            let rows: Vec<Vec<f64>> = apt.iter().map(|row| row.to_vec()).collect();
            out.set_item(
                "apt",
                PyArray2::from_vec2(py, &rows)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?,
            )?;
        }
        None => out.set_item("apt", py.None())?,
    }
    out.set_item(
        "apt_provenance",
        analysis.apt_provenance.map(|source| format!("{source:?}")),
    )?;
    match analysis.dalpha_dr.as_ref() {
        Some(dalpha) => {
            let nested: Vec<Vec<Vec<f64>>> = dalpha
                .iter()
                .map(|tensor| tensor.iter().map(|row| row.to_vec()).collect())
                .collect();
            let array = numpy::PyArray3::from_vec3(py, &nested)
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
            out.set_item("dalpha_dr", array)?;
        }
        None => out.set_item("dalpha_dr", py.None())?,
    }
    out.set_item(
        "dalpha_dr_provenance",
        analysis.dalpha_dr_provenance.map(|source| format!("{source:?}")),
    )?;
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|r| (0..n).map(|c| analysis.hessian[(r, c)]).collect())
        .collect();
    out.set_item(
        "hessian",
        PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))?,
    )?;
    // design §2.2: `VibrationalAnalysis` carries `converged` and the ordered
    // diagnostic lines of every solve behind the Hessian, the APT and
    // dα/dR — including the notice naming WHY a tensor fell back to a
    // displaced route. Both reach the caller here.
    let mut warnings = analysis.warnings.clone();
    for line in lines {
        if !warnings.contains(&line) {
            warnings.push(line);
        }
    }
    set_solve_report(py, Some(&out), Some(analysis.converged), Some(analysis.max_residual), &warnings)?;
    Ok(out)
}

/// Harmonic vibrational frequencies from the Hessian (numerical or analytic,
/// per `method`), by mass-weighted diagonalization.
///
/// Arguments mirror [`hessian`] (positions in BOHR, `step_bohr` the Hessian
/// displacement for the numerical method, `method` 'numerical'/'analytic').
/// Returns a (3N,) numpy array of frequencies in **cm^-1**, ascending;
/// negative entries are imaginary modes (reported, never dropped), and the
/// translations/rotations are projected out (Eckart, `hessian::rigid_body`) and
/// appear as exact zeros. In a fixed electric field, rotations about axes
/// transverse to the field contribute to physical librations. This bare array has
/// no room for the per-mode flag; use [`vibrational_spectra`] (`rigid_body`)
/// when you need to tell them apart programmatically. Frequencies are a
/// unit-system-independent spectroscopic quantity, so the same cm^-1 values are
/// returned by the native and ASE interfaces. This is an EXPENSIVE call (it
/// builds the Hessian); it is separate so callers opt in explicitly.
///
/// The optional `scf_max_cycles`/`scf_energy_tol`/`scf_density_tol`/
/// `scf_residual_tol` kwargs override the SCC convergence controls (default:
/// the official-compliant values).
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None, step_bohr = 5.0e-3, efield = None, method = None, scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, cell = None, pbc = None, masses = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn frequencies<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    step_bohr: f64,
    efield: Option<[f64; 3]>,
    method: Option<String>,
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
    cell: Option<PyReadonlyArray2<'py, f64>>,
    pbc: Option<[bool; 3]>,
    masses: Option<Vec<f64>>,
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (analysis, warnings) = frequencies_report_with_warnings(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        step_bohr,
        efield,
        method.as_deref(),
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
        cell.as_ref(),
        pbc,
        masses.as_deref(),
        &crate::response::ResponseSolverConfig::default(),
        nn_model.as_deref(),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    // As in `hessian`: a bare array has no field for the design §2.2 report, so
    // the lines are re-raised as Python warnings and no flag is claimed.
    // `frequencies_report` below is the same computation WITH the flag.
    set_solve_report(py, None, None, None, &warnings)?;
    Ok(PyArray1::from_vec(py, analysis.frequencies_cm))
}

/// The harmonic analysis plus the merged warning list, shared by
/// [`frequencies`] and [`frequencies_report`].
#[allow(clippy::too_many_arguments)]
fn frequencies_report_with_warnings(
    numbers: &PyReadonlyArray1<'_, i64>,
    positions: &PyReadonlyArray2<'_, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    step_bohr: f64,
    efield: Option<[f64; 3]>,
    method: Option<&str>,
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
    cell: Option<&PyReadonlyArray2<'_, f64>>,
    pbc: Option<[bool; 3]>,
    masses: Option<&[f64]>,
    solver: &crate::response::ResponseSolverConfig,
    nn_model: Option<&str>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<(crate::hessian::HarmonicAnalysisReport, Vec<String>)> {
    let (calculator, molecule, scf_options, options) = hessian_setup(
        numbers,
        positions,
        charge,
        uhf,
        params,
        step_bohr,
        efield,
        method,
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
        cell,
        pbc,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let scf_options = with_nn_model("frequencies_report_with_warnings", nn_model, &molecule, scf_options)?;
    let (built, lines) = capture_solver_warnings(|| {
        crate::hessian::harmonic_analysis_report_with_masses(&calculator, &molecule, &scf_options, &options, solver, masses)
    });
    let analysis = built.map_err(to_py_err)?;
    let warnings = merge_warnings(&analysis.hessian.warnings, lines);
    Ok((analysis, warnings))
}

/// The harmonic frequencies WITH their design §2.2 convergence report.
///
/// The same computation as [`frequencies`] — same Hessian engine, same Eckart
/// projection, same cm^-1 values — returned as a dict so the verdict has
/// somewhere to live. [`frequencies`] keeps its bare `(3N,)` array because it
/// is published API; this is what `GxTB.get_frequencies()` calls so that
/// `calc.converged` is correct afterwards.
///
/// The frequencies add no solve of their own, so every field below is the
/// HESSIAN's verdict (`crate::hessian::HarmonicAnalysisReport::provenance`
/// says exactly that).
///
/// Returns a dict:
///   `frequencies_cm` -- (3N,) cm^-1 ascending; negative = imaginary. The
///                       rigid-body rows are EXACT zeros by construction
///                       (Eckart projection), not small numbers
///   `converged`, `max_residual`, `antisymmetry`, `provenance`, `warnings`,
///   `messages` -- as on `hessian_report`
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None, step_bohr = 5.0e-3, efield = None, method = None, scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, response_max_iterations = None, response_tolerance = None, response_accept_residual = None, response_divergence_factor = None, response_min_denominator = None, response_preconditioner_floor = None, cell = None, pbc = None, masses = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn frequencies_report<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    step_bohr: f64,
    efield: Option<[f64; 3]>,
    method: Option<String>,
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
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    response_accept_residual: Option<f64>,
    response_divergence_factor: Option<f64>,
    response_min_denominator: Option<f64>,
    response_preconditioner_floor: Option<f64>,
    cell: Option<PyReadonlyArray2<'py, f64>>,
    pbc: Option<[bool; 3]>,
    masses: Option<Vec<f64>>,
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (analysis, warnings) = frequencies_report_with_warnings(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        step_bohr,
        efield,
        method.as_deref(),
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
        cell.as_ref(),
        pbc,
        masses.as_deref(),
        &response_solver_config(ResponseSolverOverrides {
            max_iterations: response_max_iterations,
            tolerance: response_tolerance,
            accept_residual: response_accept_residual,
            divergence_factor: response_divergence_factor,
            min_denominator: response_min_denominator,
            preconditioner_floor: response_preconditioner_floor,
        })?,
        nn_model.as_deref(),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let out = PyDict::new(py);
    out.set_item(
        "frequencies_cm",
        PyArray1::from_vec(py, analysis.frequencies_cm.clone()),
    )?;
    out.set_item("antisymmetry", analysis.hessian.antisymmetry)?;
    out.set_item("provenance", format!("{:?}", analysis.provenance()))?;
    out.set_item("messages", Vec::<String>::new())?;
    set_solve_report(
        py,
        Some(&out),
        Some(analysis.converged()),
        Some(analysis.hessian.max_cg_residual),
        &warnings,
    )?;
    Ok(out)
}

/// TD-g-xTB excited states (adiabatic linear response of the g-xTB SCF;
/// TDA or full RPA). ATOMIC UNITS (energies in Hartree; `energies_ev`
/// additionally in eV). Closed-shell references give spin-adapted singlets or
/// triplets; open-shell (uhf > 0) references give M_s-conserving UHF-TDA
/// states. NOTE: g-xTB is ground-state parameterized — treat absolute
/// excitation energies as qualitative.
///
/// Extra arguments over `calculate`:
///   n_states       -- number of lowest excited states (default 5)
///   method         -- 'tda' (default) or 'rpa'
///   triplets       -- triplet excitations (closed shell only; default False)
///   tolerance      -- Davidson residual threshold (default 1e-6)
///   gradient_state -- 1-based state index: also compute the ANALYTIC
///                     excited-state gradient (every track, molecule or cell)
///   hessian_state  -- 1-based state index: also compute the ANALYTIC
///                     excited-state Hessian d2E/dR2 with Eckart-projected
///                     excited-state frequencies: singlet, triplet and
///                     open-shell references, TDA and RPA, every isolated
///                     root, molecule or cell
///   cell           -- optional (3, 3) lattice ROW vectors in BOHR: run the
///                     periodic Γ-BvK TD (velocity gauge). Under PBC the
///                     length-gauge transition dipoles / oscillator strengths
///                     are ZERO (position operator ill-defined) — use
///                     `oscillator_strengths_velocity`; `efield` is rejected
///                     for cells.
///   kpoints        -- optional (n1, n2, n3) mesh of a cell: the states of
///                     its Born–von Kármán supercell. Every per-atom array
///                     then has the supercell's atoms, the primitive cell's
///                     repeated in `a1`-slowest order
///
/// Returns a dict with: energies (n,), energies_ev (n,),
/// oscillator_strengths (n,), oscillator_strengths_velocity (n,),
/// transition_dipoles (n, 3), dominant (list per state of
/// {from, to, amplitude, channel} dicts), method, spin, unrestricted,
/// n_occupied, n_virtual, n_occupied_beta, n_virtual_beta, and
/// excited_gradient (None, or {state, excitation_gradient (N,3),
/// total_gradient (N,3), z_residual}).
/// excited_hessian (None, or {state, omega_hessian (3N,3N), total_hessian
/// (3N,3N), permutation_asymmetry, frequencies_cm, projected_cm}).
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None, n_states = 5,
    method = None, triplets = false, tolerance = None, gradient_state = None, hessian_state = None, efield = None,
    cell = None, scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None,
    kpoints = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false,
    time_odd_exchange = false, diffuse = false, memory_limit_mib = None, excitation_shifts = None))]
#[allow(clippy::too_many_arguments)]
fn excitations<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    n_states: usize,
    method: Option<String>,
    triplets: bool,
    tolerance: Option<f64>,
    gradient_state: Option<usize>,
    hessian_state: Option<usize>,
    efield: Option<[f64; 3]>,
    cell: Option<PyReadonlyArray2<'py, f64>>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    // Solvation IS offered here even though this entry point also accepts a
    // cell: the combination is refused inside the SCF with a typed error, so
    // the molecular case gains the feature and the periodic case gets a clear
    // message rather than an API that silently cannot express it.
    solvent: Option<String>,
    solvent_params: Option<String>,
    kpoints: Option<[usize; 3]>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
    time_odd_exchange: bool,
    diffuse: bool,
    memory_limit_mib: Option<u64>,
    excitation_shifts: Option<std::collections::BTreeMap<String, Vec<f64>>>,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::response::{TdMethod, TdOptions, TdSpin};

    let atoms = build_atoms(&numbers, &positions)?;
    let params_dir = resolve_params(params)?;
    let store = params_dir.load().map_err(to_py_err)?;
    let mut molecule =
        Molecule::with_charge_and_multiplicity(atoms, charge, uhf + 1).map_err(to_py_err)?;
    if cell.is_some() && efield.is_some() {
        // The periodic field response exists (the d/dk route); a FINITE
        // applied field in the periodic SCF does not.
        return Err(PyValueError::new_err(
            "a finite applied electric field is not part of the periodic SCF: a uniform \
             field under PBC is a d/dk (Berry-phase) perturbation, not a -F.r term that \
             can be added to the Fock matrix. The periodic field RESPONSE is implemented \
             — dielectric_tensor(), born_charges(source='dfpt'), berry_polarization() — \
             so use those for a field property, or drop efield=",
        ));
    }
    let calculator = GxtbCalculator::new(store);
    let mut options = GeneratedScfOptions::default();
    options.electric_field = efield;
    apply_scf_conditions(
        &mut options,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer.as_deref(),
        etemp,
    )?;
    options.settle_degenerate_shell = !keep_degenerate_state;
    apply_saddle_options(&mut options, saddle_check.as_deref(), descend_saddle)?;
    apply_solvation(
        &mut options,
        &params_dir,
        solvent.as_deref(),
        solvent_params.as_deref(),
    )?;
    apply_cpcmx(&mut options, &params_dir, cpcmx.as_deref(), cpcmx_mode.as_deref())?;
    warn_conductor_property(py, &options, Some("excitations"))?;

    molecule = on_crystal(molecule, &mut options, cell.as_ref(), kpoints)?;

    let options = with_nn_model("excitations", nn_model.as_deref(), &molecule, options)?;
    let td = TdOptions {
        n_states,
        method: match method.as_deref() {
            None | Some("tda") => TdMethod::Tda,
            Some("rpa") => TdMethod::Rpa,
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "unknown TD method '{other}' (use 'tda' or 'rpa')"
                )));
            }
        },
        spin: if triplets {
            TdSpin::Triplet
        } else {
            TdSpin::Singlet
        },
        tolerance: tolerance.unwrap_or(TdOptions::default().tolerance),
        include_antisym_exchange: time_odd_exchange,
        ..TdOptions::default()
    };

    if n_states == 0 {
        return Err(PyValueError::new_err("n_states must be a positive integer"));
    }
    for (name, selected) in [("gradient_state", gradient_state), ("hessian_state", hessian_state)] {
        if selected.is_some_and(|index| index > n_states) {
            return Err(PyValueError::new_err(format!("{name} exceeds n_states={n_states}")));
        }
    }
    if gradient_state == Some(0) {
        return Err(PyValueError::new_err("gradient_state is 1-based (S1 = 1)"));
    }
    if hessian_state == Some(0) {
        return Err(PyValueError::new_err("hessian_state is 1-based (S1 = 1)"));
    }
    let diffuse = diffuse_options(
        diffuse,
        memory_limit_mib,
        &crate::response::ResponseSolverConfig::DEFAULT,
    )?;
    if excitation_shifts.is_some() && diffuse.is_none() {
        return Err(PyValueError::new_err("excitation_shifts requires diffuse=True"));
    }
    if let Some(diffuse) = diffuse {
        if hessian_state.is_some() {
            return Err(PyValueError::new_err(
                "diffuse=True gives excitation energies, strengths and gradients; it does not \
                 take hessian_state",
            ));
        }
        if gradient_state.is_some() && excitation_shifts.is_some() {
            return Err(PyValueError::new_err(
                "gradient_state with diffuse=True does not take excitation_shifts",
            ));
        }
        let shifts = excitation_shifts.map(excitation_shift_lists).transpose()?;
        let (solved, lines) = capture_solver_warnings(|| match gradient_state {
            Some(state) => crate::response::diffuse::diffuse_excited_gradient(
                &calculator, &molecule, &options, &diffuse, &td, state - 1,
            )
            .map(|(result, gradient)| (result, Some((state, gradient)))),
            None => crate::response::diffuse::diffuse_excitations(
                &calculator, &molecule, &options, &diffuse, &td, shifts.as_ref(),
            )
            .map(|result| (result, None)),
        });
        let (result, gradient) = solved.map_err(to_py_err)?;
        let out = diffuse_excitations_dict(py, &result)?;
        out.set_item("time_odd_exchange", time_odd_exchange)?;
        let mut residual = result.max_residual;
        let mut converged = result.max_residual <= td.tolerance;
        match &gradient {
            Some((state, gradient)) => {
                out.set_item("excited_gradient", excited_gradient_dict(py, *state, gradient)?)?;
                residual = residual.max(gradient.z_residual);
                converged &= gradient.converged;
            }
            None => out.set_item("excited_gradient", py.None())?,
        }
        set_solve_report(py, Some(&out), Some(converged), Some(residual), &lines)?;
        return Ok(out);
    }
    let (solved, solver_lines) = capture_solver_warnings(|| match gradient_state {
        Some(state_1based) => calculator
            .excited_state_gradient(&molecule, &options, &td, state_1based - 1)
            .map(|(result, gradient)| (result, Some((state_1based, gradient)))),
        None => calculator
            .excitations(&molecule, &options, &td)
            .map(|result| (result, None)),
    });
    let (result, excited_gradient) = solved.map_err(to_py_err)?;
    // The Hessian solves its own SCF + TD inside `excited_state_hessian`
    // (derivative buffers), like the gradient route above.
    let hessian = match hessian_state {
        Some(state_1based) => Some(
            crate::response::excited_hessian::excited_state_hessian(
                &calculator,
                &molecule,
                &options,
                &td,
                state_1based - 1,
                &crate::response::ResponseSolverConfig::default(),
            )
            .map_err(to_py_err)?,
        ),
        None => None,
    };

    let out = PyDict::new(py);
    let energies: Vec<f64> = result.states.iter().map(|s| s.omega).collect();
    let energies_ev: Vec<f64> = result.states.iter().map(|s| s.omega_ev()).collect();
    let f_len: Vec<f64> = result
        .states
        .iter()
        .map(|s| s.oscillator_strength)
        .collect();
    let f_vel: Vec<f64> = result
        .states
        .iter()
        .map(|s| s.oscillator_strength_velocity)
        .collect();
    let dipoles: Vec<Vec<f64>> = result
        .states
        .iter()
        .map(|s| s.transition_dipole.to_vec())
        .collect();
    out.set_item("energies", PyArray1::from_vec(py, energies))?;
    out.set_item("energies_ev", PyArray1::from_vec(py, energies_ev))?;
    out.set_item("oscillator_strengths", PyArray1::from_vec(py, f_len))?;
    out.set_item(
        "oscillator_strengths_velocity",
        PyArray1::from_vec(py, f_vel),
    )?;
    out.set_item(
        "transition_dipoles",
        PyArray2::from_vec2(py, &dipoles).map_err(|err| PyValueError::new_err(err.to_string()))?,
    )?;
    let dominant = pyo3::types::PyList::empty(py);
    for state in &result.states {
        let entries = pyo3::types::PyList::empty(py);
        for transition in &state.dominant {
            let entry = PyDict::new(py);
            entry.set_item("from", transition.from)?;
            entry.set_item("to", transition.to)?;
            entry.set_item("amplitude", transition.amplitude)?;
            entry.set_item(
                "channel",
                match transition.channel {
                    crate::response::SpinChannel::Restricted => "restricted",
                    crate::response::SpinChannel::Alpha => "alpha",
                    crate::response::SpinChannel::Beta => "beta",
                },
            )?;
            entries.append(entry)?;
        }
        dominant.append(entries)?;
    }
    out.set_item("dominant", dominant)?;
    out.set_item(
        "method",
        match result.method {
            TdMethod::Tda => "tda",
            TdMethod::Rpa => "rpa",
        },
    )?;
    out.set_item(
        "spin",
        match result.spin {
            TdSpin::Singlet => "singlet",
            TdSpin::Triplet => "triplet",
        },
    )?;
    out.set_item("unrestricted", result.unrestricted)?;
    out.set_item("time_odd_exchange", time_odd_exchange)?;
    out.set_item("n_occupied", result.n_occupied)?;
    out.set_item("n_virtual", result.n_virtual)?;
    out.set_item("n_occupied_beta", result.n_occupied_beta)?;
    out.set_item("n_virtual_beta", result.n_virtual_beta)?;
    // Kept before the match consumes the gradient: the Z-vector residual is
    // part of the design §2.2 verdict below.
    let z_residual = excited_gradient
        .as_ref()
        .map(|(_, gradient)| gradient.z_residual);
    match excited_gradient {
        Some((state_1based, gradient)) => {
            let entry = excited_gradient_dict(py, state_1based, &gradient)?;
            out.set_item("excited_gradient", entry)?;
        }
        None => out.set_item("excited_gradient", py.None())?,
    }
    match &hessian {
        Some(hessian) => {
            let frequencies =
                crate::response::excited_hessian::excited_state_frequencies_in_field(
                    hessian,
                    &molecule,
                    options.electric_field,
                )
                .map_err(to_py_err)?;
            let entry = PyDict::new(py);
            entry.set_item("state", hessian_state.expect("requested"))?;
            let omega_rows: Vec<Vec<f64>> = (0..hessian.omega_hessian.nrows())
                .map(|r| {
                    (0..hessian.omega_hessian.ncols())
                        .map(|c| hessian.omega_hessian[(r, c)])
                        .collect()
                })
                .collect();
            entry.set_item(
                "omega_hessian",
                PyArray2::from_vec2(py, &omega_rows)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?,
            )?;
            let total_rows: Vec<Vec<f64>> = (0..hessian.total_hessian.nrows())
                .map(|r| {
                    (0..hessian.total_hessian.ncols())
                        .map(|c| hessian.total_hessian[(r, c)])
                        .collect()
                })
                .collect();
            entry.set_item(
                "total_hessian",
                PyArray2::from_vec2(py, &total_rows)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?,
            )?;
            entry.set_item("permutation_asymmetry", hessian.permutation_asymmetry)?;
            entry.set_item(
                "frequencies_cm",
                PyArray1::from_vec(py, frequencies.frequencies_cm.clone()),
            )?;
            entry.set_item(
                "projected_cm",
                PyArray1::from_vec(py, frequencies.projected_cm.clone()),
            )?;
            entry.set_item("converged", hessian.converged)?;
            entry.set_item("max_residual", hessian.max_residual)?;
            out.set_item("excited_hessian", entry)?;
        }
        None => out.set_item("excited_hessian", py.None())?,
    }
    // design §2.2. `TdResult` has no `converged` field, but it carries the
    // quantity the flag IS: the Davidson eigensolve converged exactly when its
    // worst residual is inside the tolerance it was asked for. When an
    // excited-state gradient was also requested, its Z-vector solve has to
    // clear the standard acceptance threshold too — a converged excitation
    // energy with a stalled Z vector is a wrong GRADIENT under a right energy.
    let davidson_ok = result.max_residual <= td.tolerance;
    let accept = crate::response::ResponseSolverConfig::DEFAULT.accept_residual;
    let z_ok = z_residual.is_none_or(|residual| residual <= accept);
    let h_ok = hessian
        .as_ref()
        .is_none_or(|h| h.converged && h.max_residual <= accept);
    let worst_residual = hessian
        .as_ref()
        .map(|h| result.max_residual.max(h.max_residual))
        .map(|worst| {
            z_residual
                .map(|residual| worst.max(residual))
                .unwrap_or(worst)
        })
        .unwrap_or_else(|| {
            z_residual
                .map(|residual| result.max_residual.max(residual))
                .unwrap_or(result.max_residual)
        });
    set_solve_report(
        py,
        Some(&out),
        Some(davidson_ok && z_ok && h_ok),
        Some(worst_residual),
        &solver_lines,
    )?;
    Ok(out)
}

/// ECD rotatory strengths `R_n` of the TD excited states, in BOTH gauges
/// (design §8 magnetic follow-up, ECD rotatory strengths). Molecules only; a
/// crystal has no gauge origin and is served by `td_ecd_giao`.
///
/// `R = Im(⟨0|μ̂|n⟩·⟨n|m̂|0⟩)` with `μ̂ = −r̂` and `m̂ = −L̂/2c`, referred to ONE
/// global gauge origin (`origin`, bohr, default the coordinate origin).
/// `rotatory_velocity_*` does NOT depend on that origin; `rotatory_length_*`
/// does, by `+(1/2c)·d·(e × w)` for a shift `e` — the difference is a measure
/// of basis incompleteness, not a knob. The `gauge_ratio` column
/// (velocity/length) is `[experimental]`: the two gauges agree only in a
/// complete basis.
///
/// Extra arguments over `excitations`: `origin` (3 floats, bohr).
/// `gradient_state` is not offered here — the ECD moments must be contracted
/// against the amplitudes of the state they were solved from.
///
/// Returns a dict with: `omega` (n,) Eh, `omega_ev` (n,), `wavelength_nm`
/// (n,), `rotatory_length` / `rotatory_velocity` (n,, atomic units),
/// `rotatory_length_cgs` / `rotatory_velocity_cgs` (n,, 10⁻⁴⁰ esu² cm²),
/// `oscillator_strength` / `oscillator_strength_velocity` (n,),
/// `electric_dipole` (n, 3), `magnetic_dipole` (n, 3; the IMAGINARY part of
/// `⟨n|m̂|0⟩`), `velocity_dipole` (n, 3), `gauge_ratio` (list of float|None),
/// `origin` (3,), `au_to_cgs_1e40`, `method`, `spin`, `unrestricted`,
/// `excitation_space_dim`, `manifold_complete`, `sum_rotatory_length`,
/// `max_abs_rotatory_length`, `messages`, plus the design §2.2 report
/// (`converged`, `max_residual`, `warnings`).
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None, n_states = 5,
    method = None, triplets = false, tolerance = None, origin = None, efield = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false, time_odd_exchange = false))]
#[allow(clippy::too_many_arguments)]
fn td_ecd<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    n_states: usize,
    method: Option<String>,
    triplets: bool,
    tolerance: Option<f64>,
    origin: Option<[f64; 3]>,
    efield: Option<[f64; 3]>,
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
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
    time_odd_exchange: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::response::{TdMethod, TdOptions, TdSpin};

    let atoms = build_atoms(&numbers, &positions)?;
    let params_dir = resolve_params(params)?;
    let store = params_dir.load().map_err(to_py_err)?;
    let molecule =
        Molecule::with_charge_and_multiplicity(atoms, charge, uhf + 1).map_err(to_py_err)?;
    let calculator = GxtbCalculator::new(store);
    let mut options = GeneratedScfOptions::default();
    options.electric_field = efield;
    apply_scf_conditions(
        &mut options,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer.as_deref(),
        etemp,
    )?;
    options.settle_degenerate_shell = !keep_degenerate_state;
    apply_saddle_options(&mut options, saddle_check.as_deref(), descend_saddle)?;
    apply_solvation(
        &mut options,
        &params_dir,
        solvent.as_deref(),
        solvent_params.as_deref(),
    )?;
    apply_cpcmx(&mut options, &params_dir, cpcmx.as_deref(), cpcmx_mode.as_deref())?;
    warn_conductor_property(py, &options, Some("td_ecd"))?;
    let options = with_nn_model("td_ecd", nn_model.as_deref(), &molecule, options)?;
    let td = TdOptions {
        n_states,
        method: match method.as_deref() {
            None | Some("tda") => TdMethod::Tda,
            Some("rpa") => TdMethod::Rpa,
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "unknown TD method '{other}' (use 'tda' or 'rpa')"
                )));
            }
        },
        spin: if triplets {
            TdSpin::Triplet
        } else {
            TdSpin::Singlet
        },
        tolerance: tolerance.unwrap_or(TdOptions::default().tolerance),
        include_antisym_exchange: time_odd_exchange,
        ..TdOptions::default()
    };
    let ecd = crate::magnetic::EcdOptions {
        origin: origin.unwrap_or([0.0; 3]),
    };
    let (solved, solver_lines) = capture_solver_warnings(|| {
        crate::magnetic::td_ecd(&calculator, &molecule, &options, &td, &ecd)
    });
    let (_, spectrum) = solved.map_err(to_py_err)?;

    let out = PyDict::new(py);
    let column = |pick: &dyn Fn(&crate::magnetic::EcdState) -> f64| -> Vec<f64> {
        spectrum.states.iter().map(pick).collect()
    };
    out.set_item("omega", PyArray1::from_vec(py, column(&|s| s.omega)))?;
    out.set_item("omega_ev", PyArray1::from_vec(py, column(&|s| s.omega_ev)))?;
    out.set_item(
        "wavelength_nm",
        PyArray1::from_vec(py, column(&|s| s.wavelength_nm)),
    )?;
    out.set_item(
        "rotatory_length",
        PyArray1::from_vec(py, column(&|s| s.rotatory_length)),
    )?;
    out.set_item(
        "rotatory_velocity",
        PyArray1::from_vec(py, column(&|s| s.rotatory_velocity)),
    )?;
    out.set_item(
        "rotatory_length_cgs",
        PyArray1::from_vec(py, column(&|s| s.rotatory_length_cgs)),
    )?;
    out.set_item(
        "rotatory_velocity_cgs",
        PyArray1::from_vec(py, column(&|s| s.rotatory_velocity_cgs)),
    )?;
    out.set_item(
        "oscillator_strength",
        PyArray1::from_vec(py, column(&|s| s.oscillator_strength)),
    )?;
    out.set_item(
        "oscillator_strength_velocity",
        PyArray1::from_vec(py, column(&|s| s.oscillator_strength_velocity)),
    )?;
    let vector_columns: [(&str, fn(&crate::magnetic::EcdState) -> [f64; 3]); 3] = [
        ("electric_dipole", |s| s.electric_dipole),
        ("magnetic_dipole", |s| s.magnetic_dipole),
        ("velocity_dipole", |s| s.velocity_dipole),
    ];
    for (key, pick) in vector_columns {
        let rows: Vec<Vec<f64>> = spectrum.states.iter().map(|s| pick(s).to_vec()).collect();
        out.set_item(
            key,
            PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))?,
        )?;
    }
    let ratios = pyo3::types::PyList::empty(py);
    for state in &spectrum.states {
        match state.gauge_ratio {
            Some(value) => ratios.append(value)?,
            None => ratios.append(py.None())?,
        }
    }
    out.set_item("gauge_ratio", ratios)?;
    out.set_item("origin", PyArray1::from_vec(py, spectrum.origin.to_vec()))?;
    out.set_item("au_to_cgs_1e40", crate::magnetic::ROTATORY_AU_TO_CGS_1E40)?;
    out.set_item(
        "method",
        match spectrum.method {
            TdMethod::Tda => "tda",
            TdMethod::Rpa => "rpa",
        },
    )?;
    out.set_item(
        "spin",
        match spectrum.spin {
            TdSpin::Singlet => "singlet",
            TdSpin::Triplet => "triplet",
        },
    )?;
    out.set_item("unrestricted", spectrum.unrestricted)?;
    out.set_item("time_odd_exchange", time_odd_exchange)?;
    out.set_item("excitation_space_dim", spectrum.excitation_space_dim)?;
    out.set_item("manifold_complete", spectrum.manifold_complete)?;
    out.set_item("sum_rotatory_length", spectrum.sum_rotatory_length)?;
    out.set_item("max_abs_rotatory_length", spectrum.max_abs_rotatory_length)?;
    out.set_item("messages", spectrum.messages.clone())?;
    out.set_item("warnings", spectrum.warnings.clone())?;
    set_solve_report(
        py,
        Some(&out),
        Some(spectrum.converged),
        Some(spectrum.max_residual),
        &solver_lines,
    )?;
    Ok(out)
}

/// Static dipole polarizability via CPHF/UCPHF linear response (a.u.).
///
/// Returns a dict with `tensor` (3, 3), `isotropic`, and the design §2.2
/// convergence report: `converged`, `max_residual` (the worst relative CG
/// residual over the three field solves) and `warnings`.
/// Pass `magnetic_field` in Gaussian atomic units to linearize the complex
/// finite-field SCF. The electronic temperature applies to that same SCF.
///
/// The six `response_*` solver keywords (module docs, "The response-solver
/// keywords") drive the CG loop here. They exist so the convergence-report
/// policy is TESTABLE from Python and ASE, exactly as
/// `response::polarizability`'s own gate tests it in Rust: with
/// `response_max_iterations=1` the solves do not converge, the tensor is still
/// returned, `converged` is `False`, and every `WARNING [cpscf]` line is in
/// `warnings` and raised as a Python `UserWarning`. Lower a threshold for that
/// purpose only — a capped or loosened solve is a deliberately wrong number.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None, efield = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None,
    response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None,
    magnetic_field = None, cpcmx = None, cpcmx_mode = None, *, diffuse = false,
    memory_limit_mib = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn polarizability<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    efield: Option<[f64; 3]>,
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
    magnetic_field: Option<[f64; 3]>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    diffuse: bool,
    memory_limit_mib: Option<u64>,
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let atoms = build_atoms(&numbers, &positions)?;
    let params_dir = resolve_params(params)?;
    let store = params_dir.load().map_err(to_py_err)?;
    let molecule =
        Molecule::with_charge_and_multiplicity(atoms, charge, uhf + 1).map_err(to_py_err)?;
    let calculator = GxtbCalculator::new(store);
    let mut options = GeneratedScfOptions::default();
    options.electric_field = efield;
    apply_scf_conditions(
        &mut options,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer.as_deref(),
        etemp,
    )?;
    options.settle_degenerate_shell = !keep_degenerate_state;
    apply_saddle_options(&mut options, saddle_check.as_deref(), descend_saddle)?;
    apply_solvation(
        &mut options,
        &params_dir,
        solvent.as_deref(),
        solvent_params.as_deref(),
    )?;
    apply_cpcmx(&mut options, &params_dir, cpcmx.as_deref(), cpcmx_mode.as_deref())?;
    if let Some(field) = magnetic_field {
        let mut request = crate::magnetic::MagneticFieldRequest::new(field);
        request.options.include_zero_field_reference = false;
        if let Some(kt) = options.scf.electronic_kt {
            request.options.scf.electronic_kt = kt;
        }
        if let Some(max_cycles) = scf_max_cycles {
            request.options.scf.max_cycles = max_cycles;
        }
        if let Some(energy_tolerance) = scf_energy_tol {
            request.options.scf.energy_tolerance = energy_tolerance;
        }
        if let Some(residual_tolerance) = scf_residual_tol {
            request.options.scf.residual_tolerance = residual_tolerance;
        }
        options.magnetic_field = Some(request);
    }
    let options = with_nn_model("polarizability", nn_model.as_deref(), &molecule, options)?;
    let solver_config = response_solver_config(ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: response_accept_residual,
        divergence_factor: response_divergence_factor,
        min_denominator: response_min_denominator,
        preconditioner_floor: response_preconditioner_floor,
    })?;
    if let Some(diffuse) = diffuse_options(diffuse, memory_limit_mib, &solver_config)? {
        let (solved, lines) = capture_solver_warnings(|| {
            crate::response::diffuse::diffuse_polarizability(
                &calculator, &molecule, &options, &diffuse,
            )
        });
        let alpha = solved.map_err(to_py_err)?;
        let out = PyDict::new(py);
        let rows: Vec<Vec<f64>> = alpha.tensor.iter().map(|row| row.to_vec()).collect();
        out.set_item(
            "tensor",
            PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))?,
        )?;
        out.set_item("isotropic", alpha.isotropic())?;
        out.set_item("added_functions", alpha.added_functions)?;
        out.set_item("dropped_functions", alpha.dropped_functions)?;
        set_solve_report(
            py,
            Some(&out),
            Some(alpha.converged),
            Some(alpha.max_residual),
            &lines,
        )?;
        return Ok(out);
    }
    // The same two steps `calculator.static_polarizability` takes, opened up
    // so the solver config can be handed in (design §2.2's artificial
    // non-convergence route). `include_derivative_buffers = false` is the
    // library entry's own choice — the field response needs no geometry
    // derivative buffers — and is repeated here rather than inferred.
    let mut response_options = options.clone();
    response_options.include_derivative_buffers = false;
    let (solved, lines) = capture_solver_warnings(|| {
        let mut generated = calculator.generate_scf_state(&molecule, response_options.clone())?;
        crate::response::polarizability::static_polarizability_with_config(
            &mut generated,
            &response_options,
            &solver_config,
        )
    });
    let alpha = solved.map_err(to_py_err)?;
    let out = PyDict::new(py);
    let rows: Vec<Vec<f64>> = alpha.tensor.iter().map(|row| row.to_vec()).collect();
    out.set_item(
        "tensor",
        PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))?,
    )?;
    out.set_item("isotropic", alpha.isotropic())?;
    // The result type is the authority on `converged`; the sink lines are
    // merged in so a warning emitted by a nested solve that does not travel
    // in `alpha.warnings` is still surfaced.
    let mut warnings = alpha.warnings.clone();
    for line in lines {
        if !warnings.contains(&line) {
            warnings.push(line);
        }
    }
    set_solve_report(
        py,
        Some(&out),
        Some(alpha.converged),
        Some(alpha.max_cg_residual),
        &warnings,
    )?;
    Ok(out)
}

/// Run the gxtb-rs command line on the given arguments (without argv[0]),
/// returning the exit code.
///
/// This is what backs the `gxtb-rs` console script that `pip install
/// gxtb-rs-python` provides: the SAME parser and behaviour as the native
/// binary, because both call [`crate::cli::run_cli`]. Output goes to the
/// process stdout/stderr, exactly as the binary's does.
#[pyfunction]
fn cli_main(args: Vec<String>) -> i32 {
    crate::cli::run_cli(args)
}

/// The `gxtb-rs-train` command line, for the console script of the same name.
///
/// Included in every Python extension, alongside the inference CLI.
#[pyfunction]
fn train_cli_main(args: Vec<String>) -> i32 {
    crate::nn::cli::main(&args)
}

/// The three-surface feature registry, as a list of dicts.
///
/// This is [`crate::features::feature_registry`] verbatim — the SAME rows the
/// Rust wiring tests read. Exposing it makes the registry the single source of
/// truth for the Python and ASE test suites too: `python/tests` iterates these
/// rows instead of carrying its own hand-kept copy of the name lists, so a
/// feature added on the Rust side is covered on all three surfaces by
/// construction rather than by remembering to edit three files (design §11c,
/// Surface completion / a compliance review).
///
/// Each dict has:
///
/// * `id` — the stable kebab-case identifier (the CLI flag where one exists);
/// * `rust_entry` — the library entry point the other two surfaces wrap;
/// * `python_name` — `gxtb_rs.<name>`, or `None`;
/// * `ase_name` — the ASE property or `GxTB` method, or `None` for the
///   constructor-keyword options and the features ASE cannot carry;
/// * `status` — `"wired"` or `"not-wired"`;
/// * `reason` — `None` when wired, otherwise WHY it is not on all three
///   surfaces (never a placeholder; a Rust test rejects stub reasons).
#[pyfunction]
fn feature_registry(py: Python<'_>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    let mut rows = Vec::with_capacity(crate::features::feature_registry().len());
    for feature in crate::features::feature_registry() {
        let row = PyDict::new(py);
        row.set_item("id", feature.id)?;
        row.set_item("rust_entry", feature.rust_entry)?;
        row.set_item("python_name", feature.python_name)?;
        row.set_item("ase_name", feature.ase_name)?;
        match feature.status {
            crate::features::WiringStatus::Wired => {
                row.set_item("status", "wired")?;
                row.set_item("reason", py.None())?;
            }
            crate::features::WiringStatus::NotWired { reason } => {
                row.set_item("status", "not-wired")?;
                row.set_item("reason", reason)?;
            }
        }
        rows.push(row);
    }
    Ok(rows)
}

// ===========================================================================
// design §11c (the surface-wiring backlog) — one Python entry point per implemented feature.
//
// Everything below is ATOMIC UNITS, like the rest of this module. Rank-3 and
// rank-4 tensors come back as NESTED PYTHON LISTS rather than numpy arrays
// (the numpy crate builds 1-D and 2-D arrays only); `np.asarray(...)` on them
// gives the documented shape, which is what the `gxtb_native` wrappers do.
//
// Every feature whose library entry point is a `…Report` returns its
// `messages` and `warnings` lists verbatim. Those are not decoration: the
// `--phonons-band` withhold rule, the TOEC integrability bound and the VPT2
// resonance verdict all live there, and a caller that ignores them can read a
// plausible number that the library has already flagged as meaningless.
// ===========================================================================

/// Row-major `Vec<Vec<f64>>` view of a [`crate::matrix::Matrix`].
fn matrix_rows(matrix: &crate::matrix::Matrix) -> Vec<Vec<f64>> {
    (0..matrix.nrows())
        .map(|row| (0..matrix.ncols()).map(|col| matrix[(row, col)]).collect())
        .collect()
}

/// A list of matrices as nested lists (`np.asarray` -> `(n, nrows, ncols)`).
fn matrices_to_nested(matrices: &[crate::matrix::Matrix]) -> Vec<Vec<Vec<f64>>> {
    matrices.iter().map(matrix_rows).collect()
}

/// A `3x3` array as nested lists.
fn tensor3x3(tensor: &[[f64; 3]; 3]) -> Vec<Vec<f64>> {
    tensor.iter().map(|row| row.to_vec()).collect()
}

/// Attach a report's `messages` / `warnings` to the returned dict.
fn set_report_log(
    out: &Bound<'_, PyDict>,
    messages: &[String],
    warnings: &[String],
) -> PyResult<()> {
    out.set_item("messages", messages.to_vec())?;
    out.set_item("warnings", warnings.to_vec())?;
    Ok(())
}

/// The lattice of a `(3, 3)` row-vector array in BOHR.
fn lattice_from_array(cell: &PyReadonlyArray2<'_, f64>) -> PyResult<crate::periodic::Lattice> {
    lattice_from_array_with_periodicity(cell, crate::molecule::Periodicity::BULK)
}

fn lattice_from_array_with_periodicity(
    cell: &PyReadonlyArray2<'_, f64>,
    periodicity: crate::molecule::Periodicity,
) -> PyResult<crate::periodic::Lattice> {
    let view = cell.as_array();
    if view.shape() != [3, 3] {
        return Err(PyValueError::new_err(format!(
            "cell must have shape (3, 3), got {:?}",
            view.shape()
        )));
    }
    let mut vectors = [[0.0; 3]; 3];
    for (row, out) in vectors.iter_mut().enumerate() {
        for (axis, value) in out.iter_mut().enumerate() {
            *value = view[[row, axis]];
        }
    }
    crate::periodic::Lattice::with_periodicity(vectors, periodicity).map_err(to_py_err)
}

/// Calculator + molecule + SCF options for a MOLECULAR feature entry point.
#[allow(clippy::too_many_arguments)]
fn molecular_setup(
    numbers: &PyReadonlyArray1<'_, i64>,
    positions: &PyReadonlyArray2<'_, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    efield: Option<[f64; 3]>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    solvent: Option<String>,
    solvent_params: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<(GxtbCalculator, Molecule, GeneratedScfOptions)> {
    let atoms = build_atoms(numbers, positions)?;
    let params_dir = resolve_params(params)?;
    let store = params_dir.load().map_err(to_py_err)?;
    let molecule =
        Molecule::with_charge_and_multiplicity(atoms, charge, uhf + 1).map_err(to_py_err)?;
    let calculator = GxtbCalculator::new(store);
    let mut options = GeneratedScfOptions::default();
    options.electric_field = efield;
    apply_scf_conditions(
        &mut options,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer.as_deref(),
        etemp,
    )?;
    options.settle_degenerate_shell = !keep_degenerate_state;
    apply_saddle_options(&mut options, saddle_check.as_deref(), descend_saddle)?;
    apply_solvation(
        &mut options,
        &params_dir,
        solvent.as_deref(),
        solvent_params.as_deref(),
    )?;
    Ok((calculator, molecule, options))
}

/// [`molecular_setup`] with the CPCM-X keywords. `property` names a result that
/// describes the conductor density in the post-SCF mode and is warned about;
/// `None` marks a result that includes the response of the restoring free
/// energy.
#[allow(clippy::too_many_arguments)]
fn property_setup(
    numbers: &PyReadonlyArray1<'_, i64>,
    positions: &PyReadonlyArray2<'_, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    efield: Option<[f64; 3]>,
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
    property: Option<&str>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<(GxtbCalculator, Molecule, GeneratedScfOptions)> {
    let params_dir = resolve_params(params.clone())?;
    let (calculator, molecule, mut options) = molecular_setup(
        numbers,
        positions,
        charge,
        uhf,
        params,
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
    apply_cpcmx(&mut options, &params_dir, cpcmx.as_deref(), cpcmx_mode.as_deref())?;
    warn_conductor_property(numbers.py(), &options, property)?;
    Ok((calculator, molecule, options))
}

/// The `warnings.warn` line of a property that a post-SCF CPCM-X request
/// evaluates on the conductor density alone.
fn warn_conductor_property(
    py: Python<'_>,
    options: &GeneratedScfOptions,
    property: Option<&str>,
) -> PyResult<()> {
    if let Some(property) = property
        && crate::solvation::cpcmx_post::requested(options)
    {
        let line = crate::solvation::restoring_strength::conductor_note(property);
        py.import("warnings")?.call_method1("warn", (line,))?;
    }
    Ok(())
}

/// Calculator + molecule + SCF options for a PERIODIC feature entry point.
///
/// No solvation keywords: ALPB/CPCM are cluster constructions (Born radii and
/// a solvent-accessible surface), so a periodic cell would get a plausible but
/// meaningless solvation free energy. Offering the keyword and ignoring it
/// would be worse than not offering it.
#[allow(clippy::too_many_arguments)]
/// The Born–von-Kármán supercell a periodic DERIVED property runs on for a
/// `kpoints` request (0.4.1). The property of the primitive cell on the
/// `N1×N2×N3` Γ-centred k grid IS the property of that supercell at Γ — the
/// folding identity the k-point SCF itself is built on (periodic/THEORY.md
/// §6). It runs at Γ of the supercell, NOT through the k-split
/// diagonalization: the strained, displaced and relaxed geometries these
/// properties visit are then exact whatever symmetry they keep, and no
/// response or Hessian code is asked to support a k stack. Returns the
/// supercell and the number of primitive cells in it (1 without a grid);
/// the callers divide their extensive results by it.
fn kpoint_supercell(
    molecule: Molecule,
    kpoints: Option<[usize; 3]>,
) -> PyResult<(Molecule, usize)> {
    match kpoints {
        None | Some([1, 1, 1]) => Ok((molecule, 1)),
        Some(grid) => {
            if grid.contains(&0) {
                return Err(PyValueError::new_err("kpoints entries must be at least 1"));
            }
            let supercell = crate::periodic::supercell(&molecule, grid).map_err(to_py_err)?;
            Ok((supercell, grid.iter().product()))
        }
    }
}

fn periodic_setup(
    numbers: &PyReadonlyArray1<'_, i64>,
    positions: &PyReadonlyArray2<'_, f64>,
    cell: &PyReadonlyArray2<'_, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
) -> PyResult<(GxtbCalculator, Molecule, GeneratedScfOptions)> {
    let atoms = build_atoms(numbers, positions)?;
    let params_dir = resolve_params(params)?;
    let lattice = lattice_from_array(cell)?;
    let store = params_dir.load().map_err(to_py_err)?;
    let molecule = Molecule::with_charge_and_multiplicity(atoms, charge, uhf + 1)
        .map_err(to_py_err)?
        .with_cell(lattice);
    let calculator = GxtbCalculator::new(store);
    let mut options = GeneratedScfOptions::default();
    apply_scf_conditions(
        &mut options,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer.as_deref(),
        etemp,
    )?;
    Ok((calculator, molecule, options))
}

/// Put a molecule of a uniform-magnetic-field property on a crystal lattice
/// and its Born–von Kármán torus. Without `cell` the molecule is unchanged.
fn on_crystal(
    molecule: Molecule,
    options: &mut GeneratedScfOptions,
    cell: Option<&PyReadonlyArray2<'_, f64>>,
    kpoints: Option<[usize; 3]>,
) -> PyResult<Molecule> {
    let Some(cell) = cell else {
        if kpoints.is_some() {
            return Err(PyValueError::new_err("kpoints needs a cell"));
        }
        return Ok(molecule);
    };
    if options.electric_field.is_some() || options.solvation.is_some() {
        return Err(PyValueError::new_err(
            "a periodic cell cannot be combined with a solvent or an electric field here",
        ));
    }
    let molecule = molecule.with_cell(lattice_from_array(cell)?);
    if kpoints.is_some_and(|grid| grid != [1; 3]) {
        options.kpoint_grid = kpoints;
    }
    Ok(kpoint_supercell(molecule, kpoints)?.0)
}

/// Refuse a non-positive BvK replication before anything expensive runs.
fn check_replication(replication: [usize; 3]) -> PyResult<()> {
    if replication.contains(&0) {
        return Err(PyValueError::new_err(
            "replication entries must be at least 1",
        ));
    }
    Ok(())
}

/// The first hyperpolarizability `beta(-w_sigma; w1, w2)` (a.u.).
///
/// `process` selects the frequency ARGUMENTS, not a different calculation:
/// `"static"` (the default) is `beta(0; 0, 0)` on the static route — the only
/// route that takes an open shell, a solvent or `nn_model=` — and the five
/// finite-frequency processes are `"shg"` (second-harmonic generation
/// `beta(-2w; w, w)`), `"eope"` (the electro-optic Pockels effect
/// `beta(-w; w, 0)`), `"or"` (optical rectification `beta(0; w, -w)`), `"sfg"`
/// (`beta(-(w1+w2); w1, w2)`) and `"dfg"` (`beta(-(w1-w2); w1, -w2)`). They are
/// one object at six sets of arguments, which is why there is one function.
/// `omega` (and `omega_2` for `"sfg"` / `"dfg"`) are MAGNITUDES in Hartree —
/// the process fixes the signs — required for every process but `"static"`,
/// which refuses one. A finite-frequency process is the analytic `2n+1`
/// assembly on three FIRST-ORDER legs per `|w|` group and no second-order
/// pair (six solves for shg / eope / or, nine for sfg / dfg), on a closed
/// shell or a collinear open shell (per spin since open-shell dynamic response), every
/// leg tested against the lowest RPA
/// excitation before any undamped solve. Positive damping (Hartree) selects
/// causal complex response and returns its absorptive part in tensor_imaginary.
///
/// Returns a dict: `tensor` (3, 3, 3), `process`, `label` (the standard
/// notation with the numbers in it), `input_frequencies`, `omega_sigma`,
/// `leg_frequencies`, `max_abs`, `vector_z`, `max_cg_residual`, `field_step`,
/// `route`, `solve_count`, `provenance`, `lowest_excitation` and
/// `resonance_margin` (`None` at static arguments), `kleinman_dispersion` (the
/// full 6-permutation residual: an ERROR BAR at static arguments, where it is
/// also returned as `permutation_asymmetry`, and a DISPERSION measure at
/// finite frequency, where `permutation_asymmetry` is deliberately absent),
/// and on a finite-frequency process `intrinsic_asymmetry` /
/// `intrinsic_comparisons` (the two INPUT legs swapped with their frequencies —
/// a GATE) and `overall_permutation_residual` / `overall_comparisons` (the
/// lossless overall permutation symmetry, MEASURED, with the count saying
/// whether the arguments gave anything to compare), plus the design §2.2 report.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    field_step = crate::response::hyperpolarizability::DEFAULT_FIELD_STEP,
    process = "static", omega = None, omega_2 = None, damping = None, efield = None,
    nn_model = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None,
    solvent_params = None, cpcmx = None, cpcmx_mode = None, time_odd_exchange = false, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn hyperpolarizability<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    field_step: f64,
    process: &str,
    omega: Option<f64>,
    omega_2: Option<f64>,
    damping: Option<f64>,
    efield: Option<[f64; 3]>,
    nn_model: Option<String>,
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
    time_odd_exchange: bool,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, mut options) = molecular_setup(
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
        apply_cpcmx(&mut options, &resolve_params(params)?, cpcmx.as_deref(), cpcmx_mode.as_deref())?;
    }
    // β is a pure FIELD derivative and the NN parameter shifts do not depend
    // on the field, so `d(shift)/dF = 0` and the 2n+1 assembly is EXACT under
    // a model — the same argument `response_derivatives` makes for `U^F` /
    // `dP/dF`. Before batch 12 this keyword did not exist, so ASE refused
    // `nn_model=` on `get_hyperpolarizability` rather than silently returning
    // baseline g-xTB under an NN label; the keyword is what lets that refusal
    // go away honestly.
    let model = load_nn_model(nn_model.as_deref(), &elements_of(&numbers))?;
    if let Some(model) = model.as_ref() {
        crate::nn::install_shifts(model, &molecule, &mut options).map_err(to_py_err)?;
    }
    warn_unverified("hyperpolarizability", nn_model.as_deref(), &options)?;
    if process != "static" {
        warn_unverified("hyperpolarizability at a frequency", nn_model.as_deref(), &options)?;
    }
    // Validate the process and incident frequencies before starting the SCF.
    use crate::response::dynamic_beta::{BetaFrequencies, DynamicBetaOptions};
    let beta_options = DynamicBetaOptions {
        damping,
        time_odd_exchange,
        ..DynamicBetaOptions::default()
    };
    beta_options.validate().map_err(to_py_err)?;
    for value in [omega, omega_2].into_iter().flatten() {
        if !value.is_finite() || value < 0.0 {
            return Err(PyValueError::new_err(format!(
                "omega is a finite frequency MAGNITUDE in Eh (the process fixes the signs), \
                 got {value}"
            )));
        }
    }
    let one = |name: &str| -> PyResult<f64> {
        if omega_2.is_some() {
            return Err(PyValueError::new_err(format!(
                "process={name:?} takes ONE frequency (omega=); omega_2= belongs to \"sfg\" / \
                 \"dfg\""
            )));
        }
        omega.ok_or_else(|| {
            PyValueError::new_err(format!(
                "process={name:?} is frequency-dependent and needs omega= (Eh); the static \
                 tensor is process=\"static\""
            ))
        })
    };
    let two = |name: &str| -> PyResult<(f64, f64)> {
        match (omega, omega_2) {
            (Some(w1), Some(w2)) => Ok((w1, w2)),
            _ => Err(PyValueError::new_err(format!(
                "process={name:?} needs TWO frequencies, omega= and omega_2= (Eh)"
            ))),
        }
    };
    let frequencies = match process {
        "static" => {
            if omega.is_some_and(|v| v != 0.0) || omega_2.is_some_and(|v| v != 0.0) {
                return Err(PyValueError::new_err(
                    "process=\"static\" takes no omega: drop it, or name the process the \
                     frequency belongs to (\"shg\", \"eope\", \"or\", \"sfg\", \"dfg\")",
                ));
            }
            // A damped or time-odd static request needs the dynamic driver.
            (damping.is_some() || time_odd_exchange).then(BetaFrequencies::static_limit)
        }
        "shg" => Some(BetaFrequencies::second_harmonic(one("shg")?)),
        "eope" => Some(BetaFrequencies::electro_optic(one("eope")?)),
        "or" => Some(BetaFrequencies::optical_rectification(one("or")?)),
        "sfg" => {
            let (w1, w2) = two("sfg")?;
            Some(BetaFrequencies::sum_frequency(w1, w2))
        }
        "dfg" => {
            let (w1, w2) = two("dfg")?;
            Some(BetaFrequencies::difference_frequency(w1, w2))
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "process={other:?} is not a process: use \"static\" (beta(0; 0, 0)), \"shg\" \
                 (beta(-2w; w, w)), \"eope\" (beta(-w; w, 0)), \"or\" (beta(0; w, -w)), \
                 \"sfg\" (beta(-(w1+w2); w1, w2)) or \"dfg\" (beta(-(w1-w2); w1, -w2))"
            )));
        }
    };
    let out = PyDict::new(py);
    out.set_item("process", process)?;
    out.set_item("time_odd_exchange", time_odd_exchange)?;
    if let Some(frequencies) = frequencies {
        // A finite-frequency process: the 2n+1 assembly on the paired
        // first-order legs, the only route there is at finite w.
        let (built, lines) = capture_solver_warnings(|| {
            crate::response::dynamic_beta::dynamic_first_hyperpolarizability(
                &calculator,
                &molecule,
                &options,
                &frequencies,
                &beta_options,
            )
        });
        let beta = built.map_err(to_py_err)?;
        let tensor: Vec<Vec<Vec<f64>>> = beta
            .tensor
            .iter()
            .map(|plane| plane.iter().map(|row| row.to_vec()).collect())
            .collect();
        out.set_item("tensor", tensor)?;
        if let Some(imaginary) = beta.tensor_imaginary {
            out.set_item("tensor_imaginary", imaginary)?;
            out.set_item("damping", beta.damping)?;
            out.set_item("vector_z_imaginary", beta.vector_z_imaginary())?;
        }
        out.set_item("label", beta.frequencies.label())?;
        out.set_item("input_frequencies", beta.frequencies.input.to_vec())?;
        out.set_item("omega_sigma", beta.omega_sigma)?;
        out.set_item(
            "leg_frequencies",
            beta.frequencies.leg_frequencies().to_vec(),
        )?;
        out.set_item("max_abs", beta.max_abs())?;
        out.set_item("vector_z", beta.vector_z())?;
        out.set_item("max_cg_residual", beta.max_cg_residual)?;
        out.set_item("field_step", 0.0)?;
        let route = if crate::solvation::cpcmx_post::requested(&options) {
            if beta.frequencies.is_static() && beta.damping.is_none() {
                "AnalyticPostScfTaylor"
            } else {
                "PostScfQuasiEnergy"
            }
        } else if beta.damping.is_some() {
            "DampedDensityResponse"
        } else if beta.frequencies.is_static() && options.resolved_electronic_kt() > 0.0 {
            "AnalyticThermalEquilibrium"
        } else if options.resolved_electronic_kt() > 0.0 {
            "UndampedEnsembleDensityResponse"
        } else {
            "Analytic2np1"
        };
        out.set_item("route", route)?;
        out.set_item("solve_count", beta.solve_count)?;
        out.set_item("provenance", format!("{:?}", beta.provenance))?;
        out.set_item("lowest_excitation", beta.lowest_excitation)?;
        out.set_item("resonance_margin", beta.resonance_margin)?;
        // Kleinman symmetry is NOT expected at finite frequency, so the full
        // permutation residual is returned as DISPERSION and deliberately not
        // as `permutation_asymmetry`, which on the static route is an error
        // bar — a reader who found the same key with a different meaning
        // would be misled by it.
        out.set_item("kleinman_dispersion", beta.kleinman_dispersion)?;
        out.set_item("intrinsic_asymmetry", beta.intrinsic_asymmetry)?;
        out.set_item("intrinsic_comparisons", beta.intrinsic_comparisons)?;
        out.set_item(
            "overall_permutation_residual",
            beta.overall_permutation_residual,
        )?;
        out.set_item("overall_comparisons", beta.overall_comparisons)?;
        let mut warnings = beta.warnings.clone();
        for line in lines {
            if !warnings.contains(&line) {
                warnings.push(line);
            }
        }
        set_solve_report(
            py,
            Some(&out),
            Some(beta.converged),
            Some(beta.max_cg_residual),
            &warnings,
        )?;
        return Ok(out);
    }
    let (built, lines) = capture_solver_warnings(|| {
        crate::response::static_hyperpolarizability(&calculator, &molecule, &options, field_step)
    });
    let beta = built.map_err(to_py_err)?;
    // The static arguments, spelled the way the finite-frequency dict spells
    // its own, so a caller looping over processes reads one shape.
    out.set_item("label", BetaFrequencies::static_limit().label())?;
    out.set_item("input_frequencies", vec![0.0_f64; 2])?;
    out.set_item("omega_sigma", 0.0_f64)?;
    out.set_item("leg_frequencies", vec![0.0_f64; 3])?;
    out.set_item("lowest_excitation", Option::<f64>::None)?;
    out.set_item("resonance_margin", Option::<f64>::None)?;
    // At static arguments the full permutation residual IS the error bar, and
    // it is returned under both names: `permutation_asymmetry` as before, and
    // `kleinman_dispersion` because it is the same number the finite-frequency
    // dict carries under that name.
    out.set_item("kleinman_dispersion", beta.permutation_asymmetry())?;
    let tensor: Vec<Vec<Vec<f64>>> = beta
        .tensor
        .iter()
        .map(|plane| plane.iter().map(|row| row.to_vec()).collect())
        .collect();
    out.set_item("tensor", tensor)?;
    out.set_item("max_abs", beta.max_abs())?;
    out.set_item("vector_z", beta.vector_z())?;
    out.set_item("permutation_asymmetry", beta.permutation_asymmetry())?;
    out.set_item("max_cg_residual", beta.max_cg_residual)?;
    // `field_step` is `0.0` on the analytic route, where no difference is
    // taken; `route` is what says which number is meaningful.
    out.set_item("field_step", beta.field_step)?;
    // analytic production β routes β to the symmetric 2n+1 assembly (three field solves,
    // no finite differences) wherever `analytic_beta_applies`, and falls back
    // to the six-displaced-SCF field difference otherwise. The two routes have
    // COMPLETELY different error budgets — machine precision on a converged
    // response versus O(h²) truncation — so which one ran is part of the
    // result, not a log line.
    out.set_item("route", format!("{:?}", beta.route))?;
    out.set_item("solve_count", beta.solve_count)?;
    out.set_item("provenance", format!("{:?}", beta.provenance))?;
    // design §2.2: the result type is the authority on `converged` and carries
    // the solver lines (plus the routing line when the fallback was taken);
    // the sink capture only adds anything a nested solve emitted separately.
    let mut warnings = beta.warnings.clone();
    for line in lines {
        if !warnings.contains(&line) {
            warnings.push(line);
        }
    }
    set_solve_report(
        py,
        Some(&out),
        Some(beta.converged),
        Some(beta.max_cg_residual),
        &warnings,
    )?;
    Ok(out)
}

/// The second hyperpolarizability `gamma(-w_sigma; w1, w2, w3)` (a.u.).
/// Molecular; a closed shell, or a collinear open shell (`uhf >= 1`) through
/// the per-spin engine (open-shell dynamic response, theory §24.11).
///
/// `process` selects the ARGUMENTS, not a different calculation: `"static"`
/// (the default) is `gamma(0; 0, 0, 0)`, `"thg"` is third-harmonic generation
/// `gamma(-3w; w, w, w)`, `"kerr"` is the optical Kerr effect
/// `gamma(-w; w, w, -w)` and `"dc-kerr"` is the electro-optical
/// `gamma(-w; w, 0, 0)`. They are one object at different arguments, which is
/// why there is one function; the static arguments reproduce the static route
/// BIT FOR BIT, in the same nine solves.
///
/// `omega` is a MAGNITUDE in Hartree — the process fixes the signs — and is
/// required for every process but `"static"`, which refuses one.
///
/// **Accuracy.** The static limit is EXACT (bit-identical to the static
/// route). At finite frequency every leg enters the assembly through its
/// SIGNED response `U(±omega) = Z ± omega Δ⁻¹Z` and every second-order pair
/// with its odd sector (theory §24.10, signed dynamic-response legs); against an
/// independent `alpha(omega)` field-difference oracle the finite-frequency
/// tensor agrees to the same floor as the static one on water (before
/// Signed dynamic-response legs it drifted as `omega^2`: 2.9e-3 relative at `omega = 0.04` Eh).
///
/// Undamped response checks the lowest excitation against every leg and pair.
/// A positive damping width in Hartree selects causal complex response. Each
/// incident field contributes this width to its sum-frequency response.
/// The imaginary tensor components are returned in tensor_imaginary.
///
/// Returns a dict: `tensor` (3, 3, 3, 3 nested lists), `process`, `label` (the
/// standard notation with the numbers in it), `input_frequencies`,
/// `omega_sigma`, `leg_frequencies`, `pair_frequencies`, `max_abs`,
/// `isotropic_average`, `solve_count`, `lowest_excitation`,
/// `resonance_margin`, `intrinsic_asymmetry` (a GATE — the three INPUT legs
/// permuted with their frequencies, which the assembly imposes),
/// `overall_permutation_residual` (the LOSSLESS overall permutation symmetry,
/// which the assembly does NOT impose: MEASURED, not gated, and an exact zero
/// when the arguments give nothing to compare — an OPEN QUESTION on the Kerr
/// arguments, where it grows as `w^2`), `kleinman_dispersion` (NOT an error at
/// finite frequency: it measures how much the tensor depends on which leg
/// carries which frequency), `provenance`, plus the design §2.2 report
/// `converged` / `max_residual` / `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    process = "static", omega = None, damping = None, efield = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None,
    solvent_params = None, nn_model = None, cpcmx = None, cpcmx_mode = None,
    time_odd_exchange = false, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn second_hyperpolarizability<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    process: &str,
    omega: Option<f64>,
    damping: Option<f64>,
    efield: Option<[f64; 3]>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    solvent: Option<String>,
    solvent_params: Option<String>,
    nn_model: Option<String>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    time_odd_exchange: bool,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::response::dynamic_hyperpolarizability::{DynamicGammaOptions, GammaFrequencies};
    let (calculator, molecule, mut options) = molecular_setup(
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
        apply_cpcmx(&mut options, &resolve_params(params)?, cpcmx.as_deref(), cpcmx_mode.as_deref())?;
    }
    if let Some(model) = load_nn_model(nn_model.as_deref(), &elements_of(&numbers))? {
        crate::nn::install_shifts(&model, &molecule, &mut options).map_err(to_py_err)?;
    }
    warn_unverified("second_hyperpolarizability", nn_model.as_deref(), &options)?;
    if process != "static" {
        warn_unverified("second_hyperpolarizability at a frequency", nn_model.as_deref(), &options)?;
    }
    // The SAME resolution the CLI does, and for the same reason: a static
    // request carrying a frequency, or a named process without one, is two
    // halves that disagree, and it must cost nothing to find that out.
    if let Some(value) = omega {
        if !value.is_finite() || value < 0.0 {
            return Err(PyValueError::new_err(format!(
                "omega is a finite frequency MAGNITUDE in Eh (the process fixes the signs), \
                 got {value}"
            )));
        }
    }
    let needs = |name: &str| -> PyResult<f64> {
        omega.ok_or_else(|| {
            PyValueError::new_err(format!(
                "process={name:?} is frequency-dependent and needs omega= (Eh); the static \
                 tensor is process=\"static\""
            ))
        })
    };
    let frequencies = match process {
        "static" => {
            if omega.is_some_and(|value| value != 0.0) {
                return Err(PyValueError::new_err(
                    "process=\"static\" takes no omega: drop it, or name the process the \
                     frequency belongs to (\"thg\", \"kerr\", \"dc-kerr\")",
                ));
            }
            GammaFrequencies::static_limit()
        }
        "thg" => GammaFrequencies::third_harmonic(needs("thg")?),
        "kerr" => GammaFrequencies::optical_kerr(needs("kerr")?),
        "dc-kerr" => GammaFrequencies::dc_kerr(needs("dc-kerr")?),
        other => {
            return Err(PyValueError::new_err(format!(
                "process={other:?} is not a process: use \"static\" (gamma(0; 0, 0, 0)), \
                 \"thg\" (gamma(-3w; w, w, w)), \"kerr\" (gamma(-w; w, w, -w)) or \
                 \"dc-kerr\" (gamma(-w; w, 0, 0))"
            )));
        }
    };
    let gamma_options = DynamicGammaOptions {
        damping,
        time_odd_exchange,
        ..DynamicGammaOptions::default()
    };
    let (built, lines) = capture_solver_warnings(|| {
        crate::response::dynamic_hyperpolarizability::dynamic_second_hyperpolarizability(
            &calculator,
            &molecule,
            &options,
            &frequencies,
            &gamma_options,
        )
    });
    let gamma = built.map_err(to_py_err)?;
    let out = PyDict::new(py);
    let tensor: Vec<Vec<Vec<Vec<f64>>>> = gamma
        .tensor
        .iter()
        .map(|cube| {
            cube.iter()
                .map(|plane| plane.iter().map(|row| row.to_vec()).collect())
                .collect()
        })
        .collect();
    out.set_item("tensor", tensor)?;
    out.set_item("process", process)?;
    out.set_item("time_odd_exchange", time_odd_exchange)?;
    // The label is the standard notation with the numbers substituted, so a
    // caller can print the result and see WHICH gamma it is.
    if let Some(imaginary) = gamma.tensor_imaginary {
        out.set_item("tensor_imaginary", imaginary)?;
        out.set_item("damping", gamma.damping)?;
        out.set_item("isotropic_average_imaginary", gamma.isotropic_average_imaginary())?;
    }
    let route = if crate::solvation::cpcmx_post::requested(&options) {
        if gamma.frequencies.is_static() && gamma.damping.is_none() {
            "AnalyticPostScfTaylor"
        } else {
            "PostScfQuasiEnergy"
        }
    } else if gamma.damping.is_some() {
        "DampedDensityResponse"
    } else if gamma.frequencies.is_static() && options.resolved_electronic_kt() > 0.0 {
        "AnalyticThermalEquilibrium"
    } else if options.resolved_electronic_kt() > 0.0 {
        "UndampedEnsembleDensityResponse"
    } else {
        "Analytic2np2"
    };
    out.set_item("route", route)?;
    out.set_item("label", gamma.frequencies.label())?;
    out.set_item("input_frequencies", gamma.frequencies.input.to_vec())?;
    out.set_item("omega_sigma", gamma.omega_sigma)?;
    out.set_item(
        "leg_frequencies",
        gamma.frequencies.leg_frequencies().to_vec(),
    )?;
    out.set_item(
        "pair_frequencies",
        gamma.frequencies.pair_frequencies().to_vec(),
    )?;
    out.set_item("max_abs", gamma.max_abs())?;
    out.set_item("isotropic_average", gamma.isotropic_average())?;
    out.set_item("solve_count", gamma.solve_count)?;
    out.set_item("lowest_excitation", gamma.lowest_excitation)?;
    out.set_item("resonance_margin", gamma.resonance_margin)?;
    out.set_item("intrinsic_asymmetry", gamma.intrinsic_asymmetry)?;
    out.set_item(
        "overall_permutation_residual",
        gamma.overall_permutation_residual,
    )?;
    out.set_item("kleinman_dispersion", gamma.kleinman_dispersion)?;
    out.set_item("provenance", format!("{:?}", gamma.provenance))?;
    let mut warnings = gamma.warnings.clone();
    for line in lines {
        if !warnings.contains(&line) {
            warnings.push(line);
        }
    }
    set_solve_report(
        py,
        Some(&out),
        Some(gamma.converged),
        Some(gamma.max_cg_residual),
        &warnings,
    )?;
    Ok(out)
}

/// Cubic force constants + VPT2 fundamentals (EXPERIMENTAL). Molecular only.
///
/// `resonances` lists selected near-degenerate transfers, and `polyads` gives
/// the variational levels and their harmonic occupation amplitudes.
/// `permutation_asymmetry` measures the cubic tensor's permutation residual.
///
/// Returns a dict: `frequencies_cm`, `cubic` (nested, `(m, m, m)`), `quartic`
/// (nested `(m, m)` semi-diagonal, or None), `harmonic_cm`, `fundamental_cm`,
/// `x_matrix`, `zero_point_cm`, `resonances` (list of {modes, combination,
/// gap_cm}), `modes`, `max_abs_cubic`, `permutation_asymmetry`, `mode_step`,
/// `route`, `route_label`, `messages`, `warnings`, `polyads`,
/// `resonant_quartic` (Eh/(amu²·bohr⁴)), `watson_zero_point_cm`.
///
/// `route` is the route that RAN (`analytic` or `mode-differenced`), which is
/// also what says whether the `quartic` VPT2 consumed is the ANALYTIC `2n+2`
/// FOURTH nuclear derivative or a second difference of analytic Hessians.
/// `route=` requests one; `analytic` (the default) falls back with the reason
/// in `messages` where it does not apply.
///
/// `nn_model=` takes the constants of the NN-xTB energy, the network's own
/// derivatives included.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    mode_step = crate::anharmonic::DEFAULT_MODE_STEP, richardson = false,
    minimum_frequency_cm = None, include_quartic = None, route = None, efield = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None,
    solvent_params = None, cpcmx = None, cpcmx_mode = None,
    nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn anharmonic<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    mode_step: f64,
    richardson: bool,
    minimum_frequency_cm: Option<f64>,
    include_quartic: Option<bool>,
    route: Option<String>,
    efield: Option<[f64; 3]>,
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
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, mut options) = molecular_setup(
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
    apply_cpcmx(
        &mut options,
        &resolve_params(params)?,
        cpcmx.as_deref(),
        cpcmx_mode.as_deref(),
    )?;
    options.include_derivative_buffers = true;
    let mut anharmonic_options = crate::anharmonic::AnharmonicOptions {
        mode_step,
        richardson,
        ..crate::anharmonic::AnharmonicOptions::default()
    };
    if let Some(value) = minimum_frequency_cm {
        anharmonic_options.minimum_frequency_cm = value;
    }
    if let Some(value) = include_quartic {
        anharmonic_options.include_quartic = value;
    }
    if let Some(value) = route.as_deref() {
        anharmonic_options.route =
            crate::anharmonic::AnharmonicRoute::parse(value).map_err(to_py_err)?;
    }
    let model = load_nn_model(nn_model.as_deref(), &elements_of(&numbers))?;
    warn_unverified("anharmonic", nn_model.as_deref(), &options)?;
    let (built, solver_lines) = capture_solver_warnings(|| {
        let options = match &model {
            Some(model) => crate::nn::following::following_options(model, &molecule, &options)?,
            None => options.clone(),
        };
        crate::anharmonic::anharmonic_report(&calculator, &molecule, &options, &anharmonic_options)
    });
    let report = built.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item(
        "frequencies_cm",
        PyArray1::from_vec(py, report.force_field.frequencies_cm.clone()),
    )?;
    out.set_item("cubic", report.force_field.cubic.clone())?;
    match &report.force_field.quartic {
        Some(quartic) => out.set_item("quartic", quartic.clone())?,
        None => out.set_item("quartic", py.None())?,
    }
    out.set_item("mode_step", report.force_field.mode_step)?;
    // The route that RAN, not the one requested: on "analytic" the `quartic`
    // above is the ANALYTIC 2n+2 fourth nuclear derivative VPT2 consumed; on
    // "mode-differenced" it is a second difference of the analytic Hessian.
    out.set_item("route", report.route.tag())?;
    out.set_item("route_label", report.route.label_for(&options))?;
    out.set_item("provenance", format!("{:?}", report.force_field.provenance))?;
    out.set_item("modes", report.force_field.modes())?;
    out.set_item("max_abs_cubic", report.force_field.max_abs_cubic())?;
    out.set_item(
        "permutation_asymmetry",
        report.force_field.permutation_asymmetry(),
    )?;
    out.set_item(
        "harmonic_cm",
        PyArray1::from_vec(py, report.vpt2.harmonic_cm.clone()),
    )?;
    out.set_item(
        "fundamental_cm",
        PyArray1::from_vec(py, report.vpt2.fundamental_cm.clone()),
    )?;
    let polyads = pyo3::types::PyList::empty(py);
    for polyad in &report.vpt2.polyads {
        let entry = PyDict::new(py);
        entry.set_item("occupations", &polyad.occupations)?;
        entry.set_item("energies_cm", &polyad.energies_cm)?;
        entry.set_item("amplitudes", &polyad.amplitudes)?;
        polyads.append(entry)?;
    }
    out.set_item("polyads", polyads)?;
    let resonant_quartic = pyo3::types::PyList::empty(py);
    for component in &report.resonant_quartic {
        let entry = PyDict::new(py);
        entry.set_item("modes", component.modes)?;
        entry.set_item("value", component.value)?;
        resonant_quartic.append(entry)?;
    }
    out.set_item("resonant_quartic", resonant_quartic)?;
    out.set_item("x_matrix", report.vpt2.x_matrix.clone())?;
    out.set_item("zero_point_cm", report.vpt2.zero_point_cm)?;
    out.set_item("coriolis_x_matrix", report.coriolis.x_matrix.clone())?;
    out.set_item("coriolis_zero_point_cm", report.coriolis.zero_point_cm)?;
    out.set_item("coriolis_applied", report.coriolis_applied)?;
    out.set_item("watson_zero_point_cm", report.coriolis.watson_zero_point_cm)?;
    out.set_item("excluded_frequencies_cm", report.excluded_frequencies_cm.clone())?;
    let resonances = pyo3::types::PyList::empty(py);
    for resonance in &report.vpt2.resonances {
        let entry = PyDict::new(py);
        entry.set_item("modes", resonance.modes.clone())?;
        entry.set_item("combination", resonance.combination.clone())?;
        entry.set_item("gap_cm", resonance.gap_cm)?;
        resonances.append(entry)?;
    }
    out.set_item("resonances", resonances)?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    let converged = !matches!(report.force_field.provenance,
        crate::response::perturbation::Provenance::Unconverged { .. });
    set_solve_report(py, Some(&out), Some(converged), Some(report.force_field.max_residual), &solver_lines)?;
    Ok(out)
}

/// Second-order elastic constants (Voigt 6x6), periodic only.
///
/// TWO ROUTES, and the dict says which one ran (`route`).
///
/// * default — the ANALYTIC 2n+1 tensor of design §7 (strain response):
///   `V*C_IJ = E_frozen^(eps,eps) + Tr[F^(I)P^(J)] - Tr[S^(I)W^(J)]` over the
///   six Voigt strain CPHF solves. No finite difference in the value, so
///   `strain_step` is inert on this route. Gas phase, cold EEQ-BC basis, no
///   external field and no electronic temperature; closed shell or (v0.6.0)
///   an unrestricted (open-shell) cell. Any
///   other configuration falls back to the route below with the reason in
///   `route_reason`.
/// * `finite_difference=True` — the CROSS GATE (design §15(a)): central finite
///   differences of the ANALYTIC stress over the six Voigt strain probes.
///
/// `relax_ions=True` gives the relaxed-ion tensor: on the analytic route
/// `C^rel = C - (1/V) Lambda^T Phi^+ Lambda` from the analytic internal-strain
/// tensor and ONE Gamma Hessian; on the FD route a position relaxation at the
/// reference and at every strained probe.
///
/// Returns a dict: `voigt` (6, 6) Eh/bohr^3, `voigt_gpa`, `bulk_modulus`,
/// `bulk_modulus_gpa`, `base_stress` (3, 3), `relaxed_ions`, `strain_step`,
/// `symmetry_deviation`, `cauchy_violation`, `zener_ratio` (or None), plus
/// `route`, `route_reason` (or None), `converged`, `warnings`, `provenance`.
/// The analytic route adds `interchange_asymmetry` (the MEASURED
/// `max |C_IJ - C_JI|` of the unsymmetrised assembly), `clamped`, `frozen`,
/// `response`, and — under `relax_ions` — `internal_strain` (3N, 6),
/// `internal_strain_correction` (6, 6),
/// `internal_strain_acoustic_residual`, `hessian_acoustic_residual` and
/// `modes_kept`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, charge = 0, uhf = 0, params = None,
    relax_ions = false, strain_step = None, finite_difference = false,
    scf_max_cycles = None,
    scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None,
    mixer = None, etemp = None, kpoints = None,
    response_max_iterations = None, response_tolerance = None, response_accept_residual = None, response_divergence_factor = None, response_min_denominator = None, response_preconditioner_floor = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn elastic_constants<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    relax_ions: bool,
    strain_step: Option<f64>,
    finite_difference: bool,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    kpoints: Option<[usize; 3]>,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    response_accept_residual: Option<f64>,
    response_divergence_factor: Option<f64>,
    response_min_denominator: Option<f64>,
    response_preconditioner_floor: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = periodic_setup(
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
    // `kpoints` (0.4.1): the N1×N2×N3 supercell at Γ (`kpoint_supercell`).
    let (molecule, cells) = kpoint_supercell(molecule, kpoints)?;
    let options = with_nn_model("elastic_constants", nn_model.as_deref(), &molecule, options)?;
    let mut elastic_options = crate::elastic::ElasticOptions {
        solver: response_solver_config(ResponseSolverOverrides {
            max_iterations: response_max_iterations,
            tolerance: response_tolerance,
            accept_residual: response_accept_residual,
            divergence_factor: response_divergence_factor,
            min_denominator: response_min_denominator,
            preconditioner_floor: response_preconditioner_floor,
        })?,
        relax_ions,
        ..crate::elastic::ElasticOptions::default()
    };
    if let Some(step) = strain_step {
        elastic_options.strain_step = step;
    }
    // The route is decided by the SAME screen the CLI uses, so the two
    // surfaces cannot disagree about which cells take the analytic route.
    let route_blocker = if finite_difference {
        Some("finite_difference=True selected the finite-difference cross gate".to_string())
    } else {
        crate::elastic::analytic_route_blocker(&molecule, &options)
    };
    let analytic = match &route_blocker {
        None => Some(
            crate::elastic::analytic_elastic_constants(
                &calculator,
                &molecule,
                &options,
                &elastic_options,
            )
            .map_err(to_py_err)?,
        ),
        Some(_) => None,
    };
    let constants = match &analytic {
        Some(report) => report.constants.clone(),
        None => {
            crate::elastic::elastic_constants(&calculator, &molecule, &options, &elastic_options)
                .map_err(to_py_err)?
        }
    };
    let out = PyDict::new(py);
    let rows: Vec<Vec<f64>> = constants.voigt.iter().map(|row| row.to_vec()).collect();
    out.set_item(
        "voigt",
        PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))?,
    )?;
    let gpa: Vec<Vec<f64>> = constants
        .voigt_gpa()
        .iter()
        .map(|row| row.to_vec())
        .collect();
    out.set_item(
        "voigt_gpa",
        PyArray2::from_vec2(py, &gpa).map_err(|err| PyValueError::new_err(err.to_string()))?,
    )?;
    out.set_item("bulk_modulus", constants.bulk_modulus)?;
    out.set_item("bulk_modulus_gpa", constants.bulk_modulus_gpa())?;
    out.set_item("base_stress", tensor3x3(&constants.base_stress))?;
    out.set_item("relaxed_ions", constants.relaxed_ions)?;
    out.set_item("strain_step", constants.strain_step)?;
    out.set_item("symmetry_deviation", constants.symmetry_deviation())?;
    out.set_item("cauchy_violation", constants.cauchy_violation())?;
    match constants.zener_ratio() {
        Some(ratio) => out.set_item("zener_ratio", ratio)?,
        None => out.set_item("zener_ratio", py.None())?,
    }
    match route_blocker {
        Some(reason) => {
            out.set_item("route", "finite-difference")?;
            out.set_item("route_reason", reason)?;
        }
        None => {
            out.set_item("route", "analytic-2n+1")?;
            out.set_item("route_reason", py.None())?;
        }
    }
    // design §2.2: the verdict travels with the numbers. The FD route's probes
    // run under the generated-state builder's typed refusal of an unconverged
    // SCF, so a tensor that comes back from it is one whose every SCF
    // converged — by contract, not by assertion.
    match &analytic {
        Some(report) => {
            out.set_item("converged", report.converged)?;
            out.set_item("warnings", report.warnings.clone())?;
            out.set_item("provenance", format!("{:?}", report.provenance))?;
            out.set_item("interchange_asymmetry", report.interchange_asymmetry)?;
            // Spelled out one literal key at a time (not a loop over a
            // `(key, block)` table): `python/tests/_native_keys.py` reads the
            // key set out of THIS source textually, and a key handed through a
            // variable is a key the stub gate cannot see.
            let block = |rows: &[[f64; 6]; 6]| -> PyResult<Bound<'py, PyArray2<f64>>> {
                PyArray2::from_vec2(py, &voigt6x6(rows))
                    .map_err(|err| PyValueError::new_err(err.to_string()))
            };
            out.set_item("clamped", block(&report.clamped)?)?;
            out.set_item("frozen", block(&report.frozen)?)?;
            out.set_item("response", block(&report.response)?)?;
            if let Some(relaxation) = &report.relaxation {
                let lambda: Vec<Vec<f64>> = relaxation
                    .internal_strain
                    .lambda
                    .iter()
                    .map(|row| row.to_vec())
                    .collect();
                out.set_item(
                    "internal_strain",
                    PyArray2::from_vec2(py, &lambda)
                        .map_err(|err| PyValueError::new_err(err.to_string()))?,
                )?;
                out.set_item("internal_strain_correction", block(&relaxation.correction)?)?;
                out.set_item(
                    "internal_strain_acoustic_residual",
                    relaxation.internal_strain.acoustic_residual(),
                )?;
                out.set_item("hessian_acoustic_residual", relaxation.acoustic_residual)?;
                out.set_item("modes_kept", relaxation.modes_kept)?;
            }
        }
        None => {
            out.set_item("converged", true)?;
            out.set_item("warnings", Vec::<String>::new())?;
            out.set_item(
                "provenance",
                format!(
                    "{:?}",
                    crate::response::perturbation::Provenance::FiniteDifference {
                        step: constants.strain_step
                    }
                ),
            )?;
        }
    }
    out.set_item("kpoints", kpoints.map(|grid| grid.to_vec()))?;
    out.set_item("cells", cells)?;
    Ok(out)
}

/// Third-order elastic constants C3_abc (EXPERIMENTAL, periodic only).
///
/// TWO ROUTES, and the dict says which one ran (`route`):
///
/// * `route="analytic"` -- the 2n+1 third derivative on six strain CPHF legs,
///   no strain step; all 216 ordered triples are assembled independently, so
///   `permutation_asymmetry` compares two independent assemblies rather than
///   a stencil against itself. `strain_step` is then None.
/// * `route="stress-differences"` (the default) -- 73 stress SCFs through the
///   symmetric probe T = (1/V0) dE/de built from the analytic stress; kept as
///   the cross gate of the analytic route.
///
/// `strain_step` configures the DIFFERENCE route only and is refused with
/// `route="analytic"`. ENGINEERING strain — NOT Brugger constants. Check
/// `warnings`: a permutation asymmetry above 3e-3 Eh/bohr^3 is an
/// integrability (Maxwell) violation, not FD noise.
///
/// Returns a dict: `voigt` (6, 6, 6 nested) Eh/bohr^3, `voigt_gpa`,
/// `permutation_asymmetry`, `rotational_residual` (None on the analytic
/// route, which builds no G — NOT MEASURED, not zero), `stress_evaluations`,
/// `frozen_evaluations`, `solve_count`, `converged`, `strain_step` (None on
/// the analytic route), `route`, `provenance`, `table` (the `--toec-save`
/// text), `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, charge = 0, uhf = 0, params = None,
    strain_step = None, route = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, kpoints = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn third_order_elastic_constants<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    strain_step: Option<f64>,
    route: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    kpoints: Option<[usize; 3]>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = periodic_setup(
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
    // `kpoints` (0.4.1): the N1×N2×N3 supercell at Γ (`kpoint_supercell`).
    let (molecule, cells) = kpoint_supercell(molecule, kpoints)?;
    let options = with_nn_model("third_order_elastic_constants", nn_model.as_deref(), &molecule, options)?;
    let mut third_options = crate::elastic::third_order::ThirdOrderElasticOptions::default();
    third_options.route = high_order_elastic_route(route.as_deref(), strain_step)?;
    let report = crate::elastic::third_order::third_order_elastic_report(
        &calculator,
        &molecule,
        &options,
        &third_options,
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    let voigt: Vec<Vec<Vec<f64>>> = report
        .constants
        .voigt
        .iter()
        .map(|plane| plane.iter().map(|row| row.to_vec()).collect())
        .collect();
    let gpa: Vec<Vec<Vec<f64>>> = voigt
        .iter()
        .map(|plane| {
            plane
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|value| value * crate::elastic::EH_PER_BOHR3_TO_GPA)
                        .collect()
                })
                .collect()
        })
        .collect();
    out.set_item("voigt", voigt)?;
    out.set_item("voigt_gpa", gpa)?;
    out.set_item(
        "permutation_asymmetry",
        report.constants.permutation_asymmetry,
    )?;
    out.set_item("rotational_residual", report.constants.rotational_residual)?;
    out.set_item("stress_evaluations", report.constants.stress_evaluations)?;
    out.set_item("frozen_evaluations", report.constants.frozen_evaluations)?;
    out.set_item("solve_count", report.constants.solve_count)?;
    out.set_item("converged", report.constants.converged)?;
    out.set_item("strain_step", report.strain_step)?;
    out.set_item("route", report.constants.route.as_str())?;
    out.set_item("provenance", format!("{:?}", report.constants.provenance))?;
    out.set_item("table", report.table.clone())?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    out.set_item("kpoints", kpoints.map(|grid| grid.to_vec()))?;
    out.set_item("cells", cells)?;
    Ok(out)
}

/// The `route=` / `strain_step=` pair of the higher-order elastic entry
/// points, resolved ONCE so the two Python functions cannot disagree about
/// which spelling means what — and so a step handed to the analytic route is
/// a typed error on both, exactly as `--toec-step` is at the CLI.
fn high_order_elastic_route(
    route: Option<&str>,
    strain_step: Option<f64>,
) -> PyResult<crate::elastic::third_order::HighOrderElasticRoute> {
    use crate::elastic::third_order::{DEFAULT_HIGH_ORDER_STRAIN_STEP, HighOrderElasticRoute};
    match route {
        None | Some("stress-differences") => Ok(HighOrderElasticRoute::StressDifferences {
            step: strain_step.unwrap_or(DEFAULT_HIGH_ORDER_STRAIN_STEP),
        }),
        Some("analytic") => {
            if strain_step.is_some() {
                return Err(to_py_err(crate::GxtbError::InvalidInput(
                    "strain_step is the strain amplitude of route='stress-differences'; \
                     route='analytic' differentiates nothing"
                        .to_string(),
                )));
            }
            Ok(HighOrderElasticRoute::Analytic)
        }
        Some(other) => Err(to_py_err(crate::GxtbError::InvalidInput(format!(
            "invalid route '{other}' (expected 'analytic' or 'stress-differences')"
        )))),
    }
}

/// Fourth-order elastic constants C4_abcd (EXPERIMENTAL, periodic only).
///
/// The stress-difference route uses 244 displaced stress calculations. The
/// third difference amplifies the stress noise floor by 1/h^3.
/// `route="analytic"` evaluates all 126 independent pure-strain components
/// of the restricted reference through the 2n+2 response. The report gives
/// the derivative provenance and the actual number of stress evaluations.
/// `voigt` has shape (6, 6, 6, 6) and units Eh/bohr^3.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, charge = 0, uhf = 0, params = None,
    strain_step = None, route = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, kpoints = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn fourth_order_elastic_constants<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    strain_step: Option<f64>,
    route: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    kpoints: Option<[usize; 3]>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = periodic_setup(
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
    // `kpoints` (0.4.1): the N1×N2×N3 supercell at Γ (`kpoint_supercell`).
    let (molecule, cells) = kpoint_supercell(molecule, kpoints)?;
    let options = with_nn_model("fourth_order_elastic_constants", nn_model.as_deref(), &molecule, options)?;
    let mut third_options = crate::elastic::third_order::ThirdOrderElasticOptions::default();
    third_options.route = high_order_elastic_route(route.as_deref(), strain_step)?;
    let report = crate::elastic::third_order::fourth_order_elastic_report(
        &calculator,
        &molecule,
        &options,
        &third_options,
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    let voigt: Vec<Vec<Vec<Vec<f64>>>> = report
        .constants
        .voigt
        .iter()
        .map(|cube| {
            cube.iter()
                .map(|plane| plane.iter().map(|row| row.to_vec()).collect())
                .collect()
        })
        .collect();
    out.set_item("voigt", voigt)?;
    out.set_item(
        "permutation_asymmetry",
        report.constants.permutation_asymmetry,
    )?;
    out.set_item("rotational_residual", report.constants.rotational_residual)?;
    out.set_item("stress_evaluations", report.constants.stress_evaluations)?;
    out.set_item("strain_step", report.strain_step)?;
    out.set_item("route", report.constants.route.as_str())?;
    out.set_item("provenance", format!("{:?}", report.constants.provenance))?;
    out.set_item("table", report.table.clone())?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    out.set_item("kpoints", kpoints.map(|grid| grid.to_vec()))?;
    out.set_item("cells", cells)?;
    Ok(out)
}

/// Phonon frequencies at every commensurate q of an `n1 x n2 x n3` BvK torus.
///
/// ONE analytic supercell Hessian; exact on that grid. Periodic only.
///
/// Returns a dict: `replication`, `q_points` (nq, 3 fractional),
/// `frequencies_cm` (nq, 3*nat), `translation_invariance` (or None),
/// `asr_removed`, `table` (the `--phonons-save` text), `eigenvectors`
/// (nq, 3*nat modes, 3*nat components, `[re, im]`: MASS-WEIGHTED, normalized
/// to `sum |e|^2 = 1`, overall phase arbitrary, degenerate multiplets defined
/// only up to their span), `vectors_table` (the `--phonons-vectors-save`
/// text), `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, replication = [1, 1, 1], charge = 0,
    uhf = 0, params = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn phonons<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    replication: [usize; 3],
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("phonons", nn_model.as_deref(), &molecule, options)?;
    let (report, _fc) =
        crate::phonon::band::phonon_grid_report(&calculator, &molecule, &options, replication)
            .map_err(to_py_err)?;
    let out = PyDict::new(py);
    phonon_grid_into_dict(py, &out, &report)?;
    Ok(out)
}

/// Fill `out` with a [`crate::phonon::band::PhononGridReport`].
fn phonon_grid_into_dict(
    py: Python<'_>,
    out: &Bound<'_, PyDict>,
    report: &crate::phonon::band::PhononGridReport,
) -> PyResult<()> {
    out.set_item("replication", report.replication.to_vec())?;
    let q: Vec<Vec<f64>> = report.q_points.iter().map(|q| q.to_vec()).collect();
    out.set_item("q_points", q)?;
    out.set_item("frequencies_cm", report.frequencies_cm.clone())?;
    match report.diagnostics.translation_invariance {
        Some(value) => out.set_item("translation_invariance", value)?,
        None => out.set_item("translation_invariance", py.None())?,
    }
    out.set_item("asr_removed", report.diagnostics.asr_removed)?;
    out.set_item("table", report.table.clone())?;
    // The polarization vectors, nested (q, mode, 3*nat component, [re, im]).
    // They are MASS-WEIGHTED and normalized to `sum |e|^2 = 1`; the overall
    // phase is arbitrary, and within a degenerate multiplet only the span is
    // defined, so compare such a set by projection, never vector by vector.
    out.set_item("eigenvectors", report.eigenvectors.clone())?;
    out.set_item("vectors_table", report.vectors_table.clone())?;
    set_report_log(out, &report.messages, &report.warnings)?;
    set_solve_report(
        py,
        Some(out),
        Some(report.converged),
        None,
        &report.warnings,
    )?;
    Ok(())
}

/// Interpolated phonon dispersion along a q path (Gonze-Lee split). Periodic.
///
/// `path` is a `--phonons-band` spec, `"q1,q2,q3:q4,q5,q6:..."` in fractional
/// coordinates. `nac` selects the Born-charge source: `"report"` (Z_model, no
/// D^NA at Gamma; the default), `"approx-mulliken"` (static isotropic Mulliken
/// Z) or `"replace:FILE"` (external (Z*, eps) file).
///
/// READ `warnings`. Two decisions there change the numbers: a dipole model
/// that explains less than half the off-site force constants means the split
/// cannot help. A non-positive fitted amplitude withholds the Gamma LO-TO
/// term in `"approx-mulliken"` mode. The fit is diagnostic in
/// `"replace:FILE"` mode, which uses the supplied correction at Gamma.
///
/// Returns a dict: `grid` (the `phonons` result for the same run), `distances`,
/// `q_points`, `gamma_points`, `path_breaks` (zero-based starts of new lines at
/// directional Gamma limits), `frequencies_cm`, `eigenvectors` (nq, 3*nat
/// modes, 3*nat components, `[re, im]`; see `phonons` for the convention),
/// `born_charges` (nat, 3, 3),
/// `z_source`, `mode_label`, `dipole_r_squared`, `fitted_amplitude`,
/// `nonanalytic_added`, `born_asr_removed`, `imaginary_residue`,
/// `charge_conservation_residual` (or None), `damping`, `dielectric`,
/// `table`, `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, path, replication = [1, 1, 1],
    points_per_segment = 20, nac = None, epsilon = None, charge = 0, uhf = 0,
    params = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn phonon_band<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    path: String,
    replication: [usize; 3],
    points_per_segment: usize,
    nac: Option<String>,
    epsilon: Option<f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::phonon::band::BornChargeSource;
    check_replication(replication)?;
    if points_per_segment == 0 {
        return Err(PyValueError::new_err(
            "points_per_segment must be at least 1",
        ));
    }
    let source = match nac.as_deref() {
        None | Some("report") => BornChargeSource::Report,
        Some("approx-mulliken") => BornChargeSource::ApproxMulliken,
        Some(other) => match other.strip_prefix("replace:") {
            Some(file) => BornChargeSource::Replace(std::path::PathBuf::from(file)),
            None => {
                return Err(PyValueError::new_err(format!(
                    "unknown nac mode '{other}' (report / approx-mulliken / replace:FILE)"
                )));
            }
        },
    };
    if matches!(source, BornChargeSource::Replace(_)) && epsilon.is_some() {
        return Err(PyValueError::new_err(
            "nac='replace:FILE' takes epsilon from the file; drop epsilon=",
        ));
    }
    let vertices = crate::phonon::band::parse_band_path(&path).map_err(to_py_err)?;
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("phonon_band", nn_model.as_deref(), &molecule, options)?;
    let (grid, fc) =
        crate::phonon::band::phonon_grid_report(&calculator, &molecule, &options, replication)
            .map_err(to_py_err)?;
    let band_options = crate::phonon::band::PhononBandOptions {
        path: vertices,
        points_per_segment,
        source,
        epsilon,
    };
    let report = crate::phonon::band::phonon_band_report(
        &calculator,
        &molecule,
        &options,
        &fc,
        &band_options,
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    let grid_dict = PyDict::new(py);
    phonon_grid_into_dict(py, &grid_dict, &grid)?;
    out.set_item("grid", grid_dict)?;
    out.set_item("z_source", report.z_source.clone())?;
    out.set_item("mode_label", report.mode_label)?;
    out.set_item(
        "born_charges",
        report
            .born_charges
            .iter()
            .map(tensor3x3)
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "distances",
        PyArray1::from_vec(py, report.distances.clone()),
    )?;
    let q: Vec<Vec<f64>> = report.q_points.iter().map(|q| q.to_vec()).collect();
    out.set_item("q_points", q)?;
    out.set_item("gamma_points", report.gamma_points.clone())?;
    out.set_item("path_breaks", report.path_breaks)?;
    out.set_item("frequencies_cm", report.frequencies_cm.clone())?;
    // Same convention as the grid dict: (sample, mode, 3*nat, [re, im]),
    // mass-weighted, unit-normalized, phase arbitrary, degenerate multiplets
    // defined only up to their span.
    out.set_item("eigenvectors", report.eigenvectors.clone())?;
    out.set_item("dipole_r_squared", report.diagnostics.dipole_r_squared)?;
    out.set_item("fitted_amplitude", report.diagnostics.fitted_amplitude)?;
    out.set_item("nonanalytic_added", report.diagnostics.nonanalytic_added)?;
    out.set_item("born_asr_removed", report.diagnostics.born_asr_removed)?;
    out.set_item("imaginary_residue", report.diagnostics.imaginary_residue)?;
    match report.diagnostics.charge_conservation_residual {
        Some(value) => out.set_item("charge_conservation_residual", value)?,
        None => out.set_item("charge_conservation_residual", py.None())?,
    }
    out.set_item("damping", report.diagnostics.damping)?;
    out.set_item("dielectric", tensor3x3(&report.diagnostics.dielectric))?;
    out.set_item("table", report.table.clone())?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    set_solve_report(
        py,
        Some(&out),
        Some(report.converged),
        None,
        &report.warnings,
    )?;
    Ok(out)
}

/// Born effective charges of the primitive cell. Periodic (3D bulk) only.
///
/// `source` picks WHICH `Z*`, and the two are DIFFERENT OBJECTS rather than
/// two estimates of one number:
///
/// * `"model"` (the DEFAULT, and what this function has always returned):
///   `Z_model`, the static Mulliken charges plus the supercell-CPHF
///   charge-flow term. This is what `--nac` and ASE's
///   `born_effective_charges` property consume. Returns `born` (nat, 3, 3,
///   acoustic-sum-rule projected), `raw_tensors` (nat, 3, 3),
///   `static_charges` (nat,), `charge_conservation_residual`, `asr_removed`.
/// * `"dfpt"`: the FIRST-PRINCIPLES `d/dk` response of design §6 — one
///   response solve per primitive degree of freedom, contracted with the
///   field operator. Returns `tensors` (nat, 3, 3), `frozen` (nat, 3, 3, the
///   same with the solved orbital response set to zero), `ionic` (nat,),
///   `sum_rule_residual`, `grid_residue`, `response_size`, `replication`,
///   `provenance`, `messages`.
///
/// Both carry `source` ("model" / "dfpt"), `converged`, `max_residual` and
/// `warnings`. The six `response_*` solver keywords (module docs, "The
/// response-solver keywords") drive the CG loop of the `dfpt` route and do
/// nothing for `model`.
///
/// The `dfpt` route's `provenance` is reported, not laundered: `Analytic`
/// for a converged run since the periodic AES F_R ledger item closed, and
/// `FiniteDifference` only under the `DIAG_PERIODIC_AES_FR_FD` switch.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, replication = [1, 1, 1], charge = 0,
    uhf = 0, params = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    source = "model", response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn born_charges<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    replication: [usize; 3],
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    source: &str,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    response_accept_residual: Option<f64>,
    response_divergence_factor: Option<f64>,
    response_min_denominator: Option<f64>,
    response_preconditioner_floor: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::dfpt::report::BornChargeSource;
    check_replication(replication)?;
    let route = BornChargeSource::parse(source).map_err(to_py_err)?;
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("born_charges", nn_model.as_deref(), &molecule, options)?;
    let out = PyDict::new(py);
    out.set_item("source", route.as_str())?;
    out.set_item("replication", replication.to_vec())?;
    match route {
        BornChargeSource::Model => {
            let model = crate::phonon::nac::model_born_charges(
                &calculator,
                &molecule,
                replication,
                &options,
            )
            .map_err(to_py_err)?;
            out.set_item(
                "born",
                model
                    .born
                    .tensors()
                    .iter()
                    .map(tensor3x3)
                    .collect::<Vec<_>>(),
            )?;
            out.set_item(
                "raw_tensors",
                model.raw_tensors.iter().map(tensor3x3).collect::<Vec<_>>(),
            )?;
            out.set_item(
                "static_charges",
                PyArray1::from_vec(py, model.static_charges.clone()),
            )?;
            out.set_item(
                "charge_conservation_residual",
                model.charge_conservation_residual,
            )?;
            out.set_item("asr_removed", model.born.asr_removed())?;
        }
        BornChargeSource::Dfpt => {
            let solver_config = response_solver_config(ResponseSolverOverrides {
                max_iterations: response_max_iterations,
                tolerance: response_tolerance,
                accept_residual: response_accept_residual,
                divergence_factor: response_divergence_factor,
                min_denominator: response_min_denominator,
                preconditioner_floor: response_preconditioner_floor,
            })?;
            let report = crate::dfpt::report::born_charges_dfpt_report(
                &calculator,
                &molecule,
                &options,
                replication,
                &solver_config,
            )
            .map_err(to_py_err)?;
            out.set_item(
                "tensors",
                report
                    .charges
                    .tensors
                    .iter()
                    .map(tensor3x3)
                    .collect::<Vec<_>>(),
            )?;
            out.set_item(
                "frozen",
                report
                    .charges
                    .frozen
                    .iter()
                    .map(tensor3x3)
                    .collect::<Vec<_>>(),
            )?;
            out.set_item(
                "ionic",
                PyArray1::from_vec(py, report.charges.ionic.clone()),
            )?;
            out.set_item("sum_rule_residual", report.charges.sum_rule_residual)?;
            out.set_item("grid_residue", report.charges.grid_residue)?;
            out.set_item("response_size", report.response_size)?;
            out.set_item("iterations", report.charges.iterations)?;
            out.set_item("provenance", format!("{:?}", report.provenance))?;
            set_report_log(&out, &report.messages, &report.warnings)?;
            set_solve_report(
                py,
                Some(&out),
                Some(report.converged),
                Some(report.charges.residual),
                &report.warnings,
            )?;
        }
    }
    Ok(out)
}

/// The FIRST-PRINCIPLES high-frequency dielectric tensor `eps_inf` by the
/// `d/dk`-DFPT route (design §6). Periodic (3D bulk), closed shell.
///
/// Three field response solves on the k-stacked Sternheimer system give the
/// cell polarizability `alpha^cell = -d2E/dFdF`, and
/// `eps_inf = 1 + (4*pi/V) alpha^cell`.
///
/// **This is NOT `--nac-epsilon` / `phonon_band(epsilon=...)`.** The phonon
/// band path's non-analytic (LO-TO) correction takes `eps_inf` as an INPUT
/// from the caller and does not consume this tensor; the two are unrelated in
/// v0.4.0, and nothing here changes what the band path uses.
///
/// `eps_inf` converges to its dense-k limit in `replication`, not in the SCF's
/// own k grid (measured on NaCl: 95 at [1,1,1], 12 at [3,1,1]), so
/// `replication` travels with the result.
///
/// Returns a dict: `epsilon_infinity` (3, 3), `polarizability` (3, 3, bohr^3),
/// `volume` (bohr^3), `replication`, `asymmetry`, `minimum_eigenvalue`,
/// `operator_hermiticity`, `real_space_imaginary`, `boundary`, `iterations`,
/// `provenance`, `converged`, `max_residual`, `messages`, `warnings`.
/// The longitudinal dielectric function `ε_L(q) = 1/[1 + (4π/|q|²) χ(q)]` at a
/// FINITE commensurate `q` (design §13, theory §25, the finite-q dielectric response;
/// `dfpt::report::dielectric_at_q_report`): the plane-wave potential as a
/// q-modulated shell potential on the `(k+q, k)` layout, one solve with the
/// q-phased kernel of Route B, `χ(q)` from the induced Mulliken charges
/// (normalization-gated against the supercell Γ CPHF at `q = ½`). `q` is
/// fractional (primitive reciprocal units) and must be commensurate with
/// `replication`. The test-charge inverse `1 + (4π/|q|²) χ` and the kernel's
/// own plane-wave head are returned as diagnostics (module docs of
/// `dfpt::field_q`). Three-dimensional bulk with restricted or
/// integer-occupation collinear spin. Complex numbers are `(re, im)` pairs.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, q, replication = [1, 1, 1], charge = 0,
    uhf = 0, params = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn dielectric_at_q<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    q: [f64; 3],
    replication: [usize; 3],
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
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("dielectric_at_q", nn_model.as_deref(), &molecule, options)?;
    let solver_config = response_solver_config(ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: response_accept_residual,
        divergence_factor: response_divergence_factor,
        min_denominator: response_min_denominator,
        preconditioner_floor: response_preconditioner_floor,
    })?;
    let report = crate::dfpt::report::dielectric_at_q_report(
        &calculator,
        &molecule,
        &options,
        replication,
        q,
        &solver_config,
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    let r = &report.response;
    let pair = |z: &faer::c64| (z.re, z.im);
    out.set_item("q_fractional", r.q_fractional.to_vec())?;
    out.set_item("q_cartesian", r.q_cartesian.to_vec())?;
    out.set_item("q_norm", r.q_norm)?;
    out.set_item("replication", replication.to_vec())?;
    out.set_item("volume", r.volume)?;
    out.set_item("epsilon", pair(&r.epsilon))?;
    out.set_item("epsilon_inverse", pair(&r.epsilon_inverse))?;
    out.set_item("polarizability_total", pair(&r.polarizability_total))?;
    out.set_item("model_induced_potential", pair(&r.model_induced_potential))?;
    out.set_item(
        "test_charge_epsilon_inverse",
        pair(&r.test_charge_epsilon_inverse),
    )?;
    out.set_item("kernel_head", pair(&r.kernel_head))?;
    out.set_item("coulomb_head", r.coulomb_head)?;
    out.set_item("chi", pair(&r.chi))?;
    out.set_item(
        "induced_shell_potentials",
        r.induced_shell_potentials
            .iter()
            .map(pair)
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "induced_charges",
        r.induced_charges.iter().map(pair).collect::<Vec<_>>(),
    )?;
    out.set_item(
        "induced_shell_charges",
        r.induced_shell_charges.iter().map(pair).collect::<Vec<_>>(),
    )?;
    out.set_item("imaginary_fraction", r.imaginary_fraction)?;
    out.set_item("iterations", r.iterations)?;
    out.set_item("provenance", format!("{:?}", report.provenance))?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    set_solve_report(
        py,
        Some(&out),
        Some(report.converged),
        Some(r.residual),
        &report.warnings,
    )?;
    Ok(out)
}

/// The PERIODIC first hyperpolarizability `β^cell = −∂³E/∂F∂F∂F` per
/// primitive cell (a.u.) by the symmetric 2n+1 form on the Bloch `k` stack
/// (theory §23, periodic β; `dfpt::report::periodic_beta_report`): the three
/// `d/dk` field legs of `dielectric_tensor`, the crystal-only covariant
/// `i∂_k` leg in closed form, six third-kernel evaluations, no second-order
/// solve. `tensor` is `(3, 3, 3)` as `[a][b][c]`; `covariant` the crystal-only
/// leg; `interchange_residue` the exact difference to the Hellmann–Feynman
/// partner on this grid (theory (23.15)), the grid-convergence diagnostic
/// `β^cell` converges in `replication` by. 3D bulk, closed OR collinear
/// open shell — the reference decides the route (the per-spin assembly on
/// the periodic open-shell response `k` stack, `dfpt::field_beta_unrestricted`, for an open
/// shell). The molecular `β` is `hyperpolarizability`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, replication = [1, 1, 1], charge = 0,
    uhf = 0, params = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn periodic_hyperpolarizability<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    replication: [usize; 3],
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
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("periodic_hyperpolarizability", nn_model.as_deref(), &molecule, options)?;
    let solver_config = response_solver_config(ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: response_accept_residual,
        divergence_factor: response_divergence_factor,
        min_denominator: response_min_denominator,
        preconditioner_floor: response_preconditioner_floor,
    })?;
    let report = crate::dfpt::report::periodic_beta_report(
        &calculator,
        &molecule,
        &options,
        replication,
        &solver_config,
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    let nested3 = |t: &[[[f64; 3]; 3]; 3]| -> Vec<Vec<Vec<f64>>> {
        t.iter()
            .map(|plane| plane.iter().map(|row| row.to_vec()).collect())
            .collect()
    };
    out.set_item("tensor", nested3(&report.beta.tensor))?;
    out.set_item("covariant", nested3(&report.beta.covariant))?;
    out.set_item("polarizability", tensor3x3(&report.beta.polarizability))?;
    out.set_item("volume", report.beta.volume)?;
    out.set_item("replication", replication.to_vec())?;
    out.set_item("max_abs", report.beta.max_abs())?;
    out.set_item("covariant_max_abs", report.beta.covariant_max_abs())?;
    out.set_item("kleinman_asymmetry", report.beta.kleinman_asymmetry)?;
    out.set_item("interchange_residue", report.beta.interchange_residue)?;
    out.set_item("covariant_imaginary", report.beta.covariant_imaginary)?;
    out.set_item("real_space_imaginary", report.beta.real_space_imaginary)?;
    out.set_item("operator_hermiticity", report.beta.operator_hermiticity)?;
    out.set_item("interpolant_defect", report.beta.interpolant_defect)?;
    out.set_item("boundary", format!("{:?}", report.beta.boundary))?;
    out.set_item("iterations", report.beta.iterations)?;
    out.set_item("provenance", format!("{:?}", report.provenance))?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    set_solve_report(
        py,
        Some(&out),
        Some(report.converged),
        Some(report.beta.residual),
        &report.warnings,
    )?;
    Ok(out)
}

/// The PERIODIC Raman tensor `∂α^cell_ab/∂u_κγ` per primitive cell (bohr²),
/// every image of atom `κ` moved along `γ` (theory §30, periodic Raman;
/// `dfpt::field_raman::periodic_raman_report`): the displacement is the
/// Hellmann–Feynman index of the `d/dk` field response — the three field
/// legs and the six second-order pair solves, 9 solves for any atom count —
/// so the tensor is ANALYTIC. `tensor` is `(3N, 3, 3)` as
/// `[3κ + γ][a][b]`; `metric_grid_residue` the grid residue (theory (30.6*))
/// the tensor converges in `replication` by (the exact difference to the
/// displacement derivative of `α^cell` on this grid is (30.13)). With
/// `modes = True` the Γ modes of the folded supercell analytic Hessian and
/// their activities (Å⁴/amu per primitive cell), whose provenance is the
/// periodic Hessian's actual ingredient provenance. 3D bulk, closed or
/// collinear open shell (the reference decides the route).
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, replication = [1, 1, 1], modes = false,
    charge = 0, uhf = 0, params = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None))]
#[allow(clippy::too_many_arguments)]
fn periodic_raman<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    replication: [usize; 3],
    modes: bool,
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
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    let (calculator, molecule, options) = periodic_setup(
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
    let solver_config = response_solver_config(ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: response_accept_residual,
        divergence_factor: response_divergence_factor,
        min_denominator: response_min_denominator,
        preconditioner_floor: response_preconditioner_floor,
    })?;
    let report = crate::dfpt::field_raman::periodic_raman_report(
        &calculator,
        &molecule,
        &options,
        replication,
        &solver_config,
        modes,
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    let rows = |t: &[[[f64; 3]; 3]]| -> Vec<Vec<Vec<f64>>> {
        t.iter()
            .map(|plane| plane.iter().map(|row| row.to_vec()).collect())
            .collect()
    };
    let tensor = &report.tensor;
    out.set_item("tensor", rows(&tensor.dalpha_du))?;
    out.set_item("covariant", rows(&tensor.covariant))?;
    out.set_item("polarizability", tensor3x3(&tensor.polarizability))?;
    out.set_item("volume", tensor.volume)?;
    out.set_item("replication", replication.to_vec())?;
    out.set_item("max_abs", tensor.max_abs())?;
    out.set_item("metric_grid_residue", tensor.metric_grid_residue)?;
    out.set_item("interchange_residue", tensor.interchange_residue)?;
    out.set_item("asymmetry", tensor.asymmetry)?;
    out.set_item("sum_rule_residual", tensor.sum_rule_residual)?;
    out.set_item(
        "multiplier_antihermiticity",
        tensor.multiplier_antihermiticity,
    )?;
    out.set_item("imaginary_residue", tensor.imaginary_residue)?;
    out.set_item("operator_identity_defect", tensor.operator_identity_defect)?;
    out.set_item("real_space_imaginary", tensor.real_space_imaginary)?;
    out.set_item("operator_hermiticity", tensor.operator_hermiticity)?;
    out.set_item("interpolant_defect", tensor.interpolant_defect)?;
    out.set_item("open_shell", tensor.open_shell)?;
    out.set_item("solve_count", tensor.solve_count)?;
    out.set_item("boundary", format!("{:?}", tensor.boundary))?;
    out.set_item("iterations", tensor.iterations)?;
    out.set_item("provenance", format!("{:?}", report.provenance))?;
    if let Some(list) = report.modes.as_ref() {
        out.set_item(
            "frequencies_cm",
            list.iter().map(|m| m.frequency_cm).collect::<Vec<f64>>(),
        )?;
        out.set_item(
            "raman_activities",
            list.iter()
                .map(|m| m.raman_activity_a4_amu.unwrap_or(0.0))
                .collect::<Vec<f64>>(),
        )?;
        out.set_item(
            "depolarization_ratios",
            list.iter()
                .map(|m| m.raman_depolarization.unwrap_or(0.0))
                .collect::<Vec<f64>>(),
        )?;
        out.set_item(
            "rigid_body",
            list.iter().map(|m| m.rigid_body).collect::<Vec<bool>>(),
        )?;
    }
    if let Some(asymmetry) = report.dynamical_matrix_asymmetry {
        out.set_item("dynamical_matrix_asymmetry", asymmetry)?;
    }
    if let Some(provenance) = report.modes_provenance {
        out.set_item("modes_provenance", format!("{provenance:?}"))?;
    }
    set_report_log(&out, &report.messages, &report.warnings)?;
    set_solve_report(
        py,
        Some(&out),
        Some(report.converged),
        Some(tensor.residual),
        &report.warnings,
    )?;
    Ok(out)
}

/// The quantum metric of the occupied bands of an insulator on the `k` grid
/// `replication`, and the independent-particle optical conductivity at the
/// frequencies `omegas` (Eh) with the half width `width` (Eh).
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, replication, omegas = Vec::new(), width = 0.01,
    charge = 0, uhf = 0, params = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn quantum_metric<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    replication: [usize; 3],
    omegas: Vec<f64>,
    width: f64,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    if !(width.is_finite() && width > 0.0) || omegas.iter().any(|w| !w.is_finite()) {
        return Err(PyValueError::new_err(
            "quantum_metric: the frequencies must be finite and the width positive",
        ));
    }
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("quantum_metric", nn_model.as_deref(), &molecule, options)?;
    let report = crate::dfpt::quantum_metric::quantum_metric_report(
        &calculator,
        &molecule,
        &options,
        replication,
    )
    .map_err(to_py_err)?;
    let result = &report.result;
    let out = PyDict::new(py);
    out.set_item("metric", tensor3x3(&result.metric))?;
    out.set_item("covariant", tensor3x3(&result.covariant))?;
    out.set_item("spread", tensor3x3(&result.spread))?;
    out.set_item(
        "conductivity_moment",
        tensor3x3(&result.conductivity_moment()),
    )?;
    let points = &result.points;
    out.set_item(
        "k_points",
        points.iter().map(|p| p.k.to_vec()).collect::<Vec<_>>(),
    )?;
    out.set_item(
        "k_metric",
        points
            .iter()
            .map(|p| tensor3x3(&p.metric))
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "k_curvature",
        points
            .iter()
            .map(|p| p.curvature.to_vec())
            .collect::<Vec<_>>(),
    )?;
    out.set_item("k_gap", points.iter().map(|p| p.gap).collect::<Vec<_>>())?;
    out.set_item("omegas", omegas.clone())?;
    out.set_item("width", width)?;
    out.set_item(
        "conductivity",
        omegas
            .iter()
            .map(|&omega| tensor3x3(&result.conductivity(omega, width)))
            .collect::<Vec<_>>(),
    )?;
    out.set_item("electrons", result.electrons)?;
    out.set_item("volume", result.volume)?;
    out.set_item("direct_gap", result.direct_gap)?;
    out.set_item("operator_hermiticity", result.operator_hermiticity)?;
    out.set_item("replication", replication.to_vec())?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    Ok(out)
}

/// The six `response_*` solver keywords (module docs, "The response-solver
/// keywords") drive the CG loop.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, replication = [1, 1, 1], charge = 0,
    uhf = 0, params = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn dielectric_tensor<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    replication: [usize; 3],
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
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("dielectric_tensor", nn_model.as_deref(), &molecule, options)?;
    let solver_config = response_solver_config(ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: response_accept_residual,
        divergence_factor: response_divergence_factor,
        min_denominator: response_min_denominator,
        preconditioner_floor: response_preconditioner_floor,
    })?;
    let report = crate::dfpt::report::dielectric_tensor_report(
        &calculator,
        &molecule,
        &options,
        replication,
        &solver_config,
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item(
        "epsilon_infinity",
        tensor3x3(&report.response.epsilon_infinity),
    )?;
    out.set_item("polarizability", tensor3x3(&report.response.polarizability))?;
    out.set_item("volume", report.response.volume)?;
    out.set_item("replication", replication.to_vec())?;
    out.set_item("asymmetry", report.asymmetry)?;
    out.set_item("minimum_eigenvalue", report.minimum_eigenvalue)?;
    out.set_item("operator_hermiticity", report.response.operator_hermiticity)?;
    out.set_item("real_space_imaginary", report.response.real_space_imaginary)?;
    out.set_item("boundary", format!("{:?}", report.response.boundary))?;
    out.set_item("iterations", report.response.iterations)?;
    out.set_item("provenance", format!("{:?}", report.provenance))?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    set_solve_report(
        py,
        Some(&out),
        Some(report.converged),
        Some(report.response.residual),
        &report.warnings,
    )?;
    Ok(out)
}

/// The Berry-phase (Wilson-loop) macroscopic polarization `P` of one
/// primitive cell — **defined only MODULO the polarization quantum `a_alpha/V`,
/// so its absolute value is meaningful only as a DIFFERENCE along an adiabatic
/// path, reduced to the nearest quantum.** Periodic (3D bulk), closed shell.
///
/// A single `P` is one branch of a multivalued quantity: adding any lattice
/// vector over the volume gives an equally valid answer. What is physical is
/// `dP` between two geometries connected by a path. The result therefore
/// always carries `quantum` (3, 3 — the three `a_alpha/V`), `sampled` (which
/// LATTICE directions carried a string at all; fewer than three BvK divisions
/// carry none) and `determined` (which CARTESIAN components are complete)
/// beside `total`, and there is deliberately NO "reduce to the first branch"
/// convenience: it would hide the multivaluedness behind a plausible number.
///
/// Electronic (Wilson loop) + valence-ion term + the AES atomic-dipole
/// channel. There is no linear-response solve on this route, so `converged` is
/// the SCC fixed point's.
///
/// Returns a dict: `total` (3,), `electronic` (3,), `ionic` (3,),
/// `atomic_dipole` (3,), `quantum` (3, 3), `phase` (3, radians),
/// `string_length` (3,), `sampled` (3, bool), `determined` (3, bool),
/// `worst_link_deficit`, `volume`, `replication`, `provenance`, `converged`,
/// `max_residual`, `messages`, `warnings`. All atomic units.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, replication = [1, 1, 1], charge = 0,
    uhf = 0, params = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn berry_polarization<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    replication: [usize; 3],
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("berry_polarization", nn_model.as_deref(), &molecule, options)?;
    let report = crate::dfpt::report::berry_polarization_report(
        &calculator,
        &molecule,
        &options,
        replication,
    )
    .map_err(to_py_err)?;
    let polarization = &report.polarization;
    let out = PyDict::new(py);
    out.set_item("total", polarization.total.to_vec())?;
    out.set_item("electronic", polarization.electronic.to_vec())?;
    out.set_item("ionic", polarization.ionic.to_vec())?;
    out.set_item("atomic_dipole", polarization.atomic_dipole.to_vec())?;
    out.set_item("quantum", tensor3x3(&polarization.quantum))?;
    out.set_item("phase", polarization.phase.to_vec())?;
    out.set_item("string_length", polarization.string_length.to_vec())?;
    out.set_item("sampled", polarization.sampled.to_vec())?;
    out.set_item("determined", polarization.determined.to_vec())?;
    out.set_item("worst_link_deficit", polarization.worst_link_deficit)?;
    out.set_item("volume", report.volume)?;
    out.set_item("replication", replication.to_vec())?;
    out.set_item("provenance", format!("{:?}", report.provenance))?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    set_solve_report(
        py,
        Some(&out),
        Some(report.converged),
        None,
        &report.warnings,
    )?;
    Ok(out)
}

/// The QUANTIZED HALL CONDUCTANCE at a finite `B` under PBC (design §8.8 stage
/// the commensurate-flux magnetic supercell + §8.9 the Hall conductance). Periodic (3D bulk), closed or open
/// shell.
///
/// A uniform `B` breaks lattice translation at a general flux, so the field is
/// admitted ONLY at a COMMENSURATE flux `Phi_cell/Phi_0 = p/q` with `p, q`
/// coprime; at such a field a supercell of `q` primitive cells is an ordinary
/// Bloch problem carrying the same Peierls/London pair phase the molecular
/// route applies. An INCOMMENSURATE `field` RAISES, and the message names the
/// nearest admissible fields and the `q` each one costs — nothing is snapped
/// silently.
///
/// Name the field EITHER as `flux=(p, q)` — the exact fraction of the flux
/// quantum, which cannot be incommensurate by construction — OR as
/// `field=<B>`, the component of `B` normal to `plane` in ATOMIC UNITS
/// (`gxtb_rs` reports Tesla alongside). Exactly one of the two is required;
/// there is no default, because a flux nobody asked for is the silent snap
/// design §8.8 forbids. `plane` is a pair of DISTINCT lattice axes `0, 1, 2`. `max_q` is the magnetic-supercell budget (the magnetic cell
/// is `q` times the primitive basis). `mesh` is the number of `k` divisions
/// along each plane axis for the Fukui–Hatsugai–Suzuki plaquette sum, which is
/// an EXACT integer on any mesh that keeps every plaquette phase inside
/// `(-pi, pi]`: what a coarse mesh costs is VALIDITY, not accuracy, and
/// `worst_plaquette_phase_over_pi` is what says so.
///
/// **The bands are the PEIERLS spectrum of the converged ZERO-FIELD
/// Hamiltonian.** The density is not re-converged in the field; that is a
/// separate stage (the self-consistent periodic magnetic SCF) and is refused by name in the library.
///
/// Returns a dict: `flux` (a dict with `numerator`, `denominator`,
/// `flux_quanta`, `field_au`, `field_tesla`, `requested_field_au`,
/// `cell_area_bohr2`), `plateaus` (a list of dicts with `filling`,
/// `indirect_gap`, `chern` (None when no isolated manifold), `sigma_xy_si`,
/// `deviation`, `worst_plaquette_phase_over_pi`, `worst_link_deficit`,
/// `refusal`), `full_manifold_chern`, `bands`, `mesh`, `plane`, `replication`,
/// `open_shell`, `zeeman_shift` (None for a closed shell), `channel`
/// (`"restricted"`, `"alpha"` or `"beta"` — the two channels of an open shell
/// have DIFFERENT Fock blocks and therefore different magnetic spectra, so
/// `spin="alpha"` / `spin="beta"` selects and the result says which),
/// `messages`, `warnings`. Atomic units except `sigma_xy_si` (siemens) and
/// `field_tesla`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, field = None, flux = None,
    replication = [1, 1, 1],
    plane = [0, 1], max_q = 64, mesh = 12, spin = None, charge = 0,
    uhf = 0, params = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None))]
#[allow(clippy::too_many_arguments)]
fn quantum_hall<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    field: Option<f64>,
    flux: Option<(i64, usize)>,
    replication: [usize; 3],
    plane: [usize; 2],
    max_q: usize,
    mesh: usize,
    spin: Option<String>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    let request = match (flux, field) {
        (Some(_), Some(_)) => {
            return Err(PyValueError::new_err(
                "quantum_hall: give either `flux=(p, q)` or `field=<B in atomic units>`, \
                 not both. The fraction is exact by construction; the field is a request \
                 checked against the admissible set",
            ));
        }
        (None, None) => {
            return Err(PyValueError::new_err(
                "quantum_hall: name the field it is taken at with `flux=(p, q)` (the EXACT \
                 fraction of the flux quantum) or `field=<B in atomic units>`. There is no \
                 default, because a flux nobody asked for is the silent snap design section \
                 8.8 forbids",
            ));
        }
        (Some((numerator, denominator)), None) => {
            if denominator == 0 {
                return Err(PyValueError::new_err(
                    "quantum_hall: the flux denominator q must be positive",
                ));
            }
            crate::magnetic::commensurate::FluxRequest::Fraction {
                numerator,
                denominator,
            }
        }
        (None, Some(value)) => crate::magnetic::commensurate::FluxRequest::FieldAu(value),
    };
    if plane[0] > 2 || plane[1] > 2 || plane[0] == plane[1] {
        return Err(PyValueError::new_err(format!(
            "quantum_hall: plane must be two DISTINCT lattice axes in 0..3, got {plane:?}"
        )));
    }
    if max_q == 0 {
        return Err(PyValueError::new_err(
            "quantum_hall: max_q (the magnetic-supercell budget) must be at least 1",
        ));
    }
    if mesh < 3 {
        return Err(PyValueError::new_err(format!(
            "quantum_hall: mesh must be at least 3 (two points cannot resolve a winding), \
             got {mesh}"
        )));
    }
    let channel = match spin.as_deref() {
        None => None,
        Some("alpha") => Some(crate::dfpt::ground_state::ReferenceChannel::Alpha),
        Some("beta") => Some(crate::dfpt::ground_state::ReferenceChannel::Beta),
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "quantum_hall: unknown spin channel {other:?}: use 'alpha' or 'beta'"
            )));
        }
    };
    let (calculator, molecule, options) = periodic_setup(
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
    let report = crate::dfpt::report::quantum_hall_report(
        &calculator,
        &molecule,
        &options,
        replication,
        request,
        (plane[0], plane[1]),
        max_q,
        (mesh, mesh),
        channel,
    )
    .map_err(to_py_err)?;

    let out = PyDict::new(py);
    let flux = PyDict::new(py);
    flux.set_item("numerator", report.flux.numerator)?;
    flux.set_item("denominator", report.flux.denominator)?;
    flux.set_item("flux_quanta", report.flux.flux_quanta)?;
    flux.set_item("field_au", report.flux.field_au)?;
    flux.set_item("field_tesla", report.flux.field_tesla)?;
    flux.set_item("requested_field_au", report.flux.requested_field_au)?;
    flux.set_item("cell_area_bohr2", report.flux.cell_area_bohr2)?;
    out.set_item("flux", flux)?;
    let plateaus = pyo3::types::PyList::empty(py);
    for plateau in &report.plateaus {
        let entry = PyDict::new(py);
        entry.set_item("filling", plateau.filling)?;
        entry.set_item("indirect_gap", plateau.indirect_gap)?;
        entry.set_item("manifold_chern", plateau.manifold_chern)?;
        entry.set_item("chern", plateau.chern)?;
        entry.set_item("sigma_xy_si", plateau.sheet_conductance_si)?;
        entry.set_item("deviation", plateau.deviation)?;
        entry.set_item(
            "worst_plaquette_phase_over_pi",
            plateau.worst_plaquette_phase_over_pi,
        )?;
        entry.set_item("worst_link_deficit", plateau.worst_link_deficit)?;
        entry.set_item("refusal", plateau.refusal.clone())?;
        plateaus.append(entry)?;
    }
    out.set_item("plateaus", plateaus)?;
    out.set_item("full_manifold_chern", report.full_manifold_chern)?;
    out.set_item("bands", report.dimension)?;
    out.set_item("mesh", vec![report.mesh.0, report.mesh.1])?;
    out.set_item("plane", vec![report.plane.0, report.plane.1])?;
    out.set_item("replication", replication.to_vec())?;
    out.set_item("open_shell", report.open_shell)?;
    out.set_item("channel", report.channel)?;
    out.set_item("zeeman_shift", report.zeeman_shift.map(|(a, b)| vec![a, b]))?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    Ok(out)
}

/// Band group velocities and the EFFECTIVE MASS TENSOR at one `k` (the design notes
/// §18.2 band-derived quantities).
///
/// Atomic units throughout: `hbar = m_e = 1`, so `d2E/dk2` IS an inverse mass
/// and the effective mass in electron masses is its reciprocal.
///
/// `k` is FRACTIONAL (primitive reciprocal units); `tolerance` is the energy
/// window (Eh) that groups bands into one degenerate multiplet, and defaults
/// to the same `1e-6` floor below which the band-by-band `k`-derivative route
/// refuses to differentiate an eigenvector at all.
///
/// **A degenerate multiplet has no per-band 3x3 mass tensor.** The `|D|`
/// mass matrices `M^{ab}` do not generally commute, so no basis inside the
/// multiplet diagonalizes the mass along every direction at once. What is
/// returned for such a multiplet is `axial_mass` — the `|D|` eigenvalues of
/// `M^{aa}` along each Cartesian axis, i.e. DIAGONALIZED WITHIN the
/// multiplet — together with `commutator_defect`, which is at round-off
/// exactly when the three axes do happen to share an eigenbasis. An axis
/// along which the multiplet splits at FIRST order has no second-order mass
/// and its entry is `None`, with the measured splitting in `linear_splitting`.
///
/// **The bands are the Fourier interpolant of the converged BvK supercell
/// Fock.** Its resolution is set by `replication`, never by `k`.
///
/// Returns a dict: `k_fractional`, `k_cartesian`, `replication`,
/// `occupied_bands`, `degeneracy_tolerance`, `open_shell`, `channel`
/// (`"restricted"`, `"alpha"` or `"beta"`), `worst_gradient_imaginary`,
/// `worst_hermiticity_defect`, `multiplets` (a list of dicts with `bands`,
/// `degeneracy`, `energy`, `energy_spread`, `occupied`, `velocity`,
/// `linear_splitting`, `curvature` (None for a degenerate multiplet),
/// `principal_curvature`, `principal_axes`, `axial_curvature`, `axial_mass`,
/// `commutator_defect`, `warnings`), `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, replication = [1, 1, 1],
    k = [0.0, 0.0, 0.0], tolerance = None, spin = None, charge = 0,
    uhf = 0, params = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None))]
#[allow(clippy::too_many_arguments)]
fn effective_mass<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    replication: [usize; 3],
    k: [f64; 3],
    tolerance: Option<f64>,
    spin: Option<String>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    for value in k {
        if !value.is_finite() {
            return Err(PyValueError::new_err(format!(
                "effective_mass: every fractional k coordinate must be finite, got {k:?}"
            )));
        }
    }
    let tolerance = tolerance.unwrap_or(crate::dfpt::effective_mass::MASS_DEGENERACY_TOLERANCE);
    if !(tolerance.is_finite() && tolerance > 0.0) {
        return Err(PyValueError::new_err(format!(
            "effective_mass: tolerance must be finite and positive, got {tolerance}"
        )));
    }
    let channel = match spin.as_deref() {
        None => None,
        Some("alpha") => Some(crate::dfpt::ground_state::ReferenceChannel::Alpha),
        Some("beta") => Some(crate::dfpt::ground_state::ReferenceChannel::Beta),
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "effective_mass: unknown spin channel {other:?}: use 'alpha' or 'beta'"
            )));
        }
    };
    let (calculator, molecule, options) = periodic_setup(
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
    let report = crate::dfpt::report::effective_mass_report(
        &calculator,
        &molecule,
        &options,
        replication,
        k,
        tolerance,
        channel,
    )
    .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("k_fractional", report.k_fractional.to_vec())?;
    out.set_item("k_cartesian", report.k_cartesian.to_vec())?;
    out.set_item("replication", replication.to_vec())?;
    out.set_item("occupied_bands", report.occupied_bands)?;
    out.set_item("degeneracy_tolerance", report.degeneracy_tolerance)?;
    out.set_item("open_shell", report.open_shell)?;
    out.set_item("channel", report.channel)?;
    out.set_item("worst_gradient_imaginary", report.worst_gradient_imaginary)?;
    out.set_item("worst_hermiticity_defect", report.worst_hermiticity_defect)?;
    let multiplets = pyo3::types::PyList::empty(py);
    for row in &report.rows {
        let entry = PyDict::new(py);
        entry.set_item("bands", vec![row.bands.0, row.bands.1])?;
        entry.set_item("degeneracy", row.degeneracy)?;
        entry.set_item("energy", row.energy)?;
        entry.set_item("energy_spread", row.energy_spread)?;
        entry.set_item("occupied", row.occupied)?;
        entry.set_item(
            "velocity",
            row.velocity.iter().map(|v| v.to_vec()).collect::<Vec<_>>(),
        )?;
        entry.set_item("linear_splitting", row.linear_splitting.to_vec())?;
        entry.set_item(
            "curvature",
            row.curvature
                .map(|t| t.iter().map(|r| r.to_vec()).collect::<Vec<_>>()),
        )?;
        entry.set_item(
            "principal_curvature",
            row.principal_curvature.map(|v| v.to_vec()),
        )?;
        entry.set_item(
            "principal_axes",
            row.principal_axes
                .map(|t| t.iter().map(|r| r.to_vec()).collect::<Vec<_>>()),
        )?;
        entry.set_item("axial_curvature", row.axial_curvature.to_vec())?;
        entry.set_item("axial_mass", row.axial_mass.to_vec())?;
        entry.set_item("commutator_defect", row.commutator_defect)?;
        entry.set_item("warnings", row.warnings.clone())?;
        multiplets.append(entry)?;
    }
    out.set_item("multiplets", multiplets)?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    Ok(out)
}

/// ELECTRONIC Boltzmann transport in the constant relaxation time
/// approximation (electronic Boltzmann transport).
///
/// **Not the PHONON Boltzmann solver**, which design §18.1 (quasi-harmonic expansion and thermal transport) puts out of
/// scope by name. This is the closed-form electronic transport integral over
/// the analytic band velocities of band-derived quantities.
///
/// `sigma_over_tau` and `kappa_over_tau` are DIVIDED BY the relaxation time:
/// CRTA makes `τ` an input and no ground-state calculation determines one, so
/// returning a `σ` would mean inventing one. The Seebeck coefficient and the
/// Lorenz number are `τ`-FREE and are returned outright — and they are the
/// quantities the gates use.
///
/// `temperatures` is REQUIRED and has no default: every tensor here is a
/// function OF temperature. `doping` adds electrons per primitive cell; `mu`
/// replaces the carrier-count solve outright, and the two are mutually
/// exclusive. On an OPEN-SHELL reference both spin channels are summed under
/// ONE chemical potential, which is the physical statement and why there is
/// no channel to select.
///
/// Returns a dict: `replication`, `mesh`, `volume`, `open_shell`,
/// `electrons_per_cell`, `doping_per_cell`, `rows` (a list of dicts with
/// `temperature`, `kt`, `chemical_potential`, `carriers_per_cell`,
/// `carrier_residual`, `sigma_over_tau`, `sigma_roundoff_bound`, `kappa_over_tau`,
/// `seebeck_microvolt_per_kelvin`, `lorenz`, `lorenz_average` (None when
/// conductivity is unresolved), `sigma_principal`, `conducting_directions`,
/// `onsager_defect`, `range_defect`, `dos_at_mu`, `degenerate_fraction`,
/// `warnings`), `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, temperatures, replication = [1, 1, 1],
    mesh = [12, 12, 12], doping = 0.0, mu = None, charge = 0,
    uhf = 0, params = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None))]
#[allow(clippy::too_many_arguments)]
fn boltzmann_transport<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    temperatures: Vec<f64>,
    replication: [usize; 3],
    mesh: [usize; 3],
    doping: f64,
    mu: Option<f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    if temperatures.is_empty() {
        return Err(PyValueError::new_err(
            "boltzmann_transport: give at least one temperature in kelvin. There is no \
             default, because every tensor reported is a function OF temperature",
        ));
    }
    for value in &temperatures {
        if !(value.is_finite() && *value > 0.0) {
            return Err(PyValueError::new_err(format!(
                "boltzmann_transport: every temperature must be finite and positive, got \
                 {value}"
            )));
        }
    }
    if mesh.contains(&0) {
        return Err(PyValueError::new_err(format!(
            "boltzmann_transport: the transport mesh must be positive in every direction, \
             got {mesh:?}"
        )));
    }
    if mu.is_some() && doping != 0.0 {
        return Err(PyValueError::new_err(
            "boltzmann_transport: `mu` and `doping` both fix the carrier count; give one. \
             The chemical potential IS the carrier count",
        ));
    }
    if !doping.is_finite() {
        return Err(PyValueError::new_err(format!(
            "boltzmann_transport: doping must be finite, got {doping}"
        )));
    }
    let (calculator, molecule, options) = periodic_setup(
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
    let report = crate::dfpt::report::transport_report(
        &calculator,
        &molecule,
        &options,
        replication,
        mesh,
        &temperatures,
        doping,
        mu,
    )
    .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("replication", replication.to_vec())?;
    out.set_item("mesh", mesh.to_vec())?;
    out.set_item("volume", report.volume)?;
    out.set_item("open_shell", report.open_shell)?;
    out.set_item("electrons_per_cell", report.electrons_per_cell)?;
    out.set_item("doping_per_cell", report.doping_per_cell)?;
    let rows = pyo3::types::PyList::empty(py);
    let nested = |t: &[[f64; 3]; 3]| -> Vec<Vec<f64>> { t.iter().map(|r| r.to_vec()).collect() };
    for row in &report.rows {
        let entry = PyDict::new(py);
        entry.set_item("temperature", row.temperature_kelvin)?;
        entry.set_item("kt", row.kt)?;
        entry.set_item("chemical_potential", row.chemical_potential)?;
        entry.set_item("carriers_per_cell", row.carriers_per_cell)?;
        entry.set_item("carrier_residual", row.carrier_residual)?;
        entry.set_item("sigma_over_tau", nested(&row.sigma_over_tau))?;
        entry.set_item("sigma_roundoff_bound", nested(&row.sigma_roundoff_bound))?;
        entry.set_item("kappa_over_tau", nested(&row.kappa_over_tau))?;
        entry.set_item(
            "seebeck_microvolt_per_kelvin",
            nested(&row.seebeck_microvolt_per_kelvin),
        )?;
        entry.set_item("lorenz", nested(&row.lorenz))?;
        entry.set_item("lorenz_average", row.lorenz_average)?;
        entry.set_item("sigma_principal", row.sigma_principal.to_vec())?;
        entry.set_item("conducting_directions", row.conducting_directions)?;
        entry.set_item("onsager_defect", row.onsager_defect)?;
        entry.set_item("range_defect", row.range_defect)?;
        entry.set_item("dos_at_mu", row.dos_at_mu)?;
        entry.set_item("degenerate_fraction", row.degenerate_fraction)?;
        entry.set_item("warnings", row.warnings.clone())?;
        rows.append(entry)?;
    }
    out.set_item("rows", rows)?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    Ok(out)
}

/// The BERRY CURVATURE DIPOLE (the Berry curvature dipole): the intrinsic,
/// time-reversal-even second-order Hall coefficient
/// `D_ab = Σ_n ∫[dk] f_0 ∂_a Ω^n_b` in its Fermi-surface form — the exact
/// band velocities of `d/dk` times the per-band Fukui–Hatsugai–Suzuki
/// plaquette curvature, under the same Fermi window and chemical potential
/// `boltzmann_transport` uses. A pseudotensor (zero in a centrosymmetric
/// crystal) and a Fermi-surface quantity (zero in a gapped crystal at
/// `T → 0`), so `temperature` is REQUIRED and the neutral filling of an
/// insulator returns zero with `active_states = 0` and a warning saying why.
///
/// Returns a dict: `replication`, `mesh`, `shifted`, `volume`, `open_shell`,
/// `electrons_per_cell`, `doping_per_cell`, `temperature`, `kt`,
/// `chemical_potential`, `carriers_per_cell`, `carrier_residual`, `dipole`
/// (3 × 3, dimensionless in 3D; row = velocity index, column = curvature index),
/// `antisymmetric_vector`, `symmetric_traceless`, `trace`, `active_states`,
/// `worst_link_deficit`, `worst_plaquette_phase_over_pi`,
/// `worst_velocity_imaginary`, `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, temperature, replication = [1, 1, 1],
    mesh = [12, 12, 12], doping = 0.0, mu = None, shifted = true, charge = 0, uhf = 0,
    params = None, scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None))]
#[allow(clippy::too_many_arguments)]
fn berry_curvature_dipole<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    temperature: f64,
    replication: [usize; 3],
    mesh: [usize; 3],
    doping: f64,
    mu: Option<f64>,
    shifted: bool,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(PyValueError::new_err(format!(
            "berry_curvature_dipole: the temperature must be finite and positive, got \
             {temperature} K; the Fermi window has no value at kT = 0"
        )));
    }
    if mesh.iter().any(|&n| n < 3) {
        return Err(PyValueError::new_err(format!(
            "berry_curvature_dipole: the mesh needs at least 3 divisions along every axis \
             (a plaquette needs a neighbour on each side), got {mesh:?}"
        )));
    }
    if mu.is_some() && doping != 0.0 {
        return Err(PyValueError::new_err(
            "berry_curvature_dipole: `mu` and `doping` both fix the carrier count; give one. \
             The chemical potential IS the carrier count",
        ));
    }
    if !doping.is_finite() {
        return Err(PyValueError::new_err(format!(
            "berry_curvature_dipole: doping must be finite, got {doping}"
        )));
    }
    let (calculator, molecule, options) = periodic_setup(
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
    let request = crate::dfpt::berry_dipole::BerryDipoleRequest {
        mesh,
        temperature_kelvin: temperature,
        chemical_potential: mu,
        doping_per_cell: doping,
        shifted,
    };
    let report = crate::dfpt::berry_dipole::berry_dipole_report(
        &calculator,
        &molecule,
        &options,
        replication,
        &request,
    )
    .map_err(to_py_err)?;

    let out = PyDict::new(py);
    let nested = |t: &[[f64; 3]; 3]| -> Vec<Vec<f64>> { t.iter().map(|r| r.to_vec()).collect() };
    let result = &report.result;
    out.set_item("replication", replication.to_vec())?;
    out.set_item("mesh", result.mesh.to_vec())?;
    out.set_item("shifted", result.shifted)?;
    out.set_item("volume", result.volume)?;
    out.set_item("open_shell", report.open_shell)?;
    out.set_item("electrons_per_cell", report.electrons_per_cell)?;
    out.set_item("doping_per_cell", report.doping_per_cell)?;
    out.set_item("temperature", result.temperature_kelvin)?;
    out.set_item("kt", result.kt)?;
    out.set_item("chemical_potential", result.chemical_potential)?;
    out.set_item("carriers_per_cell", result.carriers_per_cell)?;
    out.set_item("carrier_residual", result.carrier_residual)?;
    out.set_item("dipole", nested(&result.dipole))?;
    out.set_item("antisymmetric_vector", result.antisymmetric_vector.to_vec())?;
    out.set_item("symmetric_traceless", nested(&result.symmetric_traceless))?;
    out.set_item("trace", result.trace)?;
    out.set_item("active_states", result.active_states)?;
    out.set_item("worst_link_deficit", result.worst_link_deficit)?;
    out.set_item(
        "worst_plaquette_phase_over_pi",
        result.worst_plaquette_phase_over_pi,
    )?;
    out.set_item("worst_velocity_imaginary", result.worst_velocity_imaginary)?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    Ok(out)
}

/// HYBRID WANNIER CHARGE CENTRES and their flow (Wannier charge centres).
///
/// The eigenphases of the Wilson loop of the occupied manifold along
/// `loop_axis`, as a function of `flow_axis`. The centres are in `[0, 1)`, in
/// units of the lattice vector along the loop axis, in the SAME sign
/// convention `dfpt::berry` uses for the polarization.
///
/// The winding of their sum is the CHERN NUMBER of the `(loop, flow)` plane,
/// and the result carries the SAME integer computed through the
/// Fukui–Hatsugai–Suzuki plaquette sum as well — a genuinely different
/// algorithm, so the two agreeing is worth more than either alone.
/// `plaquette_chern` is `None` when that route declines the manifold on its
/// mesh, with the reason in `messages`.
///
/// The Chern number is MINUS the forward winding of `total_phase`: that sign
/// is lattice Stokes (the plaquette sum telescopes to a BACKWARD difference),
/// not a convention choice, and `total_phase_winding` carries the raw value so
/// the convention stays visible.
///
/// Returns a dict: `replication`, `loop_axis`, `flow_axis`, `offset`,
/// `loop_divisions`, `flow_divisions`, `bands`, `centres` (a list of lists,
/// one per flow point, ascending within each), `total_phase`,
/// `chern_winding`, `total_phase_winding`, `plaquette_chern`,
/// `worst_phase_step`, `worst_unitarity_defect`, `worst_sum_defect`,
/// `open_shell`, `channel`, `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, replication = [1, 1, 1],
    loop_axis = 0, flow_axis = 1, offset = 0.0, loop_divisions = 24,
    flow_points = 48, spin = None, charge = 0,
    uhf = 0, params = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None))]
#[allow(clippy::too_many_arguments)]
fn wannier_flow<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    replication: [usize; 3],
    loop_axis: usize,
    flow_axis: usize,
    offset: f64,
    loop_divisions: usize,
    flow_points: usize,
    spin: Option<String>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    if loop_axis > 2 || flow_axis > 2 || loop_axis == flow_axis {
        return Err(PyValueError::new_err(format!(
            "wannier_flow: loop_axis and flow_axis must be two DISTINCT reciprocal axes in \
             0..3, got ({loop_axis}, {flow_axis})"
        )));
    }
    if loop_divisions < 2 {
        return Err(PyValueError::new_err(format!(
            "wannier_flow: loop_divisions must be at least 2 (one point is not a loop), got \
             {loop_divisions}"
        )));
    }
    if flow_points < 3 {
        return Err(PyValueError::new_err(format!(
            "wannier_flow: flow_points must be at least 3 (two cannot resolve a winding), \
             got {flow_points}"
        )));
    }
    if !offset.is_finite() {
        return Err(PyValueError::new_err(format!(
            "wannier_flow: offset must be finite, got {offset}"
        )));
    }
    let channel = match spin.as_deref() {
        None => None,
        Some("alpha") => Some(crate::dfpt::ground_state::ReferenceChannel::Alpha),
        Some("beta") => Some(crate::dfpt::ground_state::ReferenceChannel::Beta),
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "wannier_flow: unknown spin channel {other:?}: use 'alpha' or 'beta'"
            )));
        }
    };
    let (calculator, molecule, options) = periodic_setup(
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
    let report = crate::dfpt::report::wannier_flow_report(
        &calculator,
        &molecule,
        &options,
        replication,
        loop_axis,
        flow_axis,
        offset,
        loop_divisions,
        flow_points,
        channel,
    )
    .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("replication", replication.to_vec())?;
    out.set_item("loop_axis", report.loop_axis)?;
    out.set_item("flow_axis", report.flow_axis)?;
    out.set_item("offset", report.offset)?;
    out.set_item("loop_divisions", report.loop_divisions)?;
    out.set_item("flow_divisions", report.flow_divisions)?;
    out.set_item("bands", report.bands)?;
    out.set_item("centres", report.centres.clone())?;
    out.set_item("total_phase", report.total_phase.clone())?;
    out.set_item("chern_winding", report.chern_winding)?;
    out.set_item("total_phase_winding", report.total_phase_winding)?;
    out.set_item("plaquette_chern", report.plaquette_chern)?;
    out.set_item("worst_phase_step", report.worst_phase_step)?;
    out.set_item("worst_unitarity_defect", report.worst_unitarity_defect)?;
    out.set_item("worst_sum_defect", report.worst_sum_defect)?;
    out.set_item("open_shell", report.open_shell)?;
    out.set_item("channel", report.channel)?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    Ok(out)
}

/// Periodic third-order force constants on a BvK supercell (EXPERIMENTAL).
///
/// `route="analytic"` (default): the 2n+1 tensor on the supercell, no
/// displacement, closed-shell cells; `provenance` says `FiniteDifference`
/// only when the retired periodic AES `F_R` rows (the periodic AES F_R ledger item, closed; the
/// `DIAG_PERIODIC_AES_FR_FD` switch) entered the legs.
/// `route="hessian-differences"`: `6*nat` analytic supercell Hessians
/// differenced with `step` (default 5e-3 bohr); there the permutation
/// residual is a MIXED-PARTIAL identity, so exceeding 1e-4 Eh/bohr^3 says
/// the analytic Hessian is not integrable. A `step` on the analytic route
/// is refused.
///
/// Returns a dict: `constants` (3*nat_primitive matrices of
/// 3*N_super x 3*N_super, nested), `primitive_atoms`, `replication`,
/// `route`, `step` (None on the analytic route), `provenance`,
/// `permutation_residual`, `acoustic_residual`, `table` (the sparse export
/// text), `messages`, `warnings`. `return_tensor=False` omits `constants` for
/// a large supercell.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, replication = [1, 1, 1],
    step = None, route = None, threshold = 1.0e-10,
    return_tensor = true, charge = 0, uhf = 0, params = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn cubic_force_constants<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    replication: [usize; 3],
    step: Option<f64>,
    route: Option<String>,
    threshold: f64,
    return_tensor: bool,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("cubic_force_constants", nn_model.as_deref(), &molecule, options)?;
    let route = match (route.as_deref(), step) {
        (None | Some("analytic"), None) => crate::phonon::cubic::CubicRoute::Analytic,
        (None | Some("analytic"), Some(_)) => {
            return Err(PyValueError::new_err(
                "step is the displacement of route='hessian-differences'; the default \
                 analytic route differentiates nothing",
            ));
        }
        (Some("hessian-differences"), step) => {
            crate::phonon::cubic::CubicRoute::HessianDifferences {
                step: step.unwrap_or(crate::phonon::cubic::DEFAULT_CUBIC_STEP),
            }
        }
        (Some(other), _) => {
            return Err(PyValueError::new_err(format!(
                "route must be 'analytic' or 'hessian-differences', got '{other}'"
            )));
        }
    };
    let report = crate::phonon::cubic::periodic_cubic_force_constant_report(
        &calculator,
        &molecule,
        replication,
        &options,
        route,
        &crate::response::cubic_force::AnalyticCubicOptions::default(),
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    if return_tensor {
        out.set_item("constants", matrices_to_nested(&report.constants.constants))?;
    } else {
        out.set_item("constants", py.None())?;
    }
    out.set_item("primitive_atoms", report.constants.primitive_atoms)?;
    out.set_item("replication", report.constants.replication.to_vec())?;
    out.set_item(
        "route",
        match report.route {
            crate::phonon::cubic::CubicRoute::Analytic => "analytic",
            crate::phonon::cubic::CubicRoute::HessianDifferences { .. } => "hessian-differences",
        },
    )?;
    out.set_item("step", report.step())?;
    out.set_item("provenance", format!("{:?}", report.constants.provenance))?;
    out.set_item(
        "permutation_residual",
        report.constants.permutation_residual,
    )?;
    out.set_item("acoustic_residual", report.constants.acoustic_residual)?;
    out.set_item(
        "table",
        report.constants.export_text(threshold).map_err(to_py_err)?,
    )?;
    // The module's own threshold judgements first, then the SOLVER verdict
    // merged on top (design §2.2): `set_solve_report` merges rather than
    // replaces, ANDs `converged`, and re-emits each line as a Python
    // UserWarning. Before this the dict carried neither the flag nor any
    // `WARNING [cpscf]` line from the 2*3N_p displaced Hessians, while the
    // ASE docstring told the caller to read them. Unlike the VPT2 route
    // below, `converged` is KNOWN here: the displaced Hessians are solved on
    // this thread, so the report is returned rather than captured.
    set_report_log(&out, &report.messages, &report.warnings)?;
    set_solve_report(
        py,
        Some(&out),
        Some(report.constants.converged),
        None,
        &report.constants.warnings,
    )?;
    Ok(out)
}

/// Decode one Python probe into a [`crate::phonon::probe::DisplacementProbe`].
///
/// An INTEGER is a home-cell Cartesian coordinate `3*atom + axis`; a SEQUENCE
/// of floats is an arbitrary displacement pattern over the whole supercell.
/// The two are different objects, not two spellings of one — see
/// `crate::phonon::probe` on what a direction costs in diagnostics — so the
/// decoding is explicit and anything else is refused by name rather than
/// coerced into whichever happens to parse.
fn decode_probe(value: &Bound<'_, PyAny>) -> PyResult<crate::phonon::probe::DisplacementProbe> {
    use crate::phonon::probe::DisplacementProbe;
    if let Ok(coordinate) = value.extract::<usize>() {
        return Ok(DisplacementProbe::Coordinate(coordinate));
    }
    if let Ok(direction) = value.extract::<Vec<f64>>() {
        return Ok(DisplacementProbe::Direction(direction));
    }
    Err(PyValueError::new_err(
        "a displacement probe is either an INTEGER home-cell coordinate (3*atom + axis) or a \
         SEQUENCE of 3*N_super floats giving a displacement pattern; got neither",
    ))
}

/// Phi3 contracted on its FIRST index with each probe. Periodic only.
///
/// TWO analytic supercell Hessians per probe, against the full tensor's
/// 2*3*nat_primitive — and the entries returned are the same numbers the full
/// tensor carries, so restricting the request is exact rather than
/// approximate. A three-phonon solver that wants one mode's coupling passes
/// that mode's displacement pattern and pays two Hessians whatever the cell
/// size.
///
/// `probes` is a list whose entries are each an INTEGER home coordinate
/// (3*atom + axis, reproducing that row of the full tensor bit for bit) or a
/// LIST of 3*N_super floats (an arbitrary pattern; the amplitude is the
/// caller's, and the step stays a displacement in bohr whatever it is).
///
/// Returns a dict: `blocks` (one 3*N_super x 3*N_super matrix per probe,
/// nested), `probes` (labels), `primitive_atoms`, `replication`, `step`,
/// `integrability_residual` (None when the request could not check it -- a
/// lone direction probe pairs with nothing, and an unchecked residual is not
/// a clean one), `integrability_checked`, `acoustic_residual`,
/// `hessian_evaluations`, `converged`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, probes, replication = [1, 1, 1],
    step = crate::phonon::cubic::DEFAULT_CUBIC_STEP, charge = 0, uhf = 0, params = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn cubic_force_constants_along<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    probes: Vec<Bound<'py, PyAny>>,
    replication: [usize; 3],
    step: f64,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    let decoded = probes
        .iter()
        .map(decode_probe)
        .collect::<PyResult<Vec<_>>>()?;
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("cubic_force_constants_along", nn_model.as_deref(), &molecule, options)?;
    let block = crate::phonon::cubic::periodic_cubic_force_constants_for(
        &calculator,
        &molecule,
        replication,
        &options,
        step,
        &decoded,
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("blocks", matrices_to_nested(&block.blocks))?;
    let labels: Vec<String> = block.probes.iter().map(|probe| probe.label()).collect();
    out.set_item("probes", labels)?;
    out.set_item("primitive_atoms", block.primitive_atoms)?;
    out.set_item("replication", block.replication.to_vec())?;
    out.set_item("step", block.step)?;
    match block.integrability.value() {
        Some(residual) => out.set_item("integrability_residual", residual)?,
        None => out.set_item("integrability_residual", py.None())?,
    }
    out.set_item("integrability_checked", block.integrability.checked)?;
    out.set_item("acoustic_residual", block.acoustic_residual)?;
    out.set_item("hessian_evaluations", block.hessian_evaluations)?;
    set_solve_report(py, Some(&out), Some(block.converged), None, &block.warnings)?;
    Ok(out)
}

/// Phi4 contracted on its FIRST TWO indices with each probe pair. Periodic
/// only.
///
/// FOUR analytic supercell Hessians per pair of distinct probes, or two plus
/// one shared centre per pair of EQUAL ones -- against the full tensor's
/// 1 + 2n + 4*binom(n,2). The equal-probe case is detected from the RESOLVED
/// directions, so an integer coordinate and the matching unit vector are
/// recognised as the same probe rather than run as a four-corner stencil
/// whose two off-diagonal corners are the same geometry.
///
/// `pairs` is a list of two-element sequences, each entry decoded exactly as
/// in `cubic_force_constants_along`.
///
/// Returns a dict: `blocks`, `pairs` (label pairs), `primitive_atoms`,
/// `replication`, `step`, `integrability_residual` (None when the request
/// could not check it -- the identity needs TWO entries sharing a first
/// coordinate, so a lone pair pairs with nothing, and an unchecked residual is
/// not a clean one), `integrability_checked`, `acoustic_residual`,
/// `hessian_evaluations`, `converged`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, pairs, replication = [1, 1, 1],
    step = crate::phonon::quartic::DEFAULT_QUARTIC_STEP, charge = 0, uhf = 0, params = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn quartic_force_constants_along<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    pairs: Vec<Bound<'py, PyAny>>,
    replication: [usize; 3],
    step: f64,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    let mut decoded = Vec::with_capacity(pairs.len());
    for pair in &pairs {
        let entries: Vec<Bound<'py, PyAny>> = pair.extract().map_err(|_| {
            PyValueError::new_err(
                "each quartic entry must be a two-element sequence of displacement probes",
            )
        })?;
        if entries.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "each quartic entry must hold exactly two probes, got {}",
                entries.len()
            )));
        }
        decoded.push((decode_probe(&entries[0])?, decode_probe(&entries[1])?));
    }
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("quartic_force_constants_along", nn_model.as_deref(), &molecule, options)?;
    let block = crate::phonon::quartic::periodic_quartic_force_constants_for(
        &calculator,
        &molecule,
        replication,
        &options,
        step,
        &decoded,
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("blocks", matrices_to_nested(&block.blocks))?;
    let labels: Vec<Vec<String>> = block
        .pairs
        .iter()
        .map(|(left, right)| vec![left.label(), right.label()])
        .collect();
    out.set_item("pairs", labels)?;
    out.set_item("primitive_atoms", block.primitive_atoms)?;
    out.set_item("replication", block.replication.to_vec())?;
    out.set_item("step", block.step)?;
    // The integrability coverage, in the same shape the cubic block route
    // uses: `None` rather than `Some(0.0)` when the request cross-checked
    // nothing, because an UNCHECKED residual is not a clean one. The quartic
    // identity needs two entries sharing a first coordinate, so a lone pair
    // reports `checked = 0`.
    match block.integrability.value() {
        Some(residual) => out.set_item("integrability_residual", residual)?,
        None => out.set_item("integrability_residual", py.None())?,
    }
    out.set_item("integrability_checked", block.integrability.checked)?;
    out.set_item("acoustic_residual", block.acoustic_residual)?;
    out.set_item("hessian_evaluations", block.hessian_evaluations)?;
    set_solve_report(py, Some(&out), Some(block.converged), None, &block.warnings)?;
    Ok(out)
}

/// A self-consistent field converged IN a finite uniform MAGNETIC field.
///
/// `field` is `(Bx, By, Bz)` in atomic units; **1 a.u. = 1715.3 T** on this
/// track's Gaussian convention (`mu_B = 1/(2c) = alpha/2`), so a laboratory
/// 10 T field is `5.8e-3` a.u. and the strong-field regime the literature
/// calls interesting starts near 100 a.u.
///
/// The Hamiltonian is `H(B)_uv = Theta_uv * H_gxtb_uv + Theta * (t1 + t2)`
/// with the GIAO London pair phase `Theta_uv = exp((i/2c) B.(R_u x R_v))`, and
/// the SCF is genuinely COMPLEX. Two things about it are worth knowing before
/// reading a number out:
///
///   * `t1 + t2` (`T^mag`) is a DECLARED MODEL EXTENSION, not a consequence of
///     the phase. g-xTB's H0 is a parametrised two-centre form rather than an
///     operator integral, so London-phase inheritance alone produces no
///     paramagnetic `L.B/2c` and no diamagnetic `A^2/8c^2`. Set
///     `tmag=False` to measure what it contributes.
///   * `full_phase=True` evaluates the London phase inside the molecular
///     operator integrals, including generated H0 anisotropy and the AES
///     multipoles.
///
/// The analytic finite-field nuclear gradient uses the pair-midpoint model
/// through the separate `magnetic_field_gradient` entry point.
///
/// Returns a dict: `field`, `field_tesla`, `model`, `phase_model`, `total`,
/// `zero_field_total`, `magnetic` (= `E(B) - E(0)`, the field's own
/// contribution, None when the zero-field reference was not requested),
/// `h0`, `acp`, `exchange`, `tmag`, `spin`, `spin_zeeman`, `charge_terms`,
/// `orbital_energies`, `cycles`, `residual`, `energy_delta`,
/// `hermiticity_defect` (MEASURED, asserted and never symmetrized),
/// `peierls_defect`, `converged`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, field, full_phase = false, tmag = true,
    zero_field_reference = true, spin_zeeman = true, charge = 0, uhf = 0, params = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn magnetic_field<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    field: [f64; 3],
    full_phase: bool,
    tmag: bool,
    zero_field_reference: bool,
    spin_zeeman: bool,
    charge: i32,
    uhf: u8,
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
    use crate::magnetic::{LondonPhaseModel, MagneticFieldRequest, MagneticModel};
    let (calculator, molecule, mut options) = molecular_setup(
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
        None,
        None,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let mut request = MagneticFieldRequest::new(field);
    if full_phase {
        request.options.phase_model = LondonPhaseModel::FullOperator;
        request.options.scf.apply_convergence_controls(
            scf_max_cycles, scf_energy_tol, scf_density_tol, scf_residual_tol,
        );
    }
    if !tmag {
        request.options.model = MagneticModel::LondonPhaseInheritance;
    }
    request.options.include_zero_field_reference = zero_field_reference;
    request.options.include_spin_zeeman = spin_zeeman;
    options.magnetic_field = Some(request);
    let generated = calculator
        .generate_scf_state(&molecule, options)
        .map_err(to_py_err)?;
    let run = generated.magnetic_field.as_ref().ok_or_else(|| {
        PyValueError::new_err(
            "the finite-B SCF did not attach to the state; this is a wiring defect, not an \
             input problem",
        )
    })?;

    // The DERIVED constant (see `magnetic::TESLA_PER_ATOMIC_UNIT`). A rounded
    // literal here disagreed with the crate by 2.6e-5 relative.
    const TESLA_PER_AU: f64 = crate::magnetic::TESLA_PER_ATOMIC_UNIT;
    let out = PyDict::new(py);
    out.set_item("field", run.field.to_vec())?;
    out.set_item(
        "field_tesla",
        run.field
            .iter()
            .map(|b| b * TESLA_PER_AU)
            .collect::<Vec<_>>(),
    )?;
    out.set_item("model", format!("{:?}", run.model))?;
    out.set_item("phase_model", format!("{:?}", run.phase_model))?;
    let breakdown = &run.breakdown;
    out.set_item("total", breakdown.total)?;
    match breakdown.zero_field_total {
        Some(value) => out.set_item("zero_field_total", value)?,
        None => out.set_item("zero_field_total", py.None())?,
    }
    match breakdown.magnetic {
        Some(value) => out.set_item("magnetic", value)?,
        None => out.set_item("magnetic", py.None())?,
    }
    out.set_item("h0", breakdown.h0)?;
    out.set_item("acp", breakdown.acp)?;
    out.set_item("exchange", breakdown.exchange)?;
    out.set_item("tmag", breakdown.tmag)?;
    out.set_item("spin", breakdown.spin)?;
    out.set_item("spin_zeeman", breakdown.spin_zeeman)?;
    let charge_terms = PyDict::new(py);
    for (name, value) in &breakdown.charge_terms {
        charge_terms.set_item(name, value)?;
    }
    out.set_item("charge_terms", charge_terms)?;
    out.set_item("orbital_energies", run.orbital_energies.clone())?;
    out.set_item("cycles", run.cycles)?;
    out.set_item("residual", run.residual)?;
    out.set_item("energy_delta", run.energy_delta)?;
    out.set_item("hermiticity_defect", run.hermiticity_defect)?;
    out.set_item("peierls_defect", run.peierls_defect.to_vec())?;
    set_solve_report(py, Some(&out), Some(run.converged), Some(run.residual), &[])?;
    Ok(out)
}

/// The GEOMETRY GRADIENT `dE(B)/dR` of a state converged IN a finite uniform
/// MAGNETIC field (design §8.2 (the imaginary response and magnetizability)). Molecular only.
///
/// `field` is `(Bx, By, Bz)` in atomic units; **1 a.u. = 1715.3 T** on this
/// track's Gaussian convention. Both references are covered: RESTRICTED, and
/// COLLINEAR OPEN-SHELL (pass `uhf >= 1`, or a charge that makes the molecule
/// a radical).
///
/// # The legs, and why they are returned
///
/// At `B = 0` a nuclear displacement moves only the integrals. At finite `B`
/// the London pair phase `theta_uv = (1/2c) B.(R_u x R_v)` is itself built
/// from the nuclear coordinates, so it has its own derivative and that
/// derivative multiplies EVERY family. The returned per-leg vectors are the
/// whole content of the difference from a field-free gradient, so a caller can
/// see how large each finite-`B`-only term is instead of differencing two
/// runs:
///
///   `exchange_correction`, `acp_correction` -- the phased blocks against
///       production's own at the effective density;
///   `phase_leg`, `acp_phase_leg` -- the two `d(phase)/dR` contractions;
///   `tmag_leg` (+ `tmag_midpoint_channel`) -- the declared `T^mag`
///       extension's integral derivatives, whose moments are referred to the
///       PAIR MIDPOINT and therefore carry a chain rule no other family has;
///   `zeeman_integral_leg`, `zeeman_phase_leg`, `zeeman_pulay_leg` --
///       OPEN SHELL ONLY. The spin-Zeeman block `g_e mu_B B.S` is a multiple
///       of the PHASED METRIC, so it contributes an explicit leg AND a Pulay
///       leg through the energy-weighted density; the two cancel (the block's
///       energy `shift*(N_alpha - N_beta)` does not depend on the geometry),
///       and they are reported because keeping only one half is wrong by the
///       full size of the other while passing every symmetry check.
///
/// `gradient` is `dE/dR` in Hartree/bohr and `forces` is its negation.
///
/// Returns a dict: `field`, `field_tesla`, `model`, `phase_model`,
/// `open_shell`, `energy` (= `E(B)`, the functional the gradient
/// differentiates), `energy_breakdown`, `gradient`, `forces`,
/// `zero_field_reference`, the seven leg vectors above, `tmag_energy`,
/// `spin_zeeman_energy`, `spin_energy` (None for a restricted reference),
/// `exchange_energy`, `acp_energy`, `cycles`, `residual`, `energy_delta`,
/// `hermiticity_defect`, `provenance` (always 'Analytic' — an unconverged
/// finite-B SCF is REFUSED rather than differentiated), `converged`,
/// `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, field, full_phase = false, tmag = true,
    spin_zeeman = true, charge = 0, uhf = 0, params = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn magnetic_field_gradient<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    field: [f64; 3],
    full_phase: bool,
    tmag: bool,
    spin_zeeman: bool,
    charge: i32,
    uhf: u8,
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
    use crate::magnetic::{LondonPhaseModel, MagneticFieldRequest, MagneticModel};
    let (calculator, molecule, mut options) = molecular_setup(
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
        None,
        None,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let mut request = MagneticFieldRequest::new(field);
    if full_phase {
        request.options.phase_model = LondonPhaseModel::FullOperator;
    }
    if !tmag {
        request.options.model = MagneticModel::LondonPhaseInheritance;
    }
    request.options.include_spin_zeeman = spin_zeeman;
    // The zero-field reference SCF is a SECOND solve and the gradient does not
    // read it, so it is switched off here rather than paid for.
    request.options.include_zero_field_reference = false;
    let config = request.options.clone();
    options.magnetic_field = Some(request);
    options.include_derivative_buffers = true;
    let (result, state) = calculator
        .calculate_with_generated_state(&molecule, options)
        .map_err(to_py_err)?;
    let run = state.magnetic_field.as_ref().ok_or_else(|| {
        PyValueError::new_err(
            "the finite-B SCF did not attach to the state; this is a wiring defect, not an \
             input problem",
        )
    })?;
    // The per-leg breakdown comes from the assembly itself, at the SAME
    // converged density the routed result was built from, so the legs and the
    // gradient above them cannot describe different evaluations.
    let detail = match run.spin.as_ref() {
        Some(spin) => crate::magnetic::magnetic_field_unrestricted_gradient(
            &calculator,
            &state,
            field,
            &config,
            &spin.alpha_density,
            &spin.beta_density,
            &spin.alpha_energy_weighted_density,
            &spin.beta_energy_weighted_density,
        ),
        None => crate::magnetic::magnetic_field_gradient(
            &calculator,
            &state,
            field,
            &config,
            &run.density,
            run.energy_weighted_density.as_ref().ok_or_else(|| {
                PyValueError::new_err(
                    "the restricted finite-B SCF reported no energy-weighted density",
                )
            })?,
        ),
    }
    .map_err(to_py_err)?;

    const TESLA_PER_AU: f64 = crate::magnetic::TESLA_PER_ATOMIC_UNIT;
    let out = PyDict::new(py);
    out.set_item("field", run.field.to_vec())?;
    out.set_item(
        "field_tesla",
        run.field
            .iter()
            .map(|b| b * TESLA_PER_AU)
            .collect::<Vec<_>>(),
    )?;
    out.set_item("model", format!("{:?}", run.model))?;
    out.set_item("phase_model", format!("{:?}", run.phase_model))?;
    out.set_item("open_shell", run.spin.is_some())?;
    out.set_item("energy", result.energy.total())?;
    let breakdown = PyDict::new(py);
    for (label, value) in result.energy.components() {
        breakdown.set_item(label, value)?;
    }
    out.set_item("energy_breakdown", breakdown)?;

    let vectors = |rows: &[[f64; 3]]| -> PyResult<Bound<'py, PyArray2<f64>>> {
        let rows: Vec<Vec<f64>> = rows.iter().map(|row| row.to_vec()).collect();
        PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))
    };
    out.set_item("gradient", vectors(&result.gradient)?)?;
    let forces: Vec<[f64; 3]> = result
        .gradient
        .iter()
        .map(|row| [-row[0], -row[1], -row[2]])
        .collect();
    out.set_item("forces", vectors(&forces)?)?;
    out.set_item(
        "zero_field_reference",
        vectors(&detail.zero_field_reference)?,
    )?;
    out.set_item("exchange_correction", vectors(&detail.exchange_correction)?)?;
    out.set_item("acp_correction", vectors(&detail.acp_correction)?)?;
    out.set_item("phase_leg", vectors(&detail.phase_leg)?)?;
    out.set_item("acp_phase_leg", vectors(&detail.acp_phase_leg)?)?;
    out.set_item("tmag_leg", vectors(&detail.tmag_leg)?)?;
    out.set_item(
        "tmag_midpoint_channel",
        vectors(&detail.tmag_midpoint_channel)?,
    )?;
    out.set_item("zeeman_integral_leg", vectors(&detail.zeeman_integral_leg)?)?;
    out.set_item("zeeman_phase_leg", vectors(&detail.zeeman_phase_leg)?)?;
    out.set_item("zeeman_pulay_leg", vectors(&detail.zeeman_pulay_leg)?)?;

    out.set_item("tmag_energy", detail.tmag_energy)?;
    out.set_item("spin_zeeman_energy", detail.zeeman_energy)?;
    match detail.spin_energy {
        Some(value) => out.set_item("spin_energy", value)?,
        None => out.set_item("spin_energy", py.None())?,
    }
    match detail.exchange_energy {
        Some(value) => out.set_item("exchange_energy", value)?,
        None => out.set_item("exchange_energy", py.None())?,
    }
    match detail.acp_energy {
        Some(value) => out.set_item("acp_energy", value)?,
        None => out.set_item("acp_energy", py.None())?,
    }
    out.set_item("cycles", run.cycles)?;
    out.set_item("residual", run.residual)?;
    out.set_item("energy_delta", run.energy_delta)?;
    out.set_item("hermiticity_defect", run.hermiticity_defect)?;
    // ANALYTIC, and reachable only when converged: `calculate_with_generated
    // _state` REFUSES an unconverged finite-B SCF outright (its gradient would
    // be the derivative of an unconverged energy), so this call has already
    // returned an error in that case. `converged = false` with
    // `Provenance::Analytic` is therefore unrepresentable here by control flow,
    // which is stronger than the type-level rule of design §2.2 — and the flag is
    // still reported rather than assumed.
    out.set_item(
        "provenance",
        format!("{:?}", crate::response::perturbation::Provenance::Analytic),
    )?;
    set_solve_report(
        py,
        Some(&out),
        Some(run.converged),
        Some(run.residual),
        &run.warnings,
    )?;
    Ok(out)
}
/// Conceptual-DFT descriptors: chemical potential, hardness, softness,
/// electrophilicity and the condensed Fukui functions (property items 51-70).
///
/// `route` picks WHICH derivative, and the three are DIFFERENT OBJECTS rather
/// than three spellings of one — the returned `route` says which was taken and
/// `route_approximates_finite_difference` says whether it is an approximation
/// to another:
///
///   'grand-canonical'   -- ANALYTIC, needs etemp > 0. mu is the SCF's own
///                          Fermi level and d/dN = (1/D_F) d/dmu, so the Fukui
///                          function is a weighted band sum. eta = 1/D_F
///                          DIVERGES as the temperature falls on a gapped
///                          molecule; that is physics, not a defect, and the
///                          route is refused outright below the Fermi-DOS
///                          floor rather than dividing by a finite f64 that
///                          happens to be 1e-178.
///   'finite-difference' -- two extra SCFs at N-1 and N+1. A FINITE
///                          DIFFERENCE, and its provenance says so.
///   'frozen-orbital'    -- Koopmans, from the HOMO/LUMO energies. An
///                          APPROXIMATION to 'finite-difference', not the same
///                          number: on water the two disagree by 47 % on the
///                          electron affinity and mu comes out with the
///                          OPPOSITE SIGN, because the anion is unbound.
///
/// `cation_multiplicity` / `anion_multiplicity` are used by the
/// finite-difference route only (doublet ions by default, correct for a
/// closed-shell neutral and refused by name otherwise).
///
/// Returns a dict: `route`, `route_approximates_finite_difference`,
/// `chemical_potential`, `electronegativity`, `hardness`, `softness`,
/// `electrophilicity`, `ionisation_potential`, `electron_affinity` (the last
/// four may be None), `f_plus`, `f_minus`, `f_zero`, `dual`, `total` (the
/// grand-canonical route's single-valued dr/dN, None elsewhere),
/// `local_softness_plus/minus/zero`, `sum_rules` (the MEASURED Sum_A f_A,
/// which is reported and never imposed), `identities`, `electron_count`,
/// `provenance`, `converged`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, route = "finite-difference",
    cation_multiplicity = 2, anion_multiplicity = 2, charge = 0, uhf = 0, params = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None,
    solvent_params = None, cpcmx = None, cpcmx_mode = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn conceptual_dft<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    route: &str,
    cation_multiplicity: u8,
    anion_multiplicity: u8,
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
    use crate::conceptual::finite_difference::ChargeStepOptions;
    use crate::conceptual::{ConceptualRouteRequest, conceptual_dft_report};
    let request = match route {
        "grand-canonical" | "grand_canonical" => ConceptualRouteRequest::GrandCanonical,
        "finite-difference" | "finite_difference" => {
            ConceptualRouteRequest::FiniteDifference(ChargeStepOptions {
                cation_multiplicity,
                anion_multiplicity,
            })
        }
        "frozen-orbital" | "frozen_orbital" | "koopmans" => ConceptualRouteRequest::FrozenOrbital,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown conceptual-DFT route '{other}': expected 'grand-canonical', \
                 'finite-difference' or 'frozen-orbital'"
            )));
        }
    };
    let (calculator, molecule, scf_options) = property_setup(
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
        Some("conceptual_dft (orbital and response descriptors)"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let report =
        conceptual_dft_report(&calculator, &molecule, &scf_options, request).map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("route", report.route.label())?;
    out.set_item(
        "route_approximates_finite_difference",
        report.route.approximates_finite_difference(),
    )?;
    let global = &report.global;
    out.set_item("chemical_potential", global.chemical_potential)?;
    out.set_item("electronegativity", global.electronegativity)?;
    out.set_item("hardness", global.hardness)?;
    // `None` where the route forms no such number at all — the
    // grand-canonical route never makes an integer-electron energy
    // difference, so IP and EA are ABSENT there rather than zero.
    for (key, value) in [
        ("softness", global.softness),
        ("electrophilicity", global.electrophilicity),
        ("ionisation_potential", global.ionisation_potential),
        ("electron_affinity", global.electron_affinity),
    ] {
        match value {
            Some(number) => out.set_item(key, number)?,
            None => out.set_item(key, py.None())?,
        }
    }

    let condensed = &report.condensed;
    out.set_item("f_plus", condensed.f_plus.clone())?;
    out.set_item("f_minus", condensed.f_minus.clone())?;
    out.set_item("f_zero", condensed.f_zero.clone())?;
    out.set_item("dual", condensed.dual.clone())?;
    match &condensed.total {
        Some(values) => out.set_item("total", values.clone())?,
        None => out.set_item("total", py.None())?,
    }
    match &condensed.local_softness {
        Some(softness) => {
            out.set_item("local_softness_plus", softness.plus.clone())?;
            out.set_item("local_softness_minus", softness.minus.clone())?;
            out.set_item("local_softness_zero", softness.zero.clone())?;
        }
        None => {
            out.set_item("local_softness_plus", py.None())?;
            out.set_item("local_softness_minus", py.None())?;
            out.set_item("local_softness_zero", py.None())?;
        }
    }

    // The sum rules are MEASURED, never imposed: `Sum_A f_A = 1` is what says
    // the condensation is complete, so hiding it would remove the only check
    // a caller has.
    let sums = PyDict::new(py);
    sums.set_item("plus", condensed.sum_rules.plus)?;
    sums.set_item("minus", condensed.sum_rules.minus)?;
    sums.set_item("zero", condensed.sum_rules.zero)?;
    sums.set_item("dual", condensed.sum_rules.dual)?;
    match condensed.sum_rules.total {
        Some(value) => sums.set_item("total", value)?,
        None => sums.set_item("total", py.None())?,
    }
    sums.set_item("worst_deviation", condensed.sum_rules.worst_deviation())?;
    out.set_item("sum_rules", sums)?;

    let identities = PyDict::new(py);
    identities.set_item("softness_reciprocal", report.identities.softness_reciprocal)?;
    identities.set_item("electrophilicity", report.identities.electrophilicity)?;
    identities.set_item("f_zero_average", report.identities.f_zero_average)?;
    identities.set_item("dual_difference", report.identities.dual_difference)?;
    identities.set_item("fukui_sum_worst", report.identities.fukui_sum_worst)?;
    identities.set_item("electronegativity", report.identities.electronegativity)?;
    identities.set_item("worst_exact", report.identities.worst_exact())?;
    out.set_item("identities", identities)?;

    out.set_item("electron_count", report.electron_count)?;
    out.set_item("provenance", format!("{:?}", report.provenance))?;
    set_solve_report(
        py,
        Some(&out),
        Some(report.converged),
        None,
        &report.warnings,
    )?;
    Ok(out)
}
/// Finite-temperature conceptual-DFT descriptors's SPIN channel (property items 57's spin half, 65, 66, 67). Molecular.
///
/// CONVENTION, because there are two: `M = N_alpha - N_beta`, NOT `M/2` and
/// not `S_z`. A source that uses `S_z` reports a spin chemical potential twice
/// this one and second derivatives four times this one, and no sum rule
/// anywhere would notice.
///
/// `route` picks WHICH derivative, and the three are different objects:
///   'grand-canonical'   -- analytic, needs etemp > 0. The 2x2 constrained
///                          occupation response with the coupled UHF kernel.
///                          Its hardnesses DIVERGE as the temperature falls on
///                          a gapped channel, and the route is refused below
///                          the Fermi-DOS floor rather than dividing two
///                          vanishing numbers.
///   'finite-difference' -- up to seven SCFs on the integer (N, M) lattice. A
///                          FINITE DIFFERENCE, and the provenance says so.
///                          `hardness` is None there: N and M share parity, so
///                          the lattice has no dN step at fixed M.
///   'frozen-orbital'    -- Koopmans, per spin channel, at kT -> 0. There the
///                          free energy has a KINK and not a curvature, so
///                          every second-order number is a unit-step
///                          difference with the step stated.
///
/// `kernel_coupling` is a FALSIFIER SWITCH on the grand-canonical route:
/// 'self-consistent' (default) is production; 'independent-particle' drops the
/// coupled kernel and returns KNOWN-WRONG descriptors in which the spin
/// hardness collapses onto the charge hardness exactly. It exists so a caller
/// can reproduce the gate that shows the kernel is doing something.
///
/// A CLOSED-SHELL reference makes every spin descriptor identically zero;
/// `open_shell` says so and a warning repeats it. `uhf` therefore defaults to
/// `0` like every other entry point here and like the ASE calculator — NOT to
/// a doublet, because a default that silently changed the STATE would be a
/// worse failure than a report of honest zeros, and on an even-electron system
/// `uhf = 1` is not a representable state at all.
///
/// Returns a dict: `route`, `route_approximates_finite_difference`,
/// `chemical_potential_alpha/_beta`, `chemical_potential` (mu_N),
/// `spin_chemical_potential` (65), `hardness` (eta_NN, may be None),
/// `spin_hardness` (66), `charge_spin_coupling` (67) and
/// `charge_spin_coupling_transpose` (the SECOND build of 67, from a separate
/// solve — the Maxwell relation), `spin_softness`,
/// `independent_particle_hardness`/`_spin_hardness`, the four condensed
/// vectors `charge_fukui`, `spin_fukui` (57), `charge_response_to_spin`,
/// `magnetization_fukui`, `local_spin_softness`, `sum_rules` (MEASURED, never
/// imposed), `identities`, `occupation` (the grand-canonical diagnostics or
/// None), `electron_count`, `magnetization`, `open_shell`, `provenance`,
/// `converged`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, route = "grand-canonical",
    kernel_coupling = "self-consistent", charge = 0, uhf = 0, params = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None,
    solvent_params = None, cpcmx = None, cpcmx_mode = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn spin_conceptual_dft<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    route: &str,
    kernel_coupling: &str,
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
    use crate::conceptual::spin::{
        SpinConceptualRoute, SpinConceptualRouteRequest, SpinKernelCoupling, spin_conceptual_report,
    };
    let coupling = match kernel_coupling {
        "self-consistent" | "self_consistent" | "coupled" => SpinKernelCoupling::SelfConsistent,
        "independent-particle" | "independent_particle" | "uncoupled" => {
            SpinKernelCoupling::IndependentParticle
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown spin kernel coupling '{other}': expected 'self-consistent' or \
                 'independent-particle'"
            )));
        }
    };
    let request = match route {
        "grand-canonical" | "grand_canonical" => {
            SpinConceptualRouteRequest::GrandCanonical(coupling)
        }
        "finite-difference" | "finite_difference" => SpinConceptualRouteRequest::FiniteDifference,
        "frozen-orbital" | "frozen_orbital" | "koopmans" => {
            SpinConceptualRouteRequest::FrozenOrbital
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown spin conceptual-DFT route '{other}': expected 'grand-canonical', \
                 'finite-difference' or 'frozen-orbital'"
            )));
        }
    };
    let (calculator, molecule, scf_options) = property_setup(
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
        Some("spin_conceptual_dft (orbital and response descriptors)"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let report =
        spin_conceptual_report(&calculator, &molecule, &scf_options, request).map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("route", report.route.label())?;
    out.set_item(
        "route_approximates_finite_difference",
        report.route.approximates_finite_difference(),
    )?;
    let global = &report.global;
    out.set_item("chemical_potential_alpha", global.chemical_potential_alpha)?;
    out.set_item("chemical_potential_beta", global.chemical_potential_beta)?;
    out.set_item("chemical_potential", global.chemical_potential)?;
    out.set_item("spin_chemical_potential", global.spin_chemical_potential)?;
    // `None` where the ROUTE forms no such number at all: the integer lattice
    // has no dN step at fixed M, so its eta_NN is ABSENT and not zero.
    for (key, value) in [
        ("hardness", global.hardness),
        ("spin_hardness", global.spin_hardness),
        ("charge_spin_coupling", global.charge_spin_coupling),
        (
            "charge_spin_coupling_transpose",
            global.charge_spin_coupling_transpose,
        ),
        ("spin_softness", global.spin_softness),
        (
            "independent_particle_hardness",
            global.independent_particle_hardness,
        ),
        (
            "independent_particle_spin_hardness",
            global.independent_particle_spin_hardness,
        ),
    ] {
        match value {
            Some(number) => out.set_item(key, number)?,
            None => out.set_item(key, py.None())?,
        }
    }

    let condensed = &report.condensed;
    out.set_item("charge_fukui", condensed.charge_fukui.clone())?;
    out.set_item("spin_fukui", condensed.spin_fukui.clone())?;
    out.set_item(
        "charge_response_to_spin",
        condensed.charge_response_to_spin.clone(),
    )?;
    out.set_item("magnetization_fukui", condensed.magnetization_fukui.clone())?;
    match &condensed.local_spin_softness {
        Some(values) => out.set_item("local_spin_softness", values.clone())?,
        None => out.set_item("local_spin_softness", py.None())?,
    }

    // MEASURED, never imposed: the four sums are 1, 0, 0, 1 exactly in the
    // SCF's own metric, and hiding them would remove the only check a caller
    // has that the condensation is complete.
    let sums = PyDict::new(py);
    sums.set_item("charge_from_charge", condensed.sum_rules.charge_from_charge)?;
    sums.set_item("spin_from_charge", condensed.sum_rules.spin_from_charge)?;
    sums.set_item("charge_from_spin", condensed.sum_rules.charge_from_spin)?;
    sums.set_item("spin_from_spin", condensed.sum_rules.spin_from_spin)?;
    sums.set_item("worst_deviation", condensed.sum_rules.worst_deviation())?;
    out.set_item("sum_rules", sums)?;

    let identities = PyDict::new(py);
    identities.set_item("maxwell_residual", report.identities.maxwell_residual)?;
    identities.set_item("kernel_asymmetry", report.identities.kernel_asymmetry)?;
    identities.set_item("hessian_asymmetry", report.identities.hessian_asymmetry)?;
    identities.set_item("constraint_residual", report.identities.constraint_residual)?;
    identities.set_item(
        "spin_softness_reciprocal",
        report.identities.spin_softness_reciprocal,
    )?;
    identities.set_item("fukui_sum_worst", report.identities.fukui_sum_worst)?;
    identities.set_item("worst_exact", report.identities.worst_exact())?;
    identities.set_item(
        "independent_particle_degeneracy",
        condensed.independent_particle_degeneracy(),
    )?;
    identities.set_item("mixed_degeneracy", condensed.mixed_degeneracy())?;
    out.set_item("identities", identities)?;

    match report.route {
        SpinConceptualRoute::GrandCanonical(diagnostics) => {
            let occupation = PyDict::new(py);
            occupation.set_item("electronic_kt", diagnostics.electronic_kt)?;
            occupation.set_item("dos_alpha", diagnostics.dos_alpha)?;
            occupation.set_item("dos_beta", diagnostics.dos_beta)?;
            occupation.set_item("kernel_columns", diagnostics.kernel_columns)?;
            occupation.set_item("kernel_dropped_weight", diagnostics.kernel_dropped_weight)?;
            occupation.set_item("kernel_max_abs", diagnostics.kernel_max_abs)?;
            occupation.set_item("kernel_asymmetry", diagnostics.kernel_asymmetry)?;
            occupation.set_item("min_pivot", diagnostics.min_pivot)?;
            occupation.set_item(
                "reference_filling_defect",
                diagnostics.reference_filling_defect,
            )?;
            occupation.set_item("partial_bands_alpha", diagnostics.partial_bands_alpha)?;
            occupation.set_item("partial_bands_beta", diagnostics.partial_bands_beta)?;
            occupation.set_item(
                "kernel_coupling",
                match diagnostics.coupling {
                    SpinKernelCoupling::SelfConsistent => "self-consistent",
                    SpinKernelCoupling::IndependentParticle => "independent-particle",
                },
            )?;
            occupation.set_item(
                "susceptance",
                vec![
                    diagnostics.susceptance[0].to_vec(),
                    diagnostics.susceptance[1].to_vec(),
                ],
            )?;
            occupation.set_item(
                "hessian",
                vec![
                    diagnostics.hessian[0].to_vec(),
                    diagnostics.hessian[1].to_vec(),
                ],
            )?;
            out.set_item("occupation", occupation)?;
        }
        _ => out.set_item("occupation", py.None())?,
    }

    out.set_item("electron_count", report.electron_count)?;
    out.set_item("magnetization", report.magnetization)?;
    out.set_item("open_shell", report.open_shell)?;
    out.set_item("provenance", format!("{:?}", report.provenance))?;
    set_solve_report(
        py,
        Some(&out),
        Some(report.converged),
        None,
        &report.warnings,
    )?;
    Ok(out)
}
/// Mode Grueneisen parameters on the commensurate q grid, plus the optional
/// QHA linear thermal expansion. Periodic only.
///
/// Three analytic supercell Hessians at uniform dilation -e/0/+e with
/// eigenvector-overlap mode tracking. Modes the tracker cannot follow are
/// reported with a `skip_reason` and a `null` gamma instead of a made-up
/// number.
///
/// Returns a dict: `q_points` (list of {q, modes: [{frequency_cm, gruneisen,
/// skip_reason, overlap_minus, overlap_plus, cluster_size}]}), `volume`,
/// `volume_strain_step`, `thermal_expansion` ({temperatures, alpha,
/// bulk_modulus_gpa} or None), `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, replication = [1, 1, 1],
    bulk_modulus_gpa = None, charge = 0, uhf = 0, params = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn gruneisen<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    replication: [usize; 3],
    bulk_modulus_gpa: Option<f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    if let Some(value) = bulk_modulus_gpa
        && !(value > 0.0)
    {
        return Err(PyValueError::new_err(
            "bulk_modulus_gpa must be a positive bulk modulus in GPa",
        ));
    }
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("gruneisen", nn_model.as_deref(), &molecule, options)?;
    let report = crate::phonon::gruneisen::gruneisen_report(
        &calculator,
        &molecule,
        &options,
        replication,
        bulk_modulus_gpa,
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    let q_points = pyo3::types::PyList::empty(py);
    for q_point in &report.result.q_points {
        let entry = PyDict::new(py);
        entry.set_item("q", q_point.q.to_vec())?;
        let modes = pyo3::types::PyList::empty(py);
        for mode in &q_point.modes {
            let mode_entry = PyDict::new(py);
            mode_entry.set_item("frequency_cm", mode.frequency_cm)?;
            match mode.gruneisen {
                Some(value) => mode_entry.set_item("gruneisen", value)?,
                None => mode_entry.set_item("gruneisen", py.None())?,
            }
            match mode.skip_reason {
                Some(reason) => mode_entry.set_item("skip_reason", reason.to_string())?,
                None => mode_entry.set_item("skip_reason", py.None())?,
            }
            mode_entry.set_item("overlap_minus", mode.overlap_minus)?;
            mode_entry.set_item("overlap_plus", mode.overlap_plus)?;
            mode_entry.set_item("cluster_size", mode.cluster_size)?;
            modes.append(mode_entry)?;
        }
        entry.set_item("modes", modes)?;
        q_points.append(entry)?;
    }
    out.set_item("q_points", q_points)?;
    out.set_item("volume", report.result.volume)?;
    out.set_item("volume_strain_step", report.result.volume_strain_step)?;
    match &report.thermal_expansion {
        Some(table) => {
            let entry = PyDict::new(py);
            entry.set_item(
                "temperatures",
                PyArray1::from_vec(py, table.temperatures.clone()),
            )?;
            entry.set_item("alpha", PyArray1::from_vec(py, table.alpha.clone()))?;
            entry.set_item("bulk_modulus_gpa", table.bulk_modulus_gpa)?;
            out.set_item("thermal_expansion", entry)?;
        }
        None => out.set_item("thermal_expansion", py.None())?,
    }
    set_report_log(&out, &report.messages, &report.warnings)?;
    Ok(out)
}

/// Harmonic phonon thermodynamics and the phonon DOS. Periodic (phonon thermodynamics).
///
/// One analytic supercell Hessian on the `n1 x n2 x n3` BvK torus, then the
/// closed-form Brillouin-zone sums per PRIMITIVE CELL:
/// `F = sum [hbar*w/2 + kT ln(1 - exp(-hbar*w/kT))]`, `U`, `S = (U - F)/T`,
/// `C_v`.
///
/// The Gamma acoustic branches are identified by PROJECTION onto the rigid
/// translations, never by a frequency cut: the acoustic sum rule leaves them
/// small but NOT zero (measured -43.9 cm^-1 on H2 [2,1,1]), so any cut wide
/// enough to catch them also swallows a genuine soft mode.
///
/// An IMAGINARY mode is REFUSED unless `imaginary="exclude"`, in which case
/// every excluded frequency is named in `warnings`. An unstable structure has
/// no harmonic free energy, and a table produced by dropping soft modes
/// silently is fiction.
///
/// Returns a dict: `temperatures` (K), `zero_point_energy` (Eh),
/// `free_energy`, `internal_energy` (Eh), `entropy`, `heat_capacity` (Eh/K),
/// `modes_total`, `modes_used`, `acoustic_excluded`, `imaginary_excluded`,
/// `q_points`, `frequencies_cm`, `dos` (or None: `frequencies_cm`, `density`,
/// `integral`, `branches`, `smearing_cm`), `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, replication = [1, 1, 1],
    temperatures = None, imaginary = None, dos = true, dos_bins = None,
    dos_smearing_cm = None, charge = 0, uhf = 0, params = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn phonon_thermodynamics<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    replication: [usize; 3],
    temperatures: Option<Vec<f64>>,
    imaginary: Option<String>,
    dos: bool,
    dos_bins: Option<usize>,
    dos_smearing_cm: Option<f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::phonon::thermo::{DosOptions, ImaginaryModePolicy, ThermoOptions};
    check_replication(replication)?;
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("phonon_thermodynamics", nn_model.as_deref(), &molecule, options)?;
    let policy = match imaginary.as_deref() {
        None | Some("refuse") => ImaginaryModePolicy::Refuse,
        Some("exclude") => ImaginaryModePolicy::Exclude,
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "imaginary must be 'refuse' (default) or 'exclude', got {other:?}"
            )));
        }
    };
    let mut thermo_options = ThermoOptions {
        imaginary: policy,
        ..ThermoOptions::default()
    };
    if let Some(values) = temperatures {
        if values.is_empty() {
            return Err(PyValueError::new_err(
                "temperatures must contain at least one value",
            ));
        }
        thermo_options.temperatures = values;
    }
    let dos_options = if dos {
        let mut chosen = DosOptions::default();
        if let Some(bins) = dos_bins {
            chosen.bins = bins;
        }
        if let Some(smearing) = dos_smearing_cm {
            chosen.smearing_cm = smearing;
        }
        Some(chosen)
    } else {
        None
    };
    let report = crate::phonon::thermo::phonon_thermodynamics_report(
        &calculator,
        &molecule,
        &options,
        replication,
        &thermo_options,
        dos_options,
    )
    .map_err(to_py_err)?;

    let out = PyDict::new(py);
    let thermo = &report.thermodynamics;
    out.set_item("replication", replication.to_vec())?;
    out.set_item("temperatures", thermo.temperatures.clone())?;
    out.set_item("zero_point_energy", thermo.zero_point_energy)?;
    out.set_item("free_energy", thermo.free_energy.clone())?;
    out.set_item("internal_energy", thermo.internal_energy.clone())?;
    out.set_item("entropy", thermo.entropy.clone())?;
    out.set_item("heat_capacity", thermo.heat_capacity.clone())?;
    out.set_item("modes_total", thermo.modes_total)?;
    out.set_item("modes_used", thermo.modes_used)?;
    out.set_item("weighted_modes_used", thermo.weighted_modes_used)?;
    out.set_item("acoustic_excluded", thermo.acoustic_excluded)?;
    out.set_item("imaginary_excluded", thermo.imaginary_excluded.clone())?;
    let q: Vec<Vec<f64>> = report.q_points.iter().map(|q| q.to_vec()).collect();
    out.set_item("q_points", q)?;
    out.set_item("frequencies_cm", report.frequencies_cm.clone())?;
    match &report.dos {
        Some(dos) => {
            let entry = PyDict::new(py);
            entry.set_item("frequencies_cm", dos.frequencies_cm.clone())?;
            entry.set_item("density", dos.density.clone())?;
            entry.set_item("integral", dos.integral)?;
            entry.set_item("branches", dos.branches)?;
            entry.set_item("smearing_cm", dos.smearing_cm)?;
            out.set_item("dos", entry)?;
        }
        None => out.set_item("dos", py.None())?,
    }
    set_report_log(&out, &report.messages, &report.warnings)?;
    set_solve_report(
        py,
        Some(&out),
        Some(report.converged),
        None,
        &report.warnings,
    )?;
    Ok(out)
}

/// Derived elastic moduli, anisotropy and sound velocities. Periodic
/// (derived elastic quantities).
///
/// Closed-form algebra on a Voigt tensor this function computes itself, on the
/// SAME route `elastic_constants`/`christoffel_velocities` take: the ANALYTIC
/// `2n+1` second derivative `C_IJ = (1/V) d^2E/deps_I deps_J` by default, the
/// finite-difference stress cross gate `B_IJ = dsigma_I/deps_J` under
/// `finite_difference=True` or when the analytic route is blocked. The route
/// is returned as `route` and repeated in `messages`, because `B` and `C`
/// differ by the base stress and are DIFFERENT OBJECTS at a cell that is not
/// relaxed (measured on the Gamma-only 2-atom NaCl cell at a = 5.6 A, base
/// stress -25.5 GPa: analytic `C44 = +1.198` GPa, finite-difference
/// `B44 = -11.542` GPa — one of them reporting a shear instability the energy
/// Hessian does not have).
///
/// **The Born stability criteria gate everything else.** When the symmetrized
/// Voigt matrix is not positive definite the cell lowers its energy under some
/// strain, so `moduli` and `acoustic` come back as `None` rather than as
/// numbers without a referent, and `warnings` says so. Check `stable` before
/// reading anything else.
///
/// Returns a dict: `stable`, `stability_eigenvalues` (6, Eh/bohr^3),
/// `symmetry_deviation`, `moduli` (or None: `bulk_voigt/reuss/hill`,
/// `shear_voigt/reuss/hill`, `young`, `poisson`, plus `*_gpa` for the Hill
/// values), `zener_anisotropy` (or None: cubic only), `universal_anisotropy`,
/// `pugh_ratio`, `acoustic` (or None: `longitudinal`, `transverse`, `average`
/// in m/s, `debye_temperature` in K, `density_amu_per_bohr3`,
/// `number_density`), `voigt` (6, 6), `route`, `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, charge = 0, uhf = 0, params = None,
    relax_ions = false, strain_step = None, finite_difference = false,
    scf_max_cycles = None,
    scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None,
    mixer = None, etemp = None, kpoints = None,
    response_max_iterations = None, response_tolerance = None, response_accept_residual = None, response_divergence_factor = None, response_min_denominator = None, response_preconditioner_floor = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn elastic_moduli<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    relax_ions: bool,
    strain_step: Option<f64>,
    finite_difference: bool,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    kpoints: Option<[usize; 3]>,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    response_accept_residual: Option<f64>,
    response_divergence_factor: Option<f64>,
    response_min_denominator: Option<f64>,
    response_preconditioner_floor: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = periodic_setup(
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
    // `kpoints` (0.4.1): the N1×N2×N3 supercell at Γ (`kpoint_supercell`).
    let (molecule, cells) = kpoint_supercell(molecule, kpoints)?;
    let options = with_nn_model("elastic_moduli", nn_model.as_deref(), &molecule, options)?;
    let mut elastic_options = crate::elastic::ElasticOptions {
        solver: response_solver_config(ResponseSolverOverrides {
            max_iterations: response_max_iterations,
            tolerance: response_tolerance,
            accept_residual: response_accept_residual,
            divergence_factor: response_divergence_factor,
            min_denominator: response_min_denominator,
            preconditioner_floor: response_preconditioner_floor,
        })?,
        relax_ions,
        finite_difference,
        ..crate::elastic::ElasticOptions::default()
    };
    if let Some(step) = strain_step {
        elastic_options.strain_step = step;
    }
    let report = crate::elastic::moduli::elastic_moduli_report(
        &calculator,
        &molecule,
        &options,
        &elastic_options,
    )
    .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("converged", report.converged)?;
    out.set_item("provenance", format!("{:?}", report.provenance))?;
    out.set_item("stable", report.derived.stable)?;
    out.set_item(
        "stability_eigenvalues",
        report.derived.stability_eigenvalues.to_vec(),
    )?;
    out.set_item("symmetry_deviation", report.derived.symmetry_deviation)?;
    out.set_item("route", report.route.clone())?;
    let voigt: Vec<Vec<f64>> = report.constants.voigt.iter().map(|r| r.to_vec()).collect();
    out.set_item("voigt", voigt)?;
    match report.derived.moduli {
        Some(moduli) => {
            let entry = PyDict::new(py);
            let gpa = crate::elastic::EH_PER_BOHR3_TO_GPA;
            entry.set_item("bulk_voigt", moduli.bulk_voigt)?;
            entry.set_item("bulk_reuss", moduli.bulk_reuss)?;
            entry.set_item("bulk_hill", moduli.bulk_hill)?;
            entry.set_item("shear_voigt", moduli.shear_voigt)?;
            entry.set_item("shear_reuss", moduli.shear_reuss)?;
            entry.set_item("shear_hill", moduli.shear_hill)?;
            entry.set_item("young", moduli.young)?;
            entry.set_item("poisson", moduli.poisson)?;
            entry.set_item("bulk_hill_gpa", moduli.bulk_hill * gpa)?;
            entry.set_item("shear_hill_gpa", moduli.shear_hill * gpa)?;
            entry.set_item("young_gpa", moduli.young * gpa)?;
            out.set_item("moduli", entry)?;
        }
        None => out.set_item("moduli", py.None())?,
    }
    match report.derived.zener_anisotropy {
        Some(value) => out.set_item("zener_anisotropy", value)?,
        None => out.set_item("zener_anisotropy", py.None())?,
    }
    match report.derived.universal_anisotropy {
        Some(value) => out.set_item("universal_anisotropy", value)?,
        None => out.set_item("universal_anisotropy", py.None())?,
    }
    match report.derived.pugh_ratio {
        Some(value) => out.set_item("pugh_ratio", value)?,
        None => out.set_item("pugh_ratio", py.None())?,
    }
    match report.acoustic {
        Some(acoustic) => {
            let entry = PyDict::new(py);
            entry.set_item("longitudinal", acoustic.longitudinal)?;
            entry.set_item("transverse", acoustic.transverse)?;
            entry.set_item("average", acoustic.average)?;
            entry.set_item("debye_temperature", acoustic.debye_temperature)?;
            entry.set_item("density_amu_per_bohr3", acoustic.density_amu_per_bohr3)?;
            entry.set_item("number_density", acoustic.number_density)?;
            out.set_item("acoustic", entry)?;
        }
        None => out.set_item("acoustic", py.None())?,
    }
    set_report_log(&out, &report.messages, &report.warnings)?;
    out.set_item("kpoints", kpoints.map(|grid| grid.to_vec()))?;
    out.set_item("cells", cells)?;
    Ok(out)
}

/// Crystal lattice IR: mode oscillator strengths, the complex dielectric
/// function `eps(omega)` and the normal-incidence reflectivity. Periodic
/// (design §18.2 (crystal lattice IR)).
///
/// **`damping_cm` is an INPUT and is never modelled** -- it stands for
/// anharmonic decay, isotope and defect scattering and instrumental width,
/// none of which a harmonic spectrum knows about. It is required, it is echoed
/// in `source`, and a non-positive value is refused (at `gamma = 0` the
/// dielectric function has a real pole).
///
/// **`epsilon_infinity` is an input too** (compute one with
/// `dielectric_tensor`), and **the spectrum must be the TRANSVERSE one**. The
/// module cannot check that, so `declaration` states it and the statement is
/// echoed; `declaration="lo-split"` is a typed refusal, because the
/// macroscopic field would be counted twice.
///
/// Two gates run on every call and REFUSE rather than report: the
/// Lyddane-Sachs-Teller identity (with the LO spectrum from the Ewald-split
/// dipole-dipole kernel, an independent assembly) and the acoustic branches
/// carrying zero oscillator strength, ASSERTED on their computed value.
///
/// Returns a dict: `source`, `modes` (per mode: `mode`, `frequency_cm`,
/// `effective_charge`, `intensity`, `static_contribution`),
/// `frequencies_cm`, `epsilon_real`, `epsilon_imaginary`, `reflectivity`
/// (each 3 x npoints), `worst_cancellation`, `off_diagonal_fraction`,
/// `epsilon_static`, `epsilon_infinity`, `lst_left`, `lst_right`,
/// `lst_residual`, `acoustic_strength_fraction`, `converged`, `spectrum_text`,
/// `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, epsilon_infinity, damping_cm,
    replication = [1, 1, 1], charge = 0, uhf = 0, params = None, born_source = None,
    declaration = None, points = None, stop_cm = None, scf_max_cycles = None,
    scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None,
    mixer = None, etemp = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn crystal_ir<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    epsilon_infinity: f64,
    damping_cm: f64,
    replication: [usize; 3],
    charge: i32,
    uhf: u8,
    params: Option<String>,
    born_source: Option<String>,
    declaration: Option<String>,
    points: Option<usize>,
    stop_cm: Option<f64>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::phonon::crystal_ir as cir;
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("crystal_ir", nn_model.as_deref(), &molecule, options)?;
    let source = match born_source.as_deref() {
        None => crate::phonon::dielectric::BornSource::Model,
        Some(name) => crate::phonon::dielectric::BornSource::parse(name).map_err(to_py_err)?,
    };
    let declared = match declaration.as_deref() {
        None | Some("transverse") => cir::SpectrumDeclaration::Transverse,
        Some("lo-split") => cir::SpectrumDeclaration::LoSplit,
        Some(other) => {
            return Err(to_py_err(crate::GxtbError::InvalidInput(format!(
                "invalid declaration '{other}' (expected 'transverse' or 'lo-split')"
            ))));
        }
    };
    let report = cir::crystal_ir_report(
        &calculator,
        &molecule,
        &options,
        &cir::CrystalIrOptions {
            replication,
            epsilon_infinity,
            born_source: source,
            damping_cm,
            declaration: declared,
            points: points.unwrap_or(1000),
            stop_cm,
        },
    )
    .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("source", report.source.label())?;
    let modes = pyo3::types::PyList::empty(py);
    for mode in &report.modes {
        let entry = PyDict::new(py);
        entry.set_item("mode", mode.mode)?;
        entry.set_item("frequency_cm", mode.frequency_cm)?;
        entry.set_item("effective_charge", mode.effective_charge.to_vec())?;
        entry.set_item("intensity", mode.intensity)?;
        entry.set_item("static_contribution", mode.static_contribution.to_vec())?;
        modes.append(entry)?;
    }
    out.set_item("modes", modes)?;
    out.set_item("frequencies_cm", report.spectrum.frequencies_cm.clone())?;
    let axes = |curves: &[Vec<f64>; 3]| -> Vec<Vec<f64>> { curves.to_vec() };
    out.set_item("epsilon_real", axes(&report.spectrum.epsilon_real))?;
    out.set_item(
        "epsilon_imaginary",
        axes(&report.spectrum.epsilon_imaginary),
    )?;
    out.set_item("reflectivity", axes(&report.spectrum.reflectivity))?;
    out.set_item("worst_cancellation", report.spectrum.worst_cancellation)?;
    out.set_item("off_diagonal_axes", report.spectrum.off_diagonal_axes.to_vec())?;
    out.set_item("off_diagonal_frequency_cm", report.spectrum.off_diagonal_frequency_cm)?;
    out.set_item(
        "off_diagonal_fraction",
        report.spectrum.off_diagonal_fraction,
    )?;
    let nested = |m: &[[f64; 3]; 3]| -> Vec<Vec<f64>> { m.iter().map(|r| r.to_vec()).collect() };
    out.set_item("epsilon_static", nested(&report.statics.epsilon_static))?;
    out.set_item("epsilon_infinity", nested(&report.statics.epsilon_infinity))?;
    out.set_item("lst_left", report.lst_left.to_vec())?;
    out.set_item("lst_right", report.lst_right.to_vec())?;
    out.set_item("lst_residual", report.lst_residual)?;
    out.set_item(
        "acoustic_strength_fraction",
        report.acoustic_strength_fraction,
    )?;
    out.set_item("converged", report.converged)?;
    out.set_item("spectrum_text", cir::spectrum_text(&report))?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    Ok(out)
}

/// Electron-phonon coupling: the vertex `g_mn^v(k,q)`, `alpha^2 F(w)`,
/// `lambda`, `omega_log` and the Allen-Dynes `T_c`. Periodic, METALLIC
/// (design §18.4 (electron-phonon coupling)).
///
/// **`g-xTB` is semiempirical and minimal-valence and its parameters never saw
/// a deformation potential.** The `lambda` here is INTERNALLY CONSISTENT with
/// the bands and phonons this crate reports, not a predicted material
/// `lambda`, and the `T_c` built on it is a number about the model. The full
/// sentence is returned as `caveat` and printed in `messages`.
///
/// `fermi_smearing` (`sigma_F`, Hartree) and `phonon_smearing` (`sigma_ph`,
/// Hartree) are SEPARATE INPUTS on separate energy scales, and `mu_star` is an
/// INPUT of a FIT FORMULA. None of the three is defaulted.
///
/// A ground state without an electronic temperature has no Fermi surface and
/// is REFUSED; any `q` the DFPT route refuses leaves `coupling_lambda`,
/// `omega_log` and `tc_kelvin` as `None` with `blocked` saying why, because a
/// Brillouin-zone
/// average with a hole in it is a wrong average and not a smaller one.
///
/// Returns a dict: `replication`, `q_mesh`, `fermi_level`, `fermi_dos`,
/// `nearest_band_offset` (the nearest band to `E_F` in units of `sigma_F`; much
/// above 3 and `N(E_F)` is the Gaussian tail, not a density of states),
/// `q_points` (per `q`: `q`, `weight`, `frequencies_cm`, `excluded`,
/// `refusal`), `coupling_lambda` (that is `lambda`, spelled so a Python
/// `TypedDict` can name it), `omega_log`, `area`, `phonon_resolution`,
/// `frequencies`, `alpha2f`, `sweep`, `tc_kelvin`, `mu_star`, `blocked`,
/// `caveat`, `converged`, `residual`, `provenance`, `spectrum_text`,
/// `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, fermi_smearing, phonon_smearing, mu_star,
    replication = [1, 1, 1], q_mesh = None, smearing_ladder = None, points = None,
    acoustic_cutoff_cm = None, charge = 0, uhf = 0, params = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None))]
#[allow(clippy::too_many_arguments)]
fn electron_phonon<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    fermi_smearing: f64,
    phonon_smearing: f64,
    mu_star: f64,
    replication: [usize; 3],
    q_mesh: Option<[usize; 3]>,
    smearing_ladder: Option<Vec<f64>>,
    points: Option<usize>,
    acoustic_cutoff_cm: Option<f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::dfpt::elph;
    let (calculator, molecule, options) = periodic_setup(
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
    let ladder = smearing_ladder
        .unwrap_or_else(|| vec![2.0 * fermi_smearing, fermi_smearing, 0.5 * fermi_smearing]);
    let report = elph::electron_phonon_report_for(
        &calculator,
        &molecule,
        &options,
        &elph::ElectronPhononOptions {
            replication,
            q_mesh: q_mesh.unwrap_or(replication),
            fermi_smearing,
            phonon_smearing,
            smearing_ladder: ladder,
            mu_star,
            frequency_points: points.unwrap_or(512),
            acoustic_cutoff_cm: acoustic_cutoff_cm.unwrap_or(10.0),
            solver: crate::response::ResponseSolverConfig::default(),
        },
    )
    .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("replication", report.replication.to_vec())?;
    out.set_item("q_mesh", report.q_mesh.to_vec())?;
    out.set_item("fermi_level", report.fermi_level)?;
    out.set_item("fermi_dos", report.fermi_dos)?;
    out.set_item("dos_normalization", report.dos_normalization())?;
    let spin_channels = pyo3::types::PyList::empty(py);
    for channel in &report.channels {
        let entry = PyDict::new(py);
        entry.set_item("spin", channel.channel.label())?;
        entry.set_item("fermi_level", channel.fermi_level)?;
        entry.set_item("fermi_dos", channel.fermi_dos)?;
        entry.set_item("alpha2f", channel.spectrum.as_ref().map(|spectrum| spectrum.alpha2f.clone()))?;
        entry.set_item("coupling_lambda", channel.spectrum.as_ref().map(|spectrum| spectrum.lambda))?;
        entry.set_item("omega_log", channel.spectrum.as_ref().map(|spectrum| spectrum.omega_log))?;
        spin_channels.append(entry)?;
    }
    out.set_item("spin_channels", spin_channels)?;
    out.set_item("nearest_band_offset", report.nearest_band_offset)?;
    let q_points = pyo3::types::PyList::empty(py);
    for point in &report.q_points {
        let entry = PyDict::new(py);
        entry.set_item("q", point.q_fractional.to_vec())?;
        entry.set_item("weight", point.weight)?;
        entry.set_item("frequencies_cm", point.frequencies_cm.clone())?;
        entry.set_item(
            "excluded",
            point
                .excluded
                .iter()
                .map(|(branch, value)| (*branch, *value))
                .collect::<Vec<_>>(),
        )?;
        entry.set_item("refusal", point.refusal.clone())?;
        q_points.append(entry)?;
    }
    out.set_item("q_points", q_points)?;
    match &report.spectrum {
        Some(spectrum) => {
            out.set_item("coupling_lambda", spectrum.lambda)?;
            out.set_item("omega_log", spectrum.omega_log)?;
            out.set_item("area", spectrum.area)?;
            out.set_item("phonon_resolution", spectrum.phonon_resolution)?;
            out.set_item("frequencies", spectrum.frequencies.clone())?;
            out.set_item("alpha2f", spectrum.alpha2f.clone())?;
        }
        None => {
            for key in [
                "coupling_lambda",
                "omega_log",
                "area",
                "phonon_resolution",
                "frequencies",
                "alpha2f",
            ] {
                out.set_item(key, py.None())?;
            }
        }
    }
    match &report.sweep {
        Some(sweep) => {
            let rows = pyo3::types::PyList::empty(py);
            for point in sweep {
                let entry = PyDict::new(py);
                entry.set_item("fermi_smearing", point.fermi_smearing)?;
                entry.set_item("fermi_dos", point.fermi_dos)?;
                entry.set_item("lambda", point.lambda)?;
                entry.set_item("omega_log", point.omega_log)?;
                rows.append(entry)?;
            }
            out.set_item("sweep", rows)?;
        }
        None => out.set_item("sweep", py.None())?,
    }
    out.set_item("tc_kelvin", report.tc.map(|tc| tc.tc_kelvin))?;
    out.set_item("mu_star", mu_star)?;
    out.set_item("fermi_smearing", fermi_smearing)?;
    out.set_item("phonon_smearing", phonon_smearing)?;
    out.set_item("blocked", report.blocked.clone())?;
    out.set_item("caveat", elph::SEMIEMPIRICAL_CAVEAT)?;
    out.set_item("converged", report.converged)?;
    out.set_item("residual", report.residual)?;
    out.set_item("provenance", format!("{:?}", report.provenance))?;
    out.set_item("spectrum_text", elph::spectrum_text(&report))?;
    set_report_log(&out, &report.messages, &[])?;
    Ok(out)
}

/// Electrostriction `M_ijkl = (1/4pi) d eps_inf_ij / d eps_kl`: the strain
/// derivative of the CLAMPED-ION high-frequency dielectric tensor. Periodic
/// (design §13 row "piezoelectric e / electrostriction").
///
/// **This is a LABELLED finite difference.** The analytic `(eps, F, F)`
/// assembly is a typed refusal (`route="analytic"`) naming what is missing:
/// the analytic field slot is molecular-only because under PBC the uniform
/// field is a `d/dk` perturbation, the strain slot requires a cell, and a
/// finite field under PBC is refused at the SCF. Exactly one of the three
/// derivatives here is numerical, and `provenance` says so.
///
/// Conventions, each of which is a way to publish a wrong number under a
/// right name: the affine strain `A -> A(1+eps)^T` with FRACTIONAL
/// coordinates fixed; `CONV-VOIGT` engineering shears; `eps_inf`, never
/// `eps_0`; and the `(1/4pi) d eps / d eps` convention rather than the
/// fixed-volume polarizability one — `polarizability_convention` carries the
/// exact conversion, which is a pure trace term.
///
/// `M_ijkl = M_ijlk` is EXACTLY ZERO BY CONSTRUCTION (a symmetric strain
/// probe cannot resolve the antisymmetric part), so it is reported rather
/// than asserted; `rotation_probe` is the measurement that makes it
/// non-vacuous, comparing the response to an ANTISYMMETRIC deformation with
/// the commutator it must equal.
///
/// Returns a dict: `tensor`, `voigt`, `polarizability_convention`,
/// `reference_epsilon`, `reference_asymmetry`, `probe_asymmetry`,
/// `pair_symmetry`, `minor_symmetry`, `rotation_residual`, `max_abs`,
/// `probed`, `route`, `volume`, `replication`, `strain_step`,
/// `resolution_floor`, `ratio_windows`, `status_census`, `converged`,
/// `provenance`, `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, replication = [2, 2, 2], route = None,
    strain_step = None, columns = None, rotation_probe = None, charge = 0, uhf = 0,
    params = None, scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn electrostriction<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    replication: [usize; 3],
    route: Option<String>,
    strain_step: Option<f64>,
    columns: Option<Vec<String>>,
    rotation_probe: Option<String>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::dfpt::electrostriction as es;
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("electrostriction", nn_model.as_deref(), &molecule, options)?;
    let mut electro = es::ElectrostrictionOptions {
        replication,
        ..es::ElectrostrictionOptions::default()
    };
    if let Some(name) = route.as_deref() {
        electro.route = es::ElectrostrictionRoute::parse(name).map_err(to_py_err)?;
    }
    if let Some(step) = strain_step {
        electro.strain_step = step;
    }
    if let Some(names) = columns {
        electro.columns = voigt_mask(&names, "columns").map_err(to_py_err)?;
    }
    if let Some(name) = rotation_probe {
        electro.rotation_probe = Some(shear_index(&name).map_err(to_py_err)?);
    }
    let report =
        es::electrostriction(&calculator, &molecule, &options, &electro).map_err(to_py_err)?;

    let out = PyDict::new(py);
    let nest4 = |t: &[[[[f64; 3]; 3]; 3]; 3]| -> Vec<Vec<Vec<Vec<f64>>>> {
        t.iter()
            .map(|a| {
                a.iter()
                    .map(|b| b.iter().map(|c| c.to_vec()).collect())
                    .collect()
            })
            .collect()
    };
    out.set_item("tensor", nest4(&report.tensor))?;
    out.set_item(
        "polarizability_convention",
        nest4(&report.polarizability_convention()),
    )?;
    out.set_item(
        "voigt",
        report
            .voigt
            .iter()
            .map(|row| row.iter().map(|entry| entry.to_vec()).collect::<Vec<_>>())
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "reference_epsilon",
        report
            .reference_epsilon
            .iter()
            .map(|row| row.to_vec())
            .collect::<Vec<_>>(),
    )?;
    out.set_item("reference_asymmetry", report.reference_asymmetry)?;
    out.set_item("probe_asymmetry", report.probe_asymmetry)?;
    out.set_item("pair_symmetry", report.pair_symmetry)?;
    out.set_item("minor_symmetry", report.minor_symmetry)?;
    out.set_item("rotation_residual", report.rotation_residual)?;
    out.set_item("max_abs", report.max_abs)?;
    out.set_item("probed", report.probed.to_vec())?;
    out.set_item("route", report.route.as_str())?;
    out.set_item("volume", report.volume)?;
    out.set_item("replication", report.replication.to_vec())?;
    out.set_item("strain_step", report.strain_step)?;
    out.set_item("resolution_floor", report.resolution_floor)?;
    out.set_item(
        "ratio_windows",
        (0..6)
            .map(|column| report.column_ratio_window(column))
            .collect::<Vec<_>>(),
    )?;
    let mut census = (0usize, 0usize, 0usize);
    for i in 0..3 {
        for j in 0..3 {
            for column in 0..6 {
                match report.differences[i][j][column].map(|entry| entry.status) {
                    Some(es::DifferenceStatus::Arbitrated) => census.0 += 1,
                    Some(es::DifferenceStatus::Converged) => census.1 += 1,
                    Some(es::DifferenceStatus::Unarbitrated) => census.2 += 1,
                    None => {}
                }
            }
        }
    }
    out.set_item("status_census", vec![census.0, census.1, census.2])?;
    out.set_item("converged", report.converged)?;
    out.set_item("provenance", format!("{:?}", report.provenance))?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    Ok(out)
}

/// Higher-order piezoelectricity: `d e / d eps` (the `(F, eps, eps)` third
/// derivative) and, when an electrostriction tensor is requested alongside,
/// `d e / d F` (the same `(F, F, eps)` object as electrostriction). Periodic.
///
/// **Clamped and relaxed ion are reported SEPARATELY and are never summed.**
/// The relaxed-ion value is the measurable one; the clamped-ion value is what
/// a calculation that forgets the internal relaxation returns. With
/// `relax_ions=True` every strained corner is first relaxed at FIXED CELL,
/// because `du/dv = -Phi^+ Lambda` is an equilibrium identity.
///
/// `outer_step` defaults to `6.4e-2`, an order of magnitude coarser than
/// every other strain step in this package, and the reason is MEASURED: this
/// stencil differences a quantity that is itself a central difference, so `e`
/// carries a step-like floor that the outer difference divides by `2h`. On
/// the LiH chain the step-halving ratio is `-0.4463` at `8e-3` and `+3.7700`
/// at `6.4e-2` — it degrades as `h` SHRINKS, which is a floor reached from
/// above and not a kink. An outer step below `4x` the inner one is refused.
///
/// Returns a dict: `clamped`, `improper_route`, `route_deviation`,
/// `maxwell_residual`, `relaxed`, `field_derivative`, `max_abs`, `columns`,
/// `directions`, `route`, `replication`, `inner_step`, `outer_step`,
/// `volume`, `status_census`, `ratio_windows`, `converged`, `provenance`,
/// `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, replication = [3, 1, 1], route = None,
    inner_step = None, outer_step = None, columns = None, directions = None,
    relax_ions = false, electrostriction_replication = None, charge = 0, uhf = 0,
    params = None, scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn piezo_higher<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    replication: [usize; 3],
    route: Option<String>,
    inner_step: Option<f64>,
    outer_step: Option<f64>,
    columns: Option<Vec<String>>,
    directions: Option<Vec<String>>,
    relax_ions: bool,
    electrostriction_replication: Option<[usize; 3]>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::elastic::piezo_higher as ph;
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("piezo_higher", nn_model.as_deref(), &molecule, options)?;
    let mut higher = ph::PiezoHigherOptions {
        replication,
        relax_ions,
        ..ph::PiezoHigherOptions::default()
    };
    if let Some(name) = route.as_deref() {
        higher.route = ph::HighOrderPiezoRoute::parse(name).map_err(to_py_err)?;
    }
    if let Some(step) = inner_step {
        higher.inner_step = step;
    }
    if let Some(step) = outer_step {
        higher.outer_step = step;
    }
    if let Some(names) = columns {
        higher.columns = voigt_mask(&names, "columns").map_err(to_py_err)?;
    }
    if let Some(names) = directions {
        higher.directions = voigt_mask(&names, "directions").map_err(to_py_err)?;
    }
    // The electrostriction tensor is OPTIONAL: without it there is no
    // `d e / d F` to report, and the route says so rather than leaving a key
    // that silently means something else.
    let electro = match electrostriction_replication {
        Some(grid) => Some(
            crate::dfpt::electrostriction::electrostriction(
                &calculator,
                &molecule,
                &options,
                &crate::dfpt::electrostriction::ElectrostrictionOptions {
                    replication: grid,
                    basis: higher.basis,
                    ..crate::dfpt::electrostriction::ElectrostrictionOptions::default()
                },
            )
            .map_err(to_py_err)?,
        ),
        None => None,
    };
    let report =
        ph::piezo_strain_derivative(&calculator, &molecule, &options, &higher, electro.as_ref())
            .map_err(to_py_err)?;

    let nest3 = |t: &[[[f64; 6]; 6]; 3]| -> Vec<Vec<Vec<f64>>> {
        t.iter()
            .map(|a| a.iter().map(|b| b.to_vec()).collect())
            .collect()
    };
    let out = PyDict::new(py);
    out.set_item("clamped", nest3(&report.clamped))?;
    out.set_item("improper_route", nest3(&report.improper_route))?;
    out.set_item("route_deviation", report.route_deviation)?;
    out.set_item("maxwell_residual", report.maxwell_residual)?;
    match &report.relaxed {
        Some(relaxed) => {
            let entry = PyDict::new(py);
            entry.set_item("tensor", nest3(&relaxed.tensor))?;
            entry.set_item("maxwell_residual", relaxed.maxwell_residual)?;
            entry.set_item("max_abs", relaxed.max_abs)?;
            entry.set_item("relaxed_corners", relaxed.relaxed_corners)?;
            entry.set_item(
                "worst_relaxation_displacement",
                relaxed.worst_relaxation_displacement,
            )?;
            out.set_item("relaxed", entry)?;
        }
        None => out.set_item("relaxed", py.None())?,
    }
    match &report.field_derivative {
        Some(field) => {
            let entry = PyDict::new(py);
            entry.set_item(
                "tensor",
                field
                    .tensor
                    .iter()
                    .map(|a| a.iter().map(|b| b.to_vec()).collect::<Vec<_>>())
                    .collect::<Vec<_>>(),
            )?;
            for (name, component) in [
                ("electrostriction_voigt", &field.electrostriction_voigt),
                ("volume_term", &field.volume_term),
                ("transport_term", &field.transport_term),
            ] {
                entry.set_item(
                    name,
                    component
                        .iter()
                        .map(|a| a.iter().map(|b| b.to_vec()).collect::<Vec<_>>())
                        .collect::<Vec<_>>(),
                )?;
            }
            entry.set_item("convention_residual", field.convention_residual)?;
            entry.set_item("probed", field.probed.to_vec())?;
            entry.set_item("provenance", format!("{:?}", field.provenance))?;
            out.set_item("field_derivative", entry)?;
        }
        None => out.set_item("field_derivative", py.None())?,
    }
    out.set_item("max_abs", report.max_abs)?;
    out.set_item("columns", report.columns.to_vec())?;
    out.set_item("directions", report.directions.to_vec())?;
    out.set_item("route", report.route.as_str())?;
    out.set_item("replication", report.replication.to_vec())?;
    out.set_item("inner_step", report.inner_step)?;
    out.set_item("outer_step", report.outer_step)?;
    out.set_item("volume", report.volume)?;
    let census = report.status_census();
    out.set_item("status_census", vec![census.0, census.1, census.2])?;
    out.set_item(
        "ratio_windows",
        (0..6)
            .map(|direction| report.direction_ratio_window(direction))
            .collect::<Vec<_>>(),
    )?;
    out.set_item("converged", report.converged)?;
    out.set_item("provenance", format!("{:?}", report.provenance))?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    Ok(out)
}

/// Named Voigt columns to a six-element mask — the ONE order, so the Python
/// surface cannot disagree with the CLI about which index is `yz`.
fn voigt_mask(names: &[String], what: &str) -> crate::Result<[bool; 6]> {
    const VOIGT: [&str; 6] = ["xx", "yy", "zz", "yz", "xz", "xy"];
    let mut mask = [false; 6];
    for name in names {
        let field = name.trim().to_ascii_lowercase();
        let Some(index) = VOIGT.iter().position(|entry| *entry == field) else {
            return Err(crate::GxtbError::InvalidInput(format!(
                "invalid {what} entry '{field}'; the Voigt columns are {VOIGT:?}"
            )));
        };
        mask[index] = true;
    }
    if !mask.iter().any(|selected| *selected) {
        return Err(crate::GxtbError::InvalidInput(format!(
            "{what} selected no column; omit it to probe all six"
        )));
    }
    Ok(mask)
}

/// A SHEAR column name to its Voigt index — the rotation identity applies the
/// antisymmetric deformation of an index PAIR, and a normal column has none.
fn shear_index(name: &str) -> crate::Result<usize> {
    match name.trim().to_ascii_lowercase().as_str() {
        "yz" => Ok(3),
        "xz" => Ok(4),
        "xy" => Ok(5),
        other => Err(crate::GxtbError::InvalidInput(format!(
            "invalid rotation probe '{other}': it needs a SHEAR column (yz, xz or xy), because \
             the rotation identity applies the ANTISYMMETRIC deformation of an index pair and \
             a normal column has no such pair"
        ))),
    }
}

/// Quasi-harmonic thermal expansion: `F(V,T) = E_static(V) + F_vib(V,T)`
/// minimized over volume at each temperature. Periodic (design §18.2 (quasi-harmonic expansion and thermal transport)).
///
/// **The cost is one analytic supercell Hessian PER SAMPLED VOLUME** on the
/// requested BvK torus.
///
/// `alpha_V` is the thermodynamic identity `(dS/dV)_T / B_T`, not a
/// temperature difference of the `V(T)` curve: at the minimum `dF/dV = 0` for
/// every `T`, and differentiating that condition gives it in terms of
/// V-derivatives at fixed `T` alone. Both come from stated fits whose
/// residuals are reported (`fit_residual_rms` for `F(V,T)`,
/// `entropy_fit_residual_rms` for the entropy). With Birch-Murnaghan,
/// entropy uses the same Eulerian-strain polynomial as free energy. With
/// Vinet it uses a quadratic in volume. Heat capacity is linear between knots.
///
/// `volume_diagnostics` retains child solver verdicts, messages and warnings
/// for accepted and refused volumes. `converged` means all sampled volumes
/// supplied converged, stable thermodynamics. `refused_volumes` lists imaginary
/// frequencies, and `refused_temperatures` records unsuccessful minima.
///
/// Returns a dict: `form`, `volume_range`, `volumes` (per sampled volume:
/// `scale`, `volume`, `static_energy`, `zero_point_energy`,
/// `vibrational_free_energy`, `entropy`, `heat_capacity`), `temperatures`
/// (per T: `temperature`, `volume`, `free_energy`, `bulk_modulus`,
/// `entropy_volume_slope`, `thermal_expansion`, `heat_capacity_v`,
/// `heat_capacity_p`, `cp_minus_cv`, `fit_residual_rms`,
/// `entropy_fit_residual_rms`), `refused_volumes`, `refused_temperatures`,
/// `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, replication = [1, 1, 1], charge = 0,
    uhf = 0, params = None, scales = None, temperatures = None, form = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn quasi_harmonic<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    replication: [usize; 3],
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scales: Option<Vec<f64>>,
    temperatures: Option<Vec<f64>>,
    form: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::phonon::qha;
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("quasi_harmonic", nn_model.as_deref(), &molecule, options)?;
    let mut qha_options = qha::QhaOptions {
        replication,
        ..qha::QhaOptions::default()
    };
    if let Some(values) = scales {
        qha_options.scales = values;
    }
    if let Some(values) = temperatures {
        qha_options.temperatures = values;
    }
    match form.as_deref() {
        None | Some("vinet") => {}
        Some("birch-murnaghan") => {
            qha_options.form = crate::elastic::eos::EosForm::BirchMurnaghan3;
        }
        Some(other) => {
            return Err(to_py_err(crate::GxtbError::InvalidInput(format!(
                "invalid form '{other}' (expected 'birch-murnaghan' or 'vinet')"
            ))));
        }
    }
    let report = qha::quasi_harmonic_report(&calculator, &molecule, &options, &qha_options)
        .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("form", format!("{:?}", report.form))?;
    out.set_item(
        "volume_range",
        vec![report.volume_range.0, report.volume_range.1],
    )?;
    out.set_item("converged", report.converged)?;
    let diagnostics = pyo3::types::PyList::empty(py);
    for sample in &report.volume_diagnostics {
        let entry = PyDict::new(py);
        entry.set_item("scale", sample.scale)?;
        entry.set_item("volume", sample.volume)?;
        entry.set_item("converged", sample.converged)?;
        entry.set_item("refusal", sample.refusal.as_deref())?;
        set_report_log(&entry, &sample.messages, &sample.warnings)?;
        diagnostics.append(entry)?;
    }
    out.set_item("volume_diagnostics", diagnostics)?;
    let sampled = pyo3::types::PyList::empty(py);
    for point in &report.volumes {
        let entry = PyDict::new(py);
        entry.set_item("scale", point.scale)?;
        entry.set_item("volume", point.volume)?;
        entry.set_item("static_energy", point.static_energy)?;
        entry.set_item("zero_point_energy", point.zero_point_energy)?;
        entry.set_item(
            "vibrational_free_energy",
            point.vibrational_free_energy.clone(),
        )?;
        entry.set_item("entropy", point.entropy.clone())?;
        entry.set_item("heat_capacity", point.heat_capacity.clone())?;
        sampled.append(entry)?;
    }
    out.set_item("volumes", sampled)?;
    let rows = pyo3::types::PyList::empty(py);
    for point in &report.temperatures {
        let entry = PyDict::new(py);
        entry.set_item("temperature", point.temperature)?;
        entry.set_item("volume", point.volume)?;
        entry.set_item("free_energy", point.free_energy)?;
        entry.set_item("bulk_modulus", point.bulk_modulus)?;
        entry.set_item(
            "bulk_modulus_gpa",
            point.bulk_modulus * crate::elastic::EH_PER_BOHR3_TO_GPA,
        )?;
        entry.set_item("entropy_volume_slope", point.entropy_volume_slope)?;
        entry.set_item("thermal_expansion", point.thermal_expansion)?;
        entry.set_item("heat_capacity_v", point.heat_capacity_v)?;
        entry.set_item("heat_capacity_p", point.heat_capacity_p)?;
        entry.set_item("cp_minus_cv", point.cp_minus_cv)?;
        entry.set_item("fit_residual_rms", point.fit_residual_rms)?;
        entry.set_item("entropy_fit_residual_rms", point.entropy_fit_residual_rms)?;
        rows.append(entry)?;
    }
    out.set_item("temperatures", rows)?;
    let refused = pyo3::types::PyList::empty(py);
    for (volume, frequencies) in &report.refused_volumes {
        let entry = PyDict::new(py);
        entry.set_item("volume", volume)?;
        entry.set_item("imaginary_frequencies_cm", frequencies.clone())?;
        refused.append(entry)?;
    }
    out.set_item("refused_volumes", refused)?;
    let refused_t = pyo3::types::PyList::empty(py);
    for (temperature, reason) in &report.refused_temperatures {
        let entry = PyDict::new(py);
        entry.set_item("temperature", temperature)?;
        entry.set_item("reason", reason.clone())?;
        refused_t.append(entry)?;
    }
    out.set_item("refused_temperatures", refused_t)?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    Ok(out)
}

/// Direction-resolved acoustic changes: the Christoffel matrix, its three
/// branches with polarizations, the solid-angle averages and the anisotropic
/// Debye temperature. Periodic (design §18.2 (derived elastic quantities)).
///
/// **Quasi-longitudinal is MEASURED, not assumed.** Each branch carries
/// `longitudinal_projection` = `|p.n|`, and the branch with the largest one is
/// labelled `quasi-L`; `fastest_is_quasi_longitudinal` says when the usual
/// shortcut (largest eigenvalue = longitudinal) would have mislabelled the
/// direction. Inside a degenerate pair the split is an eigensolver artefact,
/// which `degeneracy_gap` exposes.
///
/// **An unstable direction is reported, never clamped.** A non-positive
/// Christoffel eigenvalue leaves `velocity_m_per_s` as None (the negative
/// `stiffness` is kept so its size is readable) and `averages` as None for the
/// whole sphere.
///
/// The source identifies the elastic route, ion treatment and stress scale.
/// The current-cell wave operator includes the reference Cauchy stress.
/// The optional engineering strain deforms the cell before the calculation.
/// Returns a dict: `source` (`route`, `relaxed_ions`, `base_stress_max`,
/// `stiffness_max`, `base_stress_fraction`, `order`, `label`), `directions`
/// (list of `direction`, `stable`, `degeneracy_gap`,
/// `fastest_is_quasi_longitudinal`, `label`, `branches`), `averages` (or
/// None), `unstable_directions`, `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, charge = 0, uhf = 0, params = None,
    relax_ions = false, strain_step = None, finite_difference = false,
    polar_samples = None, directions = None, strain = None, scf_max_cycles = None,
    scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None,
    mixer = None, etemp = None, kpoints = None,
    response_max_iterations = None, response_tolerance = None, response_accept_residual = None, response_divergence_factor = None, response_min_denominator = None, response_preconditioner_floor = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn christoffel_velocities<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    relax_ions: bool,
    strain_step: Option<f64>,
    finite_difference: bool,
    polar_samples: Option<usize>,
    directions: Option<Vec<[f64; 3]>>,
    strain: Option<[f64; 6]>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    kpoints: Option<[usize; 3]>,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    response_accept_residual: Option<f64>,
    response_divergence_factor: Option<f64>,
    response_min_denominator: Option<f64>,
    response_preconditioner_floor: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::elastic::christoffel as ch;
    let (calculator, molecule, options) = periodic_setup(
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
    // `kpoints` (0.4.1): the N1×N2×N3 supercell at Γ (`kpoint_supercell`).
    let (molecule, cells) = kpoint_supercell(molecule, kpoints)?;
    let options = with_nn_model("christoffel_velocities", nn_model.as_deref(), &molecule, options)?;
    let mut elastic_options = crate::elastic::ElasticOptions {
        solver: response_solver_config(ResponseSolverOverrides {
            max_iterations: response_max_iterations,
            tolerance: response_tolerance,
            accept_residual: response_accept_residual,
            divergence_factor: response_divergence_factor,
            min_denominator: response_min_denominator,
            preconditioner_floor: response_preconditioner_floor,
        })?,
        relax_ions,
        ..crate::elastic::ElasticOptions::default()
    };
    if let Some(step) = strain_step {
        elastic_options.strain_step = step;
    }
    let extra: Vec<([f64; 3], String)> = directions
        .unwrap_or_default()
        .into_iter()
        .map(|axis| (axis, format!("[{},{},{}]", axis[0], axis[1], axis[2])))
        .collect();
    let report = ch::christoffel_report(
        &calculator,
        &molecule,
        &options,
        &elastic_options,
        &ch::ChristoffelOptions {
            polar_samples: polar_samples.unwrap_or(ch::DEFAULT_POLAR_SAMPLES),
            finite_difference,
            directions: extra,
            strain,
        },
    )
    .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("converged", report.converged)?;
    out.set_item("provenance", report.provenance.as_ref().map(|p| format!("{p:?}")))?;
    let source = PyDict::new(py);
    source.set_item("route", report.source.route.clone())?;
    source.set_item("relaxed_ions", report.source.relaxed_ions)?;
    source.set_item("base_stress_max", report.source.base_stress_max)?;
    source.set_item("base_stress", report.base_stress.map(|row| row.to_vec()).to_vec())?;
    source.set_item("applied_strain", report.applied_strain.map(|s| s.to_vec()))?;
    source.set_item("stiffness_max", report.source.stiffness_max)?;
    source.set_item("base_stress_fraction", report.source.base_stress_fraction())?;
    source.set_item("order", report.source.order)?;
    source.set_item("label", report.source.label())?;
    out.set_item("source", source)?;

    let rows = pyo3::types::PyList::empty(py);
    for (resolved, label) in report.directions.iter().zip(report.direction_labels.iter()) {
        let row = PyDict::new(py);
        row.set_item("label", label.clone())?;
        row.set_item("direction", resolved.direction.to_vec())?;
        row.set_item("stable", resolved.stable)?;
        row.set_item("degeneracy_gap", resolved.degeneracy_gap)?;
        row.set_item(
            "fastest_is_quasi_longitudinal",
            resolved.fastest_is_quasi_longitudinal,
        )?;
        let branches = pyo3::types::PyList::empty(py);
        for branch in &resolved.branches {
            let entry = PyDict::new(py);
            entry.set_item("stiffness", branch.stiffness)?;
            match branch.velocity_m_per_s {
                Some(value) => entry.set_item("velocity_m_per_s", value)?,
                None => entry.set_item("velocity_m_per_s", py.None())?,
            }
            entry.set_item("polarization", branch.polarization.to_vec())?;
            entry.set_item("longitudinal_projection", branch.longitudinal_projection)?;
            entry.set_item("character", branch.character.label())?;
            branches.append(entry)?;
        }
        row.set_item("branches", branches)?;
        rows.append(row)?;
    }
    out.set_item("directions", rows)?;

    match &report.averages {
        Some(averages) => {
            let entry = PyDict::new(py);
            entry.set_item("polar_samples", averages.polar_samples)?;
            entry.set_item("azimuthal_samples", averages.azimuthal_samples)?;
            entry.set_item("mean_longitudinal", averages.mean_longitudinal)?;
            entry.set_item("mean_transverse", averages.mean_transverse)?;
            entry.set_item("debye_velocity", averages.debye_velocity)?;
            entry.set_item("debye_temperature", averages.debye_temperature)?;
            entry.set_item("grid_convergence", averages.grid_convergence)?;
            out.set_item("averages", entry)?;
        }
        None => out.set_item("averages", py.None())?,
    }
    let unstable = pyo3::types::PyList::empty(py);
    for (axis, value) in &report.unstable_directions {
        let entry = PyDict::new(py);
        entry.set_item("direction", axis.to_vec())?;
        entry.set_item("stiffness", value)?;
        unstable.append(entry)?;
    }
    out.set_item("unstable_directions", unstable)?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    out.set_item("kpoints", kpoints.map(|grid| grid.to_vec()))?;
    out.set_item("cells", cells)?;
    Ok(out)
}

/// Equation of state: an isotropic E(V) scan fitted to Birch-Murnaghan and
/// Vinet. Periodic (the equation of state).
///
/// Energies only — the cheapest route in the PBC set, and an INDEPENDENT
/// second opinion on the elastic bulk modulus (one is a second strain
/// derivative of the stress, the other a second volume derivative of the
/// energy).
///
/// **Read `b0_spread_gpa`, not either fit's residual.** The two forms
/// extrapolate differently, and their disagreement is the honest error bar;
/// a residual only says how well a form describes the points it was given.
///
/// Returns a dict: `volumes` (bohr^3), `energies` (Eh), `scales`,
/// `birch_murnaghan` and `vinet` (each: `v0`, `e0`, `b0`, `b0_gpa`,
/// `b0_prime`, `residual_rms`, `converged`), `b0_spread`, `b0_spread_gpa`,
/// `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, scales = None, charge = 0, uhf = 0,
    params = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None,
    etemp = None, kpoints = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn equation_of_state<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    scales: Option<Vec<f64>>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    kpoints: Option<[usize; 3]>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = periodic_setup(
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
    // `kpoints` (0.4.1): the N1×N2×N3 supercell at Γ (`kpoint_supercell`).
    let (molecule, cells) = kpoint_supercell(molecule, kpoints)?;
    let options = with_nn_model("equation_of_state", nn_model.as_deref(), &molecule, options)?;
    let mut eos_options = crate::elastic::eos::EosOptions::default();
    if let Some(values) = scales {
        eos_options.scales = values;
    }
    let report =
        crate::elastic::eos::equation_of_state(&calculator, &molecule, &options, &eos_options)
            .map_err(to_py_err)?;

    fn fit_dict<'a>(
        py: Python<'a>,
        fit: &crate::elastic::eos::EosFit,
    ) -> PyResult<Bound<'a, PyDict>> {
        let entry = PyDict::new(py);
        entry.set_item("form", format!("{:?}", fit.form))?;
        entry.set_item("v0", fit.v0)?;
        entry.set_item("e0", fit.e0)?;
        entry.set_item("b0", fit.b0)?;
        entry.set_item("b0_gpa", fit.b0_gpa())?;
        entry.set_item("b0_prime", fit.b0_prime)?;
        entry.set_item("residual_rms", fit.residual_rms)?;
        entry.set_item("converged", fit.converged)?;
        Ok(entry)
    }
    // Under kpoints the scan ran on the supercell: volumes, energies, V0, E0
    // and the fit residual are extensive and are reported PER PRIMITIVE CELL;
    // B0 and B0' are intensive (a common factor on V and E leaves V d2E/dV2).
    let per_cell = cells as f64;
    let fold = |fit: &crate::elastic::eos::EosFit| {
        let mut fit = fit.clone();
        fit.v0 /= per_cell;
        fit.e0 /= per_cell;
        fit.residual_rms /= per_cell;
        fit
    };
    let out = PyDict::new(py);
    out.set_item(
        "volumes",
        report
            .volumes
            .iter()
            .map(|v| v / per_cell)
            .collect::<Vec<f64>>(),
    )?;
    out.set_item(
        "energies",
        report
            .energies
            .iter()
            .map(|e| e / per_cell)
            .collect::<Vec<f64>>(),
    )?;
    out.set_item("scales", report.scales.clone())?;
    out.set_item(
        "birch_murnaghan",
        fit_dict(py, &fold(&report.birch_murnaghan))?,
    )?;
    out.set_item("vinet", fit_dict(py, &fold(&report.vinet))?)?;
    let spread = report.bulk_modulus_spread();
    out.set_item("b0_spread", spread)?;
    out.set_item(
        "b0_spread_gpa",
        spread * crate::elastic::EH_PER_BOHR3_TO_GPA,
    )?;
    let mut messages = report.messages.clone();
    if cells > 1 {
        messages.push(format!(
            "kpoints {:?}: the scan ran at Gamma of the {cells}-cell Born-von-Karman supercell \
             (the folding identity); 'volumes', 'energies', V0, E0 and the fit residuals are \
             PER PRIMITIVE CELL, the lines above per supercell",
            kpoints.unwrap_or([1, 1, 1])
        ));
    }
    set_report_log(&out, &messages, &report.warnings)?;
    out.set_item("kpoints", kpoints.map(|grid| grid.to_vec()))?;
    out.set_item("cells", cells)?;
    Ok(out)
}

/// Periodic FOURTH-order force constants, the four-phonon transport material.
/// Periodic (quasi-harmonic expansion and thermal transport).
///
/// `route="analytic"` (default): the 2n+2 quartic tensor on the BvK
/// supercell (the periodic frozen-kernel Jet), closed-shell cells, no displacement; `provenance` says
/// `FiniteDifference` only when the retired periodic AES `F_R` rows (ledger
/// the periodic AES F_R, closed; the `DIAG_PERIODIC_AES_FR_FD` switch) entered the legs. `route="hessian-differences"`: SECOND central differences of the
/// analytic supercell Hessian over PAIRS of home-cell coordinates,
/// `1 + 2n + 2n(n-1)` Hessians for `n = 3*N_primitive` (73 for a two-atom
/// cell), differenced with `step` (default 1.5e-2 bohr); a second difference
/// amplifies the Hessian's own floor by `1/h^2`, so that route is a
/// STRUCTURAL-level tensor. A `step` on the analytic route is refused. Both
/// routes are EXPENSIVE; read the two residuals BEFORE the numbers.
///
/// `save` writes the self-describing export (conventions, route, units,
/// threshold and both residuals in the header).
///
/// Returns a dict: `replication`, `primitive_atoms`, `route`, `step` (None on
/// the analytic route), `provenance`, `hessian_evaluations`,
/// `quadruple_evaluations`, `magnitude`, `permutation_residual`,
/// `acoustic_residual`, `export` (the text), `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, replication = [1, 1, 1], step = None,
    route = None, threshold = 1.0e-10, save = None, charge = 0, uhf = 0, params = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn quartic_force_constants<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    replication: [usize; 3],
    step: Option<f64>,
    route: Option<String>,
    threshold: f64,
    save: Option<String>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("quartic_force_constants", nn_model.as_deref(), &molecule, options)?;
    // Decoded AFTER the setup so an invalid structure is reported first, and
    // BEFORE any SCF so a step the analytic route would ignore costs nothing.
    let route = match (route.as_deref(), step) {
        (None | Some("analytic"), None) => crate::phonon::quartic::QuarticRoute::Analytic,
        (None | Some("analytic"), Some(_)) => {
            return Err(PyValueError::new_err(
                "step is the displacement of route='hessian-differences'; the default \
                 analytic route differentiates nothing",
            ));
        }
        (Some("hessian-differences"), step) => {
            crate::phonon::quartic::QuarticRoute::HessianDifferences {
                step: step.unwrap_or(crate::phonon::quartic::DEFAULT_QUARTIC_STEP),
            }
        }
        (Some(other), _) => {
            return Err(PyValueError::new_err(format!(
                "route must be 'analytic' or 'hessian-differences', got '{other}'"
            )));
        }
    };
    let report = crate::phonon::quartic::periodic_quartic_force_constant_report(
        &calculator,
        &molecule,
        replication,
        &options,
        route,
        &crate::response::quartic_force::AnalyticQuarticOptions::default(),
    )
    .map_err(to_py_err)?;
    let export = report.constants.export_text(threshold).map_err(to_py_err)?;
    if let Some(path) = save {
        std::fs::write(&path, &export)
            .map_err(|error| PyValueError::new_err(format!("{path}: {error}")))?;
    }
    let out = PyDict::new(py);
    out.set_item("replication", replication.to_vec())?;
    out.set_item("primitive_atoms", report.constants.primitive_atoms)?;
    out.set_item("coverage", "all-cell-quartets")?;
    out.set_item("home_coordinates", 3 * report.constants.primitive_atoms)?;
    out.set_item(
        "supercell_coordinates",
        report.constants.constants.first().map_or(0, Vec::len),
    )?;
    out.set_item(
        "route",
        match report.route {
            crate::phonon::quartic::QuarticRoute::Analytic => "analytic",
            crate::phonon::quartic::QuarticRoute::HessianDifferences { .. } => {
                "hessian-differences"
            }
        },
    )?;
    out.set_item("step", report.step())?;
    out.set_item("provenance", format!("{:?}", report.constants.provenance))?;
    out.set_item("hessian_evaluations", report.constants.hessian_evaluations)?;
    out.set_item(
        "quadruple_evaluations",
        report.constants.quadruple_evaluations,
    )?;
    out.set_item("magnitude", report.constants.magnitude())?;
    out.set_item(
        "permutation_residual",
        report.constants.permutation_residual,
    )?;
    out.set_item("acoustic_residual", report.constants.acoustic_residual)?;
    out.set_item("export", export)?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    set_solve_report(
        py,
        Some(&out),
        Some(report.converged),
        None,
        &report.warnings,
    )?;
    Ok(out)
}

/// The STATIC dielectric tensor from the Gamma spectrum and the Born charges.
/// Periodic (static dielectric response and crystal IR).
///
/// `eps_0 = eps_inf + (4*pi/V) sum_m S^m / w_m^2` with the oscillator
/// strength `S^m = Z^m (x) Z^m` and the mode effective charge
/// `Z^m_a = sum Z*_{k,a,g} e^m_{k,g} / sqrt(m_k)`.
///
/// Two things this cannot check for you:
///
/// - `epsilon_infinity` is an INPUT (a scalar is broadened to `eps*I`). The
///   first-principles tensor is `dielectric_tensor(...)`; pass its
///   `epsilon_infinity` if you want the fully model-internal number.
/// - The Gamma frequencies must be the TRANSVERSE ones. This entry point
///   computes them itself from the analytic supercell Hessian WITHOUT the
///   non-analytic term, which is correct — but if you feed the tensor from
///   an LO-split spectrum elsewhere you double count the macroscopic field.
///
/// `born` selects the Born charges: `"model"` (the default `Z_model`) or
/// `"dfpt"` (the first-principles d/dk route, one response solve per
/// primitive degree of freedom — far more expensive).
///
/// An imaginary or sub-1 cm^-1 optical mode is REFUSED: `S/w^2` diverges, so
/// such a structure has no static dielectric constant.
///
/// Returns a dict: `epsilon_static` (3, 3), `epsilon_infinity` (3, 3),
/// `ionic` (3, 3), `modes` (list of {mode, frequency_cm, effective_charge,
/// strength, contribution}), `acoustic_modes`, `acoustic_capture`,
/// `born_source`, `lst_ratio` (the three diagonal `eps_0/eps_inf` values),
/// `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, epsilon_infinity, replication = [1, 1, 1],
    born = None, charge = 0, uhf = 0, params = None, scf_max_cycles = None,
    scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None,
    mixer = None, etemp = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn static_dielectric<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    epsilon_infinity: f64,
    replication: [usize; 3],
    born: Option<String>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("static_dielectric", nn_model.as_deref(), &molecule, options)?;
    // The same ONE driver the CLI calls (design §11c).
    let source = crate::phonon::dielectric::BornSource::parse(born.as_deref().unwrap_or("model"))
        .map_err(to_py_err)?;
    let report = crate::phonon::dielectric::static_dielectric_report(
        &calculator,
        &molecule,
        &options,
        replication,
        epsilon_infinity,
        source,
    )
    .map_err(to_py_err)?;
    let result = &report.result;

    let out = PyDict::new(py);
    out.set_item("epsilon_static", tensor3x3(&result.epsilon_static))?;
    out.set_item("epsilon_infinity", tensor3x3(&result.epsilon_infinity))?;
    out.set_item("ionic", tensor3x3(&result.ionic))?;
    out.set_item("born_source", report.born_source.as_str())?;
    out.set_item(
        "born_charges",
        report
            .born_charges
            .iter()
            .map(tensor3x3)
            .collect::<Vec<_>>(),
    )?;
    out.set_item("replication", replication.to_vec())?;
    out.set_item("acoustic_modes", result.acoustic_modes.clone())?;
    out.set_item("acoustic_capture", result.acoustic_capture)?;
    let mut modes = Vec::with_capacity(result.modes.len());
    for mode in &result.modes {
        let entry = PyDict::new(py);
        entry.set_item("mode", mode.mode)?;
        entry.set_item("frequency_cm", mode.frequency_cm)?;
        entry.set_item("effective_charge", mode.effective_charge.to_vec())?;
        entry.set_item("strength", tensor3x3(&mode.strength))?;
        entry.set_item("contribution", tensor3x3(&mode.contribution))?;
        modes.push(entry);
    }
    out.set_item("modes", modes)?;
    out.set_item("lst_ratio", report.lst_ratio.to_vec())?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    // The §2.2 verdict travels with the numbers: every response
    // solve behind the inputs, folded.
    set_solve_report(
        py,
        Some(&out),
        Some(report.converged),
        None,
        &report.warnings,
    )?;
    Ok(out)
}

/// Exposing existing quantities (design §16): the electronic-structure quantities a converged run
/// already holds and used to discard — items 11, 13, 14, 16, 17, 18, 21, 22.
///
/// Molecular. Matrices are in the internal AO basis (metric-normalized real
/// pure-spherical q-vSZP functions, AO order = shell order with `m = -l..+l`
/// ascending within a shell). ATOMIC UNITS.
///
/// `occupations` are the ones THIS run's density was built from: at a finite
/// `etemp` they are the Fermi occupations, fractional near the gap, not the
/// integer aufbau fill. `eeq_charges` are the EEQ-BC charges the q-vSZP basis
/// was built from; `eeq_charges_are_seeded` says whether that is the EEQ
/// model's own answer for this geometry or a basis charge the run overrode.
///
/// `identities` are MEASURED residuals — `Tr(PS) − N`, the AO/shell/atomic
/// population sums, the occupation sum — and `converged` is `False` when any
/// of them misses, not only when the SCF did.
///
/// Returns a dict: `overlap`, `core_hamiltonian`, `density` (nao, nao),
/// `alpha_density` / `beta_density` (or None), `orbital_energies`,
/// `occupations`, `fermi_level` (each a dict `{"restricted": ...}` or
/// `{"alpha": ..., "beta": ...}`), `electronic_kt`, `eeq_charges`,
/// `eeq_charges_are_seeded`, `mulliken` (`ao`, `shell`, `shell_charges`,
/// `atomic_charges`, `ao_shell`, `shell_atoms`), `reference_valence_electrons`,
/// `reference_shell_populations`, `molecular_charge`, `electron_count`,
/// `identities` (five named residuals + `worst`), `converged`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    efield = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn electronic_structure<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    efield: Option<[f64; 3]>,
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
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("electronic_structure"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let options = with_nn_model("electronic_structure", nn_model.as_deref(), &molecule, options)?;
    let state = calculator
        .generate_scf_state(&molecule, options.clone())
        .map_err(to_py_err)?;
    let report = crate::calculator::properties::electronic_structure_report(&state, &options)
        .map_err(to_py_err)?;

    fn spin_resolved<'a, T: pyo3::IntoPyObject<'a>>(
        py: Python<'a>,
        value: crate::calculator::properties::SpinResolved<T>,
    ) -> PyResult<Bound<'a, PyDict>> {
        use crate::calculator::properties::SpinResolved;
        let entry = PyDict::new(py);
        match value {
            SpinResolved::Restricted(inner) => entry.set_item("restricted", inner)?,
            SpinResolved::Unrestricted { alpha, beta } => {
                entry.set_item("alpha", alpha)?;
                entry.set_item("beta", beta)?;
            }
        }
        Ok(entry)
    }

    let out = PyDict::new(py);
    out.set_item("overlap", matrix_to_array(py, &report.overlap))?;
    out.set_item(
        "core_hamiltonian",
        matrix_to_array(py, &report.core_hamiltonian),
    )?;
    out.set_item("density", matrix_to_array(py, &report.density))?;
    match &report.alpha_density {
        Some(matrix) => out.set_item("alpha_density", matrix_to_array(py, matrix))?,
        None => out.set_item("alpha_density", py.None())?,
    }
    match &report.beta_density {
        Some(matrix) => out.set_item("beta_density", matrix_to_array(py, matrix))?,
        None => out.set_item("beta_density", py.None())?,
    }
    out.set_item(
        "orbital_energies",
        spin_resolved(py, report.orbital_energies.clone())?,
    )?;
    out.set_item(
        "occupations",
        spin_resolved(py, report.occupations.clone())?,
    )?;
    out.set_item("fermi_level", spin_resolved(py, report.fermi_level)?)?;
    out.set_item("electronic_kt", report.electronic_kt)?;
    out.set_item("eeq_charges", report.eeq_charges.clone())?;
    out.set_item("eeq_charges_are_seeded", report.eeq_charges_are_seeded)?;
    let mulliken = PyDict::new(py);
    mulliken.set_item("ao", report.mulliken.ao.clone())?;
    mulliken.set_item("shell", report.mulliken.shell.clone())?;
    mulliken.set_item("shell_charges", report.mulliken.shell_charges.clone())?;
    mulliken.set_item("atomic_charges", report.mulliken.atomic_charges.clone())?;
    mulliken.set_item("ao_shell", report.mulliken.ao_shell.clone())?;
    mulliken.set_item("shell_atoms", report.mulliken.shell_atoms.clone())?;
    out.set_item("mulliken", mulliken)?;
    out.set_item(
        "reference_valence_electrons",
        report.reference_valence_electrons,
    )?;
    out.set_item(
        "reference_shell_populations",
        report.reference_shell_populations.clone(),
    )?;
    out.set_item("molecular_charge", report.molecular_charge)?;
    out.set_item("electron_count", report.electron_count)?;
    let identities = PyDict::new(py);
    identities.set_item(
        "trace_ps_vs_electrons",
        report.identities.trace_ps_vs_electrons,
    )?;
    identities.set_item("ao_sum_vs_shell_sum", report.identities.ao_sum_vs_shell_sum)?;
    identities.set_item(
        "shell_charge_sum_vs_atomic",
        report.identities.shell_charge_sum_vs_atomic,
    )?;
    identities.set_item(
        "occupation_sum_vs_electrons",
        report.identities.occupation_sum_vs_electrons,
    )?;
    identities.set_item(
        "reference_electrons_vs_electrons",
        report.identities.reference_electrons_vs_electrons,
    )?;
    identities.set_item("worst", report.identities.worst())?;
    out.set_item("identities", identities)?;
    out.set_item("converged", report.converged)?;
    out.set_item("warnings", report.warnings.clone())?;
    out.set_item("messages", Vec::<String>::new())?;
    Ok(out)
}

/// Molecular multipoles (design §16): the molecular multipole moment of rank `order` (items
/// 45, 46, 47), in one of three conventions. Molecular.
///
/// `M^(n) = Σ_A Z_A (R_A − O)^⊗n − Tr(P X^(n))` over the RAW Cartesian moment
/// integrals. `convention` is `"cartesian"` (raw, NOT traceless),
/// `"detraced"` (the traceless projection) or `"buckingham"` (the traceless
/// form with the `(2n−1)!!/n!` prefactor) — they differ by a factor and a
/// trace, and mixing them is the classic error, so the choice is explicit.
/// Rank 1 reproduces the crate's dipole; ranks above 8 are refused.
///
/// The `net_charge` is taken in the same RAW metric as the moments, which is
/// what makes the moment exactly translationally covariant. The SCF's
/// diagonal overlap regularizer (`1e-8·I`) leaks a small electron count into
/// every Mulliken-partitioned quantity; `metric_regularizer_leak` REPORTS it
/// (6.8e-8 e on water) so a comparison against the production dipole can be
/// bounded from a measured number rather than a guessed tolerance.
///
/// Returns a dict: `order`, `convention`, `origin`, `tensor` (shape (3,)*n,
/// the requested convention), `nuclear`, `electronic` (raw Cartesian),
/// `net_charge`, `metric_regularizer_leak`, `symmetry_deviation`,
/// `converged`, `warnings`, `messages`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, order, convention = "detraced", origin = None,
    charge = 0, uhf = 0, params = None, efield = None, scf_max_cycles = None,
    scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None,
    mixer = None, etemp = None, solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn molecular_multipole<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    order: usize,
    convention: &str,
    origin: Option<[f64; 3]>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    efield: Option<[f64; 3]>,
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
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let convention = parse_multipole_convention(convention)?;
    let (calculator, molecule, options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("molecular_multipole"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let options = with_nn_model("molecular_multipole", nn_model.as_deref(), &molecule, options)?;
    let state = calculator
        .generate_scf_state(&molecule, options)
        .map_err(to_py_err)?;
    let result = crate::multipole::molecular_multipole(
        &state,
        order,
        convention,
        origin.unwrap_or([0.0; 3]),
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("order", result.order)?;
    out.set_item(
        "convention",
        format!("{:?}", result.convention).to_lowercase(),
    )?;
    out.set_item("origin", result.origin.to_vec())?;
    out.set_item("tensor", cartesian_tensor_to_array(py, &result.tensor)?)?;
    out.set_item("nuclear", cartesian_tensor_to_array(py, &result.nuclear)?)?;
    out.set_item(
        "electronic",
        cartesian_tensor_to_array(py, &result.electronic)?,
    )?;
    out.set_item("net_charge", result.net_charge)?;
    out.set_item("metric_regularizer_leak", result.metric_regularizer_leak)?;
    out.set_item("symmetry_deviation", result.symmetry_deviation)?;
    out.set_item("converged", result.converged)?;
    out.set_item("warnings", result.warnings.clone())?;
    out.set_item("messages", Vec::<String>::new())?;
    Ok(out)
}

/// Molecular multipoles item 49: the coordinate derivative `dM^(n)/dR` of the molecular
/// multipole, analytic (the same four-part construction the APT uses, with
/// the dipole matrix replaced by `X^(n)`). Molecular, closed shell, no
/// external field, no NN shifts — the restrictions of the underlying
/// `dP/dR`; anything else is a typed refusal naming its stage.
///
/// Rank 1 IS the APT (agrees to 1e-16); rank 2 is available in the
/// `"detraced"` and `"buckingham"` conventions (the stored AES quadrupoles
/// are traceless, so the raw Cartesian rank-2 derivative is refused rather
/// than made up).
///
/// Returns a dict: `order`, `convention`, `origin`, `derivatives` (shape
/// (3N,) + (3,)*n: `derivatives[3*atom+axis]` is the moment's derivative),
/// `converged`, `max_residual`, `provenance`, `warnings`, `messages`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, order, convention = "detraced", origin = None,
    charge = 0, uhf = 0, params = None, scf_max_cycles = None,
    scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None,
    mixer = None, etemp = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn multipole_gradient<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    order: usize,
    convention: &str,
    origin: Option<[f64; 3]>,
    charge: i32,
    uhf: u8,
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
    let convention = parse_multipole_convention(convention)?;
    let (calculator, molecule, options) = molecular_setup(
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
        None,
        None,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let result = crate::multipole::molecular_multipole_gradient(
        &calculator,
        &molecule,
        &options,
        order,
        convention,
        origin.unwrap_or([0.0; 3]),
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("order", result.order)?;
    out.set_item(
        "convention",
        format!("{:?}", result.convention).to_lowercase(),
    )?;
    out.set_item("origin", result.origin.to_vec())?;
    let mut derivatives = Vec::with_capacity(result.derivatives.len());
    for tensor in &result.derivatives {
        derivatives.push(cartesian_tensor_to_array(py, tensor)?);
    }
    out.set_item("derivatives", derivatives)?;
    out.set_item("converged", result.converged)?;
    out.set_item("provenance", format!("{:?}", result.provenance))?;
    out.set_item("warnings", result.warnings.clone())?;
    out.set_item("messages", Vec::<String>::new())?;
    Ok(out)
}

/// Orbital-energy response item 77 (+78): the orbital-energy gradients `dε_n/dR` for every MO,
/// `C_nᴴ(F^(R) − ε_n S^(R))C_n` plus the kernel term through `dP`, from the
/// existing geometry CPHF. Molecular, closed shell.
///
/// DEGENERACY: `dε/dR` is not defined orbital-by-orbital inside a degenerate
/// block. `gradients[n]` is exact for every orbital NOT in a block listed in
/// `degenerate_blocks`; for a block, `degenerate_block_derivatives[b][a]`
/// holds the ascending eigenvalues of the perturbation restricted to that
/// block, which is the well-defined object. `has_degeneracy` is the question
/// to ask first.
///
/// Returns a dict: `orbital_energies` (norb,), `gradients` (norb, 3N),
/// `occupied`, `virtuals`, `degenerate_blocks`, `degenerate_block_derivatives`,
/// `has_degeneracy`, `amplitudes` (3N, norb, norb: the occ–vir response
/// `U^{R_a}` in the solver's native `U[(virtual, occupied)]` layout — item 78),
/// `converged`, `provenance`, `warnings`, `messages`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None,
    response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn orbital_energy_gradients<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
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
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = molecular_setup(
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
        None,
        None,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let solver_config = response_solver_config(ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: response_accept_residual,
        divergence_factor: response_divergence_factor,
        min_denominator: response_min_denominator,
        preconditioner_floor: response_preconditioner_floor,
    })?;
    let result = crate::response::orbital_response::orbital_energy_gradients_with_config(
        &calculator,
        &molecule,
        &options,
        &solver_config,
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("orbital_energies", result.orbital_energies.clone())?;
    out.set_item("gradients", result.gradients.clone())?;
    out.set_item("occupied", result.occupied.clone())?;
    out.set_item("virtuals", result.virtuals.clone())?;
    out.set_item("degenerate_blocks", result.degenerate_blocks.clone())?;
    out.set_item(
        "degenerate_block_derivatives",
        result.degenerate_block_derivatives.clone(),
    )?;
    out.set_item("has_degeneracy", result.has_degeneracy())?;
    let mut amplitudes = Vec::with_capacity(result.amplitudes.len());
    for matrix in &result.amplitudes {
        amplitudes.push(matrix_to_array(py, matrix));
    }
    out.set_item("amplitudes", amplitudes)?;
    out.set_item("converged", result.converged)?;
    out.set_item("provenance", format!("{:?}", result.provenance))?;
    out.set_item("warnings", result.warnings.clone())?;
    out.set_item("messages", Vec::<String>::new())?;
    Ok(out)
}

/// Orbital-energy response item 69: the gradient of the frontier (HOMO–LUMO) gap,
/// `dε_LUMO/dR − dε_HOMO/dR`. Molecular, closed shell.
///
/// `frontier_degenerate` is `True` when either edge sits in a degenerate
/// block, in which case `gradient` is the difference of the block-resolved
/// derivatives at the edges and is reported WITH that flag rather than as a
/// bare number.
///
/// Returns a dict: `homo`, `lumo`, `gap`, `gradient` (3N,), `homo_gradient`,
/// `lumo_gradient`, `frontier_degenerate`, `converged`, `provenance`,
/// `warnings`, `messages`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn frontier_gap_gradient<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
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
    let (calculator, molecule, options) = molecular_setup(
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
        None,
        None,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let result =
        crate::response::orbital_response::frontier_gap_gradient(&calculator, &molecule, &options)
            .map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("homo", result.homo)?;
    out.set_item("lumo", result.lumo)?;
    out.set_item("gap", result.gap)?;
    out.set_item("gradient", result.gradient.clone())?;
    out.set_item("homo_gradient", result.homo_gradient.clone())?;
    out.set_item("lumo_gradient", result.lumo_gradient.clone())?;
    out.set_item("frontier_degenerate", result.frontier_degenerate)?;
    out.set_item("converged", result.converged)?;
    out.set_item("provenance", format!("{:?}", result.provenance))?;
    out.set_item("warnings", result.warnings.clone())?;
    out.set_item("messages", Vec::<String>::new())?;
    Ok(out)
}

/// `"cartesian"` / `"detraced"` / `"buckingham"`, case-insensitively.
fn parse_multipole_convention(name: &str) -> PyResult<crate::multipole::MultipoleConvention> {
    use crate::multipole::MultipoleConvention;
    match name.to_ascii_lowercase().as_str() {
        "cartesian" | "raw" => Ok(MultipoleConvention::Cartesian),
        "detraced" | "traceless" => Ok(MultipoleConvention::Detraced),
        "buckingham" => Ok(MultipoleConvention::Buckingham),
        other => Err(PyValueError::new_err(format!(
            "convention must be 'cartesian', 'detraced' or 'buckingham', got {other:?}"
        ))),
    }
}

/// A rank-`n` Cartesian tensor as a numpy array of shape `(3,)*n` (a 0-d
/// array at rank 0).
fn cartesian_tensor_to_array<'py>(
    py: Python<'py>,
    tensor: &crate::multipole::CartesianTensor,
) -> PyResult<Bound<'py, PyAny>> {
    let rank = tensor.rank();
    let flat = PyArray1::from_vec(py, tensor.data().to_vec());
    let shape: Vec<usize> = vec![3; rank];
    let reshaped = flat.call_method1("reshape", (shape,))?;
    Ok(reshaped.into_any())
}

/// A `Matrix` as a `(nrows, ncols)` numpy array.
fn matrix_to_array<'py>(
    py: Python<'py>,
    matrix: &crate::matrix::Matrix,
) -> Bound<'py, PyArray2<f64>> {
    let rows: Vec<Vec<f64>> = (0..matrix.nrows())
        .map(|row| (0..matrix.ncols()).map(|col| matrix[(row, col)]).collect())
        .collect();
    PyArray2::from_vec2(py, &rows).expect("rectangular rows from a Matrix")
}

/// Hyperfine couplings: the ISOTROPIC Fermi-contact `A_iso` per nucleus in
/// MHz, `(8pi/3) g_e mu_B g_N mu_N rho_spin(R_N) / (2<Sz>)`, from the UHF
/// spin density `rho_alpha - rho_beta` evaluated AT the nucleus and divided by
/// `2<Sz> = N_alpha - N_beta`. Open shell (`uhf >= 1`; a closed shell returns
/// exact zeros), molecular only.
///
/// Each atom's entry names the ISOTOPE and the nuclear g-factor `g_N =
/// mu/(I mu_N)` the number refers to (`magnetic::hyperfine::default_isotope`:
/// the most abundant magnetic isotope, or the conventional EPR-active minor
/// one -- 13C, 17O, 29Si, 33S -- where the abundant isotope has I = 0). Atoms
/// with no tabulated magnetic isotope get `isotope = None`, `a_iso_mhz = None`
/// and only a spin density: a typed skip, never a zero.
///
/// The DIPOLAR part is reported explicitly: `dipolar` (the traceless
/// spin-dipole tensor `A_dip` per atom, MHz, same isotope and g_N, NMR integral families)
/// for molecular input, or `dipolar_deferred_reason` for a periodic cell.
///
/// Known systematic bias, `[experimental]` and NOT corrected: the valence-only
/// q-vSZP basis has no cusp and its tight s primitives OVERSHOOT the contact
/// density by ~1.5x (H atom: 2162 MHz here vs 1420.4 MHz exact); no core
/// polarization, no relativistic terms. The unit chain and the point
/// evaluation are what the gates verify.
///
/// Returns a dict: `two_s_z`, `atoms` (list of {atom_index, atomic_number,
/// isotope, g_factor, spin_density, a_iso_mhz}), and either `dipolar` or
/// `dipolar_deferred_reason`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 1, params = None,
    efield = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn hyperfine<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    efield: Option<[f64; 3]>,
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
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("hyperfine"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let options = with_nn_model("hyperfine", nn_model.as_deref(), &molecule, options)?;
    let generated = calculator
        .generate_scf_state(&molecule, options)
        .map_err(to_py_err)?;
    let result = crate::magnetic::hyperfine_couplings_from_state(&generated).map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("two_s_z", result.two_s_z)?;
    let atoms = pyo3::types::PyList::empty(py);
    for atom in &result.atoms {
        let entry = PyDict::new(py);
        entry.set_item("atom_index", atom.atom_index)?;
        entry.set_item("atomic_number", atom.atomic_number)?;
        match &atom.isotope {
            Some(isotope) => {
                entry.set_item("isotope", isotope.label)?;
                entry.set_item("g_factor", isotope.g_factor)?;
            }
            None => {
                entry.set_item("isotope", py.None())?;
                entry.set_item("g_factor", py.None())?;
            }
        }
        entry.set_item("spin_density", atom.spin_density)?;
        match atom.a_iso_mhz {
            Some(value) => entry.set_item("a_iso_mhz", value)?,
            None => entry.set_item("a_iso_mhz", py.None())?,
        }
        atoms.append(entry)?;
    }
    out.set_item("atoms", atoms)?;
    match &result.dipolar {
        crate::magnetic::DipolarPart::Computed { tensors } => {
            let dipolar = pyo3::types::PyList::empty(py);
            for tensor in tensors {
                let entry = PyDict::new(py);
                entry.set_item("atom_index", tensor.atom_index)?;
                entry.set_item("atomic_number", tensor.atomic_number)?;
                entry.set_item("spin_dipole_tensor", tensor3x3(&tensor.spin_dipole_tensor))?;
                match &tensor.a_dip_mhz {
                    Some(a) => entry.set_item("a_dip_mhz", tensor3x3(a))?,
                    None => entry.set_item("a_dip_mhz", py.None())?,
                }
                dipolar.append(entry)?;
            }
            out.set_item("dipolar", dipolar)?;
            out.set_item("dipolar_deferred_reason", py.None())?;
        }
        crate::magnetic::DipolarPart::Deferred { reason } => {
            out.set_item("dipolar", py.None())?;
            out.set_item("dipolar_deferred_reason", *reason)?;
        }
    }
    Ok(out)
}

/// Static magnetizability `chi = -d2E/dB2` (a.u.), design section 8.2 the imaginary response and magnetizability.
///
/// The imaginary CPSCF on the pair-midpoint (Peierls) London Hamiltonian with
/// the declared `T^mag` model extension -- the same Hamiltonian
/// `magnetic_field` converges, so the two are statements about ONE model.
/// Molecular; closed shell, or a collinear open shell (`uhf >= 1`), where the
/// imaginary CPSCF is solved per spin channel and the spin-Zeeman block is
/// excluded (a permanent moment linear in |B|, not a susceptibility).
/// An electric field in atomic units selects the molecular SCF reference.
///
/// `[experimental]`: g-xTB is not parameterized for magnetic response. The
/// functional form is verified by identities (gauge-translation invariance,
/// the symmetry residual, the one-centre Langevin closed form, the finite-B
/// complex-SCF oracle); the absolute numbers are not claimed to reproduce
/// experiment.
///
/// Returns a dict: `chi` (3x3, a.u.), `chi_isotropic`, `chi_isotropic_cgs`
/// (cm^3/mol), `gauge_origin`, `symmetry_residual`, `model`,
/// `exchange_antisym`, `reference` (`"Restricted"` or
/// `"Unrestricted { alpha_electrons, beta_electrons }"`), `converged`,
/// `warnings`.
///
/// `cell` (bohr) and `kpoints` select a periodic insulator, reported per
/// primitive cell.
///
/// `uhf` defaults to `0` — a CLOSED SHELL — like every other molecular entry
/// point here (it used to default to `1`, which made
/// `magnetizability(numbers, positions, keep_degenerate_state)` and `GxTB.get_magnetizability` on
/// an even-electron molecule describe different systems, and the parity gate
/// caught it as a multiplicity refusal).
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    tmag = true, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    solvent = None, solvent_params = None, efield = None,
    cell = None, kpoints = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn magnetizability<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    tmag: bool,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    solvent: Option<String>,
    solvent_params: Option<String>,
    efield: Option<[f64; 3]>,
    cell: Option<PyReadonlyArray2<'py, f64>>,
    kpoints: Option<[usize; 3]>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::magnetic::{CM3_PER_MOL_PER_AU, ExchangeAntisym, MagneticModel};
    let (calculator, molecule, options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        None,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let mut options = with_nn_model("magnetizability", nn_model.as_deref(), &molecule, options)?;

    let molecule = on_crystal(molecule, &mut options, cell.as_ref(), kpoints)?;
    let generated = calculator
        .generate_scf_state(&molecule, options.clone())
        .map_err(to_py_err)?;
    let model = if tmag {
        MagneticModel::LondonPhasePlusTmag
    } else {
        MagneticModel::LondonPhaseInheritance
    };
    let mut result = crate::magnetic::magnetizability(
        &generated,
        &options,
        model,
        ExchangeAntisym::TracePairing,
    )
    .map_err(to_py_err)?;
    crate::magnetic::add_restoring_magnetizability(&calculator, &molecule, &options, &mut result)
        .map_err(to_py_err)?;
    let isotropic = (result.chi[0][0] + result.chi[1][1] + result.chi[2][2]) / 3.0;
    let out = PyDict::new(py);
    out.set_item("chi", tensor3x3(&result.chi))?;
    out.set_item("chi_isotropic", isotropic)?;
    out.set_item("chi_isotropic_cgs", isotropic * CM3_PER_MOL_PER_AU)?;
    out.set_item("gauge_origin", result.gauge_origin.to_vec())?;
    out.set_item("symmetry_residual", result.symmetry_residual())?;
    out.set_item("model", format!("{:?}", result.model))?;
    out.set_item("exchange_antisym", format!("{:?}", result.exchange_antisym))?;
    out.set_item("reference", format!("{:?}", result.reference))?;
    set_solve_report(
        py,
        Some(&out),
        Some(result.converged),
        None,
        &result.warnings,
    )?;
    Ok(out)
}

/// Analytic nuclear derivative `dchi/dR` of the static magnetizability.
///
/// `derivative[atom][axis]` is the 3x3 tensor `dchi_ab/dR` in atomic units
/// per bohr, with the reference, model and conventions of `magnetizability`.
/// `cell` (bohr) and `kpoints` select a periodic insulator: the value is per
/// primitive cell, and an atom moves together with its lattice images.
///
/// Returns a dict: `derivative` (N,3,3,3), `isotropic` (N,3),
/// `translation_residual`, `stationarity_residual`, `solve_count`, `model`,
/// `reference`, `route`, `converged`, `max_residual`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    tmag = true, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    solvent = None, solvent_params = None, efield = None,
    cell = None, kpoints = None, cpcmx = None, cpcmx_mode = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn magnetizability_gradient<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    tmag: bool,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    solvent: Option<String>,
    solvent_params: Option<String>,
    efield: Option<[f64; 3]>,
    cell: Option<PyReadonlyArray2<'py, f64>>,
    kpoints: Option<[usize; 3]>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::magnetic::MagneticModel;
    let (calculator, molecule, mut options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("magnetizability_gradient"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;

    let molecule = on_crystal(molecule, &mut options, cell.as_ref(), kpoints)?;
    let generated = calculator
        .generate_scf_state(&molecule, options.clone())
        .map_err(to_py_err)?;
    let model = if tmag {
        MagneticModel::LondonPhasePlusTmag
    } else {
        MagneticModel::LondonPhaseInheritance
    };
    let result =
        crate::magnetic::magnetizability_geometry_gradient(&calculator, &generated, model)
            .map_err(to_py_err)?;
    let out = PyDict::new(py);
    let per_atom: Vec<Vec<Vec<Vec<f64>>>> = result
        .derivative
        .chunks(3)
        .map(|axes| axes.iter().map(tensor3x3).collect())
        .collect();
    out.set_item("derivative", per_atom)?;
    let isotropic: Vec<Vec<f64>> = result.isotropic.iter().map(|x| x.to_vec()).collect();
    out.set_item("isotropic", isotropic)?;
    out.set_item("translation_residual", result.translation_residual)?;
    out.set_item("stationarity_residual", result.stationarity_residual)?;
    out.set_item("solve_count", result.solve_count)?;
    out.set_item("model", format!("{:?}", result.model))?;
    out.set_item("reference", format!("{:?}", result.reference))?;
    out.set_item("route", result.route)?;
    set_solve_report(
        py,
        Some(&out),
        Some(result.converged),
        Some(result.max_cg_residual),
        &result.warnings,
    )?;
    Ok(out)
}

/// Analytic pure magnetic hypermagnetizability `X(B,B,B,B) = -d^4E/dB^4`.
/// Gaussian magnetic atomic units; restricted or collinear UHF. `cell` (bohr)
/// and `kpoints` select a periodic insulator, reported per primitive cell.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    tmag = true, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    solvent = None, solvent_params = None, cell = None, kpoints = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn hypermagnetizability<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    tmag: bool,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    solvent: Option<String>,
    solvent_params: Option<String>,
    cell: Option<PyReadonlyArray2<'py, f64>>,
    kpoints: Option<[usize; 3]>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = property_setup(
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
        Some("hypermagnetizability"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let mut options = with_nn_model("hypermagnetizability", nn_model.as_deref(), &molecule, options)?;

    let molecule = on_crystal(molecule, &mut options, cell.as_ref(), kpoints)?;
    let model = if tmag {
        crate::magnetic::MagneticModel::LondonPhasePlusTmag
    } else {
        crate::magnetic::MagneticModel::LondonPhaseInheritance
    };
    let (built, lines) = capture_solver_warnings(|| {
        let mut generated = calculator.generate_scf_state(&molecule, options.clone())?;
        crate::magnetic::hypermagnetizability(&mut generated, &options, model)
    });
    let result = built.map_err(to_py_err)?;
    let out = PyDict::new(py);
    let tensor: Vec<Vec<Vec<Vec<f64>>>> = result
        .tensor
        .iter()
        .map(|block| {
            block
                .iter()
                .map(|plane| plane.iter().map(|row| row.to_vec()).collect())
                .collect()
        })
        .collect();
    out.set_item("tensor", tensor)?;
    out.set_item("isotropic_average", result.isotropic_average)?;
    out.set_item("max_abs", result.max_abs)?;
    out.set_item("magnetizability", tensor3x3(&result.magnetizability))?;
    out.set_item("reconstruction_residual", result.reconstruction_residual)?;
    out.set_item("max_cg_residual", result.max_cg_residual)?;
    out.set_item("solve_count", result.solve_count)?;
    out.set_item("model", format!("{:?}", result.model))?;
    out.set_item("reference", format!("{:?}", result.reference))?;
    out.set_item("route", result.route)?;
    out.set_item("units", "Gaussian magnetic atomic units (Eh / B_au^4)")?;
    let mut warnings = result.warnings;
    warnings.extend(lines);
    set_solve_report(
        py,
        Some(&out),
        Some(result.converged),
        Some(result.max_cg_residual),
        &warnings,
    )?;
    Ok(out)
}

fn continuous_cd_dict<'py>(
    py: Python<'py>,
    curve: &crate::magnetic::ContinuousCdSpectrum,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("grid", PyArray1::from_vec(py, curve.grid.clone()))?;
    out.set_item(
        "rotatory_density",
        PyArray1::from_vec(py, curve.rotatory_density.clone()),
    )?;
    out.set_item(
        "delta_epsilon",
        PyArray1::from_vec(py, curve.delta_epsilon.clone()),
    )?;
    out.set_item("axis_unit", curve.axis.unit())?;
    out.set_item(
        "rotatory_density_unit",
        format!("10^-40 esu^2 cm^2 / {}", curve.axis.unit()),
    )?;
    out.set_item("delta_epsilon_unit", "L mol^-1 cm^-1")?;
    out.set_item("profile", curve.broadening.profile.name())?;
    out.set_item("fwhm", curve.broadening.fwhm)?;
    out.set_item("converged", curve.converged)?;
    out.set_item("warnings", curve.warnings.clone())?;
    out.set_item("convention", "unit-area rotatory-density profile; Delta_epsilon(x)=C*x*sum(R*g); wavelength is a companion coordinate, not density per nm")?;
    Ok(out)
}

/// Unit-area NMR lines from supplied shielding or chemical-shift positions.
/// Width is FWHM in ppm. Auto grid resolves narrow lines; coarse grids refuse.
#[pyfunction]
#[pyo3(signature = (positions_ppm, atomic_numbers, fwhm_ppm = 0.01, start = None, stop = None, points = None))]
fn nmr_spectrum<'py>(
    py: Python<'py>,
    positions_ppm: PyReadonlyArray1<'py, f64>,
    atomic_numbers: PyReadonlyArray1<'py, i64>,
    fwhm_ppm: f64,
    start: Option<f64>,
    stop: Option<f64>,
    points: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = positions_ppm.as_slice()?;
    let z = atomic_numbers.as_slice()?;
    if x.len() != z.len() || z.iter().any(|z| *z < 1 || *z > 118) {
        return Err(PyValueError::new_err(
            "NMR needs matching position/element arrays and atomic numbers 1..118",
        ));
    }
    let sticks: Vec<_> = x.iter().zip(z).map(|(x, z)| (*x, *z as u8)).collect();
    let curve = crate::magnetic::broaden_nmr(
        &sticks,
        &crate::magnetic::NmrSpectrumOptions {
            fwhm_ppm,
            start,
            stop,
            points,
        },
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("grid_ppm", PyArray1::from_vec(py, curve.grid_ppm.clone()))?;
    out.set_item("elements", pyo3::types::PyList::new(py, curve.elements)?)?;
    let rows: Vec<Vec<f64>> = (0..curve.grid_ppm.len())
        .map(|i| curve.intensity.iter().map(|c| c[i]).collect())
        .collect();
    out.set_item(
        "intensity",
        PyArray2::from_vec2(py, &rows).map_err(|e| PyValueError::new_err(e.to_string()))?,
    )?;
    out.set_item("fwhm_ppm", curve.fwhm_ppm)?;
    out.set_item("spacing_ppm", curve.spacing_ppm)?;
    out.set_item("profile", "lorentzian")?;
    out.set_item("intensity_unit", "computed nuclei / ppm")?;
    out.set_item("converged", py.None())?;
    out.set_item("warnings", Vec::<String>::new())?;
    Ok(out)
}

/// Broaden existing signed ECD sticks in eV, with a unit-area Gaussian or
/// Lorentzian. Rotatory strengths are in 10^-40 esu^2 cm^2. No electronic solve.
#[pyfunction]
#[pyo3(signature = (energies_ev, rotatory_cgs, fwhm = 0.4, start = 0.0, stop = 10.0, points = 2001, profile = "gaussian"))]
fn ecd_spectrum<'py>(
    py: Python<'py>,
    energies_ev: PyReadonlyArray1<'py, f64>,
    rotatory_cgs: PyReadonlyArray1<'py, f64>,
    fwhm: f64,
    start: f64,
    stop: f64,
    points: usize,
    profile: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let energies = energies_ev.as_slice()?;
    let strengths = rotatory_cgs.as_slice()?;
    if energies.len() != strengths.len() {
        return Err(PyValueError::new_err(
            "ECD energy and rotatory-strength arrays must have equal length",
        ));
    }
    let sticks: Vec<_> = energies
        .iter()
        .zip(strengths)
        .map(|(x, r)| (*x, *r))
        .collect();
    let options = crate::magnetic::CdBroadening {
        start,
        stop,
        points,
        fwhm,
        profile: crate::magnetic::CdLineShape::parse(profile).map_err(to_py_err)?,
    };
    let curve =
        crate::magnetic::broaden_cd(&sticks, crate::magnetic::CdAxis::ElectronVolt, &options)
            .map_err(to_py_err)?;
    let out = continuous_cd_dict(py, &curve)?;
    let wavelengths: Vec<f64> = curve
        .grid
        .iter()
        .map(|e| {
            if *e > 0.0 {
                crate::response::NM_PER_HARTREE * crate::response::HARTREE_TO_EV / e
            } else {
                f64::INFINITY
            }
        })
        .collect();
    out.set_item("wavelength_nm", PyArray1::from_vec(py, wavelengths))?;
    Ok(out)
}

/// Analytic harmonic VCD and a continuous signed spectrum. Positions and
/// origin are in bohr; the grid and FWHM are in cm^-1. No FD production route.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None, origin = None,
    fwhm = 10.0, start = 0.0, stop = 4000.0, points = 2001, profile = "lorentzian",
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn vcd<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    origin: Option<[f64; 3]>,
    fwhm: f64,
    start: f64,
    stop: f64,
    points: usize,
    profile: &str,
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
    let broadening = crate::magnetic::CdBroadening {
        start,
        stop,
        points,
        fwhm,
        profile: crate::magnetic::CdLineShape::parse(profile).map_err(to_py_err)?,
    };
    broadening.validate().map_err(to_py_err)?;
    let (calculator, molecule, options) = property_setup(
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
        None,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let (built, lines) = capture_solver_warnings(|| {
        crate::magnetic::vibrational_circular_dichroism(
            &calculator,
            &molecule,
            &options,
            &crate::magnetic::VcdOptions { origin },
        )
    });
    let result = built.map_err(to_py_err)?;
    let curve = crate::magnetic::broaden_vcd(&result, &broadening).map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item(
        "frequencies_cm",
        PyArray1::from_vec(py, result.modes.iter().map(|m| m.frequency_cm).collect()),
    )?;
    out.set_item(
        "rigid_body",
        result
            .modes
            .iter()
            .map(|m| m.rigid_body)
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "displacements",
        result
            .modes
            .iter()
            .map(|m| m.displacement.clone())
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "ir_intensities_km_mol",
        PyArray1::from_vec(
            py,
            result.modes.iter().map(|m| m.ir_intensity_km_mol).collect(),
        ),
    )?;
    out.set_item(
        "rotatory_strength",
        result
            .modes
            .iter()
            .map(|m| m.rotatory_strength)
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "rotatory_strength_cgs_1e44",
        result
            .modes
            .iter()
            .map(|m| m.rotatory_strength_cgs_1e44)
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "electric_transition",
        result
            .modes
            .iter()
            .map(|m| m.electric_transition)
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "magnetic_transition_imag",
        result
            .modes
            .iter()
            .map(|m| m.magnetic_transition_imag)
            .collect::<Vec<_>>(),
    )?;
    let matrix = |rows: &[[f64; 3]]| {
        let rows: Vec<Vec<f64>> = rows.iter().map(|r| r.to_vec()).collect();
        PyArray2::from_vec2(py, &rows).map_err(|e| PyValueError::new_err(e.to_string()))
    };
    out.set_item("apt", matrix(&result.apt)?)?;
    out.set_item("aat", matrix(&result.aat)?)?;
    out.set_item("aat_electronic", matrix(&result.aat_electronic)?)?;
    out.set_item("aat_nuclear", matrix(&result.aat_nuclear)?)?;
    out.set_item("origin", result.origin)?;
    out.set_item("unrestricted", result.unrestricted)?;
    out.set_item("hessian_antisymmetry", result.hessian_antisymmetry)?;
    out.set_item("geometry_response_solved", result.geometry_response_solved)?;
    out.set_item("geometry_response_reused", result.geometry_response_reused)?;
    out.set_item("magnetic_solve_count", result.magnetic_solve_count)?;
    out.set_item("aat_unit", "Gaussian magnetic atomic units (includes 1/c)")?;
    out.set_item(
        "rotatory_strength_unit",
        "(e a0)^2, Gaussian magnetic moment",
    )?;
    out.set_item("spectrum", continuous_cd_dict(py, &curve)?)?;
    let mut warnings = result.warnings;
    warnings.extend(lines);
    set_solve_report(
        py,
        Some(&out),
        Some(result.converged),
        Some(result.max_residual),
        &warnings,
    )?;
    Ok(out)
}

/// The Cotton–Mouton hypermagnetizability `eta(B,B,F,F) = -d^4E/dB dB dF dF`
/// in atomic units (design section 13, theory section 33; the Cotton-Mouton hypermagnetizability, landed
///), with the identities that certify it returned beside the
/// numbers rather than asserted out of sight.
///
/// Returns a dict: `eta` (3, 3, 3, 3 nested lists, `[B_a][B_b][F_c][F_d]`),
/// `anisotropy` (`(1/15) sum(3 eta_abab - eta_aabb)`, what a Cotton-Mouton
/// experiment measures), `pairing_asymmetry` (theory 6.4 (ii), the one
/// identity that tests the metric-carrying pairing functional as a whole),
/// `index_symmetry_magnetic` / `index_symmetry_field` (the assembly is not
/// symmetric row by row, so these measure its signs), and
/// `charge_chain_nonlinearity` (the exchange charge chain's affinity in the
/// shell charges, on which its exact two-point terms rest). All MEASURED,
/// none imposed. `converged` / `warnings` through the usual solve report.
///
/// `tmag=False` selects the pure phase-inheritance model; the default adds
/// the declared `T^mag` extension, exactly as `magnetizability` does.
///
/// `uhf` defaults to `0` — a CLOSED SHELL — like every other molecular entry
/// point here; a collinear open shell (`uhf > 0`) is assembled per spin
/// channel (open-shell Cotton-Mouton, landed). It used to default to `1`, which
/// made `cotton_mouton(numbers, positions, keep_degenerate_state)` and `GxTB.get_cotton_mouton`
/// describe different systems.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None, tmag = true,
    temperature = None, response_max_iterations = None, response_tolerance = None, response_accept_residual = None, response_divergence_factor = None, response_min_denominator = None, response_preconditioner_floor = None,
    efield = None, scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None,
    cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
fn cotton_mouton<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    tmag: bool,
    temperature: Option<f64>,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    response_accept_residual: Option<f64>,
    response_divergence_factor: Option<f64>,
    response_min_denominator: Option<f64>,
    response_preconditioner_floor: Option<f64>,
    efield: Option<[f64; 3]>,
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
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::magnetic::MagneticModel;
    if let Some(kelvin) = temperature {
        if !(kelvin.is_finite() && kelvin > 0.0) {
            return Err(PyValueError::new_err(format!(
                "cotton_mouton: the temperature of the Langevin term must be finite and \
                 positive, got {kelvin} K"
            )));
        }
    }
    let (calculator, molecule, options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("cotton_mouton"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let options = with_nn_model("cotton_mouton", nn_model.as_deref(), &molecule, options)?;
    let model = if tmag {
        MagneticModel::LondonPhasePlusTmag
    } else {
        MagneticModel::LondonPhaseInheritance
    };
    let config = response_solver_config(ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: response_accept_residual,
        divergence_factor: response_divergence_factor,
        min_denominator: response_min_denominator,
        preconditioner_floor: response_preconditioner_floor,
    })?;
    let (built, lines) = capture_solver_warnings(|| {
        let mut generated = calculator.generate_scf_state(&molecule, options.clone())?;
        match temperature {
            Some(kelvin) => {
                let constant = crate::magnetic::cotton_mouton_constant(
                    &mut generated,
                    &options,
                    model,
                    &config,
                    kelvin,
                )?;
                Ok((constant.hypermagnetizability.clone(), Some(constant)))
            }
            None => Ok((
                crate::magnetic::cotton_mouton_hypermagnetizability(
                    &mut generated,
                    &options,
                    model,
                    &config,
                )?,
                None,
            )),
        }
    });
    let (cm, constant): (
        crate::magnetic::CottonMouton,
        Option<crate::magnetic::CottonMoutonConstant>,
    ) = built.map_err(to_py_err)?;
    let out = PyDict::new(py);
    let eta: Vec<Vec<Vec<Vec<f64>>>> = cm
        .eta
        .iter()
        .map(|block| {
            block
                .iter()
                .map(|plane| plane.iter().map(|row| row.to_vec()).collect())
                .collect()
        })
        .collect();
    out.set_item("eta", eta)?;
    out.set_item("anisotropy", cm.anisotropy)?;
    out.set_item("pairing_asymmetry", cm.pairing_asymmetry)?;
    out.set_item("index_symmetry_magnetic", cm.index_symmetry_magnetic)?;
    out.set_item("index_symmetry_field", cm.index_symmetry_field)?;
    out.set_item("charge_chain_nonlinearity", cm.charge_chain_nonlinearity)?;
    out.set_item("messages", Vec::<String>::new())?;
    let nested = |t: &[[f64; 3]; 3]| -> Vec<Vec<f64>> { t.iter().map(|r| r.to_vec()).collect() };
    let mut warnings = cm.warnings.clone();
    let mut max_residual = cm.max_residual;
    let mut converged = cm.converged;
    match constant {
        Some(constant) => {
            let scalar = PyDict::new(py);
            scalar.set_item("temperature", constant.temperature_kelvin)?;
            scalar.set_item("kt", constant.kt)?;
            scalar.set_item("delta_eta", constant.delta_eta)?;
            scalar.set_item("delta_alpha_chi", constant.delta_alpha_chi)?;
            scalar.set_item("langevin", constant.langevin)?;
            scalar.set_item("bracket", constant.bracket)?;
            scalar.set_item("molar_constant_cgs", constant.molar_constant_cgs)?;
            scalar.set_item(
                "eta_au_to_cm3_per_gauss2",
                crate::magnetic::ETA_AU_TO_CM3_PER_GAUSS2,
            )?;
            scalar.set_item("polarizability", nested(&constant.polarizability))?;
            scalar.set_item("magnetizability", nested(&constant.magnetizability))?;
            out.set_item("constant", scalar)?;
            for line in &constant.warnings {
                if !warnings.contains(line) {
                    warnings.push(line.clone());
                }
            }
            max_residual = constant.max_residual;
            converged &= constant.converged;
        }
        None => out.set_item("constant", py.None())?,
    }
    let warnings = merge_warnings(&warnings, lines);
    set_solve_report(py, Some(&out), Some(converged), Some(max_residual), &warnings)?;
    Ok(out)
}

/// `"S<k>"` / `"T<k>"` (0-based within the channel: S0 is the lowest
/// singlet, T0 the lowest triplet) as `(channel, root)`.
fn parse_mrsf_state(label: &str) -> PyResult<(crate::response::mrsf::tda::MrsfChannel, usize)> {
    crate::response::mrsf::tda::parse_mrsf_state(label).map_err(to_py_err)
}

/// MRSF-TDA on the ROKS triplet (theory §31; MRSF-TDA, MRSF transition dipoles, the MRSF gradient, the ROKS/MRSF Hessians):
/// singlet and triplet states with <S^2>, the dominant configurations, omega
/// with and without the antisymmetric exchange, oscillator strengths S0 ->
/// Sn, and optionally the analytic nuclear gradient and the analytic Hessian
/// of one state each.
///
///   n_states       -- roots per channel
///   kernel         -- "covariant" (default; exact Goldstone identity) or
///                     "exchange"
///   coupling       -- "mrsf" (default; the published MRSF) or "ci" (the
///                     union-space CI coupling, sqrt(2) on the O->O rows)
///   gradient_state -- None, or "S<k>" / "T<k>" (0-based within the
///                     channel; S0 is the lowest singlet)
///   hessian_state  -- None, or a state label as above: its analytic
///                     Hessian (theory §31.10)
///
/// The reference is the M_s = 1 ROKS TRIPLET of the input's
/// electron count: uhf = 0 (the default) gives a SINGLET input (closed shell
/// or not; its ground state is S0), uhf = 2 the triplet itself, and both run
/// on the same triplet; an odd electron count (a doublet or quartet) is
/// outside MRSF and refused. `efield`, ALPB (`solvent`) and CPCM-X (`cpcmx`)
/// act on the reference and its derivatives; `cell` runs the states at Γ. A
/// k mesh (use a supercell), divide and conquer, etemp > 0, NN shifts and
/// quintets are typed refusals; the Hessian also refuses a root within 1e-6 Eh of another root of its channel.
///
/// Returns a dict with: reference_energy_electronic, input_multiplicity (1
/// or 3), reference_multiplicity (3), channel (list of
/// "singlet"/"triplet"), root, omega (n,) Eh, omega_ev (n,),
/// energy_electronic (n,), spin_squared (n,), oscillator_strength (list,
/// None for S0 and triplets), transition_dipole (list of 3-lists or None),
/// omega_without_antisymmetric_exchange (n,), goldstone (None or
/// (residual, scale)), converged, messages, gradient (None, or {state,
/// energy (total Eh), omega, gradient (N, 3) Eh/bohr, reference_gradient,
/// z_iterations, z_residual, gap}), and hessian (None, or {state, energy,
/// omega, hessian (3N, 3N) Eh/bohr^2, reference_hessian, excitation_hessian,
/// gradient (N, 3), asymmetry, gap, amplitude_residual,
/// omega_gradient_mismatch, reference_route_mismatch, kernel_frame_mismatch,
/// warnings}; the matrix as computed, not symmetrized).
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None, n_states = 3,
    kernel = None, coupling = None, gradient_state = None, tolerance = None,
    hessian_state = None, *, cell = None, pbc = None, efield = None, scf_max_cycles = None,
    scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None, mixer = None,
    solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn mrsf<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    n_states: usize,
    kernel: Option<String>,
    coupling: Option<String>,
    gradient_state: Option<String>,
    tolerance: Option<f64>,
    hessian_state: Option<String>,
    cell: Option<PyReadonlyArray2<'py, f64>>,
    pbc: Option<[bool; 3]>,
    efield: Option<[f64; 3]>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    solvent: Option<String>,
    solvent_params: Option<String>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::response::mrsf::tda::{
        MrsfChannel, MrsfRequest, parse_mrsf_coupling, parse_mrsf_kernel,
    };
    // uhf = 0 (a singlet, run on the triplet of the same electron count) or
    // 2 (the triplet itself): the library maps the singlet (theory §31.1).
    if cell.is_none() && pbc.is_some() {
        return Err(PyValueError::new_err("mrsf: pbc= requires cell="));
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
        None,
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
    if let Some(cell) = cell.as_ref() {
        let periodicity =
            crate::molecule::Periodicity::new(pbc.unwrap_or([true; 3])).map_err(to_py_err)?;
        molecule = molecule.with_cell(lattice_from_array_with_periodicity(cell, periodicity)?);
    }
    let mut request = MrsfRequest {
        n_states,
        ..MrsfRequest::default()
    };
    if let Some(kernel) = kernel.as_deref() {
        request.kernel = parse_mrsf_kernel(kernel).map_err(to_py_err)?;
    }
    if let Some(coupling) = coupling.as_deref() {
        request.coupling = parse_mrsf_coupling(coupling).map_err(to_py_err)?;
    }
    if let Some(tolerance) = tolerance {
        request.tolerance = tolerance;
    }
    let target = gradient_state
        .as_deref()
        .map(parse_mrsf_state)
        .transpose()?;
    let hessian_target = hessian_state.as_deref().map(parse_mrsf_state).transpose()?;
    let report =
        crate::response::mrsf::tda::mrsf_states(&calculator, &molecule, &options, &request)
            .map_err(to_py_err)?;
    let gradient = match target {
        Some((channel, root)) => {
            let mut gradient_request = crate::response::mrsf::gradient::MrsfGradientRequest {
                channel,
                root,
                ..Default::default()
            };
            gradient_request.base.kernel = request.kernel;
            gradient_request.base.coupling = request.coupling;
            Some(
                crate::response::mrsf::gradient::mrsf_gradient(
                    &calculator,
                    &molecule,
                    &options,
                    &gradient_request,
                )
                .map_err(to_py_err)?,
            )
        }
        None => None,
    };
    let hessian = match hessian_target {
        Some((channel, root)) => {
            let mut hessian_request = crate::response::mrsf::gradient::MrsfGradientRequest {
                channel,
                root,
                ..Default::default()
            };
            hessian_request.base.kernel = request.kernel;
            hessian_request.base.coupling = request.coupling;
            Some(
                crate::response::mrsf::hessian::mrsf_hessian(
                    &calculator,
                    &molecule,
                    &options,
                    &hessian_request,
                )
                .map_err(to_py_err)?,
            )
        }
        None => None,
    };
    let out = PyDict::new(py);
    out.set_item(
        "reference_energy_electronic",
        report.reference.energy_electronic,
    )?;
    out.set_item("input_multiplicity", report.input_multiplicity)?;
    out.set_item("reference_multiplicity", 3u8)?;
    let channel_name = |channel: MrsfChannel| match channel {
        MrsfChannel::Singlet => "singlet",
        MrsfChannel::Triplet => "triplet",
    };
    let channels = pyo3::types::PyList::empty(py);
    let dipoles = pyo3::types::PyList::empty(py);
    let strengths = pyo3::types::PyList::empty(py);
    for state in &report.states {
        channels.append(channel_name(state.channel))?;
        match state.transition_dipole {
            Some(mu) => dipoles.append(mu.to_vec())?,
            None => dipoles.append(py.None())?,
        }
        match state.oscillator_strength {
            Some(f) => strengths.append(f)?,
            None => strengths.append(py.None())?,
        }
    }
    let column = |f: &dyn Fn(&crate::response::mrsf::tda::MrsfState) -> f64| -> Vec<f64> {
        report.states.iter().map(f).collect()
    };
    out.set_item("channel", channels)?;
    out.set_item(
        "root",
        report.states.iter().map(|s| s.root).collect::<Vec<usize>>(),
    )?;
    out.set_item("omega", PyArray1::from_vec(py, column(&|s| s.omega)))?;
    out.set_item(
        "omega_ev",
        PyArray1::from_vec(py, column(&|s| s.omega * crate::response::HARTREE_TO_EV)),
    )?;
    out.set_item(
        "energy_electronic",
        PyArray1::from_vec(py, column(&|s| s.energy_electronic)),
    )?;
    out.set_item(
        "spin_squared",
        PyArray1::from_vec(py, column(&|s| s.spin_squared)),
    )?;
    out.set_item(
        "omega_without_antisymmetric_exchange",
        PyArray1::from_vec(py, column(&|s| s.omega_without_antisymmetric_exchange)),
    )?;
    out.set_item("oscillator_strength", strengths)?;
    out.set_item("transition_dipole", dipoles)?;
    match report.goldstone {
        Some(goldstone) => out.set_item("goldstone", goldstone)?,
        None => out.set_item("goldstone", py.None())?,
    }
    out.set_item("converged", report.converged)?;
    out.set_item("messages", report.messages.clone())?;
    match gradient {
        Some(result) => {
            let entry = PyDict::new(py);
            entry.set_item(
                "state",
                format!(
                    "{}{}",
                    match result.channel {
                        MrsfChannel::Singlet => "S",
                        MrsfChannel::Triplet => "T",
                    },
                    result.root
                ),
            )?;
            entry.set_item("energy", result.energy_total)?;
            entry.set_item("omega", result.omega)?;
            let rows: Vec<Vec<f64>> = result.gradient.iter().map(|g| g.to_vec()).collect();
            entry.set_item(
                "gradient",
                PyArray2::from_vec2(py, &rows)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?,
            )?;
            let rows: Vec<Vec<f64>> = result
                .reference_gradient
                .iter()
                .map(|g| g.to_vec())
                .collect();
            entry.set_item(
                "reference_gradient",
                PyArray2::from_vec2(py, &rows)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?,
            )?;
            entry.set_item("z_iterations", result.z_iterations)?;
            entry.set_item("z_residual", result.z_residual)?;
            entry.set_item("gap", result.gap)?;
            out.set_item("gradient", entry)?;
        }
        None => out.set_item("gradient", py.None())?,
    }
    match hessian {
        Some(result) => {
            let square = |m: &crate::matrix::Matrix| -> PyResult<Bound<'py, PyArray2<f64>>> {
                let rows: Vec<Vec<f64>> = (0..m.nrows())
                    .map(|a| (0..m.ncols()).map(|b| m[(a, b)]).collect())
                    .collect();
                PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))
            };
            let entry = PyDict::new(py);
            entry.set_item(
                "state",
                format!(
                    "{}{}",
                    match result.channel {
                        MrsfChannel::Singlet => "S",
                        MrsfChannel::Triplet => "T",
                    },
                    result.root
                ),
            )?;
            entry.set_item("energy", result.energy_total)?;
            entry.set_item("omega", result.omega)?;
            entry.set_item("hessian", square(&result.matrix)?)?;
            entry.set_item("reference_hessian", square(&result.reference)?)?;
            entry.set_item("excitation_hessian", square(&result.excitation)?)?;
            let rows: Vec<Vec<f64>> = result.gradient.iter().map(|g| g.to_vec()).collect();
            entry.set_item(
                "gradient",
                PyArray2::from_vec2(py, &rows)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?,
            )?;
            entry.set_item("asymmetry", result.asymmetry)?;
            entry.set_item("gap", result.gap)?;
            entry.set_item("amplitude_residual", result.amplitude_residual)?;
            entry.set_item("omega_gradient_mismatch", result.omega_gradient_mismatch)?;
            entry.set_item("reference_route_mismatch", result.reference_route_mismatch)?;
            entry.set_item("kernel_frame_mismatch", result.kernel_frame_mismatch)?;
            entry.set_item("warnings", result.warnings.clone())?;
            out.set_item("hessian", entry)?;
        }
        None => out.set_item("hessian", py.None())?,
    }
    Ok(out)
}

/// Isotropic Faraday coefficients with spin conservation, for a molecule or,
/// with `cell` (bohr) and `kpoints`, per primitive cell of an insulator.
/// Returns complete TDA or RPA bands, with a fixed collinear spin population.
#[pyfunction]
#[pyo3(signature = (numbers, positions, n_states = 5, charge = 0, uhf = 0, params = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None,
    mixer = None, etemp = None, solvent = None, solvent_params = None,
    method = None, tolerance = 1e-6, efield = None, unrestricted = false,
    cell = None, kpoints = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn mcd<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    n_states: usize,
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
    method: Option<String>,
    tolerance: f64,
    efield: Option<[f64; 3]>,
    unrestricted: bool,
    cell: Option<PyReadonlyArray2<'py, f64>>,
    kpoints: Option<[usize; 3]>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    if uhf == u8::MAX {
        return Err(PyValueError::new_err("uhf+1 must fit the spin multiplicity"));
    }
    let method = match method.as_deref() {
        None | Some("tda") => crate::TdMethod::Tda,
        Some("rpa") => crate::TdMethod::Rpa,
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "mcd: method must be \"tda\" or \"rpa\", got {other:?}"
            )));
        }
    };
    let (calculator, molecule, options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("mcd"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let mut options = with_nn_model("mcd", nn_model.as_deref(), &molecule, options)?;

    let molecule = on_crystal(molecule, &mut options, cell.as_ref(), kpoints)?;
    options.force_unrestricted = unrestricted;
    let td = crate::TdOptions {
        n_states,
        method,
        tolerance,
        ..Default::default()
    };
    let (solved, lines) = capture_solver_warnings(|| {
        crate::magnetic::faraday_terms_with_options(&calculator, &molecule, &options, &td)
    });
    let spectrum = solved.map_err(to_py_err)?;
    let mut states = Vec::with_capacity(spectrum.states.len());
    for band in &spectrum.states {
        let entry = PyDict::new(py);
        entry.set_item("omega", band.omega)?;
        entry.set_item("degeneracy", band.degeneracy)?;
        entry.set_item("faraday_a", band.faraday_a)?;
        entry.set_item("faraday_b", band.faraday_b)?;
        entry.set_item("faraday_c", band.faraday_c)?;
        states.push(entry);
    }
    let result = PyDict::new(py);
    result.set_item("states", states)?;
    set_solve_report(
        py,
        Some(&result),
        Some(spectrum.converged),
        Some(spectrum.max_residual),
        &merge_warnings(&spectrum.warnings, lines),
    )?;
    Ok(result)
}

/// Length-gauge ECD from the London spin-conserving RPA or TDA, for a molecule
/// or, with `cell` (bohr) and `kpoints`, per primitive cell of an insulator.
#[pyfunction]
#[pyo3(signature = (numbers, positions, n_states = 5, method = None, charge = 0, uhf = 0,
    params = None, scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None,
    tolerance = 1e-6, efield = None, unrestricted = false, phase_model = "pair-midpoint",
    cell = None, kpoints = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
fn td_ecd_giao<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    n_states: usize,
    method: Option<String>,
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
    tolerance: f64,
    efield: Option<[f64; 3]>,
    unrestricted: bool,
    phase_model: &str,
    cell: Option<PyReadonlyArray2<'py, f64>>,
    kpoints: Option<[usize; 3]>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::magnetic::field::LondonPhaseModel;
    use crate::response::{TdMethod, TdOptions, TdSpin};
    use pyo3::types::PyList;
    if uhf == u8::MAX {
        return Err(PyValueError::new_err("uhf+1 must fit the spin multiplicity"));
    }
    let phase = match phase_model {
        "pair-midpoint" => LondonPhaseModel::PairMidpoint,
        "full-operator" => LondonPhaseModel::FullOperator,
        other => {
            return Err(PyValueError::new_err(format!(
                "td_ecd_giao: phase_model must be \"pair-midpoint\" or \"full-operator\", got {other:?}"
            )));
        }
    };
    let method = match method.as_deref() {
        None | Some("rpa") => TdMethod::Rpa,
        Some("tda") => TdMethod::Tda,
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "td_ecd_giao: method must be \"rpa\" or \"tda\", got {other:?}"
            )));
        }
    };
    let td = TdOptions {
        n_states,
        method,
        spin: TdSpin::Singlet,
        tolerance,
        ..Default::default()
    };
    let (calculator, molecule, scf) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("td_ecd_giao"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let mut scf = with_nn_model("td_ecd_giao", nn_model.as_deref(), &molecule, scf)?;
    let molecule = on_crystal(molecule, &mut scf, cell.as_ref(), kpoints)?;
    scf.force_unrestricted = unrestricted;
    let (solution, warnings) = capture_solver_warnings(|| {
        crate::magnetic::td_ecd_giao_with_phase(&calculator, &molecule, &scf, &td, phase)
    });
    let solution = solution.map_err(to_py_err)?;
    let out = PyDict::new(py);
    let states = PyList::empty(py);
    for line in &solution.states {
        let data = PyDict::new(py);
        data.set_item("omega", line.omega)?;
        data.set_item("omega_ev", line.omega_ev)?;
        data.set_item("oscillator_strength", line.oscillator_strength)?;
        data.set_item("electric_dipole", line.electric_dipole)?;
        data.set_item("magnetic_vertex", line.magnetic_vertex)?;
        data.set_item("rotatory_length_giao", line.rotatory_length_giao)?;
        data.set_item("rotatory_length_giao_cgs", line.rotatory_length_giao_cgs)?;
        data.set_item("rotatory_derivative", line.rotatory_derivative)?;
        states.append(data)?;
    }
    out.set_item("states", states)?;
    out.set_item("excitation_space_dim", solution.excitation_space_dim)?;
    out.set_item("reference", solution.reference)?;
    out.set_item("phase_model", solution.phase_model)?;
    set_solve_report(
        py, Some(&out), Some(solution.converged), Some(solution.max_residual),
        &merge_warnings(&solution.warnings, warnings),
    )?;
    Ok(out)
}

/// Spin-orbit coupling IN the spinor Fock (spin-orbit coupling in the spinor Fock, design section 8.7 /
/// 9.3): `H_SO = sum_A sum_l zeta(Z_A, l) L.S` on the AO x spin basis, carried
/// by the spinor SCF as a constant operator. The spin-orbit energy is
/// `E_el(zeta) - E_el(0)` on ONE code path (a zero-zeta spinor SCF is the
/// reference, not the restricted or unrestricted production energy).
///
/// `zeta` is a REQUIRED input and has no default: either a dict
/// `{(Z, l): zeta_Eh}` with a `provenance` string (the source, the method it
/// was fitted for and the basis), or `model="unscreened-hydrogenic"` selected
/// BY NAME (it says out loud that its magnitudes are badly too large and only
/// the ordering is meaningful). A missing `(Z, l)` for a shell that is present
/// raises `NotImplementedError` per element (the angular spin-orbit operator) -- never a silent
/// zero. Giving both `zeta` and `model`, or neither, is a `ValueError` before
/// any SCF.
///
/// Molecular, or a Gamma-point cell; a k-point stack raises
/// `NotImplementedError` (k-point spin-orbit coupling), a smeared reference is refused.
///
/// Returns a dict: `energy_shift`, `first_order` (exactly 0 for a real
/// collinear reference), `relaxation`, `expectation` (`<H_SO>` at the
/// converged spinor density), `energy_reference`, `energy_with_soc`
/// (electronic, Hartree), `orbital_energies`, `orbital_energies_reference`
/// (the 2n spinor levels, ascending), `magnetization` (per shell, [x, y, z]),
/// `shells` (one dict per l >= 1 shell: atom, atomic_number, l, ao_offset,
/// zeta), `zeta_provenance`, `zeta_limitation`, `hermiticity_residual`,
/// `max_abs`, `cycles`, `cycles_reference`, `messages`, plus the design §2.2
/// report (`converged`, `max_residual`, `warnings`).
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    zeta = None, provenance = None, model = None, efield = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None,
    solvent_params = None, cpcmx = None, cpcmx_mode = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn spin_orbit<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    zeta: Option<std::collections::BTreeMap<(usize, usize), f64>>,
    provenance: Option<String>,
    model: Option<String>,
    efield: Option<[f64; 3]>,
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
    // The zeta source, resolved BEFORE the SCF and by the same rule the CLI
    // applies: exactly one of a table and a model.
    let zeta_model = zeta_model_from_python("spin_orbit", zeta, provenance, model)?;
    let (calculator, molecule, options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("spin_orbit"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let (solved, lines) = capture_solver_warnings(|| {
        let mut generated = calculator.generate_scf_state(&molecule, options.clone())?;
        crate::spin::spin_orbit_scf(
            &mut generated,
            &zeta_model,
            &crate::spin::SpinOrbitScfOptions::default(),
        )
    });
    let report = solved.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("energy_shift", report.energy_shift)?;
    out.set_item("first_order", report.first_order)?;
    out.set_item("relaxation", report.relaxation)?;
    out.set_item("expectation", report.expectation)?;
    out.set_item("energy_reference", report.reference.energy_electronic)?;
    out.set_item("energy_with_soc", report.result.energy_electronic)?;
    out.set_item("orbital_energies", report.result.orbital_energies.clone())?;
    out.set_item(
        "orbital_energies_reference",
        report.reference.orbital_energies.clone(),
    )?;
    let magnetization: Vec<Vec<f64>> = report
        .result
        .magnetization
        .iter()
        .map(|m| m.to_vec())
        .collect();
    out.set_item("magnetization", magnetization)?;
    let shells = pyo3::types::PyList::empty(py);
    for shell in &report.operator.shells {
        let entry = PyDict::new(py);
        entry.set_item("atom", shell.atom)?;
        entry.set_item("atomic_number", shell.atomic_number)?;
        entry.set_item("l", shell.l)?;
        entry.set_item("ao_offset", shell.ao_offset)?;
        entry.set_item("zeta", shell.zeta)?;
        shells.append(entry)?;
    }
    out.set_item("shells", shells)?;
    out.set_item("zeta_provenance", report.operator.parameters.provenance())?;
    out.set_item("zeta_limitation", report.operator.parameters.limitation())?;
    out.set_item("hermiticity_residual", report.operator.hermiticity_residual)?;
    out.set_item("max_abs", report.operator.max_abs)?;
    out.set_item("cycles", report.result.cycles)?;
    out.set_item("cycles_reference", report.reference.cycles)?;
    out.set_item("messages", Vec::<String>::new())?;
    let warnings = merge_warnings(&report.warnings, lines);
    set_solve_report(py, Some(&out), Some(report.converged), None, &warnings)?;
    Ok(out)
}

/// The electronic g-tensor (the g-tensor): `g = g_e 1 + Δg`,
/// `Δg_lk = E^(B_l, λ_k)/(μ_B S)` — the COUPLED orbital-Zeeman / spin–orbit
/// cross term of a collinear open-shell reference, by 2n+1 one contraction
/// of the per-spin London first-order density of the magnetizability with
/// `Im(ζ L_k / 2)` of `H_SO`. This route is first order in `ζ`. NOT included: the
/// relativistic mass and diamagnetic gauge corrections. `zeta` is REQUIRED
/// as for `spin_orbit`; a closed shell raises `ValueError` (there is no spin
/// to define `g` on).
/// For a molecular doublet with a degenerate frontier manifold, the alternate
/// frozen active-space route diagonalizes SOC and projects the Zeeman operator
/// onto the lowest isolated Kramers pair. It supports one active electron or
/// hole. Its `g` is a symmetric positive splitting tensor; magnetizability is
/// unavailable (NaN). `method`, `manifold_dimension` and `manifold_gap` identify
/// the route and its separation from higher SOC states.
///
/// Returns a dict: `g`, `delta_g` (3 × 3; row = field, column = spin axis),
/// `delta_g_isotropic`, `principal` (sqrt of the eigenvalues of `g gᵀ`),
/// `asymmetry` (MEASURED), `spin`, `alpha_electrons`, `beta_electrons`,
/// `magnetizability` (from the same solve), `shells`, `zeta_provenance`,
/// `zeta_limitation`, `magnetic_model`, `messages`, plus the design §2.2
/// report.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None, zeta = None,
    provenance = None, model = None, tmag = true, scf_max_cycles = None,
    scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None, mixer = None,
    etemp = None, solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn g_tensor<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    zeta: Option<std::collections::BTreeMap<(usize, usize), f64>>,
    provenance: Option<String>,
    model: Option<String>,
    tmag: bool,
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
    use crate::magnetic::MagneticModel;
    let zeta_model = zeta_model_from_python("g_tensor", zeta, provenance, model)?;
    let magnetic_model = if tmag {
        MagneticModel::LondonPhasePlusTmag
    } else {
        MagneticModel::LondonPhaseInheritance
    };
    let (calculator, molecule, options) = property_setup(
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
        Some("g_tensor"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let (solved, lines) = capture_solver_warnings(|| {
        let generated = calculator.generate_scf_state(&molecule, options.clone())?;
        crate::spin::g_tensor(
            &generated,
            &options,
            &zeta_model,
            magnetic_model,
            &crate::response::ResponseSolverConfig::default(),
        )
    });
    let tensor = solved.map_err(to_py_err)?;
    let out = PyDict::new(py);
    let nested = |t: &[[f64; 3]; 3]| -> Vec<Vec<f64>> { t.iter().map(|r| r.to_vec()).collect() };
    out.set_item("g", nested(&tensor.g))?;
    out.set_item("method", tensor.method)?;
    out.set_item("manifold_dimension", tensor.manifold_dimension)?;
    out.set_item("manifold_gap", tensor.manifold_gap)?;
    out.set_item("delta_g", nested(&tensor.delta_g))?;
    out.set_item("delta_g_isotropic", tensor.delta_g_isotropic)?;
    out.set_item("principal", tensor.principal.to_vec())?;
    out.set_item("asymmetry", tensor.asymmetry)?;
    out.set_item("spin", tensor.spin)?;
    out.set_item("alpha_electrons", tensor.alpha_electrons)?;
    out.set_item("beta_electrons", tensor.beta_electrons)?;
    out.set_item("magnetizability", nested(&tensor.magnetizability))?;
    let shells = pyo3::types::PyList::empty(py);
    for shell in &tensor.operator.shells {
        let entry = PyDict::new(py);
        entry.set_item("atom", shell.atom)?;
        entry.set_item("atomic_number", shell.atomic_number)?;
        entry.set_item("l", shell.l)?;
        entry.set_item("ao_offset", shell.ao_offset)?;
        entry.set_item("zeta", shell.zeta)?;
        shells.append(entry)?;
    }
    out.set_item("shells", shells)?;
    out.set_item("zeta_provenance", tensor.operator.parameters.provenance())?;
    out.set_item("zeta_limitation", tensor.operator.parameters.limitation())?;
    out.set_item("magnetic_model", tensor.magnetic_model.declaration())?;
    out.set_item("messages", Vec::<String>::new())?;
    let warnings = merge_warnings(&tensor.warnings, lines);
    set_solve_report(py, Some(&out), Some(tensor.converged), None, &warnings)?;
    Ok(out)
}

/// The linear magnetoelectric response (the magnetoelectric response):
/// `α^{ME}_{ab,k} = ∂μ_a/∂B_b = −E^{(F_a, B_b, λ_k)}` — the electric dipole a
/// magnetic field induces on a collinear open-shell reference, to first order
/// in the spin–orbit coupling; by 2n+1 one contraction of the per-spin MIXED
/// magnetic × electric second-order density of the open-shell Cotton–Mouton
/// assembly (open-shell Cotton-Mouton) with `Im(ζ L_k / 2)` of `H_SO`. EXACTLY linear in
/// `ζ`; a centrosymmetric radical gives a structural zero. NOT included: the
/// relativistic mass and diamagnetic gauge corrections and every nuclear
/// contribution. `zeta` is REQUIRED as for `spin_orbit`; a closed shell
/// raises `ValueError` (no spin, so no first-order-in-`ζ` cross term).
///
/// Returns a dict: `tensor` (3 × 3 × 3, `[F axis][B axis][spin axis]`),
/// `along_spin_axis` (3 × 3, the `k = z` slice), `scale`, `spin`,
/// `alpha_electrons`, `beta_electrons`, `multiplier_form_gap`,
/// `energy_weighted_gap` (the mixed pairs' identities, MEASURED), `shells`,
/// `zeta_provenance`, `zeta_limitation`, `magnetic_model`, `messages`, plus
/// the design §2.2 report.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None, zeta = None,
    provenance = None, model = None, tmag = true, scf_max_cycles = None,
    scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None, mixer = None,
    etemp = None, solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn magnetoelectric<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    zeta: Option<std::collections::BTreeMap<(usize, usize), f64>>,
    provenance: Option<String>,
    model: Option<String>,
    tmag: bool,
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
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::magnetic::MagneticModel;
    let zeta_model = zeta_model_from_python("magnetoelectric", zeta, provenance, model)?;
    let magnetic_model = if tmag {
        MagneticModel::LondonPhasePlusTmag
    } else {
        MagneticModel::LondonPhaseInheritance
    };
    let (calculator, molecule, options) = property_setup(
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
        Some("magnetoelectric"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let options = with_nn_model("magnetoelectric", nn_model.as_deref(), &molecule, options)?;
    let (solved, lines) = capture_solver_warnings(|| {
        let mut generated = calculator.generate_scf_state(&molecule, options.clone())?;
        crate::spin::magnetoelectric_response(
            &mut generated,
            &options,
            &zeta_model,
            magnetic_model,
            &crate::response::ResponseSolverConfig::default(),
        )
    });
    let me = solved.map_err(to_py_err)?;
    let out = PyDict::new(py);
    let nested = |t: &[[f64; 3]; 3]| -> Vec<Vec<f64>> { t.iter().map(|r| r.to_vec()).collect() };
    let tensor: Vec<Vec<Vec<f64>>> = me
        .tensor
        .iter()
        .map(|plane| plane.iter().map(|row| row.to_vec()).collect())
        .collect();
    out.set_item("tensor", tensor)?;
    out.set_item("along_spin_axis", nested(&me.along_spin_axis))?;
    out.set_item("scale", me.scale)?;
    out.set_item("spin", me.spin)?;
    out.set_item("alpha_electrons", me.alpha_electrons)?;
    out.set_item("beta_electrons", me.beta_electrons)?;
    out.set_item("multiplier_form_gap", me.multiplier_form_gap)?;
    out.set_item("energy_weighted_gap", me.energy_weighted_gap)?;
    let shells = pyo3::types::PyList::empty(py);
    for shell in &me.operator.shells {
        let entry = PyDict::new(py);
        entry.set_item("atom", shell.atom)?;
        entry.set_item("atomic_number", shell.atomic_number)?;
        entry.set_item("l", shell.l)?;
        entry.set_item("ao_offset", shell.ao_offset)?;
        entry.set_item("zeta", shell.zeta)?;
        shells.append(entry)?;
    }
    out.set_item("shells", shells)?;
    out.set_item("zeta_provenance", me.operator.parameters.provenance())?;
    out.set_item("zeta_limitation", me.operator.parameters.limitation())?;
    out.set_item("magnetic_model", me.magnetic_model.declaration())?;
    out.set_item("messages", Vec::<String>::new())?;
    let warnings = merge_warnings(&me.warnings, lines);
    set_solve_report(py, Some(&out), Some(me.converged), None, &warnings)?;
    Ok(out)
}

/// The optical-activity tensor `G′(ω)` (optical activity, `magnetic::optical_activity`):
/// `G′_ab = −2ω Σ_n Im(⟨0|μ_a|n⟩⟨n|m_b|0⟩)/(ω_n² − ω²)` at each frequency
/// (Eh), computed WITHOUT eigenstates from the paired Casida response and
/// cross-gated against the complete-manifold sum over states. Length gauge
/// about `origin` (bohr, default the coordinate origin): origin dependent in
/// a finite basis. Restricted or collinear UHF molecules at integer
/// occupations. Each frequency is validated
/// against the lowest RPA excitation BEFORE any solve. Returns one dict per
/// frequency: `omega`, `g_prime` (3 × 3, `[electric][magnetic]`), `isotropic`,
/// `isotropic_over_omega`, `alpha_length` (3 × 3, the exact-dipole
/// polarizability of the same legs), `origin`, `lowest_excitation`, `messages`
/// and the design §2.2 report, with the electric-dipole–quadrupole tensor
/// `dipole_quadrupole`. ROA intensities are [`roa`].
#[pyfunction]
#[pyo3(signature = (numbers, positions, omegas, origin = None, near_resonance_window = 1.0e-2,
    charge = 0, uhf = 0, params = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn optical_activity<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    omegas: Vec<f64>,
    origin: Option<[f64; 3]>,
    near_resonance_window: f64,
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
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    if omegas.is_empty() {
        return Err(PyValueError::new_err(
            "optical_activity: pass at least one frequency (Eh) in `omegas`",
        ));
    }
    let (calculator, molecule, options) = property_setup(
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
        Some("optical_activity"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let options = with_nn_model("optical_activity", nn_model.as_deref(), &molecule, options)?;
    let dynamic = crate::response::dynamic_polarizability::DynamicPolarizabilityOptions {
        near_resonance_window,
        ..Default::default()
    };
    dynamic.validate().map_err(to_py_err)?;
    let origin = origin.unwrap_or([0.0, 0.0, 0.0]);
    let (solved, lines) = capture_solver_warnings(|| {
        let mut generated = calculator.generate_scf_state(&molecule, options.clone())?;
        crate::magnetic::optical_activity(
            &mut generated,
            &options,
            &omegas,
            origin,
            &dynamic,
            &crate::response::ResponseSolverConfig::default(),
        )
    });
    let oa = solved.map_err(to_py_err)?;
    let warnings = merge_warnings(&oa.warnings, lines);
    let mut out = Vec::with_capacity(oa.at.len());
    for at in &oa.at {
        let entry = PyDict::new(py);
        entry.set_item("omega", at.omega)?;
        entry.set_item("g_prime", tensor3x3(&at.g_prime))?;
        entry.set_item("isotropic", at.isotropic)?;
        entry.set_item("isotropic_over_omega", at.isotropic_over_omega)?;
        entry.set_item("alpha_length", tensor3x3(&at.alpha_length))?;
        entry.set_item(
            "dipole_quadrupole",
            at.dipole_quadrupole
                .iter()
                .map(|row| row.iter().map(|col| col.to_vec()).collect::<Vec<_>>())
                .collect::<Vec<_>>(),
        )?;
        entry.set_item("origin", oa.origin.to_vec())?;
        entry.set_item("lowest_excitation", oa.lowest_excitation)?;
        entry.set_item("messages", Vec::<String>::new())?;
        set_solve_report(
            py,
            Some(&entry),
            Some(at.converged),
            Some(at.max_residual),
            &warnings,
        )?;
        out.push(entry);
    }
    Ok(out)
}

/// Raman optical activity (theory §27): `∂α/∂R`, `∂G′/∂R`
/// and `∂A/∂R` at the laser frequency from the `(R, F(ω))` second order with
/// its odd sector, projected on the analytic Hessian's modes; per mode the
/// Barron invariants and CIDs. Length gauge about `origin` for molecular
/// restricted and collinear unrestricted references. [experimental]
#[pyfunction]
#[pyo3(signature = (numbers, positions, omega, origin = None, near_resonance_window = 1.0e-2,
    charge = 0, uhf = 0, params = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn roa<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    omega: f64,
    origin: Option<[f64; 3]>,
    near_resonance_window: f64,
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
    let (calculator, molecule, options) = property_setup(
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
        Some("roa"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let dynamic = crate::response::dynamic_polarizability::DynamicPolarizabilityOptions {
        near_resonance_window,
        ..Default::default()
    };
    dynamic.validate().map_err(to_py_err)?;
    let origin = origin.unwrap_or([0.0, 0.0, 0.0]);
    let (solved, lines) = capture_solver_warnings(|| {
        crate::magnetic::raman_optical_activity(
            &calculator,
            &molecule,
            &options,
            omega,
            origin,
            &dynamic,
            &crate::response::ResponseSolverConfig::default(),
        )
    });
    let roa = solved.map_err(to_py_err)?;
    let warnings = merge_warnings(&roa.warnings, lines);
    let tensor333 = |tensor: &[[[f64; 3]; 3]; 3]| -> Vec<Vec<Vec<f64>>> {
        tensor
            .iter()
            .map(|row| row.iter().map(|col| col.to_vec()).collect())
            .collect()
    };
    let out = PyDict::new(py);
    out.set_item("omega", roa.omega)?;
    out.set_item("origin", roa.origin.to_vec())?;
    out.set_item("lowest_excitation", roa.lowest_excitation)?;
    let modes = pyo3::types::PyList::empty(py);
    for mode in &roa.modes {
        let entry = PyDict::new(py);
        entry.set_item("frequency_cm", mode.frequency_cm)?;
        entry.set_item("rigid_body", mode.rigid_body)?;
        entry.set_item("alpha_q", tensor3x3(&mode.alpha_q))?;
        entry.set_item("g_prime_q", tensor3x3(&mode.g_prime_q))?;
        entry.set_item("dipole_quadrupole_q", tensor333(&mode.dipole_quadrupole_q))?;
        entry.set_item("alpha_squared", mode.alpha_squared)?;
        entry.set_item("beta_alpha_squared", mode.beta_alpha_squared)?;
        entry.set_item("alpha_g", mode.alpha_g)?;
        entry.set_item("beta_g_squared", mode.beta_g_squared)?;
        entry.set_item("beta_a_squared", mode.beta_a_squared)?;
        entry.set_item("raman_activity", mode.raman_activity)?;
        entry.set_item("roa_backward", mode.roa_backward)?;
        entry.set_item("cid_forward", mode.cid_forward)?;
        entry.set_item("cid_backward", mode.cid_backward)?;
        entry.set_item("cid_polarized_90", mode.cid_polarized_90)?;
        entry.set_item("cid_depolarized_90", mode.cid_depolarized_90)?;
        modes.append(entry)?;
    }
    out.set_item("modes", modes)?;
    out.set_item("alpha", tensor3x3(&roa.derivatives.alpha))?;
    out.set_item("g_prime", tensor3x3(&roa.derivatives.g_prime))?;
    out.set_item(
        "dipole_quadrupole",
        tensor333(&roa.derivatives.dipole_quadrupole),
    )?;
    out.set_item(
        "dalpha_dr",
        roa.derivatives
            .dalpha_dr
            .iter()
            .map(tensor3x3)
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "dg_prime_dr",
        roa.derivatives
            .dg_prime_dr
            .iter()
            .map(tensor3x3)
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "ddipole_quadrupole_dr",
        roa.derivatives
            .ddipole_quadrupole_dr
            .iter()
            .map(tensor333)
            .collect::<Vec<_>>(),
    )?;
    out.set_item("hessian_converged", roa.hessian_converged)?;
    out.set_item("messages", Vec::<String>::new())?;
    set_solve_report(
        py,
        Some(&out),
        Some(roa.converged),
        Some(roa.max_residual),
        &warnings,
    )?;
    Ok(out)
}

/// The magneto-optical response (the magneto-optical response): `α^{MO}_{ab,k}(ω)`, the
/// `a↔b`-odd part of `∂α_ab(ω)/∂λ_k` on a collinear open-shell reference —
/// the antisymmetric dynamic polarizability behind the Faraday rotation and
/// the magneto-optical Kerr effect, to first order in the spin–orbit
/// coupling (`½[α_ab − α_ba] = i α^{MO}`). Built from the paired Casida legs
/// of both channels and the ODD half `D = ωΔ⁻¹Z` of the response (theory
/// §33.7); algebraic under the TD convention `A − B = Δ`. ORACLE-GATED by
/// the spinor dynamic polarizability (the Richardson `ζ`-difference of `spinor_dynamic_polarizability`'s
/// antisymmetric part, 5.2e-10 on 2.665e-3 on the water cation); linear in
/// `ζ`, zero at `ω = 0`, odd in `a↔b`, zero on a closed shell, covariant —
/// measured.
///
/// `omegas` (Eh, non-negative) are validated against the lowest UHF-RPA
/// excitation BEFORE any solve. Returns a LIST of dicts, one per frequency:
/// `omega`, `tensor` (3 × 3 × 3, `[F axis][F axis][spin axis]`), `vector`
/// (3 × 3, `½ε_abc α_ab` per spin axis), `scale`, `antisymmetry_defect`,
/// `lowest_excitation`, `spin`, `alpha_electrons`, `beta_electrons`,
/// `zeta_provenance`, `zeta_limitation`, `messages`, plus the design §2.2 report.
#[pyfunction]
#[pyo3(signature = (numbers, positions, omegas, near_resonance_window = 1.0e-2, charge = 0,
    uhf = 0, params = None, zeta = None, provenance = None, model = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None,
    solvent_params = None, cpcmx = None, cpcmx_mode = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn magneto_optical<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    omegas: Vec<f64>,
    near_resonance_window: f64,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    zeta: Option<std::collections::BTreeMap<(usize, usize), f64>>,
    provenance: Option<String>,
    model: Option<String>,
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
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    if omegas.is_empty() {
        return Err(PyValueError::new_err(
            "magneto_optical: pass at least one frequency (Eh) in `omegas`",
        ));
    }
    let zeta_model = zeta_model_from_python("magneto_optical", zeta, provenance, model)?;
    let (calculator, molecule, options) = property_setup(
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
        Some("magneto_optical"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let dynamic = crate::response::dynamic_polarizability::DynamicPolarizabilityOptions {
        near_resonance_window,
        ..Default::default()
    };
    dynamic.validate().map_err(to_py_err)?;
    let (solved, lines) = capture_solver_warnings(|| {
        let mut generated = calculator.generate_scf_state(&molecule, options.clone())?;
        crate::spin::magneto_optical_response(
            &mut generated,
            &options,
            &zeta_model,
            &omegas,
            &dynamic,
            &crate::response::ResponseSolverConfig::default(),
        )
    });
    let mo = solved.map_err(to_py_err)?;
    let warnings = merge_warnings(&mo.warnings, lines);
    let nested = |t: &[[f64; 3]; 3]| -> Vec<Vec<f64>> { t.iter().map(|r| r.to_vec()).collect() };
    let mut out = Vec::with_capacity(mo.at.len());
    for at in &mo.at {
        let entry = PyDict::new(py);
        entry.set_item("omega", at.omega)?;
        let tensor: Vec<Vec<Vec<f64>>> = at
            .tensor
            .iter()
            .map(|plane| plane.iter().map(|row| row.to_vec()).collect())
            .collect();
        entry.set_item("tensor", tensor)?;
        entry.set_item("vector", nested(&at.vector))?;
        entry.set_item("scale", at.scale)?;
        entry.set_item("antisymmetry_defect", at.antisymmetry_defect)?;
        entry.set_item("lowest_excitation", mo.lowest_excitation)?;
        entry.set_item("spin", mo.spin)?;
        entry.set_item("alpha_electrons", mo.alpha_electrons)?;
        entry.set_item("beta_electrons", mo.beta_electrons)?;
        entry.set_item("zeta_provenance", mo.operator.parameters.provenance())?;
        entry.set_item("zeta_limitation", mo.operator.parameters.limitation())?;
        entry.set_item("messages", Vec::<String>::new())?;
        set_solve_report(
            py,
            Some(&entry),
            Some(at.converged),
            Some(at.max_residual),
            &warnings,
        )?;
        out.push(entry);
    }
    Ok(out)
}

/// The dynamic polarizability of the spin–orbit SPINOR state (the spinor dynamic polarizability,
/// theory §32): the spinor SCF of the TD-convention functional `E[Π_s P]`
/// with `H_SO` in its Fock, then `α_ab(ω)` of its `2N` spinors (complex
/// `X, Y`). Its antisymmetric part `α^A = ½(α − αᵀ) = i·Im α^A` is the
/// Faraday / Kerr tensor at FINITE `ζ`. On a magnetized state the response
/// operator has one precession root below every other root, so the solve is
/// MINRES and every request carries an inertia certificate at
/// `max|ω| + near_resonance_window` (refused if it fails).
///
/// `omegas` (Eh; negative allowed, `α(−ω) = α(ω)*`). Returns a LIST of dicts,
/// one per frequency: `omega`, `real`, `imaginary`, `antisymmetric` (each
/// 3 × 3, `[observable axis][field axis]`), `hermiticity_defect`,
/// `iterations`, `magnetization`, `precession_roots`,
/// `precession_frequency`, `guard_frequency`, `guard_eigenvalues`,
/// `min_gap`, `reference_energy`, `reference_cycles`, `zeta_provenance`,
/// `zeta_limitation`, `messages`, and convergence diagnostics. Each row
/// gives the reference SCF, its own response solve, and the whole frequency sweep
/// verdicts. The row's `converged` flag requires its reference and response.
#[pyfunction]
#[pyo3(signature = (numbers, positions, omegas, near_resonance_window = 1.0e-2, charge = 0,
    uhf = 0, params = None, zeta = None, provenance = None, model = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None,
    solvent_params = None, spinor_scf_max_cycles = None, response_max_iterations = None,
    response_tolerance = None, cpcmx = None, cpcmx_mode = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn spinor_dynamic_polarizability<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    omegas: Vec<f64>,
    near_resonance_window: f64,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    zeta: Option<std::collections::BTreeMap<(usize, usize), f64>>,
    provenance: Option<String>,
    model: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    solvent: Option<String>,
    solvent_params: Option<String>,
    spinor_scf_max_cycles: Option<usize>,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    if omegas.is_empty() {
        return Err(PyValueError::new_err(
            "spinor_dynamic_polarizability: pass at least one frequency (Eh) in `omegas`",
        ));
    }
    let mut spinor_scf = crate::spin::SpinOrbitScfOptions::default();
    if let Some(maximum) = spinor_scf_max_cycles {
        if maximum == 0 {
            return Err(PyValueError::new_err("spinor_scf_max_cycles must be positive"));
        }
        spinor_scf.scf.max_cycles = maximum;
    }
    let response = response_solver_config(ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        ..Default::default()
    })?;
    let zeta_model =
        zeta_model_from_python("spinor_dynamic_polarizability", zeta, provenance, model)?;
    let (calculator, molecule, options) = property_setup(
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
        Some("spinor_dynamic_polarizability"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let dynamic = crate::response::dynamic_polarizability::DynamicPolarizabilityOptions {
        near_resonance_window,
        ..Default::default()
    };
    dynamic.validate().map_err(to_py_err)?;
    let (solved, lines) = capture_solver_warnings(|| -> crate::Result<_> {
        let mut generated = calculator.generate_scf_state(&molecule, options.clone())?;
        let operator = crate::spin::spin_orbit_operator(&generated.scc_potential, &zeta_model)?;
        let (reference, alpha) =
            crate::response::spinor_polarizability::spin_orbit_dynamic_polarizability(
                &mut generated,
                &options,
                &zeta_model,
                &omegas,
                &dynamic,
                &response,
                &spinor_scf,
            )?;
        Ok((operator, reference, alpha))
    });
    let (operator, reference, alpha) = solved.map_err(to_py_err)?;
    let warnings = merge_warnings(&alpha.warnings, lines);
    let nested = |t: &[[f64; 3]; 3]| -> Vec<Vec<f64>> { t.iter().map(|r| r.to_vec()).collect() };
    let mut out = Vec::with_capacity(alpha.at.len());
    for at in &alpha.at {
        let entry = PyDict::new(py);
        entry.set_item("omega", at.omega)?;
        entry.set_item("real", nested(&at.real))?;
        entry.set_item("imaginary", nested(&at.imaginary))?;
        entry.set_item("antisymmetric", nested(&at.antisymmetric))?;
        entry.set_item("hermiticity_defect", at.hermiticity_defect)?;
        entry.set_item("iterations", at.iterations)?;
        entry.set_item("magnetization", alpha.magnetization.to_vec())?;
        entry.set_item("precession_roots", alpha.precession_roots)?;
        entry.set_item("precession_frequency", alpha.precession_frequency)?;
        entry.set_item("guard_frequency", alpha.guard_frequency)?;
        entry.set_item("guard_eigenvalues", alpha.guard_eigenvalues.clone())?;
        entry.set_item(
            "precession_guard_frequency",
            alpha.precession_guard_frequency,
        )?;
        entry.set_item(
            "precession_guard_eigenvalues",
            alpha.precession_guard_eigenvalues.clone(),
        )?;
        entry.set_item("min_gap", alpha.min_gap)?;
        entry.set_item("reference_energy", reference.energy_electronic)?;
        entry.set_item("reference_cycles", reference.cycles)?;
        entry.set_item("reference_converged", reference.converged)?;
        entry.set_item("response_converged", at.converged)?;
        entry.set_item("overall_converged", alpha.converged)?;
        entry.set_item("zeta_provenance", operator.parameters.provenance())?;
        entry.set_item("zeta_limitation", operator.parameters.limitation())?;
        entry.set_item("messages", Vec::<String>::new())?;
        set_solve_report(
            py,
            Some(&entry),
            Some(reference.converged && at.converged),
            Some(at.max_residual),
            &warnings,
        )?;
        out.push(entry);
    }
    Ok(out)
}

/// The broken-symmetry exchange coupling `J` between two spin sites (stage
/// Broken-symmetry exchange coupling, `spin::broken_symmetry`). `site_a` / `site_b` are 0-based atom
/// indices; `uhf` is the HIGH-SPIN unpaired count (at least 2).
#[pyfunction]
#[pyo3(signature = (numbers, positions, site_a, site_b, uhf, unpaired = None, charge = 0,
    params = None, scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None,
    solvent_params = None, cpcmx = None, cpcmx_mode = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn broken_symmetry_exchange<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    site_a: Vec<usize>,
    site_b: Vec<usize>,
    uhf: u8,
    unpaired: Option<(u32, u32)>,
    charge: i32,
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
    let (calculator, molecule, options) = property_setup(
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
        None,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let result = crate::spin::broken_symmetry_exchange(
        &calculator,
        &molecule,
        &options,
        &crate::spin::BrokenSymmetryRequest {
            site_a,
            site_b,
            unpaired,
        },
    )
    .map_err(to_py_err)?;
    let cm = crate::spin::BROKEN_SYMMETRY_HARTREE_TO_CM;
    let determinant = |det: &crate::spin::SpinDeterminant| -> PyResult<Bound<'py, PyDict>> {
        let entry = PyDict::new(py);
        entry.set_item("multiplicity", det.multiplicity)?;
        entry.set_item("energy", det.energy)?;
        entry.set_item("spin_squared", det.spin_squared)?;
        entry.set_item("site_spin", det.site_spin.to_vec())?;
        Ok(entry)
    };
    let out = PyDict::new(py);
    out.set_item("j_yamaguchi", result.j_yamaguchi)?;
    out.set_item("j_yamaguchi_cm", result.j_yamaguchi * cm)?;
    out.set_item("j_noodleman", result.j_noodleman)?;
    out.set_item("j_noodleman_cm", result.j_noodleman * cm)?;
    out.set_item("j_bencini", result.j_bencini)?;
    out.set_item("j_bencini_cm", result.j_bencini * cm)?;
    out.set_item("convention", result.convention)?;
    out.set_item("site_a", result.site_a.clone())?;
    out.set_item("site_b", result.site_b.clone())?;
    out.set_item("unpaired", vec![result.unpaired.0, result.unpaired.1])?;
    out.set_item("unpaired_source", result.unpaired_source)?;
    out.set_item(
        "flipped_site",
        if result.flipped_site == 0 { "A" } else { "B" },
    )?;
    out.set_item("localized", result.localized)?;
    out.set_item("high_spin", determinant(&result.high_spin)?)?;
    out.set_item("broken_symmetry", determinant(&result.broken_symmetry)?)?;
    out.set_item("messages", Vec::<String>::new())?;
    out.set_item("warnings", result.warnings.clone())?;
    Ok(out)
}

/// The zeta source of the spin-orbit entry points, resolved BEFORE any SCF
/// and by the rule the CLI applies: exactly one of a table (with its
/// provenance) and a model name.
fn zeta_model_from_python(
    what: &str,
    zeta: Option<std::collections::BTreeMap<(usize, usize), f64>>,
    provenance: Option<String>,
    model: Option<String>,
) -> PyResult<crate::spin::ZetaModel> {
    match (zeta, model) {
        (Some(_), Some(_)) => Err(PyValueError::new_err(format!(
            "{what}: zeta= and model= are two zeta sources; give one"
        ))),
        (None, None) => Err(PyValueError::new_err(format!(
            "{what}: zeta is a REQUIRED input with no default. Pass zeta={{(Z, l): zeta_Eh, \
             ...}} with provenance=\"...\", or model=\"unscreened-hydrogenic\" selected by name"
        ))),
        (Some(values), None) => {
            let provenance = provenance.unwrap_or_default();
            if provenance.trim().is_empty() {
                return Err(PyValueError::new_err(format!(
                    "{what}: a zeta table needs provenance=\"...\" (the source, the method it \
                     was fitted for and the basis); it is printed beside every number derived \
                     from the table"
                )));
            }
            Ok(crate::spin::ZetaModel::Supplied { values, provenance })
        }
        (None, Some(name)) => {
            if provenance.is_some() {
                return Err(PyValueError::new_err(format!(
                    "{what}: provenance= belongs to a supplied zeta table, not to a named model \
                     (the model states its own)"
                )));
            }
            crate::spin::zeta_model_by_name(&name).map_err(to_py_err)
        }
    }
}

/// The spiral request of `spin_spiral` and `dmi`: the supercell state and the
/// `LabFrameSpiral` built from fractions of the PRIMITIVE reciprocal lattice.
fn spiral_setup(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    options: &GeneratedScfOptions,
    q_fractional: [f64; 3],
    factors: [usize; 3],
    cone_angle: f64,
) -> crate::Result<(crate::GeneratedScfState, crate::spin::LabFrameSpiral)> {
    let lattice = primitive.cell().cloned().ok_or_else(|| {
        crate::GxtbError::InvalidInput("a spin spiral is a PERIODIC object: pass cell=".to_string())
    })?;
    if factors.contains(&0) {
        return Err(crate::GxtbError::InvalidInput(
            "the Born-von-Karman factors must all be positive".to_string(),
        ));
    }
    let torus = crate::periodic::supercell(primitive, factors)?;
    let mut scf = options.clone();
    scf.kpoint_grid = None;
    let generated = calculator.generate_scf_state(&torus, scf)?;
    let b = lattice.reciprocal();
    let mut q_s = [0.0_f64; 3];
    for (j, f) in q_fractional.iter().enumerate() {
        for (component, value) in q_s.iter_mut().enumerate() {
            *value += f * b[j][component];
        }
    }
    let request = crate::spin::LabFrameSpiral {
        spiral: crate::spin::SpinSpiral { q_s },
        cone_angle,
        primitive: lattice,
        factors,
        global_rotation: crate::spin::SpinRotation::identity(),
        route: crate::spin::NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder,
    };
    Ok((generated, request))
}

fn spiral_scf_options() -> crate::scf::ScfOptions {
    let mut options = crate::spin::SpinOrbitScfOptions::default().scf;
    options.damping = 0.4;
    options.max_cycles = 5000;
    options
}

fn spiral_energy_into_dict<'py>(
    py: Python<'py>,
    energy: &crate::spin::SpiralEnergy,
    q_fractional: [f64; 3],
    projected: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("energy", energy.energy)?;
    out.set_item("energy_per_cell", energy.energy_per_cell)?;
    out.set_item("cells", energy.cells)?;
    out.set_item("q_cartesian", energy.spiral.q_s.to_vec())?;
    out.set_item("q_fractional", q_fractional.to_vec())?;
    out.set_item("cone_angle", energy.cone_angle)?;
    out.set_item("projected", projected)?;
    out.set_item("moment_magnitude", energy.moment_magnitude)?;
    out.set_item("spiral_residual", energy.spiral_residual)?;
    let moments: Vec<Vec<f64>> = energy
        .atom_magnetization
        .iter()
        .map(|m| m.to_vec())
        .collect();
    out.set_item("atom_magnetization", moments)?;
    out.set_item(
        "transverse_density_max_abs",
        energy.transverse_density_max_abs,
    )?;
    out.set_item("collinear_branch", energy.collinear_branch)?;
    out.set_item("cycles", energy.cycles)?;
    out.set_item("provenance", format!("{:?}", energy.provenance))?;
    Ok(out)
}

/// `E(q_s)` of a COMMENSURATE lab-frame spin spiral on the Born-von-Karman
/// torus (design section 9.3 the commensurate lab-frame spin spiral, the symmetry-projected spinor SCF).
///
/// `cell` is the PRIMITIVE cell; the torus is `factors` replicas of it,
/// converged at Gamma from the unrestricted supercell reference (`uhf` is
/// the primitive cell's unpaired count; it scales with the replica count).
/// `q_fractional` are the fractions of the primitive reciprocal lattice
/// (`b_i` with `a_i.b_j = 2 pi delta_ij`), and must be commensurate with the
/// torus (`q_s.A_j` a multiple of 2 pi for every supercell vector) -- an
/// incommensurate spiral raises `ValueError` naming the rotating frame it
/// would need. `cone_angle` (radians, default pi/2) is the cone half-angle
/// out of z. `projected=True` (the default) constrains the spinor SCF to the
/// spiral's generalized-translation sector; `projected=False` runs the
/// unconstrained SCF and REPORTS whether it left the sector
/// (`spiral_residual`), which on a saddle it does.
///
/// Returns a dict: `energy`, `energy_per_cell`, `cells`, `q_cartesian`,
/// `q_fractional`, `cone_angle`, `projected`, `moment_magnitude`,
/// `spiral_residual`, `atom_magnetization`, `transverse_density_max_abs`,
/// `collinear_branch`, `cycles`, `provenance`, plus the design §2.2 report.
/// [experimental]: g-xTB's spin term is a mean-field quadratic form.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, q_fractional, factors, charge = 0, uhf = 0,
    params = None, cone_angle = std::f64::consts::FRAC_PI_2, projected = true,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None))]
#[allow(clippy::too_many_arguments)]
fn spin_spiral<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    q_fractional: [f64; 3],
    factors: [usize; 3],
    charge: i32,
    uhf: u8,
    params: Option<String>,
    cone_angle: f64,
    projected: bool,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = periodic_setup(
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
    let (solved, lines) = capture_solver_warnings(|| {
        let (mut generated, request) = spiral_setup(
            &calculator,
            &molecule,
            &options,
            q_fractional,
            factors,
            cone_angle,
        )?;
        let scf = spiral_scf_options();
        if projected {
            crate::spin::projected_lab_frame_spiral_energy(&mut generated, &request, &scf)
        } else {
            crate::spin::lab_frame_spiral_energy(&mut generated, &request, &scf)
        }
    });
    let energy = solved.map_err(to_py_err)?;
    let out = spiral_energy_into_dict(py, &energy, q_fractional, projected)?;
    let warnings = merge_warnings(&energy.warnings, lines);
    set_solve_report(py, Some(&out), Some(energy.converged), None, &warnings)?;
    Ok(out)
}

/// The Dzyaloshinskii-Moriya energy: the ODD-in-`q_s` part of the spin-orbit
/// energy of a commensurate lab-frame spiral (the Dzyaloshinskii-Moriya interaction, design section 9.3),
/// per cell, in two routes that must agree as zeta -> 0.
///
/// The spiral arguments are `spin_spiral`'s; `zeta` / `provenance` / `model`
/// are `spin_orbit`'s (a REQUIRED input with no default). `d_first_order` is
/// `<H_SO>` on the PROJECTED spiral states converged without `H_SO`,
/// exactly linear in zeta -- the deliverable. `d_self_consistent` is the odd
/// part of the UNCONSTRAINED spinor SCF with `H_SO` in its Fock;
/// `self_consistent_in_sector` says whether both runs stayed in the spiral
/// sector, and when they did not the number belongs to the state they
/// relaxed into. `reference_odd_part` (the odd part WITHOUT `H_SO`) is a
/// structural zero, measured. Mapping onto a D vector is a model statement
/// (one magnetic atom per cell, a planar spiral: `E_DM = D_z m^2 sin(q_s.a)`)
/// and is left to the caller, with `moment_magnitude` beside the energy.
///
/// Returns a dict: `q_cartesian`, `q_fractional`, `cells`, `d_first_order`,
/// `first_order_plus`, `first_order_minus`, `symmetric_first_order`,
/// `reference_odd_part`, `reference_energy_plus`, `reference_energy_minus`,
/// `d_self_consistent`, `self_consistent_energy_plus`,
/// `self_consistent_energy_minus`, `self_consistent_in_sector`,
/// `spiral_residual_plus`, `spiral_residual_minus`, `moment_magnitude`,
/// `zeta_provenance`, `zeta_limitation`, plus the design §2.2 report.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, q_fractional, factors, charge = 0, uhf = 0,
    params = None, cone_angle = std::f64::consts::FRAC_PI_2, zeta = None, provenance = None,
    model = None, scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None))]
#[allow(clippy::too_many_arguments)]
fn dmi<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    q_fractional: [f64; 3],
    factors: [usize; 3],
    charge: i32,
    uhf: u8,
    params: Option<String>,
    cone_angle: f64,
    zeta: Option<std::collections::BTreeMap<(usize, usize), f64>>,
    provenance: Option<String>,
    model: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let zeta_model = zeta_model_from_python("dmi", zeta, provenance, model)?;
    let (calculator, molecule, options) = periodic_setup(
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
    let (solved, lines) = capture_solver_warnings(|| {
        let (mut generated, request) = spiral_setup(
            &calculator,
            &molecule,
            &options,
            q_fractional,
            factors,
            cone_angle,
        )?;
        crate::spin::dzyaloshinskii_moriya(
            &mut generated,
            &request,
            &zeta_model,
            &spiral_scf_options(),
        )
    });
    let report = solved.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("q_cartesian", report.q_s.to_vec())?;
    out.set_item("q_fractional", q_fractional.to_vec())?;
    out.set_item("cells", report.cells)?;
    out.set_item("d_first_order", report.d_first_order)?;
    out.set_item("first_order_plus", report.first_order_plus)?;
    out.set_item("first_order_minus", report.first_order_minus)?;
    out.set_item("symmetric_first_order", report.symmetric_first_order)?;
    out.set_item("reference_odd_part", report.reference_odd_part)?;
    out.set_item(
        "reference_energy_plus",
        report.reference_plus.energy_per_cell,
    )?;
    out.set_item(
        "reference_energy_minus",
        report.reference_minus.energy_per_cell,
    )?;
    out.set_item("d_self_consistent", report.d_self_consistent)?;
    out.set_item(
        "self_consistent_energy_plus",
        report.self_consistent_plus.energy_per_cell,
    )?;
    out.set_item(
        "self_consistent_energy_minus",
        report.self_consistent_minus.energy_per_cell,
    )?;
    out.set_item(
        "self_consistent_in_sector",
        report.self_consistent_in_sector,
    )?;
    out.set_item(
        "spiral_residual_plus",
        report.self_consistent_plus.spiral_residual,
    )?;
    out.set_item(
        "spiral_residual_minus",
        report.self_consistent_minus.spiral_residual,
    )?;
    out.set_item("moment_magnitude", report.reference_plus.moment_magnitude)?;
    out.set_item("zeta_provenance", report.operator.parameters.provenance())?;
    out.set_item("zeta_limitation", report.operator.parameters.limitation())?;
    let warnings = merge_warnings(&report.warnings, lines);
    set_solve_report(py, Some(&out), Some(report.converged), None, &warnings)?;
    Ok(out)
}

/// The magnetic anisotropy energy of a collinear open-shell reference under
/// `H_SO` (magnetic anisotropy, design section 8.7): the UNCONSTRAINED self-consistent
/// spinor SCF from the rotated collinear guess (the deliverable where the
/// reported `moment_deviation` is small; the moment is free to turn) beside
/// the force theorem (one spinor diagonalization per axis with `H_SO` on the
/// rotated reference, the Aufbau sum of the lowest `N` spinor levels -- the
/// NON-self-consistent second order; measured on NH: a third of the
/// self-consistent value, both scaling as zeta^2).
///
/// `axes` is a list of directions (any non-zero vectors; normalized);
/// anisotropies are relative to the FIRST axis. `zeta` / `provenance` /
/// `model` are `spin_orbit`'s. Molecular (a k stack raises
/// `NotImplementedError`, k-point spin-orbit coupling).
///
/// Returns a dict: `axes`, `band_energy_reference`, `band_energy`,
/// `force_theorem_shift`, `force_theorem_anisotropy`,
/// `self_consistent_energy`, `self_consistent_shift`,
/// `self_consistent_anisotropy`, `moment`, `moment_deviation`, `cycles` (one
/// entry per axis), `reference_energy`, `reference_band_spread` (a
/// structural zero by SU(2) covariance, measured), `zeta_provenance`,
/// `zeta_limitation`, plus the design §2.2 report.
#[pyfunction]
#[pyo3(signature = (numbers, positions, axes, charge = 0, uhf = 0, params = None,
    zeta = None, provenance = None, model = None, efield = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None,
    solvent_params = None, cpcmx = None, cpcmx_mode = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn magnetic_anisotropy<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    axes: Vec<[f64; 3]>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    zeta: Option<std::collections::BTreeMap<(usize, usize), f64>>,
    provenance: Option<String>,
    model: Option<String>,
    efield: Option<[f64; 3]>,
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
    let zeta_model = zeta_model_from_python("magnetic_anisotropy", zeta, provenance, model)?;
    let (calculator, molecule, options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("magnetic_anisotropy"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let (solved, lines) = capture_solver_warnings(|| {
        let mut generated = calculator.generate_scf_state(&molecule, options.clone())?;
        crate::spin::magnetic_anisotropy(
            &mut generated,
            &zeta_model,
            &axes,
            &crate::spin::SpinOrbitScfOptions::default(),
        )
    });
    let report = solved.map_err(to_py_err)?;
    let out = PyDict::new(py);
    let axes_out: Vec<Vec<f64>> = report.axes.iter().map(|e| e.axis.to_vec()).collect();
    out.set_item("axes", axes_out)?;
    let column = |f: &dyn Fn(&crate::spin::AnisotropyAxis) -> f64| -> Vec<f64> {
        report.axes.iter().map(f).collect()
    };
    out.set_item(
        "band_energy_reference",
        column(&|e| e.band_energy_reference),
    )?;
    out.set_item("band_energy", column(&|e| e.band_energy))?;
    out.set_item("force_theorem_shift", column(&|e| e.force_theorem_shift))?;
    out.set_item(
        "force_theorem_anisotropy",
        report.force_theorem_anisotropy.clone(),
    )?;
    out.set_item(
        "self_consistent_energy",
        column(&|e| e.self_consistent_energy),
    )?;
    out.set_item(
        "self_consistent_shift",
        column(&|e| e.self_consistent_shift),
    )?;
    out.set_item(
        "self_consistent_anisotropy",
        report.self_consistent_anisotropy.clone(),
    )?;
    let moments: Vec<Vec<f64>> = report.axes.iter().map(|e| e.moment.to_vec()).collect();
    out.set_item("moment", moments)?;
    // `None` where the relaxed moment collapsed: a typed absence, never a NaN.
    let deviations: Vec<Option<f64>> = report.axes.iter().map(|e| e.moment_deviation).collect();
    out.set_item("moment_deviation", deviations)?;
    let cycles: Vec<usize> = report.axes.iter().map(|e| e.cycles).collect();
    out.set_item("cycles", cycles)?;
    out.set_item("reference_energy", report.reference_energy)?;
    out.set_item("reference_band_spread", report.reference_band_spread)?;
    out.set_item("zeta_provenance", report.operator.parameters.provenance())?;
    out.set_item("zeta_limitation", report.operator.parameters.limitation())?;
    let warnings = merge_warnings(&report.warnings, lines);
    set_solve_report(py, Some(&out), Some(report.converged), None, &warnings)?;
    Ok(out)
}

/// The transverse (spin-flip) magnon susceptibility `chi+-(q = 0)` of a
/// MOLECULAR reference (design section 9.3, the molecular magnon steps): the response of the
/// shell magnetization `m+ = m_x + i m_y` on shell `l` to a transverse shell
/// field on shell `l'` (`E = -h.m_x`), from the spin-flip operator `D + K`
/// (the transverse `W` plus the spin-flip exchange; the charge legs are
/// silent), solved DEFLATED against the Goldstone mode -- a uniform rotation
/// costs nothing, so `chi+-(0)` diverges along it and the divergent component
/// is NAMED in `goldstone_note`, never regularized. Closed shell (the triplet
/// response, equal to `spin_susceptibility` up to the field sign by
/// rotational invariance) or `uhf >= 1`. A periodic cell raises
/// `NotImplementedError` naming the commensurate lab-frame spin spiral.
///
/// `zeeman_gap` (Hartree, default 0) adds a uniform longitudinal Zeeman gap
/// to the operator: it lifts the Goldstone mode and reports the response of
/// the collinear state IN that field (the finite-field oracle's reading).
///
/// `[experimental]`: g-xTB's spin term is a mean-field quadratic form; any
/// magnon interpretation of `chi+-` is an interpretation of that form.
///
/// Returns a dict: `chi` (shells x shells, real part), `chi_im` (identically
/// zero on this route), `chi_atoms`, `shell_atoms`, `goldstone_residual`,
/// `hermiticity_residual`, `sum_rule_residual`, `max_abs`, and `goldstone_note`.
/// The reference polish and transverse response have independent iteration caps
/// and convergence flags. Their residuals are the reference RMS stationarity
/// residual and maximum relative response residual, respectively.
/// Includes `zeeman_gap`, `q`, `provenance`, `messages`, plus the solve report
/// (`converged`, `max_residual`, `warnings`).
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    efield = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    solvent = None, solvent_params = None, zeeman_gap = 0.0,
    polish_max_cycles = None, response_max_iterations = None, cpcmx = None, cpcmx_mode = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn magnon<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    efield: Option<[f64; 3]>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    solvent: Option<String>,
    solvent_params: Option<String>,
    zeeman_gap: f64,
    polish_max_cycles: Option<usize>,
    response_max_iterations: Option<usize>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("magnon"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    if molecule.cell().is_some() {
        return Err(to_py_err(crate::GxtbError::NotImplemented {
            feature: "the magnon (transverse spin-flip) susceptibility chi+-(q) of a PERIODIC \
                      reference: the molecular q = 0 operator, its Goldstone gate and chi+- are \
                      implemented (spin::magnon); the commensurate-q pattern e^{iq.T} over the \
                      Born-von-Karman supercell (the commensurate-q magnon step) and the rotating frame at arbitrary \
                      q_s (design §12 (the primitive-cell Fock)) are not"
                .to_string(),
            stage: "noncollinear g-xTB (design §9.3 magnon DFPT, the commensurate lab-frame spin spiral: commensurate q on the BvK torus; the commensurate-q magnon step of the \
                    magnetic wave)"
                .to_string(),
        }));
    }
    let magnon_options = crate::spin::magnon::MagnonOptions {
        zeeman_gap,
        ..crate::spin::magnon::MagnonOptions::default()
    };
    let (solved, lines) = capture_solver_warnings(|| {
        let mut generated = calculator.generate_scf_state(&molecule, options.clone())?;
        let chi = crate::spin::magnon::magnon_susceptibility_with_limits(
            &mut generated,
            crate::spin::noncollinear::MagnonPerturbation { q: [0.0; 3] },
            &magnon_options,
            polish_max_cycles,
            response_max_iterations,
        )?;
        let atoms = chi.atom_resolved(molecule.len())?;
        Ok::<_, crate::error::GxtbError>((chi, atoms))
    });
    let (chi, chi_atoms) = solved.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("chi", matrix_to_array(py, &chi.re))?;
    out.set_item("chi_im", matrix_to_array(py, &chi.im))?;
    out.set_item("chi_atoms", matrix_to_array(py, &chi_atoms))?;
    out.set_item("shell_atoms", chi.shell_atoms.clone())?;
    out.set_item("goldstone_residual", chi.goldstone_residual)?;
    out.set_item("hermiticity_residual", chi.hermiticity_residual)?;
    out.set_item("sum_rule_residual", chi.sum_rule_residual())?;
    out.set_item("max_abs", chi.max_abs())?;
    out.set_item("goldstone_note", chi.goldstone_note.clone())?;
    out.set_item("zeeman_gap", chi.zeeman_gap)?;
    out.set_item("q", chi.q.to_vec())?;
    out.set_item("provenance", format!("{:?}", chi.provenance))?;
    out.set_item("reference_converged", chi.reference_converged)?;
    out.set_item("reference_residual", chi.reference_residual)?;
    out.set_item("reference_cycles", chi.reference_cycles)?;
    out.set_item("response_converged", chi.response_converged)?;
    out.set_item("response_iterations", chi.iterations)?;
    out.set_item("messages", Vec::<String>::new())?;
    let warnings = merge_warnings(&chi.warnings, lines);
    set_solve_report(
        py,
        Some(&out),
        Some(chi.converged),
        Some(chi.solver_residual),
        &warnings,
    )?;
    Ok(out)
}

/// Wavefunction stability analysis (design §17 STAB): the lowest
/// electronic-Hessian eigenvalues per channel with verdicts, plus the
/// opt-in follow-into-the-basin mechanism.
///
/// Report-only by default (`follow_unstable=False`): internal-real,
/// external-spin and external-complex channels on a restricted reference,
/// unrestricted-internal, external-complex and external-generalized on UHF.
/// With `follow_unstable=True`, every unstable internal channel is descended
/// (rotated guess + re-converged SCF, energy drop enforced) up to
/// `max_descents` times and the trajectory is reported. `follow_external=True`
/// does the same and then follows the lowest external instability into the
/// spinor SCF. Molecular and Γ-point cells.
///
/// Returns a dict: `stable` (bool), `unrestricted` (bool), `stabilized`
/// (bool), `channels` (list of {channel, lowest, verdict, resolution,
/// dominant, rotation_residual, converged, max_residual, warnings}),
/// `descents` (list of {channel, eigenvalue, theta, energy_before,
/// energy_after}), `generalized` (the spinor solution or None),
/// plus the design §2.2 report (`converged`, `max_residual`, `warnings`).
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    efield = None, cell = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    solvent = None, solvent_params = None, follow_unstable = false, max_descents = None,
    step_angle = None, tolerance = None, kpoints = None, follow_external = false, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn stability<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    efield: Option<[f64; 3]>,
    cell: Option<PyReadonlyArray2<'py, f64>>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    solvent: Option<String>,
    solvent_params: Option<String>,
    follow_unstable: bool,
    max_descents: Option<usize>,
    step_angle: Option<f64>,
    tolerance: Option<f64>,
    kpoints: Option<[usize; 3]>,
    follow_external: bool,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::response::stability::{
        StabilityOptions, StabilizeOptions, StabilizeReport, stability_from_state, stabilize,
    };
    let (calculator, molecule, options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        None,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let options = with_nn_model("stability", nn_model.as_deref(), &molecule, options)?;
    let molecule = match cell {
        Some(cell_view) => {
            let view = cell_view.as_array();
            if view.shape() != [3, 3] {
                return Err(PyValueError::new_err(format!(
                    "cell must have shape (3, 3), got {:?}",
                    view.shape()
                )));
            }
            let mut vectors = [[0.0; 3]; 3];
            for (row, out) in vectors.iter_mut().enumerate() {
                for (axis, value) in out.iter_mut().enumerate() {
                    *value = view[[row, axis]];
                }
            }
            let lattice = crate::periodic::Lattice::new(vectors).map_err(to_py_err)?;
            molecule.with_cell(lattice)
        }
        None => molecule,
    };
    // `kpoints` (0.4.1): the analysis of the k-grid state IS the analysis of
    // the N1×N2×N3 supercell at Γ (`kpoint_supercell`); an instability at a
    // grid k shows up there as a Γ instability of the supercell.
    if kpoints.is_some() && molecule.cell().is_none() {
        return Err(PyValueError::new_err(
            "kpoints needs a cell: a molecule has no Brillouin zone to sample",
        ));
    }
    let (molecule, cells) = kpoint_supercell(molecule, kpoints)?;
    let mut analysis_options = StabilityOptions::default();
    if let Some(tol) = tolerance {
        analysis_options.tolerance = tol;
    }
    // Report-only unless asked: following re-converges the SCF, so it is
    // behind the flag on every surface.
    let report = if follow_unstable || follow_external {
        let mut stab_options = StabilizeOptions {
            analysis: analysis_options,
            follow_external,
            ..StabilizeOptions::default()
        };
        if let Some(n) = max_descents {
            stab_options.max_descents = n;
        }
        if let Some(angle) = step_angle {
            stab_options.step_angle = angle;
        }
        let (report, _state) =
            stabilize(&calculator, &molecule, &options, &stab_options).map_err(to_py_err)?;
        report
    } else {
        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .map_err(to_py_err)?;
        let analysis =
            stability_from_state(&mut generated, &options, &analysis_options).map_err(to_py_err)?;
        StabilizeReport {
            initial: analysis.clone(),
            descents: Vec::new(),
            final_analysis: analysis.clone(),
            generalized: None,
            stabilized: analysis.stable,
            converged: analysis.converged,
            warnings: analysis.warnings.clone(),
        }
    };
    let out = PyDict::new(py);
    out.set_item("stable", report.final_analysis.stable)?;
    out.set_item("unrestricted", report.final_analysis.unrestricted)?;
    out.set_item("stabilized", report.stabilized)?;
    let channels = pyo3::types::PyList::empty(py);
    for rep in &report.final_analysis.reports {
        let entry = PyDict::new(py);
        entry.set_item("channel", rep.channel.id())?;
        entry.set_item("lowest", rep.lowest)?;
        entry.set_item(
            "verdict",
            match rep.verdict {
                crate::response::stability::StabilityVerdict::Stable => "stable",
                crate::response::stability::StabilityVerdict::Unstable { .. } => "unstable",
                crate::response::stability::StabilityVerdict::Indefinite { .. } => "indefinite",
            },
        )?;
        entry.set_item("resolution", rep.resolution)?;
        entry.set_item("converged", rep.converged)?;
        entry.set_item("max_residual", rep.max_residual)?;
        let dominant = pyo3::types::PyList::empty(py);
        for d in &rep.dominant {
            let item = PyDict::new(py);
            item.set_item("from", d.from)?;
            item.set_item("to", d.to)?;
            item.set_item("amplitude", d.amplitude)?;
            item.set_item(
                "spin",
                match d.channel {
                    crate::response::SpinChannel::Restricted => "restricted",
                    crate::response::SpinChannel::Alpha => "alpha",
                    crate::response::SpinChannel::Beta => "beta",
                },
            )?;
            dominant.append(item)?;
        }
        entry.set_item("dominant", dominant)?;
        entry.set_item("rotation_residual", rep.rotation_residual)?;
        entry.set_item("warnings", rep.warnings.clone())?;
        channels.append(entry)?;
    }
    out.set_item("channels", channels)?;
    let descents = pyo3::types::PyList::empty(py);
    for step in &report.descents {
        let item = PyDict::new(py);
        item.set_item("channel", step.channel.id())?;
        item.set_item("eigenvalue", step.eigenvalue)?;
        item.set_item("theta", step.theta)?;
        item.set_item("energy_before", step.energy_before)?;
        item.set_item("energy_after", step.energy_after)?;
        descents.append(item)?;
    }
    out.set_item("descents", descents)?;
    let generalized = match &report.generalized {
        Some(solution) => {
            let item = PyDict::new(py);
            item.set_item("channel", solution.channel.id())?;
            item.set_item("eigenvalue", solution.eigenvalue)?;
            item.set_item("theta", solution.theta)?;
            item.set_item("energy_before", solution.energy_before)?;
            item.set_item("energy_after", solution.energy_after)?;
            item.set_item("spin_squared", solution.spin_squared)?;
            item.set_item(
                "atomic_moments",
                solution
                    .atomic_moments
                    .iter()
                    .map(|moment| moment.to_vec())
                    .collect::<Vec<_>>(),
            )?;
            item.set_item(
                "imaginary_density_max_abs",
                solution.imaginary_density_max_abs,
            )?;
            item.set_item(
                "orbital_energies",
                solution.spinor.orbital_energies.clone(),
            )?;
            item.set_item("cycles", solution.spinor.cycles)?;
            item.set_item("converged", solution.converged)?;
            Some(item)
        }
        None => None,
    };
    out.set_item("generalized", generalized)?;
    set_solve_report(
        py,
        Some(&out),
        Some(report.converged),
        None,
        &report.warnings,
    )?;
    out.set_item("kpoints", kpoints.map(|grid| grid.to_vec()))?;
    out.set_item("cells", cells)?;
    Ok(out)
}

/// Run the k-point SCF a band-structure / DOS request needs, and report.
///
/// The k-SCF is the BvK supercell engine, so the PRIMITIVE cell is captured
/// before the replication replaces it: a k path must be expressed in the
/// primitive reciprocal lattice, and using the supercell's would shrink the
/// Brillouin zone by the grid factor and silently plot a fraction of the
/// requested path.
#[allow(clippy::too_many_arguments)]
fn run_bands_dos<'py>(
    py: Python<'py>,
    numbers: &PyReadonlyArray1<'py, i64>,
    positions: &PyReadonlyArray2<'py, f64>,
    cell: &PyReadonlyArray2<'py, f64>,
    kpoints: [usize; 3],
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    band_options: &crate::periodic::band_report::BandsDosOptions<'_>,
) -> PyResult<Bound<'py, PyDict>> {
    if kpoints.contains(&0) {
        return Err(PyValueError::new_err("kpoints entries must be at least 1"));
    }
    let (calculator, mut molecule, mut options) = periodic_setup(
        numbers,
        positions,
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
    )?;
    let primitive_cell = molecule.cell().cloned();
    if kpoints != [1, 1, 1] {
        molecule = crate::periodic::supercell(&molecule, kpoints).map_err(to_py_err)?;
    }
    options.kpoint_grid = Some(kpoints);
    // Bands and DOS read the converged F(T), S(T) and band energies only. The
    // geometry-derivative buffers (3N matrices per family on the BvK
    // supercell) were built here by default and never read: NaCl on a 4x4x4
    // grid (128 atoms) went past 9 GiB for `bands`, against 0.35 GiB for the
    // same energy-only SCF. The same functional, equal
    // to SCF convergence (not bit for bit: the buffer build reorders setup
    // arithmetic at round-off):
    // `band_report::tests::the_bands_do_not_depend_on_the_derivative_buffers`.
    options.include_derivative_buffers = false;
    let generated = calculator
        .generate_scf_state(&molecule, options.clone())
        .map_err(to_py_err)?;
    let report = crate::periodic::band_report::bands_and_dos(
        &generated,
        &molecule,
        primitive_cell.as_ref(),
        Some(kpoints),
        band_options,
    )
    .map_err(to_py_err)?;
    let out = band_channel_dict(py, &report)?;
    out.set_item(
        "beta",
        report.beta.as_ref().map(|beta| band_channel_dict(py, beta)).transpose()?,
    )?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    Ok(out)
}

/// One spin channel of a band report (or a closed shell).
fn band_channel_dict<'py>(
    py: Python<'py>,
    report: &crate::periodic::band_report::BandsDosReport,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("kpoint_grid", report.kpoint_grid.to_vec())?;
    out.set_item("fermi_level", report.fermi_level)?;
    out.set_item("band_character", report.band_character.as_str())?;
    out.set_item("signed_indirect_gap", report.signed_indirect_gap)?;
    out.set_item("direct_band_gap", report.direct_band_gap)?;
    out.set_item("valence_band_maximum", report.valence_band_maximum)?;
    out.set_item("conduction_band_minimum", report.conduction_band_minimum)?;
    out.set_item("valence_band_index", report.valence_band_index)?;
    out.set_item("conduction_band_index", report.conduction_band_index)?;
    match report.band_gap {
        Some(gap) => out.set_item("band_gap", gap)?,
        None => out.set_item("band_gap", py.None())?,
    }
    let fractional: Vec<Vec<f64>> = report
        .kpoints_fractional
        .iter()
        .map(|k| k.to_vec())
        .collect();
    out.set_item("kpoints_fractional", fractional)?;
    out.set_item(
        "kpoint_weights",
        PyArray1::from_vec(py, report.kpoint_weights.clone()),
    )?;
    out.set_item("scf_band_energies", report.scf_band_energies.clone())?;
    match &report.band_path {
        Some(path) => {
            let entry = PyDict::new(py);
            entry.set_item("spec", path.spec.clone())?;
            entry.set_item("distances", PyArray1::from_vec(py, path.distances.clone()))?;
            let cartesian: Vec<Vec<f64>> =
                path.kpoints_cartesian.iter().map(|k| k.to_vec()).collect();
            entry.set_item("kpoints_cartesian", cartesian)?;
            let fractional: Vec<Vec<f64>> =
                path.kpoints_fractional.iter().map(|k| k.to_vec()).collect();
            entry.set_item("kpoints_fractional", fractional)?;
            entry.set_item("energies", path.energies.clone())?;
            let ticks = pyo3::types::PyList::empty(py);
            for (index, label) in &path.ticks {
                let tick = PyDict::new(py);
                tick.set_item("index", *index)?;
                tick.set_item("label", label.clone())?;
                ticks.append(tick)?;
            }
            entry.set_item("ticks", ticks)?;
            out.set_item("band_path", entry)?;
        }
        None => out.set_item("band_path", py.None())?,
    }
    match &report.dos {
        Some(dos) => {
            let entry = PyDict::new(py);
            entry.set_item("energies", PyArray1::from_vec(py, dos.energies.clone()))?;
            entry.set_item("values", PyArray1::from_vec(py, dos.values.clone()))?;
            entry.set_item("fermi_level", dos.fermi_level)?;
            out.set_item("dos", entry)?;
        }
        None => out.set_item("dos", py.None())?,
    }
    Ok(out)
}

/// Band structure along a k path, Fourier-interpolated from a k-point SCF.
///
/// `path` is a `--bands` spec (`"G:0.5,0,0"`; `G`/`GAMMA` is the one label
/// resolved for you — conventional names like X or L are REFUSED because their
/// coordinates depend on the Bravais lattice and cell setting).
///
/// The resolution is the k GRID's, not the path's: a denser path smooths the
/// curve without adding information. Use a larger `kpoints` for that.
///
/// Returns a dict: `kpoint_grid`, `fermi_level`, `band_gap` (indirect on the
/// sampled grid; NEGATIVE means bands cross E_F), `kpoints_fractional`,
/// `kpoint_weights`, `scf_band_energies`, `band_path` ({spec, distances,
/// kpoints_cartesian, kpoints_fractional, energies, ticks}), `dos` (None),
/// `beta`, `messages`, `warnings`. With `uhf` > 0 (unpaired electrons per
/// primitive cell) every key but the last two describes the alpha channel and
/// `beta` is a dict of the same keys for the beta channel; otherwise `beta` is
/// None.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, path, kpoints = [2, 2, 2],
    points_per_segment = None, save = None, charge = 0, uhf = 0, params = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None))]
#[allow(clippy::too_many_arguments)]
fn bands<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    path: String,
    kpoints: [usize; 3],
    points_per_segment: Option<usize>,
    save: Option<String>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let save_path = save.as_ref().map(std::path::Path::new);
    let points_per_segment = points_per_segment.unwrap_or(crate::periodic::band_report::DEFAULT_BAND_PATH_POINTS);
    if points_per_segment < 2 {
        return Err(PyValueError::new_err("a band path needs at least two samples per segment"));
    }
    let band_options = crate::periodic::band_report::BandsDosOptions {
        band_path: Some(path.as_str()),
        points_per_segment,
        bands_save: save_path,
        dos: false,
        dos_broadening_ev: 0.1,
        dos_points: 2001,
        dos_save: None,
    };
    run_bands_dos(
        py,
        &numbers,
        &positions,
        &cell,
        kpoints,
        charge,
        uhf,
        params,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer,
        etemp,
        &band_options,
    )
}

/// Density of states, Gaussian-broadened over the SCF k grid
/// (states/Eh per primitive cell).
///
/// Broadened from the SCF k points ONLY, so a `broadening_ev` below the level
/// spacing resolves the SAMPLED LEVELS, not the true band structure.
///
/// Returns the same dict as `bands`, with `band_path` None and `dos`
/// {energies, values, fermi_level}.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, kpoints = [2, 2, 2],
    broadening_ev = 0.1, points = 2001, save = None, charge = 0, uhf = 0,
    params = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None))]
#[allow(clippy::too_many_arguments)]
fn dos<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    kpoints: [usize; 3],
    broadening_ev: f64,
    points: usize,
    save: Option<String>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let save_path = save.as_ref().map(std::path::Path::new);
    let band_options = crate::periodic::band_report::BandsDosOptions {
        band_path: None,
        points_per_segment: 20,
        bands_save: None,
        dos: true,
        dos_broadening_ev: broadening_ev,
        dos_points: points,
        dos_save: save_path,
    };
    run_bands_dos(
        py,
        &numbers,
        &positions,
        &cell,
        kpoints,
        charge,
        uhf,
        params,
        scf_max_cycles,
        scf_energy_tol,
        scf_density_tol,
        scf_residual_tol,
        mixer,
        etemp,
        &band_options,
    )
}

/// Write a Molden wavefunction file for one converged geometry. Molecular only.
///
/// Runs one SCF and builds the orbital REPORT at that run's OWN electronic
/// temperature and SCF density tolerance
/// (`output::orbitals::orbital_report_for_run`), then writes the file from the
/// converged state; returns the path it wrote. The distinction matters at a
/// finite `etemp`: `ElectronicState::orbital_analysis` fills an AUFBAU column
/// whatever the temperature, which carries the right electron count while
/// describing a different density, and the report route refills at the run's
/// kt and REFUSES to export a column that does not reproduce the SCF density.
/// The Molden format has no periodic Bloch wavefunction section this writer
/// supports, so a cell is refused rather than approximated.
#[pyfunction]
#[pyo3(signature = (numbers, positions, path, charge = 0, uhf = 0, params = None,
    efield = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn write_molden(
    numbers: PyReadonlyArray1<'_, i64>,
    positions: PyReadonlyArray2<'_, f64>,
    path: String,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    efield: Option<[f64; 3]>,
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
) -> PyResult<String> {
    let (calculator, molecule, options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("write_molden"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let generated = calculator
        .generate_scf_state(&molecule, options.clone())
        .map_err(to_py_err)?;
    // `orbital_analysis()` fills aufbau whatever the electronic temperature;
    // `orbital_report_for_run` refills at the run's own kt and judges the
    // column against the run's own SCF density tolerance (a mismatch is a
    // verdict on the report; the Molden writer below is what refuses it). And
    // the export goes through the CONVERGED STATE, so the `[GTO]` block is the
    // basis the coefficients actually belong to — reconstructing it from the
    // options alone can land on the EEQ-BC first guess while every
    // self-consistency check stays green.
    let report = crate::output::orbitals::orbital_report_for_run(
        &generated.electronic_state,
        options.resolved_electronic_kt(),
        options.scf.density_tolerance,
    )
    .map_err(to_py_err)?;
    crate::output::molden::write_molden_wavefunction_from_state(
        std::path::Path::new(&path),
        calculator.parameters(),
        &molecule,
        &options,
        &generated,
        &report.analysis,
    )
    .map_err(to_py_err)?;
    Ok(path)
}

/// Raw response derivatives: `U^F`, `dP/dF` and (when available) `dP/dR`.
/// Molecular only (the field coupling uses the position operator).
///
/// `dP/dR` is WITHHELD, with the reason in `messages`, for open shells (the
/// UCPHF geometry-response export is deferred). With `nn_model` it carries the
/// derivative of the network's shifts.
///
/// Returns a dict: `polarizability` (3, 3), `isotropic`, `dp_dfield`
/// (3, nao, nao), `u_restricted` / `u_alpha` / `u_beta` (3, nocc, nvirt or
/// None), `dp_alpha` / `dp_beta` (or None), `dp_dr` (3N, nao, nao or None),
/// `written` (paths), `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    save_prefix = None, nn_model = None, efield = None, scf_max_cycles = None,
    scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None,
    mixer = None, etemp = None, solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn response_derivatives<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    save_prefix: Option<String>,
    nn_model: Option<String>,
    efield: Option<[f64; 3]>,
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
    let (calculator, molecule, options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("response_derivatives"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let options = with_nn_model("response_derivatives", nn_model.as_deref(), &molecule, options)?;
    let prefix = save_prefix.as_ref().map(std::path::Path::new);
    let (built, solver_lines) = capture_solver_warnings(|| {
        crate::response::derivatives::response_derivatives(&calculator, &molecule, &options, prefix)
    });
    let report = built.map_err(to_py_err)?;
    let out = PyDict::new(py);
    let rows: Vec<Vec<f64>> = report
        .polarizability
        .tensor
        .iter()
        .map(|row| row.to_vec())
        .collect();
    out.set_item(
        "polarizability",
        PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))?,
    )?;
    out.set_item("isotropic", report.polarizability.isotropic())?;
    out.set_item("dp_dfield", matrices_to_nested(&report.field.dp_dfield))?;
    for (key, value) in [
        ("u_restricted", &report.field.u_restricted),
        ("u_alpha", &report.field.u_alpha),
        ("u_beta", &report.field.u_beta),
        ("dp_alpha", &report.field.dp_alpha),
        ("dp_beta", &report.field.dp_beta),
    ] {
        match value {
            Some(matrices) => out.set_item(key, matrices_to_nested(matrices))?,
            None => out.set_item(key, py.None())?,
        }
    }
    match &report.density_geometry {
        Some(matrices) => out.set_item("dp_dr", matrices_to_nested(matrices))?,
        None => out.set_item("dp_dr", py.None())?,
    }
    out.set_item(
        "written",
        report
            .written
            .iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>(),
    )?;
    set_report_log(&out, &report.messages, &report.warnings)?;
    // These ARE the response amplitudes, so a capped or stalled CPHF makes
    // every array in this dict wrong (design §2.2). The flag is the
    // polarizability's own — the same field solves produced `dp_dfield` and
    // `u_restricted` — not an inference from the captured lines.
    set_solve_report(
        py,
        Some(&out),
        Some(report.polarizability.converged),
        Some(report.polarizability.max_cg_residual),
        &solver_lines,
    )?;
    Ok(out)
}

/// DC-g-xTB (divide-and-conquer SCF), EXPERIMENTAL. Molecular only.
///
/// The reported energy is a FREE energy `A = E - T*S_el` — the quantity the
/// method is stationary in. Read `warnings`: smooth partitioning carries an
/// over-binding bias that does NOT cancel between a complex and its fragments,
/// and the DC gradient is approximate because the Yang-Lee DC energy is not
/// variational.
///
/// `preset` is None / 'conservative' / 'delocalized' (the last carries a
/// 3000 K electronic temperature as part of the preset; an explicit
/// `etemp` in KELVIN still wins). `smooth` is 'becke:K' or 'erf:SIGMA'
/// (sigma in Angstrom).
///
/// Returns a dict: `energy` (E, all terms), `free_energy` (THE DC energy),
/// `entropy_term`, `fermi_level`, `gradient` (N, 3), `subsystems`,
/// `subsystem_orbital_counts`, `ao_count`, `electronic_kt`,
/// `central_radius_angstrom`, `buffer_radius_angstrom`, `messages`,
/// `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    preset = None, central_angstrom = None, buffer_angstrom = None,
    smooth = None, efield = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn divide_conquer<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    preset: Option<String>,
    central_angstrom: Option<f64>,
    buffer_angstrom: Option<f64>,
    smooth: Option<String>,
    efield: Option<[f64; 3]>,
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
    // `etemp` reaches the SCF options in Kelvin like everywhere else in this
    // module; DC additionally needs the SAME temperature as its global filling
    // temperature (Hartree), which is what `dc_report` takes.
    let electronic_kt = etemp.map(|kelvin| kelvin * crate::scf::KT_PER_KELVIN);
    let (calculator, molecule, mut options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("divide_conquer"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    options.include_derivative_buffers = true;
    let report = crate::dc::dc_report(
        &calculator,
        &molecule,
        &options,
        preset.as_deref(),
        central_angstrom,
        buffer_angstrom,
        smooth.as_deref(),
        electronic_kt,
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    // ONE writer for the DC items, shared with `periodic_dc` below, so the
    // molecular and periodic surfaces cannot drift into reporting the same
    // run under different key names or units.
    set_dc_calculation_items(py, &out, &report)?;
    // design §2.2: `converged` is now on the dict (it was absent, so a run under
    // `permit_unconverged_scf` — or one whose outer SCC loop ran out of cycles
    // without the SCF failing — looked exactly like a converged one here).
    set_report_and_solve(
        py,
        &out,
        &report.messages,
        &report.warnings,
        report.converged,
        None,
    )?;
    Ok(out)
}

// ===========================================================================
// design §11c surface wiring,: The piezoelectric response piezoelectricity, the design §9
// spin response, α(ω) and the orbital JSON export.
// ===========================================================================

/// A `3 x 6` Voigt block (polarization rows, Voigt strain columns) as nested
/// lists — `np.asarray(...)` gives `(3, 6)`.
fn voigt3x6(rows: &[[f64; 6]; 3]) -> Vec<Vec<f64>> {
    rows.iter().map(|row| row.to_vec()).collect()
}

/// The `3 x 6` boolean determination mask as nested lists.
fn voigt3x6_flags(rows: &[[bool; 6]; 3]) -> Vec<Vec<bool>> {
    rows.iter().map(|row| row.to_vec()).collect()
}

/// A `6 x 6` Voigt matrix as nested lists.
fn voigt6x6(rows: &[[f64; 6]; 6]) -> Vec<Vec<f64>> {
    rows.iter().map(|row| row.to_vec()).collect()
}

/// The PROPER piezoelectric tensor `e` of one primitive cell (the piezoelectric response,
/// theory §19). Periodic, 3D bulk, closed shell.
///
/// `e_{α,I}` in `e/bohr²`, polarization rows `α = (x, y, z)`, Voigt strain
/// columns `I = (xx, yy, zz, yz, xz, xy)` in the ENGINEERING amplitude
/// convention. `clamped_c_per_m2` is the same tensor in C/m².
///
/// The route is the strain finite difference of the REDUCED Berry phase with
/// the prefactor held at the unstrained cell, plus the AES atomic-dipole leg;
/// both legs are returned separately (`phase_leg`, `aes_leg`) on purpose,
/// because a route that DROPS the AES leg still passes every symmetry gate.
/// `improper` is what differentiating `P(ε)` naively gives, `convective` is
/// the term between the two, and `route_deviation` is `max |clamped −
/// (improper − convective)|`: the algebra of theory §19.3 as a measured
/// number rather than a claim.
///
/// **Read `column_determined` (3, 6).** `P` is a Wilson-loop phase, so a
/// lattice direction with fewer than three BvK divisions carries NO string and
/// the Cartesian components that depend on it are UNDETERMINED. Such entries
/// are left at zero and named in `warnings`; a caller that reads `clamped`
/// alone cannot tell that zero from a symmetry zero. `replication=(3, 3, 3)`
/// (the default) determines all three rows of a 3D bulk; a chain with vacuum
/// needs `(3, 1, 1)` plus `columns` restricted to the normal strains, because
/// a shear tilts the vacuum vectors and makes the determined row undetermined
/// on that column.
///
/// `columns` (6 bools, default all true) selects the Voigt columns to probe;
/// a column left out costs no SCF and stays zero — and its
/// `column_determined` entry is `False`, so "not asked for" and "not
/// determined" are the same typed statement rather than two different zeros.
///
/// `relax_ions=True` adds the internal-strain (relaxed-ion) correction: it
/// needs the first-principles Born charges, the internal-strain tensor `Λ` and
/// the Γ Hessian, and REFUSES a reference geometry that is not at internal
/// equilibrium (largest residual force above `1e-4` Eh/bohr).
/// `strain_charge=True` also builds `d = e·C⁻¹` (returned in `e·bohr/Eh` and
/// in pC/N), which costs the elastic constants as well.
///
/// Returns a dict: `clamped`, `clamped_c_per_m2`, `phase_leg`, `aes_leg`,
/// `improper`, `convective` (all (3, 6)), `relaxed` / `relaxed_c_per_m2` /
/// `relaxed_correction` (or `None`), `strain_charge` /
/// `strain_charge_pc_per_n` / `strain_charge_kind` / `strain_charge_residual`
/// (or `None`), `elastic_constants` ((6, 6) Eh/bohr³, or `None`),
/// `route_deviation`, `ionic_phase_drift`, `determined` (3,),
/// `column_determined` (3, 6), `polarization` (the reference `P`, 3),
/// `polarization_quantum` (3, 3), `replication`, `volume`, `strain_step`,
/// `basis`, `frame`, `relaxed_diagnostics` (or `None`), `provenance`,
/// `converged`, `max_residual`, `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, replication = [3, 3, 3],
    strain_step = 1.0e-3, relax_ions = false, strain_charge = false,
    columns = None, charge = 0, uhf = 0, params = None, scf_max_cycles = None,
    scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None,
    mixer = None, etemp = None, nn_model = None))]
#[allow(clippy::too_many_arguments)]
fn piezoelectric_tensor<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    replication: [usize; 3],
    strain_step: f64,
    relax_ions: bool,
    strain_charge: bool,
    columns: Option<[bool; 6]>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    nn_model: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    check_replication(replication)?;
    let (calculator, molecule, options) = periodic_setup(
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
    let options = with_nn_model("piezoelectric_tensor", nn_model.as_deref(), &molecule, options)?;
    let piezo_options = crate::elastic::piezo::PiezoOptions {
        replication,
        strain_step,
        columns: columns.unwrap_or([true; 6]),
        relax_ions,
        strain_charge,
        ..crate::elastic::piezo::PiezoOptions::default()
    };
    let tensor = crate::elastic::piezo::piezoelectric_tensor(
        &calculator,
        &molecule,
        &options,
        &piezo_options,
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("clamped", voigt3x6(&tensor.clamped))?;
    out.set_item("clamped_c_per_m2", voigt3x6(&tensor.clamped_c_per_m2()))?;
    out.set_item("phase_leg", voigt3x6(&tensor.phase_leg))?;
    out.set_item("aes_leg", voigt3x6(&tensor.aes_leg))?;
    out.set_item("improper", voigt3x6(&tensor.improper))?;
    out.set_item("convective", voigt3x6(&tensor.convective))?;
    out.set_item("route_deviation", tensor.route_deviation)?;
    out.set_item("ionic_phase_drift", tensor.ionic_phase_drift)?;
    match &tensor.relaxed {
        Some(relaxed) => {
            out.set_item("relaxed", voigt3x6(&relaxed.tensor))?;
            out.set_item("relaxed_correction", voigt3x6(&relaxed.correction))?;
            out.set_item(
                "relaxed_c_per_m2",
                tensor.relaxed_c_per_m2().as_ref().map(voigt3x6),
            )?;
            let diagnostics = PyDict::new(py);
            diagnostics.set_item("acoustic_residual", relaxed.acoustic_residual)?;
            diagnostics.set_item("modes_kept", relaxed.modes_kept)?;
            diagnostics.set_item("residual_force", relaxed.residual_force)?;
            out.set_item("relaxed_diagnostics", diagnostics)?;
        }
        None => {
            out.set_item("relaxed", py.None())?;
            out.set_item("relaxed_correction", py.None())?;
            out.set_item("relaxed_c_per_m2", py.None())?;
            out.set_item("relaxed_diagnostics", py.None())?;
        }
    }
    out.set_item("strain_charge", tensor.strain_charge.as_ref().map(voigt3x6))?;
    out.set_item(
        "strain_charge_pc_per_n",
        tensor.strain_charge_pc_per_n().as_ref().map(voigt3x6),
    )?;
    out.set_item("strain_charge_kind", tensor.strain_charge_kind)?;
    out.set_item("strain_charge_residual", tensor.strain_charge_residual)?;
    out.set_item(
        "elastic_constants",
        tensor.elastic_constants.as_ref().map(voigt6x6),
    )?;
    out.set_item("determined", tensor.determined.to_vec())?;
    out.set_item(
        "column_determined",
        voigt3x6_flags(&tensor.column_determined),
    )?;
    out.set_item("polarization", tensor.polarization.total.to_vec())?;
    out.set_item(
        "polarization_quantum",
        tensor3x3(&tensor.polarization.quantum),
    )?;
    out.set_item("replication", tensor.replication.to_vec())?;
    out.set_item("volume", tensor.volume)?;
    out.set_item("strain_step", tensor.strain_step)?;
    out.set_item("basis", format!("{:?}", tensor.basis))?;
    out.set_item("frame", format!("{:?}", tensor.frame))?;
    out.set_item("provenance", format!("{:?}", tensor.provenance))?;
    set_report_log(&out, &tensor.messages, &tensor.warnings)?;
    set_solve_report(
        py,
        Some(&out),
        Some(tensor.converged),
        None,
        &tensor.warnings,
    )?;
    Ok(out)
}

/// The local spin susceptibility `χ_spin(A, A') = ∂m_A/∂h_{A'}` (design §9.1),
/// shell-resolved and atom-resolved. Molecular, `kT = 0`.
///
/// `chi` is `(nshell, nshell)` in atomic units and `chi_atoms` is its
/// contraction `(nat, nat)`; `shell_atoms` is the shell→atom map, so a caller
/// can redo the contraction rather than re-derive it. A CLOSED-SHELL
/// reference has a degenerate triplet, so one `s_z` solve supplies the whole
/// response (`reference = "rhf-triplet"`); an open-shell one solves the α and
/// β channels independently (`reference = "uhf"`).
///
/// Two identities come back as MEASURED numbers rather than as comments.
/// `sum_rule_residual` is `max_A |Σ_{A'} χ(A, A')|`: summing the local
/// perturbations rebuilds the UNIFORM one, whose occupied–virtual block
/// vanishes, so it is exactly zero in exact arithmetic — compare it against
/// `max_abs`, the scale of the matrix. `symmetry_residual` is
/// `max |χ(A,A') − χ(A',A)|`; the matrix is built ASYMMETRICALLY (row from
/// the density response, column from the solve) and the Maxwell relation is
/// asserted, never imposed. The diagonal is NEGATIVE: the perturbation raises
/// the α levels where `h > 0`.
///
/// Returns a dict: `chi`, `chi_atoms`, `shell_atoms`, `reference`,
/// `sum_rule_residual`, `symmetry_residual`, `max_abs`, `provenance`,
/// `converged`, `max_residual`, `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    efield = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    solvent = None, solvent_params = None, response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn spin_susceptibility<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    efield: Option<[f64; 3]>,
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
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("spin_susceptibility"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let options = with_nn_model("spin_susceptibility", nn_model.as_deref(), &molecule, options)?;
    let solver_config = response_solver_config(ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: response_accept_residual,
        divergence_factor: response_divergence_factor,
        min_denominator: response_min_denominator,
        preconditioner_floor: response_preconditioner_floor,
    })?;
    let (solved, lines) = capture_solver_warnings(|| {
        let mut generated = calculator.generate_scf_state(&molecule, options.clone())?;
        let chi = crate::spin::collinear::local_spin_susceptibility_with_config(
            &mut generated,
            &options,
            &solver_config,
        )?;
        let atoms = chi.atom_resolved(molecule.len())?;
        Ok::<_, crate::error::GxtbError>((chi, atoms))
    });
    let (chi, chi_atoms) = solved.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("chi", matrix_to_array(py, &chi.chi))?;
    out.set_item("chi_atoms", matrix_to_array(py, &chi_atoms))?;
    out.set_item("shell_atoms", chi.shell_atoms.clone())?;
    out.set_item("reference", spin_reference_label(chi.reference))?;
    out.set_item("sum_rule_residual", chi.sum_rule_residual())?;
    out.set_item("symmetry_residual", chi.symmetry_residual())?;
    out.set_item("max_abs", chi.max_abs())?;
    out.set_item("provenance", format!("{:?}", chi.provenance))?;
    out.set_item("messages", Vec::<String>::new())?;
    let warnings = merge_warnings(&chi.warnings, lines);
    set_solve_report(py, Some(&out), Some(chi.converged), None, &warnings)?;
    Ok(out)
}

/// The UNIFORM (Pauli) spin susceptibility `chi = dM/dh` at finite electronic
/// temperature — design §9.1's deferred item, in design §19.3's `B^spin_z`,
/// `q = 0`, Fermi-smeared cell.
///
/// **This is not `spin_susceptibility`.** That one reports the atom-resolved
/// LOCAL `chi(A,A')`; this is one number, and the difference between them is
/// the particle constraint rather than the resolution. Holding `N_alpha` and
/// `N_beta` separately — which is what the unrestricted SCF converges under —
/// lets the two Fermi levels absorb the Zeeman shift completely, and `chi` is
/// then exactly zero. The Pauli question holds only the TOTAL `N` with one
/// shared level, so electrons flow between the channels.
///
/// `independent_particle` is the same solve with the coupled kernel switched
/// off. It is a KNOWN-WRONG value for an interacting system and is returned
/// anyway, so that the kernel's share is a measurement instead of a claim.
/// `delta_mu` is returned for the same reason: it vanishes by the alpha/beta
/// antisymmetry of the perturbation on a restricted reference, and returning
/// it is what makes that an observation rather than an assumption.
///
/// Needs a RESTRICTED reference (`uhf = 0`); an unrestricted one is refused,
/// because it is not stationary in the magnetization. At `etemp = 0` there
/// are no diagonal unknowns and `chi` is exactly `0.0`, reported with
/// `diagonal_unknowns = 0` rather than as a failure.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    efield = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    solvent = None, solvent_params = None, response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn pauli_susceptibility<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    efield: Option<[f64; 3]>,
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
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("pauli_susceptibility"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let options = with_nn_model("pauli_susceptibility", nn_model.as_deref(), &molecule, options)?;
    let solver_config = response_solver_config(ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: response_accept_residual,
        divergence_factor: response_divergence_factor,
        min_denominator: response_min_denominator,
        preconditioner_floor: response_preconditioner_floor,
    })?;
    let (solved, lines) = capture_solver_warnings(|| {
        let mut generated = calculator.generate_scf_state(&molecule, options.clone())?;
        crate::response::pauli::pauli_spin_susceptibility(&mut generated, &options, &solver_config)
    });
    let chi = solved.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("chi", chi.chi)?;
    out.set_item("independent_particle", chi.independent_particle)?;
    out.set_item("delta_mu", chi.delta_mu)?;
    out.set_item("delta_n_alpha", chi.delta_n_alpha)?;
    out.set_item("delta_n_beta", chi.delta_n_beta)?;
    out.set_item("fermi_dos_alpha", chi.fermi_dos_alpha)?;
    out.set_item("fermi_dos_beta", chi.fermi_dos_beta)?;
    out.set_item("diagonal_unknowns", chi.diagonal_unknowns)?;
    out.set_item("kt", chi.kt)?;
    out.set_item("residual", chi.residual)?;
    out.set_item("iterations", chi.iterations)?;
    out.set_item("provenance", format!("{:?}", chi.provenance))?;
    out.set_item("messages", Vec::<String>::new())?;
    let warnings = merge_warnings(&chi.warnings, lines);
    set_solve_report(py, Some(&out), Some(chi.converged), None, &warnings)?;
    Ok(out)
}

/// The FERMI-CONTACT channel of the indirect nuclear spin–spin coupling
/// (design §9.2), for every ordered nucleus pair. Molecular, `kT = 0`.
///
/// **This is not `J`.** `K^FC` is one of four channels; SD, PSO and DSO are
/// typed as DEFERRED (each pair carries `sd_deferred` / `pso_deferred` /
/// `dso_deferred` naming the stage and what is missing), so `is_complete` is
/// `False` and `j_hz` is `None` for every pair. The honest partial number is
/// `fc_j_hz` — the Fermi-contact channel ALONE in hertz — which is `None`
/// unless BOTH nuclei have a tabulated magnetic isotope. Summing a deferred
/// channel as zero is exactly the failure the typed absence exists to
/// prevent.
///
/// `fc` is the reduced coupling `K^FC_{NN'}` in atomic units.
/// `fermi_contact_symmetry_residual` is `max |K^FC_{NN'} − K^FC_{N'N}|` over
/// the pairs present in both orders — a Maxwell relation asserted, not
/// imposed, because the matrix is built asymmetrically — and is `None` rather
/// than `0.0` when fewer than two ordered pairs carry a value.
/// `fermi_contact_scale` is `max |K^FC|`, so the residual can be read against
/// the scale of the thing it bounds.
///
/// Returns a dict: `pairs` (list of {`atoms`, `isotopes`, `g_factors`, `fc`,
/// `fc_j_hz`, `j_hz`, `is_complete`, `sd_deferred`, `pso_deferred`,
/// `dso_deferred`}), `reference`, `fermi_contact_symmetry_residual`,
/// `fermi_contact_scale`, `symmetry_residual`, `provenance`, `converged`,
/// `max_residual`, `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    efield = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    solvent = None, solvent_params = None, response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn fermi_contact_couplings<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    efield: Option<[f64; 3]>,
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
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("fermi_contact_couplings"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let options = with_nn_model("fermi_contact_couplings", nn_model.as_deref(), &molecule, options)?;
    let solver_config = response_solver_config(ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: response_accept_residual,
        divergence_factor: response_divergence_factor,
        min_denominator: response_min_denominator,
        preconditioner_floor: response_preconditioner_floor,
    })?;
    let (solved, lines) = capture_solver_warnings(|| {
        let mut generated = calculator.generate_scf_state(&molecule, options.clone())?;
        let reference = crate::spin::coupling::coupling_reference(&generated);
        let couplings = crate::spin::coupling::fermi_contact_couplings_with_config(
            calculator.parameters(),
            &mut generated,
            &options,
            &solver_config,
        )?;
        Ok::<_, crate::error::GxtbError>((couplings, reference))
    });
    let (couplings, reference) = solved.map_err(to_py_err)?;
    let out = PyDict::new(py);
    let pairs = pyo3::types::PyList::empty(py);
    for pair in &couplings.pairs {
        let entry = PyDict::new(py);
        entry.set_item("atoms", vec![pair.atoms.0, pair.atoms.1])?;
        let labels: Vec<Option<&str>> = vec![
            pair.isotopes.0.map(|isotope| isotope.label),
            pair.isotopes.1.map(|isotope| isotope.label),
        ];
        entry.set_item("isotopes", labels)?;
        let factors: Vec<Option<f64>> = vec![
            pair.isotopes.0.map(|isotope| isotope.g_factor),
            pair.isotopes.1.map(|isotope| isotope.g_factor),
        ];
        entry.set_item("g_factors", factors)?;
        entry.set_item("fc", pair.fc.value())?;
        entry.set_item("fc_j_hz", pair.fermi_contact_only_j_hz())?;
        entry.set_item("j_hz", pair.j_hz)?;
        entry.set_item("is_complete", pair.is_complete())?;
        for (key, channel) in [
            ("sd_deferred", pair.sd),
            ("pso_deferred", pair.pso),
            ("dso_deferred", pair.dso),
        ] {
            match channel {
                crate::spin::coupling::ChannelValue::Computed(_) => {
                    entry.set_item(key, py.None())?;
                }
                crate::spin::coupling::ChannelValue::Deferred { stage, reason } => {
                    entry.set_item(key, format!("{stage}: {reason}"))?;
                }
            }
        }
        pairs.append(entry)?;
    }
    out.set_item("pairs", pairs)?;
    out.set_item("reference", spin_reference_label(reference))?;
    out.set_item(
        "fermi_contact_symmetry_residual",
        couplings.fermi_contact_symmetry_residual(),
    )?;
    out.set_item("fermi_contact_scale", couplings.fermi_contact_scale())?;
    out.set_item("symmetry_residual", couplings.symmetry_residual())?;
    out.set_item("provenance", format!("{:?}", couplings.provenance))?;
    out.set_item("messages", Vec::<String>::new())?;
    let warnings = merge_warnings(&couplings.warnings, lines);
    set_solve_report(py, Some(&out), Some(couplings.converged), None, &warnings)?;
    Ok(out)
}

/// Orbital NMR shielding tensors `σ_ab = ∂²E/∂B_a∂m_b` (ppm) of every nucleus
/// for a restricted or collinear UHF molecule at fixed spin populations.
///
/// The non-stationary 2n+1 on the field response `U^B` (the three solves the
/// magnetizability uses) with the PSO, pair-midpoint DSO and GIAO cross terms,
/// on the pair-midpoint London Hamiltonian with the declared `T^mag` model
/// extension. `tmag=False` is refused: without `T^mag` a nuclear moment couples
/// to nothing, and zeros are not a shielding. `cell` (bohr) and `kpoints`
/// select a bulk insulator and return the nuclei of one primitive cell.
///
/// `[experimental]`: gated by identities (the interchange route through the
/// moment responses, translation invariance, the one-centre closed form, a
/// finite-`B` oracle). g-xTB has no core shells, so heavy nuclei miss their
/// core shielding.
///
/// Returns a dict: `atoms` (list of {`atom_index`, `atomic_number`,
/// `sigma_ppm` (3x3), `sigma_iso_ppm`, `anisotropy_ppm`, `diamagnetic_ppm`,
/// `giao_cross_ppm`, `paramagnetic_ppm`}), `model`, `gauge_origin`,
/// `provenance`, `converged`, `max_residual`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    tmag = true, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    solvent = None, solvent_params = None, response_max_iterations = None,
    response_tolerance = None, response_accept_residual = None,
    response_divergence_factor = None, response_min_denominator = None,
    response_preconditioner_floor = None, cell = None, kpoints = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn nmr_shieldings<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    tmag: bool,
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
    cell: Option<PyReadonlyArray2<'py, f64>>,
    kpoints: Option<[usize; 3]>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::magnetic::MagneticModel;
    let (calculator, molecule, options) = property_setup(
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
        None,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let mut options = with_nn_model("nmr_shieldings", nn_model.as_deref(), &molecule, options)?;

    let molecule = on_crystal(molecule, &mut options, cell.as_ref(), kpoints)?;
    let solver_config = response_solver_config(ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: response_accept_residual,
        divergence_factor: response_divergence_factor,
        min_denominator: response_min_denominator,
        preconditioner_floor: response_preconditioner_floor,
    })?;
    let model = if tmag {
        MagneticModel::LondonPhasePlusTmag
    } else {
        MagneticModel::LondonPhaseInheritance
    };
    let (solved, lines) = capture_solver_warnings(|| {
        let generated = calculator.generate_scf_state(&molecule, options.clone())?;
        let mut result = crate::magnetic::nmr_shieldings_with_config(
            &generated,
            &options,
            model,
            &solver_config,
        )?;
        crate::magnetic::add_restoring_shieldings(
            &calculator,
            &molecule,
            &options,
            &solver_config,
            &mut result,
        )?;
        Ok::<_, crate::error::GxtbError>(result)
    });
    let result = solved.map_err(to_py_err)?;
    let iso = |t: &[[f64; 3]; 3]| (t[0][0] + t[1][1] + t[2][2]) / 3.0;
    let out = PyDict::new(py);
    let atoms = pyo3::types::PyList::empty(py);
    for atom in &result.atoms {
        let entry = PyDict::new(py);
        entry.set_item("atom_index", atom.atom_index)?;
        entry.set_item("atomic_number", atom.atomic_number)?;
        entry.set_item("sigma_ppm", tensor3x3(&atom.sigma_ppm))?;
        entry.set_item("sigma_iso_ppm", iso(&atom.sigma_ppm))?;
        entry.set_item("anisotropy_ppm", atom.anisotropy_ppm())?;
        match &atom.breakdown {
            Some(breakdown) => {
                entry.set_item("diamagnetic_ppm", tensor3x3(&breakdown.diamagnetic_ppm))?;
                entry.set_item("giao_cross_ppm", tensor3x3(&breakdown.giao_cross_ppm))?;
                entry.set_item("paramagnetic_ppm", tensor3x3(&breakdown.paramagnetic_ppm))?;
            }
            None => {
                entry.set_item("diamagnetic_ppm", py.None())?;
                entry.set_item("giao_cross_ppm", py.None())?;
                entry.set_item("paramagnetic_ppm", py.None())?;
            }
        }
        atoms.append(entry)?;
    }
    out.set_item("atoms", atoms)?;
    out.set_item("model", format!("{:?}", result.model))?;
    out.set_item("gauge_origin", result.gauge_origin.to_vec())?;
    out.set_item("provenance", format!("{:?}", result.provenance))?;
    let warnings = merge_warnings(&result.warnings, lines);
    set_solve_report(py, Some(&out), Some(result.converged), None, &warnings)?;
    Ok(out)
}

/// The FULL isotropic indirect nuclear spin-spin coupling `J` (design §9.2,
/// nuclear-moment perturbations and J coupling) per ordered DISTINCT nucleus pair: Fermi contact and spin dipole
/// (triplet responses), paramagnetic spin-orbit (the imaginary response) and
/// diamagnetic spin-orbit (Becke quadrature). For collinear UHF molecules the
/// response holds the total spin direction along Cartesian z.
///
/// The FOUR CHANNELS ARE REPORTED SEPARATELY as well as summed: `fc`, `sd`,
/// `pso`, `dso` and `k_total` are ISOTROPIC reduced couplings in a.u.; `j_hz`
/// and `j_anisotropy_hz` are in HERTZ and are `None` unless both nuclei have a
/// tabulated magnetic isotope. `k_tensors_au` carries the per-channel 3×3
/// reduced tensors `K_αβ = ∂²E/∂m_{N,α}∂m_{N',β}` (a.u.) — including
/// `fc_sd_cross`, the FC–SD cross term, which can contribute to the
/// isotropic UHF result — plus `antisymmetry`, the size of `K_αβ − K_βα`.
/// `symmetry_residual` is `max |J_NN' − J_N'N|` in Hz (both orders
/// computed from independent arithmetic). `dso_grid` carries the quadrature's
/// convergence over its three grid levels, with the electron-count check.
///
/// `[experimental]`: gated by identities. The FC channel additionally carries
/// a `MODEL [j fc]` line in `warnings` on EVERY call — the minimal q-vSZP
/// valence basis has no core `s` shell and no nuclear cusp, so the contact
/// density is a model surrogate for `|ψ(0)|²`; the operator normalization
/// itself is arbitrated against a Richardson-ladder finite-FC-field oracle.
///
/// Returns a dict: `pairs` (list of {`atoms`, `isotopes`, `g_factors`, `fc`,
/// `sd`, `pso`, `dso`, `k_total`, `j_hz`, `k_tensors_au`, `j_tensor_hz`,
/// `j_anisotropy_hz`}), `reference`, `symmetry_residual`,
/// `dso_grid` ({`levels`: [{`radial`, `polar`, `points`,
/// `electron_count_error`, `max_abs_au`}], `max_change_au`, `scale_au`}),
/// `provenance`, `messages`, `converged`, `max_residual`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    efield = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    solvent = None, solvent_params = None, response_max_iterations = None,
    response_tolerance = None, response_accept_residual = None,
    response_divergence_factor = None, response_min_denominator = None,
    response_preconditioner_floor = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn spin_spin_couplings<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    efield: Option<[f64; 3]>,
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
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("spin_spin_couplings"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let options = with_nn_model("spin_spin_couplings", nn_model.as_deref(), &molecule, options)?;
    let solver_config = response_solver_config(ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: response_accept_residual,
        divergence_factor: response_divergence_factor,
        min_denominator: response_min_denominator,
        preconditioner_floor: response_preconditioner_floor,
    })?;
    let (solved, lines) = capture_solver_warnings(|| {
        let mut generated = calculator.generate_scf_state(&molecule, options.clone())?;
        let reference = crate::spin::coupling::coupling_reference(&generated);
        let couplings = crate::spin::coupling::spin_spin_couplings_with_config(
            calculator.parameters(),
            &mut generated,
            &options,
            &solver_config,
        )?;
        Ok::<_, crate::error::GxtbError>((couplings, reference))
    });
    let (couplings, reference) = solved.map_err(to_py_err)?;
    let out = PyDict::new(py);
    let pairs = pyo3::types::PyList::empty(py);
    for pair in &couplings.pairs {
        let entry = PyDict::new(py);
        entry.set_item("atoms", vec![pair.atoms.0, pair.atoms.1])?;
        let labels: Vec<Option<&str>> = vec![
            pair.isotopes.0.map(|isotope| isotope.label),
            pair.isotopes.1.map(|isotope| isotope.label),
        ];
        entry.set_item("isotopes", labels)?;
        let factors: Vec<Option<f64>> = vec![
            pair.isotopes.0.map(|isotope| isotope.g_factor),
            pair.isotopes.1.map(|isotope| isotope.g_factor),
        ];
        entry.set_item("g_factors", factors)?;
        entry.set_item("fc", pair.fc.value())?;
        entry.set_item("sd", pair.sd.value())?;
        entry.set_item("pso", pair.pso.value())?;
        entry.set_item("dso", pair.dso.value())?;
        entry.set_item("k_total", pair.reduced_total_au())?;
        entry.set_item("j_hz", pair.j_hz)?;
        // Per-channel reduced tensors and the FC–SD cross term in a.u.,
        // plus the total J tensor and its anisotropy in Hz.
        let rows = |t: [[f64; 3]; 3]| -> Vec<Vec<f64>> { t.iter().map(|r| r.to_vec()).collect() };
        match pair.tensors {
            Some(tensors) => {
                let block = PyDict::new(py);
                block.set_item("fc", rows(tensors.fc))?;
                block.set_item("fc_sd_cross", rows(tensors.fc_sd_cross))?;
                block.set_item("sd", rows(tensors.sd))?;
                block.set_item("pso", rows(tensors.pso))?;
                block.set_item("dso", rows(tensors.dso))?;
                block.set_item("total", rows(tensors.total()))?;
                block.set_item("antisymmetry", tensors.antisymmetry())?;
                entry.set_item("k_tensors_au", block)?;
            }
            None => entry.set_item("k_tensors_au", py.None())?,
        }
        entry.set_item("j_tensor_hz", pair.j_tensor_hz().map(rows))?;
        entry.set_item("j_anisotropy_hz", pair.j_anisotropy_hz())?;
        pairs.append(entry)?;
    }
    out.set_item("pairs", pairs)?;
    out.set_item("reference", spin_reference_label(reference))?;
    out.set_item("symmetry_residual", couplings.symmetry_residual())?;
    match &couplings.dso_grid {
        Some(grid) => {
            let report = PyDict::new(py);
            let levels = pyo3::types::PyList::empty(py);
            for level in &grid.levels {
                let entry = PyDict::new(py);
                entry.set_item("radial", level.level.radial)?;
                entry.set_item("polar", level.level.polar)?;
                entry.set_item("points", level.points)?;
                entry.set_item("electron_count_error", level.electron_count_error)?;
                entry.set_item("max_abs_au", level.max_abs_au)?;
                levels.append(entry)?;
            }
            report.set_item("levels", levels)?;
            report.set_item("max_change_au", grid.max_change_au)?;
            report.set_item("scale_au", grid.scale_au)?;
            out.set_item("dso_grid", report)?;
        }
        None => out.set_item("dso_grid", py.None())?,
    }
    out.set_item("provenance", format!("{:?}", couplings.provenance))?;
    out.set_item("messages", Vec::<String>::new())?;
    let warnings = merge_warnings(&couplings.warnings, lines);
    set_solve_report(py, Some(&out), Some(couplings.converged), None, &warnings)?;
    Ok(out)
}

/// The coupled dipole response of a molecule at the frequencies `omegas` with
/// the half width `width` (both Eh) from one Lanczos space: no unoccupied sum
/// over states and no solve per frequency.
#[pyfunction]
#[pyo3(signature = (numbers, positions, omegas, width = 0.01, vectors = 600, tolerance = 1.0e-6,
    time_odd_exchange = false, charge = 0, uhf = 0, params = None, efield = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None,
    nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn lanczos_spectrum<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    omegas: Vec<f64>,
    width: f64,
    vectors: usize,
    tolerance: f64,
    time_odd_exchange: bool,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    efield: Option<[f64; 3]>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    solvent: Option<String>,
    solvent_params: Option<String>,
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = molecular_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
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
    let mut options = with_nn_model("lanczos_spectrum", nn_model.as_deref(), &molecule, options)?;
    options.include_derivative_buffers = false;
    let frequencies: Vec<(f64, f64)> = omegas.iter().map(|&omega| (omega, width)).collect();
    let (solved, warnings) = capture_solver_warnings(|| {
        let mut generated = calculator.generate_scf_state(&molecule, options.clone())?;
        crate::response::lanczos_spectrum::lanczos_spectrum(
            &mut generated,
            &options,
            &frequencies,
            &crate::response::lanczos_spectrum::LanczosSpectrumOptions {
                vectors,
                tolerance,
                time_odd_exchange,
            },
        )
    });
    let spectrum = solved.map_err(to_py_err)?;
    let (mut real, mut imaginary, mut section, mut residuals) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &(omega, width) in &frequencies {
        let [re, im] = spectrum.polarizability(omega, width).map_err(to_py_err)?;
        real.push(tensor3x3(&re));
        imaginary.push(tensor3x3(&im));
        section.push(spectrum.cross_section(omega, width).map_err(to_py_err)?);
        residuals.push(spectrum.residual_at(omega, width));
    }
    let out = PyDict::new(py);
    out.set_item("omegas", omegas)?;
    out.set_item("width", width)?;
    out.set_item("tensor", real)?;
    out.set_item("tensor_imaginary", imaginary)?;
    out.set_item("cross_section", section)?;
    out.set_item("residuals", residuals)?;
    out.set_item("poles", spectrum.poles.clone())?;
    out.set_item(
        "weights",
        spectrum
            .weights
            .iter()
            .map(|w| w.to_vec())
            .collect::<Vec<_>>(),
    )?;
    out.set_item("static_polarizability", tensor3x3(&spectrum.moment(-1)))?;
    out.set_item("oscillator_strength_sum", tensor3x3(&spectrum.moment(0)))?;
    out.set_item("vectors", spectrum.vectors)?;
    out.set_item("dimension", spectrum.dimension)?;
    set_solve_report(
        py,
        Some(&out),
        Some(spectrum.converged),
        Some(spectrum.residual),
        &warnings,
    )?;
    Ok(out)
}

/// The frequency-dependent polarizability `α(ω)` (design §10 (dynamic polarizability)), one entry
/// per requested frequency. Molecular, closed or open shell.
///
/// `omegas` are REAL, NON-NEGATIVE frequencies in HARTREE (`α(ω)` is even in
/// `ω`, so pass `|ω|`), and every one of them is validated against the lowest
/// RPA excitation `ω₁` BEFORE any response solve runs — an inadmissible
/// frequency costs one cheap lowest-root Davidson and nothing else. A
/// frequency at or above `ω₁`, or within `near_resonance_window` of it, is
/// REFUSED: off-resonant linear response has no imaginary (damping) part, so
/// the formula diverges there, and the window is where "off-resonant" stops
/// being true rather than a numerical safety factor.
///
/// At `ω = 0` the paired operator is the static one, the frequency term is
/// SKIPPED rather than added as zero, and CG is deterministic — so `α(0)` is
/// BIT-IDENTICAL to `gxtb_rs.polarizability`'s tensor on the same input, which
/// the surface-parity suite asserts with `==`.
///
/// The finite-temperature collisionless response uses the reference
/// occupations. Zero frequency without damping gives the isothermal
/// result. A positive `damping` (Eh) gives the retarded response.
///
/// Returns a LIST of dicts, one per frequency, each with `omega` (Eh),
/// `tensor` (3, 3, a.u. = bohr³), `isotropic`, `lowest_excitation` (Eh),
/// `lowest_excitation_ev`, `iterations`, `provenance`, `converged`,
/// `max_residual` (the worst relative CG residual over the three axis solves)
/// and `warnings`. The `regime` identifies isothermal or collisionless
/// response. A broadened entry also contains its `tensor_imaginary` (bohr³)
/// and `damping` (Eh).
#[pyfunction]
#[pyo3(signature = (numbers, positions, omegas, near_resonance_window = 1.0e-2,
    charge = 0, uhf = 0, params = None, efield = None, scf_max_cycles = None,
    scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None,
    mixer = None, etemp = None, solvent = None, solvent_params = None,
    response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None, damping = None,
    cpcmx = None, cpcmx_mode = None, time_odd_exchange = false, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn dynamic_polarizability<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    omegas: Vec<f64>,
    near_resonance_window: f64,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    efield: Option<[f64; 3]>,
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
    damping: Option<f64>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    time_odd_exchange: bool,
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    if omegas.is_empty() {
        return Err(PyValueError::new_err(
            "dynamic_polarizability: pass at least one frequency (Eh) in `omegas`",
        ));
    }
    let (calculator, molecule, options) = molecular_setup(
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
    let mut options = with_nn_model("dynamic_polarizability", nn_model.as_deref(), &molecule, options)?;
    if cpcmx.is_some() || cpcmx_mode.is_some() {
        apply_cpcmx(&mut options, &resolve_params(params)?, cpcmx.as_deref(), cpcmx_mode.as_deref())?;
    }
    let solver_config = response_solver_config(ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: response_accept_residual,
        divergence_factor: response_divergence_factor,
        min_denominator: response_min_denominator,
        preconditioner_floor: response_preconditioner_floor,
    })?;
    let dynamic = crate::response::dynamic_polarizability::DynamicPolarizabilityOptions {
        near_resonance_window,
        time_odd_exchange,
        ..Default::default()
    };
    dynamic.validate().map_err(to_py_err)?;
    // The SAME two steps `polarizability` above takes, with the SAME
    // `include_derivative_buffers = false`: `α(0)` reduces to the static solve
    // operation for operation, and it can only be BIT-identical across the two
    // entry points if they converge the same state from the same options.
    let mut response_options = options.clone();
    response_options.include_derivative_buffers = false;
    let (solved, lines) = capture_solver_warnings(|| {
        let mut generated = calculator.generate_scf_state(&molecule, response_options.clone())?;
        use crate::response::dynamic_polarizability::{
            dynamic_polarizability_with_damping, dynamic_polarizability_with_options,
        };
        match damping {
            Some(width) => dynamic_polarizability_with_damping(
                &mut generated, &response_options, &solver_config, &omegas, &dynamic, width,
            ),
            None => dynamic_polarizability_with_options(
                &mut generated, &response_options, &solver_config, &omegas, &dynamic,
            ),
        }
    });
    let results = solved.map_err(to_py_err)?;
    let mut out = Vec::with_capacity(results.len());
    for alpha in &results {
        let entry = PyDict::new(py);
        entry.set_item("omega", alpha.omega)?;
        entry.set_item("time_odd_exchange", time_odd_exchange)?;
        entry.set_item(
            "tensor",
            PyArray2::from_vec2(py, &tensor3x3(&alpha.tensor))
                .map_err(|err| PyValueError::new_err(err.to_string()))?,
        )?;
        entry.set_item("isotropic", alpha.isotropic())?;
        entry.set_item("regime", alpha.regime.label())?;
        if let (Some(imaginary), Some(width)) = (&alpha.tensor_imaginary, alpha.damping) {
            entry.set_item(
                "tensor_imaginary",
                PyArray2::from_vec2(py, &tensor3x3(imaginary))
                    .map_err(|err| PyValueError::new_err(err.to_string()))?,
            )?;
            entry.set_item("damping", width)?;
        }
        entry.set_item("lowest_excitation", alpha.lowest_excitation)?;
        entry.set_item(
            "lowest_excitation_ev",
            alpha.lowest_excitation * crate::response::HARTREE_TO_EV,
        )?;
        entry.set_item("iterations", alpha.iterations)?;
        entry.set_item("provenance", format!("{:?}", alpha.provenance))?;
        entry.set_item("messages", Vec::<String>::new())?;
        let warnings = merge_warnings(&alpha.warnings, lines.clone());
        set_solve_report(
            py,
            Some(&entry),
            Some(alpha.converged),
            Some(alpha.max_cg_residual),
            &warnings,
        )?;
        out.push(entry);
    }
    Ok(out)
}

/// Write the temperature-aware ORBITAL REPORT as JSON — the CLI's
/// `--orbitals-save`, through the same writer. Molecular only.
///
/// Runs one SCF, builds the report with
/// `output::orbitals::orbital_report_for_run` (the run's OWN electronic
/// temperature and SCF density tolerance) and hands it to
/// `output::orbitals::write_orbital_report_json`; returns the path written.
///
/// This is NOT "serialise what `calculate(orbitals=True, keep_degenerate_state)` returned". The file
/// additionally carries the per-channel FERMI LEVEL, the `kt` the occupations
/// were filled at, the frontier indices and the MEASURED deviation between the
/// report's density and the SCF's — and the writer REFUSES to create the file
/// at all when that deviation exceeds the run's tolerance, because a
/// mismatched occupation column drawn by a viewer is worse than no file. A
/// caller re-serialising the arrays gets neither the provenance nor the
/// refusal, which is why this goes through the library writer instead.
///
/// Molecular only, for the same reason `calculate(orbitals=True, keep_degenerate_state)` and ASE's
/// `get_orbitals` are: this entry point takes no cell, so a periodic system's
/// MOs are `bands` / `dos`, and the CLI's `--orbitals-save` on a periodic
/// input exports that run's Γ report.
#[pyfunction]
#[pyo3(signature = (numbers, positions, path, charge = 0, uhf = 0, params = None,
    efield = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn save_orbitals(
    numbers: PyReadonlyArray1<'_, i64>,
    positions: PyReadonlyArray2<'_, f64>,
    path: String,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    efield: Option<[f64; 3]>,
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
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<String> {
    let (calculator, molecule, options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("save_orbitals"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let options = with_nn_model("save_orbitals", nn_model.as_deref(), &molecule, options)?;
    let generated = calculator
        .generate_scf_state(&molecule, options.clone())
        .map_err(to_py_err)?;
    let report = crate::output::orbitals::orbital_report_for_run(
        &generated.electronic_state,
        options.resolved_electronic_kt(),
        options.scf.density_tolerance,
    )
    .map_err(to_py_err)?;
    crate::output::orbitals::write_orbital_report_json(
        std::path::Path::new(&path),
        &molecule,
        generated.electronic_state.h0_shells.as_deref(),
        &report,
    )
    .map_err(to_py_err)?;
    Ok(path)
}

/// `"rhf-triplet"` / `"uhf"` — which reference a spin response was taken
/// around, as the string every surface reports.
fn spin_reference_label(reference: crate::spin::collinear::SpinReference) -> &'static str {
    match reference {
        crate::spin::collinear::SpinReference::ClosedShell => "rhf-triplet",
        crate::spin::collinear::SpinReference::Unrestricted => "uhf",
    }
}

/// The six design §2.2 response-solver controls as optional Python keywords.
///
/// Carried as a struct rather than six positional `Option`s because the call
/// sites pass them straight through from a `#[pyfunction]` signature, and six
/// same-typed `Option<f64>` arguments in a row is a transposition waiting to
/// happen. Every field is `None` by default, which means "keep the design §2.2
/// value bit-for-bit" — see [`response_solver_config`].
#[derive(Clone, Copy, Debug, Default)]
struct ResponseSolverOverrides {
    max_iterations: Option<usize>,
    tolerance: Option<f64>,
    accept_residual: Option<f64>,
    divergence_factor: Option<f64>,
    min_denominator: Option<f64>,
    preconditioner_floor: Option<f64>,
}

/// The lists of `excitation_shifts=`.
fn excitation_shift_lists(
    lists: std::collections::BTreeMap<String, Vec<f64>>,
) -> PyResult<crate::response::diffuse::ExcitationShifts> {
    let mut shifts = crate::response::diffuse::ExcitationShifts::default();
    for (name, values) in lists {
        *match name.as_str() {
            "particle" => &mut shifts.particle,
            "hole" => &mut shifts.hole,
            "added" => &mut shifts.added,
            "singlet" => &mut shifts.singlet,
            "triplet" => &mut shifts.triplet,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown list '{name}' in excitation_shifts (use particle, hole, added, \
                     singlet or triplet)"
                )));
            }
        } = values;
    }
    Ok(shifts)
}

/// The result of `excitations(diffuse=True)` without its solver report.
fn excited_gradient_dict<'py>(
    py: Python<'py>,
    state: usize,
    gradient: &crate::ExcitedStateGradient,
) -> PyResult<Bound<'py, PyDict>> {
    let entry = PyDict::new(py);
    entry.set_item("state", state)?;
    for (key, rows) in [
        ("excitation_gradient", &gradient.excitation_gradient),
        ("total_gradient", &gradient.total_gradient),
    ] {
        let rows: Vec<Vec<f64>> = rows.iter().map(|row| row.to_vec()).collect();
        entry.set_item(
            key,
            PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))?,
        )?;
    }
    entry.set_item("z_residual", gradient.z_residual)?;
    Ok(entry)
}

fn diffuse_excitations_dict<'py>(
    py: Python<'py>,
    result: &crate::response::diffuse::DiffuseExcitations,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::response::diffuse::{DiffuseExcitedState, DiffuseOrbital, DiffuseShellLabel};
    let out = PyDict::new(py);
    let column = |value: fn(&DiffuseExcitedState) -> f64| {
        PyArray1::from_vec(py, result.states.iter().map(value).collect())
    };
    let rows = |row: &dyn Fn(&DiffuseExcitedState) -> Vec<f64>| {
        let rows: Vec<Vec<f64>> = result.states.iter().map(row).collect();
        PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))
    };
    out.set_item("energies", column(|s| s.omega))?;
    out.set_item("energies_ev", column(|s| s.omega_ev()))?;
    out.set_item("oscillator_strengths", column(|s| s.oscillator_strength))?;
    out.set_item("transition_dipoles", rows(&|s| s.transition_dipole.to_vec())?)?;
    out.set_item("added_fraction", column(|s| s.added_fraction))?;
    let dominant = pyo3::types::PyList::empty(py);
    for state in &result.states {
        let entries = pyo3::types::PyList::empty(py);
        for transition in &state.dominant {
            let entry = PyDict::new(py);
            let (to, channel) = match transition.to {
                DiffuseOrbital::Parent(index) => (index, "restricted"),
                DiffuseOrbital::Added(index) => (index, "added"),
            };
            entry.set_item("from", transition.from)?;
            entry.set_item("to", to)?;
            entry.set_item("amplitude", transition.amplitude)?;
            entry.set_item("channel", channel)?;
            entries.append(entry)?;
        }
        dominant.append(entries)?;
    }
    out.set_item("dominant", dominant)?;
    let method = match result.method {
        crate::response::TdMethod::Tda => "tda",
        crate::response::TdMethod::Rpa => "rpa",
    };
    let spin = match result.spin {
        crate::response::TdSpin::Singlet => "singlet",
        crate::response::TdSpin::Triplet => "triplet",
    };
    out.set_item("method", method)?;
    out.set_item("spin", spin)?;
    out.set_item("n_occupied", result.n_occupied)?;
    out.set_item("n_virtual", result.n_virtual)?;
    out.set_item("added_functions", result.added_functions)?;
    out.set_item("dropped_functions", result.dropped_functions)?;
    let labels = |shells: &[DiffuseShellLabel]| -> Vec<(usize, usize)> {
        shells
            .iter()
            .map(|shell| (shell.atom, shell.angular_momentum))
            .collect()
    };
    out.set_item("parent_shells", labels(&result.parent_shells))?;
    out.set_item("added_shells", labels(&result.added_shells))?;
    let derivatives = PyDict::new(py);
    derivatives.set_item("particle", rows(&|s| s.shift_derivatives.particle.clone())?)?;
    derivatives.set_item("hole", rows(&|s| s.shift_derivatives.hole.clone())?)?;
    derivatives.set_item("added", rows(&|s| s.shift_derivatives.added.clone())?)?;
    derivatives.set_item("singlet", rows(&|s| s.shift_derivatives.singlet.clone())?)?;
    derivatives.set_item("triplet", rows(&|s| s.shift_derivatives.triplet.clone())?)?;
    out.set_item("shift_derivatives", derivatives)?;
    Ok(out)
}

/// `diffuse=` and `memory_limit_mib=` of the polarizability and the spectra.
fn diffuse_options(
    diffuse: bool,
    memory_limit_mib: Option<u64>,
    solver: &crate::response::ResponseSolverConfig,
) -> PyResult<Option<crate::response::diffuse::DiffuseOptions>> {
    if !diffuse {
        return match memory_limit_mib {
            Some(_) => Err(PyValueError::new_err("memory_limit_mib requires diffuse=True")),
            None => Ok(None),
        };
    }
    let memory_limit_bytes = memory_limit_mib
        .map(|mebibytes| {
            mebibytes.checked_mul(1 << 20).ok_or_else(|| {
                PyValueError::new_err("memory_limit_mib exceeds the 64-bit byte range")
            })
        })
        .transpose()?;
    Ok(Some(crate::response::diffuse::DiffuseOptions {
        solver: *solver,
        memory_limit_bytes,
        ..Default::default()
    }))
}

/// [`crate::response::ResponseSolverConfig`] with the overrides the caller
/// ACTUALLY passed applied, validated once.
///
/// Only a `Some(..)` field is written, so an untouched control keeps the design notes
/// §2.2 default bit-for-bit (the bit-parity snapshots depend on that: the
/// default molecular path must produce the identical `f64`s whether or not this
/// helper ran). [`crate::response::ResponseSolverConfig::validate`] is then
/// called ONCE on the finished config rather than per field — an
/// `accept_residual`/`tolerance` pair is only inconsistent as a pair, and
/// validating after each assignment would reject a legal call that sets the
/// looser one second.
///
/// `validate()` runs whenever ANY override was passed, including
/// `max_iterations` alone: it is what rejects `response_max_iterations=0` (a
/// cap of zero means no iteration ever runs, so the "unconverged but returned"
/// contract degenerates into a result with no solve behind it). Two of the
/// pre-2026-09-15 open-coded blocks (`born_charges`'s `dfpt` branch and
/// `dielectric_tensor`) assigned the cap WITHOUT validating and therefore
/// accepted zero; routing them through here closes that.
///
/// The controls exist mainly so design §2.2's convergence-report policy is
/// TESTABLE from Python: at `response_max_iterations=1` the solves do not
/// converge, the result is still returned, `converged` is `False`, and every
/// `WARNING [cpscf]` line reaches `warnings` and the Python warning channel.
fn response_solver_config(
    overrides: ResponseSolverOverrides,
) -> PyResult<crate::response::ResponseSolverConfig> {
    let mut config = crate::response::ResponseSolverConfig::default();
    let ResponseSolverOverrides {
        max_iterations,
        tolerance,
        accept_residual,
        divergence_factor,
        min_denominator,
        preconditioner_floor,
    } = overrides;
    let mut touched = false;
    if let Some(value) = max_iterations {
        config.max_iterations = value;
        touched = true;
    }
    if let Some(value) = tolerance {
        config.tolerance = value;
        touched = true;
    }
    if let Some(value) = accept_residual {
        config.accept_residual = value;
        touched = true;
    }
    if let Some(value) = divergence_factor {
        config.divergence_factor = value;
        touched = true;
    }
    if let Some(value) = min_denominator {
        config.min_denominator = value;
        touched = true;
    }
    if let Some(value) = preconditioner_floor {
        config.preconditioner_floor = value;
        touched = true;
    }
    if touched {
        config.validate().map_err(to_py_err)?;
    }
    Ok(config)
}

/// A result type's own warnings, plus any sink line it did not carry.
///
/// The result type is the authority on `converged`; the sink lines are merged
/// so a warning emitted by a nested solve that does not travel in the result's
/// own list is still surfaced, without being duplicated when it does.
fn merge_warnings(carried: &[String], sink: Vec<String>) -> Vec<String> {
    let mut warnings = carried.to_vec();
    for line in sink {
        if !warnings.contains(&line) {
            warnings.push(line);
        }
    }
    warnings
}

// ===========================================================================
// design §11c surface wiring,: the five library routes that had a
// CLI or no surface at all — periodic DC at Γ, the DC stress, the analytic
// hyper-Raman derivatives, and the analytic quartic / cubic force constants.
//
// NAMING. `cubic_force_constants`, `cubic_force_constants_along`,
// `quartic_force_constants` and `quartic_force_constants_along` were ALREADY
// TAKEN above by the PERIODIC PHONON routes (`crate::phonon::{cubic,
// quartic}`: finite differences of the analytic supercell Hessian on a BvK
// torus). The routes here are the MOLECULAR ANALYTIC tensors
// (`crate::response::{cubic_force, quartic_force}`: the 2n+1 / 2n+2
// assemblies, no step and no truncation error), so they carry the
// `analytic_` prefix rather than shadowing a different object under the same
// name. The two families are not interchangeable — one is periodic and
// semi-analytic, the other molecular and fully analytic — and the prefix is
// what says so at the call site.
// ===========================================================================

/// The `ReportLog` of a library report, plus its warnings, on the dict AND on
/// the Python warning channel — the pairing every report-backed entry point
/// above uses, written once.
fn set_report_and_solve(
    py: Python<'_>,
    out: &Bound<'_, PyDict>,
    messages: &[String],
    warnings: &[String],
    converged: bool,
    max_residual: Option<f64>,
) -> PyResult<()> {
    set_report_log(out, messages, warnings)?;
    set_solve_report(py, Some(out), Some(converged), max_residual, warnings)
}

fn hessian_solve_status<'py>(
    py: Python<'py>,
    report: &crate::hessian::HessianReport,
) -> PyResult<Bound<'py, PyDict>> {
    let status = PyDict::new(py);
    status.set_item("converged", report.converged)?;
    status.set_item("max_cg_residual", report.max_cg_residual)?;
    status.set_item("provenance", format!("{:?}", report.provenance))?;
    Ok(status)
}

/// The assembly policy of the analytic response routes.
///
/// `allow_unconverged = False` (the default) is design §2.2's refusal: an
/// unconverged leg makes the assembled tensor meaningless, so it raises
/// instead of returning numbers. `True` returns them WITH `converged = False`
/// and the `WARNING [cpscf]` lines, which is what makes the convergence report
/// testable from Python (`response_max_iterations=1`).
fn assembly_options(allow_unconverged: bool) -> crate::response::assembly_2np1::AssemblyOptions {
    crate::response::assembly_2np1::AssemblyOptions { allow_unconverged }
}

/// A list of `3 × 3 × 3` tensors as nested lists (`np.asarray` → `(n, 3, 3, 3)`).
fn rank3_tensors_to_nested(tensors: &[[[[f64; 3]; 3]; 3]]) -> Vec<Vec<Vec<Vec<f64>>>> {
    tensors
        .iter()
        .map(|tensor| {
            tensor
                .iter()
                .map(|plane| plane.iter().map(|row| row.to_vec()).collect())
                .collect()
        })
        .collect()
}

/// Decode a Python displacement-pattern table: a list of `(nat, 3)` sequences.
fn decode_patterns(
    patterns: &[Vec<[f64; 3]>],
    nat: usize,
    what: &str,
) -> PyResult<Vec<Vec<[f64; 3]>>> {
    for (index, pattern) in patterns.iter().enumerate() {
        if pattern.len() != nat {
            return Err(PyValueError::new_err(format!(
                "{what}: pattern {index} has {} atom rows, but the molecule has {nat}",
                pattern.len()
            )));
        }
    }
    Ok(patterns.to_vec())
}

/// DC-g-xTB on a PERIODIC cell at Γ (the divide-and-conquer track), EXPERIMENTAL.
///
/// The molecular `divide_conquer` on a cell: the partition is built on the
/// TORUS (minimum-image distances) and the local eigenproblems see the folded
/// Γ Fock, so nothing about the DC reduction changes. An explicit k-point grid
/// is REFUSED with the remedy — DC on the Born–von-Kármán supercell at Γ is
/// the same calculation by the folding identity.
///
/// The reported energy is a FREE energy `A = E - T*S_el` (`free_energy`), the
/// quantity the method is stationary in. Read `warnings`: smooth partitioning
/// carries an over-binding bias that does NOT cancel between a complex and its
/// fragments, and the DC gradient is approximate because the Yang-Lee DC
/// energy is not variational.
///
/// The stress of this run is the SEPARATE `dc_stress(...)` entry point: it
/// needs the run's own partition and resolved electronic temperature, so it
/// re-runs DC rather than taking a tensor from here.
///
/// Returns a dict: `energy` (E, all terms), `free_energy` (THE DC energy),
/// `entropy_term`, `fermi_level`, `gradient` (N, 3), `subsystems`,
/// `subsystem_orbital_counts`, `ao_count`, `electronic_kt`,
/// `central_radius_angstrom`, `buffer_radius_angstrom`, `volume` (bohr^3),
/// `converged`, `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, charge = 0, uhf = 0, params = None,
    preset = None, central_angstrom = None, buffer_angstrom = None,
    smooth = None, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    kpoints = None))]
#[allow(clippy::too_many_arguments)]
fn periodic_dc<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    preset: Option<String>,
    central_angstrom: Option<f64>,
    buffer_angstrom: Option<f64>,
    smooth: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    kpoints: Option<[usize; 3]>,
) -> PyResult<Bound<'py, PyDict>> {
    // `etemp` is KELVIN on this module's surface, as everywhere else; DC
    // additionally needs the SAME temperature as its global filling
    // temperature in HARTREE, which is what `periodic_dc_report` takes.
    let electronic_kt = etemp.map(|kelvin| kelvin * crate::scf::KT_PER_KELVIN);
    let (calculator, molecule, mut options) = periodic_setup(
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
    // `kpoints` (0.4.1): the N1×N2×N3 supercell at Γ (`kpoint_supercell`) —
    // the remedy the DC k-grid refusal itself names.
    let home_atoms = molecule.len();
    let (molecule, cells) = kpoint_supercell(molecule, kpoints)?;
    options.include_derivative_buffers = true;
    let report = crate::dc::periodic_dc_report(
        &calculator,
        &molecule,
        &options,
        preset.as_deref(),
        central_angstrom,
        buffer_angstrom,
        smooth.as_deref(),
        electronic_kt,
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    set_dc_calculation_items(py, &out, &report)?;
    let per_cell = cells as f64;
    out.set_item(
        "volume",
        molecule
            .cell()
            .expect("periodic_dc_report refuses a structure without a cell")
            .volume()
            / per_cell,
    )?;
    if cells > 1 {
        // Per primitive cell: the energies and the home cell's gradient rows.
        // The partition counts ('subsystems', 'ao_count', ...) describe the
        // supercell the run partitioned.
        out.set_item(
            "energy",
            report.calculation.result.energy.total() / per_cell,
        )?;
        out.set_item("free_energy", report.calculation.free_energy() / per_cell)?;
        out.set_item("entropy_term", report.calculation.entropy_term / per_cell)?;
        let rows: Vec<Vec<f64>> = report
            .calculation
            .result
            .gradient
            .iter()
            .take(home_atoms)
            .map(|g| g.to_vec())
            .collect();
        out.set_item(
            "gradient",
            PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))?,
        )?;
    }
    out.set_item("kpoints", kpoints.map(|grid| grid.to_vec()))?;
    out.set_item("cells", cells)?;
    set_report_and_solve(
        py,
        &out,
        &report.messages,
        &report.warnings,
        report.converged,
        None,
    )?;
    Ok(out)
}

/// The DC-run items shared by `divide_conquer` and `periodic_dc`.
///
/// One writer, so the two surfaces cannot drift into reporting the same DC
/// run under different key names or units.
fn set_dc_calculation_items(
    py: Python<'_>,
    out: &Bound<'_, PyDict>,
    report: &crate::dc::DcReport,
) -> PyResult<()> {
    out.set_item("energy", report.calculation.result.energy.total())?;
    out.set_item("free_energy", report.calculation.free_energy())?;
    out.set_item("entropy_term", report.calculation.entropy_term)?;
    out.set_item("fermi_level", report.calculation.fermi_level)?;
    let rows: Vec<Vec<f64>> = report
        .calculation
        .result
        .gradient
        .iter()
        .map(|g| g.to_vec())
        .collect();
    out.set_item(
        "gradient",
        PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))?,
    )?;
    out.set_item("subsystems", report.calculation.partition.subsystems.len())?;
    out.set_item(
        "subsystem_orbital_counts",
        report.calculation.subsystem_orbital_counts.clone(),
    )?;
    out.set_item("ao_count", report.calculation.state.ao_count)?;
    out.set_item("electronic_kt", report.electronic_kt)?;
    out.set_item(
        "central_radius_angstrom",
        report.partition_options.central_radius / crate::dc::ANGSTROM_TO_BOHR,
    )?;
    out.set_item(
        "buffer_radius_angstrom",
        report.partition_options.buffer_radius / crate::dc::ANGSTROM_TO_BOHR,
    )?;
    Ok(())
}

/// The STRESS tensor of a periodic DC-g-xTB run (Eh/bohr^3), EXPERIMENTAL.
///
/// The production strain path with the DC solver installed, so every strain
/// leg reads the DC density and the DC energy-weighted density. It is EXACT in
/// the single-subsystem limit (gated bit-for-bit against the production Γ
/// stress) and carries the Yang-Lee residual of a real partition otherwise —
/// the same two-layer status the DC gradient has, and `warnings` says which
/// case this run is.
///
/// The DC run is performed HERE rather than taken from `periodic_dc(...)`: the
/// stress needs that run's own partition and resolved electronic temperature,
/// and a surface that ran the two separately could hand the stress a different
/// partition than the energy.
///
/// `strain_step` is used only by the finite-difference fallback (the
/// standalone-OFX diagnostic configuration); the production unified-exchange
/// path is the analytic single-SCF tensor and ignores it.
///
/// Returns a dict: `stress` (3, 3), `pressure` (`-tr(sigma)/3`), `volume`,
/// `strain_step`, `free_energy`, `energy`, `subsystems`, `electronic_kt`,
/// `converged`, `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, cell, strain_step = 1.0e-4, charge = 0,
    uhf = 0, params = None, preset = None, central_angstrom = None,
    buffer_angstrom = None, smooth = None, scf_max_cycles = None,
    scf_energy_tol = None, scf_density_tol = None, scf_residual_tol = None,
    mixer = None, etemp = None, kpoints = None))]
#[allow(clippy::too_many_arguments)]
fn dc_stress<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    strain_step: f64,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    preset: Option<String>,
    central_angstrom: Option<f64>,
    buffer_angstrom: Option<f64>,
    smooth: Option<String>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    kpoints: Option<[usize; 3]>,
) -> PyResult<Bound<'py, PyDict>> {
    let electronic_kt = etemp.map(|kelvin| kelvin * crate::scf::KT_PER_KELVIN);
    let (calculator, molecule, mut options) = periodic_setup(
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
    // `kpoints` (0.4.1): the N1×N2×N3 supercell at Γ (`kpoint_supercell`).
    let (molecule, cells) = kpoint_supercell(molecule, kpoints)?;
    options.include_derivative_buffers = true;
    let report = crate::dc::dc_stress_report(
        &calculator,
        &molecule,
        &options,
        preset.as_deref(),
        central_angstrom,
        buffer_angstrom,
        smooth.as_deref(),
        electronic_kt,
        strain_step,
    )
    .map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("stress", tensor3x3(&report.stress))?;
    out.set_item("pressure", report.pressure)?;
    // Under kpoints: the supercell's volume and energies per primitive cell;
    // the stress and the pressure are intensive.
    let per_cell = cells as f64;
    out.set_item("volume", report.volume / per_cell)?;
    out.set_item("strain_step", report.fd_strain_step)?;
    out.set_item(
        "free_energy",
        report.dc.calculation.free_energy() / per_cell,
    )?;
    out.set_item(
        "energy",
        report.dc.calculation.result.energy.total() / per_cell,
    )?;
    out.set_item(
        "subsystems",
        report.dc.calculation.partition.subsystems.len(),
    )?;
    out.set_item("electronic_kt", report.dc.electronic_kt)?;
    set_report_and_solve(
        py,
        &out,
        &report.messages,
        &report.warnings,
        report.converged,
        None,
    )?;
    out.set_item("kpoints", kpoints.map(|grid| grid.to_vec()))?;
    out.set_item("cells", cells)?;
    Ok(out)
}

/// Analytic hyper-Raman derivatives `dbeta/dR` (a.u. per bohr). Molecular,
/// closed shell.
///
/// The mixed `2n+2` engine on ONE nuclear slot and THREE field slots:
/// `dbeta_{abg}/dR_a = -Phi(R_a, F_a, F_b, F_g)`, with `beta = -d3E/dF3` (the
/// crate's sign). No finite differences anywhere.
///
/// EXPENSIVE: every one of the 27 field-index orders is assembled in its OWN
/// slot order, per requested coordinate — nothing is symmetrized, so the
/// Kleinman asymmetry is MEASURED (`field_permutation_asymmetry`) rather than
/// hidden. `coordinates=None` asks for all `3N` of them; pass the ones you
/// need.
///
/// The six `response_*` solver keywords (module docs, "The response-solver
/// keywords") drive the CPHF solves, and `allow_unconverged=True` returns the
/// tensor from an unconverged response with `converged=False` and the
/// `WARNING [cpscf]` lines instead of refusing: together they are how the design notes
/// §2.2's report is exercised from Python.
///
/// Returns a dict: `coordinates`, `dbeta_dr` (n, 3, 3, 3), `max_abs`,
/// `field_permutation_asymmetry`, `leg_solves`, `pair_solves`, `max_residual`,
/// `provenance`, `converged`, `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, coordinates = None, charge = 0, uhf = 0,
    params = None, efield = None, response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None,
    allow_unconverged = false, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn hyper_raman<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    coordinates: Option<Vec<usize>>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    efield: Option<[f64; 3]>,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    response_accept_residual: Option<f64>,
    response_divergence_factor: Option<f64>,
    response_min_denominator: Option<f64>,
    response_preconditioner_floor: Option<f64>,
    allow_unconverged: bool,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = molecular_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
    let options = with_nn_model("hyper_raman", nn_model.as_deref(), &molecule, options)?;
    let requested = match coordinates {
        Some(list) => list,
        None => (0..3 * molecule.len()).collect(),
    };
    let quartic_options = crate::response::quartic_force::AnalyticQuarticOptions {
        solver: response_solver_config(ResponseSolverOverrides {
            max_iterations: response_max_iterations,
            tolerance: response_tolerance,
            accept_residual: response_accept_residual,
            divergence_factor: response_divergence_factor,
            min_denominator: response_min_denominator,
            preconditioner_floor: response_preconditioner_floor,
        })?,
        assembly: assembly_options(allow_unconverged),
    };
    let (report, sink) = capture_solver_warnings(|| {
        crate::response::hyper_raman::hyper_raman_report(
            &calculator,
            &molecule,
            &options,
            &quartic_options,
            &requested,
        )
    });
    let report = report.map_err(to_py_err)?;
    let derivatives = &report.derivatives;
    let out = PyDict::new(py);
    out.set_item("coordinates", derivatives.coordinates.clone())?;
    out.set_item("dbeta_dr", rank3_tensors_to_nested(&derivatives.dbeta_dr))?;
    out.set_item("max_abs", derivatives.max_abs())?;
    out.set_item(
        "field_permutation_asymmetry",
        derivatives.field_permutation_asymmetry(),
    )?;
    out.set_item("leg_solves", derivatives.leg_solves)?;
    out.set_item("pair_solves", derivatives.pair_solves)?;
    out.set_item("provenance", format!("{:?}", derivatives.provenance))?;
    let warnings = merge_warnings(&report.warnings, sink);
    set_report_and_solve(
        py,
        &out,
        &report.messages,
        &warnings,
        report.converged,
        Some(derivatives.max_residual),
    )?;
    Ok(out)
}

/// Analytic QUARTIC force constants `Phi_abcd` by the `2n+2` assembly.
/// Molecular, closed shell. NOT the periodic `quartic_force_constants` above
/// (that one is finite differences of the analytic supercell Hessian on a BvK
/// torus; this one has no step and no truncation error).
///
/// `quadruples` is a list of four-element index sequences. With
/// `patterns=None` they are CARTESIAN coordinates (`3*atom + axis`) and the
/// values are `Eh/bohr^4`; with `patterns` given — a list of `(nat, 3)`
/// displacement patterns — they index that table instead, and the values are
/// `Eh` per unit^4 of the pattern variables (a mass-weighted normal mode
/// `L/sqrt(m)` gives the constant in the normal-coordinate units VPT2 uses).
/// `along_patterns` in the result says which.
///
/// EXPENSIVE: `3N` first-order legs, one second-order pair solve per distinct
/// unordered coordinate pair the request touches, and ~30 frozen-functional
/// evaluations per quadruple. Ask for the quadruples you need; the full
/// Cartesian tensor is `(3N)^4`.
///
/// Every value is assembled in the SLOT ORDER given, and nothing is
/// symmetrized — ask for a quadruple twice in two orders to MEASURE the
/// permutation asymmetry.
///
/// Returns a dict: `quadruples`, `values` (n,), `along_patterns`, `max_abs`,
/// `leg_solves`, `pair_solves`, `max_residual`, `provenance`, `converged`,
/// `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, quadruples, patterns = None, charge = 0,
    uhf = 0, params = None, response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None,
    allow_unconverged = false, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn analytic_quartic_force_constants<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    quadruples: Vec<[usize; 4]>,
    patterns: Option<Vec<Vec<[f64; 3]>>>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    response_accept_residual: Option<f64>,
    response_divergence_factor: Option<f64>,
    response_min_denominator: Option<f64>,
    response_preconditioner_floor: Option<f64>,
    allow_unconverged: bool,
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
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = molecular_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params.clone(),
        None,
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
    let mut options = with_nn_model("analytic_quartic_force_constants", nn_model.as_deref(), &molecule, options)?;
    apply_cpcmx(
        &mut options,
        &resolve_params(params)?,
        cpcmx.as_deref(),
        cpcmx_mode.as_deref(),
    )?;
    let table = match &patterns {
        Some(list) => Some(decode_patterns(
            list,
            molecule.len(),
            "analytic_quartic_force_constants",
        )?),
        None => None,
    };
    let quartic_options = crate::response::quartic_force::AnalyticQuarticOptions {
        solver: response_solver_config(ResponseSolverOverrides {
            max_iterations: response_max_iterations,
            tolerance: response_tolerance,
            accept_residual: response_accept_residual,
            divergence_factor: response_divergence_factor,
            min_denominator: response_min_denominator,
            preconditioner_floor: response_preconditioner_floor,
        })?,
        assembly: assembly_options(allow_unconverged),
    };
    let (report, sink) = capture_solver_warnings(|| {
        crate::response::quartic_force::analytic_quartic_force_constants_report(
            &calculator,
            &molecule,
            &options,
            &quartic_options,
            table.as_deref(),
            &quadruples,
        )
    });
    let report = report.map_err(to_py_err)?;
    let constants = &report.constants;
    let out = PyDict::new(py);
    out.set_item(
        "quadruples",
        constants
            .quadruples
            .iter()
            .map(|q| q.to_vec())
            .collect::<Vec<_>>(),
    )?;
    out.set_item("values", PyArray1::from_vec(py, constants.values.clone()))?;
    out.set_item("along_patterns", report.along_patterns)?;
    out.set_item("max_abs", constants.max_abs())?;
    out.set_item("leg_solves", constants.leg_solves)?;
    out.set_item("pair_solves", constants.pair_solves)?;
    out.set_item("provenance", format!("{:?}", constants.provenance))?;
    let warnings = merge_warnings(&report.warnings, sink);
    set_report_and_solve(
        py,
        &out,
        &report.messages,
        &warnings,
        report.converged,
        Some(constants.max_residual),
    )?;
    Ok(out)
}

/// MIXED analytic third or fourth derivatives over pattern, strain and field
/// slots (v0.6.0), on a molecule (`cell=None`) or a periodic cell, closed or
/// open shell, through the engines' own screens.
///
/// `tuples` is text: tuples separated by `;`, slots by `,`. A slot is
/// `c<i>` (Cartesian coordinate `3*atom + axis`), `p<i>` (row `i` of
/// `patterns`, a list of `(nat, 3)` displacement patterns; use either `c` or
/// `p`, not both), `e<v>` (engineering Voigt strain, `v` in 0..6 =
/// `xx yy zz yz xz xy`, the `--elastic` convention) or `f<a>` (unit electric
/// field along axis `a`). Three slots per tuple give third derivatives, four
/// give fourth; one order per call. Values are Eh per unit of each slot
/// variable (bohr for `c`, the strain amplitude for `e`, au field for `f`),
/// assembled in the slot order given and not symmetrized.
///
/// What is carried: everything the closed-shell engines carry; on an
/// unrestricted (open-shell) cell pattern slots plus up to two strain slots per
/// tuple, with a warning that names the strains whose values have not been
/// compared with finite differences; field slots on a cell are refused, as is
/// anything else the engines refuse, by name.
///
/// Returns a dict: `tuples` (list of slot lists as text), `values` (n,),
/// `leg_solves`, `pair_solves`, `max_residual`, `provenance`, `converged`,
/// `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, tuples, cell = None, patterns = None, charge = 0,
    uhf = 0, params = None, response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None,
    allow_unconverged = false, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None,
    keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn analytic_mixed_derivatives<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    tuples: String,
    cell: Option<PyReadonlyArray2<'py, f64>>,
    patterns: Option<Vec<Vec<[f64; 3]>>>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    response_accept_residual: Option<f64>,
    response_divergence_factor: Option<f64>,
    response_min_denominator: Option<f64>,
    response_preconditioner_floor: Option<f64>,
    allow_unconverged: bool,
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
    let (calculator, molecule, options) = match &cell {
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
        None => molecular_setup(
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
            None,
            None,
            keep_degenerate_state,
            saddle_check.clone(),
            descend_saddle,
        )?,
    };
    let caller = patterns.is_some();
    let table = match &patterns {
        Some(list) => Some(decode_patterns(list, molecule.len(), "analytic_mixed_derivatives")?),
        None => None,
    };
    let request = crate::response::slot_spec::parse_request(&tuples, molecule.len(), table)
        .map_err(to_py_err)?;
    let solver = response_solver_config(ResponseSolverOverrides {
        max_iterations: response_max_iterations,
        tolerance: response_tolerance,
        accept_residual: response_accept_residual,
        divergence_factor: response_divergence_factor,
        min_denominator: response_min_denominator,
        preconditioner_floor: response_preconditioner_floor,
    })?;
    let cubic = crate::response::cubic_force::AnalyticCubicOptions {
        solver: solver.clone(),
        assembly: assembly_options(allow_unconverged),
        ..Default::default()
    };
    let quartic = crate::response::quartic_force::AnalyticQuarticOptions {
        solver,
        assembly: assembly_options(allow_unconverged),
    };
    let (result, sink) = capture_solver_warnings(|| {
        crate::response::slot_spec::mixed_derivatives(
            &calculator,
            &molecule,
            &options,
            &cubic,
            &quartic,
            &request,
        )
    });
    let result = result.map_err(to_py_err)?;
    let kind = if caller { 'p' } else { 'c' };
    let out = PyDict::new(py);
    out.set_item(
        "tuples",
        result
            .tuples
            .iter()
            .map(|t| {
                t.iter()
                    .map(|s| crate::response::slot_spec::slot_token(*s, kind))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>(),
    )?;
    out.set_item("values", PyArray1::from_vec(py, result.values.clone()))?;
    out.set_item("leg_solves", result.leg_solves)?;
    out.set_item("pair_solves", result.pair_solves)?;
    out.set_item("provenance", format!("{:?}", result.provenance))?;
    let warnings = merge_warnings(&result.warnings, sink);
    set_report_and_solve(py, &out, &[], &warnings, result.converged, Some(result.max_residual))?;
    Ok(out)
}

/// The FULL molecular Cartesian QUARTIC tensor `Phi_abcd` (Eh/bohr^4) by the
/// `2n+2` assembly (0.4.1): every unordered quadruple `a <= b <= c <= d` of
/// the `3N` coordinates assembled once and written into all its orderings.
/// Molecular; closed and open shell (routed inside); a cell is refused (the
/// periodic quartic tensor is `quartic_force_constants`).
///
/// EXPENSIVE: `C(3N + 3, 4)` quadruples (126 for H2, 495 for water), each ~30
/// frozen-functional evaluations of orders 3-4, on top of the `3N` legs and
/// every pair solve.
///
/// READ THE TWO RESIDUALS FIRST: `permutation_asymmetry` (the
/// `permutation_samples` quadruples re-assembled in two further slot orders;
/// 0 samples = NOT MEASURED) and `translation_residual` (the sum rule over
/// the first index) are identities of the exact tensor.
///
/// Returns a dict: `cartesian` (3N, 3N, 3N, 3N), `max_abs`,
/// `permutation_asymmetry`, `permutation_samples`, `translation_residual`,
/// `evaluations`, `leg_solves`, `pair_solves`, `open_shell`, `provenance`,
/// `converged`, `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    permutation_samples = 2, response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None,
    allow_unconverged = false, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn analytic_quartic_force_constants_tensor<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    permutation_samples: usize,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    response_accept_residual: Option<f64>,
    response_divergence_factor: Option<f64>,
    response_min_denominator: Option<f64>,
    response_preconditioner_floor: Option<f64>,
    allow_unconverged: bool,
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
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = molecular_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params.clone(),
        None,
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
    let mut options = with_nn_model("analytic_quartic_force_constants_tensor", nn_model.as_deref(), &molecule, options)?;
    apply_cpcmx(
        &mut options,
        &resolve_params(params)?,
        cpcmx.as_deref(),
        cpcmx_mode.as_deref(),
    )?;
    let quartic_options = crate::response::quartic_force::AnalyticQuarticOptions {
        solver: response_solver_config(ResponseSolverOverrides {
            max_iterations: response_max_iterations,
            tolerance: response_tolerance,
            accept_residual: response_accept_residual,
            divergence_factor: response_divergence_factor,
            min_denominator: response_min_denominator,
            preconditioner_floor: response_preconditioner_floor,
        })?,
        assembly: assembly_options(allow_unconverged),
    };
    let (report, sink) = capture_solver_warnings(|| {
        crate::response::quartic_force::analytic_quartic_force_constants_tensor_report(
            &calculator,
            &molecule,
            &options,
            &quartic_options,
            permutation_samples,
        )
    });
    let report = report.map_err(to_py_err)?;
    let tensor = &report.tensor;
    let n = tensor.ndof;
    let nested: Vec<Vec<Vec<Vec<f64>>>> = (0..n)
        .map(|a| {
            (0..n)
                .map(|b| {
                    (0..n)
                        .map(|c| (0..n).map(|d| tensor.get(a, b, c, d)).collect())
                        .collect()
                })
                .collect()
        })
        .collect();
    let out = PyDict::new(py);
    out.set_item("cartesian", nested)?;
    out.set_item("max_abs", tensor.max_abs())?;
    out.set_item("permutation_asymmetry", tensor.permutation_asymmetry)?;
    out.set_item("permutation_samples", tensor.permutation_samples)?;
    out.set_item("translation_residual", tensor.translation_residual)?;
    out.set_item("evaluations", tensor.evaluations)?;
    out.set_item("leg_solves", tensor.leg_solves)?;
    out.set_item("pair_solves", tensor.pair_solves)?;
    out.set_item("open_shell", report.open_shell)?;
    out.set_item("provenance", format!("{:?}", tensor.provenance))?;
    let warnings = merge_warnings(&report.warnings, sink);
    set_report_and_solve(
        py,
        &out,
        &report.messages,
        &warnings,
        report.converged,
        Some(tensor.max_residual),
    )?;
    Ok(out)
}

/// Analytic CUBIC force constants `Phi_abc = d3E/dR_a dR_b dR_c` (Eh/bohr^3)
/// by the symmetric `2n+1` assembly. Molecular; CLOSED and OPEN shell (the
/// open-shell the open-shell frozen-kernel engine branch — per-spin legs on the coupled UCPHF — is selected
/// from the converged reference, so `uhf=` is all a caller does).
///
/// NOT the periodic `cubic_force_constants` above (that one is finite
/// differences of the analytic supercell Hessian on a BvK torus); this is the
/// molecular analytic tensor, with no step and no truncation error. A periodic
/// cell is a typed refusal (the periodic Jet seed).
///
/// The full `3N x 3N x 3N` tensor, filled from the `a <= b <= c` evaluations —
/// `(3N)^3/6` frozen-functional evaluations plus `3N` CPHF solves, so it grows
/// fast with the molecule.
///
/// READ THE TWO RESIDUALS FIRST. `translation_residual` is the sum rule
/// `Sum_kappa Phi_{ab,(kappa beta)} = 0` (a rigid translation changes no
/// energy) and `permutation_asymmetry` is the disagreement between two slot
/// orders of the same triple — both are IDENTITIES of the exact tensor, so
/// they measure the assembly and nothing else. `permutation_samples` defaults
/// to 0: the asymmetry is then NOT MEASURED, and the reported 0.0 means
/// exactly that (the dict key says how many triples were sampled).
///
/// Returns a dict: `cartesian` (3N, 3N, 3N), `max_abs`,
/// `permutation_asymmetry`, `permutation_samples`, `translation_residual`,
/// `evaluations`, `solve_count`, `open_shell`, `provenance`, `converged`,
/// `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    permutation_samples = 0, response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None,
    allow_unconverged = false, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn analytic_cubic_force_constants<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    permutation_samples: usize,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    response_accept_residual: Option<f64>,
    response_divergence_factor: Option<f64>,
    response_min_denominator: Option<f64>,
    response_preconditioner_floor: Option<f64>,
    allow_unconverged: bool,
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
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = molecular_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params.clone(),
        None,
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
    let mut options = with_nn_model("analytic_cubic_force_constants", nn_model.as_deref(), &molecule, options)?;
    apply_cpcmx(
        &mut options,
        &resolve_params(params)?,
        cpcmx.as_deref(),
        cpcmx_mode.as_deref(),
    )?;
    let cubic_options = crate::response::cubic_force::AnalyticCubicOptions {
        solver: response_solver_config(ResponseSolverOverrides {
            max_iterations: response_max_iterations,
            tolerance: response_tolerance,
            accept_residual: response_accept_residual,
            divergence_factor: response_divergence_factor,
            min_denominator: response_min_denominator,
            preconditioner_floor: response_preconditioner_floor,
        })?,
        assembly: assembly_options(allow_unconverged),
        permutation_samples,
        leading_coordinates: None,
        pair_overlap_cache_mib: crate::response::cubic_force::DEFAULT_PAIR_OVERLAP_CACHE_MIB,
    };
    let (report, sink) = capture_solver_warnings(|| {
        crate::response::cubic_force::analytic_cubic_force_constants_report(
            &calculator,
            &molecule,
            &options,
            &cubic_options,
        )
    });
    let report = report.map_err(to_py_err)?;
    let constants = &report.constants;
    let out = PyDict::new(py);
    out.set_item("cartesian", constants.cartesian.clone())?;
    out.set_item("max_abs", constants.max_abs())?;
    out.set_item("permutation_asymmetry", constants.permutation_asymmetry)?;
    out.set_item("permutation_samples", report.permutation_samples)?;
    out.set_item("translation_residual", constants.translation_residual)?;
    out.set_item("evaluations", constants.evaluations)?;
    out.set_item("solve_count", constants.solve_count)?;
    out.set_item("open_shell", report.open_shell)?;
    out.set_item("provenance", format!("{:?}", constants.provenance))?;
    let warnings = merge_warnings(&report.warnings, sink);
    set_report_and_solve(
        py,
        &out,
        &report.messages,
        &warnings,
        report.converged,
        None,
    )?;
    Ok(out)
}

/// Analytic CUBIC force constants on caller displacement patterns
/// (`Eh` per unit^3 of the pattern variables) by the same symmetric `2n+1`
/// assembly as [`analytic_cubic_force_constants`], without forming the full
/// `(3N)^3` tensor. Molecular; closed and open shell (routed inside).
///
/// `patterns` is a list of `(nat, 3)` displacement tables (bohr per unit
/// pattern variable); `triples` names pattern indices. A unit pattern keeps
/// its Cartesian identity, so a triple evaluated here is bit-near-identical
/// to the same contraction of the full tensor.
///
/// Returns a dict: `triples`, `values`, `max_abs`, `permutation_asymmetry`,
/// `evaluations`, `solve_count`, `converged`, `max_residual`, `provenance`,
/// `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, patterns, triples, charge = 0, uhf = 0, params = None,
    permutation_samples = 0, response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None,
    allow_unconverged = false, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn analytic_cubic_force_constants_along<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    patterns: Vec<Vec<[f64; 3]>>,
    triples: Vec<[usize; 3]>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    permutation_samples: usize,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    response_accept_residual: Option<f64>,
    response_divergence_factor: Option<f64>,
    response_min_denominator: Option<f64>,
    response_preconditioner_floor: Option<f64>,
    allow_unconverged: bool,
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
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = molecular_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params.clone(),
        None,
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
    let mut options = with_nn_model("analytic_cubic_force_constants_along", nn_model.as_deref(), &molecule, options)?;
    apply_cpcmx(
        &mut options,
        &resolve_params(params)?,
        cpcmx.as_deref(),
        cpcmx_mode.as_deref(),
    )?;
    let table = decode_patterns(
        &patterns,
        molecule.len(),
        "analytic_cubic_force_constants_along",
    )?;
    let cubic_options = crate::response::cubic_force::AnalyticCubicOptions {
        solver: response_solver_config(ResponseSolverOverrides {
            max_iterations: response_max_iterations,
            tolerance: response_tolerance,
            accept_residual: response_accept_residual,
            divergence_factor: response_divergence_factor,
            min_denominator: response_min_denominator,
            preconditioner_floor: response_preconditioner_floor,
        })?,
        assembly: assembly_options(allow_unconverged),
        permutation_samples,
        leading_coordinates: None,
        pair_overlap_cache_mib: crate::response::cubic_force::DEFAULT_PAIR_OVERLAP_CACHE_MIB,
    };
    let (report, sink) = capture_solver_warnings(|| {
        crate::response::cubic_force::analytic_cubic_force_constants_along(
            &calculator,
            &molecule,
            &options,
            &cubic_options,
            &table,
            &triples,
        )
    });
    let report = report.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item(
        "triples",
        report
            .triples
            .iter()
            .map(|t| t.to_vec())
            .collect::<Vec<_>>(),
    )?;
    out.set_item("values", PyArray1::from_vec(py, report.values.clone()))?;
    out.set_item("max_abs", report.max_abs())?;
    out.set_item("permutation_asymmetry", report.permutation_asymmetry)?;
    out.set_item("evaluations", report.evaluations)?;
    out.set_item("solve_count", report.solve_count)?;
    out.set_item("provenance", format!("{:?}", report.provenance))?;
    let warnings = merge_warnings(&report.warnings, sink);
    set_report_and_solve(
        py,
        &out,
        &report.messages,
        &warnings,
        report.converged,
        Some(report.max_residual),
    )?;
    Ok(out)
}

/// Analytic CUBIC force constants on a coordinate BLOCK (`Eh/bohr^3`): the
/// sub-tensor over `coordinates` (`3*atom + axis`) through
/// [`analytic_cubic_force_constants_along`] on unit patterns, so a block
/// entry is bit-near-identical to the same full-tensor entry.
///
/// Returns the same dict as [`analytic_cubic_force_constants_along`], with
/// `triples` as coordinates.
#[pyfunction]
#[pyo3(signature = (numbers, positions, coordinates, charge = 0, uhf = 0, params = None,
    permutation_samples = 0, response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None,
    allow_unconverged = false, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn analytic_cubic_force_constants_block<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    coordinates: Vec<usize>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    permutation_samples: usize,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    response_accept_residual: Option<f64>,
    response_divergence_factor: Option<f64>,
    response_min_denominator: Option<f64>,
    response_preconditioner_floor: Option<f64>,
    allow_unconverged: bool,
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
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = molecular_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params.clone(),
        None,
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
    let mut options = with_nn_model("analytic_cubic_force_constants_block", nn_model.as_deref(), &molecule, options)?;
    apply_cpcmx(
        &mut options,
        &resolve_params(params)?,
        cpcmx.as_deref(),
        cpcmx_mode.as_deref(),
    )?;
    let cubic_options = crate::response::cubic_force::AnalyticCubicOptions {
        solver: response_solver_config(ResponseSolverOverrides {
            max_iterations: response_max_iterations,
            tolerance: response_tolerance,
            accept_residual: response_accept_residual,
            divergence_factor: response_divergence_factor,
            min_denominator: response_min_denominator,
            preconditioner_floor: response_preconditioner_floor,
        })?,
        assembly: assembly_options(allow_unconverged),
        permutation_samples,
        leading_coordinates: None,
        pair_overlap_cache_mib: crate::response::cubic_force::DEFAULT_PAIR_OVERLAP_CACHE_MIB,
    };
    let (report, sink) = capture_solver_warnings(|| {
        crate::response::cubic_force::analytic_cubic_force_constants_block(
            &calculator,
            &molecule,
            &options,
            &cubic_options,
            &coordinates,
        )
    });
    let report = report.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item(
        "triples",
        report
            .triples
            .iter()
            .map(|t| t.to_vec())
            .collect::<Vec<_>>(),
    )?;
    out.set_item("values", PyArray1::from_vec(py, report.values.clone()))?;
    out.set_item("max_abs", report.max_abs())?;
    out.set_item("permutation_asymmetry", report.permutation_asymmetry)?;
    out.set_item("evaluations", report.evaluations)?;
    out.set_item("solve_count", report.solve_count)?;
    out.set_item("provenance", format!("{:?}", report.provenance))?;
    let warnings = merge_warnings(&report.warnings, sink);
    set_report_and_solve(
        py,
        &out,
        &report.messages,
        &warnings,
        report.converged,
        Some(report.max_residual),
    )?;
    Ok(out)
}

/// ANHARMONIC infrared (and optionally Raman) intensities — beyond the
/// double-harmonic approximation.
///
/// Two effects, reported separately and named on every band: MECHANICAL
/// anharmonicity (the first-order vibrational wavefunction in the cubic
/// force field) and ELECTRICAL anharmonicity (the second dipole /
/// polarizability derivative with respect to the normal coordinates, from
/// the analytic `(R,R,F)` and `(R,R,F,F)` engines). Fundamentals, OVERTONES
/// and COMBINATION bands are all reported; the last two are forbidden in the
/// double-harmonic approximation, which is why each band also carries its
/// double-harmonic value (exactly `0.0` for a forbidden one).
///
/// `route` selects the force field (`analytic` / `mode-differenced`) and the
/// returned `route` is the one that RAN — an intensity built on a
/// mode-differenced force field does not report itself as analytic.
///
/// TRUNCATION, stated because "anharmonic intensity" is otherwise undefined:
/// first order in the wavefunction, property surface at second order (third
/// for `mu` with `third_dipole_derivative=True`). NOT the complete VPT2
/// intensity term list. `d3(alpha)/dq^3` does not exist at any cost (a fifth
/// energy derivative) and asking for it is a typed refusal.
///
/// Returns a dict: `bands` (list of {kind, label, wavenumber_cm,
/// harmonic_cm, ir_km_mol, ir_double_harmonic_km_mol, raman_a4_amu,
/// raman_double_harmonic_a4_amu, raman_depolarization, content}), `route`,
/// `route_label`, `resonances`, `converged`, `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge = 0, uhf = 0, params = None,
    raman = false, mechanical = true, electrical = true,
    third_dipole_derivative = false, overtones = true, combinations = true,
    mode_step = crate::anharmonic::DEFAULT_MODE_STEP, richardson = false,
    minimum_frequency_cm = None, route = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None,
    solvent_params = None, cpcmx = None, cpcmx_mode = None, efield = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn anharmonic_intensities<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    raman: bool,
    mechanical: bool,
    electrical: bool,
    third_dipole_derivative: bool,
    overtones: bool,
    combinations: bool,
    mode_step: f64,
    richardson: bool,
    minimum_frequency_cm: Option<f64>,
    route: Option<String>,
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
    efield: Option<[f64; 3]>,
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::anharmonic::intensities::{
        AnharmonicIntensityOptions, TransitionKind, anharmonic_intensities as run,
    };
    let (calculator, molecule, options) = molecular_setup(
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
    let mut options = with_nn_model("anharmonic_intensities", nn_model.as_deref(), &molecule, options)?;
    apply_cpcmx(
        &mut options,
        &resolve_params(params)?,
        cpcmx.as_deref(),
        cpcmx_mode.as_deref(),
    )?;
    options.include_derivative_buffers = true;
    let mut anharmonic = crate::anharmonic::AnharmonicOptions {
        mode_step,
        richardson,
        ..crate::anharmonic::AnharmonicOptions::default()
    };
    if let Some(value) = minimum_frequency_cm {
        anharmonic.minimum_frequency_cm = value;
    }
    if let Some(value) = route.as_deref() {
        anharmonic.route = crate::anharmonic::AnharmonicRoute::parse(value).map_err(to_py_err)?;
    }
    let intensity = AnharmonicIntensityOptions {
        ir: true,
        raman,
        mechanical,
        electrical,
        third_dipole_derivative,
        overtones,
        combinations,
    };
    let (report, sink) =
        capture_solver_warnings(|| run(&calculator, &molecule, &options, &anharmonic, &intensity));
    let report = report.map_err(to_py_err)?;
    let out = PyDict::new(py);
    let bands = pyo3::types::PyList::empty(py);
    for band in &report.bands {
        let entry = PyDict::new(py);
        entry.set_item(
            "kind",
            match band.kind {
                TransitionKind::Fundamental(_) => "fundamental",
                TransitionKind::Overtone(_) => "overtone",
                TransitionKind::Combination(_, _) => "combination",
            },
        )?;
        entry.set_item("label", band.kind.label())?;
        entry.set_item("wavenumber_cm", band.wavenumber_cm)?;
        entry.set_item("harmonic_cm", band.harmonic_cm)?;
        entry.set_item("ir_km_mol", band.ir_km_mol)?;
        entry.set_item("ir_double_harmonic_km_mol", band.ir_double_harmonic_km_mol)?;
        entry.set_item("raman_a4_amu", band.raman_a4_amu)?;
        entry.set_item(
            "raman_double_harmonic_a4_amu",
            band.raman_double_harmonic_a4_amu,
        )?;
        entry.set_item("raman_depolarization", band.raman_depolarization)?;
        entry.set_item("content", band.content.label())?;
        bands.append(entry)?;
    }
    out.set_item("bands", bands)?;
    out.set_item("route", report.route.tag())?;
    out.set_item("route_label", report.route.label())?;
    let resonances = pyo3::types::PyList::empty(py);
    for resonance in &report.resonances {
        let entry = PyDict::new(py);
        entry.set_item("modes", resonance.modes.clone())?;
        entry.set_item("combination", resonance.combination.clone())?;
        entry.set_item("gap_cm", resonance.gap_cm)?;
        resonances.append(entry)?;
    }
    out.set_item("resonances", resonances)?;
    let warnings = merge_warnings(&report.warnings, sink);
    set_report_and_solve(
        py,
        &out,
        &report.messages,
        &warnings,
        report.converged,
        None,
    )?;
    Ok(out)
}

/// EXCITED-STATE geometry optimization on the analytic excited-state
/// gradient, with the root selected by the normalized AO transition-density overlap.
///
/// `state` is 1-based. `n_states` must exceed it; solving extra roots is what
/// makes a crossing visible. A crossing is reported (`root_changes`) and the
/// gradient re-solved at the followed root; a CHARACTER change (best overlap
/// below `tracking_threshold`) is reported, or refused with
/// `refuse_on_lost_tracking=True`.
///
/// The adiabatic excitation energy requires `ground_state_minimum` in Hartree
/// and convergence of the excited optimization and its electronic response.
/// The emission-side vertical gap is evaluated at the final excited geometry.
///
/// `cell` ((3, 3) lattice ROW vectors in BOHR) relaxes the atoms in that fixed
/// cell at Γ, and `kpoints` (n1, n2, n3) the atoms of its Born–von Kármán
/// supercell, primitive cells in `a1`-slowest order; neither takes `efield`
/// or a solvent.
///
/// Returns a dict: `positions` (n, 3) in Angstrom, `total_energy`,
/// `ground_energy`, `excitation_energy`, `adiabatic_excitation_energy`,
/// `gradient` (n, 3), `final_root`, `iterations`, `history` (list of
/// {iteration, energy, gradient_rms, step_norm, followed_root,
/// overlap_previous, overlap_initial, crossed, excitation_energy}),
/// `root_changes`, `converged`, `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, state = 1, charge = 0, uhf = 0, params = None,
    n_states = 2, td_method = None, td_triplet = false, td_tolerance = None,
    tracking_threshold = 0.8, refuse_on_lost_tracking = false,
    ground_state_minimum = None, max_iterations = None, gradient_tolerance = None,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None,
    solvent_params = None, efield = None, cell = None, kpoints = None, cpcmx = None, cpcmx_mode = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn optimize_excited_state<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    state: usize,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    n_states: usize,
    td_method: Option<String>,
    td_triplet: bool,
    td_tolerance: Option<f64>,
    tracking_threshold: f64,
    refuse_on_lost_tracking: bool,
    ground_state_minimum: Option<f64>,
    max_iterations: Option<usize>,
    gradient_tolerance: Option<f64>,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    solvent: Option<String>,
    solvent_params: Option<String>,
    efield: Option<[f64; 3]>,
    cell: Option<PyReadonlyArray2<'py, f64>>,
    kpoints: Option<[usize; 3]>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::response::excited_optimize::{
        ExcitedStateOptimizationOptions, optimize_excited_state as run,
    };
    if state == 0 {
        return Err(PyValueError::new_err(
            "optimize_excited_state: state indices are 1-based",
        ));
    }
    let (calculator, molecule, mut options) = property_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params,
        efield,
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
        Some("optimize_excited_state"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let molecule = on_crystal(molecule, &mut options, cell.as_ref(), kpoints)?;
    options.include_derivative_buffers = true;
    let method = match td_method.as_deref() {
        None | Some("tda") => crate::TdMethod::Tda,
        Some("rpa") => crate::TdMethod::Rpa,
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "unknown td_method '{other}'; use tda or rpa"
            )));
        }
    };
    let mut lbfgs = crate::LbfgsOptions {
        max_iterations: 240,
        initial_step: 0.05,
        max_line_search: 32,
        ..crate::LbfgsOptions::default()
    };
    if let Some(value) = max_iterations {
        lbfgs.max_iterations = value;
    }
    if let Some(value) = gradient_tolerance {
        lbfgs.gradient_rms_tolerance = value;
    }
    let excited_options = ExcitedStateOptimizationOptions {
        state_index: state - 1,
        td: crate::TdOptions {
            n_states,
            method,
            spin: if td_triplet {
                crate::TdSpin::Triplet
            } else {
                crate::TdSpin::Singlet
            },
            tolerance: td_tolerance.unwrap_or(crate::TdOptions::default().tolerance),
            ..crate::TdOptions::default()
        },
        lbfgs,
        tracking_threshold,
        refuse_on_lost_tracking,
        ground_state_minimum,
    };
    let (result, sink) =
        capture_solver_warnings(|| run(&calculator, &molecule, &options, &excited_options));
    let result = result.map_err(to_py_err)?;
    let out = PyDict::new(py);
    let angstrom: Vec<Vec<f64>> = result
        .molecule
        .atoms()
        .iter()
        .map(|atom| {
            atom.position
                .iter()
                .map(|value| value / crate::molecule::BOHR_PER_ANGSTROM)
                .collect()
        })
        .collect();
    out.set_item(
        "positions",
        PyArray2::from_vec2(py, &angstrom).map_err(|err| PyValueError::new_err(err.to_string()))?,
    )?;
    out.set_item("total_energy", result.total_energy)?;
    out.set_item("ground_energy", result.ground_energy)?;
    out.set_item("excitation_energy", result.excitation_energy)?;
    out.set_item(
        "adiabatic_excitation_energy",
        result.adiabatic_excitation_energy,
    )?;
    let gradient_rows: Vec<Vec<f64>> = result.gradient.iter().map(|row| row.to_vec()).collect();
    out.set_item(
        "gradient",
        PyArray2::from_vec2(py, &gradient_rows)
            .map_err(|err| PyValueError::new_err(err.to_string()))?,
    )?;
    out.set_item("final_root", result.final_root)?;
    out.set_item("iterations", result.iterations)?;
    let history = pyo3::types::PyList::empty(py);
    for step in &result.history {
        let entry = PyDict::new(py);
        entry.set_item("iteration", step.iteration.iteration)?;
        entry.set_item("energy", step.iteration.energy)?;
        entry.set_item("gradient_rms", step.iteration.gradient_rms)?;
        entry.set_item("step_norm", step.iteration.step_norm)?;
        entry.set_item("followed_root", step.followed_root)?;
        entry.set_item("overlap_previous", step.overlap_previous)?;
        entry.set_item("overlap_initial", step.overlap_initial)?;
        entry.set_item("crossed", step.crossed)?;
        entry.set_item("excitation_energy", step.excitation_energy)?;
        history.append(entry)?;
    }
    out.set_item("history", history)?;
    out.set_item("root_changes", result.root_changes.clone())?;
    let warnings = merge_warnings(&result.warnings, sink);
    set_report_and_solve(
        py,
        &out,
        &result.messages,
        &warnings,
        result.converged,
        None,
    )?;
    Ok(out)
}

/// FRANCK-CONDON vibronic band: the Duschinsky transform between two
/// geometries of one molecule and the multidimensional FC factors it
/// generates.
///
/// `positions_excited` is the optimized EXCITED-state geometry (Angstrom);
/// `state` (1-based) names the root whose ANALYTIC excited-state Hessian is
/// taken there. The ground-state Hessian is taken at `positions`.
///
/// The `ground_response_*` controls apply to the ground-state Hessian.
/// The excited-state Hessian uses its standard response solver settings.
///
/// The Duschinsky rotation's ORTHOGONALITY is measured and returned
/// (`orthogonality_residual`), not imposed; the excited geometry is
/// Eckart-aligned onto the ground one before the displacement is taken.
///
/// The truncation (`max_quanta_per_mode`, `max_total_quanta`) is reported
/// together with `sum_rule_fraction`, which is what fraction of the band it
/// captured (1 in the complete limit).
///
/// Returns a dict: `lines` (list of {quanta, wavenumber_cm, amplitude,
/// franck_condon, intensity}), `sum_rule_fraction`, `origin_franck_condon`,
/// `states_enumerated`, `orthogonality_residual`, `alignment_rmsd`,
/// `huang_rhys`, `ground_frequencies_cm`, `excited_frequencies_cm`,
/// `spectrum_text`, `ground_hessian`, `excited_hessian_converged`, and the
/// combined `converged`, `max_residual`, `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, positions_excited, state = 1, charge = 0, uhf = 0,
    params = None, n_states = 2, td_method = None, td_triplet = false,
    origin_cm = 0.0, max_quanta_per_mode = 4, max_total_quanta = 6,
    broadening_cm = 100.0, minimum_frequency_cm = None, oscillator_strength = 1.0,
    scf_max_cycles = None, scf_energy_tol = None, scf_density_tol = None,
    scf_residual_tol = None, mixer = None, etemp = None, solvent = None,
    solvent_params = None, ground_response_max_iterations = None, ground_response_tolerance = None, ground_response_accept_residual = None,
    ground_response_divergence_factor = None, ground_response_min_denominator = None,
    ground_response_preconditioner_floor = None, efield = None, cpcmx=None, cpcmx_mode=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn franck_condon<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    positions_excited: PyReadonlyArray2<'py, f64>,
    state: usize,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    n_states: usize,
    td_method: Option<String>,
    td_triplet: bool,
    origin_cm: f64,
    max_quanta_per_mode: usize,
    max_total_quanta: usize,
    broadening_cm: f64,
    minimum_frequency_cm: Option<f64>,
    oscillator_strength: f64,
    scf_max_cycles: Option<usize>,
    scf_energy_tol: Option<f64>,
    scf_density_tol: Option<f64>,
    scf_residual_tol: Option<f64>,
    mixer: Option<String>,
    etemp: Option<f64>,
    solvent: Option<String>,
    solvent_params: Option<String>,
    ground_response_max_iterations: Option<usize>,
    ground_response_tolerance: Option<f64>,
    ground_response_accept_residual: Option<f64>,
    ground_response_divergence_factor: Option<f64>,
    ground_response_min_denominator: Option<f64>,
    ground_response_preconditioner_floor: Option<f64>,
    efield: Option<[f64; 3]>,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::vibronic::{
        FranckCondonOptions, duschinsky_transform_with_reference_in_field, franck_condon_spectrum,
    };
    if state == 0 {
        return Err(PyValueError::new_err(
            "franck_condon: state indices are 1-based",
        ));
    }
    let (calculator, ground, mut options) = property_setup(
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
        cpcmx,
        cpcmx_mode,
        Some("franck_condon"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let (_, excited, _) = molecular_setup(
        &numbers,
        &positions_excited,
        charge,
        uhf,
        params,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    options.include_derivative_buffers = true;
    let solver = response_solver_config(ResponseSolverOverrides {
        max_iterations: ground_response_max_iterations,
        tolerance: ground_response_tolerance,
        accept_residual: ground_response_accept_residual,
        divergence_factor: ground_response_divergence_factor,
        min_denominator: ground_response_min_denominator,
        preconditioner_floor: ground_response_preconditioner_floor,
    })?;
    let td = crate::TdOptions {
        n_states,
        method: match td_method.as_deref() {
            None | Some("tda") => crate::TdMethod::Tda,
            Some("rpa") => crate::TdMethod::Rpa,
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "unknown td_method '{other}'; use tda or rpa"
                )));
            }
        },
        spin: if td_triplet {
            crate::TdSpin::Triplet
        } else {
            crate::TdSpin::Singlet
        },
        ..crate::TdOptions::default()
    };
    let floor = minimum_frequency_cm
        .unwrap_or(crate::anharmonic::AnharmonicOptions::default().minimum_frequency_cm);
    let (spectrum, sink) = capture_solver_warnings(|| {
        let ground_hessian =
            analytic_hessian_report_with_solver(&calculator, &ground, &options, &solver)?;
        let excited_report = crate::response::excited_hessian::excited_state_hessian(
            &calculator,
            &excited,
            &options,
            &td,
            state - 1,
            &crate::response::ResponseSolverConfig::default(),
        )?;
        let (transform, _, _) = duschinsky_transform_with_reference_in_field(
            &ground,
            &ground_hessian.cartesian,
            &excited,
            &excited_report.total_hessian,
            floor,
            options.electric_field,
        )?;
        let fc_options = FranckCondonOptions {
            max_quanta_per_mode,
            max_total_quanta,
            origin_cm,
            broadening_cm,
            oscillator_strength,
            ..FranckCondonOptions::default()
        };
        let spectrum = franck_condon_spectrum(&transform, &fc_options)?;
        let text = spectrum.export_text(broadening_cm, &fc_options)?;
        Ok((
            spectrum,
            text,
            ground_hessian,
            excited_report.converged,
            excited_report.max_residual,
            excited_report.warnings,
        ))
    });
    let (spectrum, text, ground_hessian, excited_converged, excited_residual, excited_warnings) =
        spectrum.map_err(to_py_err)?;
    let out = PyDict::new(py);
    let lines = pyo3::types::PyList::empty(py);
    for line in &spectrum.lines {
        let entry = PyDict::new(py);
        entry.set_item("quanta", line.quanta.clone())?;
        entry.set_item("wavenumber_cm", line.wavenumber_cm)?;
        entry.set_item("amplitude", line.amplitude)?;
        entry.set_item("franck_condon", line.franck_condon)?;
        entry.set_item("intensity", line.intensity)?;
        lines.append(entry)?;
    }
    out.set_item("lines", lines)?;
    out.set_item("sum_rule_fraction", spectrum.sum_rule_fraction)?;
    out.set_item("origin_franck_condon", spectrum.origin_franck_condon)?;
    out.set_item("states_enumerated", spectrum.states_enumerated)?;
    out.set_item(
        "orthogonality_residual",
        spectrum.duschinsky.orthogonality_residual,
    )?;
    out.set_item("alignment_rmsd", spectrum.duschinsky.alignment_rmsd)?;
    out.set_item(
        "huang_rhys",
        PyArray1::from_vec(py, spectrum.duschinsky.huang_rhys()),
    )?;
    out.set_item(
        "ground_frequencies_cm",
        PyArray1::from_vec(py, spectrum.duschinsky.ground_frequencies_cm.clone()),
    )?;
    out.set_item(
        "excited_frequencies_cm",
        PyArray1::from_vec(py, spectrum.duschinsky.excited_frequencies_cm.clone()),
    )?;
    out.set_item("spectrum_text", text)?;
    out.set_item("ground_hessian", hessian_solve_status(py, &ground_hessian)?)?;
    out.set_item("excited_hessian_converged", excited_converged)?;
    let mut warnings = merge_warnings(&spectrum.warnings, ground_hessian.warnings);
    warnings = merge_warnings(&warnings, excited_warnings);
    warnings = merge_warnings(&warnings, sink);
    set_report_and_solve(
        py,
        &out,
        &spectrum.messages,
        &warnings,
        ground_hessian.converged && excited_converged,
        Some(ground_hessian.max_cg_residual.max(excited_residual)),
    )?;
    Ok(out)
}

/// Analytic QUARTIC force constants on a coordinate BLOCK (`Eh/bohr^4`):
/// every `a <= b <= c <= d` quadruple within `coordinates` (`3*atom + axis`),
/// through the same `2n+2` engine the full Cartesian request uses, so a block
/// entry is bit-identical to the same entry there.
///
/// The quadruple count is `n(n+1)(n+2)(n+3)/24` in the block size `n`
/// (9 coordinates → 495), and each costs ~30 frozen-functional evaluations.
/// Molecular; closed AND open shell (the open-shell frozen-kernel engine branch is chosen inside the
/// library from the converged reference).
///
/// `solvent=` / `cpcmx=` / `cpcmx_mode=` are carried: the nuclear high-order
/// solvated route is ALPB, the CPCM-X ELECTROSTATIC core and the two CPCM-X
/// modes. CPCM-X PARAMETER PROVENANCE: no constant of the restoring term was
/// fitted to g-xTB — the COSMO-RS constants, the solvent σ-surfaces and the
/// SMD surface tensions are CPCM-X's own `gtb` / `xtb` sets, transferred as
/// they ship (`docs/solvation.md`).
///
/// Returns a dict: `quadruples` (as coordinates), `values` (n,),
/// `along_patterns` (always False), `max_abs`, `leg_solves`, `pair_solves`,
/// `max_residual`, `provenance`, `converged`, `messages`, `warnings`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, coordinates, charge = 0, uhf = 0, params = None,
    response_max_iterations = None, response_tolerance = None,
    response_accept_residual = None, response_divergence_factor = None,
    response_min_denominator = None, response_preconditioner_floor = None,
    allow_unconverged = false, scf_max_cycles = None, scf_energy_tol = None,
    scf_density_tol = None, scf_residual_tol = None, mixer = None, etemp = None, solvent = None, solvent_params = None, cpcmx = None, cpcmx_mode = None, nn_model = None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
fn analytic_quartic_force_constants_block<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    coordinates: Vec<usize>,
    charge: i32,
    uhf: u8,
    params: Option<String>,
    response_max_iterations: Option<usize>,
    response_tolerance: Option<f64>,
    response_accept_residual: Option<f64>,
    response_divergence_factor: Option<f64>,
    response_min_denominator: Option<f64>,
    response_preconditioner_floor: Option<f64>,
    allow_unconverged: bool,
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
    nn_model: Option<String>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (calculator, molecule, options) = molecular_setup(
        &numbers,
        &positions,
        charge,
        uhf,
        params.clone(),
        None,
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
    let mut options = with_nn_model("analytic_quartic_force_constants_block", nn_model.as_deref(), &molecule, options)?;
    apply_cpcmx(
        &mut options,
        &resolve_params(params)?,
        cpcmx.as_deref(),
        cpcmx_mode.as_deref(),
    )?;
    let quartic_options = crate::response::quartic_force::AnalyticQuarticOptions {
        solver: response_solver_config(ResponseSolverOverrides {
            max_iterations: response_max_iterations,
            tolerance: response_tolerance,
            accept_residual: response_accept_residual,
            divergence_factor: response_divergence_factor,
            min_denominator: response_min_denominator,
            preconditioner_floor: response_preconditioner_floor,
        })?,
        assembly: assembly_options(allow_unconverged),
    };
    let (constants, sink) = capture_solver_warnings(|| {
        crate::response::quartic_force::analytic_quartic_force_constants_block(
            &calculator,
            &molecule,
            &options,
            &quartic_options,
            &coordinates,
        )
    });
    let constants = constants.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item(
        "quadruples",
        constants
            .quadruples
            .iter()
            .map(|q| q.to_vec())
            .collect::<Vec<_>>(),
    )?;
    out.set_item("values", PyArray1::from_vec(py, constants.values.clone()))?;
    // Coordinates, not pattern indices — the same key the full Cartesian
    // entry sets, so a reader never has to ask which table the indices are
    // into.
    out.set_item("along_patterns", false)?;
    out.set_item("max_abs", constants.max_abs())?;
    out.set_item("leg_solves", constants.leg_solves)?;
    out.set_item("pair_solves", constants.pair_solves)?;
    out.set_item("provenance", format!("{:?}", constants.provenance))?;
    let warnings = merge_warnings(&constants.warnings, sink);
    set_report_and_solve(
        py,
        &out,
        &[],
        &warnings,
        constants.converged,
        Some(constants.max_residual),
    )?;
    Ok(out)
}

/// Internal diagnostics for the reproducible profiling harness. Enable the
/// profiler before import with RUST_GXTB_PROFILE=1; nested times are inclusive.
#[pyfunction]
fn _profile_snapshot() -> Vec<(String, u64, f64)> {
    crate::profiler::profile_snapshot()
        .into_iter()
        .map(|sample| (sample.label, sample.calls, sample.total.as_secs_f64()))
        .collect()
}

/// Name of the instruction set of the vectorized loops: `"avx2"` or
/// `"baseline"`. Results do not depend on it. `GXTB_RS_SIMD=baseline` in the
/// environment turns AVX2 off.
#[pyfunction]
fn simd_instruction_set() -> &'static str {
    crate::simd::instruction_set().label()
}

#[pyfunction]
fn _profile_reset() {
    crate::profiler::reset_profile();
}

/// Runs in a child process right after `os.fork`.
#[pyfunction]
fn _renew_pool_after_fork() -> PyResult<()> {
    crate::threads::renew_pool_after_fork().map_err(|error| {
        pyo3::exceptions::PyRuntimeError::new_err(format!(
            "gxtb_rs cannot start threads in this forked process ({error}); start it with the \
             \"spawn\" method of multiprocessing"
        ))
    })?;
    Ok(())
}

/// Have every forked child renew its pool; a platform without `fork` has no
/// such hook.
fn register_fork_hook(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let os = module.py().import("os")?;
    if !os.hasattr("register_at_fork")? {
        return Ok(());
    }
    let hooks = PyDict::new(module.py());
    hooks.set_item("after_in_child", wrap_pyfunction!(_renew_pool_after_fork, module)?)?;
    os.call_method("register_at_fork", (), Some(&hooks))?;
    Ok(())
}

/// Put the Python `saddle_check=` / `descend_saddle=` keywords on the SCF
/// options ([`crate::response::saddle_reference`]).
fn apply_saddle_options(
    options: &mut crate::integrals::GeneratedScfOptions,
    saddle_check: Option<&str>,
    descend_saddle: bool,
) -> PyResult<()> {
    if let Some(value) = saddle_check {
        options.saddle_check = crate::response::saddle_reference::SaddleCheck::parse(value).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "saddle_check={value:?}: expected 'transition-metals', 'all' or 'off'"
            ))
        })?;
    }
    options.descend_saddle = descend_saddle;
    Ok(())
}

#[pymodule]
fn gxtb_rs(module: &Bound<'_, PyModule>) -> PyResult<()> {
    // design §12 (the thread-pool policy), the same policy the native CLI applies in `run_cli`: the
    // global rayon pool is sized to the PHYSICAL cores at import, before any
    // entry point can start parallel work, unless `RAYON_NUM_THREADS` names a
    // count. Pool size does not enter any value (see `threads`).
    crate::threads::configure_global_thread_pool();
    register_fork_hook(module)?;
    module.add_function(wrap_pyfunction!(_profile_snapshot, module)?)?;
    module.add_function(wrap_pyfunction!(_profile_reset, module)?)?;
    module.add_function(wrap_pyfunction!(simd_instruction_set, module)?)?;
    module.add_function(wrap_pyfunction!(calculate, module)?)?;
    module.add_function(wrap_pyfunction!(periodic_calculate, module)?)?;
    module.add_function(wrap_pyfunction!(optimize_periodic, module)?)?;
    module.add_function(wrap_pyfunction!(hessian, module)?)?;
    module.add_function(wrap_pyfunction!(frequencies, module)?)?;
    module.add_function(wrap_pyfunction!(excitations, module)?)?;
    module.add_function(wrap_pyfunction!(roks, module)?)?;
    module.add_function(wrap_pyfunction!(mrsf, module)?)?;
    module.add_function(wrap_pyfunction!(td_ecd, module)?)?;
    module.add_function(wrap_pyfunction!(polarizability, module)?)?;
    module.add_function(wrap_pyfunction!(vibrational_spectra, module)?)?;
    // design §11c (the surface-wiring backlog): one entry point per implemented feature. The
    // `features::feature_registry()` test in `src/features.rs` asserts that
    // every `python_name` it declares appears in this list, so a feature
    // that regressed to CLI-only fails `cargo test`.
    module.add_function(wrap_pyfunction!(hyperpolarizability, module)?)?;
    module.add_function(wrap_pyfunction!(second_hyperpolarizability, module)?)?;
    module.add_function(wrap_pyfunction!(anharmonic, module)?)?;
    module.add_function(wrap_pyfunction!(elastic_constants, module)?)?;
    module.add_function(wrap_pyfunction!(third_order_elastic_constants, module)?)?;
    module.add_function(wrap_pyfunction!(fourth_order_elastic_constants, module)?)?;
    module.add_function(wrap_pyfunction!(phonons, module)?)?;
    module.add_function(wrap_pyfunction!(phonon_band, module)?)?;
    module.add_function(wrap_pyfunction!(born_charges, module)?)?;
    module.add_function(wrap_pyfunction!(dielectric_tensor, module)?)?;
    module.add_function(wrap_pyfunction!(periodic_hyperpolarizability, module)?)?;
    module.add_function(wrap_pyfunction!(periodic_raman, module)?)?;
    module.add_function(wrap_pyfunction!(dielectric_at_q, module)?)?;
    module.add_function(wrap_pyfunction!(berry_polarization, module)?)?;
    module.add_function(wrap_pyfunction!(quantum_hall, module)?)?;
    module.add_function(wrap_pyfunction!(effective_mass, module)?)?;
    module.add_function(wrap_pyfunction!(boltzmann_transport, module)?)?;
    module.add_function(wrap_pyfunction!(wannier_flow, module)?)?;
    module.add_function(wrap_pyfunction!(berry_curvature_dipole, module)?)?;
    module.add_function(wrap_pyfunction!(cubic_force_constants, module)?)?;
    module.add_function(wrap_pyfunction!(conceptual_dft, module)?)?;
    module.add_function(wrap_pyfunction!(spin_conceptual_dft, module)?)?;
    module.add_function(wrap_pyfunction!(magnetic_field, module)?)?;
    module.add_function(wrap_pyfunction!(magnetic_field_gradient, module)?)?;
    module.add_function(wrap_pyfunction!(cubic_force_constants_along, module)?)?;
    module.add_function(wrap_pyfunction!(quartic_force_constants_along, module)?)?;
    module.add_function(wrap_pyfunction!(gruneisen, module)?)?;
    module.add_function(wrap_pyfunction!(phonon_thermodynamics, module)?)?;
    module.add_function(wrap_pyfunction!(elastic_moduli, module)?)?;
    module.add_function(wrap_pyfunction!(christoffel_velocities, module)?)?;
    module.add_function(wrap_pyfunction!(quasi_harmonic, module)?)?;
    module.add_function(wrap_pyfunction!(crystal_ir, module)?)?;
    module.add_function(wrap_pyfunction!(electron_phonon, module)?)?;
    module.add_function(wrap_pyfunction!(electrostriction, module)?)?;
    module.add_function(wrap_pyfunction!(piezo_higher, module)?)?;
    module.add_function(wrap_pyfunction!(equation_of_state, module)?)?;
    module.add_function(wrap_pyfunction!(quartic_force_constants, module)?)?;
    module.add_function(wrap_pyfunction!(static_dielectric, module)?)?;
    module.add_function(wrap_pyfunction!(electronic_structure, module)?)?;
    module.add_function(wrap_pyfunction!(molecular_multipole, module)?)?;
    module.add_function(wrap_pyfunction!(multipole_gradient, module)?)?;
    module.add_function(wrap_pyfunction!(orbital_energy_gradients, module)?)?;
    module.add_function(wrap_pyfunction!(frontier_gap_gradient, module)?)?;
    module.add_function(wrap_pyfunction!(hyperfine, module)?)?;
    module.add_function(wrap_pyfunction!(magnetizability, module)?)?;
    module.add_function(wrap_pyfunction!(magnetizability_gradient, module)?)?;
    module.add_function(wrap_pyfunction!(hypermagnetizability, module)?)?;
    module.add_function(wrap_pyfunction!(vcd, module)?)?;
    module.add_function(wrap_pyfunction!(ecd_spectrum, module)?)?;
    module.add_function(wrap_pyfunction!(nmr_spectrum, module)?)?;
    module.add_function(wrap_pyfunction!(cotton_mouton, module)?)?;
    module.add_function(wrap_pyfunction!(mcd, module)?)?;
    module.add_function(wrap_pyfunction!(molecular_curie::molecular_mcd_curie, module)?)?;
    module.add_function(wrap_pyfunction!(td_ecd_giao, module)?)?;
    module.add_function(wrap_pyfunction!(magnon, module)?)?;
    module.add_function(wrap_pyfunction!(spin_orbit, module)?)?;
    module.add_function(wrap_pyfunction!(g_tensor, module)?)?;
    module.add_function(wrap_pyfunction!(magnetoelectric, module)?)?;
    module.add_function(wrap_pyfunction!(magneto_optical, module)?)?;
    module.add_function(wrap_pyfunction!(spinor_dynamic_polarizability, module)?)?;
    module.add_function(wrap_pyfunction!(broken_symmetry_exchange, module)?)?;
    module.add_function(wrap_pyfunction!(optical_activity, module)?)?;
    module.add_function(wrap_pyfunction!(roa, module)?)?;
    module.add_function(wrap_pyfunction!(spin_spiral, module)?)?;
    module.add_function(wrap_pyfunction!(dmi, module)?)?;
    module.add_function(wrap_pyfunction!(magnetic_anisotropy, module)?)?;
    module.add_function(wrap_pyfunction!(bands, module)?)?;
    module.add_function(wrap_pyfunction!(dos, module)?)?;
    module.add_function(wrap_pyfunction!(write_molden, module)?)?;
    module.add_function(wrap_pyfunction!(response_derivatives, module)?)?;
    module.add_function(wrap_pyfunction!(divide_conquer, module)?)?;
    module.add_function(wrap_pyfunction!(cli_main, module)?)?;
    module.add_function(wrap_pyfunction!(train_cli_main, module)?)?;
    module.add_function(wrap_pyfunction!(feature_registry, module)?)?;
    // surface wiring: The piezoelectric response piezoelectricity, the design §9 spin
    // response, α(ω) and the orbital JSON export.
    module.add_function(wrap_pyfunction!(piezoelectric_tensor, module)?)?;
    module.add_function(wrap_pyfunction!(spin_susceptibility, module)?)?;
    module.add_function(wrap_pyfunction!(pauli_susceptibility, module)?)?;
    module.add_function(wrap_pyfunction!(fermi_contact_couplings, module)?)?;
    // Molecular orbital NMR shielding and four-channel J coupling.
    module.add_function(wrap_pyfunction!(nmr_shieldings, module)?)?;
    module.add_function(wrap_pyfunction!(spin_spin_couplings, module)?)?;
    // design §17 STAB: wavefunction stability analysis + the opt-in
    // follow-into-the-basin mechanism.
    module.add_function(wrap_pyfunction!(stability, module)?)?;
    module.add_function(wrap_pyfunction!(dynamic_polarizability, module)?)?;
    module.add_function(wrap_pyfunction!(lanczos_spectrum, module)?)?;
    module.add_function(wrap_pyfunction!(quantum_metric, module)?)?;
    module.add_function(wrap_pyfunction!(save_orbitals, module)?)?;
    // surface wiring: periodic DC at Γ, the DC stress, and the
    // three MOLECULAR ANALYTIC response tensors. The `analytic_` prefix
    // separates the last two from the periodic phonon `cubic_force_constants`
    // / `quartic_force_constants` above — different objects, different routes.
    module.add_function(wrap_pyfunction!(periodic_dc, module)?)?;
    module.add_function(wrap_pyfunction!(dc_stress, module)?)?;
    module.add_function(wrap_pyfunction!(hyper_raman, module)?)?;
    module.add_function(wrap_pyfunction!(analytic_quartic_force_constants, module)?)?;
    module.add_function(wrap_pyfunction!(analytic_mixed_derivatives, module)?)?;
    module.add_function(wrap_pyfunction!(
        analytic_quartic_force_constants_tensor,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(analytic_cubic_force_constants, module)?)?;
    module.add_function(wrap_pyfunction!(
        analytic_cubic_force_constants_along,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        analytic_cubic_force_constants_block,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        analytic_quartic_force_constants_block,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(anharmonic_intensities, module)?)?;
    module.add_function(wrap_pyfunction!(optimize_excited_state, module)?)?;
    module.add_function(wrap_pyfunction!(franck_condon, module)?)?;
    module.add_function(wrap_pyfunction!(vibronic_absorption, module)?)?;
    module.add_function(wrap_pyfunction!(gks, module)?)?;
    module.add_function(wrap_pyfunction!(gks_orbital_magnetization, module)?)?;
    module.add_function(wrap_pyfunction!(hall_conductivity, module)?)?;
    module.add_function(wrap_pyfunction!(response_diagnostic, module)?)?;
    module.add_function(wrap_pyfunction!(magnetic_gamma::periodic_magnetic_gamma_scf, module)?)?;
    module.add_function(wrap_pyfunction!(converse_nmr_shieldings, module)?)?;
    module.add_function(wrap_pyfunction!(periodic_direct_nmr::projected_direct_nmr_shieldings, module)?)?;
    module.add_function(wrap_pyfunction!(exafs, module)?)?;
    module.add_function(wrap_pyfunction!(floquet_multitone, module)?)?;
    module.add_function(wrap_pyfunction!(floquet_scc, module)?)?;
    module.add_function(wrap_pyfunction!(floquet_branch_overlap, module)?)?;
    module.add_function(wrap_pyfunction!(floquet_geometry, module)?)?;
    module.add_function(wrap_pyfunction!(floquet_surface_direction, module)?)?;
    module.add_function(wrap_pyfunction!(floquet_dynamics, module)?)?;
    module.add_function(wrap_pyfunction!(floquet_spectrum, module)?)?;
    module.add_function(wrap_pyfunction!(nexafs, module)?)?;
    module.add_function(wrap_pyfunction!(ionic_virtual_orbitals, module)?)?;
    module.add_function(wrap_pyfunction!(ionic_parent_excitations, module)?)?;
    module.add_function(wrap_pyfunction!(ionic_attachment_excitations, module)?)?;
    module.add_function(wrap_pyfunction!(ionic_energy_gradient, module)?)?;
    module.add_function(wrap_pyfunction!(ionic_energy_hessian, module)?)?;
    module.add_function(wrap_pyfunction!(extended_excitations, module)?)?;
    module.add_function(wrap_pyfunction!(extended_energy_gradient, module)?)?;
    module.add_function(wrap_pyfunction!(extended_energy_hessian, module)?)?;
    module.add_function(wrap_pyfunction!(ionic_spin_orbit_excitations, module)?)?;
    module.add_function(wrap_pyfunction!(ionic_two_component_excitations, module)?)?;
    module.add_function(wrap_pyfunction!(ionic_mcd_curie, module)?)?;
    module.add_function(wrap_pyfunction!(xanes, module)?)?;
    //: the reported Hessian / frequency entries. `hessian` and
    // `frequencies` above keep their bare-array returns (published API); these
    // are the SAME computation with the design §2.2 verdict attached, and are
    // what the ASE getters call so `calc.converged` is right after a Hessian.
    module.add_function(wrap_pyfunction!(hessian_report, module)?)?;
    module.add_function(wrap_pyfunction!(frequencies_report, module)?)?;
    // Same source as the CLI's --version and the Cargo manifest, so the three
    // cannot disagree.
    module.add("__version__", crate::VERSION)?;
    // THE project's Angstrom->bohr factor, exported so the ASE wrapper stops
    // carrying its own. `ase.units.Bohr` is an OLDER CODATA and differs by
    // 6.41e-10 relative, which is a geometry disagreement between the CLI and
    // ASE for the same Angstrom input: measured 1.12e-13 on the energy and
    // 4.13e-9 on beta (a review). One constant, defined at
    // `molecule::BOHR_PER_ANGSTROM` with its CODATA year.
    module.add("BOHR_PER_ANGSTROM", crate::molecule::BOHR_PER_ANGSTROM)?;
    module.add(
        "__doc__",
        "g-xTB single-point energies, gradients, charges, dipole, the SCC \
         electronic state (orbitals=True: MO energies/coefficients/occupations \
         + HOMO/LUMO/gap), Cartesian Hessian (numerical or fully-analytic; \
         method='numerical'|'analytic'), harmonic frequencies, TD excited \
         states (excitations(): TDA/RPA linear response + analytic \
         excited-state gradients), and static polarizabilities (Rust core). \
         SCC convergence is tunable via the scf_max_cycles / scf_energy_tol / \
         scf_density_tol / scf_residual_tol kwargs (defaults = official g-xTB). \
         Atomic units only (Bohr, Hartree); frequencies in cm^-1. \
         design §11c (the surface-wiring backlog) adds one entry point per implemented feature: \
         hyperpolarizability(), second_hyperpolarizability() (the SAME \
         object at static, third-harmonic, optical-Kerr and dc-Kerr \
         arguments), anharmonic(), elastic_constants(), \
         third_order_elastic_constants(), fourth_order_elastic_constants(), \
         phonons(), phonon_band(), born_charges(), cubic_force_constants(), \
         gruneisen(), hyperfine(), bands(), dos(), write_molden(), \
         response_derivatives() and divide_conquer(). The periodic electric-field response periodic \
         response family is dielectric_tensor() (the FIRST-PRINCIPLES eps_inf, \
         unrelated to the phonon band path's eps_inf INPUT), \
         born_charges(source='dfpt') beside the default source='model', and \
         berry_polarization() — whose P is defined only MODULO the quantum \
         a/V, so it always returns `quantum`, `sampled` and `determined` \
         beside `total`. Each returns a dict; \
         those backed by a library `…Report` also return `messages` and \
         `warnings` — READ THEM, they carry the withheld-term and \
         validity verdicts that decide whether a number means anything.",
    )?;
    Ok(())
}
