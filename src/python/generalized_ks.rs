// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Python entry point for noncollinear spinor g-xTB of molecules and cells.

use std::collections::BTreeMap;

use super::{
    apply_cpcmx, capture_solver_warnings, lattice_from_array_with_periodicity, matrix_to_array,
    molecular_setup, periodic_setup, resolve_params, restricted_open::set_harmonic_items,
    set_solve_report, to_py_err, zeta_model_from_python,
};
use crate::spin::generalized_ks::{
    GksDerivativeOrder, MolecularGksResult, molecular_gks, molecular_gks_hessian,
    molecular_gks_hessian_with_soc, molecular_gks_with_soc, periodic_gks,
    periodic_gks_orbital_magnetization, periodic_gks_with_stress,
};
use crate::spin::noncollinear::SpinRotation;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList},
};

fn spin_rotations_from_python(rows: Option<Vec<[f64; 4]>>) -> PyResult<Option<Vec<SpinRotation>>> {
    rows.map(|rows| {
        rows.into_iter()
            .map(|[x, y, z, angle]| SpinRotation::about([x, y, z], angle.to_radians()))
            .collect::<crate::Result<Vec<_>>>()
    })
    .transpose()
    .map_err(to_py_err)
}

/// Noncollinear spinor g-xTB of a molecule or a cell, in atomic units.
///
/// `stress` adds `(1/V) dA/d(strain)` of a cell. `follow_instabilities`
/// diagonalizes the second variation of the converged state and follows a
/// negative direction to a lower stationary point (`lowest_curvature`,
/// `instabilities_followed`). A Hessian brings the harmonic frequencies and,
/// for a molecule, the static polarizability, the atomic polar tensors and the
/// IR intensities. `masses` (amu) act on the modes only.
#[pyfunction]
#[pyo3(signature=(numbers,positions,cell=None,*,pbc=None,kpoints=None,order=0,spin_rotations=None,spin_weights=false,soc_zeta=None,soc_provenance=None,soc_model=None,charge=0,uhf=0,params=None,efield=None,scf_max_cycles=None,scf_energy_tol=None,scf_density_tol=None,scf_residual_tol=None,mixer=None,etemp=None,solvent=None,solvent_params=None,stress=false,follow_instabilities=false,cpcmx=None,cpcmx_mode=None,masses=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
pub(super) fn gks<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: Option<PyReadonlyArray2<'py, f64>>,
    pbc: Option<[bool; 3]>,
    kpoints: Option<[usize; 3]>,
    order: u8,
    spin_rotations: Option<Vec<[f64; 4]>>,
    spin_weights: bool,
    soc_zeta: Option<BTreeMap<(usize, usize), f64>>,
    soc_provenance: Option<String>,
    soc_model: Option<String>,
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
    stress: bool,
    follow_instabilities: bool,
    cpcmx: Option<String>,
    cpcmx_mode: Option<String>,
    masses: Option<Vec<f64>>,
    keep_degenerate_state: bool,
    saddle_check: Option<String>,
    descend_saddle: bool,
) -> PyResult<Bound<'py, PyDict>> {
    if order > 2 {
        return Err(PyValueError::new_err(
            "GKS order must be 0 (energy), 1 (gradient), or 2 (Hessian)",
        ));
    }
    if cell.is_none() && (pbc.is_some() || kpoints.is_some() || stress) {
        return Err(PyValueError::new_err("periodic GKS controls require cell="));
    }
    let soc = if soc_zeta.is_some() || soc_provenance.is_some() || soc_model.is_some() {
        Some(zeta_model_from_python(
            "gks",
            soc_zeta,
            soc_provenance,
            soc_model,
        )?)
    } else {
        None
    };
    let rotations = spin_rotations_from_python(spin_rotations)?;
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
    options.scf.follow_spinor_instabilities = follow_instabilities;
    let out = PyDict::new(py);
    if let Some(cell) = cell.as_ref() {
        let periodicity =
            crate::molecule::Periodicity::new(pbc.unwrap_or([true; 3])).map_err(to_py_err)?;
        molecule = molecule.with_cell(lattice_from_array_with_periodicity(cell, periodicity)?);
        options.kpoint_grid = kpoints;
        let rank = [
            GksDerivativeOrder::Energy,
            GksDerivativeOrder::Gradient,
            GksDerivativeOrder::Hessian,
        ][order as usize];
        let evaluate = if stress {
            periodic_gks_with_stress
        } else {
            periodic_gks
        };
        let (report, warnings) = capture_solver_warnings(|| {
            evaluate(
                &calculator,
                &molecule,
                options,
                rank,
                rotations.as_deref(),
                soc.as_ref(),
            )
        });
        let report = report.map_err(to_py_err)?;
        let reference = &report.supercell;
        let bands = reference
            .spinor
            .bands
            .as_ref()
            .expect("periodic spinor bands");
        set_reference(
            py,
            &out,
            reference,
            report.replicas,
            report.gradient.as_deref(),
        )?;
        out.set_item("periodic_axes", report.periodic_axes.to_vec())?;
        out.set_item("kpoint_grid", report.grid.to_vec())?;
        out.set_item("bvk_replicas", report.replicas)?;
        out.set_item("energy_normalization", "primitive cell")?;
        let fractional: Vec<_> = bands.kpoints.iter().map(|k| k.fractional).collect();
        out.set_item("kpoints_fractional", rows(py, &fractional)?)?;
        out.set_item(
            "kpoint_weights",
            bands.kpoints.iter().map(|k| k.weight).collect::<Vec<_>>(),
        )?;
        out.set_item("band_energies", &bands.energies)?;
        out.set_item("band_occupations", &bands.occupations)?;
        if let Some(stress) = &report.stress {
            out.set_item("stress", rows(py, stress)?)?;
            out.set_item("stress_units", "Eh/bohr^3")?;
        }
        if let Some(hessian) = &report.hessian {
            out.set_item("hessian", matrix_to_array(py, hessian))?;
            set_harmonic_items(py, &out, &molecule, hessian, None, None, masses.as_deref())?;
            out.set_item("hessian_units", "Eh/bohr^2")?;
            out.set_item("spin_rotation_nullity", report.spin_rotation_nullity)?;
            out.set_item("hessian_asymmetry", report.supercell_hessian_asymmetry)?;
            out.set_item("thermal_stability_floor", report.thermal_stability_floor)?;
            out.set_item(
                "smallest_orbital_curvature",
                report.smallest_orbital_curvature,
            )?;
            out.set_item(
                "response_residual_units",
                if reference.spinor.thermal.is_some() {
                    "Eh^1/2"
                } else {
                    "Eh"
                },
            )?;
        }
        if spin_weights {
            set_spin_analysis(py, &out, reference)?;
            out.set_item(
                "spin_projection_scope",
                if reference.spinor.thermal.is_some() {
                    "fixed electron sector of the finite BvK Fermi ensemble"
                } else {
                    "full finite BvK determinant"
                },
            )?;
        }
        set_solve_report(
            py,
            Some(&out),
            Some(reference.spinor.converged),
            report.response_residual,
            &warnings,
        )?;
        return Ok(out);
    }
    let (reference, residual, warnings) = if order == 2 {
        let (hessian, warnings) = capture_solver_warnings(|| match &soc {
            Some(model) => molecular_gks_hessian_with_soc(
                &calculator,
                &molecule,
                options,
                rotations.as_deref(),
                model,
            ),
            None => molecular_gks_hessian(&calculator, &molecule, options, rotations.as_deref()),
        });
        let hessian = hessian.map_err(to_py_err)?;
        out.set_item("hessian", matrix_to_array(py, &hessian.matrix))?;
        set_harmonic_items(
            py,
            &out,
            &molecule,
            &hessian.matrix,
            hessian.electric.as_ref(),
            efield,
            masses.as_deref(),
        )?;
        out.set_item("hessian_units", "Eh/bohr^2")?;
        out.set_item("hessian_asymmetry", hessian.asymmetry)?;
        out.set_item("spin_rotation_nullity", hessian.spin_rotation_nullity)?;
        out.set_item("thermal_stability_floor", hessian.thermal_stability_floor)?;
        out.set_item(
            "response_residual_units",
            if hessian.reference.spinor.thermal.is_some() {
                "Eh^1/2"
            } else {
                "Eh"
            },
        )?;
        out.set_item(
            "smallest_orbital_curvature",
            hessian.smallest_orbital_curvature,
        )?;
        out.set_item("hessian_provenance", format!("{:?}", hessian.provenance))?;
        (hessian.reference, Some(hessian.response_residual), warnings)
    } else {
        let (reference, warnings) = capture_solver_warnings(|| match &soc {
            Some(model) => molecular_gks_with_soc(
                &calculator,
                &molecule,
                options,
                rotations.as_deref(),
                order == 1,
                model,
            ),
            None => molecular_gks(
                &calculator,
                &molecule,
                options,
                rotations.as_deref(),
                order == 1,
            ),
        });
        (reference.map_err(to_py_err)?, None, warnings)
    };
    set_reference(py, &out, &reference, 1, reference.gradient.as_deref())?;
    if spin_weights {
        set_spin_analysis(py, &out, &reference)?;
    }
    set_solve_report(
        py,
        Some(&out),
        Some(reference.spinor.converged),
        residual,
        &warnings,
    )?;
    Ok(out)
}

/// Projected orbital magnetization of a zero-temperature insulating bulk
/// spinor reference. Geometry and chemical potential use atomic units.
#[pyfunction]
#[pyo3(signature=(numbers, positions, cell, *, kpoints=None, spin_rotations=None,
    soc_zeta=None, soc_provenance=None, soc_model=None, chemical_potential=None,
    charge=0, uhf=0, params=None, scf_max_cycles=None, scf_energy_tol=None,
    scf_density_tol=None, scf_residual_tol=None, mixer=None, etemp=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn gks_orbital_magnetization<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    kpoints: Option<[usize; 3]>,
    spin_rotations: Option<Vec<[f64; 4]>>,
    soc_zeta: Option<BTreeMap<(usize, usize), f64>>,
    soc_provenance: Option<String>,
    soc_model: Option<String>,
    chemical_potential: Option<f64>,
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
    let rotations = spin_rotations_from_python(spin_rotations)?;
    let soc = if soc_zeta.is_some() || soc_provenance.is_some() || soc_model.is_some() {
        Some(zeta_model_from_python(
            "gks_orbital_magnetization",
            soc_zeta,
            soc_provenance,
            soc_model,
        )?)
    } else {
        None
    };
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
    options.kpoint_grid = kpoints;
    let (report, mut warnings) = capture_solver_warnings(|| {
        periodic_gks_orbital_magnetization(
            &calculator,
            &molecule,
            options,
            rotations.as_deref(),
            soc.as_ref(),
            chemical_potential,
        )
    });
    let report = report.map_err(to_py_err)?;
    warnings.extend(report.orbital.warnings);
    let out = PyDict::new(py);
    out.set_item("magnetization", report.orbital.m.to_vec())?;
    out.set_item("units", "atomic units of magnetic moment per bohr^3")?;
    out.set_item(
        "chemical_potential_hartree",
        report.chemical_potential_hartree,
    )?;
    out.set_item("cell_volume_bohr3", report.cell_volume_bohr3)?;
    out.set_item("kpoint_grid", report.kpoint_grid.to_vec())?;
    out.set_item("method", "projected")?;
    out.set_item("provenance", "analytic")?;
    set_solve_report(
        py,
        Some(&out),
        Some(report.orbital.converged),
        None,
        &warnings,
    )?;
    Ok(out)
}

fn set_spin_analysis(
    py: Python<'_>,
    out: &Bound<'_, PyDict>,
    result: &MolecularGksResult,
) -> PyResult<()> {
    let spin = result.spin_weights().map_err(to_py_err)?;
    let weights = PyList::empty(py);
    for entry in spin.weights {
        let row = PyDict::new(py);
        row.set_item("two_s", entry.two_s)?;
        row.set_item("multiplicity", entry.multiplicity)?;
        row.set_item("weight", entry.weight)?;
        weights.append(row)?;
    }
    let report = PyDict::new(py);
    report.set_item("spin_squared", spin.spin_squared)?;
    report.set_item("independent_spin_squared", spin.determinant_spin_squared)?;
    if spin.conditional_electron_count.is_none() {
        report.set_item("determinant_spin_squared", spin.determinant_spin_squared)?;
    }
    report.set_item("spin_squared_residual", spin.spin_squared_residual)?;
    report.set_item("normalization_residual", spin.normalization_residual)?;
    report.set_item("imaginary_residual", spin.imaginary_residual)?;
    report.set_item("minimum_raw_weight", spin.minimum_raw_weight)?;
    report.set_item("quadrature_points", spin.quadrature_points)?;
    report.set_item("occupied_metric_residual", spin.occupied_metric_residual)?;
    report.set_item(
        "conditional_electron_count",
        spin.conditional_electron_count,
    )?;
    report.set_item("sector_probability", spin.sector_probability)?;
    out.set_item("spin_weights", weights)?;
    out.set_item("spin_analysis", report)?;
    if spin.conditional_electron_count.is_some() {
        out.set_item(
            "spin_projection_scope",
            "fixed electron sector of the molecular Fermi ensemble",
        )?;
    }
    Ok(())
}

fn set_reference(
    py: Python<'_>,
    out: &Bound<'_, PyDict>,
    result: &MolecularGksResult,
    replicas: usize,
    gradient: Option<&[[f64; 3]]>,
) -> PyResult<()> {
    let scale = 1.0 / replicas as f64;
    out.set_item("energy", result.energy.total() * scale)?;
    out.set_item("free_energy", result.energy.free_energy() * scale)?;
    out.set_item(
        "electronic_entropy",
        result.energy.components.electronic_entropy * scale,
    )?;
    out.set_item("energy_units", "Eh")?;
    out.set_item("provenance", "analytic")?;
    out.set_item("scf_cycles", result.spinor.cycles)?;
    if let Some(dipole) = result.dipole {
        out.set_item("dipole", PyArray1::from_vec(py, dipole.to_vec()))?;
    }
    if let Some(stability) = &result.spinor.stability {
        out.set_item("lowest_curvature", stability.lowest_curvature)?;
        out.set_item("instabilities_followed", stability.descents)?;
    }
    if let Some(thermal) = &result.spinor.thermal {
        out.set_item("electronic_kt", thermal.kt)?;
        out.set_item("chemical_potential", thermal.chemical_potential)?;
        out.set_item("orbital_occupations", &thermal.occupations)?;
        out.set_item("orbital_energies", &result.spinor.orbital_energies)?;
    }
    if let Some(soc) = &result.spin_orbit {
        let report = PyDict::new(py);
        report.set_item("energy", result.energy.spin_orbit * scale)?;
        report.set_item("provenance", &soc.provenance)?;
        report.set_item("limitation", &soc.limitation)?;
        report.set_item("max_abs", soc.max_abs)?;
        report.set_item("hermiticity_residual", soc.hermiticity_residual)?;
        out.set_item("spin_orbit", report)?;
        if result.spinor.thermal.is_none() {
            out.set_item("orbital_energies", &result.spinor.orbital_energies)?;
        }
    }
    if let Some(gradient) = gradient {
        out.set_item("gradient", rows(py, gradient)?)?;
        out.set_item("gradient_units", "Eh/bohr")?;
    }
    out.set_item(
        "shell_magnetization",
        rows(
            py,
            &result.spinor.magnetization[..result.spinor.magnetization.len() / replicas],
        )?,
    )?;
    Ok(())
}

fn rows<'py>(py: Python<'py>, data: &[[f64; 3]]) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let data: Vec<_> = data.iter().map(|row| row.to_vec()).collect();
    PyArray2::from_vec2(py, &data).map_err(|error| PyValueError::new_err(error.to_string()))
}
