// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Native bindings for the molecular active-space population contribution.

use super::{property_setup, to_py_err, zeta_model_from_python};
use crate::magnetic::{MOLECULAR_CURIE_MODEL, MolecularCurieOptions, molecular_faraday_curie};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{
    prelude::*,
    types::{PyDict, PyList},
};
use std::collections::BTreeMap;

/// Weak-field Curie terms of the lowest frozen active-space molecular CI
/// multiplet. Positions are in bohr.
#[pyfunction]
#[pyo3(signature=(numbers, positions, *, guide_charge, active_orbitals, frozen_orbitals=0, bands=6, temperature_kelvin=300.0, zeta=None, provenance=None, model=None, charge=0, params=None, efield=None, scf_max_cycles=None, scf_energy_tol=None, scf_density_tol=None, scf_residual_tol=None, mixer=None, etemp=None, solvent=None, solvent_params=None, cpcmx=None, cpcmx_mode=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
pub(super) fn molecular_mcd_curie<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    guide_charge: i32,
    active_orbitals: usize,
    frozen_orbitals: usize,
    bands: usize,
    temperature_kelvin: f64,
    zeta: Option<BTreeMap<(usize, usize), f64>>,
    provenance: Option<String>,
    model: Option<String>,
    charge: i32,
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
) -> PyResult<Bound<'py, PyDict>> {
    let zeta = zeta_model_from_python("molecular_mcd_curie", zeta, provenance, model)?;
    let (calculator, molecule, scf) = property_setup(
        &numbers,
        &positions,
        charge,
        0,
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
        Some("molecular_mcd_curie"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    let options = MolecularCurieOptions {
        guide_charge,
        active_orbitals,
        frozen_orbitals,
        bands,
        temperature_kelvin,
    };
    let result = molecular_faraday_curie(&calculator, &molecule, &scf, &zeta, &options)
        .map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("model", MOLECULAR_CURIE_MODEL)?;
    out.set_item("guide_charge", result.guide_charge)?;
    out.set_item("frozen_orbitals", result.frozen_orbitals)?;
    out.set_item("active_orbitals", result.active_orbitals)?;
    out.set_item("active_electrons", result.active_electrons)?;
    out.set_item("determinants", result.determinants)?;
    out.set_item("temperature_kelvin", result.temperature_kelvin)?;
    out.set_item("kbt_hartree", result.kbt_hartree)?;
    out.set_item("ground_degeneracy", result.ground_degeneracy)?;
    out.set_item("ground_gap_hartree", result.ground_gap_hartree)?;
    out.set_item("ground_population", result.ground_population)?;
    out.set_item("magnetic_origin_bohr", result.magnetic_origin_bohr)?;
    out.set_item("time_reversal_residual", result.time_reversal_residual)?;
    out.set_item("max_scf_residual", result.max_scf_residual)?;
    out.set_item("max_ci_residual_hartree", result.max_ci_residual_hartree)?;
    out.set_item("zeta_provenance", result.zeta_provenance)?;
    out.set_item("zeta_limitation", result.zeta_limitation)?;
    out.set_item("converged", true)?;
    let states = PyList::empty(py);
    for band in result.states {
        let line = PyDict::new(py);
        line.set_item("omega", band.omega)?;
        line.set_item("degeneracy", band.degeneracy)?;
        line.set_item("axis_faraday_c", band.axis_faraday_c)?;
        line.set_item("faraday_c", band.faraday_c)?;
        line.set_item("population_slope", band.population_slope)?;
        line.set_item("equilibrium_ground_slope", band.equilibrium_ground_slope)?;
        states.append(line)?;
    }
    out.set_item("states", states)?;
    Ok(out)
}
