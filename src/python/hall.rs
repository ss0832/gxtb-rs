// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Public crystal Hall conductance with a caller-specified plane and repeat.

use super::{capture_solver_warnings, merge_warnings, periodic_setup, set_solve_report, to_py_err};
use crate::dfpt::ground_state::ReferenceChannel;
use crate::dfpt::hall_crystal::{CrystalHallOptions, crystal_hall_conductivity};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList},
};

#[pyfunction]
#[pyo3(signature=(numbers,positions,cell,*,replication,plane,offset,mesh,repeat_distance_bohr,spin=None,charge=0,uhf=0,params=None,scf_max_cycles=None,scf_energy_tol=None,scf_density_tol=None,scf_residual_tol=None,mixer=None,etemp=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn hall_conductivity<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    cell: PyReadonlyArray2<'py, f64>,
    replication: [usize; 3],
    plane: [usize; 2],
    offset: f64,
    mesh: [usize; 2],
    repeat_distance_bohr: f64,
    spin: Option<&str>,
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
    let spin = match spin {
        None => None,
        Some("alpha") => Some(ReferenceChannel::Alpha),
        Some("beta") => Some(ReferenceChannel::Beta),
        Some(_) => {
            return Err(PyValueError::new_err(
                "Hall spin selection must be alpha, beta, or None for the charge response",
            ));
        }
    };
    let geometry = CrystalHallOptions {
        replication,
        plane,
        offset,
        mesh,
        repeat_distance_bohr,
        spin,
    };
    geometry.validate().map_err(to_py_err)?;
    let (calc, crystal, scf) = periodic_setup(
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
    let (result, sink) =
        capture_solver_warnings(|| crystal_hall_conductivity(&calc, &crystal, &scf, &geometry));
    let result = result.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("replication", replication)?;
    out.set_item("plane", plane)?;
    out.set_item("offset", offset.rem_euclid(1.))?;
    out.set_item("check_offset", (offset.rem_euclid(1.) + 0.5).rem_euclid(1.))?;
    out.set_item("mesh", mesh)?;
    out.set_item("repeat_distance_bohr", repeat_distance_bohr)?;
    out.set_item(
        "sheet_conductance_siemens",
        result.sheet_conductance_siemens,
    )?;
    out.set_item(
        "stack_conductivity_siemens_per_metre",
        result.stack_conductivity_siemens_per_metre,
    )?;
    let rows = PyList::empty(py);
    for channel in result.channels {
        let row = PyDict::new(py);
        row.set_item("channel", channel.channel.label())?;
        row.set_item("spin_weight", channel.channel.f_max())?;
        row.set_item("occupied_bands", channel.occupied_bands)?;
        let h = channel.result.as_ref();
        row.set_item("chern", h.map_or(0, |h| h.chern.integer))?;
        row.set_item("chern_raw", h.map_or(0., |h| h.chern.value))?;
        row.set_item("check_chern", h.map_or(Some(0), |h| h.transverse_check))?;
        row.set_item("link_deficit", h.map(|h| h.chern.worst_link_deficit))?;
        row.set_item(
            "max_phase_over_pi",
            h.map(|h| h.chern.worst_plaquette_phase_over_pi),
        )?;
        rows.append(row)?;
    }
    out.set_item("channels", rows)?;
    set_solve_report(
        py,
        Some(&out),
        Some(result.converged),
        result.scf_residual,
        &merge_warnings(&result.warnings, sink),
    )?;
    Ok(out)
}
