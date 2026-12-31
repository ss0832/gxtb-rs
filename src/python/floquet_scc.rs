// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
// See docs/floquet-validation.md for the equations, primary sources and independently measured errors.
//! Self-consistent molecular periodic-density Floquet binding.

use super::{capture_solver_warnings, property_setup, set_solve_report, to_py_err};
use crate::floquet::{
    FloquetOptions,
    scc::{
        DensityKernel, SccOptions, periodic_scc, periodic_scc_with_gradient,
        periodic_scc_with_hessian,
    },
};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyfunction]
#[pyo3(signature = (
    numbers, positions, omega, field, polarization=[0., 0., 1.], *,
    cutoff=3, harmonic_order=3, phase=0., ramp_steps=4, samples=33,
    max_iterations=80, tolerance=1e-9, mixing=0.35, rt_steps=0, kernel="full_complex", nuclear_gradient=false, nuclear_hessian=false,
    charge=0, uhf=0, params=None, scf_max_cycles=None, scf_energy_tol=None,
    scf_density_tol=None, scf_residual_tol=None, mixer=None, etemp=None,
    solvent=None, solvent_params=None, cpcmx=None, cpcmx_mode=None, keep_degenerate_state = false, saddle_check = None, descend_saddle = false))]
#[allow(clippy::too_many_arguments)]
pub(in crate::python) fn floquet_scc<'py>(
    py: Python<'py>,
    numbers: PyReadonlyArray1<'py, i64>,
    positions: PyReadonlyArray2<'py, f64>,
    omega: f64,
    field: f64,
    polarization: [f64; 3],
    cutoff: usize,
    harmonic_order: usize,
    phase: f64,
    ramp_steps: usize,
    samples: usize,
    max_iterations: usize,
    tolerance: f64,
    mixing: f64,
    rt_steps: usize,
    kernel: &str,
    nuclear_gradient: bool,
    nuclear_hessian: bool,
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
    let (calc, mol, mut scf) = property_setup(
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
        Some(etemp.unwrap_or(0.)),
        solvent,
        solvent_params,
        cpcmx,
        cpcmx_mode,
        Some("floquet_scc"),
        keep_degenerate_state,
        saddle_check.clone(),
        descend_saddle,
    )?;
    scf.include_derivative_buffers = nuclear_gradient || nuclear_hessian;
    let drive = FloquetOptions {
        omega,
        field,
        polarization,
        cutoff,
        harmonic_order,
        phase,
        ramp_steps,
    };
    let opts = SccOptions {
        kernel: DensityKernel::from_name(kernel).map_err(to_py_err)?,
        drive,
        samples,
        max_iterations,
        tolerance,
        mixing,
        rt_steps,
    };
    let (result, mut warnings) = capture_solver_warnings(|| {
        let state = calc.generate_scf_state(&mol, scf.clone())?;
        if nuclear_hessian {
            periodic_scc_with_hessian(&calc, &mol, &scf, &state, &opts)
        } else if nuclear_gradient {
            periodic_scc_with_gradient(&calc, &mol, &scf, &state, &opts)
        } else {
            periodic_scc(&calc, &mol, &scf, &state, &opts)
        }
    });
    let r = result.map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("model", "self-consistent fixed-basis molecular Floquet")?;
    out.set_item("kernel", r.kernel.name())?;
    out.set_item("total_quasienergy", r.total_quasienergy)?;
    out.set_item("reference_total_energy", r.reference_total_energy)?;
    out.set_item("nuclear_gradient", r.nuclear_gradient)?;
    out.set_item(
        "nuclear_hessian",
        r.nuclear_hessian.as_ref().map(|v| {
            v.matrix
                .data()
                .chunks(v.matrix.ncols())
                .map(|r| r.to_vec())
                .collect::<Vec<_>>()
        }),
    )?;
    out.set_item(
        "nuclear_response_residual",
        r.nuclear_hessian.as_ref().map(|v| v.response_residual),
    )?;
    out.set_item(
        "nuclear_response_nullity",
        r.nuclear_hessian.as_ref().map(|v| v.nullity),
    )?;
    out.set_item("quasienergies", r.quasienergies)?;
    out.set_item("harmonics_real", r.harmonics_real)?;
    out.set_item("harmonics_imag", r.harmonics_imag)?;
    out.set_item("virtual_population", r.virtual_population)?;
    out.set_item("max_charge_error", r.max_charge_error)?;
    out.set_item("max_fock_change", r.max_fock_change)?;
    out.set_item("equation_residual", r.equation_residual)?;
    out.set_item("iterations", r.iterations)?;
    out.set_item("min_continuation_overlap", r.min_continuation_overlap)?;
    out.set_item("rt_periodicity_error", r.rt_periodicity_error)?;
    out.set_item("rt_harmonic_error", r.rt_harmonic_error)?;
    out.set_item("rt_harmonics_real", r.rt_harmonics_real)?;
    out.set_item("rt_harmonics_imag", r.rt_harmonics_imag)?;
    if !r.converged {
        warnings.push(format!(
            "Floquet SCC time-domain residual {:.3e} Eh or charge error {:.3e} requires refinement",
            r.equation_residual, r.max_charge_error
        ));
    }
    set_solve_report(
        py,
        Some(&out),
        Some(r.converged),
        Some(r.equation_residual),
        &warnings,
    )?;
    Ok(out)
}
