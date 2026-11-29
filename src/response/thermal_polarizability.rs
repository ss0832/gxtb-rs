// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Isothermal molecular field response at fixed particle number. The
//! finite-temperature variational principle is due to Mermin, Phys. Rev.
//! 137, A1441 (1965), DOI 10.1103/PhysRev.137.A1441. The smeared-band
//! perturbation method is described by de Gironcoli, Phys. Rev. B 51,
//! 6773 (1995), DOI 10.1103/PhysRevB.51.6773. Here the field couples to
//! the molecular charge and atomic dipole operators at fixed geometry.

use super::{Polarizability, field_coupling_operators, field_label, missing, trace_dot};
use crate::error::Result;
use crate::hessian::cpscf::cpscf_analytic_kernel_apply;
use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply;
use crate::hessian::metallic::{MolecularSmearedState, UnrestrictedSmearedState};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::response::ResponseSolverConfig;
use crate::response::solver::{ResponseReport, SolveSummary};

pub(super) fn polarizability(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    kt: f64,
) -> Result<Polarizability> {
    let state = &generated.electronic_state;
    let density = state.density.as_ref().ok_or_else(|| missing("density"))?;
    let overlap = state.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
    let field = field_coupling_operators(&mut generated.scc_potential, density)?;
    let ds = Matrix::zeros(overlap.nrows(), overlap.ncols());
    let mut report = ResponseReport::new();
    let mut tensor = [[0.; 3]; 3];
    let mut record = |axis: usize, density: &Matrix, summary: SolveSummary, warnings: &[String]| {
        for (i, operator) in field.iter().enumerate() {
            tensor[i][axis] = -trace_dot(density, operator);
        }
        report.absorb_summary(summary, warnings);
    };
    if let Some(alpha) = &state.alpha_density {
        let beta = state
            .beta_density
            .as_ref()
            .ok_or_else(|| missing("beta density"))?;
        let system = UnrestrictedSmearedState::from_converged(
            state
                .alpha_fock
                .as_ref()
                .ok_or_else(|| missing("alpha Fock"))?,
            state
                .beta_fock
                .as_ref()
                .ok_or_else(|| missing("beta Fock"))?,
            overlap,
            state
                .alpha_electron_count
                .ok_or_else(|| missing("alpha electron count"))?,
            state
                .beta_electron_count
                .ok_or_else(|| missing("beta electron count"))?,
            kt,
        )?;
        let mut kernel = |da: &Matrix, db: &Matrix| {
            ucphf_analytic_kernel_apply(
                state,
                &mut generated.scc_potential,
                options,
                alpha,
                beta,
                da,
                db,
            )
        };
        for (axis, op) in field.iter().enumerate() {
            let label = field_label(axis);
            let response = system.solve(op, op, &ds, &mut kernel, &label, config)?;
            let mut density = response.density_alpha;
            density.add_assign(&response.density_beta)?;
            record(
                axis,
                &density,
                SolveSummary {
                    perturbation: label,
                    converged: response.converged,
                    residual: response.residual,
                    iterations: response.iterations,
                },
                &response.warnings,
            );
        }
    } else {
        let system = MolecularSmearedState::from_converged_restricted(
            state.fock.as_ref().ok_or_else(|| missing("Fock"))?,
            overlap,
            state
                .electron_count
                .ok_or_else(|| missing("electron count"))?,
            kt,
        )?;
        let mut kernel = |dp: &Matrix| {
            cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, options, dp)
        };
        for (axis, op) in field.iter().enumerate() {
            let label = field_label(axis);
            let response = system.solve(op, &ds, &mut kernel, &label, config)?;
            record(
                axis,
                &response.density,
                SolveSummary {
                    perturbation: label,
                    converged: response.converged,
                    residual: response.residual,
                    iterations: response.iterations,
                },
                &response.warnings,
            );
        }
    }
    report.emit();
    Ok(Polarizability {
        tensor,
        max_cg_residual: report.max_residual,
        iterations: report.iterations,
        converged: report.converged,
        warnings: report.warnings,
    })
}
