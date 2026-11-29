// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Molecular fixed-number polarizability from the generalized density solver.

use super::{DiagnosticResult, ScreenedSolver, invalid};
use crate::dfpt::generalized::Frequency;
use crate::dfpt::generalized::screened::solve_source;
use crate::dfpt::generalized::spectral::{ParticleConstraint, SpectralPropagator};
use crate::hessian::cpscf::{OccVirtResponsePropagator, PreparedCpscfKernel};
use crate::hessian::metallic::MolecularSmearedState;
use crate::matrix::Matrix;
use crate::response::polarizability::field_coupling_operators;
use crate::response::solver_config::ResponseSolverConfig;
use crate::{GeneratedScfOptions, GxtbCalculator, Molecule, Result};
use faer::{Mat, c64};

pub(super) fn static_polarizability(
    calc: &GxtbCalculator,
    molecule: &Molecule,
    mut options: GeneratedScfOptions,
    solver: ScreenedSolver,
) -> Result<DiagnosticResult> {
    if molecule.cell().is_some()
        || options.reference_class_for(molecule) != crate::integrals::ReferenceClass::Restricted
    {
        return Err(invalid(
            "spectral polarizability requires a restricted molecular reference",
        ));
    }
    options.include_derivative_buffers = false;
    let mut generated = calc.generate_scf_state(molecule, options.clone())?;
    let state = &generated.electronic_state;
    let fock = state
        .fock
        .as_ref()
        .ok_or_else(|| invalid("missing Fock matrix"))?;
    let overlap = state
        .overlap
        .as_ref()
        .ok_or_else(|| invalid("missing overlap matrix"))?;
    let density = state
        .density
        .as_ref()
        .ok_or_else(|| invalid("missing density"))?;
    let electrons = state
        .electron_count
        .ok_or_else(|| invalid("missing electron count"))?;
    // A canonical empty space has a constant zero density at every
    // temperature, with a chemical potential at minus infinity.
    let thermal_kt = state.electronic_kt.filter(|kt| *kt > 0.0 && electrons != 0);
    let (propagator, coefficients) = if let Some(kt) = thermal_kt {
        let reference =
            MolecularSmearedState::from_converged_restricted(fock, overlap, electrons, kt)?;
        let smearing = reference.smearing();
        (
            SpectralPropagator::thermal(
                reference.energies().to_vec(),
                kt,
                smearing.fermi_level(),
                2.0,
            )?,
            reference.coefficients().clone(),
        )
    } else {
        let reference =
            OccVirtResponsePropagator::from_converged_restricted(fock, overlap, electrons)?;
        (
            SpectralPropagator::integer(
                reference.orbital_energies,
                reference.occupations.iter().copied().collect(),
                2.0,
            )?,
            reference.orbital_coefficients,
        )
    };
    let operators = field_coupling_operators(&mut generated.scc_potential, density)?;
    let prepared = PreparedCpscfKernel::new(state, &mut generated.scc_potential, &options)?;
    let n = coefficients.ncols();
    let operators_mo = operators
        .iter()
        .map(|operator| coefficients.transpose_mul(operator)?.mul(&coefficients))
        .collect::<Result<Vec<_>>>()?;
    let kernel_part = |part: fn(c64) -> f64, mo: &Mat<c64>| -> Result<Matrix> {
        let mut matrix = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                matrix[(i, j)] = part(mo[(i, j)]);
            }
        }
        let ao = coefficients.mul(&matrix)?.mul_transpose(&coefficients)?;
        coefficients
            .transpose_mul(&prepared.apply(&ao)?)?
            .mul(&coefficients)
    };
    let mut kernel = |mo: &Mat<c64>| {
        let re = kernel_part(|z| z.re, mo)?;
        let im = kernel_part(|z| z.im, mo)?;
        Ok(Mat::from_fn(n, n, |i, j| c64::new(re[(i, j)], im[(i, j)])))
    };
    let config = ResponseSolverConfig {
        max_iterations: solver.max_iterations,
        tolerance: solver.tolerance,
        ..ResponseSolverConfig::default()
    };
    let mut bare = [[0.0; 3]; 3];
    let mut screened = [[0.0; 3]; 3];
    let mut particles = [0.0; 3];
    let mut residuals = [0.0; 3];
    let mut calls = [0; 3];
    let mut warnings = Vec::new();
    let frequency = Frequency::Static;
    let constraint = ParticleConstraint::FixedNumber;
    for (axis, operator) in operators_mo.iter().enumerate() {
        let source = Mat::from_fn(n, n, |i, j| c64::new(operator[(i, j)], 0.0));
        let independent = propagator.apply(&source, frequency, constraint)?;
        let coupled = solve_source(
            &propagator,
            &source,
            frequency,
            constraint,
            &mut kernel,
            &config,
            solver.restart,
        )?;
        for (observable, probe) in operators_mo.iter().enumerate() {
            bare[observable][axis] = negative_trace(&independent, probe);
            screened[observable][axis] = negative_trace(&coupled.density, probe);
        }
        particles[axis] = (0..n).map(|i| coupled.density[(i, i)].re).sum();
        residuals[axis] = coupled.residual;
        calls[axis] = coupled.operator_applications;
        warnings.extend(coupled.warnings);
    }
    Ok(DiagnosticResult::SpectralPolarizability {
        bare_tensor_bohr_cubed: bare,
        screened_tensor_bohr_cubed: screened,
        delta_particles_per_atomic_field: particles,
        relative_residuals: residuals,
        operator_applications: calls,
        converged: residuals.iter().all(|r| *r <= config.tolerance),
        warnings,
    })
}

fn negative_trace(response: &Mat<c64>, probe: &Matrix) -> f64 {
    (0..response.nrows())
        .map(|i| {
            (0..response.ncols())
                .map(|j| -response[(i, j)].re * probe[(j, i)])
                .sum::<f64>()
        })
        .sum()
}
