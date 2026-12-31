// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The coupled basis-charge response of the ITERATED q-vSZP basis — an
//! EXPERIMENTAL option outside g-xTB.
//!
//! g-xTB takes the q-vSZP basis charges from the geometry-only EEQ-BC model
//! and has no basis-charge iteration, hence no coupled basis-charge/density
//! response. The analysis option `iterate_qvszp_basis_charges` iterates the
//! basis charges `q` to the SCF Mulliken charges, a different model point:
//!
//! ```text
//! q = M(R, P, q),   P = P_SCF(R, q)
//! ```
//!
//! Its energy `E(R, P, q)` is stationary in `P` at fixed `q` but NOT in `q`,
//! so the gradient needs the total derivative of the fixed point:
//!
//! ```text
//! dE/dR = E_R|_{P,q} + E_q dq*/dR
//! dq*   = M_R + M_q dq* + M_P dP,    dP = P^(R) + P^(q) dq*
//! ```
//!
//! The production assembly already contracts `E_q` with whatever basis-charge
//! derivative the state was built with (`initial_charge_derivatives`: the
//! EEQ-BC response by default, zero for fixed charges), and the `F_R` columns
//! and the overlap derivatives follow the same override. Before this module
//! the iterated basis took the COLD EEQ-BC derivative there, which is the
//! derivative of a different basis: the gradient was off by 1.9e-4 Eh/bohr on
//! water (`tests/basis_response_audit.rs`).
//!
//! # The outer response iteration (design (a),)
//!
//! For a candidate derivative `D` (one `nat`-vector per coordinate) the
//! existing machinery — the state's derivative buffers and `F_R` columns built
//! with `D`, the CPHF solve with its metric term — gives the Mulliken response
//!
//! ```text
//! G(D)_A = −Σ_{μ∈A} Σ_ν (dP[D]_μν S_μν + P_μν S^(R)[D]_μν)
//! ```
//!
//! and `dq*` is the fixed point `G(D*) = D*`. By the chain rule `G` is AFFINE
//! in `D`, column by column, with one `nat × nat` Jacobian
//! `J = M_q + M_P P^(q)` shared by every coordinate: `G(D) = b + J D`. So the
//! outer iteration `D ← D + (I − J)⁻¹ (G(D) − D)` is Newton on an affine map:
//! `b = G(0)` and `J` from one probe (coordinate slot `B` carries `e_B`), then
//! every step evaluates `G` again and stops when the fixed-point residual
//! `max |G(D) − D|` is below [`FIXED_POINT_TOLERANCE`]. The stopping state is
//! the one built with the accepted `D`, so the assembly on it is the coupled
//! gradient. Nothing new is differentiated: the same `F_R`, the same CPHF, the
//! same buffers, fed a different basis-charge derivative.
//!
//! Every rebuild restarts the SCF from the converged fixed-point density with
//! the same basis charges; the derivative buffers do not enter the SCF, so the
//! rebuilds share one density and one energy — the energy reported with the
//! coupled gradient is the iterated-basis energy of the plain path.
//!
//! Scope: molecules, integer occupations. A cell is refused by name (the
//! periodic AES `F_R` seed rebuilds the cold EEQ-BC basis); a smeared
//! reference is refused by the `dP/dR` engine.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState, generate_qvszp_scf_state};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::ResponseSolverConfig;

/// The accepted fixed-point residual `max_c max_A |G(D)_cA − D_cA|` (charge per
/// bohr). Pre-registered before the first run: the solves stop at a relative
/// residual of 1e-10, so an exact Newton step on the affine map leaves a
/// residual of that order times the charge-derivative scale (~1).
pub(crate) const FIXED_POINT_TOLERANCE: f64 = 1.0e-8;

/// Newton steps before the iteration gives up. On an affine map the first step
/// is exact up to the solve tolerance; the others absorb what the probe's
/// Jacobian left.
pub(crate) const MAX_OUTER_STEPS: usize = 4;

/// The converged iterated-basis state WITH its derivative buffers built on
/// the coupled basis-charge derivative `dq*/dR`.
///
/// Called by [`GxtbCalculator::generate_scf_state`] for
/// `iterate_qvszp_basis_charges` with derivative buffers requested; see the
/// module documentation for the equations.
///
/// # Errors
/// A cell (`NotImplemented`), a supplied `initial_charge_derivatives`
/// (`InvalidInput`), an SCF or response failure, an unconverged response
/// solve, a singular `I − J`, or a fixed-point residual still above
/// [`FIXED_POINT_TOLERANCE`] after [`MAX_OUTER_STEPS`] steps.
pub(crate) fn iterated_basis_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<GeneratedScfState> {
    let (mut state, _derivative, _residuals) =
        coupled_basis_charge_response(calculator, molecule, options)?;
    state.scc_options.iterate_qvszp_basis_charges = true;
    Ok(state)
}

/// The engine behind [`iterated_basis_state`]. Returns the state built on
/// the accepted derivative, the derivative itself (`[coordinate][atom]`) and
/// the measured fixed-point residual of every Newton step (the gates read the
/// last two).
pub(crate) fn coupled_basis_charge_response(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<(GeneratedScfState, Vec<Vec<f64>>, Vec<f64>)> {
    let _scope = crate::profiler::profile_scope("basis_charge_response.iterated_state");
    if molecule.cell().is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "derivatives of the ITERATED q-vSZP basis (iterate_qvszp_basis_charges, an \
                      experimental option outside g-xTB) on a cell: the coupled basis-charge \
                      response needs the periodic AES F_R seed to take the supplied basis \
                      charges, and it rebuilds the cold EEQ-BC basis. Energies without \
                      derivative buffers (DIAG_NO_GRADIENT) are available"
                .into(),
            stage: "the periodic basis-charge response (v0.4.2, after the molecular outer response iteration)"
                .into(),
        });
    }
    if options.initial_charge_derivatives.is_some() {
        return Err(GxtbError::InvalidInput(
            "iterate_qvszp_basis_charges derives its own basis-charge derivative (the coupled \
             fixed-point response); a supplied initial_charge_derivatives would be silently \
             replaced, so it is refused"
                .into(),
        ));
    }
    let parameters = calculator.parameters();
    let nat = molecule.len();
    let ndof = 3 * nat;

    // 1. The iterated fixed point, energy only.
    let mut energy_options = options.clone();
    energy_options.include_derivative_buffers = false;
    let fixed_point = generate_qvszp_scf_state(parameters, molecule, &energy_options)?;
    if !fixed_point.scc_options.iterate_qvszp_basis_charges
        || !fixed_point.scc_converged
        || !fixed_point.scf.converged
    {
        return Err(GxtbError::InvalidInput(
            "iterated q-vSZP basis derivatives require a converged electronic and basis-charge fixed point".into(),
        ));
    }

    // 2. The rebuild: the converged basis charges held FIXED and the SCF
    // restarted from the converged density, so every rebuild shares the fixed
    // point's density; only the basis-charge derivative differs between them.
    let mut rebuild = options.clone();
    rebuild.iterate_qvszp_basis_charges = false;
    rebuild.include_derivative_buffers = true;
    rebuild.initial_charges = Some(fixed_point.basis_q_input.clone());
    rebuild.initial_density = Some(fixed_point.scf.density.clone());
    rebuild.initial_spin_density = fixed_point
        .unrestricted_scf
        .as_ref()
        .map(|u| (u.alpha_density.clone(), u.beta_density.clone()));

    let all: Vec<usize> = (0..ndof).collect();
    let zero = vec![vec![0.0; nat]; ndof];
    let (_, base) = evaluate(calculator, molecule, &rebuild, &zero, &all)?;

    // 3. The Jacobian from one probe: slot B carries e_B.
    let probe_slots: Vec<usize> = (0..nat).collect();
    let mut probe = vec![vec![0.0; nat]; ndof];
    for (slot, column) in probe.iter_mut().enumerate().take(nat) {
        column[slot] = 1.0;
    }
    let (_, probed) = evaluate(calculator, molecule, &rebuild, &probe, &probe_slots)?;
    // `I − J` with `J[A][B] = G(e_B)_A − b_A` (slot B).
    let mut system = vec![vec![0.0; nat]; nat];
    for (b, response) in probed.iter().enumerate() {
        for a in 0..nat {
            let jacobian = response[a] - base[b][a];
            system[a][b] = if a == b { 1.0 - jacobian } else { -jacobian };
        }
    }
    let (lu, pivots) = crate::formula::eeqbc::lu_factor(system).ok_or_else(|| {
        GxtbError::InvalidInput(
            "iterated q-vSZP basis: the fixed-point Jacobian I - J is singular (the outer \
             basis-charge loop has no locally unique fixed point)"
                .into(),
        )
    })?;

    // 4. Newton on the affine map, measured.
    let mut derivative: Vec<Vec<f64>> = base
        .iter()
        .map(|column| crate::formula::eeqbc::lu_solve(&lu, &pivots, column))
        .collect();
    let mut residuals = Vec::with_capacity(MAX_OUTER_STEPS);
    for _ in 0..MAX_OUTER_STEPS {
        let (mut state, response) = evaluate(calculator, molecule, &rebuild, &derivative, &all)?;
        let residual: Vec<Vec<f64>> = response
            .iter()
            .zip(&derivative)
            .map(|(g, d)| g.iter().zip(d).map(|(g, d)| g - d).collect())
            .collect();
        let largest = residual
            .iter()
            .flatten()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        if !largest.is_finite() {
            return Err(GxtbError::InvalidInput(
                "iterated q-vSZP basis: the coupled basis-charge response is not finite".into(),
            ));
        }
        residuals.push(largest);
        if largest <= FIXED_POINT_TOLERANCE {
            // Report the OUTER loop the energy came from, not the rebuild.
            state.scc_cycles = fixed_point.scc_cycles;
            state.scc_converged = fixed_point.scc_converged;
            state.charge_trace = fixed_point.charge_trace;
            if options.scf.verbose {
                eprintln!(
                    "qvszp coupled basis-charge response: fixed-point residuals {}",
                    format_residuals(&residuals)
                );
            }
            return Ok((state, derivative, residuals));
        }
        for (column, r) in derivative.iter_mut().zip(&residual) {
            let step = crate::formula::eeqbc::lu_solve(&lu, &pivots, r);
            for (value, delta) in column.iter_mut().zip(step) {
                *value += delta;
            }
        }
    }
    Err(GxtbError::InvalidInput(format!(
        "iterated q-vSZP basis: the coupled basis-charge response did not reach the fixed-point \
         tolerance {FIXED_POINT_TOLERANCE:.1e} in {MAX_OUTER_STEPS} Newton steps (residuals {})",
        format_residuals(&residuals)
    )))
}

/// Resolve the outer basis-charge fixed point for a static electric
/// perturbation. The finite-field model reports the derivative of its
/// dipole, including the change of both its density and its AO basis. Returns
/// the atomic charge response to each field axis at the outer fixed point.
pub(crate) fn add_static_field_feedback(
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
    solver: &ResponseSolverConfig,
    alpha: &mut super::polarizability::Polarizability,
    field: &mut super::polarizability::FieldResponse,
) -> Result<Vec<Vec<f64>>> {
    let molecule = &generated.scc_potential.molecule;
    let calculator = GxtbCalculator::new(generated.scc_potential.parameters.clone());
    let nat = molecule.len();
    let coords: Vec<_> = (0..nat).collect();
    let mut rebuild = options.clone();
    rebuild.iterate_qvszp_basis_charges = false;
    rebuild.include_derivative_buffers = true;
    rebuild.initial_charges = Some(generated.basis_q_input.clone());
    rebuild.initial_density = Some(generated.scf.density.clone());
    rebuild.initial_spin_density = generated
        .unrestricted_scf
        .as_ref()
        .map(|u| (u.alpha_density.clone(), u.beta_density.clone()));

    // These are two analytic geometry operators at the same fixed point.
    // Subtracting the common nuclear-coordinate leg isolates the response
    // to each unit basis charge. The geometry and field are unchanged.
    let evaluate = |probe: bool| {
        let mut build = rebuild.clone();
        let mut layout = vec![vec![[0.0; 3]; nat]; nat];
        if probe {
            for (site, row) in layout.iter_mut().enumerate() {
                row[site / 3][site % 3] = 1.0;
            }
        }
        build.initial_charge_derivatives = Some(layout);
        let mut state = generate_qvszp_scf_state(calculator.parameters(), molecule, &build)?;
        let (columns, report) = super::geometry_density::density_geometry_columns_for(
            &calculator,
            molecule,
            &build,
            &mut state,
            &coords,
            solver,
        )?;
        let densities: Vec<_> = columns.iter().map(|column| &column.density).collect();
        let dipole = super::apt::analytic_apt_columns(
            &calculator,
            molecule,
            &build,
            &state,
            &coords,
            &densities,
        )?;
        let charges = mulliken_charge_response(&state, &coords, &densities)?;
        Ok::<_, GxtbError>((columns, dipole, charges, report))
    };
    let (plain_columns, plain_dipoles, plain_charges, plain_report) = evaluate(false)?;
    let (probe_columns, probe_dipoles, probe_charges, probe_report) = evaluate(true)?;
    for report in [plain_report, probe_report] {
        alpha.converged &= report.converged;
        alpha.max_cg_residual = alpha.max_cg_residual.max(report.max_residual);
        alpha.iterations += report.iterations;
        alpha.warnings.extend(report.warnings);
    }

    let system: Vec<Vec<f64>> = (0..nat)
        .map(|a| {
            (0..nat)
                .map(|b| f64::from(a == b) - (probe_charges[b][a] - plain_charges[b][a]))
                .collect()
        })
        .collect();
    let singular = || {
        GxtbError::InvalidInput(
            "iterated-basis field response cannot solve the outer basis-charge Jacobian".into(),
        )
    };
    if system.iter().flatten().any(|element| !element.is_finite()) {
        return Err(singular());
    }
    let (lu, pivots) = crate::formula::eeqbc::lu_factor(system.clone()).ok_or_else(singular)?;
    let incomplete = || {
        GxtbError::InvalidInput(
            "iterated-basis field response is missing a spin density or amplitude block".into(),
        )
    };
    let mut charges = Vec::with_capacity(3);
    for axis in 0..3 {
        let rhs = mulliken_column(generated, &field.dp_dfield[axis], None)?;
        let feedback = crate::formula::eeqbc::lu_solve(&lu, &pivots, &rhs);
        let closure = system
            .iter()
            .zip(&rhs)
            .map(|(row, &expected)| {
                (row.iter().zip(&feedback).map(|(x, y)| x * y).sum::<f64>() - expected).abs()
            })
            .fold(0.0_f64, f64::max);
        if feedback.iter().any(|value| !value.is_finite()) || closure > FIXED_POINT_TOLERANCE {
            return Err(GxtbError::InvalidInput(format!(
                "iterated-basis field response has an unresolved basis-charge residual {closure:.3e}"
            )));
        }
        for (site, &dq) in feedback.iter().enumerate() {
            let plain = &plain_columns[site];
            let probe = &probe_columns[site];
            for component in 0..3 {
                alpha.tensor[component][axis] +=
                    dq * (probe_dipoles[site][component] - plain_dipoles[site][component]);
            }
            add_column_difference(
                &mut field.dp_dfield[axis],
                &plain.density,
                &probe.density,
                dq,
            )?;
            if let (Some(a), Some(b)) = (&plain.spin, &probe.spin) {
                for (target, a, b) in [
                    (&mut field.dp_alpha, &a.alpha, &b.alpha),
                    (&mut field.dp_beta, &a.beta, &b.beta),
                    (&mut field.u_alpha, &a.alpha_amplitude, &b.alpha_amplitude),
                    (&mut field.u_beta, &a.beta_amplitude, &b.beta_amplitude),
                ] {
                    let output = target
                        .as_mut()
                        .and_then(|block| block.get_mut(axis))
                        .ok_or_else(incomplete)?;
                    add_column_difference(output, a, b, dq)?;
                }
            } else {
                let output = field
                    .u_restricted
                    .as_mut()
                    .and_then(|block| block.get_mut(axis))
                    .ok_or_else(incomplete)?;
                add_column_difference(
                    output,
                    plain.amplitude.as_ref().ok_or_else(incomplete)?,
                    probe.amplitude.as_ref().ok_or_else(incomplete)?,
                    dq,
                )?;
            }
        }
        charges.push(feedback);
    }
    Ok(charges)
}

fn add_column_difference(
    target: &mut Matrix,
    base: &Matrix,
    probe: &Matrix,
    scale: f64,
) -> Result<()> {
    if [base, probe]
        .iter()
        .any(|block| block.nrows() != target.nrows() || block.ncols() != target.ncols())
    {
        return Err(GxtbError::InvalidInput(
            "iterated-basis field response has inconsistent response block dimensions".into(),
        ));
    }
    for ((value, &base), &probe) in target
        .data_mut()
        .iter_mut()
        .zip(base.data())
        .zip(probe.data())
    {
        *value += scale * (probe - base);
    }
    Ok(())
}

fn mulliken_column(
    generated: &GeneratedScfState,
    density_response: &Matrix,
    overlap_response: Option<&Matrix>,
) -> Result<Vec<f64>> {
    let missing = || {
        GxtbError::InvalidInput(
            "coupled basis-charge response requires the SCF density and overlap".into(),
        )
    };
    let electronic = &generated.electronic_state;
    let overlap = electronic.overlap.as_ref().ok_or_else(missing)?;
    let mut population = crate::scf::mulliken_ao_populations(density_response, overlap)?;
    if generated.scc_potential.ao_shell.len() != population.len() {
        return Err(GxtbError::InvalidInput(
            "coupled basis-charge response has inconsistent AO ownership".into(),
        ));
    }
    if let Some(overlap_response) = overlap_response {
        let density = electronic.density.as_ref().ok_or_else(missing)?;
        let metric = crate::scf::mulliken_ao_populations(density, overlap_response)?;
        for (value, correction) in population.iter_mut().zip(metric) {
            *value += correction;
        }
    }
    let mut charges = vec![0.0; generated.atomic_charges.len()];
    for (&shell, value) in generated.scc_potential.ao_shell.iter().zip(population) {
        charges[generated.shell_atoms[shell]] -= value;
    }
    Ok(charges)
}

fn format_residuals(residuals: &[f64]) -> String {
    residuals
        .iter()
        .map(|value| format!("{value:.3e}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// `G(D)` on the listed coordinates: the state rebuilt with `D` as the
/// basis-charge derivative, its relaxed `dP/dR`, and the Mulliken response.
fn evaluate(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    rebuild: &GeneratedScfOptions,
    derivative: &[Vec<f64>],
    coordinates: &[usize],
) -> Result<(GeneratedScfState, Vec<Vec<f64>>)> {
    let nat = molecule.len();
    let mut options = rebuild.clone();
    // `initial_charge_derivatives[A][atom][axis] = ∂q_A/∂R_{atom,axis}`.
    let mut layout = vec![vec![[0.0; 3]; nat]; nat];
    for (coordinate, column) in derivative.iter().enumerate() {
        for (a, value) in column.iter().enumerate() {
            layout[a][coordinate / 3][coordinate % 3] = *value;
        }
    }
    options.initial_charge_derivatives = Some(layout);
    let mut state = generate_qvszp_scf_state(calculator.parameters(), molecule, &options)?;
    let (density_derivatives, report) =
        crate::response::geometry_density::density_geometry_derivatives_for_with_report(
            calculator,
            molecule,
            &options,
            &mut state,
            coordinates,
            &ResponseSolverConfig::default(),
        )?;
    if !report.converged {
        return Err(GxtbError::InvalidInput(format!(
            "iterated q-vSZP basis: a dP/dR solve of the coupled basis-charge response did not \
             converge (largest relative residual {:.3e}); the gradient would rest on it",
            report.max_residual
        )));
    }
    let response = mulliken_charge_response(&state, coordinates, &density_derivatives)?;
    Ok((state, response))
}

/// The total Mulliken charge response `dq_A/dR_c = −Σ_{μ∈A} Σ_ν (dP_μν S_μν +
/// P_μν dS_μν)` of the listed coordinates, for the population the outer loop
/// iterates (`mulliken_ao_populations`: `Σ_ν P_μν S_μν` per AO, summed over the
/// atom's shells; the reference populations are constants).
fn mulliken_charge_response(
    state: &GeneratedScfState,
    coordinates: &[usize],
    density_derivatives: &[impl std::borrow::Borrow<Matrix>],
) -> Result<Vec<Vec<f64>>> {
    let overlap_derivatives = state
        .electronic_state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "coupled basis-charge response requires overlap derivatives".into(),
            )
        })?;
    if density_derivatives.len() != coordinates.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "coupled basis-charge response".into(),
            expected: format!("{} density derivatives", coordinates.len()),
            actual: format!("{} density derivatives", density_derivatives.len()),
        });
    }
    coordinates
        .iter()
        .zip(density_derivatives)
        .map(|(&coordinate, response)| {
            let overlap = overlap_derivatives.get(coordinate).ok_or_else(|| {
                GxtbError::InvalidInput(
                    "coupled basis-charge response is missing an overlap derivative".into(),
                )
            })?;
            mulliken_column(state, response.borrow(), Some(overlap))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn water(charge: i32, multiplicity: u8) -> Molecule {
        let atoms = vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.13, 1.43, 1.06],
            },
            Atom {
                atomic_number: 1,
                position: [-0.17, -1.4, 1.05],
            },
        ];
        Molecule::with_charge_and_multiplicity(atoms, charge, multiplicity).expect("water")
    }

    /// Tight SCF and outer-loop tolerances: the finite differences below
    /// divide converged charges and energies by 2h = 2e-3.
    fn iterated() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1e-12;
        options.scf.density_tolerance = 1e-10;
        options.scf.residual_tolerance = 1e-10;
        options.scc_charge_tolerance = 1e-10;
        options.scc_max_cycles = 300;
        options.iterate_qvszp_basis_charges = true;
        options
    }

    fn displaced(molecule: &Molecule, coordinate: usize, delta: f64) -> Molecule {
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += delta;
        Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )
        .expect("displaced")
    }

    /// The energy and the converged basis charges of the plain outer loop.
    fn fixed_point(calc: &GxtbCalculator, molecule: &Molecule) -> (f64, Vec<f64>) {
        let mut options = iterated();
        options.include_derivative_buffers = false;
        let (result, state) = calc
            .calculate_with_generated_state(molecule, options)
            .expect("iterated SCF");
        assert!(state.scf.converged && state.scc_converged);
        (result.energy.total(), state.basis_q_input)
    }

    /// Richardson-extrapolated central differences (h = 1e-3, 2e-3 bohr) of
    /// the energy and of every converged basis charge along one coordinate.
    fn richardson(
        calc: &GxtbCalculator,
        molecule: &Molecule,
        coordinate: usize,
    ) -> (f64, Vec<f64>) {
        let difference = |h: f64| {
            let (ep, qp) = fixed_point(calc, &displaced(molecule, coordinate, h));
            let (em, qm) = fixed_point(calc, &displaced(molecule, coordinate, -h));
            let dq: Vec<f64> = qp
                .iter()
                .zip(&qm)
                .map(|(p, m)| (p - m) / (2.0 * h))
                .collect();
            ((ep - em) / (2.0 * h), dq)
        };
        let (e1, q1) = difference(1e-3);
        let (e2, q2) = difference(2e-3);
        let dq = q1
            .iter()
            .zip(&q2)
            .map(|(f, c)| (4.0 * f - c) / 3.0)
            .collect();
        ((4.0 * e1 - e2) / 3.0, dq)
    }

    /// The gate of design (a), bars pre-registered before the first run: on
    /// closed-shell water and on the water cation (doublet), every component
    /// of the coupled `dq*/dR` against the Richardson difference of the
    /// converged basis charges (1e-6), every gradient component against the
    /// Richardson difference of the iterated energy (1e-6, the audit bar), the
    /// energy beside the gradient equal to the plain outer loop (1e-10), the
    /// fixed-point residual at the accepted step (1e-8), and non-vacuity: the
    /// coupled derivative differs from the cold EEQ-BC one by more than 1e-2.
    #[test]
    fn the_coupled_basis_charge_response_differentiates_the_iterated_basis() {
        let calc = calculator();
        for (label, molecule) in [("water", water(0, 1)), ("water cation", water(1, 2))] {
            let (_, derivative, residuals) =
                coupled_basis_charge_response(&calc, &molecule, &iterated())
                    .expect("coupled response");
            eprintln!(
                "{label}: fixed-point residuals {}",
                format_residuals(&residuals)
            );
            let last = *residuals.last().expect("a step");
            assert!(last <= FIXED_POINT_TOLERANCE, "{label}: residual {last:e}");

            let cold = crate::integrals::eeqbc2025_basis_charge_derivatives_analytic_with_shifts(
                calc.parameters(),
                &molecule,
                crate::nn::ShiftView::none(),
            )
            .expect("cold EEQ-BC derivative");
            let mut cold_gap = 0.0_f64;
            for (coordinate, column) in derivative.iter().enumerate() {
                for (a, value) in column.iter().enumerate() {
                    cold_gap =
                        cold_gap.max((value - cold[a][coordinate / 3][coordinate % 3]).abs());
                }
            }
            eprintln!("{label}: max |dq* - dq_EEQ| = {cold_gap:.3e}");
            assert!(
                cold_gap > 1e-2,
                "{label}: the coupled derivative must differ from the cold one"
            );

            let (result, _) = calc
                .calculate_with_generated_state(&molecule, iterated())
                .expect("gradient");
            let (plain_energy, _) = fixed_point(&calc, &molecule);
            let energy_gap = (result.energy.total() - plain_energy).abs();
            eprintln!("{label}: |E(with gradient) - E(plain loop)| = {energy_gap:.3e}");
            assert!(energy_gap <= 1e-10, "{label}: energy gap {energy_gap:e}");

            let mut worst_dq = 0.0_f64;
            let mut worst_gradient = 0.0_f64;
            for coordinate in 0..3 * molecule.len() {
                let (energy_fd, charges_fd) = richardson(&calc, &molecule, coordinate);
                for (a, fd) in charges_fd.iter().enumerate() {
                    worst_dq = worst_dq.max((derivative[coordinate][a] - fd).abs());
                }
                let analytic = result.gradient[coordinate / 3][coordinate % 3];
                let error = (analytic - energy_fd).abs();
                eprintln!(
                    "{label}: coordinate {coordinate}: gradient {analytic:+.12e} richardson \
                     {energy_fd:+.12e} error {error:.3e}"
                );
                worst_gradient = worst_gradient.max(error);
            }
            eprintln!(
                "{label}: max dq* error {worst_dq:.3e}, max gradient error {worst_gradient:.3e}"
            );
            assert!(worst_dq <= 1e-6, "{label}: dq*/dR error {worst_dq:e}");
            assert!(
                worst_gradient <= 1e-6,
                "{label}: gradient error {worst_gradient:e}"
            );
        }
    }

    /// What the coupled route does not cover is refused by name: a cell, a
    /// supplied basis-charge derivative, and `dP/dR` asked with the iterating
    /// options (whose F_R would take the cold derivative).
    #[test]
    fn the_uncovered_iterated_basis_routes_are_refused() {
        let calc = calculator();
        let cell =
            crate::periodic::Lattice::new([[12.0, 0.0, 0.0], [0.0, 12.5, 0.0], [0.0, 0.0, 13.0]])
                .expect("cell");
        let crystal = water(0, 1).with_cell(cell);
        match calc.generate_scf_state(&crystal, iterated()) {
            Err(GxtbError::NotImplemented { stage, .. }) => {
                assert!(
                    stage.contains("the periodic basis-charge response"),
                    "{stage}"
                )
            }
            Err(other) => panic!("a cell must be refused as NotImplemented, got {other}"),
            Ok(_) => panic!("a cell must be refused as NotImplemented"),
        }
        let mut supplied = iterated();
        supplied.initial_charge_derivatives = Some(vec![vec![[0.0; 3]; 3]; 3]);
        assert!(matches!(
            calc.generate_scf_state(&water(0, 1), supplied),
            Err(GxtbError::InvalidInput(_))
        ));
        let mut state = calc
            .generate_scf_state(&water(0, 1), iterated())
            .expect("state");
        let refused =
            crate::response::geometry_density::density_geometry_derivatives_for_with_report(
                &calc,
                &water(0, 1),
                &iterated(),
                &mut state,
                &[0],
                &ResponseSolverConfig::default(),
            );
        assert!(matches!(refused, Err(GxtbError::NotImplemented { .. })));
    }
}
