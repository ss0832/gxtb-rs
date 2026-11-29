// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Frozen-phonon force constants: central finite differences of the ANALYTIC
//! supercell gradient — the independent reference the ≤1 cm⁻¹ acceptance gate
//! compares the analytic-Hessian route against, and the cheap alternative
//! when only a few q are wanted.
//!
//! Independence matters here: this path never touches the analytic Hessian's
//! frozen blocks or CPHF solves — only the production gradient, displaced.
//! `6·nat_prim` supercell SCF+gradient evaluations total.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::phonon::dynmat::ForceConstants;
use crate::phonon::supercell::{Supercell, build_supercell};

/// Default displacement (bohr) — the cell-preserving numerical-Hessian scale.
pub const DEFAULT_STEP: f64 = 5.0e-3;

/// `Φ(0κα; Δκ'β)` by displacing every base-cell atom of the supercell.
pub fn frozen_phonon_force_constants(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    replication: [usize; 3],
    scf_options: &GeneratedScfOptions,
    step: f64,
) -> Result<(ForceConstants, Supercell)> {
    if !(step > 0.0) || !step.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "frozen-phonon step must be positive and finite, got {step}"
        )));
    }
    let supercell = build_supercell(primitive, replication)?;
    // Same tight-SCF rule as the analytic route: an FD of gradients whose
    // SCF wanders at the default tolerances carries that wander divided by
    // the step straight into Φ.
    let mut scf_options = crate::phonon::dynmat::tightened_scf(scf_options);
    scf_options.include_derivative_buffers = true;
    let nat = supercell.primitive_atoms;
    let dof = 3 * nat;
    let cells = supercell.cell_count();

    let mut blocks = vec![Matrix::zeros(dof, dof); cells];
    let mut warnings = Vec::new();
    for kappa in 0..nat {
        for alpha in 0..3 {
            let mut displaced_gradient = |sign: f64| -> Result<Vec<[f64; 3]>> {
                let mut atoms = supercell.molecule.atoms().to_vec();
                // Base cell is linear index 0 by the supercell convention.
                atoms[kappa].position[alpha] += sign * step;
                let shifted = Molecule::with_charge_and_multiplicity(
                    atoms,
                    supercell.molecule.total_charge(),
                    supercell.molecule.spin_multiplicity(),
                )?
                .with_cell(
                    supercell
                        .molecule
                        .cell()
                        .expect("supercell has a cell")
                        .clone(),
                );
                let (point, state) =
                    calculator.calculate_with_generated_state(&shifted, scf_options.clone())?;
                if let Some(failure) = crate::calculator::unconverged_probe(
                    &state,
                    &format!(
                        "frozen-phonon atom {kappa}, axis {alpha}, displacement {:+e} bohr",
                        sign * step
                    ),
                ) {
                    warnings.push(format!("WARNING [frozen-phonon] {failure}"));
                }
                Ok(point.gradient)
            };
            let plus = displaced_gradient(1.0)?;
            let minus = displaced_gradient(-1.0)?;
            let row = 3 * kappa + alpha;
            for delta in 0..cells {
                for kp in 0..nat {
                    let atom = delta * nat + kp;
                    for beta in 0..3 {
                        blocks[delta][(row, 3 * kp + beta)] =
                            (plus[atom][beta] - minus[atom][beta]) / (2.0 * step);
                    }
                }
            }
        }
    }

    // The FD force constants break the pair symmetry Φ(Δ)_{rc} = Φ(−Δ)_{cr}
    // at the finite-difference noise floor (~1e-7 Eh/bohr² measured on NaCl),
    // which would trip the honest D(q) Hermiticity assert. Symmetrize — this
    // route is the REFERENCE, its noise is not a signal — and record how much
    // was removed, so a structural asymmetry (orders larger) stays visible.
    let mut asymmetry = 0.0f64;
    for delta in 0..cells {
        let d = supercell.cells[delta];
        let inverse = supercell.linear([-(d[0] as i64), -(d[1] as i64), -(d[2] as i64)]);
        if inverse < delta {
            continue;
        }
        for row in 0..dof {
            for column in 0..dof {
                let a = blocks[delta][(row, column)];
                let b = blocks[inverse][(column, row)];
                asymmetry = asymmetry.max((a - b).abs());
                let average = 0.5 * (a + b);
                blocks[delta][(row, column)] = average;
                blocks[inverse][(column, row)] = average;
            }
        }
    }

    Ok((
        ForceConstants {
            replication,
            primitive_atoms: nat,
            blocks,
            // Only the base-cell row is computed, so the translation-violation warning measure does not
            // exist on this route.
            translation_invariance: None,
            symmetrization_residual: Some(asymmetry),
            converged: warnings.is_empty(),
            warnings,
        },
        supercell,
    ))
}
