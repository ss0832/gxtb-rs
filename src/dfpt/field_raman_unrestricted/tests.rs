// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates of the open-shell periodic Raman tensor (theory §30.7, §30.10).

use super::super::field_raman::restricted_periodic_raman_tensor;
use super::super::field_raman::test_support::*;
use super::*;
use crate::molecule::Atom;
use crate::periodic::Lattice;

fn nh2_atoms() -> Vec<Atom> {
    vec![
        Atom {
            atomic_number: 7,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 1,
            position: [1.50, 0.05, 1.20],
        },
        Atom {
            atomic_number: 1,
            position: [-1.46, 0.10, 1.25],
        },
    ]
}

/// GATE 5 (theory §30.10): the closed-shell limit. A `force_unrestricted`
/// singlet through the per-spin engine against the restricted engine — two
/// code paths that share the frozen objects' builders but not the legs, the
/// pair solves, the kernel geometry or the assembly — component by
/// component, plus the diagnostics.
#[test]
fn the_closed_shell_limit_reproduces_the_restricted_periodic_raman_tensor() {
    let calc = calculator();
    let primitive = distorted_nacl();
    let replication = [2, 2, 2];
    let config = tight_solver();
    let restricted_options = tight_options();
    let (mut restricted, supercell) = state(&primitive, replication, &restricted_options);
    let reference = restricted_periodic_raman_tensor(
        &calc,
        &mut restricted,
        &supercell,
        replication,
        &restricted_options,
        &config,
        None,
    )
    .expect("restricted tensor");
    let mut forced_options = tight_options();
    forced_options.force_unrestricted = true;
    let (mut forced, supercell) = state(&primitive, replication, &forced_options);
    assert!(
        forced.electronic_state.alpha_density.is_some(),
        "force_unrestricted did not produce a spin-resolved state"
    );
    let split = unrestricted_periodic_raman_tensor(
        &calc,
        &mut forced,
        &supercell,
        replication,
        &forced_options,
        &config,
        None,
    )
    .expect("per-spin tensor on the split closed shell");
    let scale = reference.max_abs();
    let gap = worst_gap(&split.dalpha_du, &reference.dalpha_du);
    let covariant_gap = worst_gap(&split.covariant, &reference.covariant);
    eprintln!(
        "periodic Raman closed-shell limit (NaCl {replication:?}): |dα/du| {scale:.6e}; per-spin vs \
         restricted {gap:.3e} ({:.3e} rel); covariant piece {covariant_gap:.3e}; metric residue \
         {:.6e} vs {:.6e}; α^cell_xx {:.10e} vs {:.10e}; open_shell flag {}",
        gap / scale,
        split.metric_grid_residue,
        reference.metric_grid_residue,
        split.polarizability[0][0],
        reference.polarizability[0][0],
        split.open_shell
    );
    assert!(split.open_shell && !reference.open_shell);
    assert!(scale > 1.0e-2, "vacuous: {scale:.3e}");
    assert!(
        gap <= 1.0e-8 * scale,
        "closed-shell limit: {gap:.3e} on {scale:.3e}"
    );
    assert!(
        covariant_gap <= 1.0e-8 * scale,
        "covariant piece: {covariant_gap:.3e}"
    );
    assert!(
        (split.metric_grid_residue - reference.metric_grid_residue).abs()
            <= 1.0e-8 * scale.max(reference.metric_grid_residue),
        "metric residue in the closed-shell limit"
    );
    assert!(
        split.sum_rule_residual <= 1.0e-8 * scale,
        "ASR of the per-spin engine: {:.3e}",
        split.sum_rule_residual
    );
}

/// GATE 2, open shell (theory §30.8): the NH₂ doublet in growing cubic boxes
/// against the molecular open-shell analytic Raman tensor through the image
/// lattice's local field (Lorentz tensor + `L(∂β·μ₀ + β·∂μ₀)`).
#[test]
fn the_big_box_limit_on_a_radical_is_the_local_field_corrected_molecular_tensor() {
    let calc = calculator();
    let isolated = Molecule::with_charge_and_multiplicity(nh2_atoms(), 0, 2).expect("NH2");
    let mut options = tight_options();
    options.include_derivative_buffers = false;
    let molecular = crate::response::raman::analytic_raman_tensor(&calc, &isolated, &options)
        .expect("molecular open-shell Raman");
    let alpha = crate::response::static_polarizability(&calc, &isolated, &options)
        .expect("molecular α")
        .tensor;
    let beta = crate::response::hyperpolarizability::analytic_hyperpolarizability(
        &calc, &isolated, &options,
    )
    .expect("molecular open-shell β")
    .tensor;
    let coordinates: Vec<usize> = (0..3 * isolated.len()).collect();
    let dbeta = crate::response::hyper_raman::analytic_hyper_raman_derivatives(
        &calc,
        &isolated,
        &options,
        &crate::response::quartic_force::AnalyticQuarticOptions::default(),
        &coordinates,
    )
    .expect("molecular open-shell ∂β/∂R")
    .dbeta_dr;
    // The analytic APT is closed-shell only; the field-difference APT of the
    // analytic gradient is the open-shell reference here (a test-side
    // reference, not a production value).
    let apt = crate::vibrational::apt_from_field_gradients(&calc, &isolated, &options, 2.0e-3)
        .expect("open-shell APT");
    let reference = MolecularReference {
        dalpha: molecular.dalpha_dr,
        alpha,
        beta,
        dbeta,
        mu: permanent_dipole(&isolated),
        apt,
    };
    big_box_gate("periodic Raman big box NH2", &reference, |side| {
        Molecule::with_charge_and_multiplicity(nh2_atoms(), 0, 2)
            .expect("NH2")
            .with_cell(
                Lattice::new([[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]]).expect("box"),
            )
    });
}
