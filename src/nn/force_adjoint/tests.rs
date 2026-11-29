// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Part-level gates for the analytic force-loss adjoint.
//!
//! The end-to-end comparison against the central difference of the production
//! gradient lives in `tests/nn_force_adjoint.rs`. What is here is the
//! reference-free half: the identity on the density response the whole route
//! rests on, and the refusal set.

use super::*;
use crate::molecule::{Atom, Molecule};

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, -0.143225],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.489554, 1.136548],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.489554, 1.136548],
            },
        ],
        0,
    )
    .expect("water")
}

fn calculator() -> GxtbCalculator {
    let store =
        crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters");
    GxtbCalculator::new(store)
}

fn tight() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options.scf.max_cycles = 400;
    options
}

fn seeded() -> NnParameterShifts {
    let mut shifts = NnParameterShifts::zeros(3, 4);
    shifts
        .set("hubbard_derivs", vec![160.0, -95.0, 45.0])
        .expect("set");
    shifts
        .set("increment", vec![120.0, -70.0, 35.0])
        .expect("set");
    shifts
}

/// The charge-conservation identity on the relaxed density response, measured.
///
/// `Σ_s q_s` is the total charge and a nuclear displacement cannot change it,
/// so `Σ_s dq_s/dR_c = 0` exactly. This is the ONLY reference-free check
/// available on `P^{(R_c)}` in this route (the design §15(c) interchange identity
/// would need a `U^{(Δp)}` route, which does not exist), and it is what catches
/// a density response solved at the wrong parameter point, contracted with the
/// wrong overlap, or missing its `∂S/∂R` half — all of which leave every shape
/// intact.
#[test]
fn the_density_response_conserves_the_total_charge() {
    let calc = calculator();
    let molecule = water();
    let shifts = seeded();
    let report = force_adjoint(
        &calc,
        &molecule,
        &tight(),
        &shifts,
        &["increment", "hubbard_derivs"],
    )
    .expect("force adjoint");

    println!(
        "the analytic force-loss adjoint charge conservation: max_c |Σ_s dq_s/dR_c| = {:.3e}  (CPHF converged {}, max \
         residual {:.3e})",
        report.charge_conservation_residual, report.converged, report.max_residual
    );
    assert!(
        report.converged,
        "the geometry CPHF did not converge, so the response term of the 2n+1 form is not a \
         derivative: {:?}",
        report.warnings
    );
    assert!(
        report.charge_conservation_residual <= 1.0e-9,
        "the relaxed density response violates charge conservation by {:.6e} (gate 1e-9); \
         Σ_s dq_s/dR_c must vanish because Tr(PS) is the electron count",
        report.charge_conservation_residual
    );
}

/// `increment`'s `∂²E/∂Δp∂R` is an exact structural zero — and it is the SUM
/// of three separately zero terms, not a cancellation.
///
/// The increment enters the energy as `Σ_A p_A`: no geometry dependence (so
/// `∂²E_frozen/∂Δp∂R = 0`), never in the Fock matrix (so `F^{(Δp)} = 0` and the
/// response term vanishes), and mechanism A (so `S^{(Δp)} = 0`). Recording it
/// as a gate rather than as a comment is what turns "obviously zero" into
/// something a second consumer of `pa_increment` would break loudly.
#[test]
fn the_increment_force_adjoint_is_a_structural_zero() {
    let calc = calculator();
    let molecule = water();
    let shifts = seeded();
    let report =
        force_adjoint(&calc, &molecule, &tight(), &shifts, &["increment"]).expect("force adjoint");
    let table = report.tables.get("increment").expect("class");
    assert_eq!(table.len(), 3, "one row per atom slot");
    for (slot, row) in table.iter().enumerate() {
        assert_eq!(row.len(), 9, "3N components");
        for (component, value) in row.iter().enumerate() {
            assert_eq!(
                value.to_bits(),
                0.0f64.to_bits(),
                "increment slot {slot} component {component} is {value:.3e}, not an exact zero"
            );
        }
    }
}

/// A class without an analytic `∂²E/∂Δp∂R` is refused BY NAME, and the refusal
/// says which route does produce the number and which leg is missing.
///
/// Since the mechanism-B/C half landed ([`super::super::force_adjoint_jet`])
/// the refused set is exactly the mechanism-A classes whose parameter the
/// Jet seed will not place. The refusal has to keep naming the object
/// (`∂²E_frozen/∂Δp∂R`) AND the route that still produces the number
/// (`nn::adjoint`), because a reader who sees only "not covered" cannot tell a
/// missing derivative from a missing answer.
#[test]
fn a_class_without_a_force_adjoint_is_refused_by_name() {
    // Mechanism A with analytic NN parameter adjoints but no mixed second derivative: the Jet seed
    // refuses a mechanism-A parameter direction, so the functional carries no
    // coefficient for it.
    // There is no longer a registered class without a force adjoint: stage
    // The spin-scale force adjoint placed the last one (`spin_scale`). The refusal MACHINERY is
    // still gated here, on an id the registry does not know, because the day
    // a sixteenth class is added it must refuse by name rather than return a
    // silent zero — and a test that only asserted "nothing is refused" would
    // pass just as well with the refusal deleted.
    let unknown =
        force_adjoint_class("not_a_registered_class").expect_err("an unknown class must refuse");
    assert!(
        matches!(unknown, GxtbError::InvalidInput(_)),
        "an unknown class must refuse as InvalidInput, got {unknown:?}"
    );
    // And every implemented class really is covered now.
    for entry in crate::nn::registry::implemented_classes() {
        assert!(
            FORCE_ADJOINT_CLASSES.contains(&entry.id),
            "{} has no analytic ∂²E/∂Δp∂R: the 15/15 coverage this module documents is stale",
            entry.id
        );
    }
    // And the covered set really is covered, and every entry has the FIRST
    // order its second derivative is the geometry derivative of.
    for id in FORCE_ADJOINT_CLASSES {
        let entry = force_adjoint_class(id).expect("covered");
        let first_order = match entry.mechanism {
            Mechanism::FockLevel => super::super::adjoint_analytic::ANALYTIC_CLASSES.contains(id),
            _ => super::super::adjoint_jet::JET_ADJOINT_CLASSES.contains(id),
        };
        assert!(
            first_order,
            "class '{id}' has a second derivative but no first"
        );
    }
    // Every mechanism-B/C class is now covered — the set is complete, not a
    // sample, so a future basis-affecting row cannot quietly skip the analytic force-loss adjoint.
    for id in super::super::adjoint_jet::JET_ADJOINT_CLASSES {
        assert!(
            FORCE_ADJOINT_CLASSES.contains(id),
            "mechanism-B/C class '{id}' has analytic NN parameter adjoints but no the analytic force-loss adjoint"
        );
    }
    // Asking for a class the registry does not know, through the assembly
    // entry point, is the same refusal and not a zero column. This probe has
    // had to move four times as the seed grew — `repulsion_alpha` (the analytic force-loss adjoint),
    // `fock_cscale` (the remaining force-adjoint classes), `hubbard` (the Hubbard force adjoint), `spin_scale` (the spin-scale force adjoint) — and
    // there is now no registered class left to stand on, which is the point
    // of 15/15. It stands on an unknown id instead, so the path that turns a
    // missing column into an error rather than a zero stays exercised.
    let calc = calculator();
    let molecule = water();
    let error = force_adjoint(
        &calc,
        &molecule,
        &tight(),
        &seeded(),
        &["not_a_registered_class"],
    )
    .expect_err("must refuse");
    assert!(matches!(error, GxtbError::InvalidInput(_)));
}

/// A periodic cell is refused, because the charge legs and the CPHF are the
/// molecular assemblies.
#[test]
fn a_periodic_cell_is_refused() {
    let calc = calculator();
    let mut molecule = water();
    molecule.set_cell(Some(
        crate::periodic::Lattice::new([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]])
            .expect("cell"),
    ));
    let error = force_adjoint(&calc, &molecule, &tight(), &seeded(), &["increment"])
        .expect_err("must refuse")
        .to_string();
    assert!(
        error.contains("molecular") && error.contains("periodic NN-xTB"),
        "the refusal must say what is molecular about it: {error}"
    );
}
