// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The closed-shell-only routes screen the REFERENCE CLASS the SCF will run
//! (`integrals::ReferenceClass`), not the molecule's multiplicity.
//!
//! `force_unrestricted` runs the UHF loop on a multiplicity-1 molecule (the
//! broken-symmetry `M_s = 0` basin), so a guard written as
//! `spin_multiplicity() != 1` lets such a request through a route that only
//! has a restricted engine. Each gate below sends a forced-unrestricted
//! request to one such route and asserts the refusal names the reference;
//! before the guards became allow-lists every one of them passed the screen
//! (the streamed gradient then died on an internal dimension mismatch, the
//! others refused for an unrelated reason, refused only after an SCF, or —
//! the route-choice predicates — answered "the analytic route applies").

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::quartic_force::Slot;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, GxtbError, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn atom(atomic_number: u8, position: [f64; 3]) -> Atom {
    Atom {
        atomic_number,
        position,
    }
}

fn water() -> Molecule {
    Molecule::new(
        vec![
            atom(8, [0.0, 0.0, 0.0]),
            atom(1, [0.13, 1.43, 1.06]),
            atom(1, [-0.17, -1.40, 1.05]),
        ],
        0,
    )
    .expect("water")
}

fn water_cell() -> Molecule {
    water().with_cell(
        Lattice::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).expect("cell"),
    )
}

/// A multiplicity-1 request that nevertheless runs UNRESTRICTED.
fn forced() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.force_unrestricted = true;
    options
}

/// `NotImplemented` whose stage starts with `stage` and whose feature names
/// the forced-unrestricted reference.
fn assert_class_refusal(label: &str, error: GxtbError, stage_prefix: &str) {
    match error {
        GxtbError::NotImplemented { feature, stage } => {
            assert!(
                stage.starts_with(stage_prefix),
                "{label}: stage {stage:?}, expected {stage_prefix}…"
            );
            assert!(
                feature.contains("force_unrestricted"),
                "{label}: the refusal does not name the forced-unrestricted reference: {feature}"
            );
        }
        other => panic!("{label}: expected the reference-class refusal, got {other}"),
    }
}

/// `force_unrestricted` is the `N_α = N_β = N/2` loop, so it needs an even
/// electron count; its own documentation says an odd count is refused. The
/// routing used to fall back to the RESTRICTED driver instead, so the request
/// came back as a restricted state under an unrestricted request — the one
/// case in which `force_unrestricted` does not decide the reference class.
#[test]
fn force_unrestricted_refuses_an_odd_electron_count() {
    // H2O+ requested as multiplicity 1: 7 valence electrons.
    let cation = Molecule::with_charge_and_multiplicity(water().atoms().to_vec(), 1, 1)
        .expect("water cation");
    let outcome = calculator().generate_scf_state(&cation, forced());
    match outcome {
        Err(error) => {
            let text = error.to_string();
            assert!(
                text.contains("even electron count"),
                "expected the odd-count refusal of force_unrestricted, got: {text}"
            );
        }
        Ok(state) => panic!(
            "force_unrestricted on an odd electron count returned a state (spin densities: {})",
            state.electronic_state.alpha_density.is_some()
        ),
    }
}

/// `calculator::streamed_periodic_gradient` is closed-shell in its
/// increment. A forced-unrestricted Γ cell used to pass its multiplicity
/// screen and then fail inside the SCF's final pass, which (since every
/// unrestricted state carries its spin moments) builds `dm/dR` from the
/// `∂S/∂R` family the streamed pass deliberately leaves empty.
#[test]
fn the_streamed_gradient_refuses_a_forced_unrestricted_reference_by_name() {
    let error = gxtb_rs::streamed_periodic_gradient(&calculator(), &water_cell(), forced())
        .expect_err("a forced-unrestricted state on the closed-shell streamed route");
    let text = error.to_string();
    eprintln!("streamed gradient, forced UHF: {text}");
    assert!(
        text.contains("force_unrestricted"),
        "the streamed route must refuse the forced-unrestricted reference by name: {text}"
    );
}

/// The strain slot of the mixed analytic third derivatives has no
/// unrestricted engine (periodic open-shell response); the screen before the SCF must see the
/// forced reference.
#[test]
fn the_cubic_strain_slot_refuses_a_forced_unrestricted_reference_before_the_scf() {
    let error = gxtb_rs::response::cubic_force::analytic_third_derivatives_along(
        &calculator(),
        &water_cell(),
        &forced(),
        &gxtb_rs::response::cubic_force::AnalyticCubicOptions::default(),
        &[],
        &[[Slot::Strain(0); 3]],
    )
    .expect_err("a strain slot on a forced-unrestricted reference");
    assert_class_refusal("cubic strain slot", error, "periodic open-shell response");
}

/// The same for the pure-strain quartic (analytic fourth-order elastic constants). The request also carries a
/// malformed pattern: the reference screen sits before the input validation,
/// so a forced-unrestricted request is refused as such.
#[test]
fn the_quartic_strain_slot_refuses_a_forced_unrestricted_reference_before_the_scf() {
    let error = gxtb_rs::response::quartic_force::analytic_fourth_derivatives_along(
        &calculator(),
        &water_cell(),
        &forced(),
        &gxtb_rs::response::quartic_force::AnalyticQuarticOptions::default(),
        &[vec![[0.0; 3]; 1]],
        &[[Slot::Strain(0); 4]],
    )
    .expect_err("a strain quadruple on a forced-unrestricted reference");
    assert_class_refusal("quartic strain slot", error, "periodic open-shell response");
}

/// `elastic::analytic_route_blocker` is the ROUTE CHOICE of `--elastic` and
/// `--christoffel`: `None` sends the run to the analytic 2n+1 tensor, whose
/// strain response then refuses the unrestricted state after the SCF —
/// instead of the finite-difference route that serves it. Every other
/// condition of the analytic route holds here (the restricted twin is `None`).
#[test]
fn the_elastic_route_choice_sees_a_forced_unrestricted_reference() {
    let mut options = forced();
    options.iterate_qvszp_basis_charges = false;
    let cell = water_cell();
    let blocker = gxtb_rs::elastic::analytic_route_blocker(&cell, &options);
    eprintln!("elastic route blocker, forced UHF: {blocker:?}");
    assert!(
        blocker
            .as_deref()
            .is_some_and(|reason| reason.contains("force_unrestricted")),
        "the analytic elastic route must be blocked for a forced-unrestricted reference: \
         {blocker:?}"
    );
    options.force_unrestricted = false;
    assert_eq!(
        gxtb_rs::elastic::analytic_route_blocker(&cell, &options),
        None,
        "non-vacuity: the restricted twin of this request is inside the analytic route"
    );
}

/// The strain-step screen applies to either collinear reference.
/// The nonzero open-shell derivative is tested in electrostriction.rs.
#[test]
fn electrostriction_rejects_an_invalid_step_for_both_spin_references() {
    let options = gxtb_rs::dfpt::electrostriction::ElectrostrictionOptions {
        strain_step: 0.0,
        ..Default::default()
    };
    for reference in [GeneratedScfOptions::default(), forced()] {
        let error = gxtb_rs::dfpt::electrostriction::electrostriction(
            &calculator(),
            &water_cell(),
            &reference,
            &options,
        )
        .expect_err("a zero electrostriction strain step was accepted");
        assert!(
            matches!(&error, GxtbError::InvalidInput(reason) if reason.contains("0 < h < 0.1")),
            "{error}"
        );
    }
}

/// The coupled-spin CPCM-X force field supports integer occupations.
#[test]
fn the_anharmonic_route_choice_accepts_both_integer_spin_references_for_cpcmx() {
    let cpcmx = gxtb_rs::solvation::SolvationRequest::cpcmx_from_solvent_name(
        "data/parameters",
        "water",
        gxtb_rs::solvation::cpcmx::CpcmxMode::SelfConsistent,
    )
    .expect("CPCM-X water");
    for mut options in [GeneratedScfOptions::default(), forced()] {
        options.solvation = Some(cpcmx.clone());
        options.scf.electronic_kt = Some(0.0);
        gxtb_rs::anharmonic::analytic_force_field_applies(&water(), &options)
            .expect("integer occupations are supported");
        options.scf.electronic_kt = Some(0.05);
        let error = gxtb_rs::anharmonic::analytic_force_field_applies(&water(), &options)
            .expect_err("thermal CPCM-X force constants were accepted");
        assert!(
            matches!(&error, GxtbError::InvalidInput(reason) if reason.contains("integer occupations")),
            "{error}"
        );
    }
}

/// Both spin references reach an implemented static second-order response.
#[test]
fn the_gamma_predicate_accepts_both_molecular_spin_references() {
    for options in [forced(), GeneratedScfOptions::default()] {
        gxtb_rs::response::analytic_second_hyperpolarizability_applies(&water(), &options)
            .expect("static molecular gamma applies");
    }
}
