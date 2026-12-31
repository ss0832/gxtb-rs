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

/// v0.6.0 (plan A2): the strain slot of the mixed analytic third derivatives
/// is carried on the unrestricted reference, forced or not, so the screen
/// before the SCF must LET the forced reference through to the input
/// validation (a pattern slot outside the empty pattern list), not refuse it
/// as a reference class. A refusal here would mean the class screen and the
/// engine disagree. (The two reference classes the crate has are both
/// served now; the class refusal stays for a class added later.)
#[test]
fn the_cubic_strain_slot_admits_a_forced_unrestricted_reference_before_the_scf() {
    let error = gxtb_rs::response::cubic_force::analytic_third_derivatives_along(
        &calculator(),
        &water_cell(),
        &forced(),
        &gxtb_rs::response::cubic_force::AnalyticCubicOptions::default(),
        &[],
        &[[Slot::Pattern(5), Slot::Strain(0), Slot::Strain(0)]],
    )
    .expect_err("a pattern slot outside the empty pattern list");
    assert!(
        matches!(error, GxtbError::InvalidInput(_)),
        "the forced-unrestricted strain slot must reach the input validation: {error}"
    );
}

/// The open-shell quartic carries two strain slots per tuple, so a
/// forced-unrestricted quadruple with four is refused by name, before the
/// input validation (the malformed pattern) and any SCF.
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
    .expect_err("an open-shell strain quadruple");
    match error {
        GxtbError::NotImplemented { stage, .. } => assert!(
            stage.starts_with("periodic open-shell response"),
            "the open-shell strain quadruple must be refused by its stage: {stage}"
        ),
        other => panic!("expected the open-shell strain refusal, got {other}"),
    }
}

/// The strain screen names the CONFIGURATION, not the reference: the elastic
/// route admits a forced-unrestricted cell, and a finite electronic
/// temperature blocks a strain slot on it by the same clause as on a closed
/// shell.
#[test]
fn the_strain_configuration_screen_is_class_independent() {
    let mut options = forced();
    options.iterate_qvszp_basis_charges = false;
    assert_eq!(
        gxtb_rs::elastic::analytic_route_blocker(&water_cell(), &options),
        None,
        "the unrestricted reference is on the analytic elastic route"
    );
    let error = gxtb_rs::response::cubic_force::analytic_third_derivatives_along(
        &calculator(),
        &water_cell(),
        &{
            let mut o = options.clone();
            o.scf.electronic_kt = Some(1.0e-3);
            o
        },
        &gxtb_rs::response::cubic_force::AnalyticCubicOptions::default(),
        &[vec![[0.0, 0.0, 1.0]; 3]],
        &[[Slot::Pattern(0), Slot::Pattern(0), Slot::Strain(0)]],
    )
    .expect_err("a finite electronic temperature on a strain slot");
    match error {
        GxtbError::NotImplemented { feature, .. } => assert!(
            feature.contains("finite electronic temperature"),
            "the class-independent screen must name the temperature: {feature}"
        ),
        other => panic!("expected the finite-temperature refusal, got {other}"),
    }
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

/// `elastic::analytic_route_blocker` is the ROUTE CHOICE of `--elastic`,
/// `--elastic-moduli`, `--christoffel` and the Python `elastic`: the
/// restricted, the open-shell and the forced-unrestricted reference take the
/// analytic route, and every configuration clause blocks each of them. The
/// clause is compared BY TEXT with the restricted twin's, so a clause lost for
/// one reference shows.
#[test]
fn the_elastic_route_choice_is_the_same_for_every_reference() {
    let mut closed = GeneratedScfOptions::default();
    closed.iterate_qvszp_basis_charges = false;
    let mut forced = forced();
    forced.iterate_qvszp_basis_charges = false;
    let cell = water_cell();
    let triplet = gxtb_rs::Molecule::with_charge_and_multiplicity(cell.atoms().to_vec(), 0, 3)
        .expect("triplet")
        .with_cell(cell.cell().expect("cell").clone());
    let blocker = gxtb_rs::elastic::analytic_route_blocker;
    let clauses: [(&str, fn(&mut GeneratedScfOptions)); 4] = [
        ("none", |_| {}),
        ("finite electronic temperature", |o| o.scf.electronic_kt = Some(1.0e-3)),
        ("external field", |o| o.electric_field = Some([0.0, 0.0, 1.0e-3])),
        ("ITERATED q-vSZP basis", |o| o.iterate_qvszp_basis_charges = true),
    ];
    for (marker, change) in clauses {
        let mut restricted = closed.clone();
        change(&mut restricted);
        let expected = blocker(&cell, &restricted);
        match &expected {
            None => assert_eq!(marker, "none"),
            Some(reason) => assert!(reason.contains(marker), "{marker}: {reason}"),
        }
        assert_eq!(blocker(&triplet, &restricted), expected, "open shell, {marker}");
        let mut unrestricted = forced.clone();
        change(&mut unrestricted);
        assert_eq!(blocker(&cell, &unrestricted), expected, "forced unrestricted, {marker}");
    }
}
