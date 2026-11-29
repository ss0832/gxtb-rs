// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Finite-temperature conceptual-DFT descriptors's SPIN channel (design §16.2, theory §18) through the PUBLIC entry
//! point: property-list items 57's spin half, 65, 66 and 67, on all three
//! routes.
//!
//! # What this file adds over the unit gates
//!
//! `src/conceptual/spin.rs` gates each route against its own reference (the
//! Richardson-arbitrated finite difference in `μ`, the kernel-free falsifier,
//! the `kT → 0` ladder). This file is the design §15(a) CROSS GATE: the same
//! three routes side by side through `spin_conceptual_report`, which is the
//! function a caller actually reaches, with the numbers printed so a reader
//! can see HOW FAR apart they are.
//!
//! **They are not supposed to agree**, and that is the point. `η_SS` at
//! `kT > 0` is `∂²A/∂M²` of the Mermin free energy at that temperature and
//! DIVERGES as `kT → 0` on a gapped channel; the frozen-orbital `η_SS` is a
//! unit-step difference of a KINKED energy; the integer-lattice one differences
//! real `M ± 2` SCFs and carries orbital relaxation the other two do not. A
//! gate that asserted them equal would be asserting something false. What is
//! asserted here is what must hold across all three: the four sum rules, the
//! route in the result type, the provenance, and the non-vacuity of the
//! fixture.
//!
//! # The fixture is OPEN SHELL, and the gate says so first
//!
//! On a closed shell every number in this module is identically zero (theory
//! §18.5): `μ_S = 0`, `η_NS = 0`, and both mixed condensed vectors vanish. A
//! green suite on water would prove exactly nothing, so every assertion below
//! is preceded by `assert!(report.open_shell)` and by a resolvable-scale check.

use gxtb_rs::conceptual::spin::{
    SPIN_FUKUI_SUM_RULE_TOLERANCE, SPIN_MAXWELL_TOLERANCE, SpinConceptualRoute,
    SpinConceptualRouteRequest, SpinKernelCoupling, spin_conceptual_report,
};
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::{
    CoordinateUnit, GeneratedScfOptions, GxtbCalculator, GxtbError, Molecule, ParameterStore,
};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// The water CATION, a doublet. The spin channel of neutral water is
/// identically zero, so this is the smallest fixture on which any of these
/// descriptors means anything.
fn water_cation() -> Molecule {
    let water = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom)
        .expect("water geometry");
    Molecule::with_charge_and_multiplicity(water.atoms().to_vec(), 1, 2).expect("doublet cation")
}

fn tightened(mut options: GeneratedScfOptions) -> GeneratedScfOptions {
    options.include_derivative_buffers = false;
    options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-11);
    options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-9);
    options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-9);
    options
}

fn cold_options() -> GeneratedScfOptions {
    tightened(GeneratedScfOptions::default())
}

fn smeared_options(kelvin: f64) -> GeneratedScfOptions {
    let mut options = cold_options();
    options.scf.electronic_kt = Some(kelvin * gxtb_rs::scf::KT_PER_KELVIN);
    options
}

/// The three routes through the PUBLIC dispatcher, side by side.
///
/// **What would still pass if the implementation returned nothing:** nothing.
/// Each route must report an open shell, a resolvable `μ_S`, a resolvable spin
/// Fukui vector and a resolvable `η_NS`, and the sum rules of a zero vector
/// are `0, 0, 0, 0` — which fails two of the four required values.
#[test]
fn the_three_spin_routes_are_three_different_objects_and_all_close_their_sum_rules() {
    let calculator = calculator();
    let molecule = water_cation();
    let cases = [
        (
            "grand-canonical",
            smeared_options(20000.0),
            SpinConceptualRouteRequest::GrandCanonical(SpinKernelCoupling::SelfConsistent),
        ),
        (
            "finite-difference",
            cold_options(),
            SpinConceptualRouteRequest::FiniteDifference,
        ),
        (
            "frozen-orbital",
            cold_options(),
            SpinConceptualRouteRequest::FrozenOrbital,
        ),
    ];

    let mut spin_potentials = Vec::new();
    for (label, options, request) in cases {
        let report = spin_conceptual_report(&calculator, &molecule, &options, request)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        eprintln!(
            "finite-temperature conceptual-DFT descriptors spin (H2O+) {label:<18} mu_S {:>13.6e}  eta_SS {:>13?}  eta_NS {:>13?}  \
             eta_NN {:?}",
            report.global.spin_chemical_potential,
            report.global.spin_hardness,
            report.global.charge_spin_coupling,
            report.global.hardness
        );
        eprintln!(
            "   sums {:?} worst {:.3e} maxwell {:.3e} spin-Fukui scale {:.3e} \
             dm/dM spread {:.3e} provenance {:?}",
            report.condensed.sum_rules,
            report.condensed.sum_rules.worst_deviation(),
            report.identities.maxwell_residual,
            report.condensed.spin_fukui_scale(),
            report.condensed.magnetization_spread(),
            report.provenance
        );

        // NON-VACUITY, before anything else.
        assert!(report.open_shell, "{label}: the fixture must be open shell");
        assert!(
            report.magnetization == 1.0,
            "{label}: M = N_alpha - N_beta must be 1 for a doublet, got {}",
            report.magnetization
        );
        assert!(
            report.global.spin_chemical_potential.abs() > 1.0e-2,
            "{label}: mu_S = {:.3e} is not resolvable",
            report.global.spin_chemical_potential
        );
        assert!(
            report.condensed.spin_fukui_scale() > 1.0e-3,
            "{label}: the spin Fukui function is flat ({:.3e})",
            report.condensed.spin_fukui_scale()
        );
        assert!(
            report
                .global
                .charge_spin_coupling
                .expect("every route forms eta_NS")
                .abs()
                > 1.0e-3,
            "{label}: eta_NS is not resolvable"
        );

        // The four sum rules, MEASURED and never imposed.
        assert!(
            report.condensed.sum_rules.worst_deviation() < SPIN_FUKUI_SUM_RULE_TOLERANCE,
            "{label}: the spin sum rules deviate by {:.3e}",
            report.condensed.sum_rules.worst_deviation()
        );
        assert!(
            report.identities.maxwell_residual < SPIN_MAXWELL_TOLERANCE,
            "{label}: the Maxwell relation is violated by {:.3e}",
            report.identities.maxwell_residual
        );
        assert!(report.converged, "{label}: {:?}", report.warnings);

        // The ROUTE is in the result type, and the provenance follows it.
        match (&report.route, &report.provenance) {
            (SpinConceptualRoute::GrandCanonical(_), Provenance::Analytic) => {
                assert!(report.global.hardness.is_some());
                assert!(report.global.independent_particle_hardness.is_some());
                assert!(report.global.charge_spin_coupling_transpose.is_some());
            }
            (
                SpinConceptualRoute::FiniteDifference { .. },
                Provenance::FiniteDifference { step },
            ) => {
                assert_eq!(*step, 1.0);
                // ABSENT, not zero: N and M share parity (theory 18.7).
                assert_eq!(report.global.hardness, None);
                assert_eq!(report.global.charge_spin_coupling_transpose, None);
            }
            (SpinConceptualRoute::FrozenOrbital { .. }, Provenance::Analytic) => {
                assert!(report.route.approximates_finite_difference());
                assert_eq!(report.global.hardness, report.global.spin_hardness);
            }
            other => panic!("{label}: route/provenance mismatch {other:?}"),
        }
        spin_potentials.push((label, report.global.spin_chemical_potential));
    }

    // The three mu_S are three DIFFERENT objects; assert they are all the same
    // SIGN and the same order of magnitude, which is the only cross-route
    // statement that is actually true (a route that returned a sign-flipped
    // spin potential would be caught here and by nothing else).
    let (reference_label, reference) = spin_potentials[0];
    assert!(
        reference.abs() > 1.0e-6,
        "{reference_label}: the reference mu_S is {reference:.6e} — a sign and a ratio \
         against ~0 say nothing, so the two comparisons below would be free"
    );
    // SKIP THE REFERENCE ITSELF. Iterating from 0 made the first of the three
    // comparisons `x.signum() == x.signum()` and `ratio` exactly 1.0, so only
    // two of the three asserted statements were real (compliance audit
    //).
    for (label, value) in &spin_potentials[1..] {
        assert!(
            value.signum() == reference.signum(),
            "{label}: mu_S = {value:.6e} has the opposite sign to the grand-canonical \
             {reference:.6e}; the (N, M) convention has drifted between routes"
        );
        let ratio = (value / reference).abs();
        assert!(
            (0.2..=5.0).contains(&ratio),
            "{label}: mu_S = {value:.6e} is {ratio:.2}x the grand-canonical {reference:.6e}; the \
             three routes are different objects but not by an order of magnitude"
        );
    }
}

/// A CLOSED-SHELL reference makes every spin descriptor identically zero, and
/// the report says so rather than letting a caller read the zeros as physics.
///
/// This is the gate that makes every other gate in this file meaningful: it
/// shows that the identities they assert are satisfied by a vector of zeros,
/// so an open-shell fixture and a resolvable-scale check are not optional.
#[test]
fn a_closed_shell_reference_is_all_zeros_and_the_report_says_so() {
    let calculator = calculator();
    let water = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom)
        .expect("water geometry");
    let report = spin_conceptual_report(
        &calculator,
        &water,
        &cold_options(),
        SpinConceptualRouteRequest::FrozenOrbital,
    )
    .expect("frozen-orbital spin route");
    assert!(!report.open_shell);
    assert_eq!(report.magnetization, 0.0);
    assert_eq!(report.global.spin_chemical_potential, 0.0);
    assert_eq!(report.global.charge_spin_coupling, Some(0.0));
    assert_eq!(report.condensed.spin_fukui_scale(), 0.0);
    assert_eq!(report.condensed.charge_response_scale(), 0.0);
    // ...and every identity is still satisfied, which is exactly why they
    // cannot be the whole gate.
    assert!(report.condensed.sum_rules.worst_deviation() < SPIN_FUKUI_SUM_RULE_TOLERANCE);
    assert!(report.identities.maxwell_residual < SPIN_MAXWELL_TOLERANCE);
    assert!(
        report
            .warnings
            .iter()
            .any(|line| line.contains("CLOSED SHELL")),
        "the report must SAY that nothing here distinguishes a correct spin channel from a \
         broken one: {:?}",
        report.warnings
    );
}

/// A PERIODIC cell is refused with a real stage on every route.
#[test]
fn a_periodic_cell_is_a_typed_deferral_on_every_spin_route() {
    let calculator = calculator();
    let atoms = vec![gxtb_rs::molecule::Atom {
        atomic_number: 3,
        position: [0.0, 0.0, 0.0],
    }];
    let lattice =
        gxtb_rs::periodic::Lattice::new([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]])
            .expect("lattice");
    let molecule = Molecule::new(atoms, 0)
        .expect("molecule")
        .with_cell(lattice);
    for request in [
        SpinConceptualRouteRequest::GrandCanonical(SpinKernelCoupling::SelfConsistent),
        SpinConceptualRouteRequest::FiniteDifference,
        SpinConceptualRouteRequest::FrozenOrbital,
    ] {
        let error =
            spin_conceptual_report(&calculator, &molecule, &smeared_options(20000.0), request)
                .expect_err("a periodic cell must be refused");
        match error {
            GxtbError::NotImplemented { stage, .. } => {
                assert!(
                    stage.starts_with("finite-temperature conceptual-DFT descriptors"),
                    "stage was {stage:?} for {request:?}"
                )
            }
            other => panic!("expected NotImplemented for {request:?}, got {other:?}"),
        }
    }
}
