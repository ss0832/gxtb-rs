// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The MOLECULAR streamed gradient (design §12 (response caching and streaming (iv)), third increment,
//!) against the materialized route, and the default-route policy
//! that sends an eligible molecular gradient through it.
//!
//! The streamed route converges the SAME SCF with the same options and only
//! tells the final pass not to build the `3N`-long derivative families; the
//! contraction pass then runs the builders into a `ContractSink`. So the
//! ENERGY must agree to the bit, and the GRADIENT to the summation-order level:
//! the same products summed pair by pair instead of row by row. The bar is the design notes
//! §12 neighbour lists's 1e-12 relative to the largest gradient component, fixed before the
//! first run (it was accepted a deviation of that size for the default,
//!). The fixtures are displaced off their minima so the forces are
//! resolvable, and the report is checked for the legs that MUST have
//! registered: a route that dropped the EHT `∂S̃` leg, the Pulay leg or a
//! charge-potential fold would still pass a comparison on a fixture where that
//! leg is small.

use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::{
    Atom, CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore,
};

const PARAMETERS: &str = "data/parameters";

/// design §12 (neighbour lists): the streamed and materialized gradients agree to this,
/// relative to the largest gradient component.
const RELATIVE_BAR: f64 = 1.0e-12;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path(PARAMETERS).expect("parameters"))
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options
}

/// The fixture moved off its reference geometry by a fixed, atom-dependent
/// pattern of up to `amplitude` Å, so every atom carries a resolvable force.
fn displaced(path: &str, amplitude: f64) -> Molecule {
    let molecule =
        Molecule::from_xyz_file(path, CoordinateUnit::Angstrom).expect("fixture geometry");
    let atoms: Vec<Atom> = molecule
        .atoms()
        .iter()
        .enumerate()
        .map(|(index, atom)| {
            let mut moved = atom.clone();
            let phase = index as f64;
            // Positions are bohr internally.
            let step = amplitude / 0.529_177_210_903;
            moved.position[0] += step * (0.7 * phase).sin();
            moved.position[1] += step * (1.3 * phase + 0.4).cos();
            moved.position[2] += step * (0.5 * phase + 1.1).sin();
            moved
        })
        .collect();
    Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )
    .expect("displaced fixture")
}

fn compare(what: &str, molecule: &Molecule, options: GeneratedScfOptions, required_legs: &[&str]) {
    let calculator = calculator();
    let (materialized, materialized_state) = calculator
        .calculate_with_generated_state(molecule, options.clone())
        .expect("materialized gradient");
    assert!(
        !materialized_state
            .electronic_state
            .derivative_families_streamed,
        "{what}: calculate_with_generated_state must stay the materialized route"
    );
    let (streamed, generated, report) =
        gxtb_rs::streamed_gradient(&calculator, molecule, options.clone()).expect("streamed");

    assert_eq!(
        streamed.energy.total().to_bits(),
        materialized.energy.total().to_bits(),
        "{what}: streaming the derivative pass must not move the energy: {:.17e} vs {:.17e}",
        streamed.energy.total(),
        materialized.energy.total()
    );

    // No `3N` family on the streamed state, and the state says so.
    let state = &generated.electronic_state;
    assert!(
        state.derivative_families_streamed,
        "{what}: the streamed state is not marked"
    );
    assert!(
        state.overlap_derivatives.is_none(),
        "{what}: ∂S was materialized"
    );
    assert!(
        state.h0_scaled_overlap_derivatives.is_none(),
        "{what}: ∂S̃ was materialized"
    );
    assert!(
        state.charge_atom_derivatives.is_none(),
        "{what}: dq/dR was materialized"
    );
    for family in [
        &state.charge_gamma2_derivatives,
        &state.charge_tau3_derivatives,
        &state.mfx_gamma_derivatives,
        &state.mfx_bocorr_derivatives,
        &state.h0_anisotropy_derivatives,
        &state.acp_projector_overlap_derivatives,
    ] {
        assert!(
            family.as_ref().is_none_or(|table| table.is_empty()),
            "{what}: a kernel family was materialized"
        );
    }

    eprintln!("{what}: legs {:?}", report.legs);
    eprintln!("{what}: families {:?}", report.families);
    for leg in required_legs {
        assert!(
            report.legs.iter().any(|registered| registered == leg),
            "{what}: the leg {leg:?} did not register; registered: {:?}",
            report.legs
        );
    }

    let mut scale = 0.0f64;
    let mut worst = 0.0f64;
    for (a, b) in streamed.gradient.iter().zip(materialized.gradient.iter()) {
        for axis in 0..3 {
            scale = scale.max(b[axis].abs());
            worst = worst.max((a[axis] - b[axis]).abs());
        }
    }
    eprintln!(
        "{what}: max |g| {scale:.6e} Eh/bohr, max |streamed - materialized| {worst:.3e} \
         ({:.3e} relative)",
        worst / scale
    );
    assert!(
        scale > 1.0e-3,
        "{what}: the fixture's forces are {scale:.3e}: too small to compare"
    );
    assert!(
        worst <= RELATIVE_BAR * scale,
        "{what}: streamed and materialized gradients differ by {worst:.3e} Eh/bohr, {:.3e} \
         relative (bar {RELATIVE_BAR:.0e})",
        worst / scale
    );

    // The DEFAULT route of the result-only driver is the streamed one: the same
    // deterministic computation, so the same bits.
    let default = calculator
        .calculate_with_generated_scf(molecule, options)
        .expect("default route");
    assert_eq!(
        default.energy.total().to_bits(),
        streamed.energy.total().to_bits(),
        "{what}: default-route energy"
    );
    for (a, b) in default.gradient.iter().zip(streamed.gradient.iter()) {
        for axis in 0..3 {
            assert_eq!(
                a[axis].to_bits(),
                b[axis].to_bits(),
                "{what}: calculate_with_generated_scf did not take the streamed route"
            );
        }
    }

    // A streamed state handed back to `calculate` would lose every leg whose
    // family was never built; it is refused by name instead.
    let error = calculator
        .calculate(molecule, &generated.electronic_state)
        .expect_err("calculate on a streamed state");
    assert!(
        error.to_string().contains("STREAMED"),
        "{what}: the refusal does not name the streamed state: {error}"
    );
}

/// The legs every closed-shell molecular fixture registers.
const CORE_LEGS: &[&str] = &[
    "EHT tr(A·dS~)",
    "Pulay -tr(W·dS)",
    "unified exchange overlap adjoint",
    "AES charge potential (molecular)",
    "repulsion charge response",
];

#[test]
fn an_organic_molecule_streams_to_the_materialized_gradient() {
    compare(
        "caffeine",
        &displaced("validation/oracle/parity_cases/caffeine.xyz", 0.08),
        options(),
        CORE_LEGS,
    );
}

/// Pt and Cl: `d` shells, the ACP projectors and the H0 anisotropy on heavy
/// atoms.
#[test]
fn a_platinum_complex_streams_to_the_materialized_gradient() {
    compare(
        "cisplatin",
        &displaced("validation/oracle/parity_cases/cisplatin.xyz", 0.08),
        options(),
        CORE_LEGS,
    );
}

/// 0.02 Å: this fixture is already far from a minimum (its stored reference
/// gradient reaches 4.2 Eh/bohr), and at the 0.08 Å the other fixtures take
/// the RESTRICTED SCF of the further distorted sandwich does not converge in
/// 500 cycles (measured on the materialized route; the streamed
/// route runs the same SCF) — a statement about that geometry, not about the
/// gradient.
#[test]
fn a_metallocene_streams_to_the_materialized_gradient() {
    compare(
        "ferrocene",
        &displaced("validation/oracle/parity_cases/ferrocene.xyz", 0.02),
        options(),
        CORE_LEGS,
    );
}

/// The external-field and implicit-solvation legs fold their charge
/// potentials into the `∂S` adjoint instead of reading `dq/dR`.
#[test]
fn the_field_and_solvation_charge_legs_stream() {
    let molecule = displaced("validation/oracle/parity_cases/caffeine.xyz", 0.08);
    let mut field = options();
    field.electric_field = Some([0.004, -0.002, 0.006]);
    let mut legs = CORE_LEGS.to_vec();
    legs.push("external field charge potential");
    compare("caffeine in a field", &molecule, field, &legs);

    for (label, request) in [
        (
            "ALPB water",
            SolvationRequest::from_solvent_name(PARAMETERS, "water").expect("ALPB water"),
        ),
        (
            "CPCM water",
            SolvationRequest::cpcm_from_solvent_name(PARAMETERS, "water").expect("CPCM water"),
        ),
    ] {
        let mut solvated = options();
        solvated.solvation = Some(request);
        let mut legs = CORE_LEGS.to_vec();
        legs.push("solvation charge potential");
        compare(&format!("caffeine, {label}"), &molecule, solvated, &legs);
    }
}

/// The screens the default policy shares with the explicit route: an open
/// shell, a smeared reference and the post-SCF CPCM-X correction keep the
/// materialized route (and the explicit route refuses them by name).
#[test]
fn ineligible_requests_are_refused_by_the_streamed_route() {
    let calculator = calculator();
    let water = displaced("data/water.xyz", 0.08);
    let mut smeared = options();
    smeared.scf.electronic_kt = Some(1.0e-3);
    let error = gxtb_rs::streamed_gradient(&calculator, &water, smeared)
        .expect_err("a smeared reference on the streamed route");
    assert!(error.to_string().contains("integer-occupation"), "{error}");

    let mut forced = options();
    forced.force_unrestricted = true;
    let error = gxtb_rs::streamed_gradient(&calculator, &water, forced)
        .expect_err("a forced-unrestricted reference on the streamed route");
    assert!(error.to_string().contains("closed-shell"), "{error}");
}
