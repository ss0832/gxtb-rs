// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `[experimental]` Gates for the non-electrostatic half of CPCM-X — the
//! COSMO-RS restoring free energy and the SMD/CDS term.
//!
//! # Gate policy (fixed in advance, so that a model-transfer error cannot be
//! mistaken for an implementation defect)
//!
//! The fitted constants behind these terms were fitted to ANOTHER METHOD (see
//! `gxtb_rs::solvation::cosmors`'s module documentation), so every gate here is
//! an **identity** — something that must hold whatever the constants are:
//!
//! * the conductor cavity's total area and total apparent charge (exact for an
//!   isolated sphere, where the answers are `4πR²` and `−q`);
//! * agreement between the cavity charges solved here and the ones implied by
//!   the existing `CpcmState` operator, which is what pins the new code path to
//!   the old one;
//! * the σ-profile's area and first-moment conservation on the REAL solute
//!   cavity;
//! * the SAC self-consistency residual of the converged solvent potential;
//! * the symmetry of the pair interaction and the analytic limits of the
//!   combinatorial and state terms (in the unit tests of the modules).
//!
//! **No absolute ΔG_solv is gated here, against experiment or against xtb.**
//! Doing so would be tuning a tolerance around a transferred parameter set.
//! Absolute values are printed by the CLI and reported, never asserted.

use gxtb_rs::solvation::cosmors::{
    DEFAULT_TEMPERATURE, ParameterProvenance, RestoringContext, RestoringInputs, data_directory,
    energy_at, geometry_gradient_at, geometry_hessian_at, interaction_energy,
    interaction_energy_smooth, non_electrostatic_free_energy,
};
use gxtb_rs::solvation::cpcm::{CAVITY_RADIUS_SCALE, conductor_factor, conductor_surface_segments};
use gxtb_rs::solvation::sigma_profile::{profile_bin_centre, single_sigma};
use gxtb_rs::solvation::{AlpbModel, SolvationRequest};

const PARAMETERS: &str = "data/parameters";
const GRID: usize = 110;

fn water_model() -> std::sync::Arc<AlpbModel> {
    SolvationRequest::from_solvent_name(PARAMETERS, "water")
        .expect("water parameters")
        .model
}

/// Water at its experimental geometry, in bohr, with a plausible fixed charge
/// set. The restoring term is a function of geometry and charges only, so a
/// fixed charge set is a complete fixture and keeps the gate fast.
fn water() -> (Vec<u8>, Vec<[f64; 3]>, Vec<f64>) {
    let angstrom = [
        [0.000_000, 0.000_000, 0.117_300],
        [0.000_000, 0.757_200, -0.469_100],
        [0.000_000, -0.757_200, -0.469_100],
    ];
    let bohr = angstrom
        .iter()
        .map(|row| [row[0] / 0.529_177, row[1] / 0.529_177, row[2] / 0.529_177])
        .collect();
    (vec![8, 1, 1], bohr, vec![-0.6, 0.3, 0.3])
}

/// HARD gate: an ISOLATED atom's cavity segments sum to `4πR²` exactly.
///
/// With no neighbours every switching factor is 1, so the area is a pure
/// Lebedev quadrature of the constant 1 over the sphere — an identity with no
/// discretization freedom in it, and the one that would catch a missing `4π`
/// or a wrong weight recovery.
#[test]
fn an_isolated_atom_has_the_exact_sphere_area() {
    let model = water_model();
    for (element, charge) in [(8u8, -1.0), (6u8, 0.5), (1u8, 0.1)] {
        let segments =
            conductor_surface_segments(&model, &[[0.0; 3]], &[element], GRID, &[charge]).unwrap();
        let radius = CAVITY_RADIUS_SCALE * model.vdw_radius_of(element).unwrap();
        let exact = 4.0 * std::f64::consts::PI * radius * radius;
        let total: f64 = segments.iter().map(|segment| segment.area).sum();
        let error = (total - exact).abs() / exact;
        assert!(
            error <= 1.0e-13,
            "Z = {element}: cavity area {total} vs 4πR² {exact} (relative {error:e})"
        );
    }
}

/// HARD gate: at the CONDUCTOR limit the apparent surface charge of a single
/// sphere is exactly `−q` (Gauss's law for a conductor enclosing a charge).
///
/// This is the charge-conservation identity of the surface the restoring term
/// is fed, and it is exact rather than approximate because the Gaussian
/// smearing's `erf(ζR)` is 1 to machine precision at the calibrated `ζ`.
#[test]
fn a_born_ion_carries_exactly_the_opposite_surface_charge() {
    let model = water_model();
    for charge in [-1.0, 0.25, 2.0] {
        let segments =
            conductor_surface_segments(&model, &[[0.0; 3]], &[8], GRID, &[charge]).unwrap();
        let total: f64 = segments.iter().map(|segment| segment.charge).sum();
        let error = (total + charge).abs() / charge.abs();
        assert!(
            error <= 1.0e-12,
            "q = {charge}: Σσ = {total} (relative error {error:e})"
        );
    }
}

/// The conductor segments solve the SAME linear system the existing
/// `CpcmState` operator encodes: `½ Σ_k σ_k (Bq)_k` must reproduce
/// `½ qᵀGq` at `f → 1`.
///
/// This is the gate that pins the new code path to the old one. It is the
/// reason the restoring term cannot silently be built on a different cavity
/// from the one the electrostatics use.
#[test]
fn the_conductor_segments_reproduce_the_cpcm_operator_energy() {
    let (numbers, positions, charges) = water();
    // ε large enough that f = 1 to within 1.5e-12, which is the tolerance the
    // comparison is then held to.
    let request = SolvationRequest::cpcm_from_dielectric(PARAMETERS, 1.0e12).unwrap();
    let factor = conductor_factor(1.0e12);
    assert!(
        (factor - 1.0).abs() < 2.0e-12,
        "the conductor limit is not reached: f = {factor}"
    );
    let state =
        gxtb_rs::solvation::cpcm::build_state(&request.model, &positions, &numbers, GRID).unwrap();
    let operator_energy = state.energy(&charges);

    let segments =
        conductor_surface_segments(&request.model, &positions, &numbers, GRID, &charges).unwrap();
    let segment_energy: f64 = 0.5
        * segments
            .iter()
            .map(|segment| segment.charge * segment.potential)
            .sum::<f64>();
    let error = (segment_energy - operator_energy).abs() / operator_energy.abs();
    assert!(
        error <= 1.0e-10,
        "conductor segments {segment_energy} vs CpcmState {operator_energy} (relative {error:e})"
    );
    assert!(
        operator_energy < -1.0e-4,
        "the fixture is vacuous: E = {operator_energy}"
    );
}

/// HARD gate: the σ-profile of the REAL solute cavity conserves area and its
/// first moment reproduces the total surface charge.
///
/// The module unit tests prove the identity on a synthetic fixture; this proves
/// it on the cavity the production path actually builds, including its clamped
/// out-of-window segments.
#[test]
fn the_solute_profile_conserves_area_and_charge() {
    let model = water_model();
    let (numbers, positions, charges) = water();
    let segments =
        conductor_surface_segments(&model, &positions, &numbers, GRID, &charges).unwrap();
    let angstrom2 = 0.529_177 * 0.529_177;
    let areas: Vec<f64> = segments
        .iter()
        .map(|segment| segment.area * angstrom2)
        .collect();
    let densities: Vec<f64> = segments
        .iter()
        .zip(areas.iter())
        .map(|(segment, area)| segment.charge / area)
        .collect();

    let profile = single_sigma(&densities, &areas).unwrap();
    let area: f64 = areas.iter().sum();
    let binned: f64 = profile.iter().sum();
    let area_error = (binned - area).abs() / area;
    assert!(area_error <= 1.0e-14, "profile area drift {area_error:e}");

    let charge: f64 = densities
        .iter()
        .zip(areas.iter())
        .map(|(density, area)| density * area)
        .sum();
    let binned_charge: f64 = profile
        .iter()
        .enumerate()
        .map(|(bin, &value)| profile_bin_centre(bin) * value)
        .sum();
    // Normalized by Sum |A_k sigma_k|, NOT by the total charge: water is
    // neutral, so its total apparent surface charge is ~0 by Gauss (measured
    // -7.7e-5 e here; the reference's own water.cosmo header reads
    // "cosmo = -0.016345, correction = 0.015540, total = -0.000805"), and a
    // relative error against it would be dividing by nothing.
    let scale: f64 = densities
        .iter()
        .zip(areas.iter())
        .map(|(density, area)| (density * area).abs())
        .sum();
    let charge_error = (binned_charge - charge).abs() / scale;
    assert!(
        charge_error <= 1.0e-13,
        "profile charge drift {charge_error:e} (Q = {charge}, scale = {scale})"
    );
    // Non-vacuity: the individual segment charges are resolvable even though
    // their sum is not, and the profile has several occupied bins.
    assert!(scale > 1.0e-2, "segment charge scale {scale}");
    let occupied = profile.iter().filter(|value| value.abs() > 1.0e-6).count();
    assert!(occupied >= 5, "only {occupied} occupied bins");
}

/// End to end: the report is finite, the SAC solve converges to its stated
/// tolerance, and the provenance warning is PRESENT.
///
/// The last assertion is the point of the whole exercise: a user who takes the
/// number without reading the documentation still meets the transfer statement,
/// so the report must carry it on every run.
#[test]
fn the_report_converges_and_always_states_its_provenance() {
    let model = water_model();
    let (numbers, positions, charges) = water();
    for provenance in [ParameterProvenance::Gtb, ParameterProvenance::Xtb] {
        let report = non_electrostatic_free_energy(
            PARAMETERS,
            &model,
            &positions,
            &numbers,
            GRID,
            &charges,
            "water",
            provenance,
            DEFAULT_TEMPERATURE,
        )
        .unwrap_or_else(|error| panic!("{provenance:?}: {error}"));

        println!(
            "REPORTED: {provenance:?} SAC equation residual {:.3e} Eh (tolerance {:.3e}) \
             after {} cycles; dG_res = {:.8} Eh, partial total = {:.8} Eh",
            report.cosmors.convergence.residual,
            report.cosmors.convergence.tolerance,
            report.cosmors.convergence.cycles,
            report.cosmors.restoring,
            report.total()
        );
        assert!(
            report.cosmors.convergence.converged,
            "{provenance:?}: SAC not converged, residual {:e} after {} cycles",
            report.cosmors.convergence.residual, report.cosmors.convergence.cycles
        );
        assert!(
            report.cosmors.convergence.residual <= report.cosmors.convergence.tolerance,
            "{provenance:?}: residual {:e} > tolerance {:e}",
            report.cosmors.convergence.residual,
            report.cosmors.convergence.tolerance
        );
        for (name, value) in [
            ("restoring", report.cosmors.restoring),
            ("averaging", report.cosmors.averaging_correction),
            ("thermostatic", report.cosmors.thermostatic),
            ("state", report.cosmors.state),
            ("shift", report.cosmors.shift),
            ("total", report.total()),
        ] {
            assert!(value.is_finite(), "{provenance:?}: {name} = {value}");
        }

        let rendered = report.render();
        assert!(
            rendered.contains("EXPERIMENTAL"),
            "{provenance:?}: the report does not mark itself experimental:\n{rendered}"
        );
        assert!(
            report
                .warnings
                .iter()
                .any(|warning| warning.contains("fitted")),
            "{provenance:?}: no provenance warning in {:?}",
            report.warnings
        );
        assert!(
            rendered.contains("NOT a complete"),
            "{provenance:?}: the report does not say what is missing:\n{rendered}"
        );
        // The SMD radius table ships (`smd_radii.tsv`, numsa
        // `vdw_rad_smd`), so the water CDS term is COMPUTED and reported with
        // its provenance rather than refused; the refusal path is kept for a
        // directory without the table (`smd::tests`).
        assert!(
            report
                .cds
                .is_some_and(|value| value.is_finite() && value != 0.0),
            "{provenance:?}: the water CDS term must be computed now that the radius table \
             ships, got {:?} ({:?})",
            report.cds,
            report.cds_refusal
        );
        assert!(
            report.cds_refusal.is_none(),
            "{provenance:?}: {:?}",
            report.cds_refusal
        );
        assert!(
            rendered.contains("SMD/CDS dG_cds"),
            "{provenance:?}: the rendered report does not show the CDS line:\n{rendered}"
        );
    }
}

/// The two parameter sets produce DIFFERENT restoring energies on the same
/// molecule — the measurement that makes the provenance distinction real
/// rather than a label.
///
/// REPORTED, NOT GATED: the values themselves. Only their difference is
/// asserted to be non-zero.
#[test]
fn the_two_parameter_sets_give_different_answers() {
    let model = water_model();
    let (numbers, positions, charges) = water();
    let evaluate = |provenance| {
        non_electrostatic_free_energy(
            PARAMETERS,
            &model,
            &positions,
            &numbers,
            GRID,
            &charges,
            "water",
            provenance,
            DEFAULT_TEMPERATURE,
        )
        .unwrap()
        .cosmors
        .restoring
    };
    let gtb = evaluate(ParameterProvenance::Gtb);
    let xtb = evaluate(ParameterProvenance::Xtb);
    println!("REPORTED (not gated): dG_res gtb = {gtb:.8} Eh, xtb = {xtb:.8} Eh");
    assert!(
        (gtb - xtb).abs() > 1.0e-6,
        "the two sets agree to {:e} Eh -- one of them is not being read",
        (gtb - xtb).abs()
    );
}

/// A solvent outside the shipped database is a named refusal listing where the
/// database lives, not a panic.
#[test]
fn an_unknown_solvent_is_refused_by_name() {
    let model = water_model();
    let (numbers, positions, charges) = water();
    let outcome = non_electrostatic_free_energy(
        PARAMETERS,
        &model,
        &positions,
        &numbers,
        GRID,
        &charges,
        "liquid-unobtainium",
        ParameterProvenance::Gtb,
        DEFAULT_TEMPERATURE,
    );
    let message = outcome.unwrap_err().to_string();
    assert!(message.contains("unknown solvent"), "{message}");
    assert!(message.contains("solvents.tsv"), "{message}");
}

/// A non-aqueous solvent still gets the restoring term (its σ-surface and both
/// parameter sets exist) while the CDS term refuses by name — the asymmetry
/// between the two halves, pinned so it cannot quietly change.
#[test]
fn a_non_aqueous_solvent_gets_the_restoring_term_but_not_the_cds_term() {
    let model = water_model();
    let (numbers, positions, charges) = water();
    let report = non_electrostatic_free_energy(
        PARAMETERS,
        &model,
        &positions,
        &numbers,
        GRID,
        &charges,
        "benzene",
        ParameterProvenance::Gtb,
        DEFAULT_TEMPERATURE,
    )
    .unwrap();
    assert!(report.cosmors.restoring.is_finite());
    assert!(report.cosmors.convergence.converged);
    assert!(report.cds.is_none());
    assert!(
        report
            .cds_refusal
            .as_deref()
            .is_some_and(|reason| reason.contains("descriptors")),
        "{:?}",
        report.cds_refusal
    );
    println!(
        "REPORTED (not gated): benzene dG_res = {:.8} Eh, partial total = {:.8} Eh",
        report.cosmors.restoring,
        report.total()
    );
}

// ---------------------------------------------------------------------------
// Geometry derivatives (the restoring term is differentiable in closed form)
// ---------------------------------------------------------------------------

/// The solvent-side inputs plus a context over the water fixture.
fn restoring_setup() -> (
    RestoringInputs,
    std::sync::Arc<AlpbModel>,
    Vec<u8>,
    Vec<[f64; 3]>,
    Vec<f64>,
) {
    let inputs = RestoringInputs::load(
        data_directory(PARAMETERS),
        "water",
        ParameterProvenance::Gtb,
        DEFAULT_TEMPERATURE,
    )
    .expect("solvent side loads");
    let model = water_model();
    let (numbers, positions, charges) = water();
    (inputs, model, numbers, positions, charges)
}

fn context<'a>(
    inputs: &'a RestoringInputs,
    model: &'a AlpbModel,
    numbers: &'a [u8],
    charges: &'a [f64],
) -> RestoringContext<'a> {
    RestoringContext {
        model,
        atomic_numbers: numbers,
        charges,
        grid_size: GRID,
        parameters: &inputs.parameters,
        solvent: &inputs.solvent,
        solvent_potential: &inputs.solvent_potential,
        temperature: DEFAULT_TEMPERATURE,
    }
}

/// The central difference of the energy along one coordinate.
fn energy_difference(
    context: &RestoringContext<'_>,
    positions: &[[f64; 3]],
    coordinate: usize,
    step: f64,
) -> f64 {
    let mut plus = positions.to_vec();
    let mut minus = positions.to_vec();
    plus[coordinate / 3][coordinate % 3] += step;
    minus[coordinate / 3][coordinate % 3] -= step;
    let a = energy_at(context, &plus).expect("energy at +h");
    let b = energy_at(context, &minus).expect("energy at -h");
    (a - b) / (2.0 * step)
}

/// HARD gate: the Jet gradient is the derivative of the energy the same code
/// path returns, and the disagreement converges at the second order a central
/// difference has.
///
/// The Richardson arbitration is the point, not the raw number: a ratio near 4
/// says the remaining gap IS the difference formula truncation, which is what
/// distinguishes a correct analytic derivative from one that merely sits close.
#[test]
fn the_restoring_gradient_is_the_derivative_of_the_restoring_energy() {
    let (inputs, model, numbers, positions, charges) = restoring_setup();
    let context = context(&inputs, &model, &numbers, &charges);
    let analytic = geometry_gradient_at(&context, &positions).expect("analytic gradient");

    // A coordinate the fixture actually moves along: the oxygen z and one
    // hydrogen y, so the gate is not read off a symmetry zero.
    for coordinate in [2usize, 4] {
        let atom = coordinate / 3;
        let axis = coordinate % 3;
        let reference = analytic[atom][axis];
        assert!(
            reference.abs() > 1.0e-9,
            "coordinate {coordinate} has a vanishing analytic gradient ({reference:.3e}), so the \
             gate would pass on any implementation"
        );
        let coarse = energy_difference(&context, &positions, coordinate, 4.0e-3);
        let medium = energy_difference(&context, &positions, coordinate, 2.0e-3);
        let fine = energy_difference(&context, &positions, coordinate, 1.0e-3);
        let first = (coarse - reference).abs();
        let second = (medium - reference).abs();
        let third = (fine - reference).abs();
        let ratio_a = first / second;
        let ratio_b = second / third;
        println!(
            "coordinate {coordinate}: analytic {reference:.6e}, |Delta| {first:.3e} -> \
             {second:.3e} -> {third:.3e}, ratios {ratio_a:.3} / {ratio_b:.3}"
        );
        assert!(
            (3.5..=4.5).contains(&ratio_a) && (3.5..=4.5).contains(&ratio_b),
            "the difference does not converge at second order (ratios {ratio_a:.3}, \
             {ratio_b:.3}); the analytic gradient and the differenced energy are not the same \
             derivative"
        );
    }
}

/// HARD gate: the Jet Hessian is the derivative of the Jet gradient, arbitrated
/// the same way.
#[test]
fn the_restoring_hessian_is_the_derivative_of_the_restoring_gradient() {
    let (inputs, model, numbers, positions, charges) = restoring_setup();
    let context = context(&inputs, &model, &numbers, &charges);
    let hessian = geometry_hessian_at(&context, &positions).expect("analytic Hessian");

    let coordinate = 2usize;
    let row = |step: f64| -> Vec<f64> {
        let mut plus = positions.clone();
        let mut minus = positions.clone();
        plus[coordinate / 3][coordinate % 3] += step;
        minus[coordinate / 3][coordinate % 3] -= step;
        let a = geometry_gradient_at(&context, &plus).expect("gradient at +h");
        let b = geometry_gradient_at(&context, &minus).expect("gradient at -h");
        (0..positions.len() * 3)
            .map(|index| (a[index / 3][index % 3] - b[index / 3][index % 3]) / (2.0 * step))
            .collect()
    };

    let reference = &hessian[coordinate];
    let scale = reference
        .iter()
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    assert!(
        scale > 1.0e-8,
        "the Hessian row is numerically zero ({scale:.3e}); the gate would be vacuous"
    );
    let coarse = row(4.0e-3);
    let fine = row(2.0e-3);
    let worst_coarse = coarse
        .iter()
        .zip(reference.iter())
        .fold(0.0f64, |acc, (a, b)| acc.max((a - b).abs()));
    let worst_fine = fine
        .iter()
        .zip(reference.iter())
        .fold(0.0f64, |acc, (a, b)| acc.max((a - b).abs()));
    let ratio = worst_coarse / worst_fine;
    println!(
        "Hessian row {coordinate}: scale {scale:.3e}, worst |Delta| {worst_coarse:.3e} -> \
         {worst_fine:.3e}, ratio {ratio:.3}"
    );
    assert!(
        (3.5..=4.5).contains(&ratio),
        "the Hessian row does not converge at second order (ratio {ratio:.3})"
    );
}

/// HARD gate: the Hessian comes out symmetric WITHOUT being symmetrized.
///
/// The driver writes the `a x b` and `b x a` entries from one evaluation, so
/// this measures the assembly rather than the arithmetic — a transposed block
/// or a mis-read multi-index shows up here and nowhere else.
#[test]
fn the_restoring_hessian_is_symmetric_without_symmetrization() {
    let (inputs, model, numbers, positions, charges) = restoring_setup();
    let context = context(&inputs, &model, &numbers, &charges);
    let hessian = geometry_hessian_at(&context, &positions).expect("analytic Hessian");
    let n = positions.len() * 3;
    let scale = hessian
        .iter()
        .flatten()
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    let mut worst = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            worst = worst.max((hessian[i][j] - hessian[j][i]).abs());
        }
    }
    println!("Hessian asymmetry {worst:.3e} on a scale of {scale:.3e}");
    assert!(scale > 1.0e-8, "the Hessian is numerically zero");
    assert!(
        worst <= 1.0e-10 * scale.max(1.0),
        "the Hessian is not symmetric ({worst:.3e} on {scale:.3e})"
    );
}

/// HARD gate: the smoothed pair energy converges to the sharp reference one as
/// the hinge narrows.
///
/// The smoothing MOVES the energy away from the transcription by construction,
/// so the honest statement is not that it agrees but that it converges, and
/// this measures the size of the move at the shipped width.
#[test]
fn the_smoothing_recovers_the_sharp_pair_energy() {
    let inputs = RestoringInputs::load(
        data_directory(PARAMETERS),
        "water",
        ParameterProvenance::Gtb,
        DEFAULT_TEMPERATURE,
    )
    .expect("solvent side loads");
    let parameters = &inputs.parameters;
    // Densities straddling the hydrogen-bond threshold, where the hinges fire.
    let threshold = parameters.shb.abs();
    let probes = [
        (threshold * 1.5, 0.0, -threshold * 1.5, 0.0),
        (threshold * 0.5, 0.01, -threshold * 0.5, -0.01),
        (0.0, 0.0, 0.0, 0.0),
    ];
    let mut worst = 0.0f64;
    for (a, ta, b, tb) in probes {
        let sharp = interaction_energy(parameters, a, ta, b, tb);
        let smooth = interaction_energy_smooth(parameters, a, ta, b, tb);
        let delta = (smooth - sharp).abs();
        println!(
            "pair ({a:.4e}, {b:.4e}): sharp {sharp:.6e}, smooth {smooth:.6e}, |Delta| {delta:.3e}"
        );
        worst = worst.max(delta);
    }
    // The bound the module documents: chb * w^2 / 4 at the hinge, with w the
    // hinge width. Asserting the DOCUMENTED bound rather than the observed
    // number is what makes this a gate and not a snapshot.
    //
    // The `/ 4` was MISSING from the code while this comment
    // claimed it and justified the design on it, so the gate accepted 4x the
    // bound it said it was asserting. `solvation::cosmors` documents
    // `chb*w^2/4` too ("the move is bounded by chb*w^2/4 per segment pair at
    // the hinge"), so the code was the odd one out of three statements, and
    // comment and code disagreed whichever number is right (compliance audit
    //).
    let width = threshold * gxtb_rs::solvation::cosmors::HB_SMOOTHING_FRACTION;
    let bound = parameters.chb.abs() * width * width / 4.0;
    // NON-VACUITY. One of the three probes is (0, 0, 0, 0), for which sharp
    // and smooth are trivially the same value and `delta` is exactly 0; with
    // no check that ANY probe moved, an implementation whose smoothing did
    // nothing at all would satisfy the bound above perfectly.
    assert!(
        worst > 0.0,
        "no probe moved at all (worst |Delta| = {worst:.3e}): the hinges never fired, so \
         the bound below is satisfied by a smoothing that does nothing"
    );
    assert!(
        worst <= bound.max(1.0e-12),
        "the smoothing moves the pair energy by {worst:.3e}, beyond the documented bound \
         {bound:.3e} (= chb * w^2 / 4)"
    );
}
