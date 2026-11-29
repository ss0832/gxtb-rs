// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Molecular multipoles (design §16.2): molecular multipoles to arbitrary order and their
//! coordinate derivative — property-list items 43, 44, 45, 46, 47, 49.
//!
//! The gates are the ones the design notes name: `n = 1` reproducing the crate's own
//! dipole, the traceless form being traceless, translational covariance (with
//! the charge-neutral case invariant as the trivial half and the CHARGED case
//! as the half that can fail), and item 49 against a coordinate finite
//! difference under Richardson arbitration — the ratio
//! `(D_h − D_{h/2})/(D_{h/2} − D_{h/4})` must land in `[3.5, 4.5]` or the
//! comparison is REJECTED rather than passed loosely (design §15(b)).

use gxtb_rs::multipole::{
    AoMomentIntegrals, CartesianTensor, MAX_MULTIPOLE_RANK, MultipoleConvention, ao_moment_integrals,
    cartesian_moment_powers, cumulative_multipole_traceless, molecular_multipole,
    molecular_multipole_gradient, molecular_multipole_series,
};
use gxtb_rs::{
    CoordinateUnit, GeneratedScfOptions, GxtbCalculator, GxtbError, Molecule, ParameterStore,
};

/// The centre-of-mass origin (`multipole::center_of_mass`), which is what the
/// CLI block is referred to.
///
/// Two claims, because only the second one can fail for a subtle reason:
///
/// (a) it follows a rigid translation exactly (a mass-weighted mean is affine);
/// (b) referred to it, EVERY component of the H2 octupole vanishes. That is
///     forced by the inversion centre of a homonuclear diatomic, and it is the
///     claim that the old origin-at-zero block could not make: displace the
///     same molecule along z and its printed octupole grew as `3 d Q + ...`.
///
/// "Vanishes" is measured, not assumed: the density route sums `Z_A (R_A-O)`
/// against `Tr(P X)`, and the two halves cancel in floating point, not in
/// exact arithmetic. The bound below is the size of that cancellation on a
/// tensor whose own scale is the quadrupole, several units.
#[test]
fn the_centre_of_mass_origin_kills_the_octupole_of_a_symmetric_diatomic() {
    let calculator = calculator();
    let options = energy_options();
    let bond = 1.4_f64; // bohr, close enough to the H2 minimum for a real density
    let build = |shift: f64| {
        Molecule::new(
            vec![
                gxtb_rs::molecule::Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.5 * bond + shift],
                },
                gxtb_rs::molecule::Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, -0.5 * bond + shift],
                },
            ],
            0,
        )
        .expect("H2")
    };

    // (a) affine in the coordinates.
    let shift = 3.25_f64;
    let centre = gxtb_rs::multipole::center_of_mass(&build(0.0)).expect("centre");
    let moved = gxtb_rs::multipole::center_of_mass(&build(shift)).expect("centre");
    assert!(
        centre.iter().all(|c| c.abs() <= 1.0e-14),
        "the symmetric placement has its centre of mass at the origin, got {centre:?}"
    );
    for axis in 0..3 {
        let expected = centre[axis] + if axis == 2 { shift } else { 0.0 };
        assert!(
            (moved[axis] - expected).abs() <= 1.0e-13,
            "centre of mass is not affine on axis {axis}: {} vs {expected}",
            moved[axis]
        );
    }

    // (b) the octupole about that origin, for both placements.
    for (label, molecule) in [("centred", build(0.0)), ("shifted", build(shift))] {
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("H2 SCF");
        let origin = gxtb_rs::multipole::center_of_mass(&molecule).expect("centre");
        let quadrupole = molecular_multipole(&generated, 2, MultipoleConvention::Cartesian, origin)
            .expect("quadrupole");
        let octupole = molecular_multipole(&generated, 3, MultipoleConvention::Cartesian, origin)
            .expect("octupole");
        let scale = quadrupole
            .tensor
            .data()
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        let worst = octupole
            .tensor
            .data()
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        eprintln!(
            "H2 ({label}): |Q|_max {scale:.6e}, worst |octupole component| {worst:.3e} \
             (relative {:.3e})",
            worst / scale
        );
        assert!(
            scale > 0.5,
            "{label}: vacuous gate, the quadrupole itself is {scale:.3e}"
        );
        assert!(
            worst <= 1.0e-10,
            "{label}: the inversion centre forces every octupole component to zero about the \
             centre of mass; worst component {worst:.3e}"
        );
    }
}

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn water() -> Molecule {
    Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water geometry")
}

fn energy_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options
}

/// Richardson arbitration (design §15(b)): the ratio of successive
/// step-halved differences must land in `[3.5, 4.5]` for an `O(h²)` central
/// difference to be a valid reference at all.
fn richardson(label: &str, coarse: f64, medium: f64, fine: f64) -> f64 {
    let ratio = (coarse - medium) / (medium - fine);
    eprintln!(
        "{label}: D_h = {coarse:.12e}, D_h/2 = {medium:.12e}, D_h/4 = {fine:.12e}, ratio = {ratio:.4}"
    );
    assert!(
        (3.5..=4.5).contains(&ratio),
        "{label}: Richardson ratio {ratio:.4} is outside [3.5, 4.5]; the finite difference is not \
         in its asymptotic regime, so the comparison is REJECTED, not passed loosely"
    );
    // The Richardson extrapolant, which is the number worth comparing against.
    fine + (fine - medium) / 3.0
}

// ---------------------------------------------------------------------------
// Items 43/44 — the AO moment integrals
// ---------------------------------------------------------------------------

/// Items 43/44: the returned AO moment matrices reproduce the crate's own
/// dipole matrices at rank 1 and satisfy the origin-shift identity
/// `X^{(1)}(O) = X^{(1)}(0) − O S`.
#[test]
fn the_ao_moment_integrals_are_the_dipole_matrices_at_rank_one() {
    let calculator = calculator();
    let state = calculator
        .generate_scf_state(&water(), energy_options())
        .expect("water SCF");

    let rank0 = ao_moment_integrals(&state.scc_potential, [0.0; 3], &[[0, 0, 0]]).expect("rank 0");
    let overlap = state
        .electronic_state
        .overlap
        .as_ref()
        .expect("overlap")
        .clone();
    // The production `S` is the raw overlap plus the SCF's diagonal
    // regularizer `overlap_diagonal_shift · I` (1e-8 by default); the rank-0
    // MOMENT is the raw overlap. So the identity is `X^(0) = S − shift·I`,
    // exactly — and the first version of this test, which asserted
    // `X^(0) = S` to 1e-14, failed by precisely 1.000e-8 on water. That
    // number is the regularizer, not an integral error, and the assert below
    // says so by naming it.
    let shift = energy_options().overlap_diagonal_shift;
    assert!(
        shift > 0.0,
        "the fixture must exercise a non-zero regularizer"
    );
    let mut unshifted = overlap.clone();
    for i in 0..unshifted.nrows() {
        unshifted[(i, i)] -= shift;
    }
    let residual = rank0.matrices[0].sub(&unshifted).expect("shapes").max_abs();
    let against_shifted = rank0.matrices[0].sub(&overlap).expect("shapes").max_abs();
    eprintln!(
        "molecular multipoles item 43: max |X^(0) - (S - shift·I)| = {residual:.3e}; against the production S \
         it is {against_shifted:.3e} (= the {shift:.1e} regularizer)"
    );
    assert!(
        residual < 1.0e-14,
        "the rank-0 moment must BE the raw overlap: {residual:.3e}"
    );
    assert!(
        (against_shifted - shift).abs() < 1.0e-14,
        "the only difference from the production S must be the diagonal shift: \
         {against_shifted:.3e} vs {shift:.3e}"
    );

    let powers = cartesian_moment_powers(1);
    assert_eq!(powers, vec![[1, 0, 0], [0, 1, 0], [0, 0, 1]]);
    let origin = [0.7, -0.3, 1.1];
    let at_zero = ao_moment_integrals(&state.scc_potential, [0.0; 3], &powers).expect("rank 1");
    let shifted = ao_moment_integrals(&state.scc_potential, origin, &powers).expect("rank 1");
    let mut worst = 0.0_f64;
    let mut magnitude = 0.0_f64;
    // The identity `X^(1)(O) = X^(1)(0) − O·S` holds with the RAW overlap —
    // the same `unshifted` matrix the rank-0 gate above pinned — because both
    // sides are moments of the same basis functions. With the production `S`
    // it fails by exactly `shift · |O|` on the diagonal, which is what the
    // first version of this assert measured (line 118).
    for axis in 0..3 {
        let expected = at_zero.matrices[axis]
            .sub(&unshifted.scaled(origin[axis]))
            .expect("shapes");
        worst = worst.max(
            shifted.matrices[axis]
                .sub(&expected)
                .expect("shapes")
                .max_abs(),
        );
        magnitude = magnitude.max(at_zero.matrices[axis].max_abs());
    }
    eprintln!(
        "molecular multipoles item 44: origin-shift residual {worst:.3e} on a family of size {magnitude:.3e}"
    );
    assert!(worst < 1.0e-12, "origin-shift identity: {worst:.3e}");
    // Non-vacuity: a family of all-zero moment matrices satisfies both gates.
    assert!(magnitude > 1.0e-2, "the moment matrices are vacuously zero");

    // The self-describing accessor really finds a power.
    let integrals: AoMomentIntegrals = at_zero;
    assert!(integrals.matrix_for([0, 1, 0]).is_some());
    assert!(integrals.matrix_for([2, 0, 0]).is_none());
}

// ---------------------------------------------------------------------------
// Items 45/46/47 — the molecular multipole
// ---------------------------------------------------------------------------

/// Item 45 at `n = 1`: the CUMULATIVE route must reproduce the crate's own
/// dipole BIT FOR BIT (it is the same object, assembled in the same order),
/// and the DENSITY route must reproduce it to floating point.
#[test]
fn rank_one_reproduces_the_existing_dipole() {
    let calculator = calculator();
    let molecule = water();
    let (result, state) = calculator
        .calculate_with_generated_state(&molecule, energy_options())
        .expect("water single point");

    // Water is molecular; a cell has no length-gauge dipole at all (see
    // `CalculationResult::dipole`), which is why this is an `expect` and not
    // an index.
    let crate_dipole = result
        .dipole
        .expect("water is molecular, so it has a length-gauge dipole");
    let cumulative =
        cumulative_multipole_traceless(&state, 1, MultipoleConvention::Cartesian).expect("rank 1");
    for axis in 0..3 {
        let got = cumulative.component(&[axis]).expect("component");
        assert_eq!(
            got.to_bits(),
            crate_dipole[axis].to_bits(),
            "axis {axis}: cumulative route {got} is not BIT identical to the crate dipole {}",
            crate_dipole[axis]
        );
    }

    let density_route =
        molecular_multipole(&state, 1, MultipoleConvention::Cartesian, [0.0; 3]).expect("rank 1");
    let mut worst = 0.0_f64;
    for axis in 0..3 {
        worst = worst.max(
            (density_route.tensor.component(&[axis]).expect("component") - crate_dipole[axis])
                .abs(),
        );
    }
    let magnitude = crate_dipole
        .iter()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    eprintln!(
        "molecular multipoles item 45 (n=1): density route vs crate dipole, max |Δ| = {worst:.3e} on |μ| ~ \
         {magnitude:.4} (dipole {:?})",
        crate_dipole
    );
    // The two routes are taken in DIFFERENT metrics: this one in the raw
    // overlap, the production dipole in the SCF's regularized `S = S_raw +
    // shift·I`. They therefore differ by the leaked electron count times the
    // atomic positions, `≤ leak × max|R_A|` — a bound DERIVED from a number
    // the result reports, not a tolerance chosen to pass. Measured on water:
    // 7.25e-9 against a bound of ~8e-8.
    let bound = density_route.metric_regularizer_leak.abs()
        * water()
            .atoms()
            .iter()
            .flat_map(|atom| atom.position.iter().map(|c| c.abs()))
            .fold(0.0_f64, f64::max);
    eprintln!(
        "molecular multipoles item 45 (n=1): regularizer leak {:.3e} e, derived bound {bound:.3e}",
        density_route.metric_regularizer_leak
    );
    assert!(
        density_route.metric_regularizer_leak.abs() > 1.0e-10,
        "the fixture's regularizer leak is negligible ({:.3e}); the bound below would then be \
         vacuous and this comparison would not be testing the metric separation",
        density_route.metric_regularizer_leak
    );
    assert!(
        worst <= bound,
        "the density route `Σ Z R − Tr(P X)` and the production dipole disagree by {worst:.3e}, \
         more than the regularizer leak can account for ({bound:.3e}); the AES partition or the \
         effective nuclear charge is wrong"
    );
    // Non-vacuity: water's dipole is ~0.81 a.u., so the agreement means something.
    assert!(magnitude > 0.5, "vacuous dipole {magnitude}");
    // All three conventions coincide at rank 1.
    for convention in [
        MultipoleConvention::Detraced,
        MultipoleConvention::Buckingham,
    ] {
        let other = molecular_multipole(&state, 1, convention, [0.0; 3]).expect("rank 1");
        assert!(
            other
                .tensor
                .max_difference(&density_route.tensor)
                .expect("rank")
                < 1.0e-15,
            "the conventions must coincide at rank 1 ({convention:?})"
        );
    }
}

/// Items 45/46/47: the traceless forms are traceless to 1e-14 at every rank,
/// the raw form is NOT (that is the non-vacuity), and the Buckingham form is
/// the documented multiple of the detraced one.
#[test]
fn the_traceless_forms_are_traceless_and_the_raw_form_is_not() {
    let calculator = calculator();
    let state = calculator
        .generate_scf_state(&water(), energy_options())
        .expect("water SCF");

    for order in 2..=4usize {
        let raw = molecular_multipole(&state, order, MultipoleConvention::Cartesian, [0.0; 3])
            .expect("raw");
        let detraced = molecular_multipole(&state, order, MultipoleConvention::Detraced, [0.0; 3])
            .expect("detraced");
        let buckingham =
            molecular_multipole(&state, order, MultipoleConvention::Buckingham, [0.0; 3])
                .expect("buckingham");

        let scale = raw.tensor.max_abs().max(1.0);
        eprintln!(
            "molecular multipoles rank {order}: |raw| = {:.4e}, raw trace = {:.3e}, detraced trace = {:.3e}, \
             buckingham trace = {:.3e}, symmetry = {:.3e}",
            raw.tensor.max_abs(),
            raw.tensor.trace_deviation(),
            detraced.tensor.trace_deviation(),
            buckingham.tensor.trace_deviation(),
            raw.symmetry_deviation
        );
        assert!(
            detraced.tensor.trace_deviation() <= 1.0e-14 * scale,
            "rank {order}: the detraced form has trace {:.3e}",
            detraced.tensor.trace_deviation()
        );
        assert!(
            buckingham.tensor.trace_deviation() <= 1.0e-14 * scale,
            "rank {order}: the Buckingham form has trace {:.3e}",
            buckingham.tensor.trace_deviation()
        );
        // Non-vacuity 1: the raw form really carries a trace, so "traceless"
        // is a statement about the projection and not about a zero tensor.
        assert!(
            raw.tensor.trace_deviation() > 1.0e-3 * scale,
            "rank {order}: the raw trace is {:.3e}, so the detrace gate is vacuous",
            raw.tensor.trace_deviation()
        );
        // Non-vacuity 2: the tensors themselves are not zero.
        assert!(
            buckingham.tensor.max_abs() > 1.0e-3,
            "rank {order} is vacuous"
        );
        // The permutation symmetry is measured, never imposed.
        assert!(
            raw.symmetry_deviation <= 1.0e-12 * scale,
            "rank {order}: permutation-symmetry residual {:.3e}",
            raw.symmetry_deviation
        );
        // The documented factor between the two traceless forms.
        let factor = match order {
            2 => 1.5,
            3 => 2.5,
            4 => 105.0 / 24.0,
            _ => unreachable!(),
        };
        let mut scaled = detraced.tensor.clone();
        let zero = CartesianTensor::zeros(order);
        scaled.add_scaled_assign(&zero, 1.0).expect("rank");
        let mut difference = buckingham.tensor.clone();
        difference
            .add_scaled_assign(&detraced.tensor, -factor)
            .expect("rank");
        assert!(
            difference.max_abs() <= 1.0e-12 * scale,
            "rank {order}: Buckingham is not {factor} x detraced ({:.3e})",
            difference.max_abs()
        );
    }
}

/// Translational covariance (design §16.2). Moving the ORIGIN by `δ` is the same
/// as translating the molecule by `−δ`, so the transform law is testable from
/// one SCF:
///
/// `M^{(1)}(O+δ) = M^{(1)}(O) − q δ` and
/// `M^{(2)}(O+δ) = M^{(2)}(O) − δ⊗M^{(1)} − M^{(1)}⊗δ + q δ⊗δ`.
///
/// The neutral case makes the rank-1 law an INVARIANCE, which is the trivial
/// half; the CHARGED case is what can fail, so the water cation runs too.
#[test]
fn the_multipoles_transform_correctly_under_a_rigid_shift() {
    let calculator = calculator();
    let options = energy_options();
    let delta = [0.73, -0.31, 1.17];

    for (label, molecule, expected_charge) in [
        ("water (neutral)", water(), 0.0),
        (
            "water cation (+1)",
            Molecule::with_charge_and_multiplicity(water().atoms().to_vec(), 1, 2)
                .expect("water cation"),
            1.0,
        ),
    ] {
        let state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let dipole =
            molecular_multipole(&state, 1, MultipoleConvention::Cartesian, [0.0; 3]).expect("n=1");
        let shifted_dipole =
            molecular_multipole(&state, 1, MultipoleConvention::Cartesian, delta).expect("n=1");
        eprintln!(
            "molecular multipoles covariance {label}: net charge = {:.6} (expected {expected_charge})",
            dipole.net_charge
        );
        // `net_charge` is taken in the RAW metric so that the covariance
        // identity below is exact. In that metric a neutral molecule carries
        // exactly the regularizer leak (`Tr(P X^(0)) = N − leak`), so the
        // right statement is "the deviation from the nominal charge IS the
        // reported leak", not "the deviation is below 1e-8" — on water the
        // leak is 6.8e-8, and the hard-coded bound was measuring the metric,
        // not the physics.
        // Exactly: `net − nominal = leak + (N_nominal − Tr(P·S))`. The second
        // term is the SCF's own electron-count residual against the
        // production metric — zero only to the SCF tolerance (measured 5e-11
        // at the defaults this fixture runs at), which is why an equality to
        // the leak ALONE failed by that much. Computing the residual and
        // asserting the identity keeps the statement exact instead of
        // absorbing an SCF floor into a tolerance.
        let deviation = dipole.net_charge - expected_charge;
        let electronic = &state.electronic_state;
        let mulliken_electrons: f64 = gxtb_rs::scf::mulliken_ao_populations(
            electronic.density.as_ref().expect("density"),
            electronic.overlap.as_ref().expect("overlap"),
        )
        .expect("Mulliken")
        .iter()
        .sum();
        // Second correction: the residual is NOT an SCF floor.
        // `Tr(P·S)` equals the electron count to machine precision, because
        // `P` is built from orbitals orthonormal against that same `S`. The
        // 5e-11 that remained is `Σ Z_ref − N`: the model's REFERENCE valence
        // populations, read from the parameter tables, sum to 7.99999999995
        // for neutral water rather than 8. That is a property of the
        // parameter set — item 21 of the exposing existing quantities report exposes it — and it
        // enters `net_charge` through the effective nuclear charges. So the
        // exact identity is `net − nominal = leak + (Σ Z_ref − q − Tr(P·S))`.
        let report = gxtb_rs::calculator::properties::electronic_structure_report(&state, &options)
            .expect("electronic structure");
        let reference_rounding = report.reference_valence_electrons
            - f64::from(report.molecular_charge)
            - mulliken_electrons;
        let identity_defect =
            (deviation - (dipole.metric_regularizer_leak + reference_rounding)).abs();
        eprintln!(
            "molecular multipoles covariance {label}: net − nominal = {deviation:.3e} = leak {:.3e} + reference \
             rounding (Σ Z_ref − q − Tr(PS)) {reference_rounding:.3e} (identity defect \
             {identity_defect:.3e})",
            dipole.metric_regularizer_leak
        );
        assert!(
            identity_defect < 1.0e-13,
            "{label}: net − nominal ({deviation:.3e}) is not leak + reference rounding ({:.3e} + \
             {reference_rounding:.3e})",
            dipole.metric_regularizer_leak
        );

        let mut worst = 0.0_f64;
        for axis in 0..3 {
            let predicted = dipole.tensor.component(&[axis]).expect("component")
                - dipole.net_charge * delta[axis];
            worst =
                worst.max((shifted_dipole.tensor.component(&[axis]).expect("c") - predicted).abs());
        }
        eprintln!("molecular multipoles covariance {label} rank 1: residual {worst:.3e}");
        assert!(worst < 1.0e-10, "{label}: rank-1 covariance {worst:.3e}");

        let quadrupole =
            molecular_multipole(&state, 2, MultipoleConvention::Cartesian, [0.0; 3]).expect("n=2");
        let shifted_quadrupole =
            molecular_multipole(&state, 2, MultipoleConvention::Cartesian, delta).expect("n=2");
        let mut worst = 0.0_f64;
        let mut moved = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                let base = quadrupole.tensor.component(&[a, b]).expect("c");
                let predicted = base
                    - delta[a] * dipole.tensor.component(&[b]).expect("c")
                    - dipole.tensor.component(&[a]).expect("c") * delta[b]
                    + dipole.net_charge * delta[a] * delta[b];
                let got = shifted_quadrupole.tensor.component(&[a, b]).expect("c");
                worst = worst.max((got - predicted).abs());
                moved = moved.max((got - base).abs());
            }
        }
        eprintln!(
            "molecular multipoles covariance {label} rank 2: residual {worst:.3e}, the shift MOVED the tensor by \
             {moved:.3e}"
        );
        assert!(worst < 1.0e-10, "{label}: rank-2 covariance {worst:.3e}");
        // Non-vacuity: a moment that did not move under the shift would satisfy
        // the law with any transform term.
        assert!(
            moved > 1.0e-2,
            "{label}: the origin shift barely moved the quadrupole ({moved:.3e})"
        );
    }
}

/// The two routes must agree on the traceless rank-2 moment. This is the gate
/// that catches a partition, gauge or sign error in the AES atomic multipoles:
/// the density route never sees them, and the cumulative route is nothing but
/// them.
#[test]
fn the_density_and_cumulative_routes_agree_on_the_traceless_quadrupole() {
    let calculator = calculator();
    let state = calculator
        .generate_scf_state(&water(), energy_options())
        .expect("water SCF");

    for convention in [
        MultipoleConvention::Detraced,
        MultipoleConvention::Buckingham,
    ] {
        let density = molecular_multipole(&state, 2, convention, [0.0; 3]).expect("density route");
        let cumulative = cumulative_multipole_traceless(&state, 2, convention).expect("AES route");
        let residual = density
            .tensor
            .max_difference(&cumulative)
            .expect("same rank");
        eprintln!(
            "molecular multipoles cross route {convention:?}: max |Δ| = {residual:.3e} on |Θ| ~ {:.4e}",
            density.tensor.max_abs()
        );
        // Different metrics again (raw here, the regularized `S` in the
        // Mulliken/AES route). The bound below is DERIVED, in two steps — the
        // second of which is what the factor 4 is for, and which an earlier
        // version of this comment omitted:
        //
        // (1) Only the CHARGE differs between the routes. The AES atomic
        //     dipole and quadrupole come from moment integrals taken directly
        //     about `R_A` (`integrals/aes_build.rs` builds `⟨μ|(r−o)^n|ν⟩` at
        //     the shifted origin, never as `X^(n) − R_A·S`), so they never see
        //     the regularizer; only `generated.atomic_charges`, partitioned
        //     against `S = S_raw + shift·I`, does. The per-atom leak is
        //     `δ_A = shift·Σ_{μ∈A} P_μμ`, which is NON-NEGATIVE (`P` is
        //     positive semidefinite, so its diagonal is) and sums to exactly
        //     the reported `leak`. That non-negativity is what makes this a
        //     bound rather than a plausible number:
        //         max_ab |ΔM^(2)_ab| = |Σ_A δ_A R_Aa R_Ab| ≤ leak · extent².
        //
        // (2) The comparison is on the DETRACED forms, and the detrace
        //     AMPLIFIES. Buckingham is `3/2 M − ½ tr(M) I`, and
        //     `|tr ΔM| = |Σ_A δ_A |R_A|²| ≤ 3·leak·extent²`, so
        //         max |ΔΘ_Buckingham| ≤ (3/2 + 3/2)·leak·extent² = 3·leak·extent²,
        //     and Detraced = (2!/3!!)·Buckingham = ⅔ of that, i.e. 2.
        //
        // So 4 covers both conventions with margin. The raw-tensor bound of
        // step (1) ALONE (factor 1) would not cover Buckingham — do not
        // "tighten" this to `leak·extent²` on the strength of step (1).
        let extent = water()
            .atoms()
            .iter()
            .flat_map(|atom| atom.position.iter().map(|c| c.abs()))
            .fold(0.0_f64, f64::max);
        let bound = density.metric_regularizer_leak.abs() * extent * extent * 4.0;
        eprintln!(
            "molecular multipoles cross route {convention:?}: leak {:.3e} e, derived bound {bound:.3e}",
            density.metric_regularizer_leak
        );
        assert!(
            density.metric_regularizer_leak.abs() > 1.0e-10,
            "vacuous regularizer leak {:.3e}",
            density.metric_regularizer_leak
        );
        assert!(
            residual <= bound,
            "{convention:?}: the density route and the AES cumulative route disagree by \
             {residual:.3e}, more than the regularizer leak accounts for ({bound:.3e})"
        );
        assert!(density.tensor.max_abs() > 1.0e-2, "vacuous quadrupole");
    }

    // The raw Cartesian rank-2 form is NOT available from the cumulative route
    // — the stored atomic quadrupole is already traceless — and it says so.
    let refusal = cumulative_multipole_traceless(&state, 2, MultipoleConvention::Cartesian)
        .expect_err("the raw trace is not recoverable");
    assert!(
        matches!(refusal, GxtbError::NotImplemented { .. }),
        "expected a NotImplemented, got {refusal}"
    );
}

// ---------------------------------------------------------------------------
// Item 49 — the coordinate derivative
// ---------------------------------------------------------------------------

/// Item 49 at rank 1: against the crate's own analytic APT, and against a
/// coordinate finite difference of the dipole under Richardson arbitration.
#[test]
fn the_rank_one_gradient_matches_the_apt_and_a_richardson_finite_difference() {
    let calculator = calculator();
    let molecule = water();
    let options = energy_options();

    let gradient = molecular_multipole_gradient(
        &calculator,
        &molecule,
        &options,
        1,
        MultipoleConvention::Cartesian,
        [0.0; 3],
    )
    .expect("dM/dR");
    assert!(gradient.converged, "warnings: {:?}", gradient.warnings);
    assert!(matches!(
        gradient.provenance,
        gxtb_rs::response::perturbation::Provenance::Analytic
    ));

    let apt = gxtb_rs::response::apt::analytic_apt(&calculator, &molecule, &options).expect("APT");
    let mut worst = 0.0_f64;
    let mut magnitude = 0.0_f64;
    for coordinate in 0..3 * molecule.len() {
        for axis in 0..3 {
            let mine = gradient.derivatives[coordinate]
                .component(&[axis])
                .expect("component");
            worst = worst.max((mine - apt[coordinate][axis]).abs());
            magnitude = magnitude.max(apt[coordinate][axis].abs());
        }
    }
    eprintln!(
        "molecular multipoles item 49 (rank 1) vs analytic_apt: max |Δ| = {worst:.3e} on |dμ/dR| ~ {magnitude:.4}"
    );
    assert!(
        worst < 1.0e-12,
        "the rank-1 multipole gradient and the APT disagree by {worst:.3e}"
    );
    assert!(magnitude > 0.1, "vacuous APT");

    // Richardson: one coordinate (the oxygen z), the dipole z component.
    let coordinate = 2usize;
    let axis = 2usize;
    // The displaced SCFs run at the phonon routes' tightened tolerances. At
    // the default ones the dipole carries ~1e-8 of SCF noise, which at
    // h/4 = 2e-3 becomes ~2.5e-6 in the difference quotient — the same size
    // as the O(h²) truncation differences the Richardson ratio is made of.
    // Measured before this change: D_h/2 − D_h/4 flipped sign and the ratio
    // came out −4.90, i.e. the stencil was reading noise, not curvature.
    let mut tight = options.clone();
    tight.scf.energy_tolerance = tight.scf.energy_tolerance.min(1.0e-11);
    tight.scf.density_tolerance = tight.scf.density_tolerance.min(1.0e-9);
    tight.scf.residual_tolerance = tight.scf.residual_tolerance.min(1.0e-9);
    let displaced = |step: f64| -> f64 {
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += step;
        let shifted = Molecule::new(atoms, molecule.total_charge()).expect("geometry");
        let state = calculator
            .generate_scf_state(&shifted, tight.clone())
            .expect("displaced SCF");
        molecular_multipole(&state, 1, MultipoleConvention::Cartesian, [0.0; 3])
            .expect("n=1")
            .tensor
            .component(&[axis])
            .expect("component")
    };
    let central = |h: f64| (displaced(h) - displaced(-h)) / (2.0 * h);
    let h = 8.0e-3;
    let extrapolant = richardson(
        "molecular multipoles item 49 rank 1 Richardson",
        central(h),
        central(h / 2.0),
        central(h / 4.0),
    );
    let analytic = gradient.derivatives[coordinate]
        .component(&[axis])
        .expect("component");
    let error = (analytic - extrapolant).abs();
    eprintln!(
        "molecular multipoles item 49 rank 1: analytic {analytic:.12e} vs Richardson {extrapolant:.12e} \
         (|Δ| = {error:.3e})"
    );
    assert!(
        error < 1.0e-6,
        "rank-1 gradient vs FD: {error:.3e} (analytic {analytic}, FD {extrapolant})"
    );
    assert!(analytic.abs() > 1.0e-2, "vacuous derivative {analytic}");
}

/// Item 49 at rank 2 (Buckingham): against a coordinate finite difference of
/// the traceless quadrupole, under Richardson arbitration.
#[test]
fn the_rank_two_gradient_matches_a_richardson_finite_difference() {
    let calculator = calculator();
    let molecule = water();
    let options = energy_options();

    let gradient = molecular_multipole_gradient(
        &calculator,
        &molecule,
        &options,
        2,
        MultipoleConvention::Buckingham,
        [0.0; 3],
    )
    .expect("dTheta/dR");
    assert!(gradient.converged, "warnings: {:?}", gradient.warnings);

    // Every column of a traceless moment's derivative is itself traceless.
    let worst_trace = gradient
        .derivatives
        .iter()
        .fold(0.0_f64, |acc, tensor| acc.max(tensor.trace_deviation()));
    let magnitude = gradient
        .derivatives
        .iter()
        .fold(0.0_f64, |acc, tensor| acc.max(tensor.max_abs()));
    eprintln!(
        "molecular multipoles item 49 rank 2: max column trace {worst_trace:.3e} on |dΘ/dR| ~ {magnitude:.4}"
    );
    assert!(
        worst_trace <= 1.0e-13 * magnitude.max(1.0),
        "a column of dΘ/dR is not traceless: {worst_trace:.3e}"
    );
    assert!(magnitude > 1.0e-2, "vacuous dΘ/dR");

    let coordinate = 2usize;
    let (a, b) = (2usize, 2usize);
    let displaced = |step: f64| -> f64 {
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += step;
        let shifted = Molecule::new(atoms, molecule.total_charge()).expect("geometry");
        let state = calculator
            .generate_scf_state(&shifted, options.clone())
            .expect("displaced SCF");
        molecular_multipole(&state, 2, MultipoleConvention::Buckingham, [0.0; 3])
            .expect("n=2")
            .tensor
            .component(&[a, b])
            .expect("component")
    };
    let central = |h: f64| (displaced(h) - displaced(-h)) / (2.0 * h);
    let h = 8.0e-3;
    let extrapolant = richardson(
        "molecular multipoles item 49 rank 2 Richardson",
        central(h),
        central(h / 2.0),
        central(h / 4.0),
    );
    let analytic = gradient.derivatives[coordinate]
        .component(&[a, b])
        .expect("component");
    let error = (analytic - extrapolant).abs();
    eprintln!(
        "molecular multipoles item 49 rank 2: analytic {analytic:.12e} vs Richardson {extrapolant:.12e} \
         (|Δ| = {error:.3e})"
    );
    assert!(
        error < 1.0e-5,
        "rank-2 gradient vs FD: {error:.3e} (analytic {analytic}, FD {extrapolant})"
    );
    assert!(analytic.abs() > 1.0e-2, "vacuous derivative {analytic}");
}

/// The scope of item 49 is a TYPED refusal, never a partial number under the
/// full name (design §15(h2)).
#[test]
fn the_unimplemented_multipole_derivatives_are_typed_refusals_naming_their_stage() {
    let calculator = calculator();
    let molecule = water();
    let options = energy_options();

    for (order, convention) in [
        (2usize, MultipoleConvention::Cartesian),
        (3, MultipoleConvention::Buckingham),
        (4, MultipoleConvention::Cartesian),
    ] {
        let error = molecular_multipole_gradient(
            &calculator,
            &molecule,
            &options,
            order,
            convention,
            [0.0; 3],
        )
        .expect_err("must refuse");
        match error {
            GxtbError::NotImplemented { feature, stage } => {
                eprintln!(
                    "molecular multipoles refusal (rank {order}, {convention:?}): [{stage}] {feature}"
                );
                assert!(
                    stage.contains("molecular multipoles"),
                    "the refusal must name its owning stage, got {stage:?}"
                );
                assert!(!feature.is_empty(), "the refusal must say what is missing");
            }
            other => panic!("expected NotImplemented, got {other}"),
        }
    }

    // The VALUE route has no such hole: it is exact at every rank it accepts.
    let state = calculator
        .generate_scf_state(&molecule, options)
        .expect("SCF");
    assert!(molecular_multipole(&state, 5, MultipoleConvention::Buckingham, [0.0; 3]).is_ok());
    let over = molecular_multipole(&state, 9, MultipoleConvention::Cartesian, [0.0; 3])
        .expect_err("above the rank cap");
    assert!(matches!(over, GxtbError::NotImplemented { .. }));
}

/// The one-pass series is BITWISE the per-rank route.
///
/// The CLI prints four ranks. Each `molecular_multipole` call used to run TWO
/// shell-pair passes — its own rank and a redundant rank-0 one for the raw
/// monopole — so four ranks cost eight passes, and the pass is the fixed cost
/// (measured 2231 ms per pass against 80.5 ms per power).
/// `molecular_multipole_series` makes ONE pass over the union of the powers.
///
/// That is only safe if widening the power list does not change any power's
/// value, which is a property of `moment_cgto_multi` and not something to
/// assume: this asserts every component of every rank on the BIT, and a
/// tolerance would hide exactly the drift it is here to catch.
#[test]
fn the_one_pass_multipole_series_is_bitwise_the_per_rank_route() {
    let calculator = calculator();
    let molecule = water();
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    let generated = calculator
        .generate_scf_state(&molecule, options)
        .expect("water SCF");
    let origin = gxtb_rs::multipole::center_of_mass(&molecule).expect("centre");

    let max_rank = 4;
    let series =
        molecular_multipole_series(&generated, max_rank, MultipoleConvention::Cartesian, origin)
            .expect("series");
    assert_eq!(series.len(), max_rank, "one entry per rank from 1");

    let mut compared = 0usize;
    let mut magnitude = 0.0_f64;
    for (index, rank) in (1..=max_rank).enumerate() {
        let single = molecular_multipole(&generated, rank, MultipoleConvention::Cartesian, origin)
            .expect("per-rank");
        let batched = &series[index];
        assert_eq!(
            single.tensor.data().len(),
            batched.tensor.data().len(),
            "rank {rank} tensors differ in shape"
        );
        for (slot, (a, b)) in single
            .tensor
            .data()
            .iter()
            .zip(batched.tensor.data().iter())
            .enumerate()
        {
            magnitude = magnitude.max(a.abs());
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "rank {rank} component {slot}: per-rank {a:.17e} vs one-pass {b:.17e}; the \
                 series must be the SAME arithmetic on the same integrals, so a difference \
                 here is a widened power list changing a power's value"
            );
            compared += 1;
        }
        assert_eq!(
            single.net_charge.to_bits(),
            batched.net_charge.to_bits(),
            "rank {rank}: the raw monopole the covariance is built from must match bitwise"
        );
    }
    assert!(
        magnitude > 1.0e-6,
        "every compared component is ~zero (max {magnitude:.3e}); the bitwise equality above \
         would hold for a route that computed nothing"
    );
    eprintln!(
        "multipole: {compared} components over {max_rank} ranks agree BITWISE between the \
         one-pass series and the per-rank route (max |component| {magnitude:.6e})"
    );
}


#[test]
fn periodic_cells_refuse_molecular_position_moments_even_without_aes() {
    use gxtb_rs::molecule::Atom;
    use gxtb_rs::periodic::Lattice;

    let calc = calculator();
    let lattice = Lattice::new([[10.0, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 12.0]]).unwrap();
    for offset in [0.0, 10.0] {
        let molecule = Molecule::new(
            vec![
                Atom { atomic_number: 1, position: [0.0; 3] },
                Atom { atomic_number: 1, position: [2.0 + offset, 0.0, 0.0] },
            ],
            0,
        )
        .unwrap()
        .with_cell(lattice.clone());
        let mut state = calc.generate_scf_state(&molecule, energy_options()).unwrap();
        for has_aes in [true, false] {
            if !has_aes {
                state.electronic_state.aes_atomic_multipoles = None;
            }
            let charge = cumulative_multipole_traceless(&state, 0, MultipoleConvention::Detraced)
                .unwrap();
            assert_eq!(charge.rank(), 0);
            assert!(charge.data()[0].abs() < 1e-10);
            for rank in [1, 2] {
                for error in [
                    cumulative_multipole_traceless(&state, rank, MultipoleConvention::Detraced)
                        .unwrap_err(),
                    molecular_multipole_series(&state, rank, MultipoleConvention::Cartesian, [0.; 3])
                        .unwrap_err(),
                ] {
                    assert!(matches!(error, GxtbError::InvalidInput(_)));
                    assert!(error.to_string().contains("periodic cell"), "{error}");
                }
            }
        }
    }
}

#[test]
fn charged_high_rank_moments_follow_the_full_binomial_translation() {
    use gxtb_rs::molecule::Atom;

    let molecule = Molecule::with_charge_and_multiplicity(
        vec![
            Atom { atomic_number: 1, position: [0.03, 0.11, -0.01] },
            Atom { atomic_number: 1, position: [1.12, -0.78, 0.70] },
        ],
        1,
        2,
    )
    .unwrap();
    let state = calculator().generate_scf_state(&molecule, energy_options()).unwrap();
    let old = [0.19, -0.35, 0.72];
    let shift = [0.47, -0.31, 0.58];
    let new = std::array::from_fn(|axis| old[axis] + shift[axis]);
    let at = |origin| {
        (0..=4)
            .map(|rank| molecular_multipole(&state, rank, MultipoleConvention::Cartesian, origin).unwrap().tensor)
            .collect::<Vec<_>>()
    };
    let initial = at(old);
    let shifted = at(new);
    let monopole = molecular_multipole(&state, 0, MultipoleConvention::Cartesian, old).unwrap();
    assert!(
        (initial[0].data()[0] - 1.0 - monopole.metric_regularizer_leak).abs() < 1.0e-9,
        "the raw monopole must include the overlap regularizer leak"
    );
    let mut max_gap = 0.0_f64;
    for rank in [3, 4] {
        for component in 0..3usize.pow(rank as u32) {
            let indices: Vec<usize> = (0..rank).map(|j| (component / 3usize.pow(j as u32)) % 3).collect();
            let mut expected = 0.0;
            for subset in 0..(1usize << rank) {
                let mut lower = Vec::new();
                let mut weight = 1.0;
                for (position, &axis) in indices.iter().enumerate() {
                    if subset & (1 << position) == 0 {
                        weight *= -shift[axis];
                    } else {
                        lower.push(axis);
                    }
                }
                expected += weight * initial[lower.len()].component(&lower).unwrap();
            }
            max_gap = max_gap.max((shifted[rank].component(&indices).unwrap() - expected).abs());
        }
    }
    assert!(max_gap < 1.0e-9, "maximum translated component error {max_gap:e}");
    println!("charged H2: all 108 rank-three and rank-four components, maximum translation error {max_gap:.3e}");
}

#[test]
fn an_empty_or_extreme_multipole_series_checks_its_rank_before_work() {
    let state = calculator().generate_scf_state(&water(), energy_options()).unwrap();
    let run = |rank| molecular_multipole_series(&state, rank, MultipoleConvention::Cartesian, [0.; 3]);
    assert!(run(0).unwrap().is_empty());
    let maximum = run(MAX_MULTIPOLE_RANK).unwrap();
    assert_eq!(maximum.len(), MAX_MULTIPOLE_RANK);
    assert_eq!(maximum.last().unwrap().tensor.data().len(), 3usize.pow(MAX_MULTIPOLE_RANK as u32));
    assert!(maximum.last().unwrap().tensor.max_abs().is_finite());
    assert!(matches!(run(usize::MAX), Err(GxtbError::NotImplemented { .. })));
}
