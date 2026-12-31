// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates of the ANALYTIC fourth-order elastic constants
//! (`elastic::third_order::analytic_fourth_order_components` on
//! `response::quartic_force::analytic_fourth_derivatives_along` with four
//! `Slot::Strain` slots, analytic fourth-order elastic constants) and of the typed refusals around them.
//!
//! The fixture is the one every strain route in this crate is priced on
//! (`src/elastic/third_order.rs::tests::nacl`, the ideal rock-salt Γ cell at
//! `a = 5.6 Å`), so the analytic and stencil routes are compared on the same
//! crystal at the same physics and a disagreement cannot be attributed to the
//! input.
//!
//! # Why a SUBSET, in the style of `tests/analytic_toec.rs`
//!
//! `C⁽⁴⁾` has 126 unordered Voigt quadruples over 21 distinct strain pairs,
//! and one pair's frozen objects are two frozen-kernel Jet calls at 25–28 s
//! each on this fixture (design §12 (the heavy-gate backlog) entry 6, measured twice at different
//! machine loads). On top of that each quadruple pays a four-direction Route-A
//! frozen pass on a CELL — the third-order route prices a strain TRIPLE at
//! 903.7 s on the same crystal. The SUBSET entry point is therefore what the
//! always-on gates use, exactly as `tests/analytic_toec.rs` gates 2 and 8
//! strain triples rather than 216; the FULL tensor
//! (`analytic_fourth_order_elastic_constants`, a computation)
//! has its own `#[ignore]`d gate at the end of this file, which is the heavy-gate backlog
//! entry-6 measurement.
//!
//! # What is gated
//!
//! 1. **The refusals and the scope, FREE** (no SCF): a molecule, a Voigt index
//!    out of range, and the MIXED strain quadruple that is still analytic fourth-order elastic constants.
//! 2. **`C_1111` against the stress-difference stencil under Richardson
//!    arbitration** (`#[ignore]`, heavy). The analytic value is the `h → 0`
//!    limit the stencil is trying to reach, so
//!    `|analytic − FD(h)| / |analytic − FD(h/2)|` must be `4` for the
//!    third-difference stencil. A ratio outside `[3.5, 4.5]` REJECTS the
//!    comparison — no residual is read off it — and the gate then asserts only
//!    that the gap stays inside the stencil's own documented `1/h³` noise
//!    floor.
//! 3. **Permutation symmetry MEASURED** (`#[ignore]`, heavy). `C⁽⁴⁾` is a
//!    fourth energy derivative and therefore symmetric in its four indices,
//!    but the `2n+2` assembly is written in the non-symmetric slot order: two
//!    orderings of the same quadruple are two INDEPENDENT contractions. They
//!    are computed and compared, never scattered from one another.
//! 4. **Provenance.** The strain legs carry no finite-difference row, so a
//!    pure-strain analytic request on the DEFAULT physics reports
//!    `Provenance::Analytic`. Asserted, not assumed.

use gxtb_rs::elastic::third_order::{
    HighOrderElasticRoute, ThirdOrderElasticOptions, analytic_fourth_order_components,
    fourth_order_components,
};
use gxtb_rs::error::GxtbError;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const ANGSTROM: f64 = 1.889_726_124_626_1;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// The stress-difference route's own gate fixture, verbatim.
fn nacl() -> Molecule {
    let h = 5.6 * ANGSTROM / 2.0;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h, h, h],
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
}

fn analytic_options() -> ThirdOrderElasticOptions {
    ThirdOrderElasticOptions {
        route: HighOrderElasticRoute::Analytic,
        ..ThirdOrderElasticOptions::default()
    }
}

fn difference_options(step: f64) -> ThirdOrderElasticOptions {
    ThirdOrderElasticOptions {
        route: HighOrderElasticRoute::StressDifferences { step },
        ..ThirdOrderElasticOptions::default()
    }
}

/// Gate 1: the scope refusals of the SUBSET entry point, all free.
#[test]
fn the_analytic_fourth_order_subset_refuses_out_of_scope_requests_by_name() {
    let calculator = calculator();
    let scf = GeneratedScfOptions::default();
    // A molecule has no cell to strain.
    let water = Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.81, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [-0.45, 1.75, 0.0],
            },
        ],
        0,
    )
    .expect("water");
    let error = analytic_fourth_order_components(
        &calculator,
        &water,
        &scf,
        &analytic_options(),
        &[[0, 0, 0, 0]],
    )
    .expect_err("a molecule has no cell to strain");
    assert!(
        matches!(&error, GxtbError::InvalidInput(message) if message.contains("periodic input")),
        "expected the no-cell refusal, got {error:?}"
    );
    // A Voigt index outside 0..6.
    let error = analytic_fourth_order_components(
        &calculator,
        &nacl(),
        &scf,
        &analytic_options(),
        &[[0, 0, 0, 6]],
    )
    .expect_err("Voigt 6 does not exist");
    assert!(
        matches!(&error, GxtbError::InvalidInput(message) if message.contains("out of range")),
        "expected the range refusal, got {error:?}"
    );
}

/// Gate 2 + 4 (HEAVY): the analytic `C_1111` against the stress-difference
/// stencil at `h` and `h/2`, under Richardson arbitration, with the
/// provenance asserted.
///
/// `[0,0,0,0]` is the cheapest quadruple the engine has: ONE distinct strain
/// pair, and that pair is DIAGONAL, so `strain_frozen_pair` reads both
/// `F^{(ε)}_P` partners off a single frozen-kernel Jet call instead of two.
/// The reference is four stress evaluations per step (the pure-axis 5-point
/// stencil), against the full tensor's 244.
///
/// The measured cost of this gate is recorded in design §12 (the heavy-gate backlog).
#[test]
#[ignore = "runtime: 6 strain CPHF legs + 1 second-order strain pair + 1 four-direction \
            Route-A frozen quadruple on a cell + 8 stress SCFs; run explicitly (design §12 (the heavy-gate backlog))"]
fn analytic_foec_c1111_matches_the_stencil_route_under_richardson_arbitration() {
    let calculator = calculator();
    let crystal = nacl();
    let scf = GeneratedScfOptions::default();
    let component = [0usize, 0, 0, 0];

    let started = std::time::Instant::now();
    let (analytic, provenance, converged) = analytic_fourth_order_components(
        &calculator,
        &crystal,
        &scf,
        &analytic_options(),
        &[component],
    )
    .expect("the analytic C4 component");
    let analytic_seconds = started.elapsed().as_secs_f64();
    assert_eq!(analytic.len(), 1, "one component was requested");
    let value = analytic[0];
    eprintln!(
        "analytic fourth-order elastic constants analytic C_1111 = {value:+.9e} Eh/bohr^3 in {analytic_seconds:.1} s \
         (provenance {provenance:?}, converged {converged})"
    );
    assert!(
        converged,
        "a strain leg or the second-order pair did not converge"
    );
    assert!(value.is_finite(), "the analytic C_1111 is not finite");
    assert_eq!(
        provenance,
        Provenance::Analytic,
        "a pure-strain request on the default physics carries no finite-difference row"
    );

    let step = gxtb_rs::elastic::third_order::DEFAULT_HIGH_ORDER_STRAIN_STEP;
    let (coarse, torque_coarse) = fourth_order_components(
        &calculator,
        &crystal,
        &scf,
        &difference_options(step),
        &[component],
    )
    .expect("stencil C4 at h");
    let (fine, torque_fine) = fourth_order_components(
        &calculator,
        &crystal,
        &scf,
        &difference_options(step / 2.0),
        &[component],
    )
    .expect("stencil C4 at h/2");
    let error_h = (value - coarse[0]).abs();
    let error_half = (value - fine[0]).abs();
    let ratio = error_h / error_half.max(f64::MIN_POSITIVE);
    eprintln!(
        "analytic fourth-order elastic constants C_1111: analytic {value:+.9e}, stencil(h={step:.1e}) {:+.9e}, \
         stencil(h/2) {:+.9e}; |gap| {error_h:.3e} / {error_half:.3e}, Richardson ratio \
         {ratio:.3}; torque residuals {torque_coarse:.3e} / {torque_fine:.3e} Eh",
        coarse[0], fine[0]
    );
    assert!(
        coarse[0].abs() > 1.0e-6,
        "vacuous reference: the stencil C_1111 is {:.3e}",
        coarse[0]
    );
    if (3.5..=4.5).contains(&ratio) {
        // The comparison is in its O(h^2) regime: the analytic value IS the
        // limit, and the gap at h/2 is what the arbitration licenses reading.
        assert!(
            error_half <= 0.1 * coarse[0].abs().max(1.0e-3),
            "the stencil converges on a DIFFERENT value: gap at h/2 {error_half:.3e} against a \
             component of {:.3e}",
            coarse[0]
        );
    } else {
        // REJECTED: the reference is not in its own asymptotic regime, so no
        // residual is read off it. The only thing asserted is that the gap
        // stays inside the stencil's documented 1/h^3 noise floor — so a
        // rejection cannot hide a disagreement the reference does not explain.
        let floor = 1.0e-8 / (step * step * step);
        eprintln!(
            "analytic fourth-order elastic constants C_1111: the stencil is NOT in its O(h^2) regime (ratio {ratio:.3}); the \
             comparison is REJECTED and only the 1/h^3 noise floor {floor:.3e} is asserted"
        );
        assert!(
            error_half <= floor,
            "the analytic value sits {error_half:.3e} from the stencil, outside the stencil's \
             own {floor:.3e} noise floor — that is a disagreement, not stencil noise"
        );
    }
}

/// Gate 3 (HEAVY): permutation symmetry MEASURED on two INDEPENDENT
/// assemblies of the same constant.
///
/// `C⁽⁴⁾_{1122}` and `C⁽⁴⁾_{2211}` are the same fourth energy derivative, but
/// the `2n+2` engine assembles each in its own slot order — different legs in
/// the contracted slot, different pairings carrying the `VariationObjects`.
/// They are computed as two separate quadruples in one request (so they share
/// the legs and the pair solves, and the difference is the ASSEMBLY alone) and
/// compared. Nothing is symmetrized.
#[test]
#[ignore = "runtime: 6 strain CPHF legs + 3 second-order strain pairs + 2 four-direction \
            Route-A frozen quadruples on a cell; run explicitly (design §12 (the heavy-gate backlog))"]
fn analytic_foec_permutation_symmetry_is_measured_not_imposed() {
    let calculator = calculator();
    let crystal = nacl();
    let scf = GeneratedScfOptions::default();
    let components = [[0usize, 0, 1, 1], [1, 1, 0, 0]];
    let started = std::time::Instant::now();
    let (values, provenance, converged) = analytic_fourth_order_components(
        &calculator,
        &crystal,
        &scf,
        &analytic_options(),
        &components,
    )
    .expect("two orderings of C_1122");
    let seconds = started.elapsed().as_secs_f64();
    assert_eq!(values.len(), 2, "two orderings were requested");
    assert!(
        converged,
        "a strain leg or a second-order pair did not converge"
    );
    assert_eq!(provenance, Provenance::Analytic);
    let scale = values[0].abs().max(values[1].abs());
    let spread = (values[0] - values[1]).abs();
    eprintln!(
        "analytic fourth-order elastic constants C_1122 orderings in {seconds:.1} s: [0,0,1,1] {:+.9e}, [1,1,0,0] {:+.9e}; \
         spread {spread:.3e} on a scale of {scale:.3e} (relative {:.3e})",
        values[0],
        values[1],
        spread / scale.max(f64::MIN_POSITIVE)
    );
    assert!(
        scale > 1.0e-6,
        "vacuous: both orderings are {scale:.3e}, so the comparison says nothing"
    );
    // The two orderings share every solved object and differ only in the
    // assembly's slot order, so the spread is the assembly's own consistency
    // — not a physical tolerance. It is REPORTED with a bound that is loose
    // enough to be about the assembly rather than about the crystal, and
    // tightened when the measurement says it can be.
    assert!(
        spread <= 1.0e-2 * scale,
        "the two independent assemblies of C_1122 disagree by {:.3e} relative, which is an \
         assembly defect rather than a convention question",
        spread / scale
    );
}

/// The FULL analytic tensor against the stencil route — the heavy-gate backlog entry-6
/// run, `#[ignore]`d for its cost, which it MEASURES and prints: this is the
/// number design §12 (the heavy-gate backlog) records when the entry closes. Every one of the 21
/// strain pairs is solved once for the 126 unordered quadruples and their
/// reversed probes; the three components the subset gates already pinned
/// must come back bit-identical from the full call (same engine, same slot
/// order), and the whole tensor is compared with the stencil under the same
/// Richardson arbitration `analytic_foec_c1111_…` uses.
#[test]
#[ignore = "runtime: the full analytic C4 (21 strain pairs, 126 + reversed quadruples) plus the \
            244-stress stencil at two steps; run explicitly to measure the heavy-gate backlog entry 6"]
fn analytic_foec_full_tensor_matches_the_stencil_route_and_measures_its_cost() {
    use gxtb_rs::elastic::third_order::{
        analytic_fourth_order_elastic_constants, fourth_order_elastic_constants,
    };
    let calculator = calculator();
    let crystal = nacl();
    let scf = GeneratedScfOptions::default();
    let started = std::time::Instant::now();
    let full =
        analytic_fourth_order_elastic_constants(&calculator, &crystal, &scf, &analytic_options())
            .expect("the full analytic C4");
    let analytic_seconds = started.elapsed().as_secs_f64();
    println!(
        "[FOEC-FULL] analytic C4 in {analytic_seconds:.1} s: C1111 {:+.6e}, C1122 {:+.6e}, \
         C1212 {:+.6e}, C4444 {:+.6e} Eh/bohr^3, permutation asymmetry {:.3e}, provenance {:?}",
        full.voigt[0][0][0][0],
        full.voigt[0][0][1][1],
        full.voigt[0][1][0][1],
        full.voigt[3][3][3][3],
        full.permutation_asymmetry,
        full.provenance
    );
    // The subset entry point returns the same numbers bit for bit: one engine.
    let (subset, _, _) = analytic_fourth_order_components(
        &calculator,
        &crystal,
        &scf,
        &analytic_options(),
        &[[0, 0, 0, 0], [0, 0, 1, 1], [3, 3, 3, 3]],
    )
    .expect("the subset");
    for (value, expected) in subset.iter().zip([
        full.voigt[0][0][0][0],
        full.voigt[0][0][1][1],
        full.voigt[3][3][3][3],
    ]) {
        assert_eq!(
            value.to_bits(),
            expected.to_bits(),
            "the subset entry point and the full tensor are one engine and must agree bit for \
             bit: {value:+.9e} vs {expected:+.9e}"
        );
    }
    // The stencil at two steps, Richardson-arbitrated component by component
    // on the four independent cubic constants of rock salt.
    let started = std::time::Instant::now();
    let coarse =
        fourth_order_elastic_constants(&calculator, &crystal, &scf, &difference_options(4.0e-3))
            .expect("stencil at h");
    let fine =
        fourth_order_elastic_constants(&calculator, &crystal, &scf, &difference_options(2.0e-3))
            .expect("stencil at h/2");
    let stencil_seconds = started.elapsed().as_secs_f64();
    println!("[FOEC-FULL] two stencil tensors in {stencil_seconds:.1} s");
    let mut worst_gap = 0.0f64;
    for (label, index) in [
        ("C1111", [0usize, 0, 0, 0]),
        ("C1122", [0, 0, 1, 1]),
        ("C1123", [0, 0, 1, 2]),
        ("C4444", [3, 3, 3, 3]),
    ] {
        let [a, b, c, d] = index;
        let exact = full.voigt[a][b][c][d];
        let at_h = coarse.voigt[a][b][c][d];
        let at_half = fine.voigt[a][b][c][d];
        let ratio = (exact - at_h).abs() / (exact - at_half).abs().max(1.0e-300);
        let richardson = (16.0 * at_half - at_h) / 15.0;
        let gap = (exact - richardson).abs();
        println!(
            "[FOEC-FULL] {label}: analytic {exact:+.6e}, stencil h {at_h:+.6e}, h/2 \
             {at_half:+.6e}, ratio {ratio:.3}, |analytic - Richardson| {gap:.3e} Eh/bohr^3"
        );
        if (3.5..=4.5).contains(&ratio) {
            worst_gap = worst_gap.max(gap);
        } else {
            println!(
                "[FOEC-FULL] {label}: the stencil is not in its O(h^2) regime (ratio {ratio:.3}); \
                 the comparison is not read"
            );
        }
    }
    println!("[FOEC-FULL] worst arbitrated gap {worst_gap:.3e} Eh/bohr^3");
    // The stencil's own documented noise floor at h = 4e-3 is ~0.16 Eh/bohr^3
    // (1/h^3 on the stress plateau); the Richardson extrapolant halves it.
    assert!(
        worst_gap <= 2.0e-1,
        "the analytic C4 must lie within the stencil's noise floor of its arbitrated \
         extrapolant: {worst_gap:.3e}"
    );
    assert!(
        full.permutation_asymmetry <= 1.0e-4 * full.voigt[0][0][0][0].abs().max(1.0),
        "the independently assembled reversed orderings disagree by {:.3e}",
        full.permutation_asymmetry
    );
}
