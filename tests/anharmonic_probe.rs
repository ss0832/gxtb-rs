// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! BLOCK and DIRECTION requests for the periodic anharmonic force constants
//! `Φ⁽³⁾` and `Φ⁽⁴⁾` (design §13).
//!
//! # What is being gated
//!
//! The full tensors are `2 × 3N_p` and `1 + 2n + 4·binom(n,2)` analytic
//! supercell Hessians. A three-phonon or four-phonon solver wants neither: it
//! wants the coupling along ONE displacement pattern, which is two Hessians
//! for the cubic case and four for the quartic one, whatever the cell size.
//! The saving is exact — the directional derivative of the analytic Hessian IS
//! the contraction of the third derivative with the direction — so the gates
//! here are about the two places that exactness can be lost:
//!
//! 1. **The amplitude convention.** The finite difference walks the NORMALISED
//!    direction (so the step is a displacement in bohr whatever the caller's
//!    normalisation) and the chain rule `∂/∂v = ‖v‖ ∂/∂v̂` puts the amplitude
//!    back. Both scaling and sign are exact operations on the same displaced
//!    geometries, so both are asserted with `to_bits()` rather than a
//!    tolerance — a tolerance would pass on an implementation that recomputed
//!    the Hessians and merely landed close.
//! 2. **The identification of a coordinate probe with a tensor row.** A unit
//!    probe must be the SAME stencil the full tensor runs, down to the
//!    floating-point expression, or the two routes are two different objects
//!    that happen to agree.
//!
//! The cross gates against the full tensor are `#[ignore]`d calibration runs:
//! the full tensor is what the probe route exists to avoid paying for.

use gxtb_rs::molecule::Atom;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon::cubic::{periodic_cubic_force_constants, periodic_cubic_force_constants_for};
use gxtb_rs::phonon::probe::DisplacementProbe;
use gxtb_rs::phonon::quartic::{
    INTEGRABILITY_WARNING_FRACTION, periodic_quartic_force_constants_for,
};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, GxtbError, Molecule, ParameterStore};

const ANGSTROM: f64 = 1.889_726_124_626_1;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// A stretched H2 in a box: the cheapest periodic fixture with a non-zero
/// third derivative.
///
/// Stretched on purpose — at the harmonic minimum of a symmetric dimer the
/// cubic coupling of the stretch mode does not vanish, but a fixture sitting
/// at a stationary point makes every gate below smaller relative to the
/// finite-difference floor for no benefit. The box is large enough that the
/// images do not bind the two atoms together, so the Hessians are cheap.
fn stretched_hydrogen() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.95 * ANGSTROM, 0.0, 0.0],
            },
        ],
        0,
    )
    .expect("H2")
    .with_cell(Lattice::new([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]).expect("box"))
}

fn options() -> GeneratedScfOptions {
    GeneratedScfOptions::default()
}

const STEP: f64 = 5.0e-3;

/// Worst absolute deviation between two matrices, and the scale to judge it
/// against.
fn compare(left: &gxtb_rs::matrix::Matrix, right: &gxtb_rs::matrix::Matrix) -> (f64, f64) {
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for i in 0..left.nrows() {
        for j in 0..left.ncols() {
            worst = worst.max((left[(i, j)] - right[(i, j)]).abs());
            scale = scale.max(left[(i, j)].abs());
        }
    }
    (worst, scale)
}

/// **The amplitude convention, exactly.** A direction and the same direction
/// scaled by `α > 0` share a normalised direction, hence share the two
/// displaced geometries, hence share both Hessians; the results may therefore
/// differ ONLY by the factor `α`, and for `α` a power of two that is an exact
/// floating-point operation.
///
/// Asserted with `to_bits()`. A tolerance here would be satisfied by an
/// implementation that renormalised somewhere else and landed close, which is
/// precisely the mistake this convention invites.
#[test]
fn a_scaled_direction_scales_the_cubic_force_constants_exactly() {
    let calculator = calculator();
    let crystal = stretched_hydrogen();
    let base: Vec<f64> = vec![0.6, -0.4, 0.2, -0.3, 0.5, 0.1];
    let doubled: Vec<f64> = base.iter().map(|value| 2.0 * value).collect();

    let block = periodic_cubic_force_constants_for(
        &calculator,
        &crystal,
        [1, 1, 1],
        &options(),
        STEP,
        &[
            DisplacementProbe::Direction(base.clone()),
            DisplacementProbe::Direction(doubled),
        ],
    )
    .expect("directional cubic force constants");

    assert_eq!(
        block.hessian_evaluations, 4,
        "two probes must cost exactly two displaced Hessians each"
    );
    let (single, double) = (&block.blocks[0], &block.blocks[1]);
    let mut magnitude = 0.0f64;
    for i in 0..single.nrows() {
        for j in 0..single.ncols() {
            let want = 2.0 * single[(i, j)];
            assert_eq!(
                double[(i, j)].to_bits(),
                want.to_bits(),
                "doubling the probe amplitude did not double the result exactly at ({i}, {j}): \
                 {} vs {want}",
                double[(i, j)]
            );
            magnitude = magnitude.max(single[(i, j)].abs());
        }
    }
    // NON-VACUITY: a tensor of zeros satisfies every equality above.
    assert!(
        magnitude > 1.0e-4,
        "the cubic block is {magnitude:.3e} Eh/bohr³ — too small for the scaling identity to \
         say anything"
    );
    eprintln!(
        "Fthe anti-Hermitian response sector probe: |Phi3[v]|max = {magnitude:.6e} Eh/bohr^3 over {} Hessians",
        block.hessian_evaluations
    );
}

/// **The sign, exactly.** Reversing the probe swaps the two displaced
/// geometries of the central difference, so the result must be the exact
/// negation — the same bits with the sign flipped.
///
/// This is the gate that catches a sign lost in the normalisation or in the
/// chain-rule factor, both of which survive every magnitude-based check.
///
/// # The one entry the bit pattern cannot speak about
///
/// IEEE negation maps `+0.0` to `-0.0`, which are DIFFERENT bit patterns while
/// being the same number. A structurally zero entry — one a symmetry forces to
/// vanish — therefore fails a bare `to_bits()` comparison even when both
/// routes are exactly right. The dense H₂-box Hessian has no such entry, so
/// this never fired, but it is a landmine for any fixture that has one (audit
///, L5).
///
/// The fix keeps the bitwise claim where it has content and narrows it where
/// it does not: a NON-ZERO entry must still match bit for bit, and a zero
/// entry must be exactly zero ON BOTH SIDES — which is the entire content of
/// `x = −x` there, and is still an equality rather than a tolerance. The count
/// of bitwise comparisons is asserted to be non-zero, so the exemption cannot
/// swallow the gate.
#[test]
fn a_reversed_direction_negates_the_cubic_force_constants_exactly() {
    let calculator = calculator();
    let crystal = stretched_hydrogen();
    let forward: Vec<f64> = vec![0.2, 0.7, -0.5, 0.4, -0.1, 0.3];
    let backward: Vec<f64> = forward.iter().map(|value| -value).collect();

    let block = periodic_cubic_force_constants_for(
        &calculator,
        &crystal,
        [1, 1, 1],
        &options(),
        STEP,
        &[
            DisplacementProbe::Direction(forward),
            DisplacementProbe::Direction(backward),
        ],
    )
    .expect("directional cubic force constants");

    let (plus, minus) = (&block.blocks[0], &block.blocks[1]);
    let mut magnitude = 0.0f64;
    let mut bitwise = 0usize;
    let mut zeros = 0usize;
    for i in 0..plus.nrows() {
        for j in 0..plus.ncols() {
            let (have, want) = (minus[(i, j)], -plus[(i, j)]);
            if want == 0.0 {
                // Structurally zero: `+0.0` and `-0.0` are the same number and
                // different bits, so the identity's content here is that both
                // sides vanish exactly — asserted as an equality, not relaxed
                // to a tolerance.
                assert_eq!(
                    have, 0.0,
                    "reversing the probe turned a structurally zero entry into {have:.3e} at \
                     ({i}, {j})"
                );
                zeros += 1;
            } else {
                assert_eq!(
                    have.to_bits(),
                    want.to_bits(),
                    "reversing the probe did not negate the result exactly at ({i}, {j})"
                );
                bitwise += 1;
            }
            magnitude = magnitude.max(plus[(i, j)].abs());
        }
    }
    eprintln!(
        "Fthe anti-Hermitian response sector sign gate: {bitwise} entries compared bit for bit, {zeros} exactly zero on both \
         sides"
    );
    // The exemption must not be able to eat the gate: if every entry took the
    // zero branch the loop would assert nothing about the sign at all.
    assert!(
        bitwise > 0,
        "every entry of the reversed cubic block was zero, so the bitwise sign identity was \
         never evaluated"
    );
    assert!(
        magnitude > 1.0e-4,
        "the cubic block is {magnitude:.3e} Eh/bohr³ — too small for the sign identity to say \
         anything"
    );
}

/// The quartic route's own two exactness identities, in one run: a mixed pair
/// scales as the PRODUCT of the two amplitudes, and reversing BOTH probes
/// leaves the second difference unchanged (two sign flips).
///
/// The second half is the one worth having: a mixed second difference that
/// dropped one of its four corners, or mixed up the two off-diagonal ones,
/// still scales correctly and still looks symmetric.
#[test]
fn the_quartic_probe_pair_scales_as_a_product_and_is_even_under_reversal() {
    let calculator = calculator();
    let crystal = stretched_hydrogen();
    let left: Vec<f64> = vec![0.5, -0.2, 0.3, 0.1, 0.4, -0.6];
    let right: Vec<f64> = vec![-0.3, 0.6, 0.2, -0.5, 0.1, 0.4];
    let left_scaled: Vec<f64> = left.iter().map(|value| 4.0 * value).collect();
    let left_reversed: Vec<f64> = left.iter().map(|value| -value).collect();
    let right_reversed: Vec<f64> = right.iter().map(|value| -value).collect();

    let block = periodic_quartic_force_constants_for(
        &calculator,
        &crystal,
        [1, 1, 1],
        &options(),
        2.0e-2,
        &[
            (
                DisplacementProbe::Direction(left.clone()),
                DisplacementProbe::Direction(right.clone()),
            ),
            (
                DisplacementProbe::Direction(left_scaled),
                DisplacementProbe::Direction(right),
            ),
            (
                DisplacementProbe::Direction(left_reversed),
                DisplacementProbe::Direction(right_reversed),
            ),
        ],
    )
    .expect("directional quartic force constants");

    let (base, scaled, reversed) = (&block.blocks[0], &block.blocks[1], &block.blocks[2]);
    let mut magnitude = 0.0f64;
    let mut reversal_gap = 0.0f64;
    for i in 0..base.nrows() {
        for j in 0..base.ncols() {
            // Scaling IS bitwise: the normalised directions are unchanged, so
            // the four corner geometries and their accumulation order are
            // unchanged, and only the prefactor moves — by a power of two,
            // which f64 multiplication and division carry exactly.
            let want = 4.0 * base[(i, j)];
            assert_eq!(
                scaled[(i, j)].to_bits(),
                want.to_bits(),
                "scaling the left probe by 4 did not scale the pair by 4 at ({i}, {j})"
            );
            // Reversal is NOT bitwise, and the reason is arithmetic rather
            // than physical: reversing both probes permutes the four corners
            // (`++ ↔ −−`, `+− ↔ −+`) so the same four numbers are summed in a
            // different order, and f64 addition is not associative. The
            // identity is exact in exact arithmetic; what is asserted is that
            // the deviation stays at the rounding level of the corner sum.
            reversal_gap = reversal_gap.max((reversed[(i, j)] - base[(i, j)]).abs());
            magnitude = magnitude.max(base[(i, j)].abs());
        }
    }
    eprintln!(
        "Fsecond-order response probe: reversal gap {reversal_gap:.3e} on |Phi4|max {magnitude:.6e} Eh/bohr^4 \
         (relative {:.3e})",
        reversal_gap / magnitude.max(f64::MIN_POSITIVE)
    );
    // THE BOUND, derived (a review, L4: the previous form of this
    // comment quoted a 1e-11 estimate and then used a bound of 1e-9, two
    // decades apart, so it read as a derivation while being neither).
    //
    // The two runs sum the SAME four f64 matrices — the reversed probes visit
    // bit-identical geometries — in a different order, so the gap is pure
    // reordering. The largest intermediate of `((pp − pm) − mp) + mm` is a
    // Hessian entry of order `H ~ 3e-1 Eh/bohr²` for this fixture, each of the
    // three additions rounds at half an ulp of it, and the prefactor
    // `scale/(4h²)` carries that into the result:
    //
    //     gap ≲ 4·ε_mach·H·scale/(4h²) = ε_mach·H·scale/h²
    //         ≈ 1.11e-16 · 3e-1 · 0.91 / 4e-4 ≈ 8e-14 Eh/bohr⁴
    //
    // which against `|Φ⁴|max = 7.598083e-2` is `~1e-12` RELATIVE. The bound is
    // set ONE decade above that derived upper estimate, at
    // `1e-11 · magnitude`; the measurement is `1.974e-15`
    // absolute, `2.598e-14` relative, i.e. 385x inside it. The estimate sits
    // above the measurement rather than on it because the worst rounding and
    // the largest `Φ⁴` entry need not be the same `(i, j)` — that is what
    // makes it an upper bound rather than a fit.
    assert!(
        reversal_gap < 1.0e-11 * magnitude,
        "reversing BOTH probes changed the mixed second difference by {reversal_gap:.3e} on a \
         scale of {magnitude:.3e} — far above the reordering of a four-corner sum, so a corner \
         is being dropped or mismatched rather than merely re-added"
    );
    assert!(
        magnitude > 1.0e-4,
        "the quartic block is {magnitude:.3e} Eh/bohr⁴ — too small for these identities to say \
         anything"
    );
    // The COST, ASSERTED rather than printed. Both siblings assert theirs —
    // the cubic probe at two Hessians each (line ~119) and the equal-quartic
    // pair at two plus one shared centre (line ~318) — while this one only
    // printed its count, which a compliance review flagged: the four-corner
    // stencil could quietly have become an eight-corner one and every
    // identity above would still pass, because they are all SYMMETRIES of the
    // result and say nothing about how many corners were evaluated to get it.
    assert_eq!(
        block.hessian_evaluations, 12,
        "three pairs of DISTINCT probes cost four analytic supercell Hessians each — the four \
         corners (++, +−, −+, −−) of the mixed second difference — so 12 in total, got {}",
        block.hessian_evaluations
    );
    eprintln!(
        "Fsecond-order response probe: |Phi4[v,w]|max = {magnitude:.6e} Eh/bohr^4 over {} Hessians",
        block.hessian_evaluations
    );
}

/// The equal-probe case takes the THREE-POINT stencil and shares one centre
/// across the whole request, so two diagonal pairs cost five Hessians, not
/// eight — and the detection is on the RESOLVED direction, so a
/// `Coordinate(c)` and the matching unit `Direction` are recognised as the
/// same probe.
#[test]
fn equal_probes_take_the_three_point_stencil_and_share_one_centre() {
    let calculator = calculator();
    let crystal = stretched_hydrogen();
    let mut axis = vec![0.0; 6];
    axis[0] = 1.0;

    let block = periodic_quartic_force_constants_for(
        &calculator,
        &crystal,
        [1, 1, 1],
        &options(),
        2.0e-2,
        &[
            (
                DisplacementProbe::Coordinate(0),
                DisplacementProbe::Direction(axis),
            ),
            (
                DisplacementProbe::Coordinate(1),
                DisplacementProbe::Coordinate(1),
            ),
        ],
    )
    .expect("diagonal quartic pairs");

    // 1 shared centre + 2 displacements per diagonal pair.
    assert_eq!(
        block.hessian_evaluations, 5,
        "two diagonal pairs must cost one shared centre plus two displacements each; a \
         four-corner stencil would cost eight and a per-pair centre seven"
    );
    let magnitude = block.magnitude();
    assert!(
        magnitude > 1.0e-4,
        "the diagonal quartic blocks are {magnitude:.3e} Eh/bohr⁴ — the evaluation count above \
         would be satisfied by a route that returned zeros"
    );
}

/// **The quartic block route MEASURES its integrability** (a review,
///
///
/// Until this gate the `Φ⁽⁴⁾` block route carried no coverage marker at all —
/// only an acoustic residual — so a restricted request that had cross-checked
/// nothing was indistinguishable from one that had checked out. The full
/// tensor's own doc calls the mixed-partial residual "the whole point of
/// having one", and the cubic block route already carried an
/// `IntegrabilityCoverage` for exactly this reason.
///
/// The identity is `Φ⁽⁴⁾(c, c′; c″, j) = Φ⁽⁴⁾(c, c″; c′, j)`: it exchanges an
/// index the FINITE DIFFERENCE produced with one the ANALYTIC HESSIAN
/// produced, unlike the `(c, c′)` symmetry, which the stencil builds in and
/// which an arbitrarily wrong Hessian would satisfy. Two entries sharing one
/// first coordinate suffice, and the pair chosen here — `(0, 0)` against
/// `(0, 1)` — is the strongest available form, because its two sides come from
/// two DIFFERENT stencils (the three-point second difference and the
/// four-corner one) rather than from two runs of the same one.
///
/// Cost: one shared centre + two displacements for the diagonal pair, four
/// corners for the mixed one = 7 analytic supercell Hessians.
///
/// Measured on the stretched H₂ box at `h = 2e-2` bohr: residual
/// `2.423996e-4` over 6 compared entries, on `|Φ⁴|max = 1.326399e0 Eh/bohr⁴`
/// — relative `1.828e-4`, which is the `O(h²)` difference between the
/// three-point and four-corner stencils, 55x inside the route's own warning
/// fraction. The ASR of the same request is `3.643e-11`. The residual is
/// resolvably non-zero, so the bound is a real bar and not a floor artefact.
#[test]
fn the_quartic_block_route_measures_its_own_integrability() {
    let calculator = calculator();
    let crystal = stretched_hydrogen();
    let step = 2.0e-2;

    let block = periodic_quartic_force_constants_for(
        &calculator,
        &crystal,
        [1, 1, 1],
        &options(),
        step,
        &[
            (
                DisplacementProbe::Coordinate(0),
                DisplacementProbe::Coordinate(0),
            ),
            (
                DisplacementProbe::Coordinate(0),
                DisplacementProbe::Coordinate(1),
            ),
        ],
    )
    .expect("quartic coordinate pairs");

    assert_eq!(
        block.hessian_evaluations, 7,
        "one shared centre plus two displacements for the diagonal pair, four corners for the \
         mixed one"
    );
    let magnitude = block.magnitude();
    let residual = block.integrability.value().expect(
        "two pairs sharing a first coordinate DO cross-check; None would mean the \
                 coverage never found the exchange",
    );
    eprintln!(
        "Fsecond-order response integrability: residual {residual:.6e} over {} compared entries, on \
         |Phi4|max {magnitude:.6e} Eh/bohr^4 (relative {:.3e}), ASR {:.3e}",
        block.integrability.checked,
        residual / magnitude.max(f64::MIN_POSITIVE),
        block.acoustic_residual
    );

    // NON-VACUITY. The coverage must have compared the whole third index of
    // the exchange (one entry per supercell DOF), and the tensor must be
    // resolvable, or a residual of zero would say nothing.
    assert_eq!(
        block.integrability.checked, 6,
        "the exchange runs over the third index, so one comparison per supercell DOF"
    );
    assert!(
        magnitude > 1.0e-4,
        "the quartic blocks are {magnitude:.3e} Eh/bohr⁴ — too small for an integrability \
         residual to say anything"
    );
    // THE BOUND is the route's OWN warning threshold,
    // `quartic::INTEGRABILITY_WARNING_FRACTION` — the gate asserts that a
    // request the library would not warn about is in fact clean, rather than
    // inventing a second, looser standard for the test. A fraction rather than
    // an absolute for the reason that constant records: a second difference
    // amplifies the analytic Hessian's ~1e-8 floor by 1/h², so an absolute
    // bound would fire on every stiff system and never on a soft one. The two
    // stencils being exchanged here also differ at O(h²), which is what the
    // measured 1.83e-4 relative is; the bound sits 55x above it.
    assert!(
        residual < INTEGRABILITY_WARNING_FRACTION * magnitude,
        "the quartic block route's mixed partials do not commute: residual {residual:.3e} \
         against a scale of {magnitude:.3e} Eh/bohr⁴ — the finite-difference and analytic \
         differentiation directions are not describing the same fourth derivative"
    );

    // And the other half of the type's promise: a request that cannot form the
    // exchange reports it as UNCHECKED, never as a clean zero. One pair pairs
    // with nothing, so this costs no Hessians beyond the four it takes.
    let lonely = periodic_quartic_force_constants_for(
        &calculator,
        &crystal,
        [1, 1, 1],
        &options(),
        step,
        &[(
            DisplacementProbe::Coordinate(0),
            DisplacementProbe::Coordinate(1),
        )],
    )
    .expect("one quartic pair");
    assert_eq!(
        lonely.integrability.checked, 0,
        "a lone quartic pair has no second entry to exchange with"
    );
    assert!(
        lonely.integrability.value().is_none(),
        "an unchecked quartic integrability residual must not read as a clean one"
    );
}

/// Every way of asking for nothing, or for something outside the tensor, is a
/// typed refusal rather than an empty or zero answer.
#[test]
fn malformed_probe_requests_are_typed_refusals() {
    let calculator = calculator();
    let crystal = stretched_hydrogen();

    let refuse = |probes: &[DisplacementProbe], what: &str| {
        let outcome = periodic_cubic_force_constants_for(
            &calculator,
            &crystal,
            [1, 1, 1],
            &options(),
            STEP,
            probes,
        );
        match outcome {
            Err(GxtbError::InvalidInput(_)) | Err(GxtbError::DimensionMismatch { .. }) => {}
            Err(other) => panic!("{what}: expected an input refusal, got {other}"),
            Ok(_) => panic!("{what}: was accepted, and an answer for it does not exist"),
        }
    };

    refuse(&[], "an empty request");
    refuse(
        &[DisplacementProbe::Coordinate(6)],
        "a coordinate outside the home block",
    );
    refuse(
        &[DisplacementProbe::Direction(vec![1.0, 0.0, 0.0])],
        "a direction of the wrong length",
    );
    refuse(
        &[DisplacementProbe::Direction(vec![0.0; 6])],
        "the zero direction",
    );
    refuse(
        &[DisplacementProbe::Direction(vec![
            f64::NAN,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ])],
        "a non-finite direction",
    );

    // And the contraction shape check, which a consumer hits with a vector of
    // the wrong rank rather than with a malformed probe.
    let mut axis = vec![0.0; 6];
    axis[0] = 1.0;
    let block = periodic_cubic_force_constants_for(
        &calculator,
        &crystal,
        [1, 1, 1],
        &options(),
        STEP,
        &[DisplacementProbe::Direction(axis)],
    )
    .expect("one probe");
    assert!(
        block.contract(&[1.0, 0.0, 0.0], &[0.0; 6]).is_err(),
        "a contraction vector of the wrong length must be refused"
    );
    // The integrability residual of a single DIRECTION probe is UNDEFINED, not
    // zero — the distinction the coverage type exists to keep.
    assert_eq!(
        block.integrability.checked, 0,
        "a lone direction probe pairs with nothing"
    );
    assert!(
        block.integrability.value().is_none(),
        "an unchecked integrability residual must not read as a clean one"
    );
}

/// **The cross gate against the full tensor.** A unit coordinate probe runs
/// the same stencil with the same floating-point expression as the full
/// tensor's column, so the two are BIT-IDENTICAL; and an arbitrary direction
/// is the contraction `Σ_c v_c Φ(c)` up to the `O(h²)` difference between
/// displacing along `v` once and displacing along each `e_c` separately.
///
/// `#[ignore]`d because it pays for the full tensor, which is exactly what the
/// probe route exists to avoid.
///
/// Measured on the stretched H2 box at `h = 5e-3` bohr: the two
/// coordinate probes are bit-identical to their tensor rows, and the direction
/// probe agrees with the contracted tensor to `4.58e-6` on a scale of
/// `4.25e-2 Eh/bohr³` — relative `1.08e-4`, which is the `O(h²)` difference
/// between the two stencils and not an implementation gap.
#[test]
#[ignore = "runtime: the FULL cubic tensor (2 x 3N_p analytic supercell Hessians) plus the probes"]
fn a_probe_reproduces_the_full_cubic_tensor() {
    let calculator = calculator();
    let crystal = stretched_hydrogen();
    let full = periodic_cubic_force_constants(&calculator, &crystal, [1, 1, 1], &options(), STEP)
        .expect("full cubic tensor");

    // (a) the coordinate probe, bitwise.
    let probed = periodic_cubic_force_constants_for(
        &calculator,
        &crystal,
        [1, 1, 1],
        &options(),
        STEP,
        &[
            DisplacementProbe::Coordinate(0),
            DisplacementProbe::Coordinate(3),
        ],
    )
    .expect("coordinate probes");
    for (slot, coordinate) in [0usize, 3usize].into_iter().enumerate() {
        let want = &full.constants[coordinate];
        let have = &probed.blocks[slot];
        for i in 0..want.nrows() {
            for j in 0..want.ncols() {
                assert_eq!(
                    have[(i, j)].to_bits(),
                    want[(i, j)].to_bits(),
                    "coordinate probe {coordinate} is not bit-identical to the tensor row at \
                     ({i}, {j})"
                );
            }
        }
    }

    // (b) the direction probe, against the contraction of the full tensor.
    let direction: Vec<f64> = vec![0.5, -0.3, 0.2, 0.4, 0.1, -0.6];
    let mut contracted =
        gxtb_rs::matrix::Matrix::zeros(full.constants[0].nrows(), full.constants[0].ncols());
    for (coordinate, weight) in direction.iter().enumerate() {
        for i in 0..contracted.nrows() {
            for j in 0..contracted.ncols() {
                contracted[(i, j)] += weight * full.constants[coordinate][(i, j)];
            }
        }
    }
    let along = periodic_cubic_force_constants_for(
        &calculator,
        &crystal,
        [1, 1, 1],
        &options(),
        STEP,
        &[DisplacementProbe::Direction(direction)],
    )
    .expect("direction probe");
    let (worst, scale) = compare(&contracted, &along.blocks[0]);
    eprintln!(
        "Fthe anti-Hermitian response sector probe vs contracted full tensor: worst {worst:.6e} on a scale of {scale:.6e} \
         Eh/bohr^3 (relative {:.3e})",
        worst / scale.max(f64::MIN_POSITIVE)
    );
    assert!(
        scale > 1.0e-4,
        "the contracted tensor is {scale:.3e} Eh/bohr³ — nothing to compare"
    );
    // The two routes differ only by the O(h²) truncation of two different
    // stencils for the same derivative, so the bound is set from the step, not
    // from the measurement: at h = 5e-3 an O(h²) term relative to a third
    // derivative of order 1 sits near 1e-4 relative.
    assert!(
        worst < 1.0e-3 * scale,
        "the direction probe is not the contraction of the full tensor: worst {worst:.3e} \
         against a scale of {scale:.3e} Eh/bohr³"
    );
}
