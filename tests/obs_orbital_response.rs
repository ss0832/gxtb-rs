// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Orbital-energy response (design §16.2): the orbital-energy response `∂ε_n/∂R`, the
//! frontier-gap gradient and the amplitude read-outs — property-list items
//! 77, 69, 78 and 79.
//!
//! # Why this file exists
//!
//! The audit found `src/response/orbital_response.rs`
//! with no numerical gate at all: the unit tests exercised `thin_svd` and
//! `degenerate_blocks`, and `test_api_wiring.py` checked array shapes, so the
//! `K[dP/dR]` leg — the self-consistent half of
//!
//! ```text
//! ∂ε_n/∂R_a = [Cᵀ (F^{(a)} + K[dP/dR_a]) C]_nn − ε_n [Cᵀ S^{(a)} C]_nn
//! ```
//!
//! was entirely unmeasured. A frozen-density implementation (one that simply
//! omitted `K[dP]`) would have passed every test in the crate.
//!
//! # What the gate is
//!
//! A central difference of the CONVERGED orbital energies over a real
//! displaced SCF. That reference relaxes the density, so it contains the
//! kernel leg by construction and cannot be reproduced by a frozen route —
//! which is what makes it the right reference for exactly the leg that was
//! unmeasured. The comparison is Richardson-arbitrated (design §15(b)): the
//! ratio of successive step-halved differences must land in `[3.5, 4.5]` or
//! the finite difference is not in its asymptotic regime and the comparison
//! is REJECTED rather than passed loosely.
//!
//! # The falsifier, because the sentence above is not one
//!
//! Until this file said in DOC TEXT that a frozen route "cannot
//! pass" the gate and that index 0 is "where the kernel leg is small" while
//! the HOMO is "where it is not" — and nothing measured either claim (audit
//!  A test that cannot tell the implementation it defends from the one it
//! calls wrong is decoration, however true its prose happens to be.
//!
//! So the kernel leg is now MEASURED (`OrbitalEnergyGradients::kernel_gradients`,
//! the MO diagonal of `K[dP/dR_a]` on its own) and the frozen answer
//! (`OrbitalEnergyGradients::frozen_density_gradients()`, which is
//! `gradients − kernel_gradients`) is run against the SAME finite-difference
//! reference and required to MISS it by a stated factor, at every orbital
//! tested. The design is `hessian::metallic`'s: the structural
//! identities survive the omission, so only the value can separate the two,
//! and the separation is printed as a number rather than claimed.
//!
//! Two structural guards ride along, because an FD over eigenvalues is only
//! meaningful when the eigenvalues can be tracked:
//!
//! * every stencil point is checked for degeneracy at the route's own
//!   tolerance, so an index swap is a failure rather than a silent mismatch;
//! * the non-vacuity leg asserts the gradient being tested is far larger than
//!   the tolerance, so the gate can actually fail.

use gxtb_rs::molecule::Atom;
use gxtb_rs::response::orbital_response::{
    ORBITAL_DEGENERACY_TOLERANCE, orbital_energy_gradients, project_response_amplitudes,
};
use gxtb_rs::{CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn water() -> Molecule {
    Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water geometry")
}

/// The displaced SCFs run tight: a central difference of ORBITAL ENERGIES
/// divides an SCF-limited difference by `2h`, so at `h = 4e-3` bohr a
/// default-tolerance SCF (1e-6 Eh) would put a `1e-4 Eh/bohr` floor under the
/// comparison — larger than the agreement being tested. These are the same
/// tolerances the phonon routes tighten to.
fn tightened() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-11);
    options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-9);
    options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-9);
    options
}

/// The converged orbital energies of `molecule`, ascending — the FD leg.
///
/// Re-diagonalizes the converged Fock/overlap through the state's own
/// `orbital_analysis`, which is the SCF's final diagonalization, so the
/// reference shares no derivative code with the route under test.
fn orbital_energies(calculator: &GxtbCalculator, molecule: &Molecule) -> Vec<f64> {
    let generated = calculator
        .generate_scf_state(molecule, tightened())
        .expect("displaced SCF");
    let analysis = generated
        .electronic_state
        .orbital_analysis()
        .expect("orbital analysis");
    let set = analysis
        .restricted
        .expect("water is closed shell, so the analysis is restricted");
    // An FD over eigenvalues tracked BY INDEX is only defined while the
    // spectrum stays non-degenerate. Checking it at every stencil point turns
    // a level crossing into a failure instead of a silent index swap that
    // would show up as a wrong derivative.
    for window in set.energies.windows(2) {
        assert!(
            window[1] - window[0] > 10.0 * ORBITAL_DEGENERACY_TOLERANCE,
            "the displaced spectrum has a near-degenerate pair ({:.9}, {:.9} Eh, gap {:.3e}); \
             an index-tracked finite difference of eigenvalues is not defined there",
            window[0],
            window[1],
            window[1] - window[0]
        );
    }
    set.energies
}

/// `molecule` with coordinate `3·atom + axis` moved by `delta` bohr — CHARGE,
/// MULTIPLICITY AND CELL preserved.
///
/// `Molecule::new(atoms, charge)` carries neither the multiplicity nor the
/// lattice, so a displaced OPEN-SHELL geometry rebuilt through it is silently
/// computed as a CLOSED shell and a periodic one as molecular. That mistake is
/// a plausible but incorrect value: on three open-shell fixtures it produced a
/// Richardson-clean central difference (ratio 4.0000) disagreeing with the
/// analytic derivative by 26–44 %, while water — multiplicity 1, hence
/// unaffected — passed at 1.2e-11, i.e. it read exactly like a production
/// defect and was not one. Water is unaffected here too, which is precisely
/// why the wrong shape must not be left in place for the next fixture to
/// inherit. This is the helper of `hessian::metallic.rs:1334`.
fn displaced(molecule: &Molecule, coordinate: usize, delta: f64) -> Molecule {
    let mut atoms: Vec<Atom> = molecule.atoms().to_vec();
    atoms[coordinate / 3].position[coordinate % 3] += delta;
    let moved = Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )
    .expect("displaced geometry");
    match molecule.cell() {
        Some(cell) => moved.with_cell(cell.clone()),
        None => moved,
    }
}

/// Central difference of every orbital energy at step `h` (Eh/bohr).
fn central_difference(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    coordinate: usize,
    h: f64,
) -> Vec<f64> {
    let plus = orbital_energies(calculator, &displaced(molecule, coordinate, h));
    let minus = orbital_energies(calculator, &displaced(molecule, coordinate, -h));
    assert_eq!(
        plus.len(),
        minus.len(),
        "the two displaced SCFs returned different orbital counts"
    );
    plus.iter()
        .zip(minus.iter())
        .map(|(up, down)| (up - down) / (2.0 * h))
        .collect()
}

/// Richardson arbitration (design §15(b)) on one scalar: the ratio of
/// successive step-halved differences must be `≈4` for an `O(h²)` central
/// difference to be a valid reference at all. Returns the extrapolant.
fn richardson(label: &str, coarse: f64, medium: f64, fine: f64) -> f64 {
    let ratio = (coarse - medium) / (medium - fine);
    eprintln!(
        "{label}: D_h = {coarse:.12e}, D_h/2 = {medium:.12e}, D_h/4 = {fine:.12e}, \
         ratio = {ratio:.4}"
    );
    assert!(
        (3.5..=4.5).contains(&ratio),
        "{label}: Richardson ratio {ratio:.4} is outside [3.5, 4.5]; the finite difference is \
         not in its asymptotic regime, so the comparison is REJECTED, not passed loosely"
    );
    fine + (fine - medium) / 3.0
}

/// The bound the analytic gradients must meet, Eh/bohr.
///
/// Set from the SCF FLOOR, not from the measured residual: the displaced SCFs
/// converge to `1e-11 Eh`, and a central difference at `h = 1e-3` divides that
/// into a `~1e-8 Eh/bohr` floor. So it stays meaningful across platforms while
/// still being 500x tighter than a nominal `5e-6`.
const GRADIENT_BOUND: f64 = 1.0e-8;

/// **Item 77, the defining gate**: `∂ε_n/∂R` against a Richardson-arbitrated
/// central difference of the converged orbital energies, WITH the falsifier
/// that makes the comparison mean something.
///
/// The reference is a fully relaxed displaced SCF, so it carries the
/// `K[dP/dR]` leg the audit found unmeasured. That is a reason
/// to expect a frozen route to fail, not a demonstration that it does — so
/// this gate runs the frozen answer (`gradients − kernel_gradients`, which is
/// exactly what an implementation that never solved the CPSCF would return)
/// against the SAME reference and requires it to MISS by at least 100x the
/// bound the full route passes at. The kernel leg's own size is printed
/// beside the total for each orbital, so the file's claims about it are
/// numbers rather than sentences.
///
/// Two orbitals are tested for one coordinate: a deep occupied one (index 0)
/// and the HOMO, so the gate is not satisfied by a route that happens to be
/// right only in the core.
///
/// # Measured on water at `h = 4e-3 / 2e-3 / 1e-3` bohr, tightened SCF
///
/// | orbital | analytic | deviation | Richardson ratio | `K[dP/dR]` leg | frozen answer | frozen miss |
/// |---|---|---|---|---|---|---|
/// | 0 (deep) | 8.865345022012e-2 | 1.688e-12 | 3.9999 | 8.903664e-2 (**100.43 %**) | −3.831908e-4 | **8.904e-2** |
/// | 3 (HOMO) | 4.841226092830e-2 | 6.353e-13 | 4.0000 | 8.013225e-2 (**165.52 %**) | −3.171999e-2 | **8.013e-2** |
///
/// The frozen route misses by `8.0e-2`–`8.9e-2` Eh/bohr against a bound of
/// `1e-8`: seven orders of magnitude, and at the deep orbital it does not even
/// get the SIGN right (`−3.8e-4` where the derivative is `+8.87e-2`). So the
/// gate can fail, and what makes it fail is deleting `K[dP/dR]`.
///
/// **The retraction the measurement forces.** This file used to say index 0 is
/// "where the kernel leg is small relative to the frozen one" and the HOMO
/// "where it is not". That is FALSE: the leg is `100.43 %` of the total at
/// index 0 and larger there in absolute terms (`8.90e-2`) than at the HOMO
/// (`8.01e-2`) — the frozen part very nearly cancels at the deep orbital, so
/// self-consistency carries essentially the whole derivative. The two orbitals
/// are still both tested, for the reason the sentence intended; the claim
/// about which one is which is gone, because nothing had checked it.
#[test]
fn the_orbital_energy_gradients_match_a_richardson_finite_difference() {
    let calculator = calculator();
    let molecule = water();

    let analytic = orbital_energy_gradients(&calculator, &molecule, &tightened())
        .expect("orbital-energy gradients");
    assert!(
        analytic.converged,
        "the reference solve did not converge: {:?}",
        analytic.warnings
    );
    assert!(
        !analytic.has_degeneracy(),
        "water's spectrum is expected to be non-degenerate at {ORBITAL_DEGENERACY_TOLERANCE:.0e} \
         Eh; the per-orbital comparison below is not defined otherwise: {:?}",
        analytic.degenerate_blocks
    );

    // Coordinate 3 = the first hydrogen's x, the stiffest direction of the
    // fixture and the one whose orbital-energy derivatives are largest.
    let coordinate = 3usize;
    let coarse = central_difference(&calculator, &molecule, coordinate, 4.0e-3);
    let medium = central_difference(&calculator, &molecule, coordinate, 2.0e-3);
    let fine = central_difference(&calculator, &molecule, coordinate, 1.0e-3);

    let homo = analytic
        .frontier_gap_gradient()
        .expect("water has both a HOMO and a LUMO")
        .homo;
    // THE FALSIFIER SEAM: the same observable with the self-consistent leg
    // removed. Nothing else about the route changes.
    let frozen = analytic.frozen_density_gradients();

    let mut worst = 0.0f64;
    let mut frozen_smallest_miss = f64::INFINITY;
    let mut smallest_tested = f64::INFINITY;
    let mut smallest_leg_fraction = f64::INFINITY;
    for orbital in [0usize, homo] {
        let reference = richardson(
            &format!("de/dR orbital {orbital}, coordinate {coordinate}"),
            coarse[orbital],
            medium[orbital],
            fine[orbital],
        );
        let have = analytic.gradients[orbital][coordinate];
        let leg = analytic.kernel_gradients[orbital][coordinate];
        let frozen_have = frozen[orbital][coordinate];
        let deviation = (have - reference).abs();
        let frozen_deviation = (frozen_have - reference).abs();
        let fraction = leg.abs() / have.abs();
        eprintln!(
            "orbital-energy response orbital {orbital}: analytic {have:.12e} vs Richardson {reference:.12e} \
             Eh/bohr, deviation {deviation:.3e}"
        );
        eprintln!(
            "orbital-energy response orbital {orbital}: K[dP/dR] leg {leg:.6e} Eh/bohr = {:.2} % of the total; \
             frozen answer {frozen_have:.6e} misses the same reference by \
             {frozen_deviation:.3e}",
            100.0 * fraction
        );
        // The frozen answer differs from the full one by exactly the leg. That
        // is an internal identity, not a second measurement, so it is asserted
        // BITWISE — the seam cannot silently stop being the seam and leave the
        // falsifier below testing something else.
        assert_eq!(
            frozen_have.to_bits(),
            (have - leg).to_bits(),
            "the frozen seam is not `total - kernel leg` for orbital {orbital}"
        );
        worst = worst.max(deviation);
        // The MINIMUM over the tested orbitals, not the maximum: the claim is
        // that a frozen route fails at EVERY orbital tested, which is what
        // rules out "right only in the core".
        frozen_smallest_miss = frozen_smallest_miss.min(frozen_deviation);
        smallest_tested = smallest_tested.min(have.abs());
        smallest_leg_fraction = smallest_leg_fraction.min(fraction);
    }

    // NON-VACUITY: the derivatives being compared have to be resolvable, or
    // "agreement" would only say that both routes returned something small.
    assert!(
        smallest_tested > 1.0e-3,
        "the smallest gradient under test is {smallest_tested:.3e} Eh/bohr — too small for a \
         5e-6 bound to distinguish agreement from zero"
    );
    // The KERNEL LEG'S OWN SIZE, measured. The file used to assert in prose
    // that index 0 is "where the kernel leg is small" and the HOMO "where it
    // is not"; nothing evaluated either half. The bound below is a
    // percent-level floor calibrated at bring-up (the printed line is the
    // record) and kept an order of magnitude under the measurement, so it says
    // "self-consistency is a leading part of these derivatives" without being
    // a fit.
    assert!(
        smallest_leg_fraction > 1.0e-2,
        "the smallest K[dP/dR] leg under test is {:.3} % of its gradient — at that size the \
         self-consistent half is not a leading part of this observable on this fixture, so the \
         falsifier below is testing a rounding correction rather than a mechanism",
        100.0 * smallest_leg_fraction
    );
    assert!(
        worst < GRADIENT_BOUND,
        "the analytic orbital-energy gradients disagree with the relaxed finite difference by \
         {worst:.3e} Eh/bohr: the self-consistent K[dP/dR] leg is the only part of the \
         identity a frozen route would get wrong"
    );
    // THE FALSIFIER, and the sentence this file used to assert instead. The
    // claim is "a frozen-density implementation cannot pass this gate";
    // passing means landing inside `GRADIENT_BOUND`, so the bound here is
    // derived from that one — 100x it, so the verdict is unambiguous rather
    // than marginal — and it is applied to the SMALLEST miss over the tested
    // orbitals, i.e. the frozen route has to fail at the deep orbital as well
    // as at the HOMO.
    assert!(
        frozen_smallest_miss > 100.0 * GRADIENT_BOUND,
        "the frozen-density answer misses the relaxed finite difference by only \
         {frozen_smallest_miss:.3e} Eh/bohr at its best orbital, against a bound of \
         {GRADIENT_BOUND:.0e}: on this fixture a route with NO self-consistent leg would \
         (nearly) pass, so the agreement asserted above is not evidence that the leg is present \
         or correct"
    );
}

/// **Item 69**: the frontier-gap gradient is the LUMO gradient minus the HOMO
/// gradient, and it matches a finite difference of the gap itself.
///
/// The first half is a consistency identity inside the report (exact, so it
/// catches a mis-indexed frontier); the second is the same relaxed FD as
/// above, applied to the difference — which is the quantity a band-gap
/// deformation-potential consumer actually reads.
#[test]
fn the_frontier_gap_gradient_is_the_lumo_minus_homo_derivative() {
    let calculator = calculator();
    let molecule = water();

    let analytic = orbital_energy_gradients(&calculator, &molecule, &tightened())
        .expect("orbital-energy gradients");
    let frontier = analytic
        .frontier_gap_gradient()
        .expect("water has both a HOMO and a LUMO");
    assert!(
        !frontier.frontier_degenerate,
        "the frontier orbitals are degenerate, so neither gradient is defined orbital by orbital"
    );

    // The internal identity, exact to rounding.
    let mut worst_identity = 0.0f64;
    for coordinate in 0..frontier.gradient.len() {
        let expected = frontier.lumo_gradient[coordinate] - frontier.homo_gradient[coordinate];
        worst_identity = worst_identity.max((frontier.gradient[coordinate] - expected).abs());
    }
    eprintln!("orbital-energy response gap identity residual = {worst_identity:.3e} Eh/bohr");
    assert!(
        worst_identity < 1.0e-12,
        "the reported gap gradient is not lumo_gradient - homo_gradient (worst \
         {worst_identity:.3e} Eh/bohr)"
    );

    // And the gap derivative itself against the relaxed FD.
    let coordinate = 3usize;
    let gap_difference = |h: f64| {
        let plus = orbital_energies(&calculator, &displaced(&molecule, coordinate, h));
        let minus = orbital_energies(&calculator, &displaced(&molecule, coordinate, -h));
        let (homo, lumo) = (frontier.homo, frontier.lumo);
        ((plus[lumo] - plus[homo]) - (minus[lumo] - minus[homo])) / (2.0 * h)
    };
    let reference = richardson(
        "d(gap)/dR",
        gap_difference(4.0e-3),
        gap_difference(2.0e-3),
        gap_difference(1.0e-3),
    );
    let have = frontier.gradient[coordinate];
    let deviation = (have - reference).abs();
    eprintln!(
        "orbital-energy response gap gradient: analytic {have:.12e} vs Richardson {reference:.12e} Eh/bohr, \
         deviation {deviation:.3e}"
    );
    assert!(
        have.abs() > 1.0e-3,
        "the gap gradient is {have:.3e} Eh/bohr — too small for this comparison to be \
         meaningful"
    );
    assert!(
        deviation < 1.0e-7,
        "the frontier-gap gradient disagrees with the relaxed finite difference by \
         {deviation:.3e} Eh/bohr"
    );
}

/// **Items 78/79**: the stored amplitudes `U^R` are the ones the gradients
/// were built from, and their directional projection reconstructs exactly.
///
/// The SVD route makes reconstruction exact by construction, so the
/// non-trivial half is ORTHONORMALITY of the two vector sets — which is what
/// this asserts, together with a non-vacuity leg showing the projected
/// response is not the zero matrix (a zero direction would satisfy every
/// residual bound).
#[test]
fn the_projected_response_reconstructs_and_is_orthonormal() {
    let calculator = calculator();
    let molecule = water();

    let analytic = orbital_energy_gradients(&calculator, &molecule, &tightened())
        .expect("orbital-energy gradients");
    assert_eq!(
        analytic.amplitudes.len(),
        analytic.coordinate_count(),
        "one amplitude matrix per coordinate"
    );

    // A direction that mixes coordinates, so the projection is not just one
    // stored matrix under another name.
    let direction: Vec<f64> = (0..analytic.coordinate_count())
        .map(|index| ((index % 5) as f64) - 2.0)
        .collect();
    let projected = project_response_amplitudes(
        &analytic.amplitudes,
        &direction,
        &analytic.occupied,
        &analytic.virtuals,
    )
    .expect("projected response");

    eprintln!(
        "orbital-energy response projection: norm {:.6e}, reconstruction {:.3e}, left orthonormality {:.3e}, \
         right orthonormality {:.3e}",
        projected.norm(),
        projected.reconstruction_residual,
        projected.left_orthonormality,
        projected.right_orthonormality
    );
    assert!(
        projected.norm() > 1.0e-6,
        "the projected response has norm {:.3e}: every residual bound below would be satisfied \
         by the zero matrix",
        projected.norm()
    );
    assert!(
        projected.reconstruction_residual < 1.0e-10,
        "the SVD does not reconstruct the projected amplitudes ({:.3e})",
        projected.reconstruction_residual
    );
    assert!(
        projected.left_orthonormality < 1.0e-10 && projected.right_orthonormality < 1.0e-10,
        "the singular vectors are not orthonormal (left {:.3e}, right {:.3e})",
        projected.left_orthonormality,
        projected.right_orthonormality
    );
    assert!(
        projected
            .singular_values
            .windows(2)
            .all(|pair| pair[0] >= pair[1] - 1.0e-12),
        "the singular values are not descending: {:?}",
        projected.singular_values
    );
}
