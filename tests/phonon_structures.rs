// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Phonon validation suite, structures 1–3: the CUBIC BINARIES.
//!
//! # What is a gate here and what is not
//!
//! g-xTB is semi-empirical and carries no promise of being parameterized for,
//! say, a transition-metal oxide. Comparing its frequencies to the literature
//! therefore cannot distinguish "the model is not parameterized for this" from
//! "the implementation is wrong", so this suite splits the two:
//!
//! - **HARD GATES — identities only.** The acoustic sum rule at `Γ`,
//!   Hermiticity of `D(q)`, time reversal `D(−q) = D(q)*`, two-route
//!   agreement, the supercell-folding identity at commensurate `q`, and the
//!   mode degeneracies the space group requires. Every one of them holds for
//!   ANY parameterization, so a violation is a defect. All are asserted on the
//!   RAW assembly: [`phonon_suite::SupercellBattery`] keeps the unprojected
//!   force constants and produces a projected copy only where a projected
//!   quantity is what is physically wanted.
//! - **REPORTED, NOT GATED — qualitative agreement.** Mode ordering, the sign
//!   and order of magnitude of the LO–TO splitting, the absence of imaginary
//!   modes in a structure that should be stable, the sign of the acoustic
//!   dispersion, and order-of-magnitude comparison with the literature. These
//!   are printed with an explicit expectation-met/not-met verdict so a miss is
//!   visible in the log without failing a build over parameterization.
//!
//! # The BvK torus IS the k mesh — and that decides which gates it can carry
//!
//! The suite's first calibration run found NaCl's `Γ` optic triple split
//! `{−254.3, −254.3, +84.6}` cm⁻¹ on a `[2,1,1]` torus: a `2 + 1` split of a
//! multiplet `Fm-3m` forbids to split at all. The mechanism is not a defect in
//! the phonon assembly. `D(Γ)` contains the SELF-CONSISTENT electronic
//! response, that response is a Brillouin-zone integral, and on the BvK route
//! the torus is exactly the k mesh — so a `[2,1,1]` torus samples the zone
//! anisotropically and the response it produces is anisotropic, even though
//! the crystal is cubic. Doubling one direction is a k-mesh choice, not a
//! change of crystal.
//!
//! The consequence for this file: **a degeneracy gate may only run on a torus
//! whose replication respects the point group.** For a cubic crystal that
//! means `[n,n,n]`, and `[1,1,1]` is the affordable member. The anisotropic
//! `[2,1,1]` torus is still run — it carries the complex-`q` identities, which
//! are indifferent to the point group — but it makes no degeneracy claim.
//! `nacl_gamma_degeneracy_depends_on_the_shape_of_the_bvk_torus` measures the
//! effect rather than asserting the explanation, and is the control every
//! other degeneracy gate in the suite leans on.
//!
//! # The three structures in this file
//!
//! 1. **Rocksalt NaCl** — polar, LO–TO. Every atom sits on an inversion
//!    centre, so the charge-flow part of `Z*` vanishes BY SYMMETRY: the ideal
//!    cell structurally cannot see a defect in that term, and the distorted
//!    partner is run for exactly that reason.
//! 2. **Zincblende ZnS** — cubic but with NO inversion centre, so the charge
//!    flow that dies in rocksalt is alive. The pair is the point.
//! 3. **Fluorite CaF₂** — 1:2 stoichiometry, where `Σ_κ Z*_κ = 0` holds even
//!    for an implementation with no electronic response at all, so the sum
//!    rule is not evidence and a response-free falsifier is used instead.

mod phonon_suite;

use gxtb_rs::GeneratedScfOptions;
use phonon_suite::fixtures;
use phonon_suite::{
    SupercellBattery, assert_degeneracies, degeneracy_signature, format_frequencies,
    frequencies_of, imaginary_magnitude,
};

/// The only BvK torus a CUBIC fixture may use for a degeneracy gate: `[n,n,n]`
/// samples the zone symmetrically, and `[1,1,1]` is the affordable member.
const CUBIC_TORUS: [usize; 3] = [1, 1, 1];

/// The torus the complex-`q` identities run on. Anisotropic on purpose — it is
/// the cheapest replication that carries a non-trivial `q` at all — and
/// therefore NOT usable for a degeneracy claim. It is also structurally blind
/// to a conjugation error, because `q = 0` and `q = ½` both have phases `±1`;
/// the DFPT quarter-zone gate is the one that is not.
const ANISOTROPIC_TORUS: [usize; 3] = [2, 1, 1];

/// Run the reference-free identity battery at `Γ` on `replication` and return
/// the battery together with the RAW `Γ` frequencies.
///
/// Shared by all three structures so that the identity set is literally the
/// same code on each — a per-structure copy would let one of them drift into
/// asserting less than the others without anyone noticing.
fn gamma_battery(
    label: &str,
    primitive: gxtb_rs::Molecule,
    replication: [usize; 3],
) -> (SupercellBattery, Vec<f64>, Vec<f64>) {
    let options = GeneratedScfOptions::default();
    let battery = SupercellBattery::build(label, primitive, replication, &options);
    battery.assert_raw_force_constant_identities(1.0e-3, 1.0e-5);
    battery.assert_gamma_annihilates_translations(1.0e-6);
    // design §14 gate (d), the SPECTRUM-UNION form (added with the suite's four
    // gap gates): the sorted union of the primitive spectra over every
    // commensurate q of this torus equals the supercell Γ spectrum. Costs no
    // SCF — both sides are the same Φ(Δ) blocks — and catches the phase
    // convention and the Δ linearization of `dynamical_matrix`, which every
    // D(q) identity leaves untouched. The 1e-3 cm⁻¹ tolerance is the acoustic
    // branches' own: ω = √λ, so a δλ at the eigensolver's floor becomes a
    // δω of order √δλ where ω ≈ 0. Calibrated on NaCl, where it measures far
    // below that; see `tests/phonon_structures_gaps.rs`.
    battery.assert_spectrum_union_folding(1.0e-3);
    let (gamma, modes) = battery.assert_q_identities([0.0; 3], 1.0e-9, 1.0e-12);
    let imaginary = imaginary_magnitude(&gamma);
    assert!(
        imaginary <= 1.0e-14,
        "{label}: D(Γ) must be real, |Im| = {imaginary:.3e}"
    );
    eprintln!(
        "PHONON {label} RAW Γ {replication:?}: [{}] cm⁻¹",
        format_frequencies(&frequencies_of(&modes))
    );
    // The acoustic/optic split comes from the EIGENVECTORS, never from sorting
    // order. NaCl's first run returned its optic triple BELOW the acoustic
    // branches, and every index-based split would have been testing the
    // acoustic zeros while claiming to test the optic multiplet.
    let (_acoustic, optic) =
        phonon_suite::assert_acoustic_split(label, &modes, &battery.primitive, 1.0);
    (battery, frequencies_of(&modes), optic)
}

/// Report the qualitative observations the suite records but does not gate.
fn report_qualitative(label: &str, optic: &[f64], literature: &str) {
    eprintln!(
        "QUALITATIVE {label}: optic branches [{}] cm⁻¹ against {literature} (REPORTED, \
         not gated — g-xTB is semi-empirical and absolute frequencies are not this \
         suite's criterion)",
        format_frequencies(optic)
    );
    let stable = optic.iter().all(|value| *value > 0.0);
    eprintln!(
        "QUALITATIVE {label}: the structure is dynamically stable, so no imaginary optic \
         branch is expected — expectation {}",
        if stable { "MET" } else { "NOT MET" }
    );
    if !stable {
        eprintln!(
            "QUALITATIVE {label}: ATTRIBUTION of the imaginary branch(es) — the candidates \
             are (a) the Γ cutoff margin, (b) the BvK torus / k mesh, (c) the fixture \
             geometry sitting off the model's own stationary point, (d) a genuine soft \
             mode. The identities this battery measured at rounding level establish that \
             the ASSEMBLY is sound — the spectrum is the model's own answer on this torus, \
             not a defect of the phonon code — but they do NOT exclude (b): on the BvK \
             route the torus IS the k mesh, [1,1,1] samples the zone at Γ only, and a \
             too-coarse mesh gives a fully self-consistent spectrum for a different, \
             finite system that satisfies every sum rule and Hermiticity identity exactly. \
             (b) is tested by TORUS COMPARISON: the torus control in this file moves NaCl's \
             optic triple by hundreds of cm⁻¹ between [1,1,1] and [2,1,1], and each \
             complex-q test prints the Γ spectrum of its doubled torus next to the \
             [1,1,1] one. (c) is measured independently by tests/phonon_equilibrium.rs \
             (residual force and pressure at the EXPERIMENTAL geometry). Only a branch \
             that survives torus doubling near the model's own minimum may be called (d)."
        );
    }
}

// ===========================================================================
// 0. The torus-shape control every degeneracy gate below depends on
// ===========================================================================

/// ATTRIBUTION CONTROL, and the reason every degeneracy gate in this suite
/// names its torus.
///
/// On paper `D(Γ) = Σ_T Φ(0, T)` is a total over all lattice translations and
/// ought to carry the full cubic point group whatever torus produced `Φ`. The
/// first calibration run found otherwise: on `[2,1,1]` NaCl's `T₁ᵤ` optic
/// triple comes out `{−254.3, −254.3, +84.6}` cm⁻¹. The mechanism is the
/// electronic response — `D(Γ)` is the RELAXED second derivative, its response
/// is a Brillouin-zone integral, and on the BvK route the torus IS the k mesh,
/// so `[2,1,1]` integrates the zone anisotropically.
///
/// This test measures the effect instead of assuming it, on a symmetric
/// `[1,1,1]` torus and an anisotropic `[2,1,1]` one, and its `[1,1,1]` leg is
/// a HARD GATE: if the cubic multiplet splits even when the torus is cubic,
/// then no k-mesh argument is available and the periodic assembly itself is
/// breaking the point group.
#[test]
#[ignore = "runtime: one [1,1,1] and one [2,1,1] NaCl analytic supercell Hessian; the \
            [2,1,1] leg alone measured 561 s on the Windows reference machine. This is \
            the attribution control for every Γ degeneracy gate in the suite"]
fn nacl_gamma_degeneracy_depends_on_the_shape_of_the_bvk_torus() {
    let mut legs = Vec::new();
    for replication in [CUBIC_TORUS, ANISOTROPIC_TORUS] {
        let (battery, frequencies, optic) = gamma_battery(
            "rocksalt NaCl (torus control)",
            fixtures::rocksalt_nacl(),
            replication,
        );
        let optic_split = optic.last().expect("optic") - optic[0];
        eprintln!(
            "TORUS CONTROL NaCl {replication:?}: optic triple spread {optic_split:.3} cm⁻¹, \
             Hessian {:.1} s",
            battery.seconds
        );
        legs.push((replication, optic_split, frequencies));
    }
    let symmetric = &legs[0];
    let anisotropic = &legs[1];
    eprintln!(
        "TORUS CONTROL NaCl: optic-triple spread {:.3} cm⁻¹ on the SYMMETRIC {:?} torus vs \
         {:.3} cm⁻¹ on the anisotropic {:?} torus",
        symmetric.1, symmetric.0, anisotropic.1, anisotropic.0
    );
    assert!(
        symmetric.1 < 1.0,
        "rocksalt NaCl on the SYMMETRIC {:?} torus splits its T₁ᵤ optic triple by \
         {:.3} cm⁻¹ ([{}] cm⁻¹). The k mesh is cubic here, so no sampling argument \
         explains it: the periodic assembly is breaking the cubic point group. That is an \
         implementation defect, not a parameterization limit.",
        symmetric.0,
        symmetric.1,
        format_frequencies(&symmetric.2)
    );
    // NON-VACUITY: if the anisotropic torus did NOT split the multiplet, the
    // control would be measuring nothing and the whole torus rule would be
    // unmotivated. Recorded as a report rather than an assertion, because a
    // future k-mesh symmetrization landing upstream would legitimately make
    // the split vanish — and that would be good news, not a failure.
    eprintln!(
        "TORUS CONTROL NaCl: the anisotropic torus {} the multiplet ({:.3} cm⁻¹). The \
         degeneracy gates in this suite therefore run on point-group-preserving tori \
         only; if this number ever drops to the symmetric one, the restriction can be \
         lifted.",
        if anisotropic.1 > 20.0 * symmetric.1.max(1.0e-3) {
            "SPLITS"
        } else {
            "does not split"
        },
        anisotropic.1
    );
}

/// THE ATTRIBUTION GATE for the torus effect above: doubling `a₁` and doubling
/// `a₂` must give the SAME spectrum.
///
/// The fcc primitive vectors of rocksalt are permuted by the three-fold
/// rotation about `[111]`, and the two-atom basis is invariant under it, so
/// `[2,1,1]`, `[1,2,1]` and `[1,1,2]` describe the SAME physical calculation
/// under a relabelling of equivalent axes. Their frequency sets must therefore
/// be identical to solver precision — for any parameterization, and regardless
/// of how anisotropic the sampling is.
///
/// This is what separates the two readings of the split the control above
/// measures:
///
/// - if the three tori agree, the `2 + 1` split is a consistent consequence of
///   sampling the zone anisotropically — a k-mesh property of the BvK route,
///   and the reason degeneracy gates are restricted to symmetric tori;
/// - if they DISAGREE, something in the periodic assembly treats the first
///   lattice vector differently from the second, which is a defect no sampling
///   argument explains.
///
/// Neither reading is assumed: the test asserts the identity and lets the
/// result decide.
#[test]
#[ignore = "runtime: two [2,1,1]-sized NaCl analytic supercell Hessians (4 atoms each; \
            561 s measured per leg on the Windows reference machine)"]
fn rocksalt_spectra_are_invariant_under_relabelling_equivalent_lattice_axes() {
    let (_, along_a1, _) = gamma_battery(
        "rocksalt NaCl (double a₁)",
        fixtures::rocksalt_nacl(),
        [2, 1, 1],
    );
    let (_, along_a2, _) = gamma_battery(
        "rocksalt NaCl (double a₂)",
        fixtures::rocksalt_nacl(),
        [1, 2, 1],
    );
    let gap = phonon_suite::worst_frequency_gap(&along_a1, &along_a2);
    eprintln!(
        "AXIS RELABELLING NaCl: [2,1,1] Γ [{}] cm⁻¹",
        format_frequencies(&along_a1)
    );
    eprintln!(
        "AXIS RELABELLING NaCl: [1,2,1] Γ [{}] cm⁻¹ (worst difference {gap:.4} cm⁻¹)",
        format_frequencies(&along_a2)
    );
    assert!(
        gap < 0.5,
        "doubling a₁ and doubling a₂ give spectra differing by {gap:.4} cm⁻¹. The fcc \
         primitive vectors of rocksalt are exchanged by the three-fold rotation about \
         [111] and the two-atom basis is invariant under it, so these two runs are the \
         SAME calculation with the axes relabelled. A difference means the periodic \
         assembly treats the first lattice vector differently from the second — an \
         implementation defect that no k-mesh or parameterization argument explains."
    );
}

// ===========================================================================
// 1. Rocksalt — NaCl
// ===========================================================================

/// Structure 1, the ideal cell on the symmetric torus.
///
/// `Fm-3m` with two atoms puts both `Γ` triples in `T₁ᵤ`: three acoustic and
/// three optic branches, each threefold degenerate. No parameterization can
/// change the dimension of an irreducible representation, so a split there is
/// an implementation defect and is gated as one.
#[test]
#[ignore = "runtime: one [1,1,1] NaCl analytic supercell Hessian (2 atoms); measured 141 s \
            uncontended and 546 s at machine load ~70 on 16 cores (WSL release) — the \
            cheapest Γ battery in the suite, and the factor of four between the two numbers \
            is why every other reason string says which it is"]
fn rocksalt_nacl_identities_and_cubic_degeneracy() {
    let (battery, _, optic) =
        gamma_battery("rocksalt NaCl", fixtures::rocksalt_nacl(), CUBIC_TORUS);

    // ---- HARD GATE: the cubic degeneracy, on the RAW matrix ----------------
    // TIGHTENED from 1.0 to the design §14 target of 0.05 cm⁻¹. The
    // clustering window was never a measurement: it admits a multiplet split by
    // 0.9 cm⁻¹. `tests/phonon_structures_gaps.rs::the_degeneracy_floor_of_every_structure_is_measured`
    // MEASURES the worst splitting INSIDE the multiplet at this fixture's own SCF
    // settings — NaCl 1.262492e-10, ZnS 6.025402e-10, CaF2 1.223270e-10 cm⁻¹ — so
    // 0.05 leaves eight orders of headroom and the old 1.0 was hiding nine.
    assert_degeneracies("rocksalt NaCl Γ optic (T₁ᵤ)", &optic, &[3], 0.05, 0.0);
    // Non-vacuity: the optic triple must be a DISTINCT level from the acoustic
    // zeros, or "it is threefold degenerate" is a statement about six modes
    // that all happen to be at the same place.
    let separation = optic[0].abs();
    eprintln!(
        "PHONON rocksalt NaCl: the optic level sits {separation:.3} cm⁻¹ from the acoustic \
         zeros"
    );
    assert!(
        separation > 20.0,
        "the optic triple is only {separation:.3} cm⁻¹ from the acoustic branches, so the \
         degeneracy assertion above is not distinguishing them"
    );

    // ---- QUALITATIVE -------------------------------------------------------
    let (projected, removed) = battery.projected();
    let projected_gamma =
        gxtb_rs::phonon::dynmat::dynamical_matrix(&projected, &battery.primitive, [0.0; 3])
            .expect("projected D(Γ)");
    let projected_frequencies =
        gxtb_rs::phonon::dynmat::frequencies_cm(&projected_gamma).expect("projected Γ");
    eprintln!(
        "PHONON rocksalt NaCl PROJECTED Γ (ASR removed {removed:.3e}): [{}] cm⁻¹",
        format_frequencies(&projected_frequencies)
    );
    report_qualitative(
        "rocksalt NaCl",
        &optic,
        "the experimental TO(Γ) ≈ 164 cm⁻¹ and LO(Γ) ≈ 264 cm⁻¹",
    );
}

/// Structure 1, the complex-`q` identities on the anisotropic torus.
///
/// Split out from the degeneracy gate on purpose: this torus samples the zone
/// anisotropically, so it may NOT carry a degeneracy claim — but Hermiticity,
/// time reversal and reality at a real-phase `q` are indifferent to the point
/// group and are exactly what a torus with a non-trivial `q` is for.
///
/// Recorded honestly: `q = 0` and `q = ½` both have phases `±1`, so this pair
/// is structurally BLIND to a conjugation error. The gate that is not is the
/// DFPT quarter-zone identity below.
#[test]
#[ignore = "runtime: one [2,1,1] NaCl analytic supercell Hessian (4 atoms); measured \
            561 s on the Windows reference machine"]
fn rocksalt_nacl_complex_wavevector_identities() {
    let options = GeneratedScfOptions::default();
    let battery = SupercellBattery::build(
        "rocksalt NaCl",
        fixtures::rocksalt_nacl(),
        ANISOTROPIC_TORUS,
        &options,
    );
    battery.assert_raw_force_constant_identities(1.0e-3, 1.0e-5);
    battery.assert_gamma_annihilates_translations(1.0e-6);
    battery.assert_spectrum_union_folding(1.0e-3);
    let (gamma, gamma_modes) = battery.assert_q_identities([0.0; 3], 1.0e-9, 1.0e-12);
    let (half, half_modes) = battery.assert_q_identities([0.5, 0.0, 0.0], 1.0e-9, 1.0e-12);
    for (label, dynamical) in [("q=0", &gamma), ("q=½", &half)] {
        let imaginary = imaginary_magnitude(dynamical);
        eprintln!("PHONON rocksalt NaCl {label}: |Im D| = {imaginary:.3e} (phases are ±1)");
        assert!(
            imaginary <= 1.0e-14,
            "rocksalt NaCl {label}: D(q) has an imaginary part {imaginary:.3e} at a \
             wavevector whose phases are all ±1"
        );
    }
    let gamma_frequencies = frequencies_of(&gamma_modes);
    let half_frequencies = frequencies_of(&half_modes);
    eprintln!(
        "PHONON rocksalt NaCl {ANISOTROPIC_TORUS:?} RAW Γ: [{}] cm⁻¹",
        format_frequencies(&gamma_frequencies)
    );
    eprintln!(
        "PHONON rocksalt NaCl {ANISOTROPIC_TORUS:?} RAW q=½ (L point): [{}] cm⁻¹",
        format_frequencies(&half_frequencies)
    );

    // ---- QUALITATIVE: the sign of the acoustic dispersion -------------------
    //
    // The Γ end of this comparison comes from the EIGENVECTORS, not from
    // `gamma_frequencies[..3]`. On this torus the three lowest Γ branches are
    // {−254.34, −254.34, −0.00} cm⁻¹ — two of them optic — so an index-based
    // "the acoustic branches are the three lowest" reports the optic pair's
    // magnitude as the acoustic scale and gets the comparison for the wrong
    // reason. That is the same trap `split_acoustic_optic` exists to close at
    // Γ, and it applies to a REPORTED number exactly as it does to a gated one.
    //
    // Away from Γ no such classification exists — rigid translation is not an
    // eigenvector at q ≠ 0 — so the zone-boundary end is stated as what it is:
    // the three lowest branches, whatever they turn out to be. The physical
    // expectation is then sharp: the acoustic branches leave Γ at exactly zero
    // and rise, so at the zone boundary the three lowest must be POSITIVE.
    let (acoustic_gamma_branches, _, translational_weight) =
        phonon_suite::split_acoustic_optic(&gamma_modes, &battery.primitive);
    assert!(
        (translational_weight - 3.0).abs() < 1.0e-6,
        "rocksalt NaCl {ANISOTROPIC_TORUS:?}: the rigid translations are spread over more \
         than three Γ branches (weight {translational_weight:.6} of 3), so the acoustic \
         classification below is not well defined"
    );
    let acoustic_gamma = acoustic_gamma_branches
        .iter()
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    let lowest_three: Vec<f64> = half_frequencies[..3].to_vec();
    let rises = lowest_three.iter().all(|value| *value > acoustic_gamma);
    eprintln!(
        "QUALITATIVE rocksalt NaCl: acoustic dispersion sign — the three TRANSLATIONAL Γ \
         branches (selected by eigenvector, not by index) are [{}] cm⁻¹, i.e. |ω| ≤ \
         {acoustic_gamma:.2}; the three lowest branches at the zone boundary are [{}] cm⁻¹. \
         The acoustic branches leave Γ at zero and must RISE, so all three of those must be \
         positive: expectation {} (REPORTED, not gated). The Γ spectrum on this torus is \
         [{}] cm⁻¹ — two of its three LOWEST branches are optic, which is why this \
         comparison may not be made by index",
        format_frequencies(&acoustic_gamma_branches),
        format_frequencies(&lowest_three),
        if rises { "MET" } else { "NOT MET" },
        format_frequencies(&gamma_frequencies)
    );
}

/// Structure 1, the distorted partner: the falsifier the ideal cell cannot be.
///
/// In ideal rocksalt every atom is an inversion centre, which the project's
/// history records as making the charge-flow contribution to `Z*` vanish by
/// symmetry. An implementation that computed that term wrongly — or omitted
/// it — is then INDISTINGUISHABLE from a correct one on the ideal cell.
/// Pushing the Cl sublattice off its centre switches the term on, and the
/// identity battery is re-run on the lower-symmetry crystal where the cubic
/// multiplets no longer hide anything either.
///
/// No degeneracy is gated here: the distortion destroys the cubic multiplets
/// on purpose, and asserting a pattern the fixture does not have would test
/// the distortion rather than the code. What IS gated is that the distortion
/// actually removed the degeneracy — otherwise the ideal/distorted pairing
/// proves nothing the ideal cell alone does not.
#[test]
#[ignore = "runtime: two [1,1,1] NaCl analytic supercell Hessians (2 atoms each); measured \
            282 s uncontended (2 x 141 s) and 1255 s at machine load ~80 on 16 cores \
            (distorted 608 s, ideal 646 s; WSL release)"]
fn distorted_rocksalt_keeps_the_identities_without_the_symmetry() {
    let (_, _, distorted_optic) = gamma_battery(
        "rocksalt NaCl (distorted)",
        fixtures::rocksalt_nacl_distorted(0.20),
        CUBIC_TORUS,
    );
    let (_, _, ideal_optic) = gamma_battery(
        "rocksalt NaCl (ideal, split reference)",
        fixtures::rocksalt_nacl(),
        CUBIC_TORUS,
    );
    let ideal_split = ideal_optic.last().expect("optic") - ideal_optic[0];
    let distorted_split = distorted_optic.last().expect("optic") - distorted_optic[0];
    eprintln!(
        "PHONON rocksalt: Γ optic triple spread {ideal_split:.3} cm⁻¹ ideal vs \
         {distorted_split:.3} cm⁻¹ distorted"
    );
    assert!(
        distorted_split > 20.0 * ideal_split.max(1.0e-3),
        "the distortion did not lift the cubic optic degeneracy ({distorted_split:.3} vs \
         {ideal_split:.3} cm⁻¹) — the inversion-centre falsifier is then vacuous, because \
         the distorted fixture is doing nothing the ideal one does not"
    );
}

// ===========================================================================
// 2. Zincblende — ZnS
// ===========================================================================

/// Structure 2: cubic like rocksalt, but `F-43m` has NO inversion centre.
///
/// The pairing with rocksalt is the point. Rocksalt removes the `Z*` charge-flow
/// term by symmetry; zincblende does not, so running the same identity battery
/// on both separates "the term is correct" from "the term is never exercised".
/// The `Γ` optic branch is still `T₂` and therefore still threefold, so the
/// degeneracy gate loses none of its teeth.
#[test]
#[ignore = "runtime: one [1,1,1] ZnS analytic supercell Hessian (2 atoms); measured 413 s \
            (Windows release, sharing the machine with two other phonon runs)"]
fn zincblende_zns_identities_and_cubic_degeneracy() {
    let (_, _, optic) = gamma_battery("zincblende ZnS", fixtures::zincblende_zns(), CUBIC_TORUS);
    // TIGHTENED from 1.0 to the design §14 target of 0.05 cm⁻¹. The
    // clustering window was never a measurement: it admits a multiplet split by
    // 0.9 cm⁻¹. `tests/phonon_structures_gaps.rs::the_degeneracy_floor_of_every_structure_is_measured`
    // MEASURES the worst splitting INSIDE the multiplet at this fixture's own SCF
    // settings — NaCl 1.262492e-10, ZnS 6.025402e-10, CaF2 1.223270e-10 cm⁻¹ — so
    // 0.05 leaves eight orders of headroom and the old 1.0 was hiding nine.
    assert_degeneracies("zincblende ZnS Γ optic (T₂)", &optic, &[3], 0.05, 0.0);
    let separation = optic[0].abs();
    eprintln!(
        "PHONON zincblende ZnS: the optic level sits {separation:.3} cm⁻¹ from the acoustic \
         zeros"
    );
    assert!(
        separation > 20.0,
        "the ZnS optic triple is only {separation:.3} cm⁻¹ from the acoustic branches, so \
         the degeneracy assertion is not distinguishing them"
    );
    report_qualitative(
        "zincblende ZnS",
        &optic,
        "the experimental TO(Γ) ≈ 274 cm⁻¹ and LO(Γ) ≈ 352 cm⁻¹",
    );
}

/// Structure 2 at a non-trivial `q`, on the anisotropic torus. Same division
/// of labour as `rocksalt_nacl_complex_wavevector_identities`: identities
/// only, no degeneracy claim.
#[test]
#[ignore = "runtime: one [2,1,1] ZnS analytic supercell Hessian (4 atoms); measured 3306 s \
            at machine load ~100 on 16 cores (WSL release; the NaCl [2,1,1] Hessian of the \
            same size is 550 s uncontended)"]
fn zincblende_zns_complex_wavevector_identities() {
    let options = GeneratedScfOptions::default();
    let battery = SupercellBattery::build(
        "zincblende ZnS",
        fixtures::zincblende_zns(),
        ANISOTROPIC_TORUS,
        &options,
    );
    battery.assert_raw_force_constant_identities(1.0e-3, 1.0e-5);
    battery.assert_gamma_annihilates_translations(1.0e-6);
    battery.assert_spectrum_union_folding(1.0e-3);
    let (_, gamma_modes) = battery.assert_q_identities([0.0; 3], 1.0e-9, 1.0e-12);
    let (half, half_modes) = battery.assert_q_identities([0.5, 0.0, 0.0], 1.0e-9, 1.0e-12);
    assert!(
        imaginary_magnitude(&half) <= 1.0e-14,
        "q=½ has phases ±1: D must be real, {:.3e}",
        imaginary_magnitude(&half)
    );
    // The Γ spectrum of the DOUBLED torus is the k-mesh attribution number for
    // the [1,1,1] battery's imaginary branches (see `report_qualitative`).
    eprintln!(
        "PHONON zincblende ZnS {ANISOTROPIC_TORUS:?} RAW Γ (torus comparison): [{}] cm⁻¹",
        format_frequencies(&frequencies_of(&gamma_modes))
    );
    eprintln!(
        "PHONON zincblende ZnS {ANISOTROPIC_TORUS:?} RAW q=½: [{}] cm⁻¹",
        format_frequencies(&frequencies_of(&half_modes))
    );
}

// ===========================================================================
// 3. Fluorite — CaF₂
// ===========================================================================

/// Structure 3: `1:2` stoichiometry, and nine branches in THREE threefold
/// multiplets.
///
/// `Fm-3m` with three atoms gives `Γ = T₁ᵤ(acoustic) + T₂g + T₁ᵤ(optic)`. That
/// is a strictly stronger degeneracy statement than either two-atom fixture
/// makes: an error that split one multiplet while leaving another intact is
/// invisible on six branches and visible here.
///
/// The other reason fluorite is in the list is negative: `Σ_κ Z*_κ = 0` is
/// satisfied by the nominal ionic charges `(+2, −1, −1)` alone, so it would
/// pass for an implementation with NO electronic response. The falsifier that
/// actually matters is in `fluorite_born_charges_are_not_the_response_free_answer`.
#[test]
#[ignore = "runtime: one [1,1,1] CaF2 analytic supercell Hessian (3 atoms); measured 773 s \
            (Windows release, contended) and 1697 s on WSL at machine load ~85 on 16 cores"]
fn fluorite_caf2_identities_and_three_threefold_multiplets() {
    let (_, _, optic) = gamma_battery("fluorite CaF2", fixtures::fluorite_caf2(), CUBIC_TORUS);
    // TWO threefold optic multiplets (T₂g and T₁ᵤ) — a strictly stronger claim
    // than either two-atom fixture makes, because an error that splits one
    // multiplet while leaving the other intact is invisible on six branches.
    // TIGHTENED from 1.0 to the design §14 target of 0.05 cm⁻¹. The
    // clustering window was never a measurement: it admits a multiplet split by
    // 0.9 cm⁻¹. `tests/phonon_structures_gaps.rs::the_degeneracy_floor_of_every_structure_is_measured`
    // MEASURES the worst splitting INSIDE the multiplet at this fixture's own SCF
    // settings — NaCl 1.262492e-10, ZnS 6.025402e-10, CaF2 1.223270e-10 cm⁻¹ — so
    // 0.05 leaves eight orders of headroom and the old 1.0 was hiding nine.
    assert_degeneracies(
        "fluorite CaF2 Γ optic (T₂g + T₁ᵤ)",
        &optic,
        &[3, 3],
        0.05,
        20.0,
    );
    report_qualitative(
        "fluorite CaF2",
        &optic,
        "the experimental T₂g (Raman) ≈ 322 cm⁻¹ and TO ≈ 257 cm⁻¹",
    );
    eprintln!(
        "QUALITATIVE fluorite CaF2: the two optic multiplets sit at {:.1} and {:.1} cm⁻¹, \
         a gap of {:.1} cm⁻¹; experiment puts the Raman T₂g ABOVE the IR TO by ~65 cm⁻¹ \
         (REPORTED, not gated — which of the two lies lower is a parameterization \
         question, that there are exactly two threefold multiplets is not)",
        optic[0],
        optic[3],
        optic[3] - optic[0]
    );
}

/// Structure 3 at a non-trivial `q`: identities only, anisotropic torus.
#[test]
#[ignore = "runtime: one [2,1,1] CaF2 analytic supercell Hessian (6 atoms); measured 4385 s \
            (WSL release, machine shared with four other phonon runs, load ~90 on 16 cores)"]
fn fluorite_caf2_complex_wavevector_identities() {
    let options = GeneratedScfOptions::default();
    let battery = SupercellBattery::build(
        "fluorite CaF2",
        fixtures::fluorite_caf2(),
        ANISOTROPIC_TORUS,
        &options,
    );
    battery.assert_raw_force_constant_identities(1.0e-3, 1.0e-5);
    battery.assert_gamma_annihilates_translations(1.0e-6);
    battery.assert_spectrum_union_folding(1.0e-3);
    let (_, gamma_modes) = battery.assert_q_identities([0.0; 3], 1.0e-9, 1.0e-12);
    let (half, half_modes) = battery.assert_q_identities([0.5, 0.0, 0.0], 1.0e-9, 1.0e-12);
    assert!(
        imaginary_magnitude(&half) <= 1.0e-14,
        "q=½ has phases ±1: D must be real, {:.3e}",
        imaginary_magnitude(&half)
    );
    eprintln!(
        "PHONON fluorite CaF2 {ANISOTROPIC_TORUS:?} RAW Γ (torus comparison): [{}] cm⁻¹",
        format_frequencies(&frequencies_of(&gamma_modes))
    );
    let half_frequencies = frequencies_of(&half_modes);
    eprintln!(
        "PHONON fluorite CaF2 {ANISOTROPIC_TORUS:?} RAW q=½ (L point): [{}] cm⁻¹",
        format_frequencies(&half_frequencies)
    );
    let (multiplets, gap) = degeneracy_signature(&half_frequencies, 1.0);
    eprintln!(
        "PHONON fluorite CaF2 q=½: multiplet sizes {:?}, smallest adjacent gap {gap:.3} \
         cm⁻¹ (REPORTED, not gated: this torus samples the zone anisotropically, so its \
         multiplets are not a symmetry statement)",
        multiplets.iter().map(|m| m.size).collect::<Vec<_>>()
    );
}

// ===========================================================================
// Two-route agreement and the supercell-folding identity
// ===========================================================================

/// THE TWO-ROUTE GATE on the ionic flagship: the analytic supercell Hessian
/// against an INDEPENDENT frozen-phonon finite difference, compared where it
/// matters — frequencies at every commensurate `q`.
///
/// The two routes share only the SCF settings: one differentiates the energy
/// analytically through the CPHF response, the other displaces atoms and
/// finite-differences the forces. An error in either shows up here; an error
/// they SHARE (a wrong image set, say) does not, which is precisely why the
/// reference-free sum rules above are run alongside rather than instead.
#[test]
#[ignore = "runtime: measured 1570 s total on the Windows reference machine while two \
            other phonon runs shared it (analytic [2,1,1] Hessian 1511 s — 550 s \
            uncontended on WSL — plus a frozen-phonon finite difference over 24 displaced \
            supercell gradients, which costs only 58 s: the FD reference is the CHEAP \
            half of this gate)"]
fn rocksalt_nacl_analytic_and_frozen_phonon_agree() {
    use gxtb_rs::phonon::dynmat::{apply_acoustic_sum_rule, dynamical_matrix, frequencies_cm};
    use gxtb_rs::phonon::frozen_phonon::{DEFAULT_STEP, frozen_phonon_force_constants};

    let calc = phonon_suite::calculator();
    let primitive = fixtures::rocksalt_nacl();
    let options = GeneratedScfOptions::default();
    let started = std::time::Instant::now();

    let battery = SupercellBattery::build(
        "rocksalt NaCl",
        primitive.clone(),
        ANISOTROPIC_TORUS,
        &options,
    );
    battery.assert_raw_force_constant_identities(1.0e-3, 1.0e-5);
    let (mut analytic, removed) = battery.projected();

    let frozen_started = std::time::Instant::now();
    let (mut frozen, _) =
        frozen_phonon_force_constants(&calc, &primitive, ANISOTROPIC_TORUS, &options, DEFAULT_STEP)
            .expect("frozen-phonon force constants");
    let frozen_seconds = frozen_started.elapsed().as_secs_f64();
    // The FD route's own symmetrization residual, measured BEFORE it is used.
    eprintln!(
        "PHONON rocksalt NaCl frozen phonon: {frozen_seconds:.1} s, symmetrization \
         residual {:?}, translation invariance {:?}",
        frozen.symmetrization_residual, frozen.translation_invariance
    );
    let frozen_removed = apply_acoustic_sum_rule(&mut frozen);
    eprintln!(
        "PHONON rocksalt NaCl: ASR removed {removed:.3e} (analytic) vs \
         {frozen_removed:.3e} Eh/bohr² (frozen phonon)"
    );

    let mut worst_gap = 0.0f64;
    for q in [[0.0f64, 0.0, 0.0], [0.5, 0.0, 0.0]] {
        let mine =
            frequencies_cm(&dynamical_matrix(&analytic, &primitive, q).expect("analytic D(q)"))
                .expect("analytic frequencies");
        let theirs =
            frequencies_cm(&dynamical_matrix(&frozen, &primitive, q).expect("frozen D(q)"))
                .expect("frozen frequencies");
        let gap = phonon_suite::worst_frequency_gap(&mine, &theirs);
        worst_gap = worst_gap.max(gap);
        eprintln!(
            "PHONON rocksalt NaCl q={q:?}: analytic [{}] cm⁻¹",
            format_frequencies(&mine)
        );
        eprintln!(
            "PHONON rocksalt NaCl q={q:?}: frozen   [{}] cm⁻¹ (worst gap {gap:.4} cm⁻¹)",
            format_frequencies(&theirs)
        );
    }
    eprintln!(
        "PHONON rocksalt NaCl two-route: worst frequency gap {worst_gap:.4} cm⁻¹ over both \
         commensurate q, total {:.1} s",
        started.elapsed().as_secs_f64()
    );
    assert!(
        worst_gap < 1.0,
        "the analytic and frozen-phonon routes disagree by {worst_gap:.4} cm⁻¹ — they \
         share only the SCF settings, so a gap this size is one of the two being wrong"
    );
    // Keep `analytic` used after the loop so a future edit cannot quietly drop
    // the projection it carries.
    let _ = apply_acoustic_sum_rule(&mut analytic);
}

/// THE SUPERCELL-FOLDING IDENTITY on a real crystal: the per-`q` analytic DFPT
/// assembly `dfpt::dynmat_q` against the same `q` obtained by folding a REAL
/// supercell Hessian.
///
/// This is the strongest gate the phonon stack has, for a reason the other
/// gates cannot supply: a wrong `e^{iq·T}` phase leaves `D(q)` Hermitian and
/// its frequencies real, so Hermiticity, reality and the sum rules ALL pass
/// with a conjugation error in place. Only an identity against a route that
/// shares nothing but the SCF can catch one — and only at a `q` whose phase is
/// genuinely complex, which is why this runs at `q = ¼` on a `[4,1,1]` torus
/// and asserts that the reference's imaginary part is non-vanishing BEFORE it
/// compares.
///
/// `tests/dynmat_q.rs` closes the same identity on a LiH chain. Running it on
/// rocksalt adds what a one-dimensional chain cannot: a three-dimensional
/// Ewald sum, fcc image ties, and ionic charges.
#[test]
#[ignore = "runtime: one [4,1,1] NaCl analytic supercell Hessian plus three per-q complex \
            DFPT solves; cost NOT YET MEASURED, run tools/scripts/phonon_suite_calibration.sh — the most expensive gate in the suite"]
fn rocksalt_nacl_dfpt_matches_the_supercell_folding_at_a_complex_phase() {
    use gxtb_rs::dfpt::dynmat_q::{DynmatQInputs, dynamical_matrix_q, fourier_force_constants};
    use gxtb_rs::phonon::dynmat::force_constants_from_supercell;
    use gxtb_rs::response::ResponseSolverConfig;

    let calc = phonon_suite::calculator();
    let primitive = fixtures::rocksalt_nacl();
    let options = GeneratedScfOptions::default();
    let config = ResponseSolverConfig::default();
    let replication = [4usize, 1, 1];
    let started = std::time::Instant::now();

    let (fc, _) = force_constants_from_supercell(&calc, &primitive, replication, &options)
        .expect("[4,1,1] supercell force constants");
    let mut inputs = DynmatQInputs::build(&calc, &primitive, replication, &options)
        .expect("q-independent DFPT inputs");

    let quarter = dynamical_matrix_q(&mut inputs, [0.25, 0.0, 0.0], &config).expect("D(¼)");
    let (want_real, want_imag) =
        fourier_force_constants(&fc, [0.25, 0.0, 0.0]).expect("folded reference at q = ¼");
    let (worst, scale) =
        phonon_suite::compare_complex(&quarter.real, &quarter.imag, &want_real, &want_imag);
    let reference_imaginary = want_imag
        .data()
        .iter()
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    eprintln!(
        "PHONON rocksalt NaCl q=¼ [4,1,1]: worst |D_DFPT − D_supercell| = {worst:.3e} \
         Eh/bohr² against {scale:.3e}; |Im D_DFPT| = {:.3e}, |Im D_supercell| = \
         {reference_imaginary:.3e}; Hermiticity {:.3e}, CG residual {:.3e} ({} iterations, \
         converged {}), provenance {:?}, total {:.1} s",
        quarter.imaginary_magnitude,
        quarter.hermiticity,
        quarter.residual,
        quarter.iterations,
        quarter.converged,
        quarter.provenance,
        started.elapsed().as_secs_f64()
    );
    assert!(
        quarter.converged,
        "the q=¼ solve did not converge: {:?}",
        quarter.warnings
    );
    assert!(scale > 1.0e-3, "vacuous q=¼ reference");
    // NON-VACUITY: without a genuinely complex phase this gate proves nothing.
    assert!(
        reference_imaginary > 1.0e-5,
        "the q=¼ reference is real ({reference_imaginary:.3e}) — this fixture cannot see \
         a conjugation error, and the gate below would be decoration"
    );
    assert!(
        quarter.imaginary_magnitude > 0.1 * reference_imaginary,
        "the DFPT D(¼) imaginary part vanished ({:.3e} against {reference_imaginary:.3e}): \
         the complex phase never reached the assembly",
        quarter.imaginary_magnitude
    );
    assert!(
        quarter.hermiticity <= 1.0e-9,
        "D(¼) is not Hermitian: {:.3e}",
        quarter.hermiticity
    );
    assert!(
        worst <= 1.0e-6,
        "the q=¼ DFPT D(q) disagrees with the supercell folding by {worst:.3e} Eh/bohr² — \
         at phases ±i this IS the phase convention"
    );

    // ---- HARD GATE: time reversal between INDEPENDENT solves ---------------
    let three_quarters = dynamical_matrix_q(&mut inputs, [0.75, 0.0, 0.0], &config).expect("D(¾)");
    let mut reversal = 0.0f64;
    for row in 0..quarter.real.nrows() {
        for column in 0..quarter.real.ncols() {
            reversal = reversal
                .max((three_quarters.real[(row, column)] - quarter.real[(row, column)]).abs());
            reversal = reversal
                .max((three_quarters.imag[(row, column)] + quarter.imag[(row, column)]).abs());
        }
    }
    eprintln!(
        "PHONON rocksalt NaCl time reversal (independent DFPT solves at ±¼): \
         worst |D(−q) − D(q)*| = {reversal:.3e} Eh/bohr²"
    );
    assert!(three_quarters.converged, "the q=¾ solve did not converge");
    assert!(
        reversal <= 1.0e-9,
        "time reversal is broken by {reversal:.3e} Eh/bohr². Unlike the supercell-route \
         version of this check, nothing here conjugates one wavevector into the other: \
         the two were assembled by independent complex CPHF solves"
    );
}

// ===========================================================================
// LO–TO splitting
// ===========================================================================

/// The LO–TO gate for a CUBIC diatomic crystal, and why it is an identity
/// rather than a comparison.
///
/// The non-analytic term is the rank-one dyadic
/// `(4π/V) (q̂·Z*_κ)(q̂·Z*_κ') / (q̂·ε∞·q̂)`. In a cubic crystal symmetry forces
/// `Z*_κ = z_κ·I` and `ε∞ = ε·I`, and the dyadic then reduces to
/// `(4π z_κ z_κ' / Vε) q̂_α q̂_β` — a rank-one matrix whose NON-ZERO eigenvalue
/// is `4π z² / Vε`, independent of `q̂`. So:
///
/// - `ω_LO` must be the SAME along `[100]`, `[110]` and `[111]`, and
/// - the two transverse branches must be left exactly where the analytic
///   `D(Γ)` put them.
///
/// Both are consequences of cubic symmetry alone and hold for any
/// parameterization, so both are HARD GATES. The SIZE of `ω_LO − ω_TO`, and
/// its comparison with the experimental ~100 cm⁻¹, is reported and not gated.
///
/// Everything runs on the symmetric `[1,1,1]` torus: an anisotropic k mesh
/// makes `Z*` and `ε∞` anisotropic (the same mechanism the torus control
/// measures), which would break the isotropy this gate is about — and the
/// isotropy of `Z*` is therefore asserted before it is used.
#[test]
#[ignore = "runtime: one [1,1,1] NaCl analytic supercell Hessian, one Z_model build \
            (3N CPHF solves) and one dielectric response; measured 1954 s total (Hessian \
            1747 s at machine load ~90 on 16 cores — the same Hessian is 141 s uncontended; \
            WSL release)"]
fn rocksalt_lo_to_splitting_is_direction_independent_in_a_cubic_crystal() {
    use gxtb_rs::phonon::dd_split::{BornCharges, DipoleDipoleSplit};
    use gxtb_rs::phonon::dynmat::{dynamical_matrix, frequencies_cm};
    use gxtb_rs::response::ResponseSolverConfig;

    let calc = phonon_suite::calculator();
    let primitive = fixtures::rocksalt_nacl();
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    let started = std::time::Instant::now();

    // ---- Z*, on the symmetric torus ----------------------------------------
    let model = gxtb_rs::phonon::nac::model_born_charges(&calc, &primitive, CUBIC_TORUS, &options)
        .expect("Z_model");
    eprintln!(
        "PHONON rocksalt NaCl Z_model {CUBIC_TORUS:?}: raw Z*(Na) {:?}, raw Z*(Cl) {:?}, \
         static charges {:?}, ASR removed {:.3e} e",
        model.raw_tensors[0],
        model.raw_tensors[1],
        model.static_charges,
        model.born.asr_removed()
    );
    // HARD GATE: cubic symmetry forces Z* to be isotropic. Asserted before the
    // tensors are used, because the direction-independence gate below is a
    // statement ABOUT that isotropy and would be circular otherwise.
    for (atom, tensor) in model.raw_tensors.iter().enumerate() {
        let trace = (tensor[0][0] + tensor[1][1] + tensor[2][2]) / 3.0;
        let mut anisotropy = 0.0f64;
        for alpha in 0..3 {
            for beta in 0..3 {
                let isotropic = if alpha == beta { trace } else { 0.0 };
                anisotropy = anisotropy.max((tensor[alpha][beta] - isotropic).abs());
            }
        }
        eprintln!(
            "PHONON rocksalt NaCl: Z*(atom {atom}) isotropic part {trace:.4} e, anisotropy \
             {anisotropy:.3e} e"
        );
        assert!(
            anisotropy <= 1.0e-4 * trace.abs().max(1.0e-2),
            "atom {atom}: Z* has anisotropy {anisotropy:.3e} e about an isotropic part of \
             {trace:.4} e. In Fm-3m the site symmetry is m-3m, which admits ONLY an \
             isotropic tensor — this is a symmetry violation, not a parameterization issue"
        );
    }

    // ---- ε∞, on the same torus ---------------------------------------------
    let supercell =
        gxtb_rs::phonon::supercell::build_supercell(&primitive, CUBIC_TORUS).expect("supercell");
    let mut state = calc
        .generate_scf_state(&supercell.molecule, options.clone())
        .expect("supercell SCF");
    let dielectric = gxtb_rs::dfpt::field::dielectric_response(
        &mut state,
        &supercell.molecule,
        CUBIC_TORUS,
        &options,
        &ResponseSolverConfig::default(),
        None,
    )
    .expect("dielectric response");
    eprintln!(
        "PHONON rocksalt NaCl ε∞ {CUBIC_TORUS:?}: {:?}, V = {:.3} bohr³, converged {}, \
         residual {:.3e}",
        dielectric.epsilon_infinity, dielectric.volume, dielectric.converged, dielectric.residual
    );
    assert!(dielectric.converged, "the field response did not converge");

    // ---- the non-analytic term along three inequivalent directions ---------
    let (battery, _, _) = gamma_battery("rocksalt NaCl (LO–TO)", primitive.clone(), CUBIC_TORUS);
    let (projected, _) = battery.projected();
    let analytic_gamma =
        dynamical_matrix(&projected, &primitive, [0.0; 3]).expect("projected D(Γ)");
    let transverse = frequencies_cm(&analytic_gamma).expect("TO frequencies");

    let lattice = primitive.cell().expect("cell").clone();
    let positions: Vec<[f64; 3]> = primitive.atoms().iter().map(|atom| atom.position).collect();
    let born = BornCharges::new(model.raw_tensors.clone()).expect("Born tensors");
    let split = DipoleDipoleSplit::new(
        &lattice,
        positions,
        born,
        dielectric.epsilon_infinity,
        DipoleDipoleSplit::default_damping(&lattice),
        1.0e-10,
    )
    .expect("dipole-dipole kernel");

    let masses: Vec<f64> = primitive
        .atoms()
        .iter()
        .map(|atom| gxtb_rs::hessian::atomic_mass(atom.atomic_number).expect("mass"))
        .collect();
    let mut sorted_transverse = transverse.clone();
    sorted_transverse.sort_by(f64::total_cmp);
    eprintln!(
        "PHONON rocksalt NaCl analytic Γ (no non-analytic term): [{}] cm⁻¹",
        format_frequencies(&sorted_transverse)
    );

    let mut longitudinal = Vec::new();
    let mut worst_untouched = 0.0f64;
    for direction in [[1.0f64, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]] {
        let nonanalytic = split
            .nonanalytic_gamma_matrix(direction)
            .expect("non-analytic term");
        let mut shifted = gxtb_rs::phonon::dynmat::DynamicalMatrix {
            real: analytic_gamma.real.clone(),
            imag: analytic_gamma.imag.clone(),
        };
        for row in 0..nonanalytic.nrows() {
            for column in 0..nonanalytic.ncols() {
                shifted.real[(row, column)] +=
                    nonanalytic[(row, column)] / (masses[row / 3] * masses[column / 3]).sqrt();
            }
        }
        let mut frequencies = frequencies_cm(&shifted).expect("LO frequencies");
        frequencies.sort_by(f64::total_cmp);
        eprintln!(
            "PHONON rocksalt NaCl LO–TO along {direction:?}: [{}] cm⁻¹",
            format_frequencies(&frequencies)
        );
        // Identify the LO branch by WHICH ONE MOVED, never by sorting order:
        // NaCl's optic branch comes out imaginary in this model, so "the
        // highest frequency" is not reliably the longitudinal one.
        let mut moved_index = 0usize;
        let mut moved_by = 0.0f64;
        for (index, (after, before)) in frequencies.iter().zip(sorted_transverse.iter()).enumerate()
        {
            if (after - before).abs() > moved_by {
                moved_by = (after - before).abs();
                moved_index = index;
            }
        }
        for (index, (after, before)) in frequencies.iter().zip(sorted_transverse.iter()).enumerate()
        {
            if index != moved_index {
                worst_untouched = worst_untouched.max((after - before).abs());
            }
        }
        eprintln!(
            "PHONON rocksalt NaCl {direction:?}: branch {moved_index} moved by \
             {moved_by:.3} cm⁻¹ (that is the LO); every other branch moved by at most \
             {worst_untouched:.4} cm⁻¹"
        );
        longitudinal.push(frequencies[moved_index]);
    }

    // HARD GATE (a): ω_LO is direction independent in a cubic crystal.
    let spread = longitudinal.iter().fold(0.0f64, |acc, value| {
        acc.max((value - longitudinal[0]).abs())
    });
    eprintln!(
        "PHONON rocksalt NaCl: ω_LO = {longitudinal:?} cm⁻¹ along [100], [110], [111]; \
         spread {spread:.4} cm⁻¹"
    );
    assert!(
        spread < 0.5,
        "ω_LO varies by {spread:.4} cm⁻¹ between [100], [110] and [111]. In a cubic \
         crystal the non-analytic term's non-zero eigenvalue is 4πz²/Vε regardless of \
         direction, so this is a symmetry violation in Z*, ε∞ or the kernel"
    );

    // HARD GATE (b): exactly ONE branch moves — the term is a rank-one dyadic
    // along q̂, so the two transverse partners and the three acoustic branches
    // (which it annihilates, because Σ_κ Z*_κ = 0) must be left where they were.
    eprintln!(
        "PHONON rocksalt NaCl: worst movement of a NON-longitudinal branch under the \
         non-analytic term {worst_untouched:.4} cm⁻¹"
    );
    assert!(
        worst_untouched < 0.5,
        "the non-analytic term moved a branch other than the longitudinal one by \
         {worst_untouched:.4} cm⁻¹. It is a rank-one dyadic along q̂ and annihilates the \
         rigid translations (Σ_κ Z*_κ = 0), so it can lift exactly one branch"
    );

    // ---- QUALITATIVE -------------------------------------------------------
    // The transverse partner is the optic branch of the analytic D(Γ); take it
    // from the eigenvector-based split rather than from an index.
    let to = sorted_transverse
        .iter()
        .copied()
        .filter(|value| value.abs() > 1.0)
        .fold(
            f64::NAN,
            |acc: f64, value| if acc.is_nan() { value } else { acc.min(value) },
        );
    let splitting = longitudinal[0] - to;
    eprintln!(
        "QUALITATIVE rocksalt NaCl LO–TO: TO {to:.1} cm⁻¹, LO {:.1} cm⁻¹, splitting \
         {splitting:.1} cm⁻¹. Experiment: TO 164, LO 264, splitting ~100 cm⁻¹. Sign \
         expectation (LO above TO) {}; order of magnitude {} (REPORTED, not gated). \
         Total {:.1} s",
        longitudinal[0],
        if splitting > 0.0 { "MET" } else { "NOT MET" },
        if (10.0..1000.0).contains(&splitting) {
            "MET"
        } else {
            "NOT MET"
        },
        started.elapsed().as_secs_f64()
    );
}

// ===========================================================================
// Born charges: the inversion-centre falsifier and the response-free falsifier
// ===========================================================================

/// The charge-flow part of `Z_model`: `raw − q_κ·I`, worst entry over all
/// atoms. `phonon::nac` builds `Z_model` as a static Mulliken part `q_κ·I`
/// plus a charge-FLOW part, so subtracting the static part isolates exactly
/// the term the ideal rocksalt cell is supposed to remove by symmetry.
fn charge_flow_magnitude(model: &gxtb_rs::phonon::nac::ModelBornCharges) -> f64 {
    let mut worst = 0.0f64;
    for (atom, tensor) in model.raw_tensors.iter().enumerate() {
        let static_charge = model.static_charges[atom];
        for gamma in 0..3 {
            for alpha in 0..3 {
                let static_part = if gamma == alpha { static_charge } else { 0.0 };
                worst = worst.max((tensor[gamma][alpha] - static_part).abs());
            }
        }
    }
    worst
}

/// THE ROCKSALT FALSIFIER, structure 1's whole reason for being run twice.
///
/// Every atom of ideal rocksalt sits on an inversion centre, and the project's
/// recorded history is that this makes the charge-flow part of `Z*` vanish by
/// symmetry — so a defect in that term is INVISIBLE on the ideal cell. This
/// test measures the term on both fixtures instead of assuming either result:
///
/// - the DISTORTED cell must show a non-vanishing charge flow. That is the
///   hard gate: if the term were inert there too, the falsifier would be
///   vacuous and the ideal/distorted pairing would prove nothing.
/// - the IDEAL cell's value is REPORTED against the recorded expectation. If
///   it comes out large, that is a finding about the symmetry argument, not a
///   test failure, and it is printed as such.
///
/// The `Σ_κ Z_κ = 0` sum rule is asserted on both, but note what it is worth:
/// it holds for a purely ionic model with no response at all, so it is a
/// necessary condition and never evidence of a working response.
#[test]
#[ignore = "runtime: two NaCl [1,1,1] supercell SCFs plus 6 CPHF geometry solves each; \
            measured 147 s (WSL release, machine shared with five other test runs) — run \
            explicitly for the inversion-centre falsifier"]
fn rocksalt_charge_flow_vanishes_on_the_inversion_centre_and_survives_the_distortion() {
    let calc = phonon_suite::calculator();
    let options = GeneratedScfOptions::default();
    let started = std::time::Instant::now();

    let ideal = gxtb_rs::phonon::nac::model_born_charges(
        &calc,
        &fixtures::rocksalt_nacl(),
        CUBIC_TORUS,
        &options,
    )
    .expect("Z_model on ideal rocksalt");
    let distorted = gxtb_rs::phonon::nac::model_born_charges(
        &calc,
        &fixtures::rocksalt_nacl_distorted(0.20),
        CUBIC_TORUS,
        &options,
    )
    .expect("Z_model on distorted rocksalt");
    eprintln!(
        "PHONON rocksalt Z_model: measured cost {:.1} s for both fixtures",
        started.elapsed().as_secs_f64()
    );

    let ideal_flow = charge_flow_magnitude(&ideal);
    let distorted_flow = charge_flow_magnitude(&distorted);
    eprintln!(
        "PHONON rocksalt Z_model IDEAL: static charges {:?}, raw Z*(Na) {:?}, \
         charge-flow magnitude {ideal_flow:.3e} e, ASR removed {:.3e} e, charge \
         conservation {:.3e} e/bohr",
        ideal.static_charges,
        ideal.raw_tensors[0],
        ideal.born.asr_removed(),
        ideal.charge_conservation_residual
    );
    eprintln!(
        "PHONON rocksalt Z_model DISTORTED: static charges {:?}, raw Z*(Na) {:?}, \
         charge-flow magnitude {distorted_flow:.3e} e, ASR removed {:.3e} e, charge \
         conservation {:.3e} e/bohr",
        distorted.static_charges,
        distorted.raw_tensors[0],
        distorted.born.asr_removed(),
        distorted.charge_conservation_residual
    );

    // HARD GATE: the charge-conservation identity behind the home-column
    // construction (Σ_a dq_a/du = 0) — CPHF-residual sized when healthy.
    for (label, model) in [("ideal", &ideal), ("distorted", &distorted)] {
        assert!(
            model.charge_conservation_residual < 1.0e-5,
            "rocksalt {label}: Σ_a dq_a/du is {:.3e} e/bohr — displacing a whole image \
             family IS a rigid translation and cannot move charge",
            model.charge_conservation_residual
        );
    }

    // HARD GATE (non-vacuity of the falsifier).
    assert!(
        distorted_flow > 1.0e-3,
        "the DISTORTED rocksalt charge flow is {distorted_flow:.3e} e — if the term is \
         inert here too, then neither fixture tests it and the ideal/distorted pairing \
         is vacuous"
    );

    // REPORTED, not gated: whether the ideal cell really removes the term.
    let ratio = ideal_flow / distorted_flow.max(1.0e-30);
    eprintln!(
        "QUALITATIVE rocksalt inversion centre: charge flow {ideal_flow:.3e} e (ideal) vs \
         {distorted_flow:.3e} e (distorted), ratio {ratio:.3e}. The recorded expectation \
         is that inversion symmetry removes the ideal-cell term: expectation {} (REPORTED — \
         a large ideal-cell value would be a finding about the symmetry argument, not a \
         defect in the code, and the identity gates are what say the code is sound)",
        if ratio < 1.0e-2 { "MET" } else { "NOT MET" }
    );
}

/// THE FLUORITE FALSIFIER, structure 3's whole reason for being run.
///
/// In a `1:2` crystal `Σ_κ Z*_κ = 0` is satisfied by the NOMINAL ionic charges
/// `(+2, −1, −1)` alone, so an implementation with NO electronic response
/// passes it. Something measurable therefore has to break instead, and
/// `dfpt::field::BornCharges` exposes exactly the right thing: `frozen` is the
/// same tensor set with the SOLVED orbital response `U^{(u)}` zeroed, so
/// `|tensors − frozen|` IS the response-free error, and asserting that it is
/// not small is the falsifier the sum rule cannot be.
///
/// Rocksalt and zincblende are run through the same measurement, so the
/// fluorite number is read against two structures where a response-free
/// implementation would ALSO have been caught by the sum rule.
#[test]
#[ignore = "runtime: three [1,1,1] supercell SCFs plus 3N field-response solves each \
            (the F_R columns are cell-preserving FD rows under AES); measured 683 s total \
            (CaF2 356 s, NaCl 143 s, ZnS 184 s; WSL release, machine shared with five \
            other test runs)"]
fn fluorite_born_charges_are_not_the_response_free_answer() {
    use gxtb_rs::response::ResponseSolverConfig;

    let calc = phonon_suite::calculator();
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    let config = ResponseSolverConfig::default();

    for (label, primitive, nominal) in [
        ("fluorite CaF2", fixtures::fluorite_caf2(), "(+2, −1, −1)"),
        ("rocksalt NaCl", fixtures::rocksalt_nacl(), "(+1, −1)"),
        ("zincblende ZnS", fixtures::zincblende_zns(), "(+2, −2)"),
    ] {
        let started = std::time::Instant::now();
        let supercell = gxtb_rs::phonon::supercell::build_supercell(&primitive, CUBIC_TORUS)
            .expect("supercell");
        let mut state = calc
            .generate_scf_state(&supercell.molecule, options.clone())
            .expect("supercell SCF");
        let born = gxtb_rs::dfpt::field::born_effective_charges(
            &calc,
            &mut state,
            &supercell.molecule,
            CUBIC_TORUS,
            &options,
            &config,
            None,
        )
        .expect("Born charges");

        let mut response_size = 0.0f64;
        let mut tensor_size = 0.0f64;
        for (atom, tensor) in born.tensors.iter().enumerate() {
            for alpha in 0..3 {
                for beta in 0..3 {
                    response_size = response_size
                        .max((tensor[alpha][beta] - born.frozen[atom][alpha][beta]).abs());
                    tensor_size = tensor_size.max(tensor[alpha][beta].abs());
                }
            }
        }
        eprintln!(
            "PHONON {label} Z* {CUBIC_TORUS:?} in {:.1} s: tensors {:?}, ionic {:?}, \
             |Z* − Z*_frozen| = {response_size:.3e} e against |Z*| = {tensor_size:.3e} e, \
             ASR residual {:.3e} e, grid residue {:.3e}, converged {}, provenance {:?}",
            started.elapsed().as_secs_f64(),
            born.tensors,
            born.ionic,
            born.sum_rule_residual,
            born.grid_residue,
            born.converged,
            born.provenance
        );
        assert!(
            born.converged,
            "{label}: a displacement solve did not converge"
        );

        eprintln!(
            "PHONON {label}: Σ_κ Z*_κ = {:.3e} e. NOTE: with nominal ionic charges \
             {nominal} this sum vanishes identically, so passing it says nothing about \
             the electronic response — it is a necessary condition only.",
            born.sum_rule_residual
        );
        assert!(
            born.sum_rule_residual <= 1.0e-5,
            "{label}: the acoustic sum rule on Z* is violated by {:.3e} e",
            born.sum_rule_residual
        );

        // THE FALSIFIER: the solved response must move the tensors.
        assert!(
            response_size > 1.0e-2 * tensor_size.max(1.0e-3),
            "{label}: switching the solved orbital response off changes Z* by only \
             {response_size:.3e} e out of {tensor_size:.3e} — an implementation with no \
             electronic response at all would be indistinguishable from this one, and in \
             a 1:2 crystal the Σ_κ Z*_κ = 0 rule would not notice"
        );
    }
}

// ===========================================================================
// The torus dependence of the d/dk Born charges — measured, not argued
// ===========================================================================

/// The `dfpt::field` (d/dk) Born charges on the `[1,1,1]` torus come out as
/// `Z*(Na) = +5.25 e`, `Z*(Zn) = −5.77 e` and `Z*(Ca) = −0.47 e` — five times
/// the nominal cation charge, sign-inverted, and sign-inverted — while every
/// identity holds (sum rule `1e-10 … 6e-8 e`, cubic isotropy `1e-11 e`, every
/// solve converged). The project's own `[3,1,1]` gate on the SAME NaCl fixture
/// (`dfpt::field::tests::born_charges_of_rocksalt_nacl`) measured
/// `Z*(Na) = 1.43 e`. The mechanism is structural: the lattice term of the
/// `d/dk` operator, `Σ_T i·T·S(T)·e^{ik·T}`, runs over BvK cells, and a
/// one-cell torus has no `T ≠ 0` at all — on `[1,1,1]` the "Born charge" is
/// the polar tensor of a two-atom cell in a periodic Fock, not of the crystal.
/// That is a k-mesh (BvK-length) attribution, i.e. candidate (b), and this
/// test MEASURES it rather than arguing it: the same tensors on `[2,1,1]`.
///
/// HARD GATES on both tori: convergence and `Σ_κ Z*_κ = 0`. REPORTED: the
/// cation tensor on each torus, how far it moved, and whether the cation sign
/// is the physical one on the doubled torus. No degeneracy or isotropy claim
/// is made on `[2,1,1]` (the torus samples the zone anisotropically — see the
/// torus control).
#[test]
#[ignore = "runtime: NaCl and ZnS dfpt::field Born charges on [1,1,1] and [2,1,1] (2 and \
            4 atoms, 3N displacement solves each with cell-preserving FD F_R rows); measured \
            874 s total (NaCl 106 s + 357 s, ZnS 132 s + 277 s; WSL release, machine shared \
            with three other phonon runs)"]
fn dfpt_born_charges_of_the_cubic_binaries_move_with_the_bvk_length() {
    use gxtb_rs::response::ResponseSolverConfig;
    use phonon_suite::{format_tensor, isotropic_decomposition};

    let calc = phonon_suite::calculator();
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    let config = ResponseSolverConfig::default();

    for (label, primitive, nominal) in [
        ("rocksalt NaCl", fixtures::rocksalt_nacl(), 1.0f64),
        ("zincblende ZnS", fixtures::zincblende_zns(), 2.0),
    ] {
        let mut per_torus: Vec<([usize; 3], f64, f64)> = Vec::new();
        for replication in [[1usize, 1, 1], [2, 1, 1]] {
            let started = std::time::Instant::now();
            let supercell = gxtb_rs::phonon::supercell::build_supercell(&primitive, replication)
                .expect("supercell");
            let mut state = calc
                .generate_scf_state(&supercell.molecule, options.clone())
                .expect("supercell SCF");
            let born = gxtb_rs::dfpt::field::born_effective_charges(
                &calc,
                &mut state,
                &supercell.molecule,
                replication,
                &options,
                &config,
                None,
            )
            .expect("Born charges");
            let (cation, cation_anisotropy) = isotropic_decomposition(&born.tensors[0]);
            eprintln!(
                "PHONON {label} d/dk Z* {replication:?} in {:.1} s: Z*(cation) = {} (isotropic \
                 part {cation:.4} e, anisotropy {cation_anisotropy:.3e} e), Z*(anion) = {}, \
                 closed-form-only cation {}, Σ_κ Z*_κ = {:.3e} e, converged {}, residual \
                 {:.3e}, provenance {:?}",
                started.elapsed().as_secs_f64(),
                format_tensor(&born.tensors[0]),
                format_tensor(&born.tensors[1]),
                format_tensor(&born.frozen[0]),
                born.sum_rule_residual,
                born.converged,
                born.residual,
                born.provenance
            );
            assert!(
                born.converged,
                "{label} {replication:?}: a displacement solve did not converge"
            );
            assert!(
                born.sum_rule_residual <= 1.0e-5,
                "{label} {replication:?}: the acoustic sum rule on Z* is violated by {:.3e} e",
                born.sum_rule_residual
            );
            per_torus.push((replication, cation, cation_anisotropy));
        }
        let (single, doubled) = (per_torus[0].1, per_torus[1].1);
        let moved = doubled - single;
        eprintln!(
            "QUALITATIVE {label} Z* torus dependence: Z*(cation) {single:.3} e on [1,1,1] → \
             {doubled:.3} e on [2,1,1] (moved {moved:.3} e; anisotropy on the doubled torus \
             {:.3e} e, a k-sampling effect, not a symmetry violation); nominal +{nominal}. \
             Cation-sign expectation on [1,1,1] {}, on [2,1,1] {}. A tensor that moves by \
             of order 1 e between the two tori is (b) a BvK-length artefact of the d/dk \
             route on a one-cell torus, which is what the [1,1,1] values in \
             `fluorite_born_charges_are_not_the_response_free_answer` are (REPORTED, not \
             gated — the identities on both tori are the gates)",
            per_torus[1].2,
            if single > 0.0 { "MET" } else { "NOT MET" },
            if doubled > 0.0 { "MET" } else { "NOT MET" }
        );
    }
}
