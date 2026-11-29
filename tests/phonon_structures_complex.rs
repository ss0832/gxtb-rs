// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Phonon validation suite, structures 8–9: MANY ATOMS and LOW SYMMETRY.
//!
//! Same rule as the earlier files: identities are HARD GATES on the raw
//! assembly, qualitative agreement is REPORTED and never gated.
//!
//! 8. **Spinel MgAl₂O₄** — fourteen primitive atoms with MIXED tetrahedral
//!    (Mg) and octahedral (Al) coordination. Image enumeration, neighbour
//!    lists and block bookkeeping break here if anywhere, and the `Fd-3m`
//!    degeneracy pattern (three singlets, three doublets, eleven triples over
//!    forty-two branches) is by far the most detailed symmetry statement in
//!    the suite: an error that split ONE multiplet is visible in a
//!    forty-two-branch pattern and invisible in a six-branch one.
//! 9. **Ferrocene** — the organometallic entry, and four qualitatively new
//!    stresses at once: a MOLECULAR crystal where intramolecular bonds and
//!    intermolecular dispersion differ by two orders of magnitude and the
//!    low-frequency region fills with rigid-molecule librations; transition
//!    metal d electrons where the model is least parameterized; large and low
//!    symmetry, so accidental cancellations cannot hide a phase error; and
//!    coordination-bond anisotropy at a metal–ligand contact.
//!
//! # Ferrocene is run molecule-first, on purpose
//!
//! The order here is not stylistic. In a molecular crystal the librations sit
//! among the acoustic branches, so the soft-mode-versus-artefact distinction
//! and the rigid-body projection are both at their hardest — and if the
//! ISOLATED molecule's frequencies are wrong, nothing measured in the crystal
//! can be attributed to anything. The molecule therefore gets its own gates
//! (Eckart/rigid-body rank, the translational sum rule, the absence of any
//! threefold multiplet in a group that has no three-dimensional
//! representation), then the same molecule in a large box must reproduce them
//! through the PERIODIC pipeline, and only then does the crystal run.

mod phonon_suite;

use gxtb_rs::GeneratedScfOptions;
use gxtb_rs::hessian::RigidBodyTreatment;
use phonon_suite::fixtures;
use phonon_suite::{
    SupercellBattery, degeneracy_signature, format_frequencies, frequencies_of, imaginary_magnitude,
};

/// Cubic crystals may only carry a degeneracy gate on an `[n,n,n]` torus —
/// see the module docs of `tests/phonon_structures.rs` and the torus control
/// there. `[1,1,1]` is the only affordable member for a fourteen-atom cell.
const CUBIC_TORUS: [usize; 3] = [1, 1, 1];

// ===========================================================================
// 8. Spinel — MgAl₂O₄
// ===========================================================================

/// Structure 8: forty-two branches in seventeen multiplets.
///
/// `Fd-3m` gives
/// `Γ = A₁g + Eg + T₁g + 3T₂g + 2A₂ᵤ + 2Eᵤ + 5T₁ᵤ + 2T₂ᵤ` — three singlets,
/// three doublets and ELEVEN threefold multiplets, one `T₁ᵤ` of which is
/// acoustic. Getting that pattern right requires the image enumeration, the
/// neighbour lists and the degree-of-freedom bookkeeping to be correct for
/// fourteen inequivalent-by-position atoms at once, which is the reason spinel
/// is in the list at all.
///
/// The multiset is gated rather than the ordered signature: which of eleven
/// threefold multiplets lies lowest is a parameterization question, how many
/// of each size there are is not.
#[test]
#[ignore = "runtime: one [1,1,1] MgAl2O4 analytic supercell Hessian (14 atoms); cost NOT \
            YET MEASURED (the 14-atom SCF + gradient + stress probe alone measured 335 s, \
            and a Hessian is far above that) — run tools/scripts/phonon_suite_calibration.sh"]
fn spinel_mgal2o4_gamma_is_three_singlets_three_doublets_and_eleven_triples() {
    let options = GeneratedScfOptions::default();
    let battery = SupercellBattery::build(
        "spinel MgAl2O4",
        fixtures::spinel_mgal2o4(),
        CUBIC_TORUS,
        &options,
    );
    battery.assert_raw_force_constant_identities(1.0e-3, 1.0e-5);
    battery.assert_gamma_annihilates_translations(1.0e-6);
    battery.assert_spectrum_union_folding(1.0e-3);
    let (gamma, gamma_modes) = battery.assert_q_identities([0.0; 3], 1.0e-9, 1.0e-12);
    assert!(
        imaginary_magnitude(&gamma) <= 1.0e-14,
        "D(Γ) must be real: {:.3e}",
        imaginary_magnitude(&gamma)
    );
    let frequencies = frequencies_of(&gamma_modes);
    eprintln!(
        "PHONON spinel MgAl2O4 RAW Γ {CUBIC_TORUS:?}: [{}] cm⁻¹",
        format_frequencies(&frequencies)
    );

    let (multiplets, gap) = degeneracy_signature(&frequencies, 1.0);
    let mut sizes: Vec<usize> = multiplets.iter().map(|m| m.size).collect();
    sizes.sort_unstable();
    let expected: Vec<usize> = {
        let mut v = vec![1, 1, 1, 2, 2, 2];
        v.extend(std::iter::repeat_n(3usize, 11));
        v
    };
    eprintln!(
        "PHONON spinel MgAl2O4 Γ: multiplet multiset {sizes:?} (expected {expected:?}), \
         smallest adjacent gap {gap:.4} cm⁻¹"
    );
    assert_eq!(
        sizes, expected,
        "spinel Γ clusters as {sizes:?} but Fd-3m requires \
         A₁g + Eg + T₁g + 3T₂g + 2A₂ᵤ + 2Eᵤ + 5T₁ᵤ + 2T₂ᵤ = {expected:?}. The dimension \
         of an irreducible representation is not a parameter, so this is an \
         implementation defect — and with fourteen atoms it is the block bookkeeping, \
         the image enumeration or the neighbour lists that this pattern is testing"
    );
    assert!(
        gap > 1.0,
        "the spinel multiplets are only {gap:.4} cm⁻¹ apart at their closest, so the \
         clustering above is an artefact of the 1 cm⁻¹ tolerance"
    );

    // ---- QUALITATIVE ------------------------------------------------------
    // MgAl₂O₄ Raman: A₁g ≈ 770, T₂g ≈ 311 / 492 / 670, Eg ≈ 410 cm⁻¹.
    eprintln!(
        "QUALITATIVE spinel MgAl2O4: optic branches [{}] cm⁻¹ against the experimental \
         Raman set A₁g ≈ 770, Eg ≈ 410, T₂g ≈ 311 / 492 / 670 cm⁻¹ (REPORTED, not gated)",
        format_frequencies(&frequencies[3..])
    );
    let stable = frequencies[3..].iter().all(|value| *value > 0.0);
    eprintln!(
        "QUALITATIVE spinel MgAl2O4: normal spinel is the stable ordered phase, so no \
         imaginary optic branch — expectation {}",
        if stable { "MET" } else { "NOT MET" }
    );
    if !stable {
        eprintln!(
            "QUALITATIVE spinel MgAl2O4: ATTRIBUTION — the identities above sit at rounding \
             level, so the assembly is sound and this is the model's answer on the [1,1,1] \
             torus. That torus samples the zone at Γ only (b) and preserves Fd-3m exactly, \
             so an intact multiplet pattern cannot separate a k-mesh artefact from a soft \
             mode; the primitive cell is 14 atoms (5.7 Å rhombohedral edge), so Γ-only \
             sampling is less coarse than for the two-atom cells but not converged. (c) is \
             measured in tests/phonon_equilibrium.rs (the free u parameter's force and the \
             residual pressure). A [2,1,1] spinel torus (28 atoms) is the next \
             measurement and was not affordable in this calibration."
        );
    }
}

// ===========================================================================
// 9. Ferrocene — the isolated molecule first
// ===========================================================================

/// Structure 9, step 1: the ISOLATED complex, with the Eckart/rigid-body
/// projection. Nothing about the ferrocene CRYSTAL can be attributed until
/// this passes.
///
/// Three hard gates, all of them symmetry or identity statements that hold for
/// any parameterization:
///
/// - the rigid-body subspace has rank exactly SIX (three translations, three
///   rotations) with a measured rank gap. `hessian::rigid_body` determines the
///   rank from the inertia tensor rather than from a frequency threshold,
///   which matters most here: eclipsed ferrocene's ring torsion is a genuine
///   vibration a few tens of cm⁻¹ above zero, and a threshold rule would
///   classify it as a rotation.
/// - the two perpendicular principal moments of inertia are EQUAL. `D5h` has a
///   five-fold axis, so the molecule is a symmetric top by symmetry — this is
///   a check on the fixture and on the mass handling at once.
/// - no threefold degenerate multiplet exists anywhere in the spectrum. `D5h`
///   has no three-dimensional irreducible representation, so a triple would be
///   an accidental degeneracy at best and a defect at worst; the count of
///   twofold multiplets (the `E` representations) is reported alongside.
#[test]
#[ignore = "runtime: one 21-atom molecular analytic Hessian with an Fe centre; measured \
            86 s uncontended and 124 s at machine load ~70 (WSL release) — by far the \
            cheapest Hessian in the suite, because a molecule pays no image sums, and the \
            one gate here whose qualitative expectations are ALL met"]
fn ferrocene_molecule_projects_six_rigid_body_directions_and_has_no_triples() {
    let calc = phonon_suite::calculator();
    let molecule = fixtures::ferrocene_molecule();
    let options = GeneratedScfOptions::default();
    let started = std::time::Instant::now();
    let hessian = gxtb_rs::analytic_hessian(&calc, &molecule, &options).expect("ferrocene Hessian");
    eprintln!(
        "PHONON ferrocene molecule: analytic Hessian in {:.1} s",
        started.elapsed().as_secs_f64()
    );

    // HARD GATE: the translational sum rule of the RAW Cartesian Hessian —
    // reference-free, and measured before any projection touches it.
    let sum_rule = gxtb_rs::hessian::translation_sum_rule_residual(&hessian, molecule.len());
    eprintln!("PHONON ferrocene molecule: RAW translational sum rule {sum_rule:.3e} Eh/bohr²");
    assert!(
        sum_rule.abs() < 1.0e-5,
        "the RAW ferrocene Hessian violates the translational sum rule by {sum_rule:.3e} \
         Eh/bohr² — rigid translation cannot change the energy"
    );

    let modes = gxtb_rs::hessian::harmonic_modes(&hessian, &molecule, RigidBodyTreatment::Project)
        .expect("projected harmonic modes");
    let subspace = &modes.projection.subspace;
    eprintln!(
        "PHONON ferrocene molecule: rigid-body rank {} (rotations {}), rank gap {:.3e}, \
         principal moments {:?}, orthonormality {:.3e}, projected ‖·‖_F {:.3e}, \
         coupling ‖(1−P)AP‖_F {:.3e}",
        subspace.rank,
        subspace.rotations,
        subspace.rank_gap,
        subspace.principal_moments,
        subspace.orthonormality_residual,
        modes.projection.projected_frobenius,
        modes.projection.vibrational_coupling_frobenius
    );
    assert_eq!(
        subspace.rank, 6,
        "ferrocene is a non-linear molecule: the rigid-body subspace is three \
         translations plus three rotations. A rank of {} means the inertia-tensor rank \
         determination is wrong, and every frequency below is then mis-assigned",
        subspace.rank
    );

    // HARD GATE: D5h is a symmetric top — I_xx = I_yy by symmetry.
    let mut moments = subspace.principal_moments;
    moments.sort_by(f64::total_cmp);
    let perpendicular_split = (moments[2] - moments[1]).abs();
    let scale = moments[2].abs().max(1.0);
    eprintln!(
        "PHONON ferrocene molecule: principal moments (sorted) {moments:?}, the two \
         perpendicular ones differ by {perpendicular_split:.3e} ({:.3e} relative)",
        perpendicular_split / scale
    );
    assert!(
        perpendicular_split / scale < 1.0e-8,
        "the two perpendicular principal moments differ by {:.3e} relative. D5h has a \
         five-fold axis, so ferrocene is a symmetric top BY SYMMETRY: this is either a \
         broken fixture or a mass-handling error",
        perpendicular_split / scale
    );

    // HARD GATE: no threefold multiplet — D5h has no 3-dimensional irrep.
    let vibrational = modes.vibrational_frequencies_cm();
    eprintln!(
        "PHONON ferrocene molecule: {} vibrations (3N − 6 = {}), lowest ten [{}] cm⁻¹",
        vibrational.len(),
        3 * molecule.len() - 6,
        format_frequencies(&vibrational[..10.min(vibrational.len())])
    );
    assert_eq!(
        vibrational.len(),
        3 * molecule.len() - 6,
        "the projection returned {} vibrations for a 21-atom non-linear molecule",
        vibrational.len()
    );
    // The clustering tolerance is the DISCRIMINATOR here, and it has to be
    // chosen deliberately rather than inherited from the crystal gates.
    //
    // At the 1 cm⁻¹ tolerance the crystals use, this spectrum shows a cluster
    // of FOUR — and that is not a symmetry violation. Ferrocene's two Cp rings
    // are almost decoupled, so every ring mode appears twice (in-phase and
    // out-of-phase) with a splitting far below 1 cm⁻¹: two DIFFERENT `E`
    // doublets landing on top of each other. A symmetry-required degeneracy is
    // exact to the eigensolver (the cubic crystals in this suite split their
    // threefold multiplets by 0.0000 cm⁻¹), whereas an accidental coincidence
    // is merely small. Clustering at 0.01 cm⁻¹ separates the two, which is the
    // right response to the observation — sharpening the discriminator, not
    // widening a threshold.
    const SYMMETRY_TOLERANCE_CM: f64 = 0.01;
    let (loose, _) = degeneracy_signature(&vibrational, 1.0);
    let (multiplets, _) = degeneracy_signature(&vibrational, SYMMETRY_TOLERANCE_CM);
    let doublets = multiplets.iter().filter(|m| m.size == 2).count();
    let singlets = multiplets.iter().filter(|m| m.size == 1).count();
    let larger = multiplets.iter().filter(|m| m.size >= 3).count();
    eprintln!(
        "PHONON ferrocene molecule: at {SYMMETRY_TOLERANCE_CM} cm⁻¹ — {} multiplets, \
         {singlets} singlets, {doublets} doublets, {larger} of size ≥ 3. At the crystals' \
         1 cm⁻¹ tolerance the same spectrum gives {} multiplets with {} of size ≥ 3 (the \
         accidental in-phase/out-of-phase ring coincidences).",
        multiplets.len(),
        loose.len(),
        loose.iter().filter(|m| m.size >= 3).count()
    );
    assert_eq!(
        larger, 0,
        "{larger} multiplets of dimension ≥ 3 at {SYMMETRY_TOLERANCE_CM} cm⁻¹ in a D5h \
         molecule. D5h has no three-dimensional irreducible representation, so no set of \
         three vibrations can be degenerate BY SYMMETRY, and at this tolerance an \
         accidental coincidence has already been resolved: a surviving triple is the \
         five-fold symmetry being broken by the implementation"
    );
    assert!(
        doublets > 0,
        "not a single twofold multiplet in eclipsed ferrocene. D5h's E₁ and E₂ \
         representations are two-dimensional and the spectrum is full of them: finding \
         none means the five-fold symmetry has been broken somewhere"
    );
    // NON-VACUITY of the doublet statement: the `E` modes dominate a D5h
    // spectrum, so a handful of doublets would mean most of them had split.
    assert!(
        2 * doublets > singlets,
        "only {doublets} doublets against {singlets} singlets. In D5h the two-dimensional \
         E₁ and E₂ representations carry the majority of the 57 vibrations, so a spectrum \
         dominated by singlets means the five-fold degeneracies have been lifted"
    );

    // ---- QUALITATIVE ------------------------------------------------------
    // Ferrocene experiment: the ring–metal–ring bend and the ring torsion sit
    // below ~180 cm⁻¹; the C–H stretches near 3100 cm⁻¹.
    eprintln!(
        "QUALITATIVE ferrocene molecule: lowest vibration {:.1} cm⁻¹, highest {:.1} cm⁻¹ \
         against the experimental low-frequency skeletal region (< 200 cm⁻¹) and the C–H \
         stretches (~3100 cm⁻¹) — REPORTED, not gated. Transition-metal d electrons are \
         where g-xTB is least parameterized, which is exactly why the gates above are \
         identities and not values.",
        vibrational[0],
        vibrational.last().expect("nonempty")
    );
    let imaginary = vibrational.iter().filter(|value| **value < -1.0).count();
    eprintln!(
        "QUALITATIVE ferrocene molecule: {imaginary} imaginary vibrations. ATTRIBUTION: \
         the fixture is an IDEALIZED D5h geometry, not a relaxed one, so a small \
         imaginary mode here is the geometry being off the model's stationary point — \
         not a Γ-margin artefact (there is no lattice) and not a k-mesh artefact (there \
         is no k mesh). Expectation for an idealized geometry: a few soft or imaginary \
         skeletal modes are normal."
    );
}

/// Structure 9, step 2: the SAME molecule in a large box, through the PERIODIC
/// pipeline.
///
/// This is the bridge that makes step 3 attributable. The Γ phonons of a
/// molecule in a box large enough that its images cannot interact must be the
/// molecular frequencies — so any disagreement here belongs to the extraction,
/// the lattice Fourier transform or the real embedding, and NOT to the crystal
/// physics that step 3 will add.
///
/// The comparison is deliberately made against the UNPROJECTED molecular
/// frequencies: `frequencies_cm(D(Γ))` is the raw dynamical matrix, so the
/// molecular leg must be raw too or the two sides stop being the same
/// quantity. The box edge is far above the project's recorded Γ cutoff cliff.
#[test]
#[ignore = "runtime: one 21-atom molecular analytic Hessian plus one [1,1,1] analytic \
            supercell Hessian of the same molecule in a 34 bohr box; measured 1837 s total \
            (the periodic Hessian is 1725 s of it — the box costs fourteen times the bare \
            molecule for the same 21 atoms, which is the price of the image sums this gate \
            exists to check; WSL release, machine shared with two other phonon runs)"]
fn ferrocene_in_a_box_reproduces_the_molecular_frequencies() {
    let calc = phonon_suite::calculator();
    let molecule = fixtures::ferrocene_molecule();
    let boxed = fixtures::ferrocene_in_a_box(34.0);
    let options = GeneratedScfOptions::default();

    let battery = SupercellBattery::build("ferrocene in a box", boxed, CUBIC_TORUS, &options);
    battery.assert_raw_force_constant_identities(1.0e-3, 1.0e-5);
    battery.assert_gamma_annihilates_translations(1.0e-6);
    battery.assert_spectrum_union_folding(1.0e-3);
    let (_, gamma_modes) = battery.assert_q_identities([0.0; 3], 1.0e-9, 1.0e-12);
    let periodic = frequencies_of(&gamma_modes);

    let hessian = gxtb_rs::analytic_hessian(&calc, &molecule, &options).expect("molecular Hessian");
    let mut molecular = gxtb_rs::hessian::mass_weighted_frequencies_with(
        &hessian,
        &molecule,
        RigidBodyTreatment::Keep,
    )
    .expect("molecular frequencies");
    molecular.sort_by(f64::total_cmp);

    let gap = phonon_suite::worst_frequency_gap(&periodic, &molecular);
    eprintln!(
        "PHONON ferrocene box vs molecule: worst frequency gap {gap:.4} cm⁻¹ over {} \
         branches",
        periodic.len()
    );
    eprintln!(
        "PHONON ferrocene box  Γ (lowest ten): [{}] cm⁻¹",
        format_frequencies(&periodic[..10])
    );
    eprintln!(
        "PHONON ferrocene molecule (lowest ten): [{}] cm⁻¹",
        format_frequencies(&molecular[..10])
    );
    assert!(
        gap < 1.0,
        "the periodic Γ phonons of ferrocene in a 34 bohr box differ from the molecular \
         frequencies by {gap:.4} cm⁻¹. At this box size the images cannot interact, so \
         the disagreement is in the extraction, the lattice Fourier transform or the real \
         embedding — and until it is fixed nothing measured in the ferrocene CRYSTAL can \
         be attributed to crystal physics"
    );
}

/// Structure 9, step 3: the molecular CRYSTAL — two ferrocenes per monoclinic
/// cell, forty-two atoms.
///
/// Only the identities are gated, and deliberately so: this is the fixture
/// where the model is least parameterized (transition-metal d electrons), the
/// symmetry is lowest (so no accidental cancellation can hide a phase error),
/// and the physics spans two orders of magnitude between intramolecular bonds
/// and intermolecular dispersion. Any absolute frequency here would be
/// uninterpretable; the sum rules and Hermiticity are not.
///
/// The low-frequency region is REPORTED in detail because that is where a
/// molecular crystal is hardest: rigid-molecule librations sit among the
/// acoustic branches, so "imaginary mode" and "soft libration" are the same
/// measurement until something distinguishes them. The distinguishing evidence
/// printed here is the acoustic sum rule (which a numerical artefact would
/// violate and a genuine soft mode would not) plus the count of branches below
/// the lowest intramolecular vibration of the ISOLATED molecule, which is the
/// librational band's expected width.
#[test]
#[ignore = "runtime: one [1,1,1] analytic supercell Hessian of a 42-atom molecular \
            crystal with two Fe centres; cost NOT YET MEASURED, run tools/scripts/phonon_suite_calibration.sh — the most expensive gate in \
            the suite after the DFPT folding identity"]
fn ferrocene_crystal_identities_and_the_librational_band() {
    let options = GeneratedScfOptions::default();
    let battery = SupercellBattery::build(
        "ferrocene crystal",
        fixtures::ferrocene_crystal(),
        CUBIC_TORUS,
        &options,
    );
    let (invariance, asr) = battery.assert_raw_force_constant_identities(1.0e-3, 1.0e-5);
    let annihilation = battery.assert_gamma_annihilates_translations(1.0e-6);
    battery.assert_spectrum_union_folding(1.0e-3);
    let (gamma, gamma_modes) = battery.assert_q_identities([0.0; 3], 1.0e-9, 1.0e-12);
    assert!(
        imaginary_magnitude(&gamma) <= 1.0e-14,
        "D(Γ) must be real: {:.3e}",
        imaginary_magnitude(&gamma)
    );
    let frequencies = frequencies_of(&gamma_modes);
    eprintln!(
        "PHONON ferrocene crystal RAW Γ: {} branches, lowest twenty [{}] cm⁻¹",
        frequencies.len(),
        format_frequencies(&frequencies[..20])
    );

    // ---- HARD GATE: branch bookkeeping is two molecules' worth -------------
    // `P2₁/n` with `Z = 2` makes every free-molecule vibration a Davydov PAIR
    // (in-phase and out-of-phase, close but not degenerate), so a 42-atom cell
    // has exactly `3 × 42 = 126` branches. A lost or duplicated degree of
    // freedom in the block bookkeeping fails this, and it costs nothing beyond
    // the Hessian already paid for — which is why it lives here rather than
    // in a second test that would pay the most expensive Hessian in the suite
    // a second time for a counting statement.
    assert_eq!(
        frequencies.len(),
        3 * battery.primitive.len(),
        "a 42-atom cell has 126 branches; {} came back, so a degree of freedom was lost \
         or duplicated in the block bookkeeping",
        frequencies.len()
    );
    let (multiplets, smallest_gap) = degeneracy_signature(&frequencies, 1.0);
    eprintln!(
        "PHONON ferrocene crystal: {} multiplets at 1 cm⁻¹, smallest adjacent gap \
         {smallest_gap:.4} cm⁻¹, largest multiplet {} (REPORTED — P2₁/n forces no \
         degeneracy at Γ, so any multiplet is an accident of the IDEALIZED packing, and \
         no degeneracy gate is stated on purpose)",
        multiplets.len(),
        multiplets.iter().map(|m| m.size).max().unwrap_or(0)
    );

    // ---- QUALITATIVE: the librational band and the soft-mode attribution ---
    // Two rigid molecules per cell give 3 acoustic + 3 optic translational
    // (rigid-molecule) + 6 librational branches below the intramolecular
    // region: twelve external modes in all.
    let external = frequencies
        .iter()
        .filter(|value| value.abs() < 200.0)
        .count();
    let imaginary: Vec<f64> = frequencies
        .iter()
        .copied()
        .filter(|value| *value < -1.0)
        .collect();
    eprintln!(
        "QUALITATIVE ferrocene crystal: {external} branches below 200 cm⁻¹. Two rigid \
         molecules per cell give twelve external modes (3 acoustic + 3 rigid-molecule \
         translations + 6 librations), so a count near twelve is the expectation — \
         {} (REPORTED, not gated)",
        if (8..=20).contains(&external) {
            "MET"
        } else {
            "NOT MET"
        }
    );
    eprintln!(
        "QUALITATIVE ferrocene crystal: {} imaginary branches, lowest {:.2} cm⁻¹. \
         ATTRIBUTION — the candidates are (a) the Γ cutoff margin, (b) the BvK torus / k \
         mesh, (c) the fixture geometry, (d) a genuine soft mode. The reference-free \
         identities measured translation invariance {invariance:.3e}, acoustic sum rule \
         {asr:.3e} and ‖D(Γ)·t‖ {annihilation:.3e} Eh/bohr², i.e. at rounding level, so \
         the ASSEMBLY is sound and the spectrum is the model's own answer on this torus. \
         (b) is weak here for a reason specific to a MOLECULAR crystal, not because the \
         identities exclude it (they never do): the cell is 17–20 bohr on a side and the \
         electronic states are molecular, so Γ-only sampling is close to converged — the \
         molecule-in-a-box gate shows that images 34 bohr apart do not interact at all. \
         What remains is (c): this fixture is an IDEALIZED packing (rigid D5h molecules \
         placed by the 2₁ screw, never relaxed; tests/phonon_equilibrium.rs prints its \
         residual force and pressure), so a soft or imaginary librational branch is the \
         packing sitting off the model's stationary point — a property of the fixture, \
         not a defect in the phonon assembly, and not yet evidence of (d).",
        imaginary.len(),
        frequencies[0]
    );
    eprintln!(
        "QUALITATIVE ferrocene crystal: intramolecular region — highest branch {:.1} \
         cm⁻¹ (the C–H stretches, experimentally ~3100 cm⁻¹); the two orders of \
         magnitude between that and the librational band is the separation this fixture \
         was chosen to stress (REPORTED)",
        frequencies.last().expect("nonempty")
    );
}

// NOTE, so a later reader does not mistake the omission for an oversight:
// there is deliberately no degeneracy gate on the ferrocene crystal. P2₁/n's
// only symmetry beyond the identity is a screw and an inversion, neither of
// which forces a degeneracy at Γ, so any multiplet found would be an accident
// of the IDEALIZED packing rather than a statement the space group makes. What
// is asserted instead — inside `ferrocene_crystal_identities_and_the_librational_band`,
// on the Hessian it already pays for — is the branch bookkeeping, which is a
// genuine identity.
