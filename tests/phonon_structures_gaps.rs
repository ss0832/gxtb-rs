// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The four gates the design §14 phonon suite was missing, on structures 1–4
//! (rocksalt NaCl ideal and distorted, zincblende ZnS, fluorite CaF2,
//! wurtzite ZnO).
//!
//! These are ADDITIONS. Nothing in `tests/phonon_structures*.rs` is loosened
//! by this file; where a threshold here is tighter than the one those files
//! use, it is tightened there as well and the measured floor is recorded in
//! the test that measures it.
//!
//! # 1. `ε∞` symmetric AND positive definite — the gate that was absent everywhere
//!
//! `dfpt::field::dielectric_response` returns `ε∞` UNSYMMETRIZED and reports
//! its own asymmetry and smallest eigenvalue as diagnostics; before this file
//! nothing in the suite ASSERTED either one, on any structure. It is the
//! cheapest gate in the whole suite (the ZnO calibration measured the
//! dielectric response at **1 s** against a 1427 s Hessian), and it is the one
//! that falsifies a `ε∞` a crystal cannot have — see
//! [`phonon_suite::assert_dielectric_symmetric_positive_definite`].
//!
//! # 2. The SPECTRUM-UNION folding identity
//!
//! design §14 gate (d) is stated as "the supercell Γ spectrum equals the union
//! of the primitive spectra at the commensurate q's". The suite asserted only
//! the MATRIX-level form (`dfpt::dynmat_q` vs `fourier_force_constants` on
//! NaCl) and the real-space fold of `tests/phonon.rs`; the union form existed
//! nowhere, and the helper that enumerates the q's
//! (`phonon_suite::commensurate_q`) was dead code. It costs NO extra SCF —
//! both sides are the same `Φ(Δ)` blocks — so it is asserted on every torus
//! this file builds, and `phonon_suite::SupercellBattery::assert_spectrum_union_folding`
//! is wired into the existing structure tests as well.
//!
//! # 3. The degeneracy threshold, measured rather than assumed
//!
//! Every space-group degeneracy gate in the suite clusters at **1.0 cm⁻¹**;
//! the design notes target is **0.05 cm⁻¹**. This file MEASURES the actual splitting
//! inside each multiplet at the suite's own SCF settings and reports it, so
//! the existing asserts can be tightened to the measured floor rather than
//! left at a round number that hides an order of magnitude.
//!
//! # 4. The ZnS and CaF2 under-coverage
//!
//! Neither had a two-route (analytic vs frozen-phonon) gate, an `ε∞` or a
//! LO–TO report, or an acoustic-dispersion report. All three ride ONE
//! supercell Hessian per structure, so they are one test each.
//!
//! Calibration: `tools/scripts/phonon_suite_calibration.sh`, or per test
//! `cargo test --release --test phonon_structures_gaps -- --ignored --nocapture <name>`.

mod phonon_suite;

use gxtb_rs::dfpt::field::DielectricResponse;
use gxtb_rs::phonon::dd_split::{BornCharges, DipoleDipoleSplit};
use gxtb_rs::phonon::dynmat::ForceConstants;
use gxtb_rs::phonon::frozen_phonon::{DEFAULT_STEP, frozen_phonon_force_constants};
use gxtb_rs::{GeneratedScfOptions, Molecule};
use phonon_suite::fixtures;
use phonon_suite::{
    SupercellBattery, assert_dielectric_symmetric_positive_definite, format_frequencies,
    frequencies_of, phonon_options, raw_modes, report_acoustic_dispersion_sign,
    split_acoustic_optic,
};

/// The `[n,1,1]` torus every "complex wavevector" gate in the suite uses.
const ANISOTROPIC_TORUS: [usize; 3] = [2, 1, 1];

/// `ε∞`'s asymmetry tolerance, RELATIVE to `max |ε∞|`. `ε∞` is a second
/// energy derivative, so anything above the solver's own floor is an assembly
/// fault; `1e-6` leaves four orders of headroom over the CG residual the
/// dielectric route reports.
const EPSILON_ASYMMETRY_MAX: f64 = 1.0e-6;

/// The spectrum-union tolerance in cm⁻¹, CALIBRATED from the measurement this
/// file prints. Both sides are the same `f64` blocks; what separates them is
/// one `3N_super` diagonalization against `N` diagonalizations of `3N_prim`.
/// Measured: EXACTLY `0.000e0` on every `[1,1,1]` torus (NaCl, ZnS, CaF2, ZnO),
/// `5.231e-8` cm⁻¹ on NaCl `[2,1,1]` and `1.507e-6` cm⁻¹ on ZnS `[2,1,1]` —
/// the two smallest tori on which the identity is not trivial. The tolerance
/// sits one decade above the worst of those. The ZnS number is the larger one
/// because `ω = √λ`: near the acoustic zeros a `δλ` at the eigensolver's floor
/// becomes a `δω` of order `√δλ`, and ZnS's spectrum reaches 517 cm⁻¹, so the
/// same relative `δλ` shows up as a bigger absolute `δω` (relative to its own
/// scale it is `2.9e-9`).
///
/// **Where the identity is vacuous, and where it is not.** On a `[1,1,1]`
/// torus there is exactly ONE commensurate `q` and the supercell IS the
/// primitive cell, so the two sides are the same matrix and `0.000e0` is a
/// construction fact. The number that is evidence is the `[2,1,1]` one, where
/// two `3×2 = 6`-dimensional `D(q)` spectra are compared against one
/// `12`-dimensional real-space circulant.
const FOLDING_TOLERANCE_CM: f64 = 1.0e-5;

/// The design §14 degeneracy target in cm⁻¹. Also the tightness a cluster must
/// reach for [`ordered_sizes_matching_multiset`] to call it a multiplet.
const DEGENERACY_TARGET_CM: f64 = 0.05;

fn scf() -> GeneratedScfOptions {
    phonon_options()
}

/// The dielectric response of one primitive cell on one torus, or the typed
/// refusal the suite classifies as a FINDING about the model.
fn dielectric(
    label: &str,
    primitive: &Molecule,
    replication: [usize; 3],
) -> Option<DielectricResponse> {
    let calc = phonon_suite::calculator();
    let report = gxtb_rs::dfpt::report::dielectric_tensor_report(
        &calc,
        primitive,
        &scf(),
        replication,
        &gxtb_rs::response::ResponseSolverConfig::default(),
    );
    match report {
        Ok(report) => {
            for line in &report.messages {
                eprintln!("{line}");
            }
            Some(report.response)
        }
        Err(error) => {
            phonon_suite::report_reference_instability(label, replication, &error);
            None
        }
    }
}

/// The worst splitting INSIDE each multiplet of a spectrum, given the
/// multiplet sizes the space group demands, plus the smallest gap BETWEEN
/// adjacent multiplets.
///
/// Returns `(worst intra-multiplet splitting, smallest inter-multiplet gap)`,
/// both cm⁻¹. The partition is by ORDER, which is what makes the number a
/// measurement of the degeneracy rather than of a clustering tolerance: the
/// sizes come from the space group, not from a window.
fn multiplet_splitting(frequencies: &[f64], sizes: &[usize]) -> (f64, f64) {
    let total: usize = sizes.iter().sum();
    assert_eq!(
        total,
        frequencies.len(),
        "multiplet sizes {sizes:?} sum to {total} but the spectrum has {} branches",
        frequencies.len()
    );
    let mut worst_intra = 0.0f64;
    let mut smallest_gap = f64::INFINITY;
    let mut start = 0usize;
    let mut previous_end: Option<f64> = None;
    for &size in sizes {
        let group = &frequencies[start..start + size];
        let low = group.iter().fold(f64::INFINITY, |a, b| a.min(*b));
        let high = group.iter().fold(f64::NEG_INFINITY, |a, b| a.max(*b));
        worst_intra = worst_intra.max(high - low);
        if let Some(end) = previous_end {
            smallest_gap = smallest_gap.min(low - end);
        }
        previous_end = Some(high);
        start += size;
    }
    (worst_intra, smallest_gap)
}

/// Print the measured degeneracy floor of one structure's Γ spectrum against
/// the design notes' 0.05 cm⁻¹ target, and assert at the MEASURED floor rounded up —
/// never at a round number chosen in advance.
fn assert_degeneracy_floor(
    label: &str,
    frequencies: &[f64],
    sizes: &[usize],
    asserted_cm: f64,
) -> (f64, f64) {
    let (intra, gap) = multiplet_splitting(frequencies, sizes);
    eprintln!(
        "PHONON {label}: DEGENERACY FLOOR — multiplet pattern {sizes:?}, worst splitting \
         INSIDE a multiplet {intra:.6e} cm⁻¹, smallest gap BETWEEN multiplets {gap:.4} cm⁻¹; \
         the design notes target 0.05, asserted here at {asserted_cm:.3} cm⁻¹. Spectrum [{}]",
        format_frequencies(frequencies)
    );
    assert!(
        intra <= asserted_cm,
        "{label}: the space group demands the multiplet pattern {sizes:?}, but the worst \
         splitting inside a multiplet is {intra:.6e} cm⁻¹ (> {asserted_cm:.3})"
    );
    assert!(
        gap > 10.0 * asserted_cm,
        "{label}: the smallest gap BETWEEN multiplets is {gap:.4} cm⁻¹, which is not ten \
         times the {asserted_cm:.3} cm⁻¹ the degeneracy is asserted at — the partition by \
         order is then not the physical one and the number above measures nothing"
    );
    (intra, gap)
}

/// The frozen-phonon two-route comparison on one battery, at Γ and at every
/// commensurate q of its torus.
fn assert_two_route_agreement(label: &str, battery: &SupercellBattery, tolerance_cm: f64) -> f64 {
    let calc = phonon_suite::calculator();
    let started = std::time::Instant::now();
    let (frozen, _supercell): (ForceConstants, _) = frozen_phonon_force_constants(
        &calc,
        &battery.primitive,
        battery.replication,
        &scf(),
        DEFAULT_STEP,
    )
    .expect("frozen-phonon force constants");
    eprintln!(
        "PHONON {label} {:?}: frozen-phonon FD reference in {:.1} s (analytic Hessian was \
         {:.1} s — the FD reference is the CHEAP half)",
        battery.replication,
        started.elapsed().as_secs_f64(),
        battery.seconds
    );
    if let Some(residual) = frozen.symmetrization_residual {
        eprintln!(
            "PHONON {label}: the FD route's pair-symmetrization removed {residual:.3e} \
             Eh/bohr² (the analytic route removes nothing — its Hessian is symmetric by \
             construction)"
        );
    }
    let mut worst = 0.0f64;
    for q in phonon_suite::commensurate_q(battery.replication) {
        let (_, analytic, _) = raw_modes(&battery.fc, &battery.primitive, q);
        let (_, reference, _) = raw_modes(&frozen, &battery.primitive, q);
        let mine = frequencies_of(&analytic);
        let theirs = frequencies_of(&reference);
        let gap = phonon_suite::worst_frequency_gap(&mine, &theirs);
        eprintln!(
            "PHONON {label} q={q:?}: analytic [{}] cm⁻¹\n              frozen   [{}] cm⁻¹\n\
             \x20             worst |Δω| {gap:.4} cm⁻¹",
            format_frequencies(&mine),
            format_frequencies(&theirs)
        );
        worst = worst.max(gap);
    }
    assert!(
        worst < tolerance_cm,
        "{label}: the analytic supercell Hessian and the frozen-phonon finite difference \
         disagree by {worst:.4} cm⁻¹ (> {tolerance_cm:.2}). The two routes share the SCF and \
         nothing else, so this is the Hessian"
    );
    worst
}

/// The LO–TO report of a cubic binary: the non-analytic shift along three
/// directions, its rank-one structure and direction independence ASSERTED,
/// the splitting PRINTED.
///
/// Built on the PROJECTED `Γ` (post-ASR), which is the one place in the suite
/// where a projected object is what is physically wanted: the non-analytic
/// term annihilates the rigid translations only when `Σ_κ Z*_κ = 0`, so the
/// acoustic branches have to start at zero for "exactly one branch moves" to
/// be a statement about the term rather than about the residual.
fn report_lo_to(
    label: &str,
    battery: &SupercellBattery,
    model: &gxtb_rs::phonon::nac::ModelBornCharges,
    dielectric: &DielectricResponse,
    literature: &str,
) {
    let primitive = &battery.primitive;
    let (projected, removed) = battery.projected();
    let analytic_gamma = gxtb_rs::phonon::dynmat::dynamical_matrix(&projected, primitive, [0.0; 3])
        .expect("projected D(Γ)");
    let mut transverse =
        gxtb_rs::phonon::dynmat::frequencies_cm(&analytic_gamma).expect("TO frequencies");
    transverse.sort_by(f64::total_cmp);
    eprintln!(
        "PHONON {label}: analytic Γ after an ASR projection of {removed:.3e} Eh/bohr² (no \
         non-analytic term): [{}] cm⁻¹",
        format_frequencies(&transverse)
    );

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
    let masses = phonon_suite::atomic_masses(primitive);

    let mut longitudinal = Vec::new();
    let mut worst_untouched = 0.0f64;
    for direction in [[1.0f64, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]] {
        let shifted = phonon_suite::nonanalytic_shifted_frequencies(
            &analytic_gamma,
            &split,
            direction,
            &masses,
        );
        // Which branch MOVED, by multiset matching rather than by index: a
        // shifted branch crossing another on its way up smears an index-wise
        // comparison over every index it passes.
        let (vanished, appeared) = phonon_suite::rank_one_shift(&transverse, &shifted, 0.5);
        eprintln!(
            "PHONON {label}: LO–TO along {direction:?} — [{}] cm⁻¹; {} branch(es) left \
             ([{}]) and {} arrived ([{}])",
            format_frequencies(&shifted),
            vanished.len(),
            format_frequencies(&vanished),
            appeared.len(),
            format_frequencies(&appeared)
        );
        assert_eq!(
            vanished.len(),
            1,
            "{label}: the non-analytic term along {direction:?} moved {} branches, not one. \
             It is a rank-one dyadic along q̂ and annihilates the rigid translations \
             (Σ_κ Z*_κ = 0), so it can lift exactly one",
            vanished.len()
        );
        assert_eq!(
            appeared.len(),
            1,
            "{label}: one branch left but {} arrived",
            appeared.len()
        );
        // Everything that did NOT move, measured: the matching above admits a
        // 0.5 cm⁻¹ window, so the residual movement inside it is reported.
        let mut untouched = 0.0f64;
        for (after, before) in shifted.iter().zip(transverse.iter()) {
            let moved = (after - before).abs();
            if moved < 0.5 {
                untouched = untouched.max(moved);
            }
        }
        worst_untouched = worst_untouched.max(untouched);
        longitudinal.push((vanished[0], appeared[0]));
    }
    eprintln!(
        "PHONON {label}: worst movement of a NON-longitudinal branch under the non-analytic \
         term {worst_untouched:.4} cm⁻¹"
    );
    assert!(
        worst_untouched < 0.5,
        "{label}: the non-analytic term moved a branch other than the longitudinal one by \
         {worst_untouched:.4} cm⁻¹"
    );

    let highs: Vec<f64> = longitudinal.iter().map(|(_, high)| *high).collect();
    let spread = highs
        .iter()
        .fold(0.0f64, |acc, value| acc.max((value - highs[0]).abs()));
    eprintln!(
        "PHONON {label}: ω_LO over [100]/[110]/[111] = [{}] cm⁻¹, spread {spread:.4} cm⁻¹ \
         (a cubic crystal has NO direction dependence: the non-analytic term's non-zero \
         eigenvalue is 4πz²/Vε whatever q̂ is)",
        format_frequencies(&highs)
    );
    assert!(
        spread < 0.5,
        "{label}: ω_LO depends on direction by {spread:.4} cm⁻¹ in a CUBIC crystal — a \
         symmetry violation in Z*, ε∞ or the kernel"
    );
    let (to, lo) = longitudinal[0];
    eprintln!(
        "QUALITATIVE {label}: LO–TO splitting ω_LO − ω_TO = {lo:.2} − {to:.2} = {:.2} cm⁻¹; \
         the sign must be POSITIVE (the long-range field stiffens the longitudinal branch): \
         {}. Literature: {literature} (REPORTED, not gated — g-xTB is semi-empirical, and \
         design §14 makes absolute agreement a report rather than a gate)",
        lo - to,
        if lo > to { "MET" } else { "NOT MET" }
    );
}

// ---------------------------------------------------------------------------
// Gate 1 — ε∞ symmetric and positive definite, on every structure that has one
// ---------------------------------------------------------------------------

/// **The gate that was absent everywhere**: `ε∞` symmetric AND positive
/// definite, for all four structures at once.
///
/// One converged SCF plus three field-response solves per structure — the
/// cheapest gate in the suite (ZnO's dielectric response measured **1 s**
/// beside a 1427 s Hessian), and the only one that falsifies a `ε∞` the
/// crystal cannot have.
///
/// The `[1,1,1]` torus is deliberate: it is the cheapest, and `ε∞` is FAR from
/// its dense-`k` limit there (NaCl measures 95 at `[1,1,1]` against 12 at
/// `[3,1,1]`). That does not weaken the gate — symmetry and positive
/// definiteness are identities the response must satisfy on EVERY torus, and
/// a torus where `ε∞` is large is the harder test of positive definiteness,
/// not the easier one.
///
/// `cargo test --release --test phonon_structures_gaps -- --ignored --nocapture \
///  every_structure_has_a_symmetric_positive_definite_dielectric_tensor`
#[test]
#[ignore = "runtime: one [1,1,1] supercell SCF plus three field-response solves for each of \
            NaCl, distorted NaCl, ZnS, CaF2 and ZnO; cost NOT YET MEASURED as a group — the \
            ZnO leg alone measured 1 s beside its 1427 s Hessian. Run \
            tools/scripts/phonon_suite_calibration.sh"]
fn every_structure_has_a_symmetric_positive_definite_dielectric_tensor() {
    let cases: Vec<(&str, Molecule)> = vec![
        ("rocksalt NaCl", fixtures::rocksalt_nacl()),
        (
            "rocksalt NaCl distorted",
            fixtures::rocksalt_nacl_distorted(0.20),
        ),
        ("zincblende ZnS", fixtures::zincblende_zns()),
        ("fluorite CaF2", fixtures::fluorite_caf2()),
        ("wurtzite ZnO", fixtures::wurtzite_zno()),
    ];
    let mut gated = 0usize;
    let mut refused: Vec<&str> = Vec::new();
    for (label, primitive) in cases {
        let Some(response) = dielectric(label, &primitive, [1, 1, 1]) else {
            refused.push(label);
            continue;
        };
        let (_asymmetry, values) =
            assert_dielectric_symmetric_positive_definite(label, &response, EPSILON_ASYMMETRY_MAX);
        gated += 1;
        // Wurtzite: uniaxial about c, so two eigenvalues coincide and the
        // third does not. The EQUALITY half was already asserted elsewhere;
        // the INEQUALITY half was only ever printed, and it is the half that
        // says the fixture is hexagonal rather than cubic.
        if label == "wurtzite ZnO" {
            let basal = (values[1] - values[0])
                .abs()
                .min((values[2] - values[1]).abs());
            let axial = (values[2] - values[0]).abs();
            eprintln!(
                "PHONON {label}: uniaxial ε∞ — the two basal eigenvalues agree to \
                 {basal:.3e}, and the axial one differs from them by {axial:.6} \
                 (ε_xx = ε_yy ≠ ε_zz)"
            );
            assert!(
                basal <= 1.0e-6 * values[2].abs(),
                "{label}: the two BASAL eigenvalues of ε∞ differ by {basal:.6e} — P6₃mc \
                 makes them equal"
            );
            assert!(
                axial > 1.0e-3 * values[2].abs(),
                "{label}: the axial eigenvalue of ε∞ differs from the basal ones by only \
                 {axial:.6e}. A wurtzite ε∞ is ANISOTROPIC; an isotropic one here would \
                 make every direction-dependence gate below vacuous"
            );
        }
    }
    eprintln!(
        "PHONON ε∞ battery: {gated} structures gated, {} refused by the solver's typed \
         instability check ({refused:?})",
        refused.len()
    );
    assert!(
        gated >= 3,
        "only {gated} structures produced a ε∞ at all; the battery covers less than it claims"
    );
}

// ---------------------------------------------------------------------------
// Gate 2 + 3 — the spectrum-union folding identity and the degeneracy floor
// ---------------------------------------------------------------------------

/// The SPECTRUM-UNION folding identity on the anisotropic torus of every
/// structure, plus the measured degeneracy floor at Γ.
///
/// Both ride ONE supercell Hessian per structure and cost no extra SCF beyond
/// it. The folding identity is the union form of design §14 gate (d); the
/// degeneracy floor is the measurement that replaces the suite's round
/// 1.0 cm⁻¹ window with a number.
///
/// `cargo test --release --test phonon_structures_gaps -- --ignored --nocapture \
///  the_spectrum_union_folds_and_the_degeneracy_floor_is_measured`
#[test]
#[ignore = "runtime: one [2,1,1] NaCl analytic supercell Hessian (4 atoms; 561 s measured on \
            the Windows reference machine) — the folding identity and the degeneracy floor \
            both ride it at no extra SCF cost. Run \
            tools/scripts/phonon_suite_calibration.sh"]
fn the_spectrum_union_folds_and_the_degeneracy_floor_is_measured() {
    let battery = SupercellBattery::build(
        "rocksalt NaCl",
        fixtures::rocksalt_nacl(),
        ANISOTROPIC_TORUS,
        &scf(),
    );
    battery.assert_raw_force_constant_identities(1.0e-3, 1.0e-5);
    let worst = battery.assert_spectrum_union_folding(FOLDING_TOLERANCE_CM);
    eprintln!(
        "PHONON rocksalt NaCl {ANISOTROPIC_TORUS:?}: spectrum-union folding worst |Δω| \
         {worst:.6e} cm⁻¹"
    );

    // The Γ degeneracy floor on the SYMMETRIC torus, where Fm-3m's T₁ᵤ triple
    // is intact. The anisotropic torus above deliberately breaks it (the
    // suite's own attribution control measured {−254.3, −254.3, +84.6} there),
    // so the floor is measured on [1,1,1].
    let symmetric = SupercellBattery::build(
        "rocksalt NaCl",
        fixtures::rocksalt_nacl(),
        [1, 1, 1],
        &scf(),
    );
    let (_, gamma_modes) = symmetric.assert_q_identities([0.0; 3], 1.0e-9, 1.0e-12);
    let frequencies = frequencies_of(&gamma_modes);
    let (acoustic, optic, weight) = split_acoustic_optic(&gamma_modes, &symmetric.primitive);
    assert!(
        (weight - 3.0).abs() < 1.0e-6,
        "the rigid translations are spread over more than three Γ branches (weight \
         {weight:.6} of 3)"
    );
    eprintln!(
        "PHONON rocksalt NaCl [1,1,1]: acoustic [{}] cm⁻¹, optic [{}] cm⁻¹",
        format_frequencies(&acoustic),
        format_frequencies(&optic)
    );
    // Fm-3m: the three optic branches are ONE T₁ᵤ triple.
    assert_degeneracy_floor("rocksalt NaCl Γ optic", &optic, &[3], DEGENERACY_TARGET_CM);
    eprintln!(
        "PHONON rocksalt NaCl [1,1,1]: full Γ spectrum [{}] cm⁻¹",
        format_frequencies(&frequencies)
    );
    symmetric.assert_spectrum_union_folding(FOLDING_TOLERANCE_CM);
}

/// The DEGENERACY FLOOR of the first four structures, measured on the
/// SYMMETRY-PRESERVING `[1,1,1]` torus.
///
/// The suite's existing degeneracy gates cluster at **1.0 cm⁻¹** while the design notes
/// §14's target is **0.05**. A clustering window is not a measurement: it says
/// "these branches are within 1 cm⁻¹ of each other", which a structure whose
/// multiplet is split by 0.9 cm⁻¹ passes. What this test measures instead is
/// the WORST SPLITTING INSIDE each multiplet, with the multiplet sizes taken
/// from the space group and the partition taken by ORDER — so the number is
/// the degeneracy defect itself, and the assert can then sit at the design notes
/// target rather than at a round window.
///
/// The `[1,1,1]` torus is required, not chosen for cost: an `[n,1,1]` torus
/// breaks the point group of the SAMPLING (the suite's own attribution control
/// measured NaCl's Γ optic triple as `{−254.3, −254.3, +84.6}` cm⁻¹ on
/// `[2,1,1]`), so a degeneracy gate there would be asserting a falsehood.
///
/// `cargo test --release --test phonon_structures_gaps -- --ignored --nocapture \
///  the_degeneracy_floor_of_every_structure_is_measured`
#[test]
#[ignore = "runtime: one [1,1,1] analytic supercell Hessian each for NaCl (141 s uncontended), \
            ZnS (413-541 s), CaF2 (773-1697 s) and ZnO (803 s) — about 40 minutes \
            uncontended. Run tools/scripts/phonon_suite_calibration.sh"]
fn the_degeneracy_floor_of_every_structure_is_measured() {
    // (label, fixture, the multiplet sizes the space group demands of the
    // OPTIC branches at Γ).
    let cases: Vec<(&str, Molecule, Vec<usize>)> = vec![
        // Fm-3m: one T₁ᵤ triple.
        ("rocksalt NaCl", fixtures::rocksalt_nacl(), vec![3]),
        // F-43m: one T₂ triple.
        ("zincblende ZnS", fixtures::zincblende_zns(), vec![3]),
        // Fm-3m, 1:2 stoichiometry: T₂g (Raman) + T₁ᵤ (IR).
        ("fluorite CaF2", fixtures::fluorite_caf2(), vec![3, 3]),
        // P6₃mc: A₁ + 2B₁ + E₁ + 2E₂ over nine optic branches. Stated as a
        // MULTISET of sizes rather than an ordered partition — the ordering is
        // model dependent, and the suite's own ZnO gate records that its first
        // calibration expected the wrong one.
        (
            "wurtzite ZnO",
            fixtures::wurtzite_zno(),
            vec![2, 1, 1, 2, 2, 1],
        ),
    ];
    let mut measured: Vec<(String, f64, f64)> = Vec::new();
    for (label, primitive, sizes) in cases {
        let battery = match SupercellBattery::try_build(label, primitive, [1, 1, 1], &scf()) {
            Ok(battery) => battery,
            Err(error) => {
                phonon_suite::report_reference_instability(label, [1, 1, 1], &error);
                continue;
            }
        };
        battery.assert_raw_force_constant_identities(1.0e-3, 1.0e-5);
        battery.assert_spectrum_union_folding(FOLDING_TOLERANCE_CM);
        let (_, gamma_modes) = battery.assert_q_identities([0.0; 3], 1.0e-9, 1.0e-12);
        let (acoustic, optic, weight) = split_acoustic_optic(&gamma_modes, &battery.primitive);
        assert!(
            (weight - 3.0).abs() < 1.0e-6,
            "{label}: the rigid translations are spread over more than three Γ branches \
             (weight {weight:.6} of 3), so no acoustic/optic partition is well defined"
        );
        eprintln!(
            "PHONON {label} [1,1,1]: acoustic [{}] cm⁻¹, optic [{}] cm⁻¹",
            format_frequencies(&acoustic),
            format_frequencies(&optic)
        );
        let ordered = ordered_sizes_matching_multiset(&optic, &sizes);
        let (intra, gap) = multiplet_splitting(&optic, &ordered);
        eprintln!(
            "PHONON {label}: DEGENERACY FLOOR — pattern {ordered:?}, worst splitting INSIDE a \
             multiplet {intra:.6e} cm⁻¹, smallest gap BETWEEN multiplets {gap:.4} cm⁻¹ \
             (the design notes target 0.05; the suite's existing clustering window is 1.0)"
        );
        measured.push((label.to_string(), intra, gap));
    }
    eprintln!("PHONON DEGENERACY FLOOR SUMMARY:");
    for (label, intra, gap) in &measured {
        eprintln!(
            "  {label}: worst intra-multiplet {intra:.6e} cm⁻¹, smallest inter-multiplet gap \
             {gap:.4} cm⁻¹, design §0.05 target {}",
            if *intra <= DEGENERACY_TARGET_CM {
                "MET"
            } else {
                "NOT MET"
            }
        );
    }
    assert!(
        measured.len() >= 3,
        "only {} structures produced a Γ spectrum; the floor summary covers less than it \
         claims",
        measured.len()
    );
    // The gate: every structure that produced a spectrum meets the design notes'
    // 0.05 cm⁻¹ target. A structure that cannot is a FINDING to record with
    // its reason (SCF tolerance, BvK torus, CG residual), not a threshold to
    // widen — so this assert names every offender rather than the worst one.
    let offenders: Vec<&(String, f64, f64)> = measured
        .iter()
        .filter(|(_, intra, _)| *intra > DEGENERACY_TARGET_CM)
        .collect();
    assert!(
        offenders.is_empty(),
        "these structures do not meet the design §14 degeneracy target of 0.05 cm⁻¹: \
         {offenders:?}. Record WHY (SCF tolerance, BvK torus, CG residual) in this test and \
         in the report before changing anything else"
    );
}

/// Reorder a multiset of multiplet sizes to match the ACTUAL clustering of a
/// spectrum, so the ordered partition [`multiplet_splitting`] needs is derived
/// from the measurement rather than from an assumed ordering.
///
/// Greedy from the low end, taking the LARGEST size that still forms a tight
/// cluster. The suite's ZnO gate records that its first calibration asserted
/// six doublets and MEASURED `[2, 2, 4, 4]` — "the measurement is right and the
/// expectation was wrong" — which is exactly the failure this avoids for the
/// ORDERING while keeping the SIZES a space-group statement.
///
/// **Largest-first is load-bearing, not a tie-break convenience.** A singleton
/// always has a spread of exactly zero, so a "tightest cluster" rule picks it
/// every time and shatters every real multiplet: on ZnO's measured optic set
/// `[−843.24, −843.24, −767.76, −680.08, −680.08, −161.83, 110.55, 110.55,
/// 408.32]` the minimal-spread rule returned `[1,1,1,2,2,2]` and reported an
/// intra-multiplet splitting of 297.77 cm⁻¹ — the GAP between two different
/// modes, not a broken degeneracy. Preferring the largest size whose cluster
/// is still tight to [`DEGENERACY_TARGET_CM`] returns `[2,1,2,1,2,1]`, which
/// is what the space group actually demands.
fn ordered_sizes_matching_multiset(frequencies: &[f64], sizes: &[usize]) -> Vec<usize> {
    let spread_of = |start: usize, size: usize| -> f64 {
        let group = &frequencies[start..start + size];
        group.iter().fold(f64::NEG_INFINITY, |a, b| a.max(*b))
            - group.iter().fold(f64::INFINITY, |a, b| a.min(*b))
    };
    let mut remaining: Vec<usize> = sizes.to_vec();
    let mut out = Vec::with_capacity(sizes.len());
    let mut start = 0usize;
    while start < frequencies.len() && !remaining.is_empty() {
        // First choice: the LARGEST remaining size whose cluster is tight.
        let mut chosen: Option<usize> = None;
        for (index, &size) in remaining.iter().enumerate() {
            if start + size > frequencies.len() {
                continue;
            }
            if spread_of(start, size) <= DEGENERACY_TARGET_CM
                && chosen.is_none_or(|best| remaining[best] < size)
            {
                chosen = Some(index);
            }
        }
        // Fallback: nothing is tight, so take the tightest — and let the
        // caller's assert report the splitting it finds.
        let index = chosen.unwrap_or_else(|| {
            let mut best: Option<(usize, f64)> = None;
            for (index, &size) in remaining.iter().enumerate() {
                if start + size > frequencies.len() {
                    continue;
                }
                let spread = spread_of(start, size);
                if best.is_none_or(|(_, worst)| spread < worst) {
                    best = Some((index, spread));
                }
            }
            best.expect("at least one remaining size fits").0
        });
        let size = remaining.remove(index);
        out.push(size);
        start += size;
    }
    out
}

// ---------------------------------------------------------------------------
// Gate 4 — ZnS and CaF2 brought up to the NaCl protocol
// ---------------------------------------------------------------------------

/// Zincblende ZnS: the two-route gate, the `ε∞` and LO–TO report, and the
/// acoustic-dispersion sign — the three things the structure had none of.
///
/// All three ride ONE `[2,1,1]` analytic supercell Hessian: the two-route
/// comparison needs the commensurate q's, the acoustic-dispersion report
/// needs the zone boundary, and the LO–TO report needs Γ. The frozen-phonon
/// finite difference is the cheap half (NaCl's measured 58 s against a 1511 s
/// Hessian).
///
/// `cargo test --release --test phonon_structures_gaps -- --ignored --nocapture \
///  zincblende_zns_two_route_lo_to_and_acoustic_dispersion`
#[test]
#[ignore = "runtime: one [2,1,1] ZnS analytic supercell Hessian (4 atoms; the existing \
            zincblende_zns_complex_wavevector_identities measured 3306 s for the same \
            Hessian at machine load ~100) plus a frozen-phonon finite difference, a Z_model \
            build and one dielectric response. Run tools/scripts/phonon_suite_calibration.sh"]
fn zincblende_zns_two_route_lo_to_and_acoustic_dispersion() {
    two_route_lo_to_and_dispersion(
        "zincblende ZnS",
        fixtures::zincblende_zns(),
        "TO(Γ) ≈ 274, LO(Γ) ≈ 352 cm⁻¹ (splitting ≈ 78)",
    );
}

/// Fluorite CaF2, the same three gates. The `[2,1,1]` Hessian here is the
/// most expensive of the four structures (the existing complex-q gate
/// measured 4385 s for it).
///
/// `cargo test --release --test phonon_structures_gaps -- --ignored --nocapture \
///  fluorite_caf2_two_route_lo_to_and_acoustic_dispersion`
#[test]
#[ignore = "runtime: one [2,1,1] CaF2 analytic supercell Hessian (6 atoms; the existing \
            fluorite_caf2_complex_wavevector_identities measured 4385 s for the same \
            Hessian) plus a frozen-phonon finite difference, a Z_model build and one \
            dielectric response — the most expensive gate this file adds. Run \
            tools/scripts/phonon_suite_calibration.sh"]
fn fluorite_caf2_two_route_lo_to_and_acoustic_dispersion() {
    two_route_lo_to_and_dispersion(
        "fluorite CaF2",
        fixtures::fluorite_caf2(),
        "T₂g (Raman) ≈ 322, TO ≈ 257 cm⁻¹; experiment puts the Raman T₂g ABOVE the IR TO by \
         ~65 cm⁻¹",
    );
}

/// The body both cubic gates share: one `[2,1,1]` battery, then the two-route
/// comparison, the spectrum-union folding identity, the `ε∞` battery, the
/// LO–TO report and the acoustic-dispersion report.
fn two_route_lo_to_and_dispersion(label: &str, primitive: Molecule, literature: &str) {
    let battery = SupercellBattery::build(label, primitive.clone(), ANISOTROPIC_TORUS, &scf());
    battery.assert_raw_force_constant_identities(1.0e-3, 1.0e-5);
    battery.assert_gamma_annihilates_translations(1.0e-6);
    battery.assert_q_identities([0.0; 3], 1.0e-9, 1.0e-12);
    let (_, half_modes) = battery.assert_q_identities([0.5, 0.0, 0.0], 1.0e-9, 1.0e-12);

    // (2) the folding identity, free.
    battery.assert_spectrum_union_folding(FOLDING_TOLERANCE_CM);

    // (1a) the two-route gate.
    let two_route = assert_two_route_agreement(label, &battery, 1.0);
    eprintln!("PHONON {label}: two-route worst |Δω| {two_route:.4} cm⁻¹ (gate 1.0)");

    // (1c) the acoustic-dispersion sign, at the zone boundary of this torus.
    let (_, gamma_modes, _) = raw_modes(&battery.fc, &battery.primitive, [0.0; 3]);
    report_acoustic_dispersion_sign(
        label,
        &gamma_modes,
        &battery.primitive,
        &frequencies_of(&half_modes),
        "q = (½,0,0)",
    );

    // (1b) ε∞ and LO–TO, on the SYMMETRIC torus (a cubic LO–TO statement
    // needs a torus that keeps the cubic point group; the [2,1,1] one does
    // not, which is exactly what the suite's own attribution control measured
    // on NaCl).
    let symmetric = SupercellBattery::build(label, primitive.clone(), [1, 1, 1], &scf());
    let Some(response) = dielectric(label, &primitive, [1, 1, 1]) else {
        eprintln!(
            "FINDING {label}: no ε∞ on [1,1,1] — the LO–TO report below is SKIPPED rather \
             than built on a refused response"
        );
        return;
    };
    assert_dielectric_symmetric_positive_definite(label, &response, EPSILON_ASYMMETRY_MAX);
    let calc = phonon_suite::calculator();
    match gxtb_rs::phonon::nac::model_born_charges(&calc, &primitive, [1, 1, 1], &scf()) {
        Ok(model) => {
            eprintln!(
                "PHONON {label}: Z_model ASR removed {:.3e} e before the LO–TO kernel; \
                 charge-conservation residual {:.3e} e/bohr",
                model.born.asr_removed(),
                model.charge_conservation_residual
            );
            report_lo_to(label, &symmetric, &model, &response, literature);
        }
        Err(error) => {
            phonon_suite::report_reference_instability(label, [1, 1, 1], &error);
        }
    }
}
