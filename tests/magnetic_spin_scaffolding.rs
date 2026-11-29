// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Shape gates for the magnetic (design §8 (magnetic-field response)) and spin (design §9 (spin response))
//! scaffolding.
//!
//! These tests assert properties of the STRUCTURE rather than of any physical
//! number, because that is what scaffolding is for:
//!
//! 1. every deferral from the two tracks is a typed
//!    [`gxtb_rs::error::GxtbError::NotImplemented`] whose `stage` names a
//!    roadmap stage AND cites a design section that actually exists in
//!    `docs/design.md` (checked against the file, not against a list);
//! 2. the design §2.1 classification rows of every magnetic/spin perturbation
//!    are what the table says, including the ones the solver dispatches on;
//! 3. the anti-Hermitian silent set is derived from the term registry's
//!    `p_dependence` rather than hand-kept;
//! 4. nothing in either track returns a placeholder number: the only zero
//!    either track produces is the orbital magnetization, and it is labelled
//!    as an exact identity.

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::error::GxtbError;
use gxtb_rs::integrals::{GeneratedScfOptions, GeneratedScfState};
use gxtb_rs::magnetic::giao::SecondMoment;
use gxtb_rs::magnetic::periodic::{OrbitalMagnetizationRoute, orbital_magnetization};
use gxtb_rs::molecule::{CoordinateUnit, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::response::perturbation::{
    KCoupling, KernelSectors, OperatorParity, Perturbation, PerturbationId, PerturbationSpin,
    Provenance, ScalarKind, perturbation_for,
};
use gxtb_rs::spin::collinear::{LocalSpinField, SpinReference};
use gxtb_rs::spin::coupling::{NuclearMomentChannel, NuclearMomentPerturbation};
use gxtb_rs::spin::noncollinear::{
    MagnonPerturbation, NoncollinearExchangeRoute, RotatingFrameOverlap, SpinSpiral,
};

/// The normative plan, read at compile time so the design notes citations in the
/// refusals are checked against the document rather than against a list that
/// could go stale (the `include_str!` idiom `src/error.rs`'s deferral audit
/// uses).
const SPEC: &str = include_str!("../docs/design.md");

fn water() -> (
    GxtbCalculator,
    Molecule,
    GeneratedScfOptions,
    GeneratedScfState,
) {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let molecule =
        Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
    let options = GeneratedScfOptions::default();
    let state = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("water SCF");
    (calculator, molecule, options, state)
}

/// Every `§X.Y` citation inside a stage string.
fn spec_citations(stage: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = stage;
    while let Some(at) = rest.find('§') {
        let tail = &rest[at + '§'.len_utf8()..];
        let end = tail
            .find(|c: char| !(c.is_ascii_digit() || c == '.'))
            .unwrap_or(tail.len());
        let mut section = tail[..end].to_string();
        while section.ends_with('.') {
            section.pop();
        }
        if !section.is_empty() {
            out.push(format!("§{section}"));
        }
        rest = &tail[end..];
    }
    out
}

/// The head of a stage label, i.e. the roadmap item: the text before its
/// parenthesised citation.
fn stage_head(stage: &str) -> &str {
    stage.split('(').next().unwrap_or("").trim()
}

/// The two SETTINGS the spinor SCF refuses by name.
///
/// Production's DIIS is a PER-SPIN mixer, so a joint window over the `2n`
/// complex Fock is a different trajectory and would break design §9.3 gate (i)
/// rather than merely accelerate; and the level-shift virtual projector
/// `S − SPS/f_max` is a per-spin-channel object whose spinor form has not been
/// derived. They replace the `noncollinear_scf` / `magnon_susceptibility` rows
/// this ledger used to carry — those two SHIPPED (design §9.3 (the molecular noncollinear SCF) and theory
/// §15.7), so keeping them here would have been a lie about what is missing.
///
/// **They are NOT deferrals** (corrected). Each is a
/// statement about the settings the caller passed, each names the setting that
/// works, and the observable is produced the moment the caller uses it — the design notes
/// §15(h2)'s `InvalidInput`. They used to be `NotImplemented` refusals,
/// which was false twice: the crate implements both mixers (per spin, and what
/// is declined is the 2n spinor basis), and design §9.3's molecular noncollinear SCF owns the
/// molecular non-collinear SCF and its five gates, not a mixer window. So they
/// are gated by [`the_spinor_scf_settings_are_input_statements_not_deferrals`]
/// instead of by the deferral ledger, and
/// [`every_magnetic_and_spin_hole_is_a_typed_deferral_naming_a_real_spec_section`]
/// keeps the ledger's original ≥ 15 floor over BOTH lists so the reclassification
/// cannot quietly shrink the scaffolding's coverage.
fn spinor_scf_setting_refusals() -> Vec<(&'static str, GxtbError)> {
    use gxtb_rs::scf::ScfOptions;
    use gxtb_rs::spin::noncollinear::{
        NoncollinearScfInput, SpinBlockDensity, SpinorOccupation, extract_core_hamiltonian,
        run_noncollinear_scf,
    };
    let (_calculator, _molecule, _options, mut state) = water();
    let route = NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder;
    let h_core = extract_core_hamiltonian(&mut state, route).expect("h_core");
    let overlap = state.overlap.clone();
    let density = state
        .electronic_state
        .density
        .clone()
        .expect("converged density");
    let electrons = density
        .trace_product(&overlap)
        .expect("tr(PS)")
        .round()
        .max(0.0) as usize;
    let half = density.scaled(0.5);
    let initial = SpinBlockDensity::from_collinear(&half, &half).expect("collinear embedding");
    let input = NoncollinearScfInput {
        h_core,
        overlap,
        occupation: SpinorOccupation::Aufbau { electrons },
        initial,
        route,
    };
    let base = ScfOptions {
        diis_size: 1,
        level_shift: 0.0,
        ..ScfOptions::default()
    };
    let with_diis = ScfOptions {
        diis_size: 8,
        ..base.clone()
    };
    let with_level_shift = ScfOptions {
        level_shift: 0.1,
        ..base
    };
    vec![
        (
            "noncollinear::run_noncollinear_scf(diis)",
            run_noncollinear_scf(&input, &mut state.scc_potential, &with_diis).unwrap_err(),
        ),
        (
            "noncollinear::run_noncollinear_scf(level_shift)",
            run_noncollinear_scf(&input, &mut state.scc_potential, &with_level_shift).unwrap_err(),
        ),
    ]
}

/// Collect every typed deferral the two tracks' public entry points produce.
fn every_deferral() -> Vec<(&'static str, GxtbError)> {
    let (_, _, options, state) = water();
    let h0 = gxtb_rs::magnetic::giao::h0_first_derivative(&state, &options)
        .expect("the London derivative includes generated H0 anisotropy");
    assert!(h0.iter().any(|matrix| matrix.max_abs() > 1e-5));
    for matrix in h0 {
        let antisymmetry = matrix.sub(&matrix.transpose().scaled(-1.0)).unwrap().max_abs();
        assert!(antisymmetry < 1e-13, "London H0 anti-Hermiticity defect {antisymmetry:e}");
    }
    let rows: Vec<(&'static str, GxtbError)> = vec![
        (
            "susceptibility::magnetizability_geometry_gradient",
            gxtb_rs::magnetic::susceptibility::magnetizability_geometry_gradient(
                &state,
                &options,
                gxtb_rs::magnetic::MagneticModel::LondonPhasePlusTmag,
            )
            .unwrap_err(),
        ),
        // `susceptibility::magnetizability` and
        // `susceptibility::finite_field_susceptibility_oracle` used to be
        // listed here. Both SHIPPED (design §8.2 (the imaginary response and magnetizability)): `χ` is analytic
        // through the imaginary (anti-Hermitian) CPSCF, and the oracle is the
        // finite-`B` complex SCF of `magnetic::field` — the refusal said it
        // "needs a test-only scf_complex", and that module has landed. They
        // are gated in `src/magnetic/susceptibility.rs` (N1 covariance, the
        // oracle at 1e-3 and the Richardson arbitration, the one-centre
        // Langevin closed form, `χ_αβ = χ_βα`). What the module still refuses
        // is the UHF `χ` per spin, which is an `InvalidInput` ROUTING
        // statement about the caller's state rather than a deferral.
        // `shielding::nuclear_attraction_matrix`, `nuclear_field_matrices` and
        // `nuclear_field_gradient_matrices` used to be listed here. They
        // SHIPPED (design §8.3 (NMR integral families)): they forward to `formula::coulomb`'s
        // McMurchie–Davidson family in the state's own AO basis, gated in
        // `tests/coulomb_integrals.rs`.
        (
            "periodic::orbital_magnetization(ModernTheory, Exact)",
            orbital_magnetization(
                &state,
                OrbitalMagnetizationRoute::ModernTheory,
                SecondMoment::Exact,
            )
            .unwrap_err(),
        ),
        (
            "periodic::direct_nmr_shieldings",
            gxtb_rs::magnetic::periodic::direct_nmr_shieldings(&state).unwrap_err(),
        ),
        (
            "periodic::periodic_susceptibility",
            gxtb_rs::magnetic::periodic::periodic_susceptibility(&state).unwrap_err(),
        ),
        (
            "collinear::uniform_spin_magnetizability",
            gxtb_rs::spin::collinear::uniform_spin_magnetizability(&state).unwrap_err(),
        ),
        // `noncollinear::noncollinear_scf` used to be listed here. It SHIPPED
        // (design §9.3 (the molecular noncollinear SCF)): the molecular spinor SCF is computed, so it is no
        // longer a hole. The refusal it left behind — an exchange route that
        // cannot satisfy the bit-identity gate — is an `InvalidInput`
        // statement about the caller's request, not a deferral, and belongs to
        // the unit gate `only_the_uhf_operation_order_can_satisfy_the_bit_identity_gate`
        // rather than to this ledger.
        (
            "noncollinear::spiral_energy",
            gxtb_rs::spin::noncollinear::spiral_energy(
                &state,
                SpinSpiral {
                    q_s: [0.2, 0.0, 0.0],
                },
                RotatingFrameOverlap::SpinBlockValued,
            )
            .unwrap_err(),
        ),
        // `noncollinear::magnon_susceptibility` used to be listed here. It
        // SHIPPED (design §9.3, theory §15.7) and its SIGNATURE changed — the
        // observable is a shell × shell Hermitian matrix, not a scalar — so it
        // now lives at `spin::magnon::magnon_susceptibility` and COMPUTES for
        // a molecular reference at `q = 0`. What it still refuses is a
        // PERIODIC state (a typed spin-spiral deferral) and a molecular `q ≠ 0`
        // (an `InvalidInput` about the request); both are gated in
        // `src/spin/magnon.rs`. The periodic refusal is not exercised here
        // because this fixture is molecular.
    ];
    rows
}

/// GATE 1: every hole in the two tracks is a TYPED deferral whose stage names
/// a roadmap code and cites a design section that exists.
///
/// The design notes citation is checked against `docs/design.md` itself, so a
/// refusal cannot point at a section that was never written — which is the
/// difference between "the deferral ledger is a type query" and "the deferral
/// ledger is a habit".
#[test]
fn every_magnetic_and_spin_hole_is_a_typed_deferral_naming_a_real_spec_section() {
    // The roadmap items design §14 assigns to these two tracks: §8 (molecular
    // magnetism), §9.1–9.2 (collinear spin response, nuclear moments and
    // J coupling), §8.4–8.6 (PBC orbital magnetization through the periodic
    // susceptibility) and §9.3 (noncollinear g-xTB, whose sub-stages share
    // that head label).
    let known_heads = [
        "molecular GIAO conventions",
        "the imaginary response and magnetizability",
        "NMR integral families",
        "PBC orbital magnetization",
        "converse NMR",
        "collinear spin response",
        "nuclear-moment perturbations and J coupling",
        "hyperfine dipolar terms",
        "PBC orbital magnetization",
        "the direct periodic NMR route",
        "the periodic susceptibility",
        "noncollinear g-xTB",
    ];
    let deferrals = every_deferral();
    // COVERAGE FLOOR. An audit moved the two spinor-SCF SETTINGS out of this
    // list (they are `InvalidInput`, gated by
    // `the_spinor_scf_settings_are_input_statements_not_deferrals`), so the
    // floor is asserted over BOTH lists together. Reclassifying a seam is
    // allowed; losing one is not, and a bare count here would have made the
    // two indistinguishable.
    //
    // The floor moved 15 → 13 (and 13 → 11 on the deferral list alone) when
    // design §8.2 (the imaginary response and magnetizability) SHIPPED: `susceptibility::magnetizability` and
    // `susceptibility::finite_field_susceptibility_oracle` are computed now,
    // not deferred, and the list above records which two they are and where
    // their gates live. A seam that ships leaves the ledger; a seam that is
    // merely dropped would take the floor with it, which is why the number is
    // moved deliberately and with the reason written down.
    //
    // It moved again, 13 → 10 (and 11 → 8 on the deferral list alone), when
    // design §8.3 (NMR integral families) and §9.2 nuclear-moment perturbations and J coupling SHIPPED their closed-shell
    // assemblies: the three `shielding` integral forwarders compute (they
    // left the ledger). Open-shell orbital NMR shielding and the four-channel
    // J at fixed spin direction subsequently removed two more deferrals.
    let settings = spinor_scf_setting_refusals();
    assert!(
        deferrals.len() + settings.len() >= 8,
        "only {} refusal seams found ({} typed deferrals + {} setting refusals) — the \
         scaffolding is meant to expose every hole",
        deferrals.len() + settings.len(),
        deferrals.len(),
        settings.len()
    );
    assert!(
        deferrals.len() >= 6,
        "only {} deferral seams found — the scaffolding is meant to expose every hole",
        deferrals.len()
    );
    let mut seen_stages = Vec::new();
    for (label, error) in &deferrals {
        let GxtbError::NotImplemented { feature, stage } = error else {
            panic!("{label}: expected GxtbError::NotImplemented, got {error:?}");
        };
        assert!(!feature.is_empty(), "{label}: empty feature");
        let head = stage_head(stage);
        assert!(
            known_heads.contains(&head),
            "{label}: stage {stage:?} starts with {head:?}, which is not one of the design §14 \
             roadmap codes for the magnetic/spin tracks {known_heads:?}"
        );
        let citations = spec_citations(stage);
        assert!(
            !citations.is_empty(),
            "{label}: stage {stage:?} names no the design notes section"
        );
        for citation in &citations {
            assert!(
                SPEC.contains(citation.as_str()),
                "{label}: stage {stage:?} cites {citation}, which does not appear in \
                 docs/design.md"
            );
        }
        seen_stages.push(stage.clone());
    }
    seen_stages.sort();
    seen_stages.dedup();
    println!(
        "magnetic/spin deferrals: {} seams over {} distinct stages {seen_stages:?}",
        deferrals.len(),
        seen_stages.len()
    );
}

/// GATE 1b: the OTHER half of gate 1 — a refusal that is a statement about the
/// caller's SETTINGS must not masquerade as a roadmap gap (design §15(h2),
/// audit).
///
/// The two spinor-SCF settings are the crate's clearest instance of the shape
/// §15(h2) legislates against: the message itself ends with "Run with
/// `diis_size = 1`", i.e. it hands back a setting that produces the very
/// observable the caller asked for — so the run is one keyword from success,
/// and `NotImplemented` would say the crate cannot do a thing it does (both
/// mixers exist, per spin) while pinning it on noncollinear g-xTB, which owns the
/// molecular non-collinear SCF and its five gates, not a mixer window.
///
/// Asserted here rather than left to prose because the previous wording
/// survived review by being *plausible*: it named a real stage and a real
/// reason, and only the working alternative in its own last sentence gave it
/// away.
#[test]
fn the_spinor_scf_settings_are_input_statements_not_deferrals() {
    let settings = spinor_scf_setting_refusals();
    assert_eq!(
        settings.len(),
        2,
        "expected the diis_size and level_shift seams"
    );
    for (label, error) in &settings {
        let GxtbError::InvalidInput(message) = error else {
            panic!(
                "{label}: a setting with a working alternative is an InvalidInput statement \
                 about the request, not a stage-owned deferral: {error:?}"
            );
        };
        // The working alternative must be IN the message: that is what makes
        // it an input statement rather than a gap, so it is the thing to
        // assert rather than the classification alone.
        let alternative = if label.contains("level_shift") {
            "level_shift = 0"
        } else {
            "diis_size = 1"
        };
        assert!(
            message.contains(alternative),
            "{label}: the refusal must name the setting that works ({alternative:?}), which is \
             what distinguishes it from a roadmap gap: {message}"
        );
        println!("spinor SCF setting refusal — {label}: {message}");
    }
}

/// GATE 2a: the design §2.1 rows of `B{α}` — the crate's only ANTI-HERMITIAN
/// perturbation, and the only one with an imaginary `S^(B)`.
///
/// The rows are what the solver dispatches on, so they are asserted rather
/// than trusted: `AntiHermitian` is what routes the response into the
/// exchange-only sector, and `has_overlap_response = true` is what puts the
/// `−𝔰^a ε` term in the right-hand side and fixes the occupied–occupied block
/// at `−½𝔰^a_oo`.
#[test]
fn the_magnetic_field_perturbation_fills_the_spec_table_row() {
    let b = perturbation_for(PerturbationId::MagneticField { axis: 1 });
    assert_eq!(b.parity(), OperatorParity::AntiHermitian);
    assert_eq!(
        b.scalar(),
        ScalarKind::Real,
        "real once the i is factored out"
    );
    assert_eq!(b.spin(), PerturbationSpin::Singlet);
    assert_eq!(b.k_coupling(), KCoupling::Molecular);
    assert!(
        b.has_overlap_response(),
        "GIAO makes the basis field-dependent: there IS an imaginary S^(B)"
    );
    assert_eq!(
        b.kernel_sectors(),
        KernelSectors::ExchangeOnly,
        "on an antisymmetric delta-P every symmetric-dual-population term is silent"
    );
}

/// GATE 2b: the spin field's rows, INCLUDING the reference dependence.
///
/// design §2.1 gives `SpinField{A}` as "Triplet/PerSpin"; the choice is a
/// property of the REFERENCE (a closed shell has a degenerate triplet, an open
/// shell does not), which is why `spin::collinear::LocalSpinField` carries it
/// as a field. The kernel stays `Full`: the charge legs cancel because the
/// perturbation is triplet, not because of its parity.
#[test]
fn the_spin_field_perturbation_rows_depend_on_the_reference() {
    for (reference, expected) in [
        (SpinReference::ClosedShell, PerturbationSpin::Triplet),
        (SpinReference::Unrestricted, PerturbationSpin::PerSpin),
    ] {
        let h = LocalSpinField {
            shell: 0,
            atom: 0,
            reference,
        };
        assert_eq!(h.parity(), OperatorParity::Hermitian);
        assert_eq!(h.scalar(), ScalarKind::Real);
        assert_eq!(h.spin(), expected);
        assert_eq!(h.k_coupling(), KCoupling::Molecular);
        assert!(
            !h.has_overlap_response(),
            "a spin field does not move the basis"
        );
        assert_eq!(h.kernel_sectors(), KernelSectors::Full);
    }
}

/// GATE 2c: the nuclear moment is FOUR perturbations, not one — and PSO is the
/// row that differs.
///
/// FC and SD are Hermitian triplets; PSO is anti-Hermitian and SINGLET, so it
/// goes through the imaginary solver with an exchange-only kernel. A single
/// undifferentiated `NuclearMoment` row would send PSO through the triplet
/// kernel, which no symmetry gate downstream can detect.
#[test]
fn the_nuclear_moment_channels_are_four_different_spec_rows() {
    let rows = [
        (
            NuclearMomentChannel::FermiContact,
            OperatorParity::Hermitian,
            PerturbationSpin::Triplet,
            KernelSectors::Full,
        ),
        (
            NuclearMomentChannel::SpinDipole,
            OperatorParity::Hermitian,
            PerturbationSpin::Triplet,
            KernelSectors::Full,
        ),
        (
            NuclearMomentChannel::ParamagneticSpinOrbit,
            OperatorParity::AntiHermitian,
            PerturbationSpin::Singlet,
            KernelSectors::ExchangeOnly,
        ),
    ];
    for (channel, parity, spin, sectors) in rows {
        let m = NuclearMomentPerturbation {
            atom: 0,
            axis: 1,
            channel,
        };
        assert_eq!(m.parity(), parity, "{channel:?}");
        assert_eq!(m.spin(), spin, "{channel:?}");
        assert_eq!(m.scalar(), ScalarKind::Real, "{channel:?}");
        assert_eq!(m.k_coupling(), KCoupling::Molecular, "{channel:?}");
        assert!(!m.has_overlap_response(), "{channel:?}: no S^(m)");
        assert_eq!(m.kernel_sectors(), sectors, "{channel:?}");
    }
    // The magnon is the fourth spin structure, and it is deliberately NOT a
    // `Perturbation` implementor — see the type's docs.
    let magnon = MagnonPerturbation { q: [0.5, 0.0, 0.0] };
    assert_eq!(magnon.spin(), PerturbationSpin::SpinFlip);
    assert_eq!(magnon.k_coupling(), KCoupling::Bloch { q: [0.5, 0.0, 0.0] });
}

/// GATE 3: the anti-Hermitian silent set is a REGISTRY PROPERTY.
///
/// design §2.1 (amended by a compliance review): the terms that vanish
/// on `δP = iA` are exactly `{SymmetricDualPopulation, SpinPopulation, None}`,
/// and the `DensityBilinear` family survives. Asserting it through
/// `TermDescriptor::p_dependence` — instead of against a hand-written list of
/// term names — is what keeps a newly added term from leaking into the
/// imaginary sector unnoticed.
#[test]
fn the_antihermitian_silent_set_is_derived_from_the_term_registry() {
    use gxtb_rs::integrals::registry::{PDependence, term_registry};
    let silent = gxtb_rs::response::perturbation::antihermitian_silent_terms();
    let mut surviving = Vec::new();
    for term in term_registry() {
        let expected = matches!(
            term.p_dependence,
            PDependence::SymmetricDualPopulation | PDependence::SpinPopulation | PDependence::None
        );
        assert_eq!(
            silent.contains(&term.id),
            expected,
            "term {:?} ({:?})",
            term.id,
            term.p_dependence
        );
        if !expected {
            surviving.push(term.id);
        }
    }
    assert!(
        !surviving.is_empty(),
        "the imaginary CPSCF would have an identically zero kernel"
    );
    println!("anti-Hermitian sector survivors (exchange family): {surviving:?}");
}

/// GATE 4: the ONE zero either track returns is labelled as an exact identity.
///
/// design §8.4 makes `M = 0` for a real-orbital, SOC-free state a FIXTURE, not a
/// missing computation, and the guarantee is structural: every g-xTB
/// real-space block is `f64`, so `H(−k) = H(k)*` and time reversal is
/// unbroken. The result must therefore be exactly zero AND say so in its
/// warnings, so it can never be mistaken for the modern-theory evaluator
/// having run.
#[test]
fn the_only_zero_the_tracks_return_is_the_labelled_time_reversal_identity() {
    let (_calculator, _molecule, _options, state) = water();
    let m = orbital_magnetization(
        &state,
        OrbitalMagnetizationRoute::TimeReversalIdentity,
        SecondMoment::Exact,
    )
    .expect("the identity route always succeeds");
    assert_eq!(m.m, [0.0; 3]);
    assert!(m.converged);
    assert_eq!(m.provenance, Provenance::Analytic);
    assert!(
        m.warnings
            .iter()
            .any(|w| w.contains("EXACTLY") && w.contains("identity")),
        "the zero must be labelled: {:?}",
        m.warnings
    );
}

/// The two non-collinear traps are encoded as VALUES, so neither can be an
/// accident: only one exchange route can satisfy the `q_s = 0` bit-identity
/// gate, and the rotating-frame metric is not the Kronecker identity.
#[test]
fn the_noncollinear_traps_are_encoded_as_types() {
    NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder
        .require_bit_identical_collinear_limit()
        .expect("the UHF operation order is admissible");
    let error = NoncollinearExchangeRoute::StripExchangeFromChargeFock
        .require_bit_identical_collinear_limit()
        .unwrap_err();
    assert!(
        matches!(error, GxtbError::InvalidInput(_)),
        "a caller asking for the wrong route is an INPUT error, not a deferral: {error:?}"
    );
    assert_ne!(
        RotatingFrameOverlap::KroneckerIdentity,
        RotatingFrameOverlap::SpinBlockValued
    );
}

/// The GZ-X go/no-go ladder refuses to ship below its top rung, which is the
/// design §8.6 rule "a no-go means reporting that the assembly is unverified and
/// shipping nothing" expressed as a type.
#[test]
fn the_gzx_ladder_refuses_to_ship_an_unverified_periodic_susceptibility() {
    use gxtb_rs::magnetic::periodic::GzxStage;
    for stage in [
        GzxStage::Unverified,
        GzxStage::NonInteractingHofstadter,
        GzxStage::PlusExchangeKernel,
    ] {
        let error = stage.require_shippable().unwrap_err();
        let GxtbError::NotImplemented { stage: named, .. } = &error else {
            panic!("expected a typed deferral, got {error:?}");
        };
        assert_eq!(stage_head(named), "the periodic susceptibility");
    }
    GzxStage::GxtbProduction
        .require_shippable()
        .expect("the verified stage ships");
}

/// The design notes citation extractor itself, so a silently broken parser cannot make
/// gate 1 vacuous.
#[test]
fn the_spec_citation_extractor_works() {
    assert_eq!(
        spec_citations("molecular GIAO conventions (design §8.1)"),
        vec!["§8.1".to_string()]
    );
    assert_eq!(
        spec_citations("nuclear-moment perturbations and J coupling (design §9.2 and §8.3)"),
        vec!["§9.2".to_string(), "§8.3".to_string()]
    );
    assert!(spec_citations("the periodic susceptibility").is_empty());
    assert_eq!(
        stage_head("noncollinear g-xTB (design §9.3 magnon DFPT)"),
        "noncollinear g-xTB"
    );
    // Non-vacuity of the design notes fixture itself.
    assert!(SPEC.contains("§8.1") && SPEC.contains("§9.3"));
    assert!(!SPEC.contains("§8.99"));
}


#[test]
fn point_spin_dipole_hessian_preserves_its_inverse_cube_distance_law() {
    use gxtb_rs::magnetic::shielding::inverse_distance_hessian;

    let r: [f64; 3] = [2.0, -3.0, 6.0];
    let mut worst = 0.0_f64;
    let mut worst_trace = 0.0_f64;
    for power in [-300, 0, 300] {
        let tensor = inverse_distance_hessian(r.map(|v| v * 2.0_f64.powi(power))).unwrap();
        let units = 2.0_f64.powi(3 * power);
        assert!(tensor.iter().flatten().all(|&v| v.is_finite() && v != 0.0));
        let sum = (0..3).map(|a| tensor[a][a] * units).sum::<f64>();
        worst_trace = worst_trace.max(sum.abs());
        for a in 0..3 {
            for b in 0..3 {
                let numerator = 3.0 * r[a] * r[b] - if a == b {49.0} else {0.0};
                let exact = numerator / 16807.0;
                assert_eq!(tensor[a][b], tensor[b][a]);
                worst = worst.max((tensor[a][b] * units / exact - 1.0).abs());
            }
        }
    }
    for invalid in [[0.0; 3], [f64::NAN,0.0,0.0], [f64::INFINITY,0.0,0.0]] {
        assert!(matches!(inverse_distance_hessian(invalid), Err(gxtb_rs::GxtbError::InvalidInput(_))));
    }
    println!("spin dipole relative error {worst:.3e}, rescaled trace {worst_trace:.3e}");
    assert!(worst < 2.0e-13 && worst_trace < 2.0e-13 * 59.0/16807.0);
}

#[test]
fn shielding_anisotropy_survives_an_isotropic_offset_beyond_its_absolute_ulp() {
    use gxtb_rs::magnetic::shielding::AtomShielding;
    let mut worst = 0.0_f64;
    for offset in [0.0,2.0_f64.powi(20),2.0_f64.powi(50),2.0_f64.powi(1000)] {
        for splitting in [0.0, 0.03125] {
            for skew in [0.0, splitting/4.0] {
                let tensor = AtomShielding {
                    atom_index: 0, atomic_number: 8,
                    sigma_ppm: [
                        [offset, splitting+skew, splitting-skew],
                        [splitting-skew, offset, splitting+skew],
                        [splitting+skew, splitting-skew, offset],
                    ],
                    breakdown: None,
                };
                let exact = 3.0*splitting;
                let actual = tensor.anisotropy_ppm();
                println!("isotropic part {offset:.3e}, anisotropic split {actual:.12} ppm");
                worst = worst.max((actual-exact).abs());
                assert!((actual-exact).abs() < 2.0e-12);
            }
        }
    }
    println!("largest rank-one shielding anisotropy error {worst:.3e} ppm");
}


#[test]
fn a_nodal_p_spin_density_has_zero_contact_and_nonzero_dipolar_integrals() {
    use gxtb_rs::formula::coulomb::{CoulombShell, delta_function_matrix, spin_dipole_matrices};
    let mut worst = 0.0_f64;
    let mut minimum_axial = f64::INFINITY;
    for exponent in [0.125_f64,0.5,2.0] {
        let shells = [CoulombShell {
            angular_momentum:1, center:[0.0;3], exponents:vec![exponent],
            coefficients:vec![1.0], ao_offset:0,
        }];
        let delta = delta_function_matrix(&shells,[0.0;3]).unwrap();
        let d = spin_dipole_matrices(&shells,[0.0;3]).unwrap();
        // In the real spherical order (p_y,p_z,p_x), the spin density
        // occupies only p_z. The independent radial integral of
        // r exp(-2 a r²) and the spherical fourth moments give d_zz.
        assert_eq!(delta[(1,1)],0.0);
        let radial = (2.0*exponent/std::f64::consts::PI).powf(1.5);
        let axial = (16.0*std::f64::consts::PI/15.0)*radial;
        let trace = (0..3).map(|a| d[a][a][(1,1)]).sum::<f64>();
        assert!(trace.abs()/axial < 3.0e-12);
        for a in 0..3 {
            for b in 0..3 {
                let exact = if a == b { if a == 2 { axial } else { -0.5*axial } } else {0.0};
                worst = worst.max((d[a][b][(1,1)] - exact).abs()/axial);
            }
        }
        assert!(d[2][2][(1,1)] > 0.0);
        minimum_axial = minimum_axial.min(d[2][2][(1,1)]);
    }
    assert!(worst < 2.0e-12);
    println!("p nodal dipole tensor relative component error {worst:.3e}, smallest axial value {minimum_axial:.12}");
}

#[test]
fn coincident_nuclear_pso_has_the_signed_radial_angular_p_shell_limit() {
    use gxtb_rs::formula::coulomb::{CoulombShell, pso_matrices};
    let angular = [
        [[0.0,0.0,0.0],[0.0,0.0,1.0],[0.0,-1.0,0.0]],
        [[0.0,0.0,-1.0],[0.0,0.0,0.0],[1.0,0.0,0.0]],
        [[0.0,1.0,0.0],[-1.0,0.0,0.0],[0.0,0.0,0.0]],
    ];
    let order = [1,2,0];
    let mut worst = 0.0_f64;
    for exponent in [0.125_f64,0.5,2.0] {
        let shells = [CoulombShell {
            angular_momentum:1, center:[0.0;3], exponents:vec![exponent],
            coefficients:vec![1.0], ao_offset:0,
        }];
        let result = pso_matrices(&shells,[0.0;3]).unwrap();
        let radial = (4.0*std::f64::consts::PI/3.0) * (2.0*exponent/std::f64::consts::PI).powf(1.5);
        for a in 0..3 {
            for i in 0..3 {
                for j in 0..3 {
                    let value = result[a][(i,j)]/radial;
                    let expected = angular[a][order[i]][order[j]];
                    worst = worst.max((value-expected).abs());
                    assert!((value+result[a][(j,i)]/radial).abs() < 3.0e-12);
                }
            }
        }
        assert!(result[2][(2,0)] > 0.0);
    }
    assert!(worst < 3.0e-12);
    println!("coincident p-shell PSO normalized component error {worst:.3e}");
}


#[test]
fn isotope_conversion_reorders_the_principal_values_of_j() {
    use gxtb_rs::magnetic::hyperfine::{Isotope, default_isotope};
    use gxtb_rs::spin::coupling::{AtomPairCoupling, ChannelValue, CouplingTensors};

    let zeros = [[0.0;3];3];
    let pso = [[-2.0e-6,0.0,0.0],[0.0,0.0,0.0],[0.0,0.0,5.0e-6]];
    let c = ChannelValue::Computed(0.0);
    let mut model = AtomPairCoupling {
        atoms:(0,1), isotopes:(None,None), fc:c,sd:c,dso:c,
        pso:ChannelValue::Computed(1.0e-6), j_hz:None,
        tensors:Some(CouplingTensors { fc:zeros, fc_sd_cross:zeros, sd:zeros, pso, dso:zeros }),
    };
    assert!(model.j_tensor_hz().is_none() && model.j_anisotropy_hz().is_none());
    let mu_n = 0.5_f64/1836.152673426;
    let mut worst = 0.0_f64;
    for (z1,z2,g1,g2) in [
        (1,8,5.5856946893,-0.757516),
        (1,6,5.5856946893,1.404824),
        (14,8,-1.11058,-0.757516),
    ] {
        model.isotopes=(default_isotope(z1),default_isotope(z2));
        let conversion = g1*g2*mu_n*mu_n*6579683920499900.0;
        let expected=(if conversion < 0.0 {4.5e-6} else {6.0e-6})*conversion.abs();
        let j=model.j_tensor_hz().unwrap();
        for i in 0..3 {
            for k in 0..3 {
                assert!((j[i][k] - conversion*pso[i][k]).abs() < 5.0e-13*expected);
            }
        }
        let isotropic=(j[0][0]+j[1][1]+j[2][2])/3.0;
        assert!((isotropic/(conversion*1e-6)-1.0).abs() < 5e-13);
        let actual=model.j_anisotropy_hz().unwrap();
        println!("Z {z1}/{z2}, J anisotropy {actual:.12} Hz");
        worst=worst.max((actual/expected-1.0).abs());
    }
    model.isotopes=(Some(Isotope {label:"zero moment control", g_factor:0.0}),default_isotope(1));
    assert_eq!(model.j_tensor_hz(), Some(zeros));
    assert_eq!(model.j_anisotropy_hz(),Some(0.0));
    assert!(worst < 5.0e-13);
    println!("isotope-ordered J anisotropy relative error {worst:.3e}");
}

#[test]
fn contact_reciprocity_normalizes_finite_opposite_couplings_without_overflow() {
    use gxtb_rs::magnetic::j_coupling::{FermiContactCoupling,FermiContactPair};
    use gxtb_rs::response::perturbation::Provenance;
    let ordered=|atoms,k_fc_au| FermiContactPair {atoms,k_fc_au,isotopes:(None,None),j_fc_hz:None};
    let result=|pairs| FermiContactCoupling {pairs,converged:true,warnings:vec![],provenance:Provenance::Analytic};
    for power in [-1020,0,1023] {
        let s=2.0_f64.powi(power);
        let forward=ordered((0,1),s);
        let reversed=ordered((1,0),-s);
        let report=result(vec![forward,reversed]);
        let residual=report.symmetry_residual_relative().unwrap();
        assert_eq!(report.scale_au(),Some(s));
        assert_eq!(residual,2.0);
        assert_eq!(report.k_fc_au(0,1),Some(s));
        assert_eq!(report.k_fc_au(1,0),Some(-s));
        assert_eq!(result(vec![forward,ordered((1,0),s)]).symmetry_residual_relative(),Some(0.0));
        assert_eq!(result(vec![forward]).symmetry_residual_relative(),None);
        println!("contact reciprocity scale 2^{power}, diagnostic {residual}");
    }
    assert_eq!(result(vec![ordered((0,1),0.0),ordered((1,0),0.0)]).symmetry_residual_relative(),None);
    assert_eq!(result(vec![]).symmetry_residual_relative(),None);
}

#[test]
fn spin_coupling_channels_keep_small_components_after_fc_pso_cancellation() {
    use gxtb_rs::spin::coupling::CouplingTensors;
    let zero = [[0.0;3];3];
    let exact = [[1.5,0.125,0.0],[-0.125,-0.25,0.0],[0.0,0.0,1.0]];
    let mut worst = 0.0_f64;
    for background in [0.0,2.0_f64.powi(55),2.0_f64.powi(500)] {
        for a in [background,-background] {
            let result = CouplingTensors {
                fc:[[a,0.0,0.0],[0.0,a,0.0],[0.0,0.0,a]],
                fc_sd_cross:[[1.0,0.0,0.0],[0.0,-1.0,0.0],[0.0,0.0,0.0]],
                sd:zero,
                pso:[[-a,0.125,0.0],[-0.125,-a,0.0],[0.0,0.0,-a]],
                dso:[[0.5,0.0,0.0],[0.0,0.75,0.0],[0.0,0.0,1.0]],
            };
            assert_eq!(result.total(),exact);
            assert_eq!(result.isotropic(),0.75);
            assert_eq!(result.antisymmetry(),0.25);
            assert_eq!(result.scale(),a.abs().max(1.0));
            worst=worst.max((result.anisotropy()-1.125).abs());
        }
    }
    assert!(worst < 2.0e-13);
    println!("FC–PSO cancellation: exact total, worst anisotropy difference {worst:.3e}");
}
