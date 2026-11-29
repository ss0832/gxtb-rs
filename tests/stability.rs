// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §17 STAB — the wavefunction-stability gates.
//!
//! The falsifier is the pair of assertions that a genuinely unstable
//! reference is REPORTED unstable and a stable one stable, on the same code
//! path, with both signs RESOLVABLE (a gate that would pass on an
//! identically-zero spectrum is worthless). The energy-level falsifier — that
//! rotating along the eigenvector actually lowers the production energy — is
//! the in-crate `response::stability::tests::stability_matches_the_rotated_energy`,
//! which needs the `pub(crate)` energy assembly.

use gxtb_rs::response::{
    StabilityChannel, StabilityOptions, StabilityVerdict, stability, stability_channel,
    stability_from_state,
};
use gxtb_rs::{
    Atom, CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore,
};

/// `force_unrestricted` on a closed shell: containment, and a state that is
/// complete enough for its own consumers.
///
/// Two claims, and the second is the one that failed in the wave-81 matrix:
///
/// (a) CONTAINMENT (design §20.7 gate 1). Where the restricted solution is
///     stable, the UHF loop started from it stays on it, so the energy must
///     agree with the restricted reference. It is not asserted BIT-identical:
///     the two take different code paths (one Fock versus an alpha/beta pair
///     that are equal), so the comparison is to the SCF's own convergence
///     scale, and the measured difference is printed.
/// (b) The state carries the alpha/beta ELECTRON COUNTS. A forced singlet has
///     alpha/beta orbitals, and before this gate it had no counts to refill
///     them with, so every consumer that refills occupations — the orbital
///     report first — refused on a state the SCF itself had just produced.
#[test]
fn a_forced_unrestricted_singlet_reproduces_the_restricted_reference() {
    let calculator = calculator();
    let molecule = water();

    let restricted = calculator
        .calculate_with_generated_scf(&molecule, scf_options())
        .expect("restricted water");

    let mut forced = scf_options();
    forced.force_unrestricted = true;
    let state = calculator
        .generate_scf_state(&molecule, forced.clone())
        .expect("forced-unrestricted water");

    // (b) the state is complete.
    let alpha = state
        .electronic_state
        .alpha_electron_count
        .expect("a forced-unrestricted singlet must carry its alpha electron count");
    let beta = state
        .electronic_state
        .beta_electron_count
        .expect("a forced-unrestricted singlet must carry its beta electron count");
    // Derived, not restated: the model is VALENCE-only, so writing the number
    // here would be a second place to keep in sync with the basis. What the
    // forced route must satisfy is that the split is EVEN and adds up.
    let total = state
        .electronic_state
        .electron_count
        .expect("the state must carry its electron count");
    assert_eq!(
        (alpha, beta),
        (total / 2, total / 2),
        "the forced split of {total} electrons must be N/2, N/2"
    );
    assert_eq!(
        alpha + beta,
        total,
        "the split must account for every electron"
    );
    assert!(
        state.electronic_state.alpha_density.is_some()
            && state.electronic_state.beta_density.is_some(),
        "the forced route must actually run the unrestricted loop"
    );

    // (a) containment.
    let unrestricted = calculator
        .calculate_with_generated_scf(&molecule, forced)
        .expect("forced-unrestricted energy");
    let difference = (unrestricted.energy.total() - restricted.energy.total()).abs();
    eprintln!(
        "forced UHF singlet: E_restricted {:.12}, E_unrestricted {:.12}, difference {:.3e}",
        restricted.energy.total(),
        unrestricted.energy.total(),
        difference
    );
    assert!(
        difference <= 1.0e-9,
        "water RHF is stable, so the UHF loop started from it must stay on it; difference \
         {difference:.3e} Eh"
    );
}

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn scf_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options
}

fn options() -> StabilityOptions {
    StabilityOptions {
        n_roots: 3,
        tolerance: 1.0e-8,
        ..StabilityOptions::default()
    }
}

fn water() -> Molecule {
    Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water")
}

fn methane() -> Molecule {
    let d = 1.18;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 6,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [d, d, d],
            },
            Atom {
                atomic_number: 1,
                position: [-d, -d, d],
            },
            Atom {
                atomic_number: 1,
                position: [-d, d, -d],
            },
            Atom {
                atomic_number: 1,
                position: [d, -d, -d],
            },
        ],
        0,
    )
    .expect("methane")
}

fn ethylene() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 6,
                position: [0.0, 0.0, 1.2645],
            },
            Atom {
                atomic_number: 6,
                position: [0.0, 0.0, -1.2645],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.7554, 2.2790],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.7554, 2.2790],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.7554, -2.2790],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.7554, -2.2790],
            },
        ],
        0,
    )
    .expect("ethylene")
}

/// Benzene, `D6h`, `C-C = 1.397 A`, `C-H = 1.087 A` (bohr).
///
/// design §17.4 names it beside water and methane, and it is the one of the
/// three that exercises DEGENERATE frontier orbitals: the `e1g` HOMO and `e2u`
/// LUMO are each doubly degenerate, so the lowest stability root comes in a
/// degenerate cluster and the Davidson block has to resolve it rather than
/// picking one member and calling it converged.
fn benzene() -> Molecule {
    let carbon_radius = 1.397 * 1.889_726_124_626_1;
    let hydrogen_radius = carbon_radius + 1.087 * 1.889_726_124_626_1;
    let mut atoms = Vec::with_capacity(12);
    for index in 0..6 {
        let angle = std::f64::consts::PI * (index as f64) / 3.0;
        atoms.push(Atom {
            atomic_number: 6,
            position: [
                carbon_radius * angle.cos(),
                carbon_radius * angle.sin(),
                0.0,
            ],
        });
    }
    for index in 0..6 {
        let angle = std::f64::consts::PI * (index as f64) / 3.0;
        atoms.push(Atom {
            atomic_number: 1,
            position: [
                hydrogen_radius * angle.cos(),
                hydrogen_radius * angle.sin(),
                0.0,
            ],
        });
    }
    Molecule::new(atoms, 0).expect("benzene")
}

/// Closed-shell H₂ at bond length `r` (bohr).
fn hydrogen(r: f64) -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, r],
            },
        ],
        0,
    )
    .expect("H2")
}

/// THE FALSIFIER (design §17.4).
///
/// Stretched RHF H₂ is the textbook RHF → UHF instability: below the
/// Coulson–Fischer point the triplet channel's lowest eigenvalue is positive,
/// above it negative. The gate is the SIGN CHANGE, not a value — the crossing
/// point is a property of the model and is REPORTED. Both ends must be
/// resolvable: the eigenvalue at the long end is negative by orders of
/// magnitude more than the Davidson tolerance, and at the short end positive
/// by the same margin, so the gate cannot pass on noise.
#[test]
fn h2_triplet_instability_changes_sign_across_the_coulson_fischer_point() {
    let calculator = calculator();
    let scf = scf_options();
    let options = options();
    let lengths = [
        1.0_f64, 1.4, 1.8, 2.2, 2.6, 3.0, 3.4, 3.8, 4.2, 4.6, 5.0, 6.0,
    ];
    let mut triplet = Vec::new();
    let mut singlet = Vec::new();
    for &r in &lengths {
        let analysis = stability(&calculator, &hydrogen(r), &scf, &options).expect("stability");
        let spin = analysis
            .reports
            .iter()
            .find(|report| report.channel == StabilityChannel::ExternalSpin)
            .expect("spin channel");
        let real = analysis
            .reports
            .iter()
            .find(|report| report.channel == StabilityChannel::InternalReal)
            .expect("real channel");
        assert!(
            spin.converged && real.converged,
            "H2 r = {r}: Davidson unconverged ({:.3e} / {:.3e})",
            spin.max_residual,
            real.max_residual
        );
        eprintln!(
            "STAB H2 r = {r:.2} bohr: singlet λ_min = {:+.6e}, triplet λ_min = {:+.6e} Eh — {}",
            real.lowest,
            spin.lowest,
            spin.summary()
        );
        triplet.push(spin.lowest);
        singlet.push(real.lowest);
    }

    // Exactly one sign change in the triplet channel, and it is downward.
    let mut crossings = Vec::new();
    for index in 1..lengths.len() {
        if triplet[index - 1] > 0.0 && triplet[index] < 0.0 {
            crossings.push((lengths[index - 1], lengths[index]));
        }
        assert!(
            !(triplet[index - 1] < 0.0 && triplet[index] > 0.0),
            "the triplet eigenvalue went back UP through zero between r = {} and {} — the \
             instability is not monotone in the bond length, which contradicts the \
             Coulson–Fischer picture: {triplet:?}",
            lengths[index - 1],
            lengths[index]
        );
    }
    assert_eq!(
        crossings.len(),
        1,
        "expected exactly one Coulson–Fischer crossing over r ∈ [1.0, 6.0] bohr, found \
         {crossings:?}; triplet spectrum {triplet:?}"
    );
    eprintln!(
        "STAB FINDING: the g-xTB RHF H₂ Coulson–Fischer point is bracketed by r ∈ [{:.2}, {:.2}] \
         bohr (measured, not assumed)",
        crossings[0].0, crossings[0].1
    );

    // Non-vacuity: both ends resolvable, by orders of magnitude.
    let resolution = options.resolved_resolution();
    let short = *triplet.first().expect("short end");
    let long = *triplet.last().expect("long end");
    assert!(
        short > 1.0e4 * resolution,
        "the SHORT-bond triplet eigenvalue {short:.6e} Eh is not resolvably positive at the \
         resolution {resolution:.1e} — a stable verdict inside the solver's error bar is not a \
         measurement"
    );
    assert!(
        long < -1.0e4 * resolution,
        "the LONG-bond triplet eigenvalue {long:.6e} Eh is not resolvably negative at the \
         resolution {resolution:.1e} — the falsifier would pass on noise"
    );

    // The singlet channel does NOT go negative anywhere on this sweep: the
    // instability of stretched H₂ is a SPIN instability, and a report that
    // did not distinguish the channels would attribute it to the wrong one.
    for (index, &value) in singlet.iter().enumerate() {
        assert!(
            value > 1.0e4 * resolution,
            "H2 r = {}: the SINGLET channel came out {value:.6e} Eh. Stretched H₂ is a TRIPLET \
             instability; a negative singlet eigenvalue here means the channels are crossed",
            lengths[index]
        );
    }
}

/// A stable molecule must come out stable — every channel, strictly positive
/// and resolvably so (design §17.4).
#[test]
fn equilibrium_molecules_are_stable_in_every_channel() {
    let calculator = calculator();
    let scf = scf_options();
    let options = options();
    let resolution = options.resolved_resolution();
    for (label, molecule) in [
        ("water", water()),
        ("methane", methane()),
        ("ethylene", ethylene()),
        ("benzene", benzene()),
    ] {
        let started = std::time::Instant::now();
        let analysis = stability(&calculator, &molecule, &scf, &options).expect("stability");
        eprintln!(
            "STAB {label}: three channels in {:.1} s",
            started.elapsed().as_secs_f64()
        );
        assert!(analysis.converged, "{label}: a Davidson did not converge");
        for report in &analysis.reports {
            eprintln!("STAB {label} {}", report.summary());
            assert!(
                report.verdict.is_stable(),
                "{label}: {} came out {:?} (λ_min = {:.6e} Eh)",
                report.channel.label(),
                report.verdict,
                report.lowest
            );
            assert!(
                report.lowest > 1.0e3 * resolution,
                "{label}: {} has λ_min = {:.6e} Eh, which clears the resolution {resolution:.1e} \
                 by less than 1e3 — the 'stable' verdict is not resolvable",
                report.channel.label(),
                report.lowest
            );
            assert_eq!(
                report.eigenvalues.len(),
                options.n_roots.min(report.n_occupied * report.n_virtual),
                "{label}: {} returned {} eigenvalues",
                report.channel.label(),
                report.eigenvalues.len()
            );
            let mut previous = f64::NEG_INFINITY;
            for value in &report.eigenvalues {
                assert!(*value >= previous, "{label}: eigenvalues are not ascending");
                previous = *value;
            }
            let norm: f64 = report.eigenvector.iter().map(|x| x * x).sum();
            assert!(
                (norm - 1.0).abs() < 1.0e-9,
                "{label}: eigenvector norm {norm}"
            );
        }
        assert!(analysis.stable, "{label}: the analysis is not stable");
        assert!(
            analysis.warnings.is_empty(),
            "{label}: a stable, converged reference must emit no warnings, got {:?}",
            analysis.warnings
        );
    }
}

/// design §17.3: an RKS → UKS instability MUST
/// raise a warning, and the warning must say three things — that the
/// restricted solution is a saddle with respect to SPIN polarization, the
/// EIGENVALUE, and the ACTION (re-run unrestricted).
#[test]
fn an_rks_to_uks_instability_raises_the_three_part_warning() {
    let analysis =
        stability(&calculator(), &hydrogen(5.0), &scf_options(), &options()).expect("stability");
    assert!(!analysis.stable, "stretched H₂ came out stable");
    assert_eq!(
        analysis.unstable_channels(),
        vec![StabilityChannel::ExternalSpin],
        "the instability must be attributed to the SPIN channel alone"
    );
    let (channel, lowest) = analysis.lowest().expect("a lowest eigenvalue");
    assert_eq!(channel, StabilityChannel::ExternalSpin);
    assert!(lowest < 0.0);

    let warning = analysis
        .warnings
        .iter()
        .find(|line| line.starts_with("WARNING [stability]"))
        .unwrap_or_else(|| panic!("no `WARNING [stability]` line in {:?}", analysis.warnings));
    eprintln!("STAB warning: {warning}");
    let lowered = warning.to_ascii_lowercase();
    assert!(
        lowered.contains("saddle") && lowered.contains("spin polarization"),
        "the warning does not say the restricted solution is a saddle wrt spin polarization: \
         {warning}"
    );
    assert!(
        warning.contains(&format!("{lowest:.6e}")),
        "the warning does not carry the eigenvalue {lowest:.6e}: {warning}"
    );
    assert!(
        lowered.contains("unrestricted"),
        "the warning does not name the action (re-run unrestricted): {warning}"
    );
    // And the eigenvector names the excitation that has to be followed.
    let report = analysis
        .reports
        .iter()
        .find(|report| report.channel == StabilityChannel::ExternalSpin)
        .expect("spin report");
    assert!(
        !report.dominant.is_empty(),
        "the report must name the dominant excitation of the eigenvector, not a bare boolean"
    );
    assert_eq!(
        report.dominant[0].from,
        report.n_occupied - 1,
        "the H₂ triplet instability must be the HOMO → LUMO rotation"
    );
    assert_eq!(report.dominant[0].to, report.n_occupied);
}

/// Two routes onto one operator (design §17.4): the Rayleigh quotient of the
/// Davidson eigenvector, measured with the SOLVER's own signed-occupation
/// metric and the SOLVER's own `operator_apply`, must reproduce the Davidson
/// eigenvalue. This is the check that the metric factor `f_max` cancels — the
/// CG measures curvature in `⟨,⟩_g`, the Davidson diagonalizes in the plain
/// inner product, and if those two disagreed the refusal and the verdict would
/// be statements about different operators.
#[test]
fn the_solver_metric_reproduces_the_davidson_eigenvalue() {
    let calculator = calculator();
    let scf = scf_options();
    let mut options = options();
    options.channels = vec![StabilityChannel::InternalReal];
    for (label, molecule) in [("water", water()), ("H2 (stretched)", hydrogen(5.0))] {
        let mut generated = calculator
            .generate_scf_state(&molecule, scf.clone())
            .expect("SCF");
        let report = stability_channel(
            &mut generated,
            &scf,
            StabilityChannel::InternalReal,
            &options,
        )
        .expect("stability");
        let quotient = gxtb_rs::response::stability::solver_rayleigh_quotient(
            &mut generated,
            &scf,
            &report.eigenvector,
        )
        .expect("rayleigh quotient");
        assert!(
            (quotient - report.lowest).abs() < 1.0e-9 * report.lowest.abs().max(1.0),
            "{label}: ⟨x, Ax⟩_g/⟨x, x⟩_g = {quotient:.12e} but the Davidson eigenvalue is \
             {:.12e}",
            report.lowest
        );
        eprintln!(
            "STAB {label}: solver-metric Rayleigh quotient {quotient:+.9e} vs Davidson \
             {:+.9e} Eh",
            report.lowest
        );
    }
}

/// The UHF → GHF channel is a TYPED refusal naming its stage, never a silent
/// "stable" (design §17.2).
#[test]
fn the_generalized_channel_is_a_typed_deferral() {
    let calculator = calculator();
    let scf = scf_options();
    let mut generated = calculator
        .generate_scf_state(&water(), scf.clone())
        .expect("SCF");
    let error = stability_channel(
        &mut generated,
        &scf,
        StabilityChannel::ExternalGeneralized,
        &options(),
    )
    .expect_err("the GHF channel must refuse");
    match error {
        gxtb_rs::GxtbError::NotImplemented { feature, stage } => {
            assert!(
                stage.contains("noncollinear g-xTB"),
                "stage is not a the design notes code: {stage}"
            );
            assert!(stage.contains("9.3"), "stage does not name §9.3: {stage}");
            assert!(
                feature.contains("spin-flip") || feature.contains("spin flip"),
                "the refusal does not say what is missing: {feature}"
            );
        }
        other => panic!("expected NotImplemented, got {other}"),
    }
}

/// Asking a restricted state for the open-shell channel (or the reverse) is a
/// statement about the INPUT with a working alternative, so it is
/// `InvalidInput`, not a deferral (design §15(h2)).
#[test]
fn a_channel_that_does_not_fit_the_reference_is_invalid_input() {
    let calculator = calculator();
    let scf = scf_options();
    let mut generated = calculator
        .generate_scf_state(&water(), scf.clone())
        .expect("SCF");
    let error = stability_channel(
        &mut generated,
        &scf,
        StabilityChannel::UnrestrictedInternal,
        &options(),
    )
    .expect_err("the open-shell channel must refuse on a closed-shell state");
    match error {
        gxtb_rs::GxtbError::InvalidInput(message) => {
            assert!(
                message.contains("UNRESTRICTED") && message.contains("closed shell"),
                "unhelpful refusal: {message}"
            );
        }
        other => panic!("expected InvalidInput, got {other}"),
    }
}

/// design §2.2 convergence contract: a Davidson that did not converge says so —
/// `converged = false`, a `WARNING [stability]` line, and
/// `Provenance::Unconverged`. `converged = false` with `Provenance::Analytic`
/// is unrepresentable because the provenance is derived.
#[test]
fn an_unconverged_davidson_reports_itself() {
    let calculator = calculator();
    let scf = scf_options();
    let mut generated = calculator
        .generate_scf_state(&water(), scf.clone())
        .expect("SCF");
    let mut options = options();
    options.max_iterations = 1;
    options.tolerance = 1.0e-14;
    options.resolution = Some(1.0e-6);
    let report = stability_channel(
        &mut generated,
        &scf,
        StabilityChannel::InternalReal,
        &options,
    )
    .expect("an unconverged Davidson returns its numbers rather than erroring");
    assert!(!report.converged, "the Davidson should not have converged");
    assert!(
        report
            .warnings
            .iter()
            .any(|line| line.starts_with("WARNING [stability]") && line.contains("did NOT")),
        "no unconverged warning in {:?}",
        report.warnings
    );
    match report.provenance() {
        gxtb_rs::response::perturbation::Provenance::Unconverged {
            residual,
            iterations,
        } => {
            assert_eq!(residual, report.max_residual);
            assert_eq!(iterations, report.iterations);
        }
        other => panic!("an unconverged report must not claim {other:?}"),
    }
    let analysis = {
        let mut all = options.clone();
        all.channels = vec![StabilityChannel::InternalReal];
        stability_from_state(&mut generated, &scf, &all).expect("analysis")
    };
    assert!(!analysis.converged);
    assert!(!analysis.warnings.is_empty());
}

/// The verdict has THREE states, and `Indefinite` is not a pass: taking the
/// verdict at a resolution far above the eigenvalue must report the sign as
/// unresolvable rather than silently choosing one.
#[test]
fn an_unresolvable_sign_is_reported_as_indefinite() {
    let calculator = calculator();
    let scf = scf_options();
    let mut generated = calculator
        .generate_scf_state(&water(), scf.clone())
        .expect("SCF");
    let mut options = options();
    options.resolution = Some(1.0e3);
    let report = stability_channel(
        &mut generated,
        &scf,
        StabilityChannel::InternalReal,
        &options,
    )
    .expect("stability");
    assert!(
        matches!(report.verdict, StabilityVerdict::Indefinite { .. }),
        "expected Indefinite at a 1e3 Eh resolution, got {:?}",
        report.verdict
    );
    assert!(!report.verdict.is_stable() && !report.verdict.is_unstable());
    assert!(
        report
            .warnings
            .iter()
            .any(|line| line.contains("not resolvable")),
        "an unresolvable verdict must warn: {:?}",
        report.warnings
    );
}

/// A resolution BELOW the Davidson tolerance is a verdict taken inside the
/// solver's own error bar, and is refused rather than reported.
#[test]
fn a_resolution_inside_the_solver_error_bar_is_refused() {
    let calculator = calculator();
    let scf = scf_options();
    let mut generated = calculator
        .generate_scf_state(&water(), scf.clone())
        .expect("SCF");
    let mut options = options();
    options.tolerance = 1.0e-6;
    options.resolution = Some(1.0e-9);
    let error = stability_from_state(&mut generated, &scf, &options)
        .expect_err("a resolution below the tolerance must refuse");
    match error {
        gxtb_rs::GxtbError::InvalidInput(message) => assert!(
            message.contains("error bar"),
            "unhelpful refusal: {message}"
        ),
        other => panic!("expected InvalidInput, got {other}"),
    }
}

/// The reported lowest eigenvalue must NOT depend on how many roots were
/// requested — a Davidson Ritz value is only an upper bound, and converging
/// ONE root is exactly how the minimum gets skipped. This gate was written
/// because it FAILED: before the random-augmented guess, the tracked-root
/// floor and the Rayleigh-quotient descent of
/// `response::stability::descend_rayleigh_quotient`, `n_roots = 1` reported
/// the water triplet channel at `+6.487e-1 Eh` while the true lowest is
/// `+6.417e-1 Eh` — a 7e-3 Eh error in the direction that turns "unstable"
/// into "stable".
#[test]
fn the_lowest_eigenvalue_does_not_depend_on_the_requested_root_count() {
    let calculator = calculator();
    let scf = scf_options();
    for (label, molecule) in [
        ("water", water()),
        ("methane", methane()),
        ("ethylene", ethylene()),
        ("H2 (stretched)", hydrogen(5.0)),
    ] {
        let mut reference: Option<Vec<f64>> = None;
        for n_roots in [1usize, 2, 5] {
            let options = StabilityOptions {
                n_roots,
                tolerance: 1.0e-8,
                ..StabilityOptions::default()
            };
            let analysis = stability(&calculator, &molecule, &scf, &options).expect("stability");
            let lowest: Vec<f64> = analysis.reports.iter().map(|r| r.lowest).collect();
            match &reference {
                None => {
                    eprintln!("STAB {label}: lowest per channel {lowest:?}");
                    reference = Some(lowest);
                }
                Some(first) => {
                    for (index, (a, b)) in first.iter().zip(lowest.iter()).enumerate() {
                        assert!(
                            (a - b).abs() < 1.0e-8 * a.abs().max(1.0),
                            "{label}: channel {} reports {b:.9e} at n_roots = {n_roots} but \
                             {a:.9e} at n_roots = 1 — the Davidson is missing a root, which is \
                             how an unstable reference comes out 'stable'",
                            analysis.reports[index].channel.label()
                        );
                    }
                }
            }
        }
    }
}

/// The verification descent is an INDEPENDENT eigensolver, so it must
/// reproduce the Davidson on a fixture where the Davidson is right: the
/// Rayleigh quotient it reaches from a deterministic random start agrees with
/// the reported lowest, and it never sits BELOW it (a Rayleigh quotient is an
/// upper bound on `λ_min`, so a lower value would mean the reported number is
/// not the minimum).
#[test]
fn the_verification_descent_agrees_with_the_davidson() {
    let calculator = calculator();
    let scf = scf_options();
    let mut options = options();
    options.channels = vec![StabilityChannel::InternalReal];
    options.verify_lowest = false;
    for (label, molecule) in [("water", water()), ("H2 (stretched)", hydrogen(5.0))] {
        let mut generated = calculator
            .generate_scf_state(&molecule, scf.clone())
            .expect("SCF");
        let bare = stability_channel(
            &mut generated,
            &scf,
            StabilityChannel::InternalReal,
            &options,
        )
        .expect("stability without verification");
        let mut verified_options = options.clone();
        verified_options.verify_lowest = true;
        let verified = stability_channel(
            &mut generated,
            &scf,
            StabilityChannel::InternalReal,
            &verified_options,
        )
        .expect("stability with verification");
        assert!(
            (bare.lowest - verified.lowest).abs() < 1.0e-8 * bare.lowest.abs().max(1.0),
            "{label}: the descent moved the lowest from {:.9e} to {:.9e}",
            bare.lowest,
            verified.lowest
        );
        assert!(
            verified.matvec_count > bare.matvec_count,
            "{label}: the verification cost nothing, so it did not run"
        );
        eprintln!(
            "STAB {label}: Davidson {:.9e} Eh in {} matvecs, +{} matvecs of independent descent \
             confirm it",
            bare.lowest,
            bare.matvec_count,
            verified.matvec_count - bare.matvec_count
        );
    }
}

// ---------------------------------------------------------------------------
// The regression that motivated §17, and the agreement with the solver's own
// refusal (design §17.4, §17.5)
// ---------------------------------------------------------------------------

mod phonon_suite;

/// The fixture that motivated design §17. Cubic SrTiO₃ on a `[1,1,1]` BvK torus
/// refused the response solve with a negative curvature `⟨p, Ap⟩_g = −1.93e-2`
/// at CG iteration 4, and the finding had to be diagnosed BY HAND as "the
/// closed-shell reference is a saddle, so no Hessian, `Z*` or `ε∞` exists
/// there to gate". This asserts the two statements are ONE statement:
///
/// 1. the INTERNAL REAL channel reports `Unstable` with a resolvably negative
///    eigenvalue;
/// 2. a real CPHF solve on the same reference refuses with the
///    negative-curvature message — and the curvature it measures is an UPPER
///    BOUND on the eigenvalue, `λ_min ≤ ⟨p, Ap⟩_g/⟨p, p⟩_g < 0`, which is the
///    only relation the two routes are allowed to have.
///
/// Two routes onto one fact. If they ever disagree that is a finding worth
/// more than the feature.
#[test]
#[ignore = "runtime: 116 s measured (18 s SCF + 65 s stability Davidson over 121 \
            matvecs + 33 s CPHF refusal probe) on one [1,1,1] SrTiO3 periodic Γ cell — versus \
            the 2877 s the same finding cost when it had to be diagnosed by hand"]
fn perovskite_srtio3_is_unstable_and_the_solver_refusal_agrees() {
    use phonon_suite::fixtures;

    let calculator = calculator();
    let scf = scf_options();
    let molecule = fixtures::perovskite_srtio3();
    let started = std::time::Instant::now();

    let mut generated = calculator
        .generate_scf_state(&molecule, scf.clone())
        .expect("SrTiO3 [1,1,1] SCF");
    eprintln!(
        "STAB SrTiO3 [1,1,1]: SCF in {:.1} s",
        started.elapsed().as_secs_f64()
    );

    let mut options = options();
    options.n_roots = 2;
    options.tolerance = 1.0e-7;
    options.verify_steps = 12;
    let report = stability_channel(
        &mut generated,
        &scf,
        StabilityChannel::InternalReal,
        &options,
    )
    .expect("stability");
    eprintln!(
        "STAB SrTiO3 [1,1,1] after {:.1} s: {} ({} matvecs, converged {}, residual {:.2e})",
        started.elapsed().as_secs_f64(),
        report.summary(),
        report.matvec_count,
        report.converged,
        report.max_residual
    );
    for warning in &report.warnings {
        eprintln!("STAB SrTiO3 {warning}");
    }
    assert!(
        report.verdict.is_unstable(),
        "SrTiO3 [1,1,1] came out {:?} with λ_min = {:.6e} Eh. The CG measured a NEGATIVE \
         curvature on this very operator, so a non-negative lowest eigenvalue is a \
         contradiction between the two routes — report it rather than relaxing this gate",
        report.verdict,
        report.lowest
    );
    assert!(
        report.lowest < -1.0e3 * options.resolved_resolution(),
        "SrTiO3 [1,1,1]: λ_min = {:.6e} Eh is not resolvably negative",
        report.lowest
    );

    // The CPHF on the same reference must refuse, and the curvature in its
    // message must be an upper bound on the eigenvalue.
    let error = gxtb_rs::response::static_polarizability(&calculator, &molecule, &scf)
        .expect_err("a CPHF solve on an unstable reference must refuse");
    let message = format!("{error}");
    eprintln!("STAB SrTiO3 CPHF refusal: {message}");
    assert!(
        message.contains("curvature") && message.contains("negative"),
        "the CPHF did not refuse for negative curvature: {message}"
    );
    assert!(
        message.contains("stability"),
        "the refusal does not point at the stability analysis (design §17.5): {message}"
    );
    // THE agreement assertion. The refusing direction's Rayleigh quotient is a
    // variational UPPER bound on the lowest eigenvalue, so the only relation
    // the two routes may have is `λ_min ≤ quotient < 0`. A violation means the
    // CG and the Davidson are applying different operators.
    let marker = "⟨p, Ap⟩_g/⟨p, p⟩_g = ";
    let start = message
        .find(marker)
        .expect("the refusal quotes the quotient")
        + marker.len();
    let tail = &message[start..];
    let end = tail.find(" Eh").expect("the quotient carries its unit");
    let quotient: f64 = tail[..end].parse().expect("the quotient is a number");
    assert!(
        quotient < 0.0,
        "the refusing direction's Rayleigh quotient {quotient:.6e} is not negative"
    );
    assert!(
        report.lowest <= quotient + 1.0e-9,
        "λ_min = {:.6e} Eh but the CG measured a direction with Rayleigh quotient \
         {quotient:.6e} Eh. A Rayleigh quotient is an UPPER bound on the lowest eigenvalue, so \
         this is a contradiction between the two routes onto the SAME operator — do not relax \
         this, report it",
        report.lowest
    );
    eprintln!(
        "STAB SrTiO3 agreement: λ_min = {:.6e} Eh ≤ CG Rayleigh quotient {quotient:.6e} Eh < 0 \
         (the hand diagnosis measured the raw curvature −1.93e-2 at CG iteration 4)",
        report.lowest
    );
    eprintln!(
        "STAB SrTiO3 total {:.1} s — the opaque refusal now carries λ_min = {:.6e} Eh in the \
         {} channel",
        started.elapsed().as_secs_f64(),
        report.lowest,
        report.channel.label()
    );
}

// ---------------------------------------------------------------------------
// The open-shell channel (design §17.2, "UHF → UHF internal")
// ---------------------------------------------------------------------------

/// The open-shell channel, on two doublets that answer different questions.
///
/// **H₂O⁺ (bent, `²B₁`, no spatial degeneracy)** — the UHF solution must be a
/// MINIMUM in its own per-spin rotation space, resolvably.
///
/// **OH (linear, `²Π`)** — the singly occupied `π` is one of a DEGENERATE
/// pair, so the `β` rotation that swaps `π_x` and `π_y` costs exactly nothing:
/// the electronic Hessian has an exact ZERO mode, and it is a symmetry mode,
/// not an instability. This is the case design §17.3 has in mind when it asks
/// for the lowest FEW eigenvalues and for a verdict that can say "near zero" —
/// a two-state stable/unstable verdict would have to call this one of them,
/// and both answers would be wrong.
#[test]
fn an_open_shell_reference_is_analysed_in_its_own_channel() {
    let calculator = calculator();
    let scf = scf_options();
    let options = options();
    let resolution = options.resolved_resolution();

    let cation = Molecule::with_charge_and_multiplicity(water().atoms().to_vec(), 1, 2)
        .expect("H2O+ doublet");
    let analysis = stability(&calculator, &cation, &scf, &options).expect("stability");
    assert!(
        analysis.unrestricted,
        "the reference is not marked open shell"
    );
    assert_eq!(analysis.reports.len(), 1);
    let report = &analysis.reports[0];
    assert_eq!(report.channel, StabilityChannel::UnrestrictedInternal);
    eprintln!("STAB H2O+ (UHF doublet) {}", report.summary());
    assert!(report.converged, "the Davidson did not converge");
    assert!(
        report.verdict.is_stable(),
        "the H2O+ doublet came out {:?} with λ_min = {:.6e} Eh",
        report.verdict,
        report.lowest
    );
    assert!(
        report.lowest > 1.0e3 * resolution,
        "λ_min = {:.6e} Eh is not resolvably positive",
        report.lowest
    );
    // The dominant component names WHICH spin channel it lives in — a report
    // that could not distinguish α from β would be the same class of error as
    // a singlet eigenvalue shipped under a triplet label.
    assert!(!report.dominant.is_empty());
    assert!(matches!(
        report.dominant[0].channel,
        gxtb_rs::response::SpinChannel::Alpha | gxtb_rs::response::SpinChannel::Beta
    ));

    // The degenerate-π zero mode of linear OH.
    let hydroxyl = Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 1.83],
            },
        ],
        0,
        2,
    )
    .expect("hydroxyl doublet");
    let analysis = stability(&calculator, &hydroxyl, &scf, &options).expect("stability");
    let report = &analysis.reports[0];
    eprintln!("STAB OH (linear ²Π, UHF doublet) {}", report.summary());
    assert!(
        matches!(report.verdict, StabilityVerdict::Indefinite { .. }),
        "linear OH has an exactly degenerate singly-occupied π pair, so the β π_x ↔ π_y rotation \
         is a symmetry mode with λ = 0. The verdict must be Indefinite, not {:?} (λ_min = \
         {:.6e} Eh) — calling a symmetry zero mode an instability, or calling it stable, are \
         both wrong",
        report.verdict,
        report.lowest
    );
    assert!(
        report.lowest.abs() < resolution,
        "OH: λ_min = {:.6e} Eh is not the expected zero mode",
        report.lowest
    );
    assert!(
        !analysis.stable,
        "an unresolvable channel is not a `stable` analysis"
    );
    eprintln!(
        "STAB FINDING: linear OH (²Π) carries an EXACT zero mode in the open-shell internal \
         channel, λ_min = {:.3e} Eh on the β {} → {} rotation — the spatial degeneracy of the \
         singly occupied π, recognized rather than reported as an instability",
        report.lowest, report.dominant[0].from, report.dominant[0].to
    );

    let mut generated = calculator
        .generate_scf_state(&hydroxyl, scf.clone())
        .expect("SCF");
    let error = stability_channel(
        &mut generated,
        &scf,
        StabilityChannel::ExternalSpin,
        &options,
    )
    .expect_err("a restricted channel must refuse on an unrestricted reference");
    match error {
        gxtb_rs::GxtbError::InvalidInput(message) => assert!(
            message.contains("RESTRICTED") && message.contains("unrestricted"),
            "unhelpful refusal: {message}"
        ),
        other => panic!("expected InvalidInput, got {other}"),
    }
}
