// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Anharmonic IR and Raman intensities (design §11d).
//!
//! The gates are IDENTITIES of the construction rather than comparisons with
//! reference data, because there is no reference implementation to compare
//! with inside this crate:
//!
//! 1. switching BOTH anharmonicities off must return the double-harmonic
//!    intensity times the frequency factor `ν_f/ω_i` — exactly, because the
//!    only surviving term is the linear one;
//! 2. with both off, overtones and combination bands must be EXACTLY zero —
//!    that is what "forbidden in the double-harmonic approximation" means,
//!    and a non-zero number there would mean a term leaked;
//! 3. the fundamentals' double-harmonic column must reproduce
//!    `vibrational_analysis`'s IR intensities, which checks the APT
//!    contraction, the mode patterns and the unit conversion against the
//!    production path;
//! 4. each anharmonicity ALONE must open the forbidden bands, and the two
//!    must not be the same number — otherwise the separation this module
//!    reports would be decorative;
//! 5. the third polarizability derivative refuses by stage.
//!
//! # Cost, recorded rather than discovered
//!
//! MEASURED: **3001 s** for the whole file in release on 16
//! threads, on a box carrying another session at load average 26–39. Three
//! of the four tests pay for a full ANALYTIC anharmonic force field each
//! (the `--anharm` cost), and the Raman one additionally pays six `2n+2`
//! quadruples for `∂²α/∂q∂q`. That is the price of the observable, not an
//! inefficiency of the test: the force field is the same object `--anharm`
//! reports. On an idle box the same file should land near a third of that.

use gxtb_rs::anharmonic::intensities::{
    AnharmonicIntensityOptions, TransitionKind, anharmonic_intensities,
};
use gxtb_rs::anharmonic::{AnharmonicOptions, AnharmonicRoute};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// Distorted water: three modes, no symmetry, so no band is zero by
/// accident.
fn distorted_water() -> Molecule {
    let atom = |z: u8, position: [f64; 3]| Atom {
        atomic_number: z,
        position,
    };
    Molecule::new(
        vec![
            atom(8, [0.03, 0.05, 0.10]),
            atom(1, [1.45, 1.10, -0.20]),
            atom(1, [-1.52, 1.04, 0.17]),
        ],
        0,
    )
    .expect("water")
}

/// Distorted HF: ONE mode. The cheapest molecule on which an overtone
/// exists, which is what the Raman gate needs (`∂²α/∂q²` costs six `2n+2`
/// quadruples per mode pair).
fn distorted_hydrogen_fluoride() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 9,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.75, 0.15, 0.05],
            },
        ],
        0,
    )
    .expect("HF")
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options.include_derivative_buffers = true;
    options
}

/// Gates 1, 2 and 3, on one run.
#[test]
fn the_double_harmonic_limit_is_the_harmonic_intensity_times_the_frequency_factor() {
    let calculator = calculator();
    let molecule = distorted_water();
    let scf = options();
    let report = anharmonic_intensities(
        &calculator,
        &molecule,
        &scf,
        &AnharmonicOptions::default(),
        &AnharmonicIntensityOptions {
            ir: true,
            raman: false,
            mechanical: false,
            electrical: false,
            ..AnharmonicIntensityOptions::default()
        },
    )
    .expect("double-harmonic limit");
    assert_eq!(report.route, AnharmonicRoute::Analytic);
    assert!(!report.bands.is_empty());

    let mut fundamentals = 0usize;
    let mut forbidden = 0usize;
    for band in &report.bands {
        let anharmonic = band.ir_km_mol.expect("IR requested");
        let harmonic = band
            .ir_double_harmonic_km_mol
            .expect("the double-harmonic column");
        match band.kind {
            TransitionKind::Fundamental(i) => {
                // GATE 1: the ONLY surviving difference is the frequency
                // factor of the Einstein prefactor.
                let factor = band.wavenumber_cm / band.harmonic_cm;
                let expected = harmonic * factor;
                eprintln!(
                    "fundamental {i}: nu {:.2} cm^-1 (omega {:.2}), A_anh {anharmonic:.6} \
                     km/mol, A_harm {harmonic:.6}, factor {factor:.6}",
                    band.wavenumber_cm, band.harmonic_cm
                );
                assert!(
                    (anharmonic - expected).abs() <= 1.0e-10 * expected.abs().max(1.0e-8),
                    "fundamental {i}: the double-harmonic limit gave {anharmonic:.12e} where \
                     the harmonic intensity times the frequency factor is {expected:.12e}"
                );
                assert!(
                    harmonic > 1.0e-4,
                    "vacuous fixture: A_harm = {harmonic:.3e}"
                );
                fundamentals += 1;
            }
            _ => {
                // GATE 2: forbidden means EXACTLY zero, not small.
                assert_eq!(
                    anharmonic,
                    0.0,
                    "{}: an overtone/combination is forbidden in the double-harmonic \
                     approximation and must be exactly zero, got {anharmonic:e}",
                    band.kind.label()
                );
                assert_eq!(harmonic, 0.0);
                forbidden += 1;
            }
        }
    }
    assert_eq!(fundamentals, 3, "distorted water has three vibrations");
    assert_eq!(forbidden, 3 + 3, "three overtones and three combinations");

    // GATE 3: the double-harmonic column IS the production harmonic IR.
    let mut vib_options = gxtb_rs::VibrationalOptions::default();
    vib_options.ir = true;
    let vib = gxtb_rs::vibrational_analysis(&calculator, &molecule, &scf, &vib_options)
        .expect("harmonic analysis");
    let mut production: Vec<(f64, f64)> = vib
        .modes
        .iter()
        .filter(|mode| !mode.rigid_body && mode.frequency_cm > 0.0)
        .filter_map(|mode| {
            mode.ir_intensity_km_mol
                .map(|value| (mode.frequency_cm, value))
        })
        .collect();
    production.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite"));
    let mut ours: Vec<(f64, f64)> = report
        .bands
        .iter()
        .filter_map(|band| match band.kind {
            TransitionKind::Fundamental(_) => Some((
                band.harmonic_cm,
                band.ir_double_harmonic_km_mol.expect("column"),
            )),
            _ => None,
        })
        .collect();
    ours.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite"));
    assert_eq!(production.len(), ours.len());
    for ((freq_p, value_p), (freq_o, value_o)) in production.iter().zip(&ours) {
        assert!(
            (freq_p - freq_o).abs() <= 1.0e-6 * freq_p.abs(),
            "the two harmonic references disagree: {freq_p} vs {freq_o} cm^-1"
        );
        assert!(
            (value_p - value_o).abs() <= 1.0e-8 * value_p.abs().max(1.0e-8),
            "the double-harmonic column {value_o:.12e} km/mol disagrees with \
             vibrational_analysis {value_p:.12e} km/mol at {freq_p:.1} cm^-1"
        );
    }
    eprintln!(
        "ANHARM-IR double-harmonic column matches vibrational_analysis on {} fundamentals",
        ours.len()
    );
}

/// Gate 4: each anharmonicity ALONE opens the forbidden bands, and the two
/// are different mechanisms.
#[test]
fn mechanical_and_electrical_anharmonicity_are_separable_and_both_open_the_forbidden_bands() {
    let calculator = calculator();
    let molecule = distorted_water();
    let scf = options();
    let run = |mechanical: bool, electrical: bool| {
        anharmonic_intensities(
            &calculator,
            &molecule,
            &scf,
            &AnharmonicOptions::default(),
            &AnharmonicIntensityOptions {
                ir: true,
                raman: false,
                mechanical,
                electrical,
                ..AnharmonicIntensityOptions::default()
            },
        )
        .expect("anharmonic intensities")
    };
    let mechanical_only = run(true, false);
    let electrical_only = run(false, true);
    let both = run(true, true);

    let forbidden_total = |report: &gxtb_rs::anharmonic::intensities::AnharmonicIntensityReport| {
        report
            .bands
            .iter()
            .filter(|band| !matches!(band.kind, TransitionKind::Fundamental(_)))
            .filter_map(|band| band.ir_km_mol)
            .sum::<f64>()
    };
    let (m, e, b) = (
        forbidden_total(&mechanical_only),
        forbidden_total(&electrical_only),
        forbidden_total(&both),
    );
    eprintln!(
        "ANHARM-IR forbidden-band total (km/mol): mechanical {m:.6e}, electrical {e:.6e}, \
         both {b:.6e}"
    );
    assert!(
        m > 0.0,
        "mechanical anharmonicity alone must open the overtones and combinations"
    );
    assert!(
        e > 0.0,
        "electrical anharmonicity alone must open the overtones and combinations"
    );
    assert!(
        (m - e).abs() > 1.0e-3 * m.max(e),
        "the two mechanisms gave the same total ({m:e} vs {e:e}); the separation this \
         module reports would then be decorative"
    );
    assert!(b > 0.0);

    // The CONTENT label is what actually entered, per run.
    for (report, expected) in [
        (&mechanical_only, "mechanical"),
        (&electrical_only, "electrical(2nd)"),
    ] {
        let content = report.bands[0].content;
        assert_eq!(content.label(), expected, "{:?}", content);
    }
    assert_eq!(
        both.bands[0].content.label(),
        "mechanical + electrical(2nd)"
    );
    // The route is stated on the report, so an intensity built on a
    // differenced force field cannot present itself as an analytic one.
    assert_eq!(both.route, AnharmonicRoute::Analytic);
    assert!(
        both.messages
            .iter()
            .any(|line| line.contains("force-field route")),
        "{:?}",
        both.messages
    );
}

/// Gate 5: the missing fifth-derivative surface refuses by stage instead of
/// dropping the term.
#[test]
fn the_third_polarizability_derivative_refuses_by_stage() {
    let calculator = calculator();
    let error = anharmonic_intensities(
        &calculator,
        &distorted_water(),
        &options(),
        &AnharmonicOptions::default(),
        &AnharmonicIntensityOptions {
            ir: false,
            raman: true,
            third_dipole_derivative: true,
            ..AnharmonicIntensityOptions::default()
        },
    )
    .expect_err("a third polarizability derivative does not exist");
    match &error {
        gxtb_rs::GxtbError::NotImplemented { stage, feature } => {
            assert!(
                stage.contains("fifth-order energy derivatives"),
                "the refusal must name its stage, got {stage:?}"
            );
            assert!(
                feature.contains("FIFTH"),
                "the refusal must name the missing surface, got {feature:?}"
            );
        }
        other => panic!("expected a typed NotImplemented, got {other:?}"),
    }

    let error = anharmonic_intensities(
        &calculator,
        &distorted_water(),
        &options(),
        &AnharmonicOptions::default(),
        &AnharmonicIntensityOptions {
            ir: false,
            raman: false,
            ..AnharmonicIntensityOptions::default()
        },
    )
    .expect_err("neither spectroscopy requested");
    assert!(
        matches!(error, gxtb_rs::GxtbError::InvalidInput(_)),
        "{error}"
    );
}

/// The RAMAN half, on the cheapest molecule that has an overtone.
///
/// `∂²α/∂q_i∂q_j` is six `2n+2` quadruples per unordered mode pair, so this
/// is the expensive gate of the file and lives on a diatomic.
#[test]
fn anharmonic_raman_opens_the_overtone_and_keeps_the_harmonic_fundamental() {
    let calculator = calculator();
    let molecule = distorted_hydrogen_fluoride();
    let scf = options();
    let report = anharmonic_intensities(
        &calculator,
        &molecule,
        &scf,
        &AnharmonicOptions::default(),
        &AnharmonicIntensityOptions {
            ir: true,
            raman: true,
            combinations: false,
            ..AnharmonicIntensityOptions::default()
        },
    )
    .expect("anharmonic Raman");
    assert!(report.converged, "{:?}", report.warnings);
    let mut saw_fundamental = false;
    let mut saw_overtone = false;
    for band in &report.bands {
        let raman = band.raman_a4_amu.expect("Raman requested");
        let harmonic = band.raman_double_harmonic_a4_amu.expect("column");
        eprintln!(
            "{}: nu {:.2} cm^-1, IR {:.6e} km/mol (harm {:.6e}), Raman {raman:.6e} A^4/amu \
             (harm {harmonic:.6e}), rho {:.4}, content [{}]",
            band.kind.label(),
            band.wavenumber_cm,
            band.ir_km_mol.expect("IR"),
            band.ir_double_harmonic_km_mol.expect("IR column"),
            band.raman_depolarization.expect("rho"),
            band.content.label()
        );
        match band.kind {
            TransitionKind::Fundamental(_) => {
                assert!(harmonic > 1.0e-6, "vacuous Raman fixture");
                assert!(raman > 0.0);
                saw_fundamental = true;
            }
            TransitionKind::Overtone(_) => {
                assert_eq!(harmonic, 0.0, "an overtone is double-harmonic forbidden");
                assert!(
                    raman > 0.0,
                    "the anharmonic Raman overtone must be open, got {raman:e}"
                );
                saw_overtone = true;
            }
            TransitionKind::Combination(_, _) => unreachable!("combinations were switched off"),
        }
        let rho = band.raman_depolarization.expect("rho");
        assert!(
            (0.0..=0.7500001).contains(&rho),
            "the depolarization ratio is out of range: {rho}"
        );
    }
    assert!(saw_fundamental && saw_overtone);
}
