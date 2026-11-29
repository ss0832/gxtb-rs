// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates of the crystal lattice IR route (`phonon::crystal_ir`, design §18.2
//! Crystal lattice IR). Every one of them is CLOSED-FORM and none needs an SCF: the
//! module is algebra on a `(Z*, ε∞, Γ spectrum)` triple, so a constructed
//! diatomic with a known answer is a stronger test than any crystal.
//!
//! 1. **`ε(ω)` reduces EXACTLY to `ε(0)`.** At `ω = 0` the damping term is
//!    `γ·0`, so the frequency-dependent expression must return the static
//!    tensor bit for bit, for ANY `γ`. That is the one place the two routes
//!    can be compared without a tolerance.
//! 2. **The reststrahlen band is real physics, not a clamp.** Between `ω_TO`
//!    and `ω_LO` the real part of `ε` is NEGATIVE and the reflectivity
//!    approaches 1; `Im ε > 0` everywhere above zero (absorption) and peaks
//!    at the mode; `R ∈ [0, 1]` throughout.
//! 3. **The reflectivity is the textbook formula**, checked against hand
//!    arithmetic on a transparent medium.
//! 4. **The LO frequency from the Ewald-split dipole-dipole kernel equals the
//!    closed form** `ω_LO² = ω_TO² + 4πZ*²/(V μ ε∞)` for a cubic diatomic.
//!    This is the independent side of the LST gate, and it is what the
//!    `dielectric` module's own header says was missing.
//! 5. **The refusals**: an LO-split declaration, a non-positive damping, a
//!    negative frequency.

use gxtb_rs::error::GxtbError;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon::crystal_ir::{
    CrystalIrOptions, SpectrumDeclaration, crystal_ir_spectrum, epsilon_at,
    longitudinal_gamma_frequencies, reflectivity,
};
use gxtb_rs::phonon::dielectric::{StaticDielectric, static_dielectric_tensor};

const HARTREE_TO_CM: f64 = 219_474.631_363_2;
const AMU_TO_ELECTRON_MASS: f64 = 1_822.888_486_209;

/// A cubic diatomic whose Γ spectrum is written by hand: three acoustic
/// branches at exactly zero and three degenerate optical ones at `omega_to`.
///
/// The mass-weighted eigenvectors of a diatomic are exact:
/// acoustic `∝ (√m₁, √m₂)`, optical `∝ (√m₂, −√m₁)`, both normalized.
struct Diatomic {
    molecule: Molecule,
    masses: [f64; 2],
    born: Vec<[[f64; 3]; 3]>,
    charge: f64,
    volume: f64,
    omega_to_cm: f64,
    frequencies_cm: Vec<f64>,
    eigenvectors: Vec<Vec<[f64; 2]>>,
}

fn diatomic(omega_to_cm: f64, charge: f64) -> Diatomic {
    // A simple cubic cell with the two atoms on the body diagonal.
    let a = 8.0_f64;
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [a / 2.0, a / 2.0, a / 2.0],
            },
        ],
        0,
    )
    .expect("cell")
    .with_cell(Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cubic"));
    let masses = [
        gxtb_rs::hessian::atomic_mass(11).expect("Na"),
        gxtb_rs::hessian::atomic_mass(17).expect("Cl"),
    ];
    let mut born = vec![[[0.0f64; 3]; 3]; 2];
    for axis in 0..3 {
        born[0][axis][axis] = charge;
        born[1][axis][axis] = -charge;
    }
    let root = [masses[0].sqrt(), masses[1].sqrt()];
    let norm = (masses[0] + masses[1]).sqrt();
    let mut frequencies_cm = vec![0.0f64; 6];
    let mut eigenvectors: Vec<Vec<[f64; 2]>> = Vec::with_capacity(6);
    // Acoustic: axes 0, 1, 2.
    for axis in 0..3 {
        let mut vector = vec![[0.0f64; 2]; 6];
        vector[axis] = [root[0] / norm, 0.0];
        vector[3 + axis] = [root[1] / norm, 0.0];
        eigenvectors.push(vector);
    }
    // Optical: axes 0, 1, 2, all at omega_to.
    for axis in 0..3 {
        let mut vector = vec![[0.0f64; 2]; 6];
        vector[axis] = [root[1] / norm, 0.0];
        vector[3 + axis] = [-root[0] / norm, 0.0];
        eigenvectors.push(vector);
        frequencies_cm[3 + axis] = omega_to_cm;
    }
    Diatomic {
        molecule,
        masses,
        born,
        charge,
        volume: a * a * a,
        omega_to_cm,
        frequencies_cm,
        eigenvectors,
    }
}

fn statics_of(system: &Diatomic, epsilon_infinity: f64) -> StaticDielectric {
    let mut epsilon = [[0.0f64; 3]; 3];
    for axis in 0..3 {
        epsilon[axis][axis] = epsilon_infinity;
    }
    static_dielectric_tensor(
        &system.frequencies_cm,
        &system.eigenvectors,
        &system.masses,
        &system.born,
        epsilon,
        system.volume,
    )
    .expect("static dielectric")
}

/// Gate 1: `ε(ω = 0)` IS `ε(0)`, bit for bit, for any damping.
#[test]
fn the_frequency_dependent_tensor_reduces_exactly_to_the_static_one() {
    let system = diatomic(200.0, 1.1);
    let statics = statics_of(&system, 2.5);
    for damping in [0.1, 4.0, 50.0] {
        let (real, imaginary, _) = epsilon_at(&statics, 0.0, damping).expect("epsilon(0)");
        for alpha in 0..3 {
            for beta in 0..3 {
                assert_eq!(
                    real[alpha][beta], statics.epsilon_static[alpha][beta],
                    "gamma = {damping}: Re eps(0)[{alpha}][{beta}] must BE the static tensor"
                );
                assert_eq!(
                    imaginary[alpha][beta], 0.0,
                    "gamma = {damping}: Im eps(0) must be exactly zero"
                );
            }
        }
    }
    // Non-vacuity: the ionic part has to be resolvable, or this compares two
    // copies of eps_infinity.
    let ionic = statics.epsilon_static[0][0] - statics.epsilon_infinity[0][0];
    assert!(
        ionic > 1.0,
        "vacuous gate: the ionic contribution is only {ionic:.3e}"
    );
    eprintln!(
        "crystal-ir static limit: eps(0)_xx = {:.6}, eps_inf = {:.6}, ionic = {ionic:.6}",
        statics.epsilon_static[0][0], statics.epsilon_infinity[0][0]
    );
}

/// Gate 2: the reststrahlen band, and the bounds every optical constant obeys.
#[test]
fn the_reststrahlen_band_is_negative_and_reflective() {
    let system = diatomic(200.0, 1.1);
    let epsilon_infinity = 2.5;
    let statics = statics_of(&system, epsilon_infinity);
    let damping = 2.0;
    // The closed-form LO frequency of a cubic diatomic.
    let mu = system.masses[0] * system.masses[1] / (system.masses[0] + system.masses[1])
        * AMU_TO_ELECTRON_MASS;
    let omega_to = system.omega_to_cm / HARTREE_TO_CM;
    let omega_lo = (omega_to * omega_to
        + 4.0 * std::f64::consts::PI * system.charge * system.charge
            / (system.volume * mu * epsilon_infinity))
        .sqrt();
    let omega_lo_cm = omega_lo * HARTREE_TO_CM;
    assert!(
        omega_lo_cm > 1.05 * system.omega_to_cm,
        "vacuous gate: the LO-TO splitting is {:.3} vs {:.3} cm^-1",
        omega_lo_cm,
        system.omega_to_cm
    );

    let spectrum =
        crystal_ir_spectrum(&statics, 2.0 * omega_lo_cm, 2000, damping).expect("spectrum");
    let mut negative_points = 0usize;
    let mut worst_reflectivity = 0.0f64;
    let mut peak_absorption = (0.0f64, 0.0f64);
    for (point, frequency) in spectrum.frequencies_cm.iter().enumerate() {
        let real = spectrum.epsilon_real[0][point];
        let imaginary = spectrum.epsilon_imaginary[0][point];
        let r = spectrum.reflectivity[0][point];
        assert!(
            (0.0..=1.0).contains(&r),
            "reflectivity {r} outside [0, 1] at {frequency} cm^-1"
        );
        if *frequency > 0.0 {
            assert!(
                imaginary > 0.0,
                "Im eps must be positive (absorption) at {frequency} cm^-1, got {imaginary:.3e}"
            );
        }
        if imaginary > peak_absorption.1 {
            peak_absorption = (*frequency, imaginary);
        }
        // Strictly inside the band, away from the damped edges.
        if *frequency > 1.02 * system.omega_to_cm && *frequency < 0.98 * omega_lo_cm {
            assert!(
                real < 0.0,
                "Re eps must be NEGATIVE inside the reststrahlen band, got {real:.6} at \
                 {frequency} cm^-1 (TO {:.3}, LO {omega_lo_cm:.3})",
                system.omega_to_cm
            );
            negative_points += 1;
            worst_reflectivity = worst_reflectivity.max(r);
        }
    }
    assert!(
        negative_points > 50,
        "vacuous gate: only {negative_points} points inside the band"
    );
    assert!(
        worst_reflectivity > 0.9,
        "the reststrahlen band must be highly reflective, peak R = {worst_reflectivity:.4}"
    );
    // The absorption peak sits at the TO mode, which is what makes it the TO
    // mode; a mislabelled denominator moves it.
    assert!(
        (peak_absorption.0 - system.omega_to_cm).abs() < 0.02 * system.omega_to_cm,
        "Im eps peaks at {:.3} cm^-1, not at the TO mode {:.3}",
        peak_absorption.0,
        system.omega_to_cm
    );
    eprintln!(
        "crystal-ir reststrahlen: TO {:.3}, LO(closed form) {omega_lo_cm:.3} cm^-1; \
         {negative_points} points with Re eps < 0, peak R = {worst_reflectivity:.4}, Im eps \
         peaks at {:.3} cm^-1; worst cancellation {:.4}",
        system.omega_to_cm, peak_absorption.0, spectrum.worst_cancellation
    );
}

/// Gate 3: the reflectivity is the textbook normal-incidence formula.
#[test]
fn the_reflectivity_is_the_textbook_formula() {
    // A transparent medium: eps = n^2 real, so R = ((n-1)/(n+1))^2.
    for n in [1.5_f64, 2.0, 3.7] {
        let r = reflectivity(n * n, 0.0);
        let expected = ((n - 1.0) / (n + 1.0)).powi(2);
        assert!(
            (r - expected).abs() <= 1.0e-14,
            "R({n}^2) = {r:.15} vs {expected:.15}"
        );
    }
    // Vacuum reflects nothing.
    assert!(reflectivity(1.0, 0.0).abs() <= 1.0e-15);
    // A strongly negative eps (inside a reststrahlen band) is a mirror.
    assert!(
        reflectivity(-40.0, 0.01) > 0.95,
        "a metal-like eps must reflect: {}",
        reflectivity(-40.0, 0.01)
    );
}

/// Gate 4: the LO frequency the Ewald-split dipole-dipole kernel produces IS
/// the closed form for a cubic diatomic.
///
/// This is the independent side of the LST identity, and it is the check the
/// `dielectric` module's own header records as missing: the right-hand side
/// here comes from `dd_split`'s reciprocal-space kernel with its Gonze–Lee
/// on-site correction, not from the same mode sum rearranged.
#[test]
fn the_nonanalytic_lo_frequency_matches_the_closed_form() {
    let epsilon_infinity = 2.5;
    for (omega_to_cm, charge) in [(200.0_f64, 1.1_f64), (350.0, 0.7)] {
        let system = diatomic(omega_to_cm, charge);
        let mu = system.masses[0] * system.masses[1] / (system.masses[0] + system.masses[1])
            * AMU_TO_ELECTRON_MASS;
        let omega_to = omega_to_cm / HARTREE_TO_CM;
        let expected = (omega_to * omega_to
            + 4.0 * std::f64::consts::PI * charge * charge
                / (system.volume * mu * epsilon_infinity))
            .sqrt()
            * HARTREE_TO_CM;

        let longitudinal = longitudinal_gamma_frequencies(
            &system.molecule,
            &system.frequencies_cm,
            &system.eigenvectors,
            &system.born,
            epsilon_infinity,
            [1.0, 0.0, 0.0],
        )
        .expect("LO spectrum");
        assert_eq!(longitudinal.len(), 6);
        // Three acoustic (still zero), two TO left untouched, one LO.
        let highest = longitudinal[5];
        eprintln!(
            "crystal-ir LO: TO {omega_to_cm:.4} -> LO {highest:.6} cm^-1 (closed form \
             {expected:.6}); full spectrum {:?}",
            longitudinal
                .iter()
                .map(|v| format!("{v:.3}"))
                .collect::<Vec<_>>()
        );
        assert!(
            (highest - expected).abs() <= 1.0e-6 * expected,
            "the Ewald-split kernel gives omega_LO = {highest:.9} cm^-1, the closed form \
             {expected:.9}"
        );
        // The two transverse partners along the other axes are untouched.
        for index in 3..5 {
            assert!(
                (longitudinal[index] - omega_to_cm).abs() <= 1.0e-6 * omega_to_cm,
                "the transverse partners must not move: {:.6} vs {omega_to_cm:.6}",
                longitudinal[index]
            );
        }
        // The acoustic branches stay acoustic: the non-analytic term acts on
        // the optical subspace only for a sum-rule-clean charge set.
        for index in 0..3 {
            assert!(
                longitudinal[index].abs() <= 1.0e-6 * omega_to_cm,
                "an acoustic branch moved to {:.6} cm^-1",
                longitudinal[index]
            );
        }
    }
}

/// Gate 5: the refusals, by name.
#[test]
fn the_refusals_name_what_is_wrong() {
    let system = diatomic(200.0, 1.1);
    let statics = statics_of(&system, 2.5);

    // gamma must be positive: at gamma = 0 there is a real pole.
    let error = epsilon_at(&statics, 100.0, 0.0).expect_err("gamma = 0 is a pole");
    assert!(
        matches!(&error, GxtbError::InvalidInput(m) if m.contains("INPUT") && m.contains("pole")),
        "expected the damping refusal, got {error:?}"
    );
    let error = epsilon_at(&statics, 100.0, -1.0).expect_err("negative gamma");
    assert!(matches!(&error, GxtbError::InvalidInput(_)));

    // A negative frequency is not a point of a spectrum.
    let error = epsilon_at(&statics, -1.0, 4.0).expect_err("negative frequency");
    assert!(
        matches!(&error, GxtbError::InvalidInput(m) if m.contains("non-negative")),
        "expected the frequency refusal, got {error:?}"
    );

    // An LO-split declaration is refused before any SCF: the driver checks it
    // first, so this costs nothing.
    let calculator = gxtb_rs::GxtbCalculator::new(
        gxtb_rs::ParameterStore::from_path("data/parameters").expect("parameters"),
    );
    let error = gxtb_rs::phonon::crystal_ir::crystal_ir_report(
        &calculator,
        &system.molecule,
        &gxtb_rs::GeneratedScfOptions::default(),
        &CrystalIrOptions {
            declaration: SpectrumDeclaration::LoSplit,
            ..CrystalIrOptions::default()
        },
    )
    .expect_err("an LO-split spectrum double counts the field");
    assert!(
        matches!(&error, GxtbError::InvalidInput(m)
            if m.contains("LO-SPLIT") && m.contains("twice")),
        "expected the LO-split refusal, got {error:?}"
    );
}

#[test]
fn two_rotated_oscillators_mix_polarizations_only_at_finite_frequency() {
    // The transverse eigenpolarizations are (x+y)/sqrt(2) and (x-y)/sqrt(2).
    let mut statics = statics_of(&diatomic(100.0, 1.0), 2.0);
    statics.modes.truncate(2);
    let scale = statics.volume / (4.0 * std::f64::consts::PI);
    for (mode, (frequency, sign)) in statics.modes.iter_mut().zip([(100.0, 1.0), (200.0, -1.0)]) {
        mode.frequency_cm = frequency;
        let strength = scale * (frequency / gxtb_rs::anharmonic::vpt2::HARTREE_TO_CM).powi(2);
        mode.strength = [
            [strength, sign * strength, 0.0],
            [sign * strength, strength, 0.0],
            [0.0; 3],
        ];
    }
    let (static_real, _, _) = epsilon_at(&statics, 0.0, 5.0).unwrap();
    assert!(static_real[0][1].abs() < 1e-13);
    let spectrum = crystal_ir_spectrum(&statics, 100.0, 1, 5.0).unwrap();
    assert_eq!(spectrum.off_diagonal_frequency_cm, 100.0);
    assert_eq!(spectrum.off_diagonal_axes, [0, 1]);
    assert!((spectrum.off_diagonal_fraction - 0.9864258367566479).abs() < 1e-12);
    let (real, imag, _) = epsilon_at(&statics, 100.0, 5.0).unwrap();
    let principal_r = |sign: f64| {
        gxtb_rs::phonon::crystal_ir::reflectivity(
            real[0][0] + sign * real[0][1],
            imag[0][0] + sign * imag[0][1],
        )
    };
    // Equal incident intensities on the two principal axes for k along z, E along x.
    let total = 0.5 * (principal_r(1.0) + principal_r(-1.0));
    assert!((total - 0.38478247198947507).abs() < 1e-12);
    assert!((spectrum.reflectivity[0][1] - 0.5119559123501386).abs() < 1e-12);
}

#[test]
fn a_nonpolar_crystal_retains_the_electronic_background() {
    let statics = statics_of(&diatomic(120.0, 0.0), 4.0);
    let response = crystal_ir_spectrum(&statics, 200.0, 20, 5.0).unwrap();
    for axis in 0..3 {
        assert!(response.epsilon_real[axis].iter().all(|v| *v == 4.0));
        assert!(response.epsilon_imaginary[axis].iter().all(|v| *v == 0.0));
        assert!(
            response.reflectivity[axis]
                .iter()
                .all(|v| (v - 1.0 / 9.0).abs() < 1e-14)
        );
    }
}

#[test]
fn weak_absorption_and_unstable_or_missing_modes_are_distinguished() {
    use gxtb_rs::phonon::crystal_ir::reflectivity;
    use gxtb_rs::phonon::dielectric::lyddane_sachs_teller_ratio;
    assert_eq!(reflectivity(1.0, 0.0), 0.0);
    for im in [-1e-9, 1e-9] {
        assert!((reflectivity(1.0, im) / 6.25e-20 - 1.0).abs() < 1e-14);
    }
    assert!((reflectivity(-4.0, 0.0) - 1.0).abs() < 1e-14);
    assert_eq!(lyddane_sachs_teller_ratio(&[100.], &[150.]).unwrap(), 2.25);
    for invalid in [-150., 0., f64::INFINITY, f64::NAN] {
        assert!(lyddane_sachs_teller_ratio(&[100.], &[invalid]).is_err());
        assert!(lyddane_sachs_teller_ratio(&[invalid], &[100.]).is_err());
    }
    let mut to = vec![10.; 40];
    to.extend([1e6; 40]);
    let mut lo = to.clone();
    lo.reverse();
    for _ in 0..2 {
        assert!((lyddane_sachs_teller_ratio(&to, &lo).unwrap() - 1.).abs() < 2e-13);
        to.reverse();
        lo.reverse();
    }
    let mut system = diatomic(300.0, 1.0);
    let epsilon = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    system.frequencies_cm[0] = f64::NAN;
    let evaluate = |s: &Diatomic| {
        static_dielectric_tensor(
            &s.frequencies_cm,
            &s.eigenvectors,
            &s.masses,
            &s.born,
            epsilon,
            s.volume,
        )
    };
    assert!(evaluate(&system).is_err());
    system.frequencies_cm[0] = 0.;
    system.born[1][2][1] = f64::NAN;
    assert!(evaluate(&system).is_err());
}

#[test]
fn gamma_spectra_are_invariant_to_phases_and_degenerate_mode_rotations() {
    use gxtb_rs::phonon::thermo::gamma_acoustic_modes;
    let system = diatomic(250., 1.);
    let solve = |modes: &[Vec<[f64; 2]>]| {
        longitudinal_gamma_frequencies(
            &system.molecule,
            &system.frequencies_cm,
            modes,
            &system.born,
            2.5,
            [1., 2., 0.5],
        )
        .unwrap()
    };
    let reference = solve(&system.eigenvectors);
    let mut modes = system.eigenvectors.clone();
    // Mix the degenerate optical x/y pair with the unitary (I + i sigma_x)/sqrt(2).
    for i in 0..6 {
        let a = modes[3][i][0] / 2f64.sqrt();
        let b = modes[4][i][0] / 2f64.sqrt();
        modes[3][i] = [a, b];
        modes[4][i] = [b, a];
    }
    for (j, vector) in modes.iter_mut().enumerate() {
        let (s, c) = (0.31 + j as f64 * 0.43).sin_cos();
        for z in vector {
            *z = [c * z[0] - s * z[1], s * z[0] + c * z[1]];
        }
    }
    let rotated = solve(&modes);
    for (a, b) in reference.iter().zip(rotated) {
        let tolerance = if a.abs() < 1e-3 { 2e-5 } else { 1e-9 };
        assert!((a - b).abs() < tolerance, "{a} vs {b}");
    }
    let (acoustic, capture) = gamma_acoustic_modes(&modes, &system.masses).unwrap();
    assert_eq!(acoustic, vec![0, 1, 2]);
    assert!((capture - 3.).abs() < 1e-12);
    for perturbation in [0., 1e-9] {
        modes[1] = modes[0].clone();
        modes[1][2][0] += perturbation;
        assert!(gamma_acoustic_modes(&modes, &system.masses).is_err());
    }
}
